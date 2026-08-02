#!/usr/bin/env python

import argparse
import json
import os
import sys
from contextlib import nullcontext

import torch
import torch.distributed as dist
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, Subset
from tqdm.auto import tqdm

current_file_path = os.path.abspath(__file__)
project_roots = [
    os.path.dirname(current_file_path),
    os.path.dirname(os.path.dirname(current_file_path)),
    os.path.dirname(os.path.dirname(os.path.dirname(current_file_path))),
]
for project_root in project_roots:
    if project_root not in sys.path:
        sys.path.insert(0, project_root)

from scripts.videocof.train import encode_prompt_batch, encode_video_latents
from videox_fun.data.dataset_image_video import ImageVideoCoTDataset
from videox_fun.models import AutoTokenizer, AutoencoderKLWan, WanT5EncoderModel
from videox_fun.utils.utils import save_videos_grid


def parse_video_sample_size(value: str):
    value = str(value).strip().lower()
    for sep in ("x", ","):
        if sep in value:
            parts = [part.strip() for part in value.split(sep)]
            if len(parts) != 2:
                break
            try:
                height, width = (int(part) for part in parts)
            except ValueError as exc:
                raise argparse.ArgumentTypeError(
                    f"Invalid video sample size '{value}'. Expected INT or HxW."
                ) from exc
            if height < 1 or width < 1:
                raise argparse.ArgumentTypeError("Video sample size dimensions must be >= 1.")
            return (height, width)
    try:
        size = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"Invalid video sample size '{value}'. Expected INT or HxW."
        ) from exc
    if size < 1:
        raise argparse.ArgumentTypeError("Video sample size must be >= 1.")
    return size


def parse_args():
    parser = argparse.ArgumentParser(description="Precompute VideoCoF training latents and T5 embeddings")
    parser.add_argument("--config_path", type=str, required=True)
    parser.add_argument("--pretrained_model_name_or_path", type=str, required=True)
    parser.add_argument("--train_data_meta", type=str, required=True)
    parser.add_argument("--train_data_dir", type=str, default=None)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--video_sample_size", type=parse_video_sample_size, default='480x832')
    parser.add_argument("--video_sample_stride", type=int, default=1)
    parser.add_argument("--preprocess_batch_size", type=int, default=1)
    parser.add_argument("--dataloader_num_workers", type=int, default=4)
    parser.add_argument("--source_frames", type=int, default=25)
    parser.add_argument("--reasoning_frames", type=int, default=25)
    parser.add_argument("--target_frames", type=int, default=25)
    parser.add_argument("--tokenizer_max_length", type=int, default=512)
    parser.add_argument("--vae_mini_batch", type=int, default=1)
    parser.add_argument("--dtype", type=str, choices=["fp32", "fp16", "bf16"], default="bf16")
    parser.add_argument("--vae_encode_mode", type=str, choices=["sample", "mode"], default="mode")
    parser.add_argument("--num_gpus", type=int, default=8)
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--decode_preview", action="store_true")
    parser.add_argument("--exclude_action_substring", action="append", default=None)
    parser.add_argument("--prompt_mode", type=str, choices=["default", "target", "source"], default="default")
    parser.add_argument(
        "--cache_mode",
        type=str,
        choices=["all", "vae_only", "prompt_only"],
        default="all",
        help="`all` caches latents and prompt embeds, `vae_only` skips T5, `prompt_only` fills prompt embeds into existing cache files.",
    )
    return parser.parse_args()


def get_weight_dtype(dtype_name: str):
    if dtype_name == "fp16":
        return torch.float16
    if dtype_name == "bf16":
        return torch.bfloat16
    return torch.float32


def compact_payload_tensors(payload):
    compacted = {}
    for key, value in payload.items():
        if torch.is_tensor(value):
            compacted[key] = value.clone()
        else:
            compacted[key] = value
    return compacted


def main():
    args = parse_args()
    need_prompt_cache = args.cache_mode in {"all", "prompt_only"}
    need_vae_cache = args.cache_mode in {"all", "vae_only"}
    if args.preprocess_batch_size < 1:
        raise ValueError("--preprocess_batch_size must be >= 1")
    if args.dataloader_num_workers < 0:
        raise ValueError("--dataloader_num_workers must be >= 0")

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    distributed = world_size > 1
    if distributed and not dist.is_initialized():
        dist.init_process_group(backend="nccl")
        torch.cuda.set_device(local_rank)

    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    weight_dtype = get_weight_dtype(args.dtype)

    os.makedirs(args.output_dir, exist_ok=True)
    cache_dir = os.path.join(args.output_dir, "cache")
    os.makedirs(cache_dir, exist_ok=True)

    config = OmegaConf.load(args.config_path)
    tokenizer = None
    text_encoder = None
    vae = None
    if need_prompt_cache:
        tokenizer = AutoTokenizer.from_pretrained(
            os.path.join(args.pretrained_model_name_or_path, config["text_encoder_kwargs"].get("tokenizer_subpath", "tokenizer"))
        )
        text_encoder = WanT5EncoderModel.from_pretrained(
            os.path.join(
                args.pretrained_model_name_or_path,
                config["text_encoder_kwargs"].get("text_encoder_subpath", "text_encoder"),
            ),
            additional_kwargs=OmegaConf.to_container(config["text_encoder_kwargs"]),
            low_cpu_mem_usage=True,
            torch_dtype=weight_dtype,
        ).to(device).eval()
    if need_vae_cache:
        vae = AutoencoderKLWan.from_pretrained(
            os.path.join(args.pretrained_model_name_or_path, config["vae_kwargs"].get("vae_subpath", "vae")),
            additional_kwargs=OmegaConf.to_container(config["vae_kwargs"]),
        ).to(device=device, dtype=weight_dtype).eval()

    dataset = ImageVideoCoTDataset(
        ann_path=args.train_data_meta,
        data_root=args.train_data_dir,
        video_sample_size=args.video_sample_size,
        video_sample_stride=args.video_sample_stride,
        source_frames=args.source_frames,
        reasoning_frames=args.reasoning_frames,
        target_frames=args.target_frames,
        text_drop_ratio=0.0,
        enable_bucket=False,
        exclude_action_substrings=args.exclude_action_substring,
        prompt_mode=args.prompt_mode,
    )

    shard_indices = list(range(rank, len(dataset), world_size))
    shard_dataset = Subset(dataset, shard_indices)
    local_total = len(shard_dataset)
    if args.max_samples is not None:
        local_total = min(local_total, args.max_samples)
    dataloader = DataLoader(
        shard_dataset,
        batch_size=args.preprocess_batch_size,
        shuffle=False,
        num_workers=args.dataloader_num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    processed = 0
    progress_bar = None
    if rank == 0:
        progress_bar = tqdm(
            total=local_total,
            desc=f"preprocess[{args.cache_mode}]",
            unit="sample",
            dynamic_ncols=True,
        )
    for batch in dataloader:
        batch_size = len(batch["idx"])
        if args.max_samples is not None:
            remaining = args.max_samples - processed
            if remaining <= 0:
                break
            if remaining < batch_size:
                batch = {
                    key: value[:remaining] if isinstance(value, torch.Tensor) else value[:remaining]
                    for key, value in batch.items()
                }
                batch_size = remaining

        if any(data_type != "video" for data_type in batch["data_type"]):
            continue

        metadata_indices = [int(idx) for idx in batch["idx"]]
        prompts = list(batch["text"])
        payloads = []
        for idx, prompt in zip(metadata_indices, prompts):
            cache_file = os.path.join(cache_dir, f"{idx:06d}.pt")
            payload = {}
            if os.path.exists(cache_file):
                payload = torch.load(cache_file, map_location="cpu")
            payload["text"] = prompt
            payload["source_frames"] = args.source_frames
            payload["reasoning_frames"] = args.reasoning_frames
            payload["target_frames"] = args.target_frames
            payload["metadata_index"] = idx
            payloads.append(payload)

        src_latents_cpu = ground_latents_cpu = tgt_latents_cpu = full_latents_cpu = None
        prompt_embeds_cpu = prompt_seq_lens = None
        with torch.no_grad():
            if need_prompt_cache:
                prompt_embeds = encode_prompt_batch(
                    tokenizer=tokenizer,
                    text_encoder=text_encoder,
                    prompts=prompts,
                    device=device,
                    max_length=args.tokenizer_max_length,
                )
                padded_prompt_embeds = torch.zeros(
                    (batch_size, args.tokenizer_max_length, prompt_embeds[0].shape[-1]),
                    dtype=weight_dtype,
                    device=device,
                )
                prompt_seq_lens = []
                for prompt_idx, prompt_embed in enumerate(prompt_embeds):
                    padded_prompt_embeds[prompt_idx, : prompt_embed.shape[0]] = prompt_embed
                    prompt_seq_lens.append(int(prompt_embed.shape[0]))
                prompt_embeds_cpu = padded_prompt_embeds.to("cpu", dtype=weight_dtype)

            if need_vae_cache:
                def to_bfchw(video_tensor):
                    return video_tensor.permute(0, 2, 1, 3, 4).contiguous().to(device=device, dtype=weight_dtype, non_blocking=True)

                src_video = to_bfchw(batch["pixel_values_src_video"])
                ground_video = to_bfchw(batch["pixel_values_ground_video"])
                tgt_video = to_bfchw(batch["pixel_values_tgt_video"])
                combined_video = torch.cat([src_video, ground_video, tgt_video], dim=0)

                if args.vae_encode_mode == "sample":
                    combined_latents = encode_video_latents(vae, combined_video, args.vae_mini_batch)
                else:
                    combined_latents = vae.encode(combined_video)[0].mode()

                src_latents, ground_latents, tgt_latents = torch.split(combined_latents, batch_size, dim=0)

                full_latents = torch.cat([src_latents, ground_latents, tgt_latents], dim=2)
                src_latents_cpu = src_latents.to("cpu", dtype=weight_dtype)
                ground_latents_cpu = ground_latents.to("cpu", dtype=weight_dtype)
                tgt_latents_cpu = tgt_latents.to("cpu", dtype=weight_dtype)
                full_latents_cpu = full_latents.to("cpu", dtype=weight_dtype)

                if args.decode_preview:
                    def decode(latents):
                        video = vae.decode(latents.to(dtype=weight_dtype)).sample.float()
                        return (video / 2.0 + 0.5).clamp(0.0, 1.0).cpu()

                    preview_dir = os.path.join(args.output_dir, "preview")
                    os.makedirs(preview_dir, exist_ok=True)
                    src_preview = decode(src_latents)
                    ground_preview = decode(ground_latents)
                    tgt_preview = decode(tgt_latents)
                    full_preview = torch.cat([src_preview, ground_preview, tgt_preview], dim=2)
                    for sample_offset, idx in enumerate(metadata_indices):
                        save_videos_grid(src_preview[sample_offset : sample_offset + 1], os.path.join(preview_dir, f"{idx:06d}_src.mp4"), fps=10)
                        save_videos_grid(ground_preview[sample_offset : sample_offset + 1], os.path.join(preview_dir, f"{idx:06d}_ground.mp4"), fps=10)
                        save_videos_grid(tgt_preview[sample_offset : sample_offset + 1], os.path.join(preview_dir, f"{idx:06d}_tgt.mp4"), fps=10)
                        save_videos_grid(full_preview[sample_offset : sample_offset + 1], os.path.join(preview_dir, f"{idx:06d}_full.mp4"), fps=10)

        for sample_offset, (idx, payload) in enumerate(zip(metadata_indices, payloads)):
            cache_file = os.path.join(cache_dir, f"{idx:06d}.pt")
            if prompt_embeds_cpu is not None:
                payload["prompt_embeds"] = prompt_embeds_cpu[sample_offset]
                payload["prompt_seq_len"] = prompt_seq_lens[sample_offset]
            if src_latents_cpu is not None:
                payload["src_latents"] = src_latents_cpu[sample_offset]
                payload["ground_latents"] = ground_latents_cpu[sample_offset]
                payload["tgt_latents"] = tgt_latents_cpu[sample_offset]
                payload["full_latents"] = full_latents_cpu[sample_offset]
            if args.cache_mode == "prompt_only":
                missing = [
                    key for key in ("src_latents", "ground_latents", "tgt_latents", "full_latents")
                    if key not in payload
                ]
                if missing:
                    raise ValueError(
                        f"Prompt-only mode requires an existing VAE cache at {cache_file}, but missing keys: {missing}"
                    )
            torch.save(compact_payload_tensors(payload), cache_file)
            processed += 1
        if progress_bar is not None:
            progress_bar.update(batch_size)

    if distributed:
        dist.barrier()

    if progress_bar is not None:
        progress_bar.close()

    if rank == 0:
        manifest = []
        for idx in range(len(dataset)):
            cache_path = os.path.join("cache", f"{idx:06d}.pt")
            if os.path.exists(os.path.join(args.output_dir, cache_path)):
                manifest.append({"index": idx, "cache_path": cache_path})
        with open(os.path.join(args.output_dir, "manifest.json"), "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)

    if distributed and dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
