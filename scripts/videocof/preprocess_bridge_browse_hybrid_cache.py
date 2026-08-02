#!/usr/bin/env python3

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import imageio
import numpy as np
import torch
import torch.distributed as dist
from omegaconf import OmegaConf
from PIL import Image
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

from scripts.videocof.train import encode_prompt_batch
from videox_fun.models import AutoTokenizer, AutoencoderKLWan, WanT5EncoderModel


PROMPT_TEMPLATE_CACHE_TRACKING_FINAL = (
    "A video sequence showing three parts: first the original video, then an optical flow video recording the motion of the first video, "
    "and finally {edit_instruction}, with motion transferred from the first video and the optical flow video."
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Precompute browse-video VAE/T5 cache for hybrid inference.")
    parser.add_argument("--config_path", type=str, default="config/wan2.1/wan_civitai.yaml")
    parser.add_argument("--pretrained_model_name_or_path", type=str, required=True)
    parser.add_argument(
        "--browse_root",
        type=str,
        default="/mnt/dataset/yumi/wzk/robot_MT/bridge_data_v2_h264_motion25_browse",
    )
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--width", type=int, default=832)
    parser.add_argument("--source_frames", type=int, default=25)
    parser.add_argument("--reasoning_frames", type=int, default=25)
    parser.add_argument("--target_frames", type=int, default=25)
    parser.add_argument("--tokenizer_max_length", type=int, default=512)
    parser.add_argument("--dtype", type=str, choices=["fp32", "fp16", "bf16"], default="bf16")
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def get_weight_dtype(dtype_name: str):
    if dtype_name == "fp16":
        return torch.float16
    if dtype_name == "bf16":
        return torch.bfloat16
    return torch.float32


def init_distributed() -> Tuple[int, int, int]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1 and not dist.is_initialized():
        dist.init_process_group(backend="nccl")
        torch.cuda.set_device(local_rank)
    return rank, world_size, local_rank


def resize_and_crop_image(image: Image.Image, target_height: int, target_width: int) -> Image.Image:
    scale = max(target_width / image.size[0], target_height / image.size[1])
    resized = image.resize(
        (int(round(image.size[0] * scale)), int(round(image.size[1] * scale))),
        Image.Resampling.BICUBIC,
    )
    left = max((resized.size[0] - target_width) // 2, 0)
    top = max((resized.size[1] - target_height) // 2, 0)
    return resized.crop((left, top, left + target_width, top + target_height))


def load_video_frames(video_path: str, source_frames: int, target_height: int, target_width: int) -> Tuple[torch.Tensor, int, int]:
    reader = imageio.get_reader(video_path)
    try:
        total_frames = reader.count_frames()
    except Exception:
        total_frames = sum(1 for _ in reader)
        reader = imageio.get_reader(video_path)

    frame_indices = np.linspace(0, max(total_frames - 1, 0), source_frames, dtype=int)
    frames = []
    raw_height = raw_width = None
    for idx in frame_indices:
        frame = reader.get_data(idx)
        pil_frame = Image.fromarray(frame).convert("RGB")
        raw_width, raw_height = pil_frame.size
        pil_frame = resize_and_crop_image(pil_frame, target_height=target_height, target_width=target_width)
        frames.append(np.array(pil_frame))
    reader.close()

    while len(frames) < source_frames:
        frames.append(frames[-1].copy())

    tensor = torch.from_numpy(np.stack(frames, axis=0)).permute(3, 0, 1, 2).unsqueeze(0).float()
    tensor = tensor * (2.0 / 255.0) - 1.0
    return tensor, raw_height or target_height, raw_width or target_width


def load_first_frame_from_video(video_path: str, height: int, width: int) -> torch.Tensor:
    reader = imageio.get_reader(video_path)
    try:
        frame = reader.get_data(0)
    finally:
        reader.close()
    pil_frame = Image.fromarray(frame).convert("RGB")
    pil_frame = resize_and_crop_image(pil_frame, target_height=height, target_width=width)
    image_np = np.array(pil_frame)
    tensor = torch.from_numpy(image_np).permute(2, 0, 1).unsqueeze(0).float()
    tensor = tensor * (2.0 / 255.0) - 1.0
    return tensor.unsqueeze(2)


def build_prompt(edit_text: str) -> str:
    if not isinstance(edit_text, str) or not edit_text.strip():
        raise ValueError("Browse prompt is empty.")
    return PROMPT_TEMPLATE_CACHE_TRACKING_FINAL.format(edit_instruction=edit_text.strip())


def encode_video_mode_latents(vae, video_tensor: torch.Tensor) -> torch.Tensor:
    return vae.encode(video_tensor.contiguous())[0].mode()


def load_browse_entries(browse_root: str) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    root = Path(browse_root)
    for item_dir in sorted(path for path in root.iterdir() if path.is_dir()):
        meta_path = item_dir / "meta.json"
        video_path = item_dir / "video.mp4"
        prompt_path = item_dir / "prompt.txt"
        if not meta_path.is_file() or not video_path.exists():
            continue
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("status") != "trimmed":
            continue
        prompt = prompt_path.read_text(encoding="utf-8").strip() if prompt_path.is_file() else str(meta.get("prompt", "") or "")
        rows.append(
            {
                "browse_dir": str(item_dir),
                "browse_meta_path": str(meta_path),
                "browse_video_path": str(video_path.resolve()),
                "browse_prompt": prompt,
                "browse_relative_path": meta.get("relative_path", ""),
                "browse_selected_interval": meta.get("selected_interval"),
            }
        )
    return rows


def save_manifest(path: str, rows: List[Dict[str, object]]):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2, ensure_ascii=False)


def main() -> int:
    args = parse_args()
    rank, world_size, local_rank = init_distributed()
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    weight_dtype = get_weight_dtype(args.dtype)

    os.makedirs(args.output_dir, exist_ok=True)
    cache_dir = os.path.join(args.output_dir, "cache")
    os.makedirs(cache_dir, exist_ok=True)

    config = OmegaConf.load(args.config_path)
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
    vae = AutoencoderKLWan.from_pretrained(
        os.path.join(args.pretrained_model_name_or_path, config["vae_kwargs"].get("vae_subpath", "vae")),
        additional_kwargs=OmegaConf.to_container(config["vae_kwargs"]),
    ).to(device=device, dtype=weight_dtype).eval()

    rows = load_browse_entries(args.browse_root)
    if args.max_samples is not None:
        rows = rows[: max(0, int(args.max_samples))]
    shard_rows = rows[rank::world_size]

    progress = tqdm(shard_rows, desc=f"browse_cache[gpu{rank}]", unit="sample", dynamic_ncols=True)
    local_manifest_rows: List[Dict[str, object]] = []
    local_failures: List[Dict[str, object]] = []
    for shard_offset, entry in enumerate(progress):
        global_index = rank + shard_offset * world_size
        cache_file = os.path.join(cache_dir, f"{global_index:06d}.pt")
        if os.path.exists(cache_file) and not args.overwrite:
            local_manifest_rows.append(
                {
                    "index": global_index,
                    "cache_path": cache_file,
                    "source_dataset": "bridge_browse_motion25_cache",
                    "browse_meta_path": entry["browse_meta_path"],
                    "browse_video_path": entry["browse_video_path"],
                }
            )
            continue

        try:
            prompt = build_prompt(str(entry["browse_prompt"]))
            source_video, raw_h, raw_w = load_video_frames(
                str(entry["browse_video_path"]),
                args.source_frames,
                args.height,
                args.width,
            )
            first_frame = load_first_frame_from_video(
                str(entry["browse_video_path"]),
                args.height,
                args.width,
            )
            with torch.no_grad():
                src_latents = encode_video_mode_latents(vae, source_video.to(device=device, dtype=weight_dtype))[0].to("cpu", dtype=weight_dtype)
                tgt_latents = encode_video_mode_latents(vae, first_frame.to(device=device, dtype=weight_dtype))[0].to("cpu", dtype=weight_dtype)
                prompt_embed_list = encode_prompt_batch(
                    tokenizer=tokenizer,
                    text_encoder=text_encoder,
                    prompts=[prompt],
                    device=device,
                    max_length=args.tokenizer_max_length,
                )
                prompt_embed = prompt_embed_list[0]
                prompt_seq_len = int(prompt_embed.shape[0])
                padded_prompt = torch.zeros(
                    (args.tokenizer_max_length, prompt_embed.shape[-1]),
                    dtype=weight_dtype,
                    device=device,
                )
                padded_prompt[:prompt_seq_len] = prompt_embed
                prompt_embeds = padded_prompt.to("cpu", dtype=weight_dtype)

            payload = {
                "text": prompt,
                "raw_prompt": entry["browse_prompt"],
                "source_frames": args.source_frames,
                "reasoning_frames": args.reasoning_frames,
                "target_frames": args.target_frames,
                "metadata_index": global_index,
                "src_latents": src_latents,
                "tgt_latents": tgt_latents[:, :1],
                "prompt_embeds": prompt_embeds,
                "prompt_seq_len": prompt_seq_len,
                "browse_meta_path": entry["browse_meta_path"],
                "browse_video_path": entry["browse_video_path"],
                "browse_relative_path": entry["browse_relative_path"],
                "browse_selected_interval": entry["browse_selected_interval"],
                "raw_source_height": int(raw_h),
                "raw_source_width": int(raw_w),
            }
            torch.save(payload, cache_file)
            local_manifest_rows.append(
                {
                    "index": global_index,
                    "cache_path": cache_file,
                    "source_dataset": "bridge_browse_motion25_cache",
                    "browse_meta_path": entry["browse_meta_path"],
                    "browse_video_path": entry["browse_video_path"],
                }
            )
        except Exception as exc:
            local_failures.append(
                {
                    "index": global_index,
                    "browse_meta_path": entry.get("browse_meta_path", ""),
                    "browse_video_path": entry.get("browse_video_path", ""),
                    "error": repr(exc),
                }
            )

    local_manifest_path = os.path.join(args.output_dir, f"manifest.rank{rank}.json")
    save_manifest(local_manifest_path, local_manifest_rows)
    Path(os.path.join(args.output_dir, f"failures.rank{rank}.json")).write_text(
        json.dumps(local_failures, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    if world_size > 1:
        dist.barrier()
    if rank == 0:
        merged: List[Dict[str, object]] = []
        merged_failures: List[Dict[str, object]] = []
        for shard_rank in range(world_size):
            shard_manifest_path = os.path.join(args.output_dir, f"manifest.rank{shard_rank}.json")
            if os.path.isfile(shard_manifest_path):
                merged.extend(json.loads(Path(shard_manifest_path).read_text(encoding="utf-8")))
            shard_failure_path = os.path.join(args.output_dir, f"failures.rank{shard_rank}.json")
            if os.path.isfile(shard_failure_path):
                merged_failures.extend(json.loads(Path(shard_failure_path).read_text(encoding="utf-8")))
        merged = sorted(merged, key=lambda item: int(item["index"]))
        save_manifest(os.path.join(args.output_dir, "manifest.json"), merged)
        summary = {
            "browse_root": args.browse_root,
            "output_dir": args.output_dir,
            "num_rows": len(merged),
            "num_failures": len(merged_failures),
            "source_frames": args.source_frames,
            "reasoning_frames": args.reasoning_frames,
            "target_frames": args.target_frames,
            "height": args.height,
            "width": args.width,
        }
        Path(os.path.join(args.output_dir, "summary.json")).write_text(json.dumps(summary, indent=2), encoding="utf-8")
        Path(os.path.join(args.output_dir, "failures.json")).write_text(
            json.dumps(merged_failures, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
