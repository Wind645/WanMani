#!/usr/bin/env python

import argparse
import hashlib
import json
import os
import random
import sys

import numpy as np
import torch
import torch.distributed as dist
from decord import cpu
from func_timeout import FunctionTimedOut, func_timeout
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
from scripts.videocof.handtrack_utils import (
    batch_string,
    copy_keypoint_features_into_latents,
    has_valid_keypoints,
    load_keypoints_2d,
    nan_keypoints,
    resolve_keypoint_frame_shape,
)
from videox_fun.data.dataset_image_video import (
    VIDEO_READER_TIMEOUT,
    ImageVideoCoTDataset,
    VideoReader_contextmanager,
    get_video_reader_batch,
)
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
    parser = argparse.ArgumentParser(
        description="Precompute VideoCoF latents with optional target-first-frame hand-track source latents."
    )
    parser.add_argument("--config_path", type=str, required=True)
    parser.add_argument("--pretrained_model_name_or_path", type=str, required=True)
    parser.add_argument("--train_data_meta", type=str, required=True)
    parser.add_argument("--train_data_dir", type=str, default=None)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--video_sample_size", type=parse_video_sample_size, default="480x832")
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
    parser.add_argument(
        "--source_latent_mode",
        type=str,
        choices=["original", "target_first_frame_keypoints", "mixed"],
        default="mixed",
        help="How to build source latents before caching.",
    )
    parser.add_argument(
        "--mixed_keypoint_fraction",
        type=float,
        default=0.5,
        help="Fraction of rows selected for target_first_frame_keypoints when --source_latent_mode=mixed.",
    )
    parser.add_argument(
        "--mixed_keypoint_seed",
        type=int,
        default=42,
        help="Stable seed used to choose mixed-mode rows.",
    )
    parser.add_argument(
        "--target_flow_key",
        type=str,
        default="target_optical_flow_video",
        help="Manifest key containing the target-video optical-flow clip.",
    )
    parser.add_argument(
        "--hand_recon_key",
        type=str,
        default="hand_reconstruction",
        help="Manifest key containing Dyn-HaMR/HaMeR reconstruction metadata.",
    )
    parser.add_argument(
        "--keypoint_conf_threshold",
        type=float,
        default=0.2,
        help="Minimum confidence for a keypoint to be used in latent feature copying.",
    )
    parser.add_argument(
        "--max_keypoint_hands",
        type=int,
        default=2,
        help="Maximum hand tracks to use from keypoints.",
    )
    parser.add_argument(
        "--keypoint_copy_radius",
        type=int,
        default=2,
        help=(
            "Latent-space square patch radius copied around each valid keypoint. "
            "0 copies one latent cell, 1 copies 3x3, 2 copies 5x5."
        ),
    )
    parser.add_argument(
        "--missing_keypoint_policy",
        type=str,
        choices=["fallback_original", "error"],
        default="fallback_original",
        help="What to do when a row selected for hand-track mode lacks target flow or keypoints.",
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


def stable_fraction(index: int, seed: int) -> float:
    digest = hashlib.sha256(f"{seed}:{index}".encode("utf-8")).digest()
    value = int.from_bytes(digest[:8], "big")
    return value / float(1 << 64)


def resolve_media_path(data_root, relative_or_absolute_path):
    if relative_or_absolute_path is None:
        return None
    if data_root is None or os.path.isabs(relative_or_absolute_path):
        return relative_or_absolute_path
    return os.path.join(data_root, relative_or_absolute_path)


class HandTrackVideoCoTDataset(ImageVideoCoTDataset):
    def __init__(
        self,
        *args,
        source_latent_mode="mixed",
        mixed_keypoint_fraction=0.5,
        mixed_keypoint_seed=42,
        target_flow_key="target_optical_flow_video",
        hand_recon_key="hand_reconstruction",
        keypoint_conf_threshold=0.2,
        max_keypoint_hands=2,
        missing_keypoint_policy="fallback_original",
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        if not (0.0 <= float(mixed_keypoint_fraction) <= 1.0):
            raise ValueError("--mixed_keypoint_fraction must be in [0, 1]")
        if int(max_keypoint_hands) < 1:
            raise ValueError("--max_keypoint_hands must be >= 1")
        self.source_latent_mode = source_latent_mode
        self.mixed_keypoint_fraction = float(mixed_keypoint_fraction)
        self.mixed_keypoint_seed = int(mixed_keypoint_seed)
        self.target_flow_key = target_flow_key
        self.hand_recon_key = hand_recon_key
        self.keypoint_conf_threshold = float(keypoint_conf_threshold)
        self.max_keypoint_hands = int(max_keypoint_hands)
        self.missing_keypoint_policy = missing_keypoint_policy
        self._force_target_flow_grounding()

    def _force_target_flow_grounding(self):
        missing = []
        for idx, entry in enumerate(self.dataset):
            if entry.get("type", "video") != "video":
                continue
            target_flow = entry.get(self.target_flow_key)
            if not target_flow:
                missing.append(idx)
                continue
            entry.setdefault("_source_grounded_video", entry.get("grounded_video", entry.get("ground_video")))
            entry["grounded_video"] = target_flow
            entry["ground_video"] = target_flow
        if missing:
            preview = ",".join(str(idx) for idx in missing[:20])
            raise ValueError(
                f"{len(missing)} video rows are missing {self.target_flow_key!r}; "
                f"cannot force all grounding clips to target optical flow. First missing indices: {preview}"
            )

    def _sample_requests_handtrack(self, idx):
        if self.source_latent_mode == "target_first_frame_keypoints":
            return True
        if self.source_latent_mode == "mixed":
            return stable_fraction(idx, self.mixed_keypoint_seed) < self.mixed_keypoint_fraction
        return False

    def _fallback_or_raise(self, idx, reason):
        if self.missing_keypoint_policy == "error":
            raise ValueError(f"Sample idx={idx} selected for hand-track mode but cannot use it: {reason}")
        return reason

    def _resolve_handtrack_inputs(self, idx, data_info):
        requested = self._sample_requests_handtrack(idx)
        if not requested:
            return False, nan_keypoints(self.source_frames, self.max_keypoint_hands), "", "", "", 0, 0

        target_flow_rel = data_info.get(self.target_flow_key)
        if not target_flow_rel:
            reason = self._fallback_or_raise(idx, f"missing {self.target_flow_key}")
            return True, nan_keypoints(self.source_frames, self.max_keypoint_hands), "", "", reason, 0, 0

        keypoints, keypoint_source = load_keypoints_2d(
            data_info,
            source_frames=self.source_frames,
            max_hands=self.max_keypoint_hands,
            hand_recon_key=self.hand_recon_key,
        )
        if keypoints is None:
            reason = self._fallback_or_raise(idx, "missing keypoints_2d or track_preds keypoint JSON")
            return True, nan_keypoints(self.source_frames, self.max_keypoint_hands), "", "", reason, 0, 0
        if not has_valid_keypoints(keypoints, self.keypoint_conf_threshold):
            reason = self._fallback_or_raise(idx, "no finite keypoints above confidence threshold")
            return True, nan_keypoints(self.source_frames, self.max_keypoint_hands), "", "", reason, 0, 0

        source_h, source_w, shape_source = resolve_keypoint_frame_shape(data_info, self.hand_recon_key)
        return True, keypoints, keypoint_source, shape_source, "", source_h, source_w

    def _build_text(self, raw_text):
        ground_instr = self._derive_ground_instruction(raw_text)
        if self.instruction_template and "{edit_instruction}" in self.instruction_template:
            text = self.instruction_template.format(
                edit_instruction=raw_text,
                ground_instruction=ground_instr,
            )
        else:
            text = raw_text
        if random.random() < self.text_drop_ratio:
            text = ""
        return text

    def _get_handtrack_batch(self, idx, data_info, raw_text, keypoints, keypoint_source, shape_source, source_h, source_w):
        ground_rel = data_info[self.target_flow_key]
        tgt_rel = data_info["edited_video"]

        ground_path = self._resolve_media_path(self.data_root, ground_rel)
        tgt_path = self._resolve_media_path(self.data_root, tgt_rel)

        with VideoReader_contextmanager(ground_path, num_threads=2, ctx=cpu(0)) as ground_reader, \
                VideoReader_contextmanager(tgt_path, num_threads=2, ctx=cpu(0)) as tgt_reader:
            ground_length = len(ground_reader)
            tgt_length = len(tgt_reader)
            try:
                ground_indices = self._build_uniform_frame_indices(ground_length, self.reasoning_frames)
                tgt_indices = self._build_uniform_frame_indices(tgt_length, self.target_frames)
                ground_frames = func_timeout(
                    VIDEO_READER_TIMEOUT,
                    get_video_reader_batch,
                    args=(ground_reader, ground_indices),
                )
                tgt_frames = func_timeout(
                    VIDEO_READER_TIMEOUT,
                    get_video_reader_batch,
                    args=(tgt_reader, tgt_indices),
                )
            except FunctionTimedOut:
                raise ValueError(f"Read {idx} timeout.")
            except Exception as exc:
                raise ValueError(f"Failed to extract target-flow/target frames. Error is {exc}.") from exc

        gh, gw = ground_frames.shape[1], ground_frames.shape[2]
        th, tw = tgt_frames.shape[1], tgt_frames.shape[2]
        align_h = min(gh, th)
        align_w = min(gw, tw)
        if gh != align_h or gw != align_w:
            ground_frames = self._resize_and_center_crop_batch(ground_frames, align_h, align_w)
        if th != align_h or tw != align_w:
            tgt_frames = self._resize_and_center_crop_batch(tgt_frames, align_h, align_w)

        src_frames = np.repeat(tgt_frames[:1], self.source_frames, axis=0)

        src_tensor = torch.from_numpy(src_frames).permute(0, 3, 1, 2).contiguous() / 255.0
        ground_tensor = torch.from_numpy(ground_frames).permute(0, 3, 1, 2).contiguous() / 255.0
        tgt_tensor = torch.from_numpy(tgt_frames).permute(0, 3, 1, 2).contiguous() / 255.0

        src_tensor = self.video_transforms(src_tensor)
        ground_tensor = self.video_transforms(ground_tensor)
        tgt_tensor = self.video_transforms(tgt_tensor)

        if source_h <= 0 or source_w <= 0:
            source_h, source_w = th, tw
            shape_source = shape_source or tgt_path

        extra = {
            "source_latent_mode": "target_first_frame_keypoints",
            "source_latent_mode_requested": "target_first_frame_keypoints",
            "source_latent_mode_fallback_reason": "",
            "target_optical_flow_video": str(ground_path),
            "keypoints_2d": torch.from_numpy(keypoints),
            "keypoint_source": keypoint_source,
            "keypoint_shape_source": shape_source,
            "keypoint_source_height": int(source_h),
            "keypoint_source_width": int(source_w),
            "keypoint_align_height": int(align_h),
            "keypoint_align_width": int(align_w),
            "keypoint_image_height": int(self.video_sample_size[0]),
            "keypoint_image_width": int(self.video_sample_size[1]),
        }
        return src_tensor, ground_tensor, tgt_tensor, self._build_text(raw_text), "video", extra

    def get_batch_with_metadata(self, idx):
        data_info = self.dataset[idx % len(self.dataset)]
        data_type = data_info.get("type", "video")
        raw_text = self._resolve_instruction_text(data_info, idx)

        if data_type != "video":
            result = super().get_batch(idx)
            return (*result, self._original_extra(False, "", "", ""))

        requested, keypoints, keypoint_source, shape_source, fallback_reason, source_h, source_w = self._resolve_handtrack_inputs(
            idx,
            data_info,
        )
        if requested and not fallback_reason:
            try:
                return self._get_handtrack_batch(
                    idx,
                    data_info,
                    raw_text,
                    keypoints,
                    keypoint_source,
                    shape_source,
                    source_h,
                    source_w,
                )
            except Exception as exc:
                reason = self._fallback_or_raise(idx, f"hand-track video loading failed: {exc}")
                fallback_reason = reason

        result = super().get_batch(idx)
        target_flow_rel = data_info.get(self.target_flow_key, "")
        target_flow_path = self._resolve_media_path(self.data_root, target_flow_rel) if target_flow_rel else ""
        extra = self._original_extra(
            requested,
            "target_first_frame_keypoints" if requested else "",
            fallback_reason,
            str(target_flow_path) if target_flow_path else "",
        )
        return (*result, extra)

    def _original_extra(self, requested, requested_mode, fallback_reason, target_optical_flow_video):
        return {
            "source_latent_mode": "original_fallback" if requested and fallback_reason else "original",
            "source_latent_mode_requested": requested_mode,
            "source_latent_mode_fallback_reason": fallback_reason,
            "target_optical_flow_video": target_optical_flow_video,
            "keypoints_2d": torch.from_numpy(nan_keypoints(self.source_frames, self.max_keypoint_hands)),
            "keypoint_source": "",
            "keypoint_shape_source": "",
            "keypoint_source_height": 0,
            "keypoint_source_width": 0,
            "keypoint_align_height": 0,
            "keypoint_align_width": 0,
            "keypoint_image_height": int(self.video_sample_size[0]),
            "keypoint_image_width": int(self.video_sample_size[1]),
        }

    def __getitem__(self, idx):
        sample = {}
        data_info = self.dataset[idx % len(self.dataset)]
        data_type = data_info.get("type", "video")
        try:
            result = self.get_batch_with_metadata(idx)
            src_vals, ground_vals, tgt_vals, name, data_type, extra = result

            if data_type == "video":
                sample["pixel_values_src_video"] = src_vals
                sample["pixel_values_ground_video"] = ground_vals
                sample["pixel_values_tgt_video"] = tgt_vals
            else:
                sample["pixel_values_src_image"] = src_vals
                sample["pixel_values_tgt_image"] = tgt_vals

            sample["text"] = name
            sample["data_type"] = data_type
            sample["idx"] = idx
            sample.update(extra)
            return sample
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load dataset sample idx={idx} type={data_type} metadata={data_info}"
            ) from exc


def build_dataset(args):
    return HandTrackVideoCoTDataset(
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
        source_latent_mode=args.source_latent_mode,
        mixed_keypoint_fraction=args.mixed_keypoint_fraction,
        mixed_keypoint_seed=args.mixed_keypoint_seed,
        target_flow_key=args.target_flow_key,
        hand_recon_key=args.hand_recon_key,
        keypoint_conf_threshold=args.keypoint_conf_threshold,
        max_keypoint_hands=args.max_keypoint_hands,
        missing_keypoint_policy=args.missing_keypoint_policy,
    )


def main():
    args = parse_args()
    need_prompt_cache = args.cache_mode in {"all", "prompt_only"}
    need_vae_cache = args.cache_mode in {"all", "vae_only"}
    if args.preprocess_batch_size < 1:
        raise ValueError("--preprocess_batch_size must be >= 1")
    if args.dataloader_num_workers < 0:
        raise ValueError("--dataloader_num_workers must be >= 0")
    if args.keypoint_copy_radius < 0:
        raise ValueError("--keypoint_copy_radius must be >= 0")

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
            os.path.join(
                args.pretrained_model_name_or_path,
                config["text_encoder_kwargs"].get("tokenizer_subpath", "tokenizer"),
            )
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

    dataset = build_dataset(args)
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
            desc=f"preprocess[{args.cache_mode}:{args.source_latent_mode}]",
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
        valid_keypoint_counts = [0 for _ in range(batch_size)]
        keypoint_write_counts = [0 for _ in range(batch_size)]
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
                    return video_tensor.permute(0, 2, 1, 3, 4).contiguous().to(
                        device=device,
                        dtype=weight_dtype,
                        non_blocking=True,
                    )

                src_video = to_bfchw(batch["pixel_values_src_video"])
                ground_video = to_bfchw(batch["pixel_values_ground_video"])
                tgt_video = to_bfchw(batch["pixel_values_tgt_video"])
                combined_video = torch.cat([src_video, ground_video, tgt_video], dim=0)

                if args.vae_encode_mode == "sample":
                    combined_latents = encode_video_latents(vae, combined_video, args.vae_mini_batch)
                else:
                    combined_latents = vae.encode(combined_video)[0].mode()

                src_latents, ground_latents, tgt_latents = torch.split(combined_latents, batch_size, dim=0)
                src_latents, valid_keypoint_counts, keypoint_write_counts = copy_keypoint_features_into_latents(
                    src_latents,
                    batch,
                    source_frames=args.source_frames,
                    confidence_threshold=args.keypoint_conf_threshold,
                    keypoint_copy_radius=args.keypoint_copy_radius,
                )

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
                        save_videos_grid(
                            src_preview[sample_offset: sample_offset + 1],
                            os.path.join(preview_dir, f"{idx:06d}_src.mp4"),
                            fps=10,
                        )
                        save_videos_grid(
                            ground_preview[sample_offset: sample_offset + 1],
                            os.path.join(preview_dir, f"{idx:06d}_ground.mp4"),
                            fps=10,
                        )
                        save_videos_grid(
                            tgt_preview[sample_offset: sample_offset + 1],
                            os.path.join(preview_dir, f"{idx:06d}_tgt.mp4"),
                            fps=10,
                        )
                        save_videos_grid(
                            full_preview[sample_offset: sample_offset + 1],
                            os.path.join(preview_dir, f"{idx:06d}_full.mp4"),
                            fps=10,
                        )

        for sample_offset, (idx, payload) in enumerate(zip(metadata_indices, payloads)):
            cache_file = os.path.join(cache_dir, f"{idx:06d}.pt")
            payload["source_latent_mode"] = batch_string(batch, "source_latent_mode", sample_offset)
            payload["source_latent_mode_requested"] = batch_string(
                batch,
                "source_latent_mode_requested",
                sample_offset,
            )
            payload["source_latent_mode_fallback_reason"] = batch_string(
                batch,
                "source_latent_mode_fallback_reason",
                sample_offset,
            )
            payload["target_optical_flow_video"] = batch_string(batch, "target_optical_flow_video", sample_offset)
            payload["keypoint_source"] = batch_string(batch, "keypoint_source", sample_offset)
            payload["keypoint_shape_source"] = batch_string(batch, "keypoint_shape_source", sample_offset)
            payload["keypoint_copy_radius"] = int(args.keypoint_copy_radius)
            payload["num_valid_keypoints"] = int(valid_keypoint_counts[sample_offset])
            payload["num_keypoint_latent_writes"] = int(keypoint_write_counts[sample_offset])
            entry = dataset.dataset[idx]
            hand_recon = entry.get(args.hand_recon_key)
            if isinstance(hand_recon, dict):
                payload[args.hand_recon_key] = hand_recon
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
