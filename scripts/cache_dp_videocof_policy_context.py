#!/usr/bin/env python3
from __future__ import annotations

import argparse
import ast
import fcntl
import json
import os
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import h5py
import torch
import torch.nn as nn
import torch.nn.functional as F
from natsort import natsorted
from tqdm import tqdm
from transformers import AutoModel

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dp_training.model.dino_vit import vit_base
from dp_training.policy.diff_vitl_dino_siglip_with_wm5 import DINO_Processor, Siglip_Processor
from dp_training.world_models.videocof_adapter import VideoCoFWorldModelAdapter


CACHE_VERSION = "dp_videocof_policy_context_v1"
TOKEN_SHAPE = (12, 257, 768)


def _as_torch_dtype(value: str | torch.dtype) -> torch.dtype:
    if isinstance(value, torch.dtype):
        return value
    name = str(value).lower()
    if name in {"bf16", "bfloat16", "torch.bfloat16"}:
        return torch.bfloat16
    if name in {"fp16", "float16", "half", "torch.float16"}:
        return torch.float16
    if name in {"fp32", "float32", "torch.float32"}:
        return torch.float32
    raise ValueError(f"unsupported dtype: {value}")


def _dtype_name(dtype: torch.dtype) -> str:
    return {
        torch.bfloat16: "bf16",
        torch.float16: "fp16",
        torch.float32: "fp32",
    }.get(dtype, str(dtype).replace("torch.", ""))


def parse_dataset_dirs(values: Iterable[str]) -> list[Path]:
    out = []
    for value in values:
        if value is None:
            continue
        text = str(value).strip()
        if not text:
            continue
        parsed = None
        if text.startswith("[") or text.startswith("("):
            try:
                parsed = ast.literal_eval(text)
            except (SyntaxError, ValueError):
                parsed = None
        if parsed is not None:
            items = parsed
        else:
            items = text.replace(",", " ").split()
        for item in items:
            out.append(Path(str(item)).expanduser())
    return out


def collect_demo_paths(dataset_dirs: list[Path]) -> list[Path]:
    demo_paths = []
    for dataset_dir in dataset_dirs:
        files = natsorted(dataset_dir.glob("*.hdf5"), key=lambda p: str(p))
        demo_paths.extend(files)
    if not demo_paths:
        joined = ", ".join(str(path) for path in dataset_dirs)
        raise FileNotFoundError(f"no .hdf5 demos found under: {joined}")
    return demo_paths


def task_text_from_demo_path(demo_path: Path) -> str:
    task_dir = demo_path.parent.parent
    task_name = task_dir.name
    if task_name.endswith("_demo"):
        task_name = task_name[:-5]
    return task_name.replace("_", " ")


def resolve_demo_view(root: h5py.Group, view: str) -> str:
    if view in root:
        return view
    aliases = {
        "agent_view": "agentview",
        "agentview": "agent_view",
        "hand_view": "eye_in_hand",
        "eye_in_hand": "hand_view",
    }
    alias = aliases.get(view)
    if alias in root:
        return alias
    raise KeyError(f"view {view!r} not found in demo; available views: {list(root.keys())}")


def resize_frames(frames: torch.Tensor, img_size: int | None) -> torch.Tensor:
    if img_size is None or frames.shape[-2:] == (img_size, img_size):
        return frames
    return F.interpolate(frames.float(), size=(img_size, img_size), mode="bilinear", align_corners=False)


def load_view_video(demo_path: Path, source_view: str, img_size: int | None) -> torch.Tensor:
    with h5py.File(demo_path, "r") as h5:
        root = h5["root"]
        view = resolve_demo_view(root, source_view)
        video = torch.from_numpy(root[view]["video"][0])
    return resize_frames(video, img_size)


def history_clip(video: torch.Tensor, time_offset: int, source_frames: int) -> torch.Tensor:
    demo_len = video.shape[0]
    indices = torch.arange(time_offset - source_frames + 1, time_offset + 1)
    indices = indices.clamp(0, demo_len - 1)
    return video.index_select(0, indices)


def atomic_torch_save(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        torch.save(obj, tmp_path)
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def atomic_json_dump(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        with open(tmp_path, "w") as f:
            json.dump(obj, f, indent=2, sort_keys=True)
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def metadata_matches(found: dict, expected: dict) -> bool:
    for key, value in expected.items():
        if found.get(key) != value:
            return False
    return True


def completed_shard(cache_path: Path, meta_path: Path, demo_len: int, metadata: dict) -> bool:
    if not cache_path.is_file() or not meta_path.is_file() or cache_path.stat().st_size == 0:
        return False
    try:
        with open(meta_path, "r") as f:
            meta = json.load(f)
    except (OSError, json.JSONDecodeError):
        return False
    expected_shape = [demo_len, *TOKEN_SHAPE]
    return meta.get("shape") == expected_shape and metadata_matches(meta.get("metadata", {}), metadata)


class PolicyContextTokenEncoder(nn.Module):
    def __init__(self, dino_preweight: str | None, siglip_pretrained: str, device: torch.device, dtype: torch.dtype):
        super().__init__()
        self.device = device
        self.dtype = dtype
        self.dino = vit_base(
            patch_size=14,
            num_register_tokens=0,
            img_size=526,
            init_values=1.0,
            block_chunks=0,
            pre_weight=dino_preweight,
        )
        self.dino_processor = DINO_Processor((126, 126))
        self.siglip = AutoModel.from_pretrained(siglip_pretrained)
        self.siglip_processor = Siglip_Processor((144, 144))
        self.to(device=device, dtype=dtype)
        self.eval()
        for param in self.parameters():
            param.requires_grad = False

    @torch.no_grad()
    def extract_latent(self, x: torch.Tensor) -> torch.Tensor:
        b, t = x.shape[:2]
        x = x.to(device=self.device, dtype=self.dtype).flatten(0, 1)
        dino_dtype = next(self.dino.parameters()).dtype
        siglip_dtype = next(self.siglip.parameters()).dtype
        dino_x = self.dino_processor(x).to(device=self.device, dtype=dino_dtype)
        siglip_x = self.siglip_processor(x).to(device=self.device, dtype=siglip_dtype)
        ret_dict = self.dino.forward_features(dino_x)
        dino_tokens = ret_dict["x_norm_patchtokens"]
        siglip_tokens = self.siglip.get_image_features(siglip_x, interpolate_pos_encoding=True)[0]
        latent = torch.cat([dino_tokens, siglip_tokens], dim=1)
        return latent.reshape(b, t, *latent.shape[1:]).detach()


def build_metadata(args, cache_dtype: torch.dtype) -> dict:
    return {
        "version": CACHE_VERSION,
        "source_frames": int(args.source_frames),
        "future_frames": int(args.future_frames),
        "resolution": [int(args.inference_height), int(args.inference_width)],
        "dtype": _dtype_name(cache_dtype),
        "wan_model_path": str(Path(args.wan_model_path).expanduser().resolve()),
        "videocof_lora_path": str(Path(args.videocof_lora_path).expanduser().resolve()) if args.videocof_lora_path else None,
        "config_path": str(Path(args.config_path).expanduser().resolve()),
        "sampler_name": str(args.sampler_name),
        "shift": int(args.shift),
        "guidance_scale": float(args.guidance_scale),
        "num_inference_steps": int(args.num_inference_steps),
        "source_condition_latents": int(args.source_condition_latents),
        "repeat_rope": bool(args.repeat_rope),
        "rope_segment_gap": int(args.rope_segment_gap),
        "source_view": str(args.source_view),
        "source_view_index": int(args.source_view_index),
        "token_shape": list(TOKEN_SHAPE),
        "policy_img_size": int(args.img_size) if args.img_size is not None else None,
        "dino_preweight": str(Path(args.dino_preweight).expanduser().resolve()) if args.dino_preweight else None,
        "siglip_pretrained": str(Path(args.siglip_pretrained).expanduser().resolve())
        if Path(str(args.siglip_pretrained)).expanduser().exists()
        else str(args.siglip_pretrained),
    }


def write_manifest(output_dir: Path, metadata: dict) -> None:
    lock_path = output_dir / "manifest.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with open(lock_path, "w") as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX)
        shards = []
        for meta_path in natsorted((output_dir / "cache").glob("demo_*.json"), key=lambda p: str(p)):
            with open(meta_path, "r") as f:
                shard_meta = json.load(f)
            if metadata_matches(shard_meta.get("metadata", {}), metadata):
                shards.append(shard_meta)
        manifest = {
            "version": CACHE_VERSION,
            "metadata": metadata,
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "shards": shards,
        }
        atomic_json_dump(manifest, output_dir / "manifest.json")
        fcntl.flock(lock_file, fcntl.LOCK_UN)


def cache_demo(
    demo_id: int,
    demo_path: Path,
    args,
    world_model: VideoCoFWorldModelAdapter,
    token_encoder: PolicyContextTokenEncoder,
    metadata: dict,
    cache_dtype: torch.dtype,
) -> str:
    output_dir = Path(args.output_dir).expanduser()
    cache_path = output_dir / "cache" / f"demo_{demo_id:06d}.pt"
    meta_path = output_dir / "cache" / f"demo_{demo_id:06d}.json"

    video = load_view_video(demo_path, args.source_view, args.img_size)
    demo_len = int(video.shape[0])
    if completed_shard(cache_path, meta_path, demo_len, metadata):
        return "skipped"

    tokens = torch.empty((demo_len, *TOKEN_SHAPE), dtype=cache_dtype)
    task_text = task_text_from_demo_path(demo_path)
    progress = tqdm(
        range(0, demo_len, args.batch_size),
        desc=f"demo {demo_id:06d}",
        leave=False,
        disable=args.disable_tqdm,
    )
    for start in progress:
        stop = min(start + args.batch_size, demo_len)
        offsets = list(range(start, stop))
        active_offsets = [offset for offset in offsets if offset >= args.source_frames - 1]
        batch_tokens = {}

        if active_offsets:
            clips = torch.stack([history_clip(video, offset, args.source_frames) for offset in active_offsets], dim=0)
            clips = clips.to(device=world_model.device)
            future = world_model.sample_from_policy_context(
                wm_source_obs=clips,
                task_text=[task_text] * len(active_offsets),
                encode_future_rgb=token_encoder.extract_latent,
            )
            future = future[:, : args.future_frames].to(dtype=cache_dtype, device="cpu")
            for local_idx, offset in enumerate(active_offsets):
                batch_tokens[offset] = future[local_idx]

        warmup_offsets = [offset for offset in offsets if offset < args.source_frames - 1]
        if warmup_offsets:
            latest = torch.stack([video[offset] for offset in warmup_offsets], dim=0)
            latest = latest.unsqueeze(1).float().to(device=token_encoder.device) / 255.0
            latest_tokens = token_encoder.extract_latent(latest).to(dtype=cache_dtype, device="cpu")
            latest_tokens = latest_tokens.repeat(1, args.future_frames, 1, 1)
            for local_idx, offset in enumerate(warmup_offsets):
                batch_tokens[offset] = latest_tokens[local_idx]

        for offset in offsets:
            tokens[offset] = batch_tokens[offset]

    atomic_torch_save(tokens, cache_path)
    shard_meta = {
        "demo_id": demo_id,
        "demo_path": str(demo_path),
        "cache_path": str(cache_path.relative_to(output_dir)),
        "meta_path": str(meta_path.relative_to(output_dir)),
        "shape": list(tokens.shape),
        "metadata": metadata,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    atomic_json_dump(shard_meta, meta_path)
    return "written"


def parse_args():
    parser = argparse.ArgumentParser(description="Precompute DP policy-facing VideoCoF future-token cache.")
    parser.add_argument("--dataset_dir", nargs="+", required=True, help="One or more DP demo directories.")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--wan_model_path", required=True)
    parser.add_argument("--videocof_lora_path", default=None)
    parser.add_argument("--config_path", default="config/wan2.1/wan_civitai.yaml")
    parser.add_argument("--dino_preweight", default="models/pretrained/dinov2_vitb14_pretrain.pth")
    parser.add_argument("--siglip_pretrained", default="models/pretrained/siglip-base-patch16-224")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--weight_dtype", default="bf16")
    parser.add_argument("--cache_dtype", default="bf16")
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--source_frames", type=int, default=13)
    parser.add_argument("--future_frames", type=int, default=12)
    parser.add_argument("--source_condition_latents", type=int, default=4)
    parser.add_argument("--num_inference_steps", type=int, default=4)
    parser.add_argument("--inference_height", type=int, default=480)
    parser.add_argument("--inference_width", type=int, default=832)
    parser.add_argument("--sampler_name", default="Flow_Unipc")
    parser.add_argument("--shift", type=int, default=3)
    parser.add_argument("--guidance_scale", type=float, default=5.0)
    parser.add_argument("--rope_segment_gap", type=int, default=3)
    parser.add_argument("--repeat_rope", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--source_view", default="agentview")
    parser.add_argument("--source_view_index", type=int, default=0)
    parser.add_argument("--img_size", type=int, default=128)
    parser.add_argument("--rank", type=int, default=int(os.environ.get("RANK", "0")))
    parser.add_argument("--world_size", type=int, default=int(os.environ.get("WORLD_SIZE", "1")))
    parser.add_argument("--limit_demos", type=int, default=None)
    parser.add_argument("--disable_tqdm", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.future_frames != TOKEN_SHAPE[0]:
        raise ValueError(f"this cache format expects future_frames={TOKEN_SHAPE[0]}, got {args.future_frames}")
    if args.batch_size < 1:
        raise ValueError("--batch_size must be >= 1")

    dataset_dirs = parse_dataset_dirs(args.dataset_dir)
    demo_paths = collect_demo_paths(dataset_dirs)
    if args.limit_demos is not None:
        demo_paths = demo_paths[: args.limit_demos]

    output_dir = Path(args.output_dir).expanduser()
    (output_dir / "cache").mkdir(parents=True, exist_ok=True)

    weight_dtype = _as_torch_dtype(args.weight_dtype)
    cache_dtype = _as_torch_dtype(args.cache_dtype)
    metadata = build_metadata(args, cache_dtype)

    device = torch.device(args.device)
    token_encoder = PolicyContextTokenEncoder(
        dino_preweight=args.dino_preweight,
        siglip_pretrained=args.siglip_pretrained,
        device=device,
        dtype=weight_dtype,
    )
    world_model = VideoCoFWorldModelAdapter(
        wan_model_path=args.wan_model_path,
        videocof_lora_path=args.videocof_lora_path,
        config_path=args.config_path,
        device=device,
        weight_dtype=weight_dtype,
        sampler_name=args.sampler_name,
        shift=args.shift,
        guidance_scale=args.guidance_scale,
        num_inference_steps=args.num_inference_steps,
        source_frames=args.source_frames,
        future_frames=args.future_frames,
        inference_height=args.inference_height,
        inference_width=args.inference_width,
        source_condition_latents=args.source_condition_latents,
        repeat_rope=args.repeat_rope,
        rope_segment_gap=args.rope_segment_gap,
        source_view_index=args.source_view_index,
        source_view_name=args.source_view,
        wm_mode="online",
    )
    world_model.eval()

    written = 0
    skipped = 0
    selected = [(idx, path) for idx, path in enumerate(demo_paths) if idx % args.world_size == args.rank]
    for demo_id, demo_path in tqdm(selected, desc="cache demos", disable=args.disable_tqdm):
        status = cache_demo(demo_id, demo_path, args, world_model, token_encoder, metadata, cache_dtype)
        if status == "written":
            written += 1
        else:
            skipped += 1
        write_manifest(output_dir, metadata)

    write_manifest(output_dir, metadata)
    print(f"VideoCoF policy-context cache complete: written={written}, skipped={skipped}, output={output_dir}")


if __name__ == "__main__":
    main()
