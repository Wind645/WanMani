#!/usr/bin/env python

import argparse
import glob
import json
import os
import re
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.distributed as dist
from tqdm.auto import tqdm

current_file_path = os.path.abspath(__file__)
project_root = os.path.dirname(os.path.dirname(os.path.dirname(current_file_path)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from scripts.videocof.handtrack_infer import (  # noqa: E402
    build_cache_mode_latents,
    build_pipeline,
    compute_segment_latent_counts,
    fps,
    init_distributed,
    is_complete,
    load_source_latents_from_payload,
    load_target_anchor_latents_from_payload,
    negative_prompt,
    output_paths,
    rank_print,
    save_debug_video,
    save_info,
    save_results,
    to_cpu_serializable_shape,
)
from videox_fun.utils.triplet_ablation import (  # noqa: E402
    TEMPORAL_INDEX_MODE_SHARED_SOURCE_GROUND,
    TEMPORAL_INDEX_MODES,
    TRIPLET_ATTENTION_MODE_SOURCE_SELF_ONLY,
    TRIPLET_ATTENTION_MODES,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Dedicated SSV2 VideoCoF cache inference")
    parser.add_argument("--model_name", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--videocof_path", type=str, required=True)
    parser.add_argument(
        "--gpu_memory_mode",
        type=str,
        default="model_full_load",
        choices=[
            "model_full_load",
            "sequential_cpu_offload",
            "model_cpu_offload",
            "model_cpu_offload_and_qfloat8",
            "model_full_load_and_qfloat8",
        ],
    )
    parser.add_argument("--lora_path", type=str, default=None)
    parser.add_argument("--enable_acceleration_lora", action="store_true")
    parser.add_argument("--acceleration_lora_path", type=str, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--width", type=int, default=832)
    parser.add_argument("--num_frames", type=int, default=75)
    parser.add_argument("--source_frames", type=int, default=25)
    parser.add_argument("--reasoning_frames", type=int, default=25)
    parser.add_argument("--num_inference_steps", type=int, default=50)
    parser.add_argument("--shift", type=int, default=3)
    parser.add_argument("--guidance_scale", type=float, default=5.0)
    parser.add_argument("--repeat_rope", action="store_true")
    parser.add_argument("--rope_segment_gap", type=int, default=3)
    parser.add_argument(
        "--motion_transfer_temporal_index_mode",
        type=str,
        choices=TEMPORAL_INDEX_MODES,
        default=TEMPORAL_INDEX_MODE_SHARED_SOURCE_GROUND,
    )
    parser.add_argument("--future_prediction_mode", action="store_true")
    parser.add_argument("--source_condition_latents", type=int, default=4)
    parser.add_argument("--use_motion_transfer_temporal_positions", action="store_true")
    parser.add_argument(
        "--triplet_attention_mode",
        type=str,
        choices=TRIPLET_ATTENTION_MODES,
        default=TRIPLET_ATTENTION_MODE_SOURCE_SELF_ONLY,
    )
    parser.add_argument("--no_flow_reasoning", action="store_true")
    parser.add_argument("--include_source_in_cot_output", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--cached_data_dir", type=str, required=True)
    parser.add_argument("--cached_data_meta", type=str, required=True)
    parser.add_argument("--target_first_latent_dir", type=str, default=None)
    parser.add_argument("--indices", type=str, default=None)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--legacy_sparse_selection", action="store_true")
    parser.add_argument("--show_step_progress", action="store_true")
    return parser.parse_args()


def parse_indices(indices: Optional[str]) -> Optional[List[int]]:
    if not indices:
        return None
    parsed: List[int] = []
    seen = set()
    for part in indices.split(","):
        text = part.strip()
        if not text:
            continue
        idx = int(text)
        if idx not in seen:
            parsed.append(idx)
            seen.add(idx)
    return parsed


def old_handtrack_cache_indices(manifest_len: int) -> List[int]:
    return [idx for idx in range(manifest_len) if idx % 20 == 0 and idx % 75 != 0]


def list_target_first_latent_files(target_first_latent_dir: str) -> List[str]:
    preferred = sorted(glob.glob(os.path.join(target_first_latent_dir, "*_vae.pt")))
    if preferred:
        return preferred
    return sorted(glob.glob(os.path.join(target_first_latent_dir, "*.pt")))


def target_first_latent_indices(target_first_latent_dir: str) -> List[int]:
    selected: List[int] = []
    seen = set()
    for path in list_target_first_latent_files(target_first_latent_dir):
        match = re.match(r"(\d+)(?:_|\.|$)", os.path.basename(path))
        if match is None:
            continue
        idx = int(match.group(1))
        if idx not in seen:
            selected.append(idx)
            seen.add(idx)
    if not selected:
        raise ValueError(f"No target-first latent pt files found in {target_first_latent_dir}")
    return selected


def resolve_target_first_latent_file(args, manifest_index: int) -> str:
    if not args.target_first_latent_dir:
        raise ValueError("target_first_latent_dir is not set")
    target_dir = args.target_first_latent_dir
    candidates = [
        os.path.join(target_dir, f"{manifest_index:06d}_{args.height}x{args.width}_vae.pt"),
        os.path.join(target_dir, f"{manifest_index:06d}_vae.pt"),
        os.path.join(target_dir, f"{manifest_index:06d}.pt"),
    ]
    for path in candidates:
        if os.path.isfile(path):
            return path
    glob_patterns = [
        os.path.join(target_dir, f"{manifest_index:06d}_*_vae.pt"),
        os.path.join(target_dir, f"{manifest_index:06d}*.pt"),
    ]
    for pattern in glob_patterns:
        matches = sorted(glob.glob(pattern))
        if matches:
            return matches[0]
    raise FileNotFoundError(
        f"Missing target-first latent override for manifest index {manifest_index:06d} under {target_dir}"
    )


def load_target_anchor_latents(args, manifest_index: int, payload: Dict[str, Any]) -> Tuple[torch.Tensor, Optional[str]]:
    if not args.target_first_latent_dir:
        return load_target_anchor_latents_from_payload(payload), None
    target_first_latent_path = resolve_target_first_latent_file(args, manifest_index)
    override_payload = torch.load(target_first_latent_path, map_location="cpu")
    if not isinstance(override_payload, dict):
        raise ValueError(f"Expected dict payload in target-first latent file: {target_first_latent_path}")
    return load_target_anchor_latents_from_payload(override_payload), target_first_latent_path


def strict_prompt_embeds_from_payload(payload: Dict[str, Any], device) -> List[torch.Tensor]:
    prompt_embeds = payload.get("prompt_embeds")
    prompt_seq_len = payload.get("prompt_seq_len")
    if not torch.is_tensor(prompt_embeds):
        raise ValueError("Cache payload is missing prompt_embeds.")
    if prompt_embeds.dim() != 2:
        raise ValueError(f"Expected prompt_embeds rank 2, got {prompt_embeds.dim()}")
    if prompt_seq_len is None:
        raise ValueError("Cache payload is missing prompt_seq_len.")
    seq_len = int(prompt_seq_len)
    if seq_len < 1 or seq_len > prompt_embeds.shape[0]:
        raise ValueError(
            f"prompt_seq_len {seq_len} is out of range for prompt_embeds with shape {list(prompt_embeds.shape)}"
        )
    return [prompt_embeds[:seq_len].to(device=device, dtype=prompt_embeds.dtype)]


def validate_cache_payload_shapes(
    pipeline,
    args,
    payload: Dict[str, Any],
    src_latents: torch.Tensor,
    target_anchor_latents: torch.Tensor,
):
    if src_latents.shape[0] != 1:
        raise ValueError(f"Expected src_latents batch size 1, got shape {list(src_latents.shape)}")
    if target_anchor_latents.shape[0] != src_latents.shape[0]:
        raise ValueError(
            f"src/tgt latent batch sizes differ: {list(src_latents.shape)} vs {list(target_anchor_latents.shape)}"
        )
    if target_anchor_latents.shape[2] < 1:
        raise ValueError("Cache payload tgt_latents has no target anchor latent frames.")
    if src_latents.shape[1] != target_anchor_latents.shape[1]:
        raise ValueError(
            f"src/tgt latent channel mismatch: {src_latents.shape[1]} vs {target_anchor_latents.shape[1]}"
        )
    if src_latents.shape[3:] != target_anchor_latents.shape[3:]:
        raise ValueError(
            f"src/tgt latent spatial mismatch: {list(src_latents.shape[3:])} vs {list(target_anchor_latents.shape[3:])}"
        )

    for field_name in ("src_latents", "tgt_latents", "prompt_embeds", "prompt_seq_len"):
        if field_name not in payload:
            raise ValueError(f"Cache payload is missing required field: {field_name}")

    expected_source_latents, expected_ground_latents, expected_target_latents, _ = compute_segment_latent_counts(
        pipeline,
        args,
    )
    if src_latents.shape[2] < expected_source_latents:
        raise ValueError(
            f"src_latents only has {src_latents.shape[2]} frames, expected at least {expected_source_latents}"
        )
    if target_anchor_latents.shape[2] < 1:
        raise ValueError("Cache payload target anchor is empty.")
    return {
        "expected_source_latent_frames": int(expected_source_latents),
        "expected_ground_latent_frames": int(expected_ground_latents),
        "expected_target_latent_frames": int(expected_target_latents),
    }


def load_manifest(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    if not isinstance(manifest, list):
        raise ValueError(f"Expected list manifest at {path}")
    return manifest


def select_work_items(args, manifest: List[Dict[str, Any]]) -> List[Tuple[int, Dict[str, Any]]]:
    selected = parse_indices(args.indices)
    if selected is None:
        if args.target_first_latent_dir:
            selected = target_first_latent_indices(args.target_first_latent_dir)
        elif args.legacy_sparse_selection:
            selected = old_handtrack_cache_indices(len(manifest))
        else:
            selected = list(range(len(manifest)))
    start = max(int(args.offset), 0)
    selected = selected[start:]
    if args.limit is not None:
        selected = selected[: max(int(args.limit), 0)]
    for idx in selected:
        if idx < 0 or idx >= len(manifest):
            raise IndexError(f"Cache index out of range: {idx} for manifest len {len(manifest)}")
    return [(idx, manifest[idx]) for idx in selected]


def resolve_cache_file(entry: Dict[str, Any], cached_data_dir: str) -> str:
    cache_path = entry.get("cache_path")
    if not cache_path and "index" in entry:
        cache_path = os.path.join("cache", f"{int(entry['index']):06d}.pt")
    if not cache_path:
        raise ValueError(f"Cache manifest entry is missing cache_path: {entry}")
    if not os.path.isabs(cache_path):
        cache_path = os.path.join(cached_data_dir, cache_path)
    return cache_path


def write_heartbeat(args, rank: int, payload: Dict[str, Any]):
    path = os.path.join(args.output_dir, f"rank_{rank:02d}_heartbeat.json")
    tmp_path = path + ".tmp"
    payload = dict(payload)
    payload["rank"] = int(rank)
    payload["time"] = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp_path, path)


def append_rank_event(args, rank: int, event_name: str, payload: Dict[str, Any]):
    path = os.path.join(args.output_dir, f"rank_{rank:02d}_{event_name}.jsonl")
    record = dict(payload)
    record["rank"] = int(rank)
    record["time"] = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=True) + "\n")


def synchronize_if_cuda(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def ensure_transformer_on_device(pipeline, device, rank: int):
    actual = next(pipeline.transformer.parameters()).device
    if actual != device:
        rank_print(rank, f"transformer moved to {actual}; moving pipeline back to {device}")
        pipeline.to(device=device)


def sample_info(args, sample_id: str, manifest_index: int, cache_path: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "mode": "cache",
        "sample_id": sample_id,
        "manifest_index": int(manifest_index),
        "prompt_text": payload.get("text", ""),
        "cache_path": cache_path,
        "keypoint_source": payload.get("keypoint_source", ""),
        "target_anchor_source": "cached_tgt_latents_first",
        "source_latent_recipe": "cached_src_latents+random_ground+cached_target_first_latent+random_target_tail",
        "cached_prompt_embeds": bool(
            torch.is_tensor(payload.get("prompt_embeds")) and payload.get("prompt_seq_len") is not None
        ),
        "generation_args": {
            "num_frames": int(args.num_frames),
            "source_frames": int(args.source_frames),
            "reasoning_frames": int(args.reasoning_frames),
            "height": int(args.height),
            "width": int(args.width),
            "num_inference_steps": int(args.num_inference_steps),
            "shift": int(args.shift),
            "guidance_scale": float(args.guidance_scale),
            "repeat_rope": bool(args.repeat_rope),
            "rope_segment_gap": int(args.rope_segment_gap),
            "future_prediction_mode": bool(args.future_prediction_mode),
            "source_condition_latents": int(args.source_condition_latents),
            "use_motion_transfer_temporal_positions": bool(args.use_motion_transfer_temporal_positions),
            "motion_transfer_temporal_index_mode": args.motion_transfer_temporal_index_mode,
            "triplet_attention_mode": args.triplet_attention_mode,
            "no_flow_reasoning": bool(args.no_flow_reasoning),
            "include_source_in_cot_output": bool(args.include_source_in_cot_output),
            "legacy_sparse_selection": bool(args.legacy_sparse_selection),
        },
    }


def run_cache_sample(pipeline, args, rank: int, device, generator, manifest_index: int, entry: Dict[str, Any]) -> bool:
    sample_id = entry.get("sample_id") or f"cache_{manifest_index:06d}"
    paths = output_paths(args.output_dir, sample_id)
    if not args.overwrite and is_complete(paths):
        rank_print(rank, f"skip existing {sample_id}")
        return False

    started_at = time.time()
    cache_path = resolve_cache_file(entry, args.cached_data_dir)
    write_heartbeat(args, rank, {"phase": "load_cache", "sample_id": sample_id, "manifest_index": manifest_index})
    try:
        payload = torch.load(cache_path, map_location="cpu")
    except FileNotFoundError:
        reason = f"missing cache file: {cache_path}"
        rank_print(rank, f"skip {sample_id}: {reason}")
        write_heartbeat(
            args,
            rank,
            {
                "phase": "skip_missing_input",
                "sample_id": sample_id,
                "manifest_index": manifest_index,
                "cache_path": cache_path,
                "reason": reason,
            },
        )
        append_rank_event(
            args,
            rank,
            "skipped_samples",
            {
                "sample_id": sample_id,
                "manifest_index": int(manifest_index),
                "cache_path": cache_path,
                "reason": reason,
            },
        )
        return False

    write_heartbeat(args, rank, {"phase": "build_latents", "sample_id": sample_id, "manifest_index": manifest_index})
    src_latents = load_source_latents_from_payload(payload)
    try:
        target_anchor_latents, target_first_latent_path = load_target_anchor_latents(args, manifest_index, payload)
    except FileNotFoundError as exc:
        reason = str(exc)
        rank_print(rank, f"skip {sample_id}: {reason}")
        write_heartbeat(
            args,
            rank,
            {
                "phase": "skip_missing_input",
                "sample_id": sample_id,
                "manifest_index": manifest_index,
                "cache_path": cache_path,
                "reason": reason,
            },
        )
        append_rank_event(
            args,
            rank,
            "skipped_samples",
            {
                "sample_id": sample_id,
                "manifest_index": int(manifest_index),
                "cache_path": cache_path,
                "reason": reason,
            },
        )
        return False
    expected_segment_counts = validate_cache_payload_shapes(pipeline, args, payload, src_latents, target_anchor_latents)
    source_video = torch.zeros((1, 3, args.source_frames, args.height, args.width), dtype=torch.float32)
    other_first_frame = torch.zeros((1, 3, 1, args.height, args.width), dtype=torch.float32)
    latents = build_cache_mode_latents(
        pipeline,
        src_latents,
        other_first_frame,
        args,
        device,
        generator,
        target_anchor_latents=target_anchor_latents,
    )
    prompt_embeds = strict_prompt_embeds_from_payload(payload, device)
    info = sample_info(args, sample_id, manifest_index, cache_path, payload)
    if target_first_latent_path:
        info["target_anchor_source"] = "override_target_first_latent_dir"
        info["target_anchor_override_path"] = target_first_latent_path
        info["source_latent_recipe"] = "cached_src_latents+random_ground+override_target_first_latent+random_target_tail"
    else:
        info["source_latent_recipe"] = "cached_src_latents+random_ground+cached_target_first_latent+random_target_tail"
    info["cached_source_latent_frames"] = int(src_latents.shape[2])
    _, expected_ground_latents, expected_target_latents, _ = compute_segment_latent_counts(pipeline, args)
    info["cached_ground_latent_frames"] = int(expected_ground_latents)
    info["cached_target_anchor_latent_frames"] = int(target_anchor_latents.shape[2])
    info["ground_latent_source"] = "random_reasoning_latents"
    latent_channels = int(src_latents.shape[1])
    latent_h = int(src_latents.shape[3])
    latent_w = int(src_latents.shape[4])
    info["cache_segment_shapes"] = {
        "src_latents": list(src_latents.shape),
        "ground_latents": [1, latent_channels, int(expected_ground_latents), latent_h, latent_w],
        "target_anchor_latents": list(target_anchor_latents.shape),
        "target_latents": [1, latent_channels, int(expected_target_latents), latent_h, latent_w],
        "full_latents": list(latents.shape),
    }
    info.update(expected_segment_counts)
    info["include_source_in_cot_output"] = bool(args.include_source_in_cot_output)

    ensure_transformer_on_device(pipeline, device, rank)
    write_heartbeat(args, rank, {"phase": "pipeline", "sample_id": sample_id, "manifest_index": manifest_index})
    rank_print(rank, f"start inference for {sample_id}")
    with torch.no_grad():
        sample = pipeline(
            video=source_video,
            other_first_frame=other_first_frame,
            prompt=None,
            prompt_embeds=prompt_embeds,
            num_frames=args.num_frames,
            source_frames=args.source_frames,
            reasoning_frames=args.reasoning_frames,
            negative_prompt=negative_prompt,
            height=args.height,
            width=args.width,
            generator=generator,
            guidance_scale=args.guidance_scale,
            num_inference_steps=args.num_inference_steps,
            shift=args.shift,
            latents=latents,
            repeat_rope=args.repeat_rope,
            rope_segment_gap=args.rope_segment_gap,
            future_prediction_mode=args.future_prediction_mode,
            source_condition_latents=args.source_condition_latents,
            use_motion_transfer_temporal_positions=args.use_motion_transfer_temporal_positions,
            motion_transfer_temporal_index_mode=args.motion_transfer_temporal_index_mode,
            include_source_in_cot_output=args.include_source_in_cot_output,
            triplet_attention_mode=args.triplet_attention_mode,
            no_flow_reasoning=args.no_flow_reasoning,
            cot=True,
        )
    synchronize_if_cuda(device)

    write_heartbeat(args, rank, {"phase": "save", "sample_id": sample_id, "manifest_index": manifest_index})
    full_video = sample.videos
    target_frames = max(args.num_frames - args.source_frames - args.reasoning_frames, 1)
    edit_video = full_video[:, :, -target_frames:, :, :]
    save_results(edit_video, paths["edit"], fps)
    save_debug_video(source_video, full_video, paths["debug"], fps)
    info["source_latent_shape"] = to_cpu_serializable_shape(sample.source_latents)
    info["ground_latent_shape"] = to_cpu_serializable_shape(sample.ground_latents)
    info["target_latent_shape"] = to_cpu_serializable_shape(sample.target_latents)
    info["elapsed_sec"] = round(time.time() - started_at, 3)
    save_info(paths, info)

    write_heartbeat(args, rank, {"phase": "done", "sample_id": sample_id, "manifest_index": manifest_index})
    rank_print(rank, f"finished inference for {sample_id} in {info['elapsed_sec']}s")
    return True


def main():
    args = parse_args()
    if args.target_first_latent_dir:
        args.target_first_latent_dir = os.path.abspath(args.target_first_latent_dir)
        if not os.path.isdir(args.target_first_latent_dir):
            raise FileNotFoundError(f"target_first_latent_dir does not exist: {args.target_first_latent_dir}")
    os.makedirs(args.output_dir, exist_ok=True)
    rank, world_size, local_rank = init_distributed()
    device = torch.device(f"cuda:{local_rank}")
    generator = torch.Generator(device=device).manual_seed(args.seed + rank)
    manifest = load_manifest(args.cached_data_meta)
    work_items = select_work_items(args, manifest)
    shard_items = work_items[rank::world_size]

    if rank == 0:
        rank_print(
            rank,
            f"selected_manifest_count={len(work_items)} first_manifest_index={work_items[0][0] if work_items else 'none'} "
            f"last_manifest_index={work_items[-1][0] if work_items else 'none'}",
        )
    rank_print(
        rank,
        f"shard_count={len(shard_items)} first_shard_index={shard_items[0][0] if shard_items else 'none'} "
        f"last_shard_index={shard_items[-1][0] if shard_items else 'none'}",
    )
    pipeline = build_pipeline(args, device, rank)
    pipeline.set_progress_bar_config(disable=not args.show_step_progress)

    progress = tqdm(
        shard_items,
        desc=f"ssv2-cache[gpu{rank}]",
        unit="sample",
        dynamic_ncols=True,
        position=rank,
    )
    try:
        for manifest_index, entry in progress:
            progress.set_postfix_str(f"cache_{manifest_index:06d}")
            run_cache_sample(pipeline, args, rank, device, generator, manifest_index, entry)
            progress.update(0)
    finally:
        progress.close()
        write_heartbeat(args, rank, {"phase": "rank_done", "remaining": 0})
        if dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
