#!/usr/bin/env python3

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List, Tuple

import torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build pure-cache hybrid pair payloads from browse cache and mixed cache.")
    parser.add_argument("--browse-cache-manifest", type=str, required=True)
    parser.add_argument("--mixed-cache-manifest", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--min-mixed-index", type=int, default=10001)
    parser.add_argument("--odd-only", action="store_true", default=True)
    parser.add_argument(
        "--pairing-mode",
        type=str,
        choices=["zip", "cycle_browse"],
        default="cycle_browse",
        help="`zip` stops at min(len(browse), len(mixed)); `cycle_browse` reuses browse rows cyclically until selected mixed rows are exhausted.",
    )
    parser.add_argument(
        "--max-pairs",
        type=int,
        default=None,
        help="Optional cap on number of browse<->mixed pairs before bidirectional expansion.",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def load_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_payload(cache_path: str) -> Dict[str, object]:
    return torch.load(cache_path, map_location="cpu")


def select_mixed_rows(rows: List[Dict[str, object]], min_index: int, odd_only: bool) -> List[Dict[str, object]]:
    selected: List[Dict[str, object]] = []
    for row in rows:
        index = int(row["index"])
        if index < min_index:
            continue
        if odd_only and index % 2 != 1:
            continue
        selected.append(row)
    return selected


def shape_4d(tensor: torch.Tensor, name: str) -> torch.Tensor:
    if tensor.dim() == 5:
        if tensor.shape[0] != 1:
            raise ValueError(f"{name} expected batch size 1 when rank-5, got {tuple(tensor.shape)}")
        tensor = tensor[0]
    if tensor.dim() != 4:
        raise ValueError(f"{name} expected rank 4/5, got {tuple(tensor.shape)}")
    return tensor


def check_latent_compatibility(src_latents: torch.Tensor, tgt_latents: torch.Tensor, label: str):
    src_latents = shape_4d(src_latents, f"{label}.src_latents")
    tgt_latents = shape_4d(tgt_latents, f"{label}.tgt_latents")
    if src_latents.shape[0] != tgt_latents.shape[0]:
        raise ValueError(f"{label}: latent channel mismatch src={tuple(src_latents.shape)} tgt={tuple(tgt_latents.shape)}")
    if src_latents.shape[2:] != tgt_latents.shape[2:]:
        raise ValueError(f"{label}: latent spatial mismatch src={tuple(src_latents.shape)} tgt={tuple(tgt_latents.shape)}")


def clone_tensor(value):
    return value.clone() if torch.is_tensor(value) else value


def build_pair_payload(
    *,
    src_latents: torch.Tensor,
    tgt_latents: torch.Tensor,
    prompt_embeds: torch.Tensor,
    prompt_seq_len: int,
    text: str,
    source_frames: int,
    reasoning_frames: int,
    target_frames: int,
    metadata: Dict[str, object],
) -> Dict[str, object]:
    payload = {
        "src_latents": clone_tensor(shape_4d(src_latents, "src_latents")),
        "tgt_latents": clone_tensor(shape_4d(tgt_latents, "tgt_latents")[:, :1]),
        "prompt_embeds": clone_tensor(prompt_embeds),
        "prompt_seq_len": int(prompt_seq_len),
        "text": str(text),
        "source_frames": int(source_frames),
        "reasoning_frames": int(reasoning_frames),
        "target_frames": int(target_frames),
    }
    payload.update(metadata)
    return payload


def main() -> int:
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    cache_dir = os.path.join(args.output_dir, "cache")
    os.makedirs(cache_dir, exist_ok=True)

    browse_rows = load_json(args.browse_cache_manifest)
    mixed_rows = load_json(args.mixed_cache_manifest)
    selected_mixed_rows = select_mixed_rows(mixed_rows, min_index=args.min_mixed_index, odd_only=args.odd_only)
    if not browse_rows:
        raise ValueError("browse cache manifest is empty.")
    if not selected_mixed_rows:
        raise ValueError("no mixed cache rows matched the selection rule.")

    if args.pairing_mode == "zip":
        pair_count = min(len(browse_rows), len(selected_mixed_rows))
    else:
        pair_count = len(selected_mixed_rows)
    if args.max_pairs is not None:
        pair_count = min(pair_count, max(int(args.max_pairs), 0))

    manifest_rows: List[Dict[str, object]] = []
    write_index = 0
    for pair_index in range(pair_count):
        browse_index = pair_index if args.pairing_mode == "zip" else pair_index % len(browse_rows)
        browse_row = browse_rows[browse_index]
        mixed_row = selected_mixed_rows[pair_index]
        browse_payload = load_payload(str(browse_row["cache_path"]))
        mixed_payload = load_payload(str(mixed_row["cache_path"]))

        browse_src = shape_4d(browse_payload["src_latents"], "browse.src_latents")
        browse_tgt = shape_4d(browse_payload["tgt_latents"], "browse.tgt_latents")
        mixed_src = shape_4d(mixed_payload["src_latents"], "mixed.src_latents")
        mixed_tgt = shape_4d(mixed_payload["tgt_latents"], "mixed.tgt_latents")

        check_latent_compatibility(browse_src, mixed_tgt[:, :1], f"pair[{pair_index}].browse2cache")
        check_latent_compatibility(mixed_src, browse_tgt[:, :1], f"pair[{pair_index}].cache2browse")

        common_meta = {
            "pair_index": pair_index,
            "browse_index": browse_index,
            "browse_cache_path": str(browse_row["cache_path"]),
            "mixed_cache_path": str(mixed_row["cache_path"]),
            "mixed_manifest_index": int(mixed_row["index"]),
            "mixed_source_dataset": mixed_row.get("source_dataset", ""),
            "browse_video_path": browse_row.get("browse_video_path", ""),
            "browse_meta_path": browse_row.get("browse_meta_path", ""),
        }

        browse2cache_payload = build_pair_payload(
            src_latents=browse_src,
            tgt_latents=mixed_tgt,
            prompt_embeds=mixed_payload["prompt_embeds"],
            prompt_seq_len=int(mixed_payload["prompt_seq_len"]),
            text=str(mixed_payload["text"]),
            source_frames=int(mixed_payload.get("source_frames", 25)),
            reasoning_frames=int(mixed_payload.get("reasoning_frames", 25)),
            target_frames=int(mixed_payload.get("target_frames", 25)),
            metadata={
                **common_meta,
                "hybrid_direction": "browse_source_cache_target_prompt",
                "source_latent_origin": "browse_cache",
                "target_latent_origin": "mixed_cache",
                "prompt_origin": "mixed_cache",
            },
        )
        cache_file = os.path.join(cache_dir, f"{write_index:06d}.pt")
        if not os.path.exists(cache_file) or args.overwrite:
            torch.save(browse2cache_payload, cache_file)
        manifest_rows.append(
            {
                "index": write_index,
                "cache_path": cache_file,
                "source_dataset": "hybrid_browse_cache_zip_gt10000_odd_bidir",
                "hybrid_direction": "browse_source_cache_target_prompt",
                "pair_index": pair_index,
                "mixed_manifest_index": int(mixed_row["index"]),
            }
        )
        write_index += 1

        cache2browse_payload = build_pair_payload(
            src_latents=mixed_src,
            tgt_latents=browse_tgt,
            prompt_embeds=browse_payload["prompt_embeds"],
            prompt_seq_len=int(browse_payload["prompt_seq_len"]),
            text=str(browse_payload["text"]),
            source_frames=int(mixed_payload.get("source_frames", 25)),
            reasoning_frames=int(mixed_payload.get("reasoning_frames", 25)),
            target_frames=int(mixed_payload.get("target_frames", 25)),
            metadata={
                **common_meta,
                "hybrid_direction": "cache_source_browse_target_prompt",
                "source_latent_origin": "mixed_cache",
                "target_latent_origin": "browse_cache",
                "prompt_origin": "browse_cache",
            },
        )
        cache_file = os.path.join(cache_dir, f"{write_index:06d}.pt")
        if not os.path.exists(cache_file) or args.overwrite:
            torch.save(cache2browse_payload, cache_file)
        manifest_rows.append(
            {
                "index": write_index,
                "cache_path": cache_file,
                "source_dataset": "hybrid_browse_cache_zip_gt10000_odd_bidir",
                "hybrid_direction": "cache_source_browse_target_prompt",
                "pair_index": pair_index,
                "mixed_manifest_index": int(mixed_row["index"]),
            }
        )
        write_index += 1

    manifest_path = os.path.join(args.output_dir, "manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest_rows, f, indent=2, ensure_ascii=False)
    summary = {
        "browse_cache_manifest": args.browse_cache_manifest,
        "mixed_cache_manifest": args.mixed_cache_manifest,
        "output_dir": args.output_dir,
        "browse_rows": len(browse_rows),
        "selected_mixed_rows": len(selected_mixed_rows),
        "paired_count": pair_count,
        "written_rows": len(manifest_rows),
        "pairing_mode": args.pairing_mode,
        "max_pairs": args.max_pairs,
        "selection_rule": f"index>={args.min_mixed_index} and odd={args.odd_only}",
    }
    Path(os.path.join(args.output_dir, "summary.json")).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
