#!/usr/bin/env python3

import argparse
import json
from pathlib import Path
from typing import Dict, List

import torch


DEFAULT_BROWSE_ROOT = Path("/mnt/dataset/yumi/wzk/robot_MT/bridge_data_v2_h264_motion25_browse")
DEFAULT_CACHE_MANIFEST = Path(
    "/mnt/dataset/yumi/wzk/robot_MT/VideoCoF/output_videocof_cache_ssv2_bridgev2_action_direction_mixed_20k/manifest.json"
)
DEFAULT_BRIDGEV2_METADATA = Path("/mnt/dataset/yumi/wzk/robot_MT/bridgev2/videocof_action_direction_sequence_pairs_10k/videocof_metadata.json")
DEFAULT_OUTPUT = Path("/mnt/dataset/yumi/wzk/robot_MT/VideoCoF/hybrid_manifests/bridge_browse_cache_zip_gt10000_odd_bidir.jsonl")
BRIDGEV2_DATASET_NAME = "output_videocof_cache_bridgev2_action_direction_sequence_pairs_10k"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build a bidirectional hybrid inference manifest by zipping bridge browse samples with "
            "mixed-cache entries whose manifest index is > 10000 and odd."
        )
    )
    parser.add_argument("--browse-root", type=Path, default=DEFAULT_BROWSE_ROOT)
    parser.add_argument("--cache-manifest", type=Path, default=DEFAULT_CACHE_MANIFEST)
    parser.add_argument("--bridgev2-metadata", type=Path, default=DEFAULT_BRIDGEV2_METADATA)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_trimmed_browse_rows(browse_root: Path) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for item_dir in sorted(path for path in browse_root.iterdir() if path.is_dir()):
        meta_path = item_dir / "meta.json"
        video_path = item_dir / "video.mp4"
        if not meta_path.is_file() or not video_path.exists():
            continue
        meta = load_json(meta_path)
        if meta.get("status") != "trimmed":
            continue
        prompt_path = item_dir / "prompt.txt"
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


def select_cache_rows(cache_manifest_rows: List[Dict[str, object]]) -> List[Dict[str, object]]:
    selected: List[Dict[str, object]] = []
    for row in cache_manifest_rows:
        manifest_index = int(row["index"])
        if manifest_index <= 10000:
            continue
        if manifest_index % 2 != 1:
            continue
        if row.get("source_dataset") != BRIDGEV2_DATASET_NAME:
            continue
        selected.append(row)
    return selected


def resolve_bridgev2_metadata_row(cache_row: Dict[str, object], bridgev2_metadata: List[Dict[str, object]]) -> Dict[str, object]:
    cache_path = Path(str(cache_row["cache_path"]))
    payload = torch.load(cache_path, map_location="cpu")
    metadata_index = int(payload["metadata_index"])
    if metadata_index < 0 or metadata_index >= len(bridgev2_metadata):
        raise IndexError(f"metadata_index out of range: {metadata_index} for cache_path={cache_path}")
    metadata_row = bridgev2_metadata[metadata_index]
    if not isinstance(metadata_row, dict):
        raise ValueError(f"Expected dict metadata row at index {metadata_index}")
    return {
        "cache_path": str(cache_path),
        "cache_manifest_index": int(cache_row["index"]),
        "cache_source_dataset": str(cache_row["source_dataset"]),
        "cache_source_index": int(cache_row.get("source_index", -1)),
        "cache_metadata_index": metadata_index,
        "cache_source_video_path": metadata_row.get("original_video"),
        "cache_target_video_path": metadata_row.get("edited_video"),
        "cache_target_image_path": metadata_row.get("target_first_frame") or metadata_row.get("other_first_frame"),
        "cache_prompt_text": payload.get("text", ""),
        "cache_raw_prompt": metadata_row.get("text") or metadata_row.get("prompt") or "",
    }


def main() -> int:
    args = parse_args()
    if args.output.exists() and not args.overwrite:
        raise FileExistsError(f"Output already exists: {args.output}")

    browse_rows = load_trimmed_browse_rows(args.browse_root)
    cache_manifest_rows = load_json(args.cache_manifest)
    bridgev2_metadata = load_json(args.bridgev2_metadata)

    selected_cache_rows = select_cache_rows(cache_manifest_rows)
    pair_count = min(len(browse_rows), len(selected_cache_rows))
    pairs: List[Dict[str, object]] = []
    for pair_index in range(pair_count):
        browse_row = browse_rows[pair_index]
        cache_row = selected_cache_rows[pair_index]
        cache_info = resolve_bridgev2_metadata_row(cache_row, bridgev2_metadata)

        pairs.append(
            {
                "sample_id": f"hybrid_{pair_index:06d}_browse2cache",
                "mode": "browse_source_cache_target_prompt",
                "pair_index": pair_index,
                **browse_row,
                **cache_info,
            }
        )
        pairs.append(
            {
                "sample_id": f"hybrid_{pair_index:06d}_cache2browse",
                "mode": "cache_source_browse_target_prompt",
                "pair_index": pair_index,
                **browse_row,
                **cache_info,
            }
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        for row in pairs:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary = {
        "browse_root": str(args.browse_root),
        "cache_manifest": str(args.cache_manifest),
        "bridgev2_metadata": str(args.bridgev2_metadata),
        "output": str(args.output),
        "browse_count": len(browse_rows),
        "selected_cache_count": len(selected_cache_rows),
        "paired_count": pair_count,
        "written_rows": len(pairs),
        "selection_rule": "cache index > 10000 and odd",
        "directions": [
            "browse_source_cache_target_prompt",
            "cache_source_browse_target_prompt",
        ],
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
