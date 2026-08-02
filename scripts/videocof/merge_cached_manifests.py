#!/usr/bin/env python

import argparse
import json
import random
from pathlib import Path


DEFAULT_OUTPUT_DIR = Path(
    "/mnt/dataset/yumi/wzk/robot_MT/VideoCoF/output_videocof_cache_ssv2_bridgev2_action_direction_mixed_20k"
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Merge multiple cached-latent manifests into one mixed manifest without copying cache files."
    )
    parser.add_argument(
        "--inputs",
        type=Path,
        nargs="+",
        required=True,
        help="Input manifest.json paths to merge.",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--output-name", type=str, default="manifest.json")
    parser.add_argument("--report-name", type=str, default="merge_report.json")
    parser.add_argument(
        "--order",
        type=str,
        choices=("concat", "round_robin", "shuffle"),
        default="round_robin",
        help="How to mix entries from different manifests before writing the merged manifest.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--verify-files",
        action="store_true",
        help="Check that every resolved cache_path exists before writing output.",
    )
    return parser.parse_args()


def load_manifest(path: Path):
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"Expected list manifest: {path}")
    return data


def resolve_cache_path(manifest_path: Path, entry: dict) -> str:
    cache_path = entry.get("cache_path")
    if not isinstance(cache_path, str) or not cache_path:
        raise ValueError(f"Manifest entry missing cache_path in {manifest_path}")
    path = Path(cache_path)
    if not path.is_absolute():
        path = manifest_path.parent / path
    return str(path.resolve())


def build_source_entries(manifest_path: Path, verify_files: bool):
    manifest = load_manifest(manifest_path)
    source_name = manifest_path.parent.name
    entries = []
    for local_index, entry in enumerate(manifest):
        if not isinstance(entry, dict):
            raise ValueError(f"Non-dict entry at {manifest_path} index {local_index}")
        resolved = resolve_cache_path(manifest_path, entry)
        if verify_files and not Path(resolved).is_file():
            raise FileNotFoundError(f"Missing cache file: {resolved}")
        merged_entry = {
            "index": None,
            "cache_path": resolved,
            "source_manifest": str(manifest_path),
            "source_dataset": source_name,
            "source_index": int(entry.get("index", local_index)),
        }
        entries.append(merged_entry)
    return entries


def round_robin_merge(groups):
    merged = []
    positions = [0] * len(groups)
    remaining = True
    while remaining:
        remaining = False
        for group_index, group in enumerate(groups):
            if positions[group_index] < len(group):
                merged.append(group[positions[group_index]])
                positions[group_index] += 1
                remaining = True
    return merged


def main():
    args = parse_args()
    grouped_entries = [build_source_entries(path, verify_files=args.verify_files) for path in args.inputs]

    if args.order == "concat":
        merged_entries = []
        for group in grouped_entries:
            merged_entries.extend(group)
    elif args.order == "round_robin":
        merged_entries = round_robin_merge(grouped_entries)
    else:
        merged_entries = []
        for group in grouped_entries:
            merged_entries.extend(group)
        random.Random(args.seed).shuffle(merged_entries)

    for merged_index, entry in enumerate(merged_entries):
        entry["index"] = merged_index

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    output_manifest = output_dir / args.output_name
    output_manifest.write_text(json.dumps(merged_entries, indent=2, ensure_ascii=False), encoding="utf-8")

    report = {
        "inputs": [str(path) for path in args.inputs],
        "output_manifest": str(output_manifest),
        "order": args.order,
        "seed": args.seed,
        "verify_files": bool(args.verify_files),
        "merged_entries": len(merged_entries),
        "per_input_counts": {
            str(path): len(group)
            for path, group in zip(args.inputs, grouped_entries)
        },
    }
    report_path = output_dir / args.report_name
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
