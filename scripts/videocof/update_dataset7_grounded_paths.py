#!/usr/bin/env python3

import argparse
import json
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(
        description="Rewrite VideoCoF dataset7 metadata to use RAFT-generated grounded_video paths."
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        nargs="+",
        required=True,
        help="Metadata JSON files to update in place.",
    )
    parser.add_argument(
        "--dataset-name",
        type=str,
        required=True,
        help="Only update entries whose `dataset` field matches this value.",
    )
    parser.add_argument(
        "--grounded-root",
        type=Path,
        required=True,
        help="Root directory containing grounded videos named <sample_id>.mp4.",
    )
    parser.add_argument(
        "--data-root-mode",
        choices=("relative", "absolute"),
        default="relative",
        help="Whether grounded_video paths written to metadata should be relative to --dataset7-root or absolute.",
    )
    parser.add_argument(
        "--dataset7-root",
        type=Path,
        default=Path("dataset7"),
        help="Required when --data-root-mode=relative.",
    )
    return parser.parse_args()


def to_output_path(grounded_file: Path, dataset7_root: Path, mode: str) -> str:
    if mode == "absolute":
        return str(grounded_file.resolve())
    return str(grounded_file.resolve().relative_to(dataset7_root.resolve()))


def update_entries(entries, dataset_name: str, grounded_root: Path, dataset7_root: Path, data_root_mode: str):
    updated = 0
    missing = []
    for entry in entries:
        if entry.get("dataset") != dataset_name:
            continue
        sample_id = entry.get("sample_id")
        if not sample_id:
            missing.append("<missing-sample-id>")
            continue
        grounded_file = grounded_root / f"{sample_id}.mp4"
        entry["grounded_video"] = to_output_path(grounded_file, dataset7_root, data_root_mode)
        entry["ground_video"] = entry["grounded_video"]
        updated += 1
        if not grounded_file.is_file():
            missing.append(sample_id)
    return updated, missing


def main():
    args = parse_args()
    grounded_root = args.grounded_root.resolve()
    dataset7_root = args.dataset7_root.resolve()

    for metadata_path in args.metadata:
        path = metadata_path.resolve()
        with path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        if not isinstance(payload, list):
            raise ValueError(f"Expected list metadata in {path}")

        updated, missing = update_entries(
            payload,
            dataset_name=args.dataset_name,
            grounded_root=grounded_root,
            dataset7_root=dataset7_root,
            data_root_mode=args.data_root_mode,
        )

        with path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=True)

        print(f"{path}: updated {updated} entries")
        if missing:
            preview = ", ".join(missing[:10])
            suffix = "" if len(missing) <= 10 else f" ... (+{len(missing) - 10} more)"
            print(f"{path}: missing grounded videos for {preview}{suffix}")


if __name__ == "__main__":
    main()
