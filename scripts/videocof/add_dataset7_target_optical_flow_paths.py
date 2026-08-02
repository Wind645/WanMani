#!/usr/bin/env python3

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path


DEFAULT_SOURCE_MANIFEST = Path(
    "/mnt/dataset/yumi/wzk/robot_MT/dataset_ready/videocof_motion_transfer/manifests/"
    "dataset7_all_bidirectional_half_balanced.json"
)
DEFAULT_TRIMMED_MANIFEST = Path(
    "/mnt/dataset/yumi/wzk/robot_MT/dataset_ready/videocof_motion_transfer/"
    "dataset7_half_trim97/manifest.json"
)
DEFAULT_TRIMMED_OUTPUT_ROOT = Path(
    "/mnt/dataset/yumi/wzk/robot_MT/dataset_ready/videocof_motion_transfer/dataset7_half_trim97"
)


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Add a target-video optical-flow path to a completed Dataset7 VideoCoF manifest. "
            "The input manifest is never modified; a new JSON is written to --output-manifest."
        )
    )
    parser.add_argument(
        "--input-manifest",
        type=Path,
        required=True,
        help="Completed manifest JSON to read.",
    )
    parser.add_argument(
        "--output-manifest",
        type=Path,
        required=True,
        help="New manifest JSON to write. Refuses to overwrite unless --overwrite is set.",
    )
    parser.add_argument(
        "--source-manifest",
        type=Path,
        default=DEFAULT_SOURCE_MANIFEST,
        help="Untrimmed bidirectional Dataset7 manifest used to find reverse-pair RAFT outputs.",
    )
    parser.add_argument(
        "--trimmed-manifest",
        type=Path,
        default=DEFAULT_TRIMMED_MANIFEST,
        help="Trimmed Dataset7 manifest whose rows align with --source-manifest.",
    )
    parser.add_argument(
        "--trimmed-output-root",
        type=Path,
        default=DEFAULT_TRIMMED_OUTPUT_ROOT,
        help="Root containing trimmed videos/ where expected target-flow clips are staged.",
    )
    parser.add_argument(
        "--target-flow-key",
        type=str,
        default="target_optical_flow_video",
        help="Key to add for the target video optical-flow clip.",
    )
    parser.add_argument(
        "--allow-missing-target-flow",
        action="store_true",
        help=(
            "Write expected target-flow paths even when the staged clip does not exist. "
            "Without this flag, the script fails if any target-flow clip is missing."
        ),
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow replacing an existing --output-manifest.",
    )
    return parser.parse_args()


def load_json_list(path: Path):
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    if not isinstance(payload, list):
        raise ValueError(f"Expected list JSON at {path}, got {type(payload).__name__}")
    return payload


def stage_relative_path(source_path: str, start_frame: int, end_frame: int) -> Path:
    digest = hashlib.sha1(f"{source_path}|{start_frame}|{end_frame}".encode("utf-8")).hexdigest()
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(source_path).stem)[:80]
    return Path("videos") / digest[:2] / f"{digest}_{stem}_{start_frame:06d}_{end_frame:06d}.mp4"


def required_value(entry, key, row_label):
    value = entry.get(key)
    if value is None or value == "":
        raise ValueError(f"{row_label} is missing required key {key!r}")
    return value


def build_trimmed_row_index(trimmed_entries):
    index = {}
    collisions = 0
    for row_idx, entry in enumerate(trimmed_entries):
        grounded_video = entry.get("grounded_video", entry.get("ground_video"))
        key = (entry.get("original_video"), grounded_video, entry.get("edited_video"))
        if any(value is None for value in key):
            continue
        if key in index:
            collisions += 1
        index[key] = row_idx
    if collisions:
        raise ValueError(f"Trimmed manifest has {collisions} duplicate original/grounded/edited triplets.")
    return index


def build_reverse_flow_index(source_entries):
    reverse_flow = {}
    collisions = 0
    for entry in source_entries:
        original_video = entry.get("original_video")
        edited_video = entry.get("edited_video")
        grounded_video = entry.get("grounded_video", entry.get("ground_video"))
        if not original_video or not edited_video or not grounded_video:
            continue
        key = (original_video, edited_video)
        if key in reverse_flow and reverse_flow[key] != grounded_video:
            collisions += 1
        reverse_flow[key] = grounded_video
    if collisions:
        raise ValueError(f"Source manifest has {collisions} conflicting reverse-flow entries.")
    return reverse_flow


def update_manifest_entries(
    input_entries,
    trimmed_entries,
    source_entries,
    trimmed_output_root: Path,
    target_flow_key: str,
    allow_missing_target_flow: bool,
):
    if len(trimmed_entries) != len(source_entries):
        raise ValueError(
            "Trimmed manifest and source manifest must be aligned and have the same length: "
            f"{len(trimmed_entries)} != {len(source_entries)}"
        )

    trimmed_row_index = build_trimmed_row_index(trimmed_entries)
    reverse_flow_index = build_reverse_flow_index(source_entries)
    updated_entries = []
    missing_target_flow = []
    stats = Counter()

    for input_idx, entry in enumerate(input_entries):
        row_label = f"input row {input_idx}"
        original_video = required_value(entry, "original_video", row_label)
        grounded_video = entry.get("grounded_video", entry.get("ground_video"))
        if not grounded_video:
            raise ValueError(f"{row_label} is missing required key 'grounded_video' or 'ground_video'")
        edited_video = required_value(entry, "edited_video", row_label)

        trimmed_idx = trimmed_row_index.get((original_video, grounded_video, edited_video))
        if trimmed_idx is None:
            raise ValueError(
                f"{row_label} did not match any row in the trimmed manifest by original/grounded/edited paths."
            )

        source_entry = source_entries[trimmed_idx]
        source_original = required_value(source_entry, "original_video", f"source row {trimmed_idx}")
        source_edited = required_value(source_entry, "edited_video", f"source row {trimmed_idx}")
        raw_target_flow = reverse_flow_index.get((source_edited, source_original))
        if raw_target_flow is None:
            raise ValueError(
                f"Could not find reverse-pair grounded_video for source row {trimmed_idx}: "
                f"{source_edited} -> {source_original}"
            )

        start_frame = int(required_value(entry, "trim_edited_video_start_frame", row_label))
        end_frame = int(required_value(entry, "trim_edited_video_end_frame", row_label))
        target_flow_path = (trimmed_output_root / stage_relative_path(raw_target_flow, start_frame, end_frame)).resolve()
        target_flow_exists = target_flow_path.is_file()
        if not target_flow_exists:
            missing_target_flow.append(
                {
                    "input_index": input_idx,
                    "trimmed_index": trimmed_idx,
                    "raw_target_flow": raw_target_flow,
                    "expected_target_flow": str(target_flow_path),
                }
            )

        rewritten = dict(entry)
        rewritten[target_flow_key] = str(target_flow_path)
        rewritten[f"{target_flow_key}_raw_source"] = raw_target_flow
        rewritten[f"{target_flow_key}_strategy"] = "reverse_pair_grounded_video"
        rewritten[f"{target_flow_key}_exists"] = target_flow_exists
        rewritten[f"trim_{target_flow_key}_start_frame"] = start_frame
        rewritten[f"trim_{target_flow_key}_end_frame"] = end_frame
        if "trim_edited_video_source_total_frames" in entry:
            rewritten[f"trim_{target_flow_key}_source_total_frames"] = entry[
                "trim_edited_video_source_total_frames"
            ]
        updated_entries.append(rewritten)
        stats[(entry.get("dataset_name") or entry.get("dataset7_subset") or "<unknown>", target_flow_exists)] += 1

    if missing_target_flow and not allow_missing_target_flow:
        preview = "\n".join(
            f"  input_index={item['input_index']} expected={item['expected_target_flow']}"
            for item in missing_target_flow[:10]
        )
        suffix = "" if len(missing_target_flow) <= 10 else f"\n  ... +{len(missing_target_flow) - 10} more"
        raise FileNotFoundError(
            f"{len(missing_target_flow)} target optical-flow clips are missing. "
            "Generate/stage them first, or rerun with --allow-missing-target-flow.\n"
            f"{preview}{suffix}"
        )

    return updated_entries, stats, missing_target_flow


def main():
    args = parse_args()
    input_manifest = args.input_manifest.resolve()
    output_manifest = args.output_manifest.resolve()
    source_manifest = args.source_manifest.resolve()
    trimmed_manifest = args.trimmed_manifest.resolve()
    trimmed_output_root = args.trimmed_output_root.resolve()

    if output_manifest.exists() and not args.overwrite:
        raise FileExistsError(f"Output manifest already exists: {output_manifest}. Use --overwrite to replace it.")
    if input_manifest == output_manifest:
        raise ValueError("--output-manifest must be different from --input-manifest")

    input_entries = load_json_list(input_manifest)
    trimmed_entries = load_json_list(trimmed_manifest)
    source_entries = load_json_list(source_manifest)

    updated_entries, stats, missing_target_flow = update_manifest_entries(
        input_entries=input_entries,
        trimmed_entries=trimmed_entries,
        source_entries=source_entries,
        trimmed_output_root=trimmed_output_root,
        target_flow_key=args.target_flow_key,
        allow_missing_target_flow=args.allow_missing_target_flow,
    )

    output_manifest.parent.mkdir(parents=True, exist_ok=True)
    with output_manifest.open("w", encoding="utf-8") as f:
        json.dump(updated_entries, f, indent=2, ensure_ascii=False)

    print(f"Wrote: {output_manifest}")
    print(f"Rows: {len(updated_entries)}")
    for (dataset_name, exists), count in sorted(stats.items()):
        status = "exists" if exists else "missing"
        print(f"{dataset_name}: {status}={count}")
    if missing_target_flow:
        print(f"Missing target optical-flow clips recorded: {len(missing_target_flow)}")


if __name__ == "__main__":
    main()
