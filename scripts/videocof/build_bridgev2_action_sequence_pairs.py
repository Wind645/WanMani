#!/usr/bin/env python

import argparse
import bisect
import json
import random
from collections import Counter, defaultdict
from pathlib import Path


DEFAULT_INPUT_JSON = Path(
    "/mnt/dataset/yumi/wzk/robot_MT/metadata_train_enhance_failure_updated_bridgev2_scripted_raw_h264_grounded.json"
)
DEFAULT_OUTPUT_DIR = Path(
    "/mnt/dataset/yumi/wzk/robot_MT/bridgev2/videocof_action_sequence_pairs_10k"
)
DEFAULT_DATASET_NAME = "BridgeV2ActionSequencePairs"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Build SSV2-style BridgeV2 triplet metadata from same-action-sequence video pairs."
    )
    parser.add_argument("--input-json", type=Path, default=DEFAULT_INPUT_JSON)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--output-json-name", type=str, default="videocof_metadata.json")
    parser.add_argument("--report-name", type=str, default="build_report.json")
    parser.add_argument("--dataset-name", type=str, default=DEFAULT_DATASET_NAME)
    parser.add_argument("--num-pairs", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--group-by",
        type=str,
        choices=("action", "action_direction"),
        default="action",
        help="Pair videos within groups sharing only action_sequence, or both action_sequence and direction_sequence.",
    )
    parser.add_argument(
        "--include-empty-action-sequence",
        action="store_true",
        help="Keep rows whose action_sequence is empty.",
    )
    parser.add_argument(
        "--include-empty-direction-sequence",
        action="store_true",
        help="Only relevant for --group-by=action_direction. Keep rows whose direction_sequence is empty.",
    )
    parser.add_argument(
        "--allow-missing-files",
        action="store_true",
        help="Keep rows even if original_video or grounded_video does not exist on disk.",
    )
    return parser.parse_args()


def load_rows(path: Path):
    with path.open("r", encoding="utf-8") as f:
        rows = json.load(f)
    if not isinstance(rows, list):
        raise ValueError(f"Expected a list in {path}")
    return rows


def normalize_text(row: dict) -> str:
    for key in ("edit_instruction", "text", "prompt", "instruction"):
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def normalize_direction_sequence(row: dict) -> str:
    value = row.get("direction_sequence", "")
    if isinstance(value, str):
        return value.strip()
    return ""


def build_group_key(action_sequence: str, direction_sequence: str, group_by: str):
    if group_by == "action_direction":
        return (action_sequence, direction_sequence)
    return action_sequence


def format_group_label(group_key, group_by: str) -> str:
    if group_by == "action_direction":
        action_sequence, direction_sequence = group_key
        return f"{action_sequence} || {direction_sequence}"
    return str(group_key)


def build_valid_groups(
    rows,
    include_empty_action_sequence: bool,
    include_empty_direction_sequence: bool,
    allow_missing_files: bool,
    group_by: str,
):
    groups = defaultdict(list)
    stats = Counter()

    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            stats["skip_non_dict"] += 1
            continue
        action_sequence = row.get("action_sequence")
        if not isinstance(action_sequence, str):
            stats["skip_missing_action_sequence"] += 1
            continue
        action_sequence = action_sequence.strip()
        if not action_sequence and not include_empty_action_sequence:
            stats["skip_empty_action_sequence"] += 1
            continue
        direction_sequence = normalize_direction_sequence(row)
        if group_by == "action_direction" and not direction_sequence and not include_empty_direction_sequence:
            stats["skip_empty_direction_sequence"] += 1
            continue

        original_video = row.get("original_video")
        grounded_video = row.get("grounded_video", row.get("ground_video"))
        text = normalize_text(row)
        if not isinstance(original_video, str) or not original_video:
            stats["skip_missing_original_video"] += 1
            continue
        if not isinstance(grounded_video, str) or not grounded_video:
            stats["skip_missing_grounded_video"] += 1
            continue
        if not text:
            stats["skip_missing_text"] += 1
            continue
        if not allow_missing_files:
            if not Path(original_video).is_file():
                stats["skip_missing_original_file"] += 1
                continue
            if not Path(grounded_video).is_file():
                stats["skip_missing_grounded_file"] += 1
                continue

        group_key = build_group_key(action_sequence, direction_sequence, group_by)
        groups[group_key].append(
            {
                "row_index": index,
                "action_sequence": action_sequence,
                "direction_sequence": direction_sequence,
                "original_video": original_video,
                "grounded_video": grounded_video,
                "text": text,
                "raw": row,
            }
        )
        stats["kept_rows"] += 1

    filtered_groups = {}
    for group_key, items in groups.items():
        if len(items) < 2:
            stats["skip_groups_lt2"] += 1
            continue
        filtered_groups[group_key] = items
    stats["valid_groups"] = len(filtered_groups)
    return filtered_groups, stats


def pair_count_for_group(size: int) -> int:
    return size * (size - 1)


def offset_to_ordered_pair(group_size: int, offset: int):
    source_idx = offset // (group_size - 1)
    target_offset = offset % (group_size - 1)
    target_idx = target_offset if target_offset < source_idx else target_offset + 1
    return source_idx, target_idx


def sample_pair_specs(groups: dict, num_pairs: int, seed: int, group_by: str):
    group_keys = sorted(groups.keys())
    group_sizes = [len(groups[group_key]) for group_key in group_keys]
    group_pair_counts = [pair_count_for_group(size) for size in group_sizes]
    total_possible_pairs = sum(group_pair_counts)
    if total_possible_pairs == 0:
        raise ValueError("No valid ordered pairs can be formed under the requested grouping rule.")

    requested_pairs = min(max(num_pairs, 0), total_possible_pairs)
    rng = random.Random(seed)
    global_pair_indices = rng.sample(range(total_possible_pairs), requested_pairs)
    global_pair_indices.sort()

    cumulative = []
    running = 0
    for count in group_pair_counts:
        running += count
        cumulative.append(running)

    pair_specs = []
    for global_pair_index in global_pair_indices:
        group_position = bisect.bisect_right(cumulative, global_pair_index)
        group_start = 0 if group_position == 0 else cumulative[group_position - 1]
        local_offset = global_pair_index - group_start
        group_key = group_keys[group_position]
        group_items = groups[group_key]
        source_idx, target_idx = offset_to_ordered_pair(len(group_items), local_offset)
        if group_by == "action_direction":
            action_sequence, direction_sequence = group_key
        else:
            action_sequence = group_key
            direction_sequence = group_items[source_idx].get("direction_sequence", "")
        pair_specs.append(
            {
                "group_key": group_key,
                "action_sequence": action_sequence,
                "direction_sequence": direction_sequence,
                "source": group_items[source_idx],
                "target": group_items[target_idx],
            }
        )
    return pair_specs, total_possible_pairs


def build_pair_row(pair_index: int, pair_spec: dict, dataset_name: str):
    source = pair_spec["source"]
    target = pair_spec["target"]
    source_text = source["text"]
    target_text = target["text"]
    source_traj = Path(source["original_video"]).parent.name
    target_traj = Path(target["original_video"]).parent.name
    source_session = Path(source["original_video"]).parents[3].name
    target_session = Path(target["original_video"]).parents[3].name
    sample_id = (
        f"{pair_index:05d}__{pair_spec['action_sequence'].replace(' ', '_').replace('->', 'to')}"
        f"__{source_session}_{source_traj}__to__{target_session}_{target_traj}"
    )
    return {
        "type": "video",
        "dataset": dataset_name,
        "sample_id": sample_id,
        "pair_index": pair_index,
        "action_sequence": pair_spec["action_sequence"],
        "direction_sequence": pair_spec.get("direction_sequence", ""),
        "source_row_index": source["row_index"],
        "target_row_index": target["row_index"],
        "source_action_sequence": source["action_sequence"],
        "target_action_sequence": target["action_sequence"],
        "source_direction_sequence": source.get("direction_sequence", ""),
        "target_direction_sequence": target.get("direction_sequence", ""),
        "prompt": target_text,
        "text": target_text,
        "edit_instruction": target_text,
        "other_prompt": target_text,
        "other_text": target_text,
        "other_edit_instruction": target_text,
        "source_prompt": source_text,
        "source_text": source_text,
        "source_edit_instruction": source_text,
        "original_video": source["original_video"],
        "grounded_video": target["grounded_video"],
        "ground_video": target["grounded_video"],
        "edited_video": target["original_video"],
        "source_video_dir": str(Path(source["original_video"]).parent),
        "target_video_dir": str(Path(target["original_video"]).parent),
        "notes": "source=pair first video, grounded=pair second video's optical flow, target=pair second video",
    }


def main():
    args = parse_args()
    rows = load_rows(args.input_json)
    groups, stats = build_valid_groups(
        rows,
        include_empty_action_sequence=args.include_empty_action_sequence,
        include_empty_direction_sequence=args.include_empty_direction_sequence,
        allow_missing_files=args.allow_missing_files,
        group_by=args.group_by,
    )
    pair_specs, total_possible_pairs = sample_pair_specs(groups, args.num_pairs, args.seed, args.group_by)
    output_rows = [
        build_pair_row(pair_index=pair_index, pair_spec=pair_spec, dataset_name=args.dataset_name)
        for pair_index, pair_spec in enumerate(pair_specs)
    ]

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    output_json = output_dir / args.output_json_name
    output_json.write_text(json.dumps(output_rows, indent=2, ensure_ascii=False), encoding="utf-8")

    pair_group_counts = Counter(
        format_group_label(pair_spec["group_key"], args.group_by)
        for pair_spec in pair_specs
    )
    report = {
        "input_json": str(args.input_json),
        "output_json": str(output_json),
        "dataset_name": args.dataset_name,
        "group_by": args.group_by,
        "requested_pairs": args.num_pairs,
        "written_pairs": len(output_rows),
        "seed": args.seed,
        "allow_missing_files": bool(args.allow_missing_files),
        "include_empty_action_sequence": bool(args.include_empty_action_sequence),
        "include_empty_direction_sequence": bool(args.include_empty_direction_sequence),
        "valid_groups": len(groups),
        "valid_rows": sum(len(items) for items in groups.values()),
        "total_possible_ordered_pairs": total_possible_pairs,
        "top_pair_group_counts": pair_group_counts.most_common(20),
        "group_sizes": {
            format_group_label(group_key, args.group_by): len(items)
            for group_key, items in sorted(groups.items())
        },
        "filter_stats": dict(stats),
    }
    report_path = output_dir / args.report_name
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(
        json.dumps(
            {
                "input_json": str(args.input_json),
                "output_json": str(output_json),
                "written_pairs": len(output_rows),
                "total_possible_ordered_pairs": total_possible_pairs,
                "valid_groups": len(groups),
                "valid_rows": sum(len(items) for items in groups.values()),
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
