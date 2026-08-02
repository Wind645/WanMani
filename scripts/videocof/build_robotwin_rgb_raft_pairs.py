#!/usr/bin/env python

import argparse
import bisect
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path


DEFAULT_INPUT_ROOT = Path("/mnt/dataset/yumi/wzk/robot_MT/robotwin_data/rgb_raft_dataset_copy")
DEFAULT_OUTPUT_DIR = Path("/mnt/dataset/yumi/wzk/robot_MT/VideoCoF/run_manifests/robotwin_rgb_raft_pairs_10k")
DEFAULT_DATASET_NAME = "RobotWinRGBRaftPairs"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Build VideoCoF triplet metadata from RobotWin rgb/flow task folders."
    )
    parser.add_argument("--input-root", type=Path, default=DEFAULT_INPUT_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--output-json-name", type=str, default="videocof_metadata.json")
    parser.add_argument("--report-name", type=str, default="build_report.json")
    parser.add_argument("--dataset-name", type=str, default=DEFAULT_DATASET_NAME)
    parser.add_argument("--num-pairs", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def read_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def prompt_from_dir_name(dir_name: str) -> str:
    match = re.search(r"_v\d+_(.+)$", dir_name)
    if match is not None:
        return match.group(1).replace("_", " ").strip()
    parts = dir_name.split("_")
    if len(parts) > 1:
        return " ".join(parts[-2:]).strip()
    return dir_name.replace("_", " ").strip()


def safe_slug(text: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", text.strip())
    slug = slug.strip("_")
    return slug or "sample"


def build_case_entry(case_dir: Path):
    rgb_dir = case_dir / "rgb"
    flow_dir = case_dir / "flow"
    if not rgb_dir.is_dir() or not flow_dir.is_dir():
        return None, "skip_missing_rgb_or_flow_dir"

    rgb_files = {path.name: path for path in sorted(rgb_dir.glob("*.mp4"))}
    flow_files = {path.name: path for path in sorted(flow_dir.glob("*.mp4"))}
    shared_names = sorted(set(rgb_files) & set(flow_files))
    if len(shared_names) < 2:
        return None, "skip_shared_videos_lt2"

    meta_path = case_dir / "meta.json"
    meta = {}
    if meta_path.is_file():
        loaded = read_json(meta_path)
        if isinstance(loaded, dict):
            meta = loaded

    sample_meta_by_name = {}
    for sample in meta.get("samples", []):
        if not isinstance(sample, dict):
            continue
        rgb_rel = sample.get("rgb")
        if isinstance(rgb_rel, str) and rgb_rel:
            sample_meta_by_name[Path(rgb_rel).name] = sample

    prompt = prompt_from_dir_name(case_dir.name)
    prompt_source = "directory_name"
    if not prompt:
        caption = meta.get("caption")
        task = meta.get("task")
        fallback = caption if isinstance(caption, str) and caption.strip() else task
        if isinstance(fallback, str) and fallback.strip():
            prompt = fallback.replace("_", " ").strip()
            prompt_source = "meta_fallback"
    if not prompt:
        return None, "skip_missing_prompt"

    task_name = meta.get("task")
    if not isinstance(task_name, str) or not task_name.strip():
        task_name = prompt.replace(" ", "_")

    samples = []
    for shared_name in shared_names:
        sample_meta = sample_meta_by_name.get(shared_name, {})
        variant = sample_meta.get("variant")
        episode = sample_meta.get("episode")
        sample_id = sample_meta.get("id")
        if not isinstance(sample_id, str) or not sample_id.strip():
            sample_id = Path(shared_name).stem
        samples.append(
            {
                "file_name": shared_name,
                "sample_id": sample_id,
                "variant": variant if isinstance(variant, str) else "",
                "episode": int(episode) if isinstance(episode, int) else None,
                "rgb_path": str(rgb_files[shared_name].resolve()),
                "flow_path": str(flow_files[shared_name].resolve()),
            }
        )

    return {
        "case_group_id": case_dir.name,
        "case_dir": str(case_dir.resolve()),
        "dataset_group": meta.get("dataset_group", ""),
        "task": task_name.strip(),
        "caption": str(meta.get("caption", "") or "").strip(),
        "prompt": prompt,
        "prompt_source": prompt_source,
        "samples": samples,
    }, None


def load_valid_cases(input_root: Path):
    stats = Counter()
    cases = []
    for case_dir in sorted(path for path in input_root.iterdir() if path.is_dir()):
        case_entry, reason = build_case_entry(case_dir)
        if case_entry is None:
            stats[reason] += 1
            continue
        cases.append(case_entry)
        stats["kept_cases"] += 1
        stats["kept_videos"] += len(case_entry["samples"])
    return cases, stats


def pair_count_for_group(size: int) -> int:
    return size * (size - 1)


def offset_to_ordered_pair(group_size: int, offset: int):
    source_idx = offset // (group_size - 1)
    target_offset = offset % (group_size - 1)
    target_idx = target_offset if target_offset < source_idx else target_offset + 1
    return source_idx, target_idx


def sample_pair_specs(cases, num_pairs: int, seed: int):
    valid_cases = [case for case in cases if len(case["samples"]) >= 2]
    if not valid_cases:
        raise ValueError("No valid RobotWin task folders with at least two shared rgb/flow videos were found.")

    pair_counts = [pair_count_for_group(len(case["samples"])) for case in valid_cases]
    total_possible_pairs = sum(pair_counts)
    if total_possible_pairs == 0:
        raise ValueError("No ordered pairs can be formed from the discovered RobotWin task folders.")

    requested_pairs = min(max(int(num_pairs), 0), total_possible_pairs)
    rng = random.Random(seed)
    global_pair_indices = rng.sample(range(total_possible_pairs), requested_pairs)
    global_pair_indices.sort()

    cumulative = []
    running = 0
    for count in pair_counts:
        running += count
        cumulative.append(running)

    pair_specs = []
    for global_pair_index in global_pair_indices:
        group_position = bisect.bisect_right(cumulative, global_pair_index)
        group_start = 0 if group_position == 0 else cumulative[group_position - 1]
        local_offset = global_pair_index - group_start
        case = valid_cases[group_position]
        source_idx, target_idx = offset_to_ordered_pair(len(case["samples"]), local_offset)
        pair_specs.append(
            {
                "case": case,
                "source": case["samples"][source_idx],
                "target": case["samples"][target_idx],
            }
        )
    return pair_specs, total_possible_pairs


def build_pair_row(pair_index: int, pair_spec: dict, dataset_name: str):
    case = pair_spec["case"]
    source = pair_spec["source"]
    target = pair_spec["target"]
    task_slug = safe_slug(case["task"])
    sample_id = (
        f"{pair_index:05d}__{task_slug}"
        f"__{safe_slug(source['sample_id'])}__to__{safe_slug(target['sample_id'])}"
    )
    prompt = case["prompt"]
    caption = case["caption"] or prompt
    return {
        "type": "video",
        "dataset": dataset_name,
        "sample_id": sample_id,
        "pair_index": pair_index,
        "case_group_id": case["case_group_id"],
        "case_dir": case["case_dir"],
        "dataset_group": case["dataset_group"],
        "task": case["task"],
        "caption": caption,
        "prompt_source": case["prompt_source"],
        "prompt": prompt,
        "text": prompt,
        "edit_instruction": prompt,
        "instruction": prompt,
        "other_prompt": prompt,
        "other_text": prompt,
        "other_edit_instruction": prompt,
        "source_prompt": prompt,
        "source_text": prompt,
        "source_edit_instruction": prompt,
        "original_video": source["rgb_path"],
        "grounded_video": target["flow_path"],
        "ground_video": target["flow_path"],
        "edited_video": target["rgb_path"],
        "source_sample_id": source["sample_id"],
        "target_sample_id": target["sample_id"],
        "source_variant": source["variant"],
        "target_variant": target["variant"],
        "source_episode": source["episode"],
        "target_episode": target["episode"],
        "source_file_name": source["file_name"],
        "target_file_name": target["file_name"],
        "notes": "source=task rgb source clip, grounded=target clip optical flow, target=task rgb target clip",
    }


def main():
    args = parse_args()
    if not args.input_root.is_dir():
        raise FileNotFoundError(f"Input root does not exist: {args.input_root}")

    cases, stats = load_valid_cases(args.input_root)
    pair_specs, total_possible_pairs = sample_pair_specs(cases, args.num_pairs, args.seed)
    rows = [build_pair_row(pair_index, pair_spec, dataset_name=args.dataset_name) for pair_index, pair_spec in enumerate(pair_specs)]

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = output_dir / args.output_json_name
    report_path = output_dir / args.report_name

    case_counter = defaultdict(int)
    task_counter = Counter()
    for row in rows:
        case_counter[row["case_group_id"]] += 1
        task_counter[row["task"]] += 1

    report = {
        "input_root": str(args.input_root),
        "output_metadata": str(metadata_path),
        "dataset_name": args.dataset_name,
        "requested_pairs": int(args.num_pairs),
        "written_pairs": len(rows),
        "seed": int(args.seed),
        "valid_case_count": len(cases),
        "total_possible_ordered_pairs": int(total_possible_pairs),
        "stats": dict(stats),
        "top_cases_by_selected_pairs": sorted(case_counter.items(), key=lambda item: (-item[1], item[0]))[:20],
        "top_tasks_by_selected_pairs": task_counter.most_common(20),
    }

    write_json(metadata_path, rows)
    write_json(report_path, report)

    print(f"Wrote {len(rows)} pair rows to {metadata_path}")
    print(f"Wrote build report to {report_path}")
    print(f"Valid cases: {len(cases)}")
    print(f"Total possible ordered pairs: {total_possible_pairs}")


if __name__ == "__main__":
    main()
