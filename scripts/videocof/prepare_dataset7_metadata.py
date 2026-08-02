#!/usr/bin/env python3

import argparse
import json
from pathlib import Path


DATASET_SPECS = (
    ("Human2Robot", "Human2Robot"),
    ("EPIC-KITCHENS", "EPIC-KITCHENS"),
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate VideoCoF triplet metadata from dataset7 human/robot paired videos."
    )
    parser.add_argument(
        "--dataset7-root",
        type=Path,
        default=Path("dataset7"),
        help="Path to the extracted dataset7 root containing Human2Robot/ and EPIC-KITCHENS/.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory to write metadata JSON files. Defaults to <dataset7-root>/videocof.",
    )
    parser.add_argument(
        "--caption-template",
        type=str,
        default="TODO: replace with an MLLM caption for {dataset}/{sample_id}.",
        help="Placeholder text used for both `text` and `edit_instruction`.",
    )
    parser.add_argument(
        "--data-root-mode",
        choices=("relative", "absolute"),
        default="relative",
        help="Whether video paths inside JSON are relative to --dataset7-root or absolute.",
    )
    return parser.parse_args()


def collect_pairs(dataset_dir: Path):
    human_dir = dataset_dir / "human"
    robot_dir = dataset_dir / "robot"
    if not human_dir.is_dir() or not robot_dir.is_dir():
        raise FileNotFoundError(f"Expected paired folders at {human_dir} and {robot_dir}")

    human_files = {path.name: path for path in human_dir.glob("*.mp4")}
    robot_files = {path.name: path for path in robot_dir.glob("*.mp4")}

    shared_names = sorted(human_files.keys() & robot_files.keys())
    if not shared_names:
        raise ValueError(f"No paired human/robot mp4 files found under {dataset_dir}")

    return shared_names, human_files, robot_files


def load_optional_label(dataset_name: str, robot_video_path: Path):
    if dataset_name != "Human2Robot":
        return None
    txt_path = robot_video_path.with_suffix(".txt")
    if not txt_path.is_file():
        return None
    return txt_path.read_text(encoding="utf-8").strip() or None


def format_path(path: Path, dataset7_root: Path, mode: str):
    if mode == "absolute":
        return str(path.resolve())
    return str(path.relative_to(dataset7_root))


def build_entries(dataset_name: str, dataset_dir: Path, dataset7_root: Path, caption_template: str, data_root_mode: str):
    shared_names, human_files, robot_files = collect_pairs(dataset_dir)
    entries = []

    for idx, name in enumerate(shared_names):
        human_path = human_files[name]
        robot_path = robot_files[name]
        sample_id = Path(name).stem
        placeholder = caption_template.format(dataset=dataset_name, sample_id=sample_id)

        entry = {
            "type": "video",
            "dataset": dataset_name,
            "sample_id": sample_id,
            "pair_index": idx,
            "original_video": format_path(human_path, dataset7_root, data_root_mode),
            "grounded_video": format_path(human_path, dataset7_root, data_root_mode),
            "edited_video": format_path(robot_path, dataset7_root, data_root_mode),
            "edit_instruction": placeholder,
            "text": placeholder,
            "ground_instruction": "TODO: replace with a grounding description.",
            "notes": "Temporary dataset7 placeholder metadata for VideoCoF. Replace captions before training.",
        }

        label = load_optional_label(dataset_name, robot_path)
        if label is not None:
            entry["existing_robot_label"] = label

        entries.append(entry)

    return entries


def write_json(path: Path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=True)


def main():
    args = parse_args()
    dataset7_root = args.dataset7_root.resolve()
    output_dir = args.output_dir.resolve() if args.output_dir else (dataset7_root / "videocof")

    manifests = {}
    combined = []
    summary = {
        "dataset7_root": str(dataset7_root),
        "output_dir": str(output_dir),
        "data_root_mode": args.data_root_mode,
        "caption_template": args.caption_template,
        "datasets": {},
    }

    for dataset_name, output_stem in DATASET_SPECS:
        dataset_dir = dataset7_root / dataset_name
        entries = build_entries(
            dataset_name=dataset_name,
            dataset_dir=dataset_dir,
            dataset7_root=dataset7_root,
            caption_template=args.caption_template,
            data_root_mode=args.data_root_mode,
        )
        manifests[output_stem] = entries
        combined.extend(entries)
        summary["datasets"][dataset_name] = {
            "num_samples": len(entries),
            "metadata_file": f"{output_stem.lower().replace('-', '_')}_metadata.json",
        }

    write_json(output_dir / "human2robot_metadata.json", manifests["Human2Robot"])
    write_json(output_dir / "epic_kitchens_metadata.json", manifests["EPIC-KITCHENS"])
    write_json(output_dir / "dataset7_all_metadata.json", combined)
    write_json(output_dir / "summary.json", summary)

    print(f"Wrote {len(manifests['Human2Robot'])} Human2Robot entries")
    print(f"Wrote {len(manifests['EPIC-KITCHENS'])} EPIC-KITCHENS entries")
    print(f"Wrote {len(combined)} combined entries")
    print(f"Metadata directory: {output_dir}")
    print(f"Use --train_data_dir {dataset7_root} with relative-path manifests.")


if __name__ == "__main__":
    main()
