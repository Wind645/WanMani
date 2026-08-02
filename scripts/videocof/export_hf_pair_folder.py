#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import shutil
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from typing import Any


DEFAULT_OUTPUT_ROOT = Path("/mnt/dataset/yumi/wzk/robot_MT/VideoCoF/hf_upload_videocof_pairs")
DEFAULT_BRIDGEV2_METADATA = Path(
    "/mnt/dataset/yumi/wzk/robot_MT/bridgev2/videocof_action_direction_sequence_pairs_10k/videocof_metadata.json"
)
DEFAULT_SSV2_PAIR_ROOT = Path(
    "/mnt/dataset/yumi/wzk/robot_MT/ssv2/cleaned_easy_templates_v1_h264_motion25_pairs"
)
DEFAULT_SSV2_MANIFEST = DEFAULT_SSV2_PAIR_ROOT / "manifest.json"
DEFAULT_SSV2_METADATA = DEFAULT_SSV2_PAIR_ROOT / "videocof_ssv2_template_pairs_10k" / "videocof_metadata.json"
DEFAULT_SSV2_TARGET_PAIRS = 10000
DEFAULT_SSV2_SEED = 20260622


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Create a Hugging Face upload-friendly pair folder using softlinks. "
            "Each sample contains src.mp4, tgt.mp4, tgt_raft_flow.mp4, and prompt.txt."
        )
    )
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--bridgev2-metadata", type=Path, default=DEFAULT_BRIDGEV2_METADATA)
    parser.add_argument("--ssv2-pair-root", type=Path, default=DEFAULT_SSV2_PAIR_ROOT)
    parser.add_argument("--ssv2-manifest", type=Path, default=DEFAULT_SSV2_MANIFEST)
    parser.add_argument("--ssv2-metadata", type=Path, default=DEFAULT_SSV2_METADATA)
    parser.add_argument("--ssv2-target-pairs", type=int, default=DEFAULT_SSV2_TARGET_PAIRS)
    parser.add_argument("--ssv2-seed", type=int, default=DEFAULT_SSV2_SEED)
    return parser.parse_args()


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        handle.write(text)


def ensure_clean_dir(path: Path, overwrite: bool) -> None:
    if path.exists():
        if not overwrite:
            raise FileExistsError(f"{path} already exists. Use --overwrite to rebuild it.")
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def ensure_symlink(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    relative_src = os.path.relpath(src, dst.parent)
    dst.symlink_to(relative_src)


def require_file(path_value: str | None, label: str, sample_id: str) -> Path:
    if not path_value:
        raise ValueError(f"{sample_id} is missing required path for {label}")
    path = Path(path_value)
    if not path.is_file():
        raise FileNotFoundError(f"{sample_id} {label} not found: {path}")
    return path


def resolve_prompt(entry: dict[str, Any], sample_id: str) -> str:
    for key in (
        "prompt",
        "text",
        "edit_instruction",
        "other_prompt",
        "other_text",
        "other_edit_instruction",
    ):
        value = entry.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    raise ValueError(f"{sample_id} is missing a usable prompt field")


def quota_by_template(candidate_counts: dict[str, int], target_pairs: int) -> dict[str, int]:
    templates = sorted(candidate_counts)
    total_candidates = sum(candidate_counts.values())
    if target_pairs > total_candidates:
        raise ValueError(
            f"Requested {target_pairs} SSV2 pairs but only {total_candidates} unique within-template pairs exist."
        )
    template_count = len(templates)
    base = target_pairs // template_count
    remainder = target_pairs % template_count
    quotas: dict[str, int] = {}
    for idx, template in enumerate(templates):
        quota = base + (1 if idx < remainder else 0)
        if quota > candidate_counts[template]:
            raise ValueError(
                f"Template '{template}' only has {candidate_counts[template]} candidate pairs, cannot satisfy quota {quota}."
            )
        quotas[template] = quota
    return quotas


def build_ssv2_pair_entry(
    pair_index: int,
    source_row: dict[str, Any],
    target_row: dict[str, Any],
    pair_root: Path,
) -> dict[str, Any]:
    template = str(source_row["template"])
    template_dir = Path(str(source_row["source_clip"])).parts[1]
    source_video_id = str(source_row["video_id"])
    target_video_id = str(target_row["video_id"])
    sample_id = f"{pair_index:05d}__{template_dir}__{source_video_id}__to__{target_video_id}"
    prompt = str(target_row["label"])
    source_label = str(source_row["label"])
    target_label = str(target_row["label"])
    source_clip = str((pair_root / source_row["source_clip"]).resolve())
    target_clip = str((pair_root / target_row["source_clip"]).resolve())
    target_flow_clip = str((pair_root / target_row["flow_clip"]).resolve())
    return {
        "type": "video",
        "dataset": "SSV2Motion25TemplatePairs",
        "sample_id": sample_id,
        "pair_index": pair_index,
        "template": template,
        "template_dir": template_dir,
        "source_video_id": source_video_id,
        "target_video_id": target_video_id,
        "source_label": source_label,
        "target_label": target_label,
        "prompt": prompt,
        "text": prompt,
        "edit_instruction": prompt,
        "other_prompt": prompt,
        "other_text": prompt,
        "other_edit_instruction": prompt,
        "source_prompt": source_label,
        "source_text": source_label,
        "source_edit_instruction": source_label,
        "original_video": source_clip,
        "grounded_video": target_flow_clip,
        "ground_video": target_flow_clip,
        "edited_video": target_clip,
        "source_selection_rank": int(source_row["selection_rank"]),
        "target_selection_rank": int(target_row["selection_rank"]),
        "source_sample_stride": int(source_row["sample_stride"]),
        "target_sample_stride": int(target_row["sample_stride"]),
        "source_pair_dir": str((pair_root / source_row["pair_dir"]).resolve()),
        "target_pair_dir": str((pair_root / target_row["pair_dir"]).resolve()),
        "notes": "source=pair first video, grounded=pair second video's optical flow, target=pair second video",
    }


def build_ssv2_pairs_from_manifest(
    manifest_rows: list[dict[str, Any]],
    pair_root: Path,
    target_pairs: int,
    seed: int,
) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in manifest_rows:
        grouped[str(row["template"])].append(row)

    candidate_counts = {
        template: len(items) * (len(items) - 1) // 2 for template, items in grouped.items()
    }
    quotas = quota_by_template(candidate_counts, target_pairs)
    rng = random.Random(seed)

    selected_pairs: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
    for template in sorted(grouped):
        items = sorted(grouped[template], key=lambda row: int(row["selection_rank"]))
        candidates = list(combinations(items, 2))
        rng.shuffle(candidates)
        chosen = candidates[: quotas[template]]
        for left, right in chosen:
            if rng.random() < 0.5:
                source_row, target_row = left, right
            else:
                source_row, target_row = right, left
            selected_pairs.append((template, source_row, target_row))

    rng.shuffle(selected_pairs)

    entries: list[dict[str, Any]] = []
    seen_unordered: set[tuple[str, tuple[str, str]]] = set()
    for pair_index, (template, source_row, target_row) in enumerate(selected_pairs):
        src_id = str(source_row["video_id"])
        tgt_id = str(target_row["video_id"])
        unordered_key = (template, tuple(sorted((src_id, tgt_id))))
        if unordered_key in seen_unordered:
            raise RuntimeError(f"Duplicate unordered SSV2 pair generated: {unordered_key}")
        seen_unordered.add(unordered_key)
        entries.append(build_ssv2_pair_entry(pair_index, source_row, target_row, pair_root=pair_root))
    return entries


def load_ssv2_entries(args: argparse.Namespace) -> tuple[list[dict[str, Any]], str]:
    if args.ssv2_metadata.is_file() and args.ssv2_metadata.stat().st_size > 0:
        rows = read_json(args.ssv2_metadata)
        if isinstance(rows, list) and rows:
            return rows, "existing_metadata"
    manifest_rows = read_json(args.ssv2_manifest)
    if not isinstance(manifest_rows, list):
        raise TypeError(f"Expected list manifest at {args.ssv2_manifest}")
    return build_ssv2_pairs_from_manifest(
        manifest_rows=manifest_rows,
        pair_root=args.ssv2_pair_root,
        target_pairs=args.ssv2_target_pairs,
        seed=args.ssv2_seed,
    ), "rebuilt_from_manifest"


def export_dataset(dataset_name: str, rows: list[dict[str, Any]], output_root: Path) -> dict[str, Any]:
    dataset_dir = output_root / dataset_name
    samples_dir = dataset_dir / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)

    manifest_rows: list[dict[str, Any]] = []
    missing_rows: list[dict[str, Any]] = []
    prompt_count = 0

    for idx, row in enumerate(rows):
        sample_id = str(row.get("sample_id") or f"{idx:06d}")
        try:
            src_path = require_file(row.get("original_video"), "src", sample_id)
            flow_path = require_file(
                row.get("grounded_video") or row.get("ground_video"),
                "tgt_raft_flow",
                sample_id,
            )
            tgt_path = require_file(row.get("edited_video"), "tgt", sample_id)
            prompt = resolve_prompt(row, sample_id)
        except Exception as exc:
            missing_rows.append(
                {
                    "dataset": dataset_name,
                    "index": idx,
                    "sample_id": sample_id,
                    "error": str(exc),
                    "original_video": row.get("original_video"),
                    "grounded_video": row.get("grounded_video", row.get("ground_video")),
                    "edited_video": row.get("edited_video"),
                }
            )
            continue

        sample_dir = samples_dir / sample_id
        sample_dir.mkdir(parents=True, exist_ok=True)

        src_link = sample_dir / "src.mp4"
        tgt_link = sample_dir / "tgt.mp4"
        flow_link = sample_dir / "tgt_raft_flow.mp4"
        prompt_path = sample_dir / "prompt.txt"
        metadata_path = sample_dir / "metadata.json"

        ensure_symlink(src_path, src_link)
        ensure_symlink(tgt_path, tgt_link)
        ensure_symlink(flow_path, flow_link)
        write_text(prompt_path, prompt + "\n")
        prompt_count += 1

        sample_metadata = {
            "dataset": dataset_name,
            "sample_id": sample_id,
            "prompt": prompt,
            "src": str(src_path),
            "tgt": str(tgt_path),
            "tgt_raft_flow": str(flow_path),
            "source_prompt": row.get("source_prompt", row.get("source_text", "")),
            "raw_metadata": row,
        }
        write_json(metadata_path, sample_metadata)

        relative_dir = sample_dir.relative_to(dataset_dir)
        manifest_rows.append(
            {
                "dataset": dataset_name,
                "sample_id": sample_id,
                "prompt": prompt,
                "src_path": str(relative_dir / "src.mp4"),
                "tgt_path": str(relative_dir / "tgt.mp4"),
                "tgt_raft_flow_path": str(relative_dir / "tgt_raft_flow.mp4"),
                "prompt_path": str(relative_dir / "prompt.txt"),
                "metadata_path": str(relative_dir / "metadata.json"),
                "src_original_path": str(src_path),
                "tgt_original_path": str(tgt_path),
                "tgt_raft_flow_original_path": str(flow_path),
            }
        )

        if (idx + 1) % 1000 == 0:
            print(
                f"[{dataset_name}] scanned {idx + 1}/{len(rows)} "
                f"(exported={len(manifest_rows)}, missing={len(missing_rows)})"
            )

    write_jsonl(dataset_dir / "metadata.jsonl", manifest_rows)
    write_json(dataset_dir / "metadata.json", manifest_rows)
    write_csv(
        dataset_dir / "index.csv",
        manifest_rows,
        fieldnames=[
            "dataset",
            "sample_id",
            "prompt",
            "src_path",
            "tgt_path",
            "tgt_raft_flow_path",
            "prompt_path",
            "metadata_path",
            "src_original_path",
            "tgt_original_path",
            "tgt_raft_flow_original_path",
        ],
    )
    if missing_rows:
        write_jsonl(dataset_dir / "missing.jsonl", missing_rows)
        write_json(dataset_dir / "missing.json", missing_rows)

    summary = {
        "dataset": dataset_name,
        "input_count": len(rows),
        "exported_count": len(manifest_rows),
        "missing_count": len(missing_rows),
        "prompt_count": prompt_count,
        "output_dir": str(dataset_dir),
    }
    write_json(dataset_dir / "summary.json", summary)
    return {"summary": summary, "manifest_rows": manifest_rows, "missing_rows": missing_rows}


def write_readme(path: Path) -> None:
    content = """# VideoCoF Pair Upload Folder

This folder is organized for inspection and repackaging.

Per dataset:
- `samples/<sample_id>/src.mp4`
- `samples/<sample_id>/tgt.mp4`
- `samples/<sample_id>/tgt_raft_flow.mp4`
- `samples/<sample_id>/prompt.txt`
- `samples/<sample_id>/metadata.json`

Dataset-level files:
- `metadata.jsonl`
- `metadata.json`
- `index.csv`
- `summary.json`

Media files are softlinks back to the original dataset files.
"""
    write_text(path, content)


def main() -> int:
    args = parse_args()
    ensure_clean_dir(args.output_root, overwrite=args.overwrite)

    bridge_rows = read_json(args.bridgev2_metadata)
    if not isinstance(bridge_rows, list):
        raise TypeError(f"Expected list metadata at {args.bridgev2_metadata}")

    ssv2_rows, ssv2_source = load_ssv2_entries(args)

    write_readme(args.output_root / "README.md")

    bridge_export = export_dataset("bridgev2", bridge_rows, args.output_root)
    ssv2_export = export_dataset("ssv2", ssv2_rows, args.output_root)

    combined_rows = bridge_export["manifest_rows"] + ssv2_export["manifest_rows"]
    write_jsonl(args.output_root / "metadata.jsonl", combined_rows)
    write_json(
        args.output_root / "summary.json",
        {
            "output_root": str(args.output_root),
            "datasets": [
                bridge_export["summary"],
                {**ssv2_export["summary"], "source_mode": ssv2_source},
            ],
            "total_exported_samples": len(combined_rows),
            "total_missing_samples": len(bridge_export["missing_rows"]) + len(ssv2_export["missing_rows"]),
            "ssv2_source_mode": ssv2_source,
        },
    )

    print(
        json.dumps(
            {
                "output_root": str(args.output_root),
                "bridgev2_input_samples": len(bridge_rows),
                "bridgev2_exported_samples": bridge_export["summary"]["exported_count"],
                "bridgev2_missing_samples": bridge_export["summary"]["missing_count"],
                "ssv2_input_samples": len(ssv2_rows),
                "ssv2_exported_samples": ssv2_export["summary"]["exported_count"],
                "ssv2_missing_samples": ssv2_export["summary"]["missing_count"],
                "ssv2_source_mode": ssv2_source,
                "total_exported_samples": len(combined_rows),
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
