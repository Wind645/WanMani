#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np


DEFAULT_DATASET7_ROOT = Path("/mnt/dataset/yumi/wzk/robot_MT/dataset7")
DEFAULT_OUTPUT_ROOT = Path("/mnt/dataset/yumi/wzk/robot_MT/VideoCoF/dataset7_human_robot_pairs_i1_25f_10k")

DATASET_SPECS = {
    "Human2Robot": {"selection_policy": "all", "min_frames": 73, "sample_stride": 3},
    "EPIC-KITCHENS": {"selection_policy": "sample", "min_frames": 25, "sample_stride": 1},
}


@dataclass
class PairCandidate:
    start_frame: int
    end_frame: int
    indices: list[int]
    sample_stride: int
    motion_score: float
    active_area: float
    mean_distance: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Prepare dataset7 human/robot bidirectional pair manifests, stage selected raw videos, "
            "and export 25-frame src/flow/tgt triplets scored from target RAFT flow."
        )
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare = subparsers.add_parser("prepare", help="Select 5k shared basenames and stage raw videos for RAFT.")
    prepare.add_argument("--dataset7-root", type=Path, default=DEFAULT_DATASET7_ROOT)
    prepare.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    prepare.add_argument("--selected-basenames", type=int, default=5000)
    prepare.add_argument("--workers", type=int, default=16)
    prepare.add_argument("--seed", type=int, default=20260723)
    prepare.add_argument("--overwrite", action="store_true")

    export = subparsers.add_parser("export", help="Create trimmed H.264 pair folders from staged flow videos.")
    export.add_argument("--dataset7-root", type=Path, default=DEFAULT_DATASET7_ROOT)
    export.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    export.add_argument("--flow-root", type=Path, default=None)
    export.add_argument("--clip-frames", type=int, default=25)
    export.add_argument("--fixed-sample-stride", type=int, default=3)
    export.add_argument("--window-step", type=int, default=1)
    export.add_argument("--score-max-side", type=int, default=160)
    export.add_argument("--white-distance-threshold", type=float, default=0.10)
    export.add_argument("--min-component-ratio", type=float, default=0.002)
    export.add_argument("--min-component-pixels", type=int, default=24)
    export.add_argument("--ffmpeg-threads", type=int, default=1)
    export.add_argument("--export-workers", type=int, default=max(1, min(16, (os.cpu_count() or 8) // 2)))
    export.add_argument("--crf", type=int, default=18)
    export.add_argument("--preset", type=str, default="veryfast")
    export.add_argument("--overwrite", action="store_true")
    export.add_argument("--limit", type=int, default=None)
    return parser.parse_args()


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


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def frame_count(path: Path) -> int:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {path}")
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    if count <= 0:
        raise RuntimeError(f"Video has no readable frames: {path}")
    return count


def load_shared_basenames(dataset7_root: Path, dataset_name: str) -> list[str]:
    human_dir = dataset7_root / dataset_name / "human"
    robot_dir = dataset7_root / dataset_name / "robot"
    if not human_dir.is_dir() or not robot_dir.is_dir():
        raise FileNotFoundError(f"Missing human/robot directories for {dataset_name}")
    human_names = {path.name for path in human_dir.glob("*.mp4")}
    robot_names = {path.name for path in robot_dir.glob("*.mp4")}
    shared = sorted(human_names & robot_names)
    if not shared:
        raise RuntimeError(f"No shared basenames found for {dataset_name}")
    return shared


def choose_basenames(
    dataset7_root: Path,
    selected_basenames: int,
    seed: int,
    workers: int,
) -> dict[str, list[str]]:
    rng = random.Random(seed)
    selected: dict[str, list[str]] = {dataset_name: [] for dataset_name in DATASET_SPECS}
    pools: dict[str, list[str]] = {}

    def qualifying_shared(dataset_name: str, min_frames: int) -> list[str]:
        root = dataset7_root / dataset_name
        shared = load_shared_basenames(dataset7_root, dataset_name)
        if int(min_frames) <= 1:
            return shared
        if dataset_name == "EPIC-KITCHENS":
            return shared if int(min_frames) <= 40 else []
        human_dir = root / "human"
        results: list[str] = []
        with ThreadPoolExecutor(max_workers=max(1, int(workers))) as ex:
            futures = {
                ex.submit(frame_count, human_dir / basename): basename
                for basename in shared
            }
            for fut in as_completed(futures):
                basename = futures[fut]
                try:
                    if int(fut.result()) >= int(min_frames):
                        results.append(basename)
                except Exception:
                    continue
        # robot clips are paired 1:1 with the same basename, so the same frame gate applies.
        return sorted(results)

    for dataset_name, spec in DATASET_SPECS.items():
        pools[dataset_name] = qualifying_shared(dataset_name, int(spec["min_frames"]))

    remaining = int(selected_basenames)

    all_policy_datasets = [name for name, spec in DATASET_SPECS.items() if spec["selection_policy"] == "all"]
    sample_policy_datasets = [name for name, spec in DATASET_SPECS.items() if spec["selection_policy"] != "all"]

    for dataset_name in all_policy_datasets:
        pool = pools[dataset_name]
        if len(pool) >= remaining:
            chosen = sorted(rng.sample(pool, remaining)) if remaining > 0 else []
            selected[dataset_name].extend(chosen)
            remaining = 0
            break
        selected[dataset_name].extend(pool)
        remaining -= len(pool)

    for dataset_name in sample_policy_datasets:
        if remaining <= 0:
            break
        pool = pools[dataset_name]
        take = min(remaining, len(pool))
        if take >= len(pool):
            chosen = pool
        else:
            chosen = sorted(rng.sample(pool, take))
        selected[dataset_name].extend(chosen)
        remaining -= take

    return selected


def pair_prompt(direction: str, dataset_name: str) -> str:
    if direction == "human_to_robot":
        return f"Transfer the human motion to the robot video from {dataset_name}."
    if direction == "robot_to_human":
        return f"Transfer the robot motion to the human video from {dataset_name}."
    raise ValueError(f"Unsupported direction: {direction}")


def build_pair_rows(output_root: Path, selected: dict[str, list[str]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    basename_rows: list[dict[str, Any]] = []
    pair_rows: list[dict[str, Any]] = []
    pair_index = 0
    basename_index = 0

    for dataset_name in ("Human2Robot", "EPIC-KITCHENS"):
        for basename in selected.get(dataset_name, []):
            basename_index += 1
            basename_rows.append(
                {
                    "selection_index": basename_index,
                    "dataset": dataset_name,
                    "basename": basename,
                    "human_rel": f"{dataset_name}/human/{basename}",
                    "robot_rel": f"{dataset_name}/robot/{basename}",
                }
            )
            for direction, src_domain, tgt_domain in (
                ("human_to_robot", "human", "robot"),
                ("robot_to_human", "robot", "human"),
            ):
                pair_index += 1
                src_rel = f"{dataset_name}/{src_domain}/{basename}"
                tgt_rel = f"{dataset_name}/{tgt_domain}/{basename}"
                sample_id = f"{pair_index:05d}__{dataset_name}__{direction}__{Path(basename).stem}"
                pair_rows.append(
                {
                    "pair_index": pair_index,
                    "sample_id": sample_id,
                    "dataset": dataset_name,
                    "basename": basename,
                    "sample_stride": int(DATASET_SPECS[dataset_name]["sample_stride"]),
                    "direction": direction,
                    "source_domain": src_domain,
                    "target_domain": tgt_domain,
                    "src_rel": src_rel,
                        "tgt_rel": tgt_rel,
                        "tgt_flow_rel": tgt_rel,
                        "prompt": pair_prompt(direction, dataset_name),
                        "pair_dir_rel": f"pairs/{pair_index:05d}",
                        "src_name": "src.mp4",
                        "flow_name": "tgt_raft_flow.mp4",
                        "tgt_name": "tgt.mp4",
                    }
                )
    return basename_rows, pair_rows


def command_prepare(args: argparse.Namespace) -> int:
    dataset7_root = args.dataset7_root.resolve()
    output_root = args.output_root.resolve()
    stage_root = output_root / "staging"
    raw_root = stage_root / "raw"

    ensure_clean_dir(output_root, args.overwrite)
    raw_root.mkdir(parents=True, exist_ok=True)

    selected = choose_basenames(
        dataset7_root,
        int(args.selected_basenames),
        int(args.seed),
        int(args.workers),
    )
    basename_rows, pair_rows = build_pair_rows(output_root, selected)

    unique_raw_rels = sorted(
        {
            row["human_rel"]
            for row in basename_rows
        }
        | {
            row["robot_rel"]
            for row in basename_rows
        }
    )
    for rel in unique_raw_rels:
        src = dataset7_root / rel
        if not src.is_file():
            raise FileNotFoundError(f"Missing raw video: {src}")
        ensure_symlink(src, raw_root / rel)

    summary = {
        "dataset7_root": str(dataset7_root),
        "output_root": str(output_root),
        "stage_raw_root": str(raw_root),
        "selected_shared_basenames": len(basename_rows),
        "selected_pairs": len(pair_rows),
        "selected_counts_by_dataset": {dataset: len(rows) for dataset, rows in selected.items()},
        "selected_raw_videos_for_raft": len(unique_raw_rels),
        "min_frames_by_dataset": {dataset: int(spec["min_frames"]) for dataset, spec in DATASET_SPECS.items()},
        "seed": int(args.seed),
        "clip_frames": 25,
        "sample_stride_by_dataset": {dataset: int(spec["sample_stride"]) for dataset, spec in DATASET_SPECS.items()},
        "notes": [
            "Each selected basename appears twice in the pair manifest: human_to_robot and robot_to_human.",
            "RAFT should be computed for all staged raw videos under staging/raw.",
            "Human2Robot uses interval=3 and EPIC-KITCHENS uses interval=1.",
        ],
    }

    write_json(output_root / "selected_basenames.json", basename_rows)
    write_json(output_root / "pair_manifest_pretrim.json", pair_rows)
    write_json(output_root / "prepare_summary.json", summary)
    return 0


def video_meta(path: Path) -> dict[str, float]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {path}")
    meta = {
        "frame_count": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        "fps": float(cap.get(cv2.CAP_PROP_FPS)),
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    }
    cap.release()
    if meta["frame_count"] <= 0:
        raise RuntimeError(f"Video has no readable frames: {path}")
    if not math.isfinite(meta["fps"]) or meta["fps"] <= 0.0:
        meta["fps"] = 10.0
    return meta


def resize_for_score(frame_bgr: np.ndarray, max_side: int) -> np.ndarray:
    h, w = frame_bgr.shape[:2]
    longest = max(h, w)
    if longest <= max_side:
        return frame_bgr
    scale = float(max_side) / float(longest)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(frame_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)


def keep_significant_components(mask: np.ndarray, min_pixels: int) -> np.ndarray:
    if not np.any(mask):
        return mask
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    kept = np.zeros(mask.shape, dtype=bool)
    for label in range(1, num_labels):
        if int(stats[label, cv2.CC_STAT_AREA]) >= min_pixels:
            kept |= labels == label
    return kept


def frame_motion_score(
    frame_bgr: np.ndarray,
    score_max_side: int,
    white_distance_threshold: float,
    min_component_ratio: float,
    min_component_pixels: int,
) -> tuple[float, float, float]:
    frame = resize_for_score(frame_bgr, score_max_side).astype(np.float32)
    dist = np.linalg.norm(255.0 - frame, axis=2) / math.sqrt(3.0 * 255.0 * 255.0)
    mask = dist > white_distance_threshold
    area = int(mask.size)
    min_pixels = max(int(min_component_pixels), int(round(area * float(min_component_ratio))))
    mask = keep_significant_components(mask, min_pixels=min_pixels)
    active_area_ratio = float(mask.mean()) if mask.size else 0.0
    if active_area_ratio <= 0.0:
        return 0.0, 0.0, 0.0
    mean_distance = float(dist[mask].mean())
    score = float(mean_distance * math.sqrt(active_area_ratio))
    return score, active_area_ratio, mean_distance


def score_flow_frames(flow_path: Path, args: argparse.Namespace) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    cap = cv2.VideoCapture(str(flow_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open flow video: {flow_path}")
    scores: list[float] = []
    areas: list[float] = []
    distances: list[float] = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        score, area, distance = frame_motion_score(
            frame,
            score_max_side=int(args.score_max_side),
            white_distance_threshold=float(args.white_distance_threshold),
            min_component_ratio=float(args.min_component_ratio),
            min_component_pixels=int(args.min_component_pixels),
        )
        scores.append(score)
        areas.append(area)
        distances.append(distance)
    cap.release()
    if not scores:
        raise RuntimeError(f"No readable frames in flow video: {flow_path}")
    return (
        np.asarray(scores, dtype=np.float32),
        np.asarray(areas, dtype=np.float32),
        np.asarray(distances, dtype=np.float32),
    )


def choose_best_candidate(
    frame_count: int,
    scores: np.ndarray,
    areas: np.ndarray,
    distances: np.ndarray,
    clip_frames: int,
    fixed_sample_stride: int,
    window_step: int,
) -> PairCandidate:
    if frame_count < clip_frames:
        raise ValueError(f"frame_count={frame_count} < clip_frames={clip_frames}")
    sample_stride = max(1, int(fixed_sample_stride))
    span = (clip_frames - 1) * sample_stride + 1
    if frame_count < span:
        raise ValueError(
            f"frame_count={frame_count} is too short for clip_frames={clip_frames} with stride={sample_stride}"
        )

    best: PairCandidate | None = None
    best_key: tuple[float, float, float, int] | None = None
    for start in range(0, frame_count - span + 1, max(1, int(window_step))):
        indices = [start + i * sample_stride for i in range(clip_frames)]
        idx = np.asarray(indices, dtype=np.int64)
        candidate = PairCandidate(
            start_frame=int(start),
            end_frame=int(indices[-1]),
            indices=indices,
            sample_stride=sample_stride,
            motion_score=float(scores[idx].mean()),
            active_area=float(areas[idx].mean()),
            mean_distance=float(distances[idx].mean()),
        )
        key = (candidate.motion_score, candidate.active_area, candidate.mean_distance, -candidate.start_frame)
        if best is None or key > best_key:
            best = candidate
            best_key = key
    if best is None:
        raise RuntimeError("No valid candidate window found.")
    return best


def build_select_filter(start_frame: int, end_frame: int, sample_stride: int, output_fps: float) -> str:
    if sample_stride <= 1:
        select_expr = f"between(n\\,{int(start_frame)}\\,{int(end_frame)})"
    else:
        select_expr = (
            f"between(n\\,{int(start_frame)}\\,{int(end_frame)})"
            f"*not(mod(n-{int(start_frame)}\\,{int(sample_stride)}))"
        )
    return f"select='{select_expr}',setpts=N/({output_fps:.10f}*TB)"


def encode_trimmed_video(
    source_path: Path,
    output_path: Path,
    start_frame: int,
    end_frame: int,
    sample_stride: int,
    output_fps: float,
    overwrite: bool,
    ffmpeg_threads: int,
    crf: int,
    preset: str,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        if not overwrite:
            return
        output_path.unlink()
    vf = build_select_filter(
        start_frame=int(start_frame),
        end_frame=int(end_frame),
        sample_stride=int(sample_stride),
        output_fps=max(float(output_fps), 1e-6),
    )
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(source_path),
        "-vf",
        vf,
        "-an",
        "-vsync",
        "0",
        "-threads",
        str(max(1, int(ffmpeg_threads))),
        "-c:v",
        "libx264",
        "-preset",
        str(preset),
        "-crf",
        str(int(crf)),
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(output_path),
    ]
    subprocess.run(cmd, check=True)


def trimmed_manifest_row(pair_row: dict[str, Any], pair_dir: Path, candidate: PairCandidate, src_fps: float, tgt_fps: float) -> dict[str, Any]:
    prompt = str(pair_row["prompt"])
    row = {
        "type": "video",
        "sample_id": pair_row["sample_id"],
        "pair_index": int(pair_row["pair_index"]),
        "dataset": pair_row["dataset"],
        "basename": pair_row["basename"],
        "direction": pair_row["direction"],
        "source_domain": pair_row["source_domain"],
        "target_domain": pair_row["target_domain"],
        "prompt": prompt,
        "text": prompt,
        "edit_instruction": prompt,
        "original_video": str((pair_dir / pair_row["src_name"]).resolve()),
        "grounded_video": str((pair_dir / pair_row["flow_name"]).resolve()),
        "ground_video": str((pair_dir / pair_row["flow_name"]).resolve()),
        "edited_video": str((pair_dir / pair_row["tgt_name"]).resolve()),
        "clip_frames": len(candidate.indices),
        "sample_stride": int(candidate.sample_stride),
        "start_frame": int(candidate.start_frame),
        "end_frame": int(candidate.end_frame),
        "sample_indices": [int(i) for i in candidate.indices],
        "motion_score": float(candidate.motion_score),
        "active_area": float(candidate.active_area),
        "mean_distance": float(candidate.mean_distance),
        "trimmed_source_fps": float(src_fps) / float(candidate.sample_stride),
        "trimmed_target_fps": float(tgt_fps) / float(candidate.sample_stride),
        "pair_dir": str(pair_dir),
        "notes": "source=src.mp4, grounded=tgt_raft_flow.mp4, target=tgt.mp4",
    }
    return row


def export_one_pair(
    pair_row: dict[str, Any],
    dataset7_root: Path,
    flow_root: Path,
    export_root: Path,
    args: argparse.Namespace,
) -> dict[str, Any]:
    src_path = dataset7_root / pair_row["src_rel"]
    tgt_path = dataset7_root / pair_row["tgt_rel"]
    flow_path = flow_root / pair_row["tgt_flow_rel"]
    pair_dir = export_root / pair_row["pair_dir_rel"]

    if not src_path.is_file():
        raise FileNotFoundError(f"Missing source video: {src_path}")
    if not tgt_path.is_file():
        raise FileNotFoundError(f"Missing target video: {tgt_path}")
    if not flow_path.is_file():
        raise FileNotFoundError(f"Missing target flow video: {flow_path}")

    src_meta = video_meta(src_path)
    tgt_meta = video_meta(tgt_path)
    flow_meta = video_meta(flow_path)
    frame_count = min(
        int(src_meta["frame_count"]),
        int(tgt_meta["frame_count"]),
        int(flow_meta["frame_count"]),
    )
    sample_stride = max(1, int(pair_row.get("sample_stride", args.fixed_sample_stride)))
    scores, areas, distances = score_flow_frames(flow_path, args)
    score_frame_count = min(frame_count, int(scores.shape[0]))
    candidate = choose_best_candidate(
        frame_count=score_frame_count,
        scores=scores[:score_frame_count],
        areas=areas[:score_frame_count],
        distances=distances[:score_frame_count],
        clip_frames=int(args.clip_frames),
        fixed_sample_stride=sample_stride,
        window_step=int(args.window_step),
    )

    encode_trimmed_video(
        source_path=src_path,
        output_path=pair_dir / pair_row["src_name"],
        start_frame=candidate.start_frame,
        end_frame=candidate.end_frame,
        sample_stride=candidate.sample_stride,
        output_fps=float(src_meta["fps"]) / float(sample_stride),
        overwrite=args.overwrite,
        ffmpeg_threads=args.ffmpeg_threads,
        crf=args.crf,
        preset=args.preset,
    )
    encode_trimmed_video(
        source_path=tgt_path,
        output_path=pair_dir / pair_row["tgt_name"],
        start_frame=candidate.start_frame,
        end_frame=candidate.end_frame,
        sample_stride=candidate.sample_stride,
        output_fps=float(tgt_meta["fps"]) / float(sample_stride),
        overwrite=args.overwrite,
        ffmpeg_threads=args.ffmpeg_threads,
        crf=args.crf,
        preset=args.preset,
    )
    encode_trimmed_video(
        source_path=flow_path,
        output_path=pair_dir / pair_row["flow_name"],
        start_frame=candidate.start_frame,
        end_frame=candidate.end_frame,
        sample_stride=candidate.sample_stride,
        output_fps=float(flow_meta["fps"]) / float(sample_stride),
        overwrite=args.overwrite,
        ffmpeg_threads=args.ffmpeg_threads,
        crf=args.crf,
        preset=args.preset,
    )

    prompt = str(pair_row["prompt"])
    write_text(pair_dir / "prompt.txt", prompt + "\n")
    meta = {
        **pair_row,
        "source_video": str(src_path),
        "target_video": str(tgt_path),
        "target_flow_video": str(flow_path),
        **asdict(candidate),
        "source_fps": float(src_meta["fps"]),
        "target_fps": float(tgt_meta["fps"]),
        "flow_fps": float(flow_meta["fps"]),
    }
    write_json(pair_dir / "meta.json", meta)
    return trimmed_manifest_row(
        pair_row=pair_row,
        pair_dir=pair_dir,
        candidate=candidate,
        src_fps=float(src_meta["fps"]),
        tgt_fps=float(tgt_meta["fps"]),
    )


def command_export(args: argparse.Namespace) -> int:
    output_root = args.output_root.resolve()
    dataset7_root = args.dataset7_root.resolve()
    stage_raw_root = output_root / "staging" / "raw"
    flow_root = (args.flow_root or (output_root / "staging" / "raft_flow")).resolve()
    pair_manifest_path = output_root / "pair_manifest_pretrim.json"

    if not pair_manifest_path.is_file():
        raise FileNotFoundError(f"Missing prepare manifest: {pair_manifest_path}")
    if not stage_raw_root.is_dir():
        raise FileNotFoundError(f"Missing staged raw root: {stage_raw_root}")
    if not flow_root.is_dir():
        raise FileNotFoundError(f"Missing flow root: {flow_root}")

    export_root = output_root / "hf_pair_export"
    pairs_root = export_root / "pairs"
    if export_root.exists() and args.overwrite:
        shutil.rmtree(export_root)
    pairs_root.mkdir(parents=True, exist_ok=True)

    with pair_manifest_path.open("r", encoding="utf-8") as handle:
        pair_rows = json.load(handle)
    if args.limit is not None:
        pair_rows = pair_rows[: max(0, int(args.limit))]

    exported_rows: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    export_workers = max(1, int(args.export_workers))

    with ThreadPoolExecutor(max_workers=export_workers) as ex:
        futures = {
            ex.submit(
                export_one_pair,
                pair_row,
                dataset7_root,
                flow_root,
                export_root,
                args,
            ): pair_row
            for pair_row in pair_rows
        }
        for index, fut in enumerate(as_completed(futures), start=1):
            pair_row = futures[fut]
            try:
                exported_rows.append(fut.result())
            except Exception as exc:
                failures.append(
                    {
                        "pair_index": pair_row["pair_index"],
                        "sample_id": pair_row["sample_id"],
                        "error": repr(exc),
                    }
                )
                print(f"failed {pair_row['sample_id']}: {exc}", flush=True)
            if index % 100 == 0 or index == len(pair_rows):
                print(f"exported {index}/{len(pair_rows)}", flush=True)

    exported_rows.sort(key=lambda row: row["sample_id"])

    summary = {
        "dataset7_root": str(dataset7_root),
        "stage_raw_root": str(stage_raw_root),
        "flow_root": str(flow_root),
        "export_root": str(export_root),
        "requested_pairs": len(pair_rows),
        "exported_pairs": len(exported_rows),
        "failed_pairs": len(failures),
        "clip_frames": int(args.clip_frames),
        "sample_stride": int(args.fixed_sample_stride),
        "ffmpeg_threads": int(args.ffmpeg_threads),
        "export_workers": export_workers,
        "crf": int(args.crf),
        "preset": str(args.preset),
    }
    write_json(export_root / "manifest.json", exported_rows)
    write_json(export_root / "summary.json", summary)
    write_json(export_root / "failures.json", failures)
    return 0 if not failures else 1


def main() -> int:
    args = parse_args()
    if args.command == "prepare":
        return command_prepare(args)
    if args.command == "export":
        return command_export(args)
    raise ValueError(f"Unsupported command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
