#!/usr/bin/env python3

import argparse
import json
import math
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


@dataclass
class Candidate:
    start_frame: int
    end_frame: int
    indices: List[int]
    sample_stride: int
    motion_score: float
    active_area: float
    mean_distance: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Select the strongest-motion 25-frame clip for each source/RAFT-flow video pair. "
            "Motion is scored from the RAFT flow video, and both source/flow outputs keep the same sampled indices."
        )
    )
    parser.add_argument("--source-root", type=Path, required=True, help="Directory containing source MP4 files.")
    parser.add_argument("--flow-root", type=Path, required=True, help="Directory containing matching RAFT flow MP4 files.")
    parser.add_argument("--output-root", type=Path, required=True, help="Directory where trimmed MP4s and metadata are written.")
    parser.add_argument("--clip-frames", type=int, default=25, help="Number of output frames per trimmed video.")
    parser.add_argument(
        "--fixed-sample-stride",
        type=int,
        default=0,
        help="If > 0, only evaluate this exact uniform sampling stride.",
    )
    parser.add_argument(
        "--max-sample-stride",
        type=int,
        default=0,
        help="Maximum uniform sampling stride to consider. 0 means auto: all feasible strides per video.",
    )
    parser.add_argument("--window-step", type=int, default=1, help="Slide candidate windows by this many frames.")
    parser.add_argument("--score-max-side", type=int, default=160, help="Resize flow frames to this max side before scoring.")
    parser.add_argument("--white-distance-threshold", type=float, default=0.10, help="Threshold used to keep non-white motion regions.")
    parser.add_argument("--min-component-ratio", type=float, default=0.002, help="Minimum connected-component area ratio.")
    parser.add_argument("--min-component-pixels", type=int, default=24, help="Minimum connected-component pixel count.")
    parser.add_argument("--ffmpeg-threads", type=int, default=1, help="libx264 threads per encode.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing outputs.")
    return parser.parse_args()


def log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def video_meta(path: Path) -> Dict[str, float]:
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
) -> Tuple[float, float, float]:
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


def score_flow_frames(flow_path: Path, args: argparse.Namespace) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    cap = cv2.VideoCapture(str(flow_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open flow video: {flow_path}")
    scores: List[float] = []
    areas: List[float] = []
    distances: List[float] = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        score, area, distance = frame_motion_score(
            frame,
            score_max_side=args.score_max_side,
            white_distance_threshold=args.white_distance_threshold,
            min_component_ratio=args.min_component_ratio,
            min_component_pixels=args.min_component_pixels,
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
    max_sample_stride: int,
    window_step: int,
) -> Candidate:
    if frame_count < clip_frames:
        raise ValueError(f"frame_count={frame_count} < clip_frames={clip_frames}")
    max_feasible_stride = max(1, (frame_count - 1) // max(1, clip_frames - 1))
    if fixed_sample_stride > 0:
        if fixed_sample_stride > max_feasible_stride:
            raise ValueError(
                f"fixed_sample_stride={fixed_sample_stride} is not feasible for frame_count={frame_count}, clip_frames={clip_frames}"
            )
        stride_values = [fixed_sample_stride]
    else:
        if max_sample_stride > 0:
            max_feasible_stride = min(max_feasible_stride, max_sample_stride)
        stride_values = list(range(1, max_feasible_stride + 1))

    best: Optional[Candidate] = None
    for stride in stride_values:
        span = (clip_frames - 1) * stride + 1
        for start in range(0, frame_count - span + 1, max(1, window_step)):
            indices = [start + i * stride for i in range(clip_frames)]
            index_array = np.asarray(indices, dtype=np.int64)
            candidate = Candidate(
                start_frame=int(start),
                end_frame=int(indices[-1]),
                indices=indices,
                sample_stride=int(stride),
                motion_score=float(scores[index_array].mean()),
                active_area=float(areas[index_array].mean()),
                mean_distance=float(distances[index_array].mean()),
            )
            if best is None:
                best = candidate
                continue
            best_key = (best.motion_score, best.active_area, best.mean_distance, -best.sample_stride)
            cand_key = (candidate.motion_score, candidate.active_area, candidate.mean_distance, -candidate.sample_stride)
            if cand_key > best_key:
                best = candidate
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
        output_fps=max(output_fps, 1e-6),
    )
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-vsync",
        "0",
        "-i",
        str(source_path),
        "-vf",
        vf,
        "-an",
        "-r",
        f"{max(output_fps, 1e-6):.10f}",
        "-threads",
        str(max(1, int(ffmpeg_threads))),
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(output_path),
    ]
    subprocess.run(cmd, check=True)


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def main() -> int:
    args = parse_args()
    source_root = args.source_root.resolve()
    flow_root = args.flow_root.resolve()
    output_root = args.output_root.resolve()
    source_out = output_root / "videos"
    flow_out = output_root / "raft_flow_videos"
    output_root.mkdir(parents=True, exist_ok=True)

    source_paths = sorted(path for path in source_root.glob("*.mp4") if path.is_file())
    if not source_paths:
        raise RuntimeError(f"No MP4 files found in {source_root}")

    results = []
    failures = []
    for idx, source_path in enumerate(source_paths, start=1):
        flow_path = flow_root / source_path.name
        if not flow_path.is_file():
            failures.append({"video": source_path.name, "error": f"Missing flow file: {flow_path}"})
            continue
        try:
            source_meta = video_meta(source_path)
            flow_meta = video_meta(flow_path)
            frame_count = min(int(source_meta["frame_count"]), int(flow_meta["frame_count"]))
            scores, areas, distances = score_flow_frames(flow_path, args)
            score_frame_count = min(frame_count, int(scores.shape[0]))
            candidate = choose_best_candidate(
                frame_count=score_frame_count,
                scores=scores[:score_frame_count],
                areas=areas[:score_frame_count],
                distances=distances[:score_frame_count],
                clip_frames=int(args.clip_frames),
                fixed_sample_stride=int(args.fixed_sample_stride),
                max_sample_stride=int(args.max_sample_stride),
                window_step=int(args.window_step),
            )

            source_output_fps = float(source_meta["fps"]) / float(candidate.sample_stride)
            flow_output_fps = float(flow_meta["fps"]) / float(candidate.sample_stride)
            encode_trimmed_video(
                source_path=source_path,
                output_path=source_out / source_path.name,
                start_frame=candidate.start_frame,
                end_frame=candidate.end_frame,
                sample_stride=candidate.sample_stride,
                output_fps=source_output_fps,
                overwrite=args.overwrite,
                ffmpeg_threads=args.ffmpeg_threads,
            )
            encode_trimmed_video(
                source_path=flow_path,
                output_path=flow_out / flow_path.name,
                start_frame=candidate.start_frame,
                end_frame=candidate.end_frame,
                sample_stride=candidate.sample_stride,
                output_fps=flow_output_fps,
                overwrite=args.overwrite,
                ffmpeg_threads=args.ffmpeg_threads,
            )

            result = {
                "video_name": source_path.name,
                "source_video": str(source_path),
                "flow_video": str(flow_path),
                "trimmed_source_video": str((source_out / source_path.name).resolve()),
                "trimmed_flow_video": str((flow_out / flow_path.name).resolve()),
                "source_frame_count": int(source_meta["frame_count"]),
                "flow_frame_count": int(flow_meta["frame_count"]),
                "source_fps": float(source_meta["fps"]),
                "flow_fps": float(flow_meta["fps"]),
                "trimmed_output_frames": int(args.clip_frames),
                "trimmed_source_fps": source_output_fps,
                "trimmed_flow_fps": flow_output_fps,
                **asdict(candidate),
            }
            results.append(result)
            log(
                f"[{idx}/{len(source_paths)}] {source_path.name}: "
                f"start={candidate.start_frame} end={candidate.end_frame} "
                f"stride={candidate.sample_stride} motion={candidate.motion_score:.4f}"
            )
        except Exception as exc:
            failures.append({"video": source_path.name, "error": repr(exc)})
            log(f"[{idx}/{len(source_paths)}] {source_path.name}: failed: {exc}")

    summary = {
        "source_root": str(source_root),
        "flow_root": str(flow_root),
        "output_root": str(output_root),
        "clip_frames": int(args.clip_frames),
        "fixed_sample_stride": int(args.fixed_sample_stride),
        "max_sample_stride": int(args.max_sample_stride),
        "window_step": int(args.window_step),
        "processed": len(results),
        "failed": len(failures),
        "videos": results,
        "failures": failures,
    }
    write_json(output_root / "summary.json", summary)
    if failures:
        write_json(output_root / "failures.json", failures)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
