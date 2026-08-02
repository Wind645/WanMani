#!/usr/bin/env python3

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import math
import os
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Trim motion-transfer triplets to a synchronized temporal window chosen from the grounded/RAFT video. "
            "The same normalized time window is applied to original_video, grounded_video, and edited_video."
        )
    )
    parser.add_argument("--manifest", type=Path, required=True, help="Input manifest JSON.")
    parser.add_argument(
        "--output-root",
        type=Path,
        required=True,
        help="Output root for trimmed videos and rewritten manifest.",
    )
    parser.add_argument(
        "--clip-frames",
        type=int,
        default=97,
        help="Target trimmed clip length in frames before VideoCoF does its own 25-frame uniform sampling.",
    )
    parser.add_argument(
        "--score-max-side",
        type=int,
        default=192,
        help="Resize the grounded video to this max side before computing frame-difference motion scores.",
    )
    parser.add_argument(
        "--score-smoothing",
        type=int,
        default=7,
        help="Moving-average smoothing window over per-frame motion scores.",
    )
    parser.add_argument(
        "--min-clip-frames",
        type=int,
        default=25,
        help="Minimum accepted trimmed length. If a video is shorter, the full duration is kept.",
    )
    parser.add_argument(
        "--max-entries",
        type=int,
        default=None,
        help="Optional cap for debugging; trim only the first N manifest entries.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing trimmed videos and rewritten manifest.",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=min(16, max(1, os.cpu_count() or 1)),
        help="How many entries to process in parallel.",
    )
    parser.add_argument(
        "--ffmpeg-threads",
        type=int,
        default=1,
        help="How many libx264 threads each ffmpeg process should use.",
    )
    return parser.parse_args()


def log(message: str):
    print(message, file=sys.stderr, flush=True)


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def stage_relative_path(source_path: str, start_frame: int, end_frame: int) -> Path:
    digest = hashlib.sha1(f"{source_path}|{start_frame}|{end_frame}".encode("utf-8")).hexdigest()
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(source_path).stem)[:80]
    return Path("videos") / digest[:2] / f"{digest}_{stem}_{start_frame:06d}_{end_frame:06d}.mp4"


def read_video_meta(video_path: str):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Failed to open video: {video_path}")
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    cap.release()
    if frame_count <= 0:
        raise ValueError(f"Video has no readable frames: {video_path}")
    if not math.isfinite(fps) or fps <= 0.0:
        fps = 30.0
    return {"frame_count": frame_count, "fps": fps}


def resize_gray(frame_bgr: np.ndarray, max_side: int) -> np.ndarray:
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    if max(h, w) <= max_side:
        return gray
    scale = max_side / float(max(h, w))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(gray, (new_w, new_h), interpolation=cv2.INTER_AREA)


def moving_average(values: np.ndarray, window: int) -> np.ndarray:
    window = max(1, int(window))
    if window <= 1 or len(values) <= 1:
        return values
    kernel = np.ones(window, dtype=np.float32) / float(window)
    return np.convolve(values, kernel, mode="same")


def compute_grounded_motion_scores(video_path: str, max_side: int, smoothing: int):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Failed to open grounded video: {video_path}")

    prev_gray = None
    scores = []
    while True:
        ok, frame_bgr = cap.read()
        if not ok or frame_bgr is None:
            break
        gray = resize_gray(frame_bgr, max_side=max_side)
        if prev_gray is None:
            scores.append(0.0)
        else:
            diff = cv2.absdiff(gray, prev_gray)
            scores.append(float(diff.mean()))
        prev_gray = gray
    cap.release()

    if not scores:
        raise ValueError(f"Could not decode any frames from grounded video: {video_path}")
    raw_scores = np.asarray(scores, dtype=np.float32)
    return moving_average(raw_scores, smoothing)


def choose_trim_window(frame_scores: np.ndarray, clip_frames: int, min_clip_frames: int):
    total_frames = int(len(frame_scores))
    if total_frames <= min_clip_frames:
        return 0, total_frames - 1, total_frames, "full_short_video"

    requested = max(int(clip_frames), int(min_clip_frames))
    if total_frames <= requested:
        return 0, total_frames - 1, total_frames, "full_shorter_than_requested"

    prefix = np.concatenate([[0.0], np.cumsum(frame_scores, dtype=np.float64)])
    best_start = 0
    best_score = None
    window_len = requested
    for start in range(0, total_frames - window_len + 1):
        end = start + window_len
        score = float(prefix[end] - prefix[start])
        if best_score is None or score > best_score:
            best_score = score
            best_start = start
    best_end = best_start + window_len - 1
    return best_start, best_end, window_len, "max_motion_window"


def map_window_between_videos(start_idx: int, end_idx: int, ref_frame_count: int, target_frame_count: int):
    if target_frame_count <= 0:
        raise ValueError("target_frame_count must be positive")
    if ref_frame_count <= 1 or target_frame_count == 1:
        return 0, 0

    start_ratio = start_idx / float(ref_frame_count - 1)
    end_ratio = end_idx / float(ref_frame_count - 1)
    mapped_start = int(round(start_ratio * (target_frame_count - 1)))
    mapped_end = int(round(end_ratio * (target_frame_count - 1)))
    mapped_start = max(0, min(mapped_start, target_frame_count - 1))
    mapped_end = max(mapped_start, min(mapped_end, target_frame_count - 1))
    return mapped_start, mapped_end


def trim_video_with_ffmpeg(
    ffmpeg_path: str,
    source_path: str,
    output_path: Path,
    start_frame: int,
    end_frame: int,
    overwrite: bool,
    ffmpeg_threads: int,
):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists() or output_path.is_symlink():
        if not overwrite:
            return
        output_path.unlink()

    vf = f"select=between(n\\,{int(start_frame)}\\,{int(end_frame)}),setpts=N/FRAME_RATE/TB"
    subprocess.run(
        [
            ffmpeg_path,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            source_path,
            "-vf",
            vf,
            "-an",
            "-threads",
            str(max(1, int(ffmpeg_threads))),
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(output_path),
        ],
        check=True,
    )


def trim_entry(
    entry,
    ffmpeg_path: str,
    output_root: Path,
    clip_frames: int,
    min_clip_frames: int,
    score_max_side: int,
    score_smoothing: int,
    overwrite: bool,
    ffmpeg_threads: int,
):
    grounded_path = entry.get("grounded_video", entry.get("ground_video"))

    grounded_meta = read_video_meta(grounded_path)
    frame_scores = compute_grounded_motion_scores(grounded_path, max_side=score_max_side, smoothing=score_smoothing)
    grounded_start, grounded_end, grounded_len, trim_strategy = choose_trim_window(
        frame_scores=frame_scores,
        clip_frames=clip_frames,
        min_clip_frames=min_clip_frames,
    )

    rewritten = dict(entry)
    rewritten["trim_strategy"] = trim_strategy
    rewritten["trim_reference"] = "grounded_video"
    rewritten["trim_grounded_start_frame"] = grounded_start
    rewritten["trim_grounded_end_frame"] = grounded_end
    rewritten["trim_grounded_frame_count"] = grounded_len
    rewritten["trim_grounded_total_frames"] = grounded_meta["frame_count"]

    for key in ("original_video", "grounded_video", "edited_video"):
        source_path = entry.get(key, entry.get("ground_video") if key == "grounded_video" else None)
        meta = read_video_meta(source_path)
        start_frame, end_frame = map_window_between_videos(
            start_idx=grounded_start,
            end_idx=grounded_end,
            ref_frame_count=grounded_meta["frame_count"],
            target_frame_count=meta["frame_count"],
        )
        staged_path = output_root / stage_relative_path(source_path, start_frame, end_frame)
        trim_video_with_ffmpeg(
            ffmpeg_path=ffmpeg_path,
            source_path=source_path,
            output_path=staged_path,
            start_frame=start_frame,
            end_frame=end_frame,
            overwrite=overwrite,
            ffmpeg_threads=ffmpeg_threads,
        )
        rewritten[key] = str(staged_path.resolve())
        rewritten[f"trim_{key}_start_frame"] = start_frame
        rewritten[f"trim_{key}_end_frame"] = end_frame
        rewritten[f"trim_{key}_source_total_frames"] = meta["frame_count"]

    if "ground_video" in rewritten:
        rewritten["ground_video"] = rewritten["grounded_video"]

    return rewritten


def trim_entry_task(task):
    index, entry, ffmpeg_path, output_root, clip_frames, min_clip_frames, score_max_side, score_smoothing, overwrite, ffmpeg_threads = task
    rewritten = trim_entry(
        entry=entry,
        ffmpeg_path=ffmpeg_path,
        output_root=Path(output_root),
        clip_frames=clip_frames,
        min_clip_frames=min_clip_frames,
        score_max_side=score_max_side,
        score_smoothing=score_smoothing,
        overwrite=overwrite,
        ffmpeg_threads=ffmpeg_threads,
    )
    return index, rewritten


def main():
    args = parse_args()
    ffmpeg_path = imageio_ffmpeg.get_ffmpeg_exe()
    manifest = load_json(args.manifest.resolve())
    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    selected = manifest
    if args.max_entries is not None:
        selected = manifest[: args.max_entries]

    log(f"trimming {len(selected)} entries using grounded-video motion windows")
    log(f"ffmpeg: {ffmpeg_path}")
    log(f"workers: {args.num_workers}, ffmpeg_threads_per_worker: {args.ffmpeg_threads}")

    tasks = [
        (
            index,
            entry,
            ffmpeg_path,
            str(output_root),
            args.clip_frames,
            args.min_clip_frames,
            args.score_max_side,
            args.score_smoothing,
            args.overwrite,
            args.ffmpeg_threads,
        )
        for index, entry in enumerate(selected)
    ]

    rewritten = [None] * len(selected)
    failures = []
    completed = 0
    with ProcessPoolExecutor(max_workers=max(1, int(args.num_workers))) as executor:
        future_to_index = {executor.submit(trim_entry_task, task): task[0] for task in tasks}
        for future in as_completed(future_to_index):
            entry_index = future_to_index[future]
            try:
                result_index, rewritten_entry = future.result()
                rewritten[result_index] = rewritten_entry
            except Exception as exc:
                failures.append({"index": entry_index, "error": str(exc)})
            completed += 1
            if completed == 1 or completed % 50 == 0 or completed == len(selected):
                suffix = f", failures={len(failures)}" if failures else ""
                log(f"trimmed {completed}/{len(selected)} entries{suffix}")

    if failures:
        save_json(output_root / "failures.json", failures)
        log(f"wrote failures: {output_root / 'failures.json'}")
    rewritten = [entry for entry in rewritten if entry is not None]

    output_manifest_path = output_root / "manifest.json"
    save_json(output_manifest_path, rewritten)
    summary = {
        "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source_manifest": str(args.manifest.resolve()),
        "output_manifest": str(output_manifest_path),
        "output_root": str(output_root),
        "clip_frames": args.clip_frames,
        "min_clip_frames": args.min_clip_frames,
        "score_max_side": args.score_max_side,
        "score_smoothing": args.score_smoothing,
        "entries": len(rewritten),
        "notes": [
            "Each entry was trimmed by selecting the most motion-dense contiguous window in grounded_video.",
            "The same normalized time window was mapped onto original_video and edited_video.",
            "Output videos were re-encoded as H.264 for direct preview and training use.",
        ],
    }
    save_json(output_root / "summary.json", summary)
    log(f"wrote manifest: {output_manifest_path}")


if __name__ == "__main__":
    main()
