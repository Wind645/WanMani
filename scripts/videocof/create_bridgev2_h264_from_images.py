#!/usr/bin/env python

import argparse
import json
import os
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Tuple

from tqdm.auto import tqdm


OLD_ROOT = "/mnt/dataset/yumi/zjh/robot/scripted_raw_video/"
NEW_ROOT = Path("/mnt/dataset/yumi/wzk/robot_MT/bridgev2/scripted_raw")


def parse_args():
    parser = argparse.ArgumentParser(description="Create H.264 videos from BridgeV2 scripted_raw images0 frames.")
    parser.add_argument(
        "--metadata",
        type=Path,
        default=Path("/mnt/dataset/yumi/wzk/robot_MT/metadata_train_enhance_failure_updated.json"),
    )
    parser.add_argument("--new-root", type=Path, default=NEW_ROOT)
    parser.add_argument("--fps", type=int, default=10)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--output-name", type=str, default="video.mp4")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("cases/bridgev2_h264_from_images_report.json"),
    )
    return parser.parse_args()


def numeric_frame_key(path: Path) -> int:
    stem = path.stem
    try:
        return int(stem.rsplit("_", 1)[-1])
    except ValueError:
        return 10**12


def load_traj_dirs(metadata: Path, new_root: Path) -> List[Path]:
    with metadata.open("r", encoding="utf-8") as f:
        rows = json.load(f)
    if not isinstance(rows, list):
        raise ValueError(f"Expected list metadata: {metadata}")
    traj_dirs = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        old_video = row.get("original_video")
        if not isinstance(old_video, str):
            continue
        if not old_video.startswith(OLD_ROOT) or not old_video.endswith("/video.mp4"):
            continue
        rel_dir = old_video[len(OLD_ROOT) : -len("/video.mp4")]
        traj_dirs.append(new_root / rel_dir)
    return sorted(set(traj_dirs))


def inspect_item(traj_dir: Path, output_name: str, overwrite: bool) -> Tuple[str, Dict]:
    image_dir = traj_dir / "images0"
    output_path = traj_dir / output_name
    if output_path.exists() and not overwrite:
        return "skip_existing", {"traj_dir": str(traj_dir), "output": str(output_path)}
    if not image_dir.is_dir():
        return "missing_images0", {"traj_dir": str(traj_dir), "images0": str(image_dir)}
    frames = sorted(image_dir.glob("im_*.jpg"), key=numeric_frame_key)
    if not frames:
        return "missing_frames", {"traj_dir": str(traj_dir), "images0": str(image_dir)}
    return "todo", {
        "traj_dir": str(traj_dir),
        "images0": str(image_dir),
        "output": str(output_path),
        "frame_count": len(frames),
    }


def make_concat_file(frames: List[Path]) -> str:
    fd, path = tempfile.mkstemp(prefix="bridgev2_frames_", suffix=".txt")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        for frame in frames:
            escaped = str(frame).replace("'", "'\\''")
            f.write(f"file '{escaped}'\n")
    return path


def encode_one(traj_dir: Path, fps: int, output_name: str, overwrite: bool) -> Tuple[str, Dict]:
    status, info = inspect_item(traj_dir, output_name, overwrite)
    if status != "todo":
        return status, info

    image_dir = traj_dir / "images0"
    frames = sorted(image_dir.glob("im_*.jpg"), key=numeric_frame_key)
    output_path = traj_dir / output_name
    tmp_output = output_path.with_suffix(output_path.suffix + ".tmp.mp4")
    concat_path = make_concat_file(frames)
    try:
        if tmp_output.exists():
            tmp_output.unlink()
        cmd = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-r",
            str(fps),
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            concat_path,
            "-an",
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
            str(tmp_output),
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        os.replace(tmp_output, output_path)
        info["output"] = str(output_path)
        return "encoded", info
    except subprocess.CalledProcessError as exc:
        info["error"] = exc.stderr.decode("utf-8", errors="replace")[-2000:]
        return "error", info
    finally:
        try:
            os.unlink(concat_path)
        except FileNotFoundError:
            pass
        if tmp_output.exists():
            tmp_output.unlink()


def main():
    args = parse_args()
    traj_dirs = load_traj_dirs(args.metadata, args.new_root)
    if args.limit is not None:
        traj_dirs = traj_dirs[: max(args.limit, 0)]

    preflight = {}
    for traj_dir in traj_dirs:
        status, _ = inspect_item(traj_dir, args.output_name, args.overwrite)
        preflight[status] = preflight.get(status, 0) + 1

    report = {
        "metadata": str(args.metadata),
        "new_root": str(args.new_root),
        "fps": int(args.fps),
        "output_name": args.output_name,
        "total_traj_dirs": len(traj_dirs),
        "preflight": preflight,
        "results": {},
        "errors": [],
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    if args.dry_run:
        with args.report.open("w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return

    workers = max(int(args.workers), 1)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(encode_one, traj_dir, args.fps, args.output_name, args.overwrite) for traj_dir in traj_dirs]
        for future in tqdm(as_completed(futures), total=len(futures), desc="encode h264", unit="video"):
            status, info = future.result()
            report["results"][status] = report["results"].get(status, 0) + 1
            if status == "error":
                report["errors"].append(info)
            if sum(report["results"].values()) % 100 == 0:
                with args.report.open("w", encoding="utf-8") as f:
                    json.dump(report, f, indent=2, ensure_ascii=False)

    with args.report.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(json.dumps({k: v for k, v in report.items() if k != "errors"}, indent=2, ensure_ascii=False))
    if report["errors"]:
        raise SystemExit(f"{len(report['errors'])} videos failed; see {args.report}")


if __name__ == "__main__":
    main()
