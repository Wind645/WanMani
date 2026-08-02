#!/usr/bin/env python3

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import imageio_ffmpeg


DEFAULT_MANIFESTS = [
    "robot_arm_all.json",
    "ssv2_all.json",
    "ssv2_filtered_nonzero_grounding.json",
    "dataset7_bridge_subset.json",
    "combined_recommended.json",
]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Stage normalized motion-transfer manifests into a local H.264-friendly directory."
    )
    parser.add_argument(
        "--input-root",
        type=Path,
        default=Path(__file__).resolve().parents[3] / "dataset_ready" / "videocof_motion_transfer",
        help="Root produced by build_motion_transfer_manifests.py",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=None,
        help="Output staging root. Defaults to <input-root>/h264_ready.",
    )
    parser.add_argument(
        "--manifest",
        action="append",
        default=None,
        help="Manifest file name under input-root/manifests/. Can be repeated.",
    )
    parser.add_argument(
        "--max-videos",
        type=int,
        default=None,
        help="Optional cap for debugging; stages only the first N unique videos.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing staged files.",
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


def stage_relative_path(source_path: str) -> Path:
    source = Path(source_path)
    digest = hashlib.sha1(source_path.encode("utf-8")).hexdigest()
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", source.stem)[:80]
    return Path("videos") / digest[:2] / f"{digest}_{stem}.mp4"


def ffmpeg_video_codec(ffmpeg_path: str, input_path: str) -> str:
    proc = subprocess.run(
        [ffmpeg_path, "-hide_banner", "-i", input_path],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    for line in proc.stdout.splitlines():
        if "Stream #0:0" in line and "Video:" in line:
            match = re.search(r"Video:\s*([^ ,]+)", line)
            if match:
                return match.group(1).strip().lower()
    return "unknown"


def stage_video(ffmpeg_path: str, source_path: str, output_path: Path, overwrite: bool):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists() or output_path.is_symlink():
        if not overwrite:
            return None
        if output_path.is_dir():
            shutil.rmtree(output_path)
        else:
            output_path.unlink()

    codec = ffmpeg_video_codec(ffmpeg_path, source_path)
    if codec == "h264":
        os.symlink(source_path, output_path)
        return {"action": "symlink_h264", "codec": codec}

    tmp_path = output_path.with_name(output_path.name + ".tmp.mp4")
    if tmp_path.exists():
        tmp_path.unlink()
    subprocess.run(
        [
            ffmpeg_path,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            source_path,
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            "-an",
            str(tmp_path),
        ],
        check=True,
    )
    tmp_path.replace(output_path)
    return {"action": "transcode_to_h264", "codec": codec}


def iter_manifest_video_paths(entry):
    for key in ("original_video", "grounded_video", "edited_video"):
        path = entry.get(key)
        if path:
            yield key, path


def main():
    args = parse_args()
    input_root = args.input_root.resolve()
    output_root = (args.output_root or (input_root / "h264_ready")).resolve()
    manifests_root = input_root / "manifests"
    output_manifests_root = output_root / "manifests"
    ffmpeg_path = imageio_ffmpeg.get_ffmpeg_exe()

    manifest_names = args.manifest or DEFAULT_MANIFESTS
    manifests = {}
    for name in manifest_names:
        manifest_path = manifests_root / name
        manifests[name] = load_json(manifest_path)

    source_to_output = {}
    source_to_refs = {}
    for manifest_name, entries in manifests.items():
        for entry_index, entry in enumerate(entries):
            for key, source_path in iter_manifest_video_paths(entry):
                source_to_output.setdefault(source_path, output_root / stage_relative_path(source_path))
                source_to_refs.setdefault(source_path, []).append(
                    {"manifest": manifest_name, "entry_index": entry_index, "key": key}
                )

    source_paths = sorted(source_to_output)
    if args.max_videos is not None:
        source_paths = source_paths[: args.max_videos]

    log(f"staging {len(source_paths)} unique videos with {ffmpeg_path}")
    staged_index = {}
    action_counts = {"symlink_h264": 0, "transcode_to_h264": 0}

    for idx, source_path in enumerate(source_paths, start=1):
        target_path = source_to_output[source_path]
        result = stage_video(ffmpeg_path, source_path, target_path, overwrite=args.overwrite)
        if result is None:
            action = "existing"
            codec = "existing"
        else:
            action = result["action"]
            codec = result["codec"]
            if action in action_counts:
                action_counts[action] += 1
        staged_index[source_path] = {
            "staged_path": str(target_path),
            "action": action,
            "source_codec": codec,
            "references": source_to_refs[source_path],
        }
        if idx == 1 or idx % 200 == 0 or idx == len(source_paths):
            log(f"staged {idx}/{len(source_paths)}")

    log("rewriting manifests to staged paths")
    rewritten_manifest_counts = {}
    for manifest_name, entries in manifests.items():
        rewritten_entries = []
        for entry in entries:
            rewritten = dict(entry)
            for key, source_path in iter_manifest_video_paths(entry):
                if source_path in staged_index:
                    rewritten[key] = staged_index[source_path]["staged_path"]
            rewritten_entries.append(rewritten)
        save_json(output_manifests_root / manifest_name, rewritten_entries)
        rewritten_manifest_counts[manifest_name] = len(rewritten_entries)

    summary = {
        "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "input_root": str(input_root),
        "output_root": str(output_root),
        "ffmpeg_path": ffmpeg_path,
        "manifest_names": manifest_names,
        "staged_unique_videos": len(source_paths),
        "actions": action_counts,
        "rewritten_manifest_counts": rewritten_manifest_counts,
        "notes": [
            "Videos already encoded as H.264 were symlinked into the staged tree.",
            "Non-H.264 videos were transcoded to H.264 with libx264, yuv420p, and faststart enabled.",
            "The rewritten manifests in h264_ready/manifests point only at the staged video paths.",
        ],
    }
    save_json(output_root / "summary.json", summary)
    save_json(output_root / "video_index.json", staged_index)
    log("done")


if __name__ == "__main__":
    main()
