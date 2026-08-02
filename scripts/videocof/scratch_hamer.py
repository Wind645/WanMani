#!/usr/bin/env python

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import imageio
import numpy as np
import torch
from PIL import Image


def resize_and_crop_image(image: Image.Image, target_height: int, target_width: int) -> Image.Image:
    scale = max(target_width / image.size[0], target_height / image.size[1])
    resized = image.resize(
        (int(round(image.size[0] * scale)), int(round(image.size[1] * scale))),
        Image.Resampling.BICUBIC,
    )
    left = max((resized.size[0] - target_width) // 2, 0)
    top = max((resized.size[1] - target_height) // 2, 0)
    return resized.crop((left, top, left + target_width, top + target_height))


def _normalize_video_tensor(frames_uint8: np.ndarray) -> torch.Tensor:
    tensor = torch.from_numpy(frames_uint8).permute(3, 0, 1, 2).unsqueeze(0).float()
    return tensor * (2.0 / 255.0) - 1.0


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _default_dynhamr_root() -> Path:
    return _repo_root().parent / "Dyn-HaMR"


def _videocof_venv_root() -> Path:
    return _repo_root() / "videocof"


def _videocof_site_packages_root() -> Path:
    return _videocof_venv_root() / "lib" / "python3.11" / "site-packages"


def _scratch_python_bootstrap_root() -> Path:
    return _repo_root() / "scripts" / "videocof" / "python_bootstrap"


def resolve_dynhamr_root(explicit_root: Optional[str] = None) -> Path:
    candidates: List[Path] = []
    for value in (
        explicit_root,
        os.environ.get("SCRATCH_HAMER_ROOT"),
        os.environ.get("DYN_HAMR_ROOT"),
        os.environ.get("DYNHAMR_ROOT"),
    ):
        if value:
            candidates.append(Path(value).expanduser())
    candidates.append(_default_dynhamr_root())

    for candidate in candidates:
        run_script = candidate / "scripts" / "run_hamer_video.py"
        dyn_preproc = candidate / "dyn-hamr" / "preproc"
        if run_script.is_file() and dyn_preproc.is_dir():
            return candidate.resolve()

    searched = ", ".join(str(path) for path in candidates)
    raise FileNotFoundError(
        "Could not resolve Dyn-HaMR root for scratch mode. "
        f"Tried: {searched}. Set --scratch_hamer_root or SCRATCH_HAMER_ROOT."
    )


def sample_scratch_video(
    video_path: str,
    *,
    source_frames: int,
    height: int,
    width: int,
    scratch_assets_dir: str,
    overwrite: bool = False,
) -> Dict[str, Any]:
    assets_dir = Path(scratch_assets_dir)
    raw_dir = assets_dir / "sampled_frames_raw"
    processed_dir = assets_dir / "sampled_frames_processed"
    if overwrite and assets_dir.exists():
        shutil.rmtree(assets_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    reader = imageio.get_reader(video_path)
    try:
        try:
            total_frames = reader.count_frames()
        except Exception:
            total_frames = sum(1 for _ in reader)
            reader.close()
            reader = imageio.get_reader(video_path)

        if total_frames <= 0:
            raise ValueError(f"No frames found in source video: {video_path}")

        frame_indices = np.linspace(0, max(total_frames - 1, 0), source_frames, dtype=int)
        processed_frames: List[np.ndarray] = []
        raw_frame_paths: List[str] = []
        processed_frame_paths: List[str] = []
        raw_height = raw_width = None

        for sample_idx, frame_idx in enumerate(frame_indices.tolist()):
            frame = reader.get_data(int(frame_idx))
            raw_image = Image.fromarray(frame).convert("RGB")
            raw_width, raw_height = raw_image.size
            raw_path = raw_dir / f"{sample_idx:06d}.jpg"
            raw_image.save(raw_path, quality=95)

            processed = resize_and_crop_image(raw_image, target_height=height, target_width=width)
            processed_path = processed_dir / f"{sample_idx:06d}.png"
            processed.save(processed_path)
            processed_frames.append(np.array(processed))
            raw_frame_paths.append(str(raw_path))
            processed_frame_paths.append(str(processed_path))
    finally:
        reader.close()

    if not processed_frames:
        raise ValueError(f"Failed to sample frames from source video: {video_path}")

    processed_array = np.stack(processed_frames, axis=0)
    first_frame = processed_array[0]
    repeated_source = np.repeat(first_frame[None, ...], source_frames, axis=0)
    source_video = _normalize_video_tensor(repeated_source)
    other_first_frame = _normalize_video_tensor(first_frame[None, ...])

    sample_summary = {
        "source_video": os.path.abspath(video_path),
        "sampled_frame_count": int(source_frames),
        "sampled_frame_indices": [int(idx) for idx in frame_indices.tolist()],
        "raw_source_size": [int(raw_height or height), int(raw_width or width)],
        "processed_size": [int(height), int(width)],
        "sampled_frames_raw_dir": str(raw_dir),
        "sampled_frames_processed_dir": str(processed_dir),
        "source_frame_strategy": "source_first_frame_repeat",
        "target_anchor_strategy": "source_first_frame",
    }
    with open(assets_dir / "sampling.json", "w", encoding="utf-8") as f:
        json.dump(sample_summary, f, ensure_ascii=False, indent=2)

    return {
        "scratch_assets_dir": str(assets_dir),
        "sampled_frame_count": int(source_frames),
        "sampled_frame_indices": [int(idx) for idx in frame_indices.tolist()],
        "raw_source_height": int(raw_height or height),
        "raw_source_width": int(raw_width or width),
        "processed_height": int(height),
        "processed_width": int(width),
        "raw_frame_paths": raw_frame_paths,
        "processed_frame_paths": processed_frame_paths,
        "source_video": source_video,
        "other_first_frame": other_first_frame,
    }


def _write_sampled_video(raw_frame_paths: Sequence[str], output_path: Path, fps: int):
    frames = []
    for frame_path in raw_frame_paths:
        with Image.open(frame_path) as image:
            frames.append(np.array(image.convert("RGB")))
    if not frames:
        raise ValueError("Scratch HaMeR requires sampled raw frames to build a temporary video.")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimwrite(
        output_path,
        frames,
        fps=fps,
        macro_block_size=1,
    )


def _load_json(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected dict JSON at {path}, got {type(payload).__name__}")
    return payload


def _current_python_site_packages() -> List[str]:
    paths: List[str] = []
    bootstrap_root = _scratch_python_bootstrap_root()
    if bootstrap_root.is_dir():
        paths.append(str(bootstrap_root))
    return paths


def _with_pythonpath(env: Dict[str, str], extra_paths: Sequence[str]) -> Dict[str, str]:
    merged = [path for path in extra_paths if path]
    existing = env.get("PYTHONPATH", "")
    if existing:
        merged.append(existing)
    if merged:
        env["PYTHONPATH"] = os.pathsep.join(merged)
    return env


def _run_command(command: Sequence[str], *, env: Dict[str, str], log_path: Path, cwd: Path):
    proc = subprocess.run(
        list(command),
        cwd=str(cwd),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    log_path.write_text(proc.stdout or "", encoding="utf-8")
    if proc.returncode != 0:
        raise RuntimeError(
            f"Scratch HaMeR subprocess failed with exit code {proc.returncode}. "
            f"See {log_path}."
        )


def run_scratch_hamer(
    *,
    raw_frame_paths: Sequence[str],
    scratch_assets_dir: str,
    dynhamr_root: Optional[str] = None,
    yolo_model: Optional[str] = None,
    batch_size: int = 64,
    num_workers: int = 0,
    rescale_factor: float = 1.3,
    save_vertices: bool = False,
    summary_metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    if not raw_frame_paths:
        raise ValueError("Scratch HaMeR requires at least one raw sampled frame.")
    if yolo_model:
        raise ValueError("Scratch subprocess backend reuses run_hamer_video.py and does not expose --yolo-model.")
    if abs(float(rescale_factor) - 1.3) > 1e-6:
        raise ValueError(
            "Scratch subprocess backend reuses run_hamer_video.py and currently requires "
            "--scratch_hamer_rescale_factor=1.3."
        )
    if save_vertices:
        raise ValueError("Scratch subprocess backend reuses run_hamer_video.py and does not export vertices.")

    assets_dir = Path(scratch_assets_dir)
    assets_dir.mkdir(parents=True, exist_ok=True)
    resolved_root = resolve_dynhamr_root(dynhamr_root)

    sampled_video_path = assets_dir / "sampled_video.mp4"
    dynhamr_item_dir = assets_dir / "dynhamr_item"
    dynhamr_work_dir = assets_dir / "dynhamr_work"
    subprocess_log = assets_dir / "hamer_subprocess.log"
    script_output_npz = dynhamr_item_dir / "hamer_params.npz"
    script_output_summary = dynhamr_item_dir / "summary.json"
    final_npz = assets_dir / "hamer_params.npz"
    final_summary = assets_dir / "summary.json"

    _write_sampled_video(raw_frame_paths, sampled_video_path, fps=25)

    dynhamr_item_dir.mkdir(parents=True, exist_ok=True)
    dynhamr_work_dir.mkdir(parents=True, exist_ok=True)

    run_script = resolved_root / "scripts" / "run_hamer_video.py"
    command = [
        sys.executable,
        str(run_script),
        "--video",
        str(sampled_video_path),
        "--item-dir",
        str(dynhamr_item_dir),
        "--work-dir",
        str(dynhamr_work_dir),
        "--fps",
        "25",
        "--frame-count",
        str(len(raw_frame_paths)),
        "--batch-size",
        str(batch_size),
        "--num-workers",
        str(num_workers),
        "--overwrite",
    ]

    env = os.environ.copy()
    env["VIDEOCOF_EXTRA_SITE_PACKAGES"] = str(_videocof_site_packages_root())
    env = _with_pythonpath(env, _current_python_site_packages())

    _run_command(command, env=env, log_path=subprocess_log, cwd=resolved_root)

    if not script_output_npz.is_file():
        raise FileNotFoundError(f"Expected scratch HaMeR output not found: {script_output_npz}")
    if not script_output_summary.is_file():
        raise FileNotFoundError(f"Expected scratch HaMeR summary not found: {script_output_summary}")

    shutil.copy2(script_output_npz, final_npz)
    summary = _load_json(script_output_summary)
    summary.update(summary_metadata or {})
    summary.update(
        {
            "backend": "dynhamr_run_hamer_video_subprocess",
            "dynhamr_root": str(resolved_root),
            "dynhamr_script": str(run_script),
            "dynhamr_python": sys.executable,
            "subprocess_log": str(subprocess_log),
            "sampled_video": str(sampled_video_path),
            "dynhamr_item_dir": str(dynhamr_item_dir),
            "dynhamr_work_dir": str(dynhamr_work_dir),
            "hamer_npz": str(final_npz),
            "summary_json": str(final_summary),
            "subprocess_command": command,
        }
    )

    with open(final_summary, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    return summary
