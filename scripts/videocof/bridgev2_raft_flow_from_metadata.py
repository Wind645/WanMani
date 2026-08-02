#!/usr/bin/env python

import argparse
import gc
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as nnf
from tqdm.auto import tqdm


TOOLS_ROOT = Path("/mnt/dataset/yumi/wzk/robot_MT/tools")
if str(TOOLS_ROOT) not in sys.path:
    sys.path.insert(0, str(TOOLS_ROOT))

from pred_raft_flow_stage2_videos import (  # noqa: E402
    DEFAULT_WEIGHTS_PATH,
    _infer_flows_with_retry,
    build_model,
    flow_to_color,
)


DEFAULT_METADATA = Path("/mnt/dataset/yumi/wzk/robot_MT/metadata_train_enhance_failure_updated_bridgev2_scripted_raw_h264.json")
DEFAULT_LOG_DIR = Path("/mnt/dataset/yumi/wzk/robot_MT/bridgev2/raft_flow_logs/metadata_train_enhance_failure")


def parse_args():
    parser = argparse.ArgumentParser(description="Compute RAFT grounded-flow videos for BridgeV2 metadata.")
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    parser.add_argument("--weights-path", type=Path, default=DEFAULT_WEIGHTS_PATH)
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--flow-name", type=str, default="raft_flow.mp4")
    parser.add_argument("--max-flow", type=float, default=20.0)
    parser.add_argument("--pair-batch-size", type=int, default=16)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--gpus", type=str, default="")
    parser.add_argument("--log-dir", type=Path, default=DEFAULT_LOG_DIR)
    parser.add_argument("--report", type=Path, default=DEFAULT_LOG_DIR / "report.json")
    return parser.parse_args()


def load_video_paths(metadata: Path, shard_index: int, num_shards: int, limit: Optional[int]) -> List[Path]:
    with metadata.open("r", encoding="utf-8") as f:
        rows = json.load(f)
    if not isinstance(rows, list):
        raise ValueError(f"Expected list metadata: {metadata}")
    paths = []
    seen = set()
    for row in rows:
        if not isinstance(row, dict):
            continue
        value = row.get("original_video")
        if not isinstance(value, str) or not value:
            continue
        path = Path(value)
        if path in seen:
            continue
        seen.add(path)
        paths.append(path)
    paths = [path for idx, path in enumerate(paths) if idx % num_shards == shard_index]
    if limit is not None:
        paths = paths[: max(limit, 0)]
    return paths


def flow_path_for_video(video_path: Path, flow_name: str) -> Path:
    return video_path.with_name(flow_name)


def write_h264_video(frames_bgr: List[np.ndarray], output_path: Path, fps: float, width: int, height: int):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_mp4v = output_path.with_suffix(output_path.suffix + ".tmp_mp4v.mp4")
    tmp_h264 = output_path.with_suffix(output_path.suffix + ".tmp_h264.mp4")
    for path in (tmp_mp4v, tmp_h264):
        if path.exists():
            path.unlink()
    writer = cv2.VideoWriter(
        str(tmp_mp4v),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
        isColor=True,
    )
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open VideoWriter: {tmp_mp4v}")
    for frame in frames_bgr:
        if frame.shape[1] != width or frame.shape[0] != height:
            frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_LINEAR)
        writer.write(frame)
    writer.release()

    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(tmp_mp4v),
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
        str(tmp_h264),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    os.replace(tmp_h264, output_path)
    if tmp_mp4v.exists():
        tmp_mp4v.unlink()


def process_single_video(
    video_path: Path,
    output_path: Path,
    model,
    transforms,
    device: str,
    max_flow: float,
    pair_batch_size: int,
) -> bool:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return False

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 10.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    if len(frames) < 2:
        return False

    img_tensors = torch.from_numpy(np.array(frames)).permute(0, 3, 1, 2).float() / 255.0
    flow_bgr_list = []

    model.eval()
    batch_size = max(pair_batch_size, 1)
    with torch.no_grad():
        total_pairs = len(frames) - 1
        for start in range(0, total_pairs, batch_size):
            end = min(start + batch_size, total_pairs)
            img1 = img_tensors[start:end].contiguous()
            img2 = img_tensors[start + 1 : end + 1].contiguous()
            img1, img2 = transforms(img1, img2)
            img1 = img1.contiguous()
            img2 = img2.contiguous()

            orig_h, orig_w = img1.shape[-2], img1.shape[-1]
            pad_h = (8 - orig_h % 8) % 8
            pad_w = (8 - orig_w % 8) % 8
            if pad_h or pad_w:
                img1 = nnf.pad(img1, (0, pad_w, 0, pad_h))
                img2 = nnf.pad(img2, (0, pad_w, 0, pad_h))

            img1 = img1.contiguous().to(device)
            img2 = img2.contiguous().to(device)
            predicted_flows = _infer_flows_with_retry(model, img1, img2)
            for flow in predicted_flows:
                flow = flow[:, :orig_h, :orig_w]
                flow_np = flow.detach().cpu().numpy().transpose(1, 2, 0)
                flow_bgr_list.append(flow_to_color(flow_np, max_flow=max_flow, convert_to_bgr=True))

    if len(flow_bgr_list) == len(frames) - 1:
        flow_bgr_list.append(flow_bgr_list[-1].copy())
    if len(flow_bgr_list) != len(frames):
        raise RuntimeError(f"Flow length mismatch for {video_path}: frames={len(frames)} flows={len(flow_bgr_list)}")
    write_h264_video(flow_bgr_list, output_path, fps, width, height)
    return True


def run_worker(args) -> int:
    video_paths = load_video_paths(args.metadata, args.shard_index, args.num_shards, args.limit)
    print(
        json.dumps(
            {
                "mode": "worker",
                "metadata": str(args.metadata),
                "num_videos": len(video_paths),
                "device": args.device,
                "flow_name": args.flow_name,
                "shard_index": args.shard_index,
                "num_shards": args.num_shards,
                "pair_batch_size": args.pair_batch_size,
            }
        ),
        flush=True,
    )
    model, transforms = build_model(args.weights_path, args.device)
    counts: Dict[str, int] = {"encoded": 0, "skip_existing": 0, "missing_source": 0, "failed": 0}
    failures = []

    for video_path in tqdm(video_paths, desc=f"bridgev2 RAFT shard {args.shard_index}", unit="video", dynamic_ncols=True):
        output_path = flow_path_for_video(video_path, args.flow_name)
        if not video_path.is_file():
            counts["missing_source"] += 1
            continue
        if output_path.is_file() and not args.overwrite:
            counts["skip_existing"] += 1
            continue
        try:
            ok = process_single_video(
                video_path=video_path,
                output_path=output_path,
                model=model,
                transforms=transforms,
                device=args.device,
                max_flow=args.max_flow,
                pair_batch_size=args.pair_batch_size,
            )
            counts["encoded" if ok else "failed"] += 1
            if not ok:
                failures.append({"video": str(video_path), "reason": "process_returned_false"})
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower() and args.pair_batch_size > 1:
                if args.device.startswith("cuda"):
                    torch.cuda.empty_cache()
                gc.collect()
                try:
                    ok = process_single_video(video_path, output_path, model, transforms, args.device, args.max_flow, 1)
                    counts["encoded" if ok else "failed"] += 1
                    if not ok:
                        failures.append({"video": str(video_path), "reason": "oom_retry_returned_false"})
                except Exception as retry_exc:
                    counts["failed"] += 1
                    failures.append({"video": str(video_path), "reason": repr(retry_exc)})
            else:
                counts["failed"] += 1
                failures.append({"video": str(video_path), "reason": repr(exc)})
        except Exception as exc:
            counts["failed"] += 1
            failures.append({"video": str(video_path), "reason": repr(exc)})
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()
        gc.collect()

    summary = {
        "mode": "worker_done",
        "shard_index": args.shard_index,
        "num_shards": args.num_shards,
        "counts": counts,
        "failures": failures[:100],
    }
    print(json.dumps(summary), flush=True)
    return 1 if counts["failed"] else 0


def run_launcher(args) -> int:
    gpu_ids = [gpu.strip() for gpu in args.gpus.split(",") if gpu.strip()]
    if not gpu_ids:
        raise ValueError("--gpus must not be empty in launcher mode.")
    args.log_dir.mkdir(parents=True, exist_ok=True)
    procs = []
    print(
        json.dumps(
            {
                "mode": "launcher",
                "gpus": gpu_ids,
                "metadata": str(args.metadata),
                "flow_name": args.flow_name,
                "log_dir": str(args.log_dir),
            }
        ),
        flush=True,
    )
    for shard_index, gpu_id in enumerate(gpu_ids):
        log_path = args.log_dir / f"gpu{gpu_id}_shard{shard_index}.log"
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--metadata",
            str(args.metadata),
            "--weights-path",
            str(args.weights_path),
            "--device",
            "cuda:0",
            "--flow-name",
            args.flow_name,
            "--max-flow",
            str(args.max_flow),
            "--pair-batch-size",
            str(args.pair_batch_size),
            "--shard-index",
            str(shard_index),
            "--num-shards",
            str(len(gpu_ids)),
            "--log-dir",
            str(args.log_dir),
        ]
        if args.overwrite:
            cmd.append("--overwrite")
        if args.limit is not None:
            cmd.extend(["--limit", str(args.limit)])
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = gpu_id
        log_file = log_path.open("w")
        proc = subprocess.Popen(cmd, env=env, stdout=log_file, stderr=subprocess.STDOUT)
        procs.append((gpu_id, shard_index, proc, log_file, log_path))
        print(json.dumps({"mode": "spawn", "gpu": gpu_id, "shard": shard_index, "pid": proc.pid, "log": str(log_path)}), flush=True)

    exit_code = 0
    launcher_report = {"metadata": str(args.metadata), "flow_name": args.flow_name, "workers": []}
    for gpu_id, shard_index, proc, log_file, log_path in procs:
        rc = proc.wait()
        log_file.close()
        worker = {"gpu": gpu_id, "shard": shard_index, "returncode": rc, "log": str(log_path)}
        launcher_report["workers"].append(worker)
        print(json.dumps({"mode": "wait", **worker}), flush=True)
        if rc != 0:
            exit_code = rc
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(launcher_report, indent=2), encoding="utf-8")
    return exit_code


def main() -> int:
    args = parse_args()
    if args.gpus:
        return run_launcher(args)
    return run_worker(args)


if __name__ == "__main__":
    raise SystemExit(main())
