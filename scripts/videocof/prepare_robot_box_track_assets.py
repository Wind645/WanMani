#!/usr/bin/env python3

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create a box-based keypoints NPZ and translate tracked keypoints between detection centers."
    )
    parser.add_argument("--source-detections-json", required=True)
    parser.add_argument("--target-detections-json", required=True)
    parser.add_argument("--image-width", type=int, required=True)
    parser.add_argument("--image-height", type=int, required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--input-track-npz", default=None)
    parser.add_argument("--grid-points", type=int, default=21)
    return parser.parse_args()


def load_top_detection(path: Path) -> Dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    detections = payload.get("detections") or []
    if not detections:
        raise RuntimeError(f"No detections found in {path}")
    detections = sorted(
        detections,
        key=lambda item: (float(item.get("score", 0.0)), box_area(item.get("bbox_xyxy", []))),
        reverse=True,
    )
    top = detections[0]
    bbox = top.get("bbox_xyxy")
    if not isinstance(bbox, list) or len(bbox) != 4:
        raise RuntimeError(f"Invalid bbox_xyxy in {path}: {bbox}")
    return {
        "label": str(top.get("label", "")),
        "score": float(top.get("score", 0.0)),
        "bbox_xyxy": [float(v) for v in bbox],
    }


def box_area(bbox_xyxy: Any) -> float:
    if not isinstance(bbox_xyxy, (list, tuple)) or len(bbox_xyxy) != 4:
        return 0.0
    x0, y0, x1, y1 = [float(v) for v in bbox_xyxy]
    return max(0.0, x1 - x0) * max(0.0, y1 - y0)


def box_center(bbox_xyxy: Tuple[float, float, float, float]) -> np.ndarray:
    x0, y0, x1, y1 = [float(v) for v in bbox_xyxy]
    return np.asarray([(x0 + x1) * 0.5, (y0 + y1) * 0.5], dtype=np.float32)


def make_box_keypoints_npz(
    bbox_xyxy: Tuple[float, float, float, float],
    *,
    image_width: int,
    image_height: int,
    grid_points: int,
    out_path: Path,
) -> None:
    count = max(1, int(grid_points))
    cols = max(1, int(np.ceil(np.sqrt(count))))
    rows = max(1, int(np.ceil(count / cols)))
    x0, y0, x1, y1 = [float(v) for v in bbox_xyxy]
    xs = np.linspace(x0, x1, num=cols, dtype=np.float32)
    ys = np.linspace(y0, y1, num=rows, dtype=np.float32)
    grid = np.stack(np.meshgrid(xs, ys, indexing="xy"), axis=-1).reshape(-1, 2)
    if grid.shape[0] > count:
        pick = np.linspace(0, grid.shape[0] - 1, num=count, dtype=np.int64)
        grid = grid[pick]
    conf = np.ones((grid.shape[0], 1), dtype=np.float32)
    hand = np.concatenate([grid, conf], axis=1)

    keypoints_2d = np.full((1, 2, 21, 3), np.nan, dtype=np.float32)
    keypoints_2d[0, 0, :, 2] = 0.0
    keypoints_2d[0, 0, : hand.shape[0], :] = hand
    valid = np.zeros((1, 2), dtype=bool)
    valid[0, 0] = True

    np.savez_compressed(
        out_path,
        keypoints_2d=keypoints_2d,
        valid=valid,
        frame_indices=np.asarray([0], dtype=np.int32),
        image_size_wh=np.asarray([int(image_width), int(image_height)], dtype=np.int32),
    )


def shift_finite_xy(array: np.ndarray, delta_xy: np.ndarray, width: int, height: int) -> np.ndarray:
    out = np.array(array, copy=True)
    if out.size <= 0:
        return out
    if out.shape[-1] < 2:
        return out
    x = out[..., 0]
    y = out[..., 1]
    valid = np.isfinite(x) & np.isfinite(y)
    x[valid] = np.clip(x[valid] + float(delta_xy[0]), 0.0, float(max(width - 1, 0)))
    y[valid] = np.clip(y[valid] + float(delta_xy[1]), 0.0, float(max(height - 1, 0)))
    out[..., 0] = x
    out[..., 1] = y
    return out


def translate_track_npz(
    in_path: Path,
    out_path: Path,
    *,
    delta_xy: np.ndarray,
    image_width: int,
    image_height: int,
) -> Dict[str, Any]:
    with np.load(in_path, allow_pickle=True) as payload:
        out: Dict[str, Any] = {key: payload[key] for key in payload.files}

    for key in ("keypoints_2d", "sampled_query_uv_px", "candidate_query_uv_px", "d4rt_track_uv_px"):
        if key in out:
            out[key] = shift_finite_xy(out[key], delta_xy, image_width, image_height)

    np.savez_compressed(out_path, **out)
    return {
        "input_track_npz": str(in_path),
        "output_track_npz": str(out_path),
        "shift_delta_xy": [float(delta_xy[0]), float(delta_xy[1])],
    }


def main() -> int:
    args = parse_args()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    source_detection = load_top_detection(Path(args.source_detections_json).resolve())
    target_detection = load_top_detection(Path(args.target_detections_json).resolve())
    source_center = box_center(tuple(source_detection["bbox_xyxy"]))
    target_center = box_center(tuple(target_detection["bbox_xyxy"]))
    delta_xy = target_center - source_center

    source_box_npz = output_dir / "source_box_keypoints_2d.npz"
    make_box_keypoints_npz(
        tuple(source_detection["bbox_xyxy"]),
        image_width=int(args.image_width),
        image_height=int(args.image_height),
        grid_points=int(args.grid_points),
        out_path=source_box_npz,
    )

    summary: Dict[str, Any] = {
        "source_detection": source_detection,
        "target_detection": target_detection,
        "source_center_xy": [float(v) for v in source_center],
        "target_center_xy": [float(v) for v in target_center],
        "shift_delta_xy": [float(v) for v in delta_xy],
        "source_box_keypoints_npz": str(source_box_npz),
        "image_size_wh": [int(args.image_width), int(args.image_height)],
    }

    if args.input_track_npz:
        translated_npz = output_dir / "translated_robot_mask_tracks_keypoints_2d_compatible.npz"
        summary["translated_track"] = translate_track_npz(
            Path(args.input_track_npz).resolve(),
            translated_npz,
            delta_xy=delta_xy,
            image_width=int(args.image_width),
            image_height=int(args.image_height),
        )

    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
