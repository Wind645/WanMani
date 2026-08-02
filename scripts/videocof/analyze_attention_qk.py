#!/usr/bin/env python

import argparse
import json
import math
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw


def parse_args():
    parser = argparse.ArgumentParser(description="Reconstruct frame-level attention maps from saved Wan Q/K snapshots.")
    parser.add_argument("input_path", type=str, help="Path to a snapshot .pt file or a manifest.json file.")
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--step", type=int, default=None, help="Optional manifest filter.")
    parser.add_argument("--layer", type=int, default=None, help="Optional manifest filter.")
    parser.add_argument(
        "--query_chunk_size",
        type=int,
        default=256,
        help="Number of query tokens per SDPA chunk. Smaller values reduce memory at the cost of runtime.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="Computation device for the offline reconstruction.",
    )
    return parser.parse_args()


def choose_device(name: str) -> torch.device:
    if name == "cpu":
        return torch.device("cpu")
    if name == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested for analysis but is not available.")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_manifest(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def resolve_snapshot_jobs(
    input_path: str,
    *,
    step: Optional[int],
    layer: Optional[int],
    output_dir: Optional[str],
) -> List[Tuple[str, str]]:
    if input_path.endswith(".pt"):
        snapshot_path = os.path.abspath(input_path)
        if output_dir is None:
            snapshot_stem = os.path.splitext(os.path.basename(snapshot_path))[0]
            output_dir = os.path.join(os.path.dirname(snapshot_path), f"{snapshot_stem}_analysis")
        return [(snapshot_path, output_dir)]

    manifest_path = os.path.abspath(input_path)
    manifest = load_manifest(manifest_path)
    manifest_dir = os.path.dirname(manifest_path)
    base_output_dir = output_dir or os.path.join(manifest_dir, "analysis")
    jobs: List[Tuple[str, str]] = []
    snapshots = manifest.get("snapshots", [])
    for snapshot in snapshots:
        if step is not None and int(snapshot.get("step_idx", -1)) != int(step):
            continue
        if layer is not None and int(snapshot.get("layer_idx", -1)) != int(layer):
            continue
        snapshot_file = snapshot.get("path") or snapshot.get("file")
        if not snapshot_file:
            continue
        snapshot_path = snapshot_file if os.path.isabs(snapshot_file) else os.path.join(manifest_dir, snapshot_file)
        snapshot_stem = os.path.splitext(os.path.basename(snapshot_path))[0]
        job_output_dir = os.path.join(base_output_dir, snapshot_stem)
        jobs.append((os.path.abspath(snapshot_path), job_output_dir))
    if not jobs:
        raise ValueError(f"No snapshots matched the requested filters in {manifest_path}")
    return jobs


def load_snapshot(path: str) -> Dict[str, Any]:
    return torch.load(path, map_location="cpu")


def build_frame_indicator_value_tensor(
    *,
    num_frames: int,
    tokens_per_frame: int,
    num_heads: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    frame_ids = torch.arange(num_frames, device=device, dtype=torch.long).repeat_interleave(tokens_per_frame)
    indicator = F.one_hot(frame_ids, num_classes=num_frames).to(dtype=dtype)
    return indicator.unsqueeze(0).unsqueeze(0).expand(1, num_heads, -1, -1)


def compute_frame_to_frame_attention(
    snapshot: Dict[str, Any],
    device: torch.device,
    query_chunk_size: int,
) -> Tuple[np.ndarray, np.ndarray]:
    q = snapshot["q"]
    k = snapshot["k"]
    if not torch.is_tensor(q) or not torch.is_tensor(k):
        raise ValueError("Snapshot is missing tensor Q/K payloads.")

    grid_sizes = snapshot["grid_sizes"]
    if torch.is_tensor(grid_sizes):
        frame_count, grid_h, grid_w = (int(value) for value in grid_sizes.tolist())
    else:
        frame_count, grid_h, grid_w = (int(value) for value in grid_sizes)
    tokens_per_frame = int(grid_h * grid_w)
    expected_tokens = int(frame_count * tokens_per_frame)
    if int(q.shape[0]) != expected_tokens:
        raise ValueError(
            f"Snapshot token count {q.shape[0]} does not match grid_sizes product {expected_tokens}. "
            "This analyzer expects unpadded self-attention tokens only."
        )

    num_heads = int(snapshot.get("num_heads") or q.shape[1])
    compute_dtype = q.dtype
    if device.type == "cpu":
        compute_dtype = torch.float32
    elif compute_dtype not in (torch.float16, torch.bfloat16):
        compute_dtype = torch.float16

    q = q.permute(1, 0, 2).unsqueeze(0).to(device=device, dtype=compute_dtype)
    k = k.permute(1, 0, 2).unsqueeze(0).to(device=device, dtype=compute_dtype)
    v = build_frame_indicator_value_tensor(
        num_frames=frame_count,
        tokens_per_frame=tokens_per_frame,
        num_heads=num_heads,
        device=device,
        dtype=compute_dtype,
    )

    if query_chunk_size <= 0:
        raise ValueError(f"query_chunk_size must be positive, got {query_chunk_size}")

    frame_attention_sums = torch.zeros(
        (num_heads, frame_count, frame_count),
        device=device,
        dtype=torch.float32,
    )
    with torch.no_grad():
        for query_frame_idx in range(frame_count):
            frame_start = query_frame_idx * tokens_per_frame
            frame_end = frame_start + tokens_per_frame
            for chunk_start in range(frame_start, frame_end, query_chunk_size):
                chunk_end = min(chunk_start + query_chunk_size, frame_end)
                q_chunk = q[:, :, chunk_start:chunk_end, :]
                chunk_attention = F.scaled_dot_product_attention(q_chunk, k, v, dropout_p=0.0)
                frame_attention_sums[:, query_frame_idx, :] += (
                    chunk_attention.squeeze(0).sum(dim=1).to(torch.float32)
                )

    frame_attention_by_head = frame_attention_sums / float(tokens_per_frame)
    frame_attention = frame_attention_by_head.mean(dim=0)
    return (
        frame_attention.detach().cpu().numpy(),
        frame_attention_by_head.detach().cpu().numpy(),
    )


def compute_temporal_offset_curve(frame_to_frame: np.ndarray) -> np.ndarray:
    num_frames = int(frame_to_frame.shape[0])
    offsets = np.arange(-(num_frames - 1), num_frames, dtype=np.int32)
    values = []
    for offset in offsets:
        values.append(float(np.diag(frame_to_frame, k=int(offset)).mean()))
    return np.stack([offsets, np.asarray(values, dtype=np.float32)], axis=1)


def extract_segments(snapshot: Dict[str, Any]) -> List[Tuple[str, int, int]]:
    segment_metadata = snapshot.get("segment_metadata") or {}
    segments: List[Tuple[str, int, int]] = []
    for key in ("source", "ground", "target"):
        frame_range = segment_metadata.get(key, {}).get("frame_range")
        if frame_range and len(frame_range) == 2:
            start = int(frame_range[0])
            end = int(frame_range[1])
            if end > start:
                segments.append((key, start, end))
    return segments


def segment_boundaries(segments: Sequence[Tuple[str, int, int]]) -> List[int]:
    return [int(end) for _, _, end in segments[:-1] if end > 0]


def zero_diagonal(matrix: np.ndarray) -> np.ndarray:
    out = np.array(matrix, copy=True)
    np.fill_diagonal(out, 0.0)
    return out


def zero_same_segment_blocks(
    matrix: np.ndarray,
    segments: Sequence[Tuple[str, int, int]],
) -> np.ndarray:
    out = np.array(matrix, copy=True)
    for _, start, end in segments:
        out[start:end, start:end] = 0.0
    return out


def compute_segment_attention_by_query(
    matrix: np.ndarray,
    segments: Sequence[Tuple[str, int, int]],
) -> Tuple[np.ndarray, List[str]]:
    names = [name for name, _, _ in segments]
    values = np.zeros((matrix.shape[0], len(segments)), dtype=np.float32)
    for col_idx, (_, start, end) in enumerate(segments):
        values[:, col_idx] = matrix[:, start:end].sum(axis=1)
    return values, names


def compute_segment_attention_summary(
    matrix: np.ndarray,
    segments: Sequence[Tuple[str, int, int]],
) -> Dict[str, Dict[str, float]]:
    summary: Dict[str, Dict[str, float]] = {}
    for query_name, query_start, query_end in segments:
        rows = matrix[query_start:query_end]
        query_summary: Dict[str, float] = {}
        for key_name, key_start, key_end in segments:
            query_summary[key_name] = float(rows[:, key_start:key_end].sum(axis=1).mean())
        summary[query_name] = query_summary
    return summary


def save_json(path: str, payload: Dict[str, Any]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def ensure_dir(root: str, name: str) -> str:
    path = os.path.join(root, name)
    os.makedirs(path, exist_ok=True)
    return path


def row_normalize(matrix: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float32)
    denom = matrix.sum(axis=1, keepdims=True)
    denom = np.maximum(denom, eps)
    return matrix / denom


def compute_query_metric_curves(frame_to_frame: np.ndarray) -> Dict[str, np.ndarray]:
    matrix = row_normalize(frame_to_frame)
    num_frames = int(matrix.shape[0])
    positions = np.arange(num_frames, dtype=np.float32)
    offsets = positions[None, :] - positions[:, None]
    entropy = -(matrix * np.log(np.clip(matrix, 1e-8, None))).sum(axis=1) / math.log(max(num_frames, 2))
    expected_offset = (matrix * offsets).sum(axis=1)
    mean_abs_offset = (matrix * np.abs(offsets)).sum(axis=1)
    same_frame_mass = np.diag(matrix)
    local_mass_r1 = (matrix * (np.abs(offsets) <= 1)).sum(axis=1)
    long_range_mass_ge4 = (matrix * (np.abs(offsets) >= 4)).sum(axis=1)
    past_mass = np.tril(matrix, k=-1).sum(axis=1)
    future_mass = np.triu(matrix, k=1).sum(axis=1)
    past_future_bias = (future_mass - past_mass) / np.maximum(future_mass + past_mass, 1e-8)
    return {
        "entropy": entropy.astype(np.float32),
        "expected_offset": expected_offset.astype(np.float32),
        "mean_abs_offset": mean_abs_offset.astype(np.float32),
        "same_frame_mass": same_frame_mass.astype(np.float32),
        "local_mass_r1": local_mass_r1.astype(np.float32),
        "long_range_mass_ge4": long_range_mass_ge4.astype(np.float32),
        "past_future_bias": past_future_bias.astype(np.float32),
    }


def compute_frequency_analysis(matrix: np.ndarray) -> Dict[str, np.ndarray]:
    matrix = row_normalize(matrix)
    spectrum = np.abs(np.fft.rfft(matrix, axis=1)).astype(np.float32)
    frequencies = np.fft.rfftfreq(matrix.shape[1], d=1.0).astype(np.float32)
    spectrum_no_dc = spectrum[:, 1:] if spectrum.shape[1] > 1 else spectrum[:, :0]
    frequencies_no_dc = frequencies[1:] if frequencies.shape[0] > 1 else frequencies[:0]

    power = spectrum_no_dc ** 2
    if power.shape[1] == 0:
        low_high_ratio = np.zeros((matrix.shape[0],), dtype=np.float32)
        peak_frequency = np.zeros((matrix.shape[0],), dtype=np.float32)
    else:
        cutoff = 0.25
        low_mask = frequencies_no_dc <= cutoff
        high_mask = frequencies_no_dc > cutoff
        low_energy = power[:, low_mask].sum(axis=1)
        high_energy = power[:, high_mask].sum(axis=1)
        low_high_ratio = high_energy / np.maximum(low_energy + high_energy, 1e-8)
        peak_indices = np.argmax(spectrum_no_dc, axis=1)
        peak_frequency = frequencies_no_dc[peak_indices]

    return {
        "frequencies": frequencies,
        "frequencies_no_dc": frequencies_no_dc,
        "spectrum": spectrum,
        "spectrum_no_dc": spectrum_no_dc,
        "mean_spectrum": spectrum.mean(axis=0).astype(np.float32),
        "mean_spectrum_no_dc": spectrum_no_dc.mean(axis=0).astype(np.float32) if spectrum_no_dc.size else np.zeros((0,), dtype=np.float32),
        "high_frequency_ratio": low_high_ratio.astype(np.float32),
        "peak_frequency": peak_frequency.astype(np.float32),
    }


def save_heatmap_png(
    matrix: np.ndarray,
    path: str,
    *,
    row_boundaries: Sequence[int] = (),
    col_boundaries: Sequence[int] = (),
) -> None:
    matrix = np.asarray(matrix, dtype=np.float32)
    low = float(matrix.min())
    high = float(matrix.max())
    if math.isclose(low, high):
        normalized = np.zeros_like(matrix, dtype=np.float32)
    else:
        normalized = (matrix - low) / (high - low)

    image = Image.fromarray(np.clip(normalized * 255.0, 0, 255).astype(np.uint8), mode="L")
    scale = max(8, 256 // max(matrix.shape[0], 1))
    image = image.resize((matrix.shape[1] * scale, matrix.shape[0] * scale), resample=Image.Resampling.NEAREST)
    image = image.convert("RGB")
    draw = ImageDraw.Draw(image)
    for boundary in col_boundaries:
        coord = boundary * scale
        draw.line([(coord, 0), (coord, image.height)], fill=(255, 64, 64), width=1)
    for boundary in row_boundaries:
        coord = boundary * scale
        draw.line([(0, coord), (image.width, coord)], fill=(255, 64, 64), width=1)
    image.save(path)


def save_curve_png(curve: np.ndarray, path: str) -> None:
    width, height = 800, 320
    margin_left, margin_right, margin_top, margin_bottom = 48, 16, 16, 36
    image = Image.new("RGB", (width, height), color=(255, 255, 255))
    draw = ImageDraw.Draw(image)

    x_values = curve[:, 0].astype(np.float32)
    y_values = curve[:, 1].astype(np.float32)
    x_min, x_max = float(x_values.min()), float(x_values.max())
    y_min, y_max = float(y_values.min()), float(y_values.max())
    if math.isclose(y_min, y_max):
        y_min -= 1.0
        y_max += 1.0

    def map_x(value: float) -> float:
        if math.isclose(x_min, x_max):
            return margin_left
        usable_width = width - margin_left - margin_right
        return margin_left + ((value - x_min) / (x_max - x_min)) * usable_width

    def map_y(value: float) -> float:
        usable_height = height - margin_top - margin_bottom
        return height - margin_bottom - ((value - y_min) / (y_max - y_min)) * usable_height

    draw.line([(margin_left, margin_top), (margin_left, height - margin_bottom)], fill=(0, 0, 0), width=1)
    draw.line([(margin_left, height - margin_bottom), (width - margin_right, height - margin_bottom)], fill=(0, 0, 0), width=1)

    if x_min <= 0.0 <= x_max:
        x_zero = map_x(0.0)
        draw.line([(x_zero, margin_top), (x_zero, height - margin_bottom)], fill=(200, 200, 200), width=1)

    points = [(map_x(float(x_val)), map_y(float(y_val))) for x_val, y_val in curve]
    if len(points) >= 2:
        draw.line(points, fill=(31, 119, 180), width=2)

    image.save(path)


def save_series_png(
    values: np.ndarray,
    path: str,
    *,
    boundaries: Sequence[int] = (),
    zero_line: bool = False,
) -> None:
    values = np.asarray(values, dtype=np.float32)
    width, height = 800, 320
    margin_left, margin_right, margin_top, margin_bottom = 48, 16, 16, 36
    image = Image.new("RGB", (width, height), color=(255, 255, 255))
    draw = ImageDraw.Draw(image)

    x_values = np.arange(values.shape[0], dtype=np.float32)
    y_min, y_max = float(values.min()), float(values.max())
    if math.isclose(y_min, y_max):
        y_min -= 1.0
        y_max += 1.0

    def map_x(value: float) -> float:
        if len(x_values) <= 1:
            return margin_left
        usable_width = width - margin_left - margin_right
        return margin_left + (value / float(len(x_values) - 1)) * usable_width

    def map_y(value: float) -> float:
        usable_height = height - margin_top - margin_bottom
        return height - margin_bottom - ((value - y_min) / (y_max - y_min)) * usable_height

    draw.line([(margin_left, margin_top), (margin_left, height - margin_bottom)], fill=(0, 0, 0), width=1)
    draw.line([(margin_left, height - margin_bottom), (width - margin_right, height - margin_bottom)], fill=(0, 0, 0), width=1)

    if zero_line and y_min <= 0.0 <= y_max:
        y_zero = map_y(0.0)
        draw.line([(margin_left, y_zero), (width - margin_right, y_zero)], fill=(200, 200, 200), width=1)

    for boundary in boundaries:
        if len(x_values) <= 1:
            continue
        x_coord = map_x(float(boundary))
        draw.line([(x_coord, margin_top), (x_coord, height - margin_bottom)], fill=(255, 64, 64), width=1)

    points = [(map_x(float(x_val)), map_y(float(y_val))) for x_val, y_val in zip(x_values, values)]
    if len(points) >= 2:
        draw.line(points, fill=(31, 119, 180), width=2)
    elif points:
        x_coord, y_coord = points[0]
        draw.ellipse((x_coord - 2, y_coord - 2, x_coord + 2, y_coord + 2), fill=(31, 119, 180))

    image.save(path)


def analyze_snapshot(
    snapshot_path: str,
    output_dir: str,
    device: torch.device,
    query_chunk_size: int,
) -> Dict[str, str]:
    snapshot = load_snapshot(snapshot_path)
    os.makedirs(output_dir, exist_ok=True)
    heatmaps_dir = ensure_dir(output_dir, "heatmaps")
    curves_dir = ensure_dir(output_dir, "curves")
    target_dir = ensure_dir(output_dir, "target")
    frequency_dir = ensure_dir(output_dir, "frequency")
    metadata_dir = ensure_dir(output_dir, "metadata")

    frame_to_frame, frame_to_frame_by_head = compute_frame_to_frame_attention(snapshot, device, query_chunk_size)
    temporal_offset = compute_temporal_offset_curve(frame_to_frame)
    segments = extract_segments(snapshot)
    boundaries = segment_boundaries(segments)
    frame_to_frame_no_diag = zero_diagonal(frame_to_frame)
    temporal_offset_no_diag = compute_temporal_offset_curve(frame_to_frame_no_diag)
    frame_to_frame_cross_segment = zero_same_segment_blocks(frame_to_frame, segments)
    head_std_frame_to_frame = frame_to_frame_by_head.std(axis=0)
    segment_attention_by_query, segment_names = compute_segment_attention_by_query(frame_to_frame, segments)
    segment_attention_summary = compute_segment_attention_summary(frame_to_frame, segments)
    query_metric_curves = compute_query_metric_curves(frame_to_frame)
    global_frequency = compute_frequency_analysis(frame_to_frame_no_diag)

    frame_to_frame_npy = os.path.join(heatmaps_dir, "frame_to_frame.npy")
    frame_to_frame_png = os.path.join(heatmaps_dir, "frame_to_frame.png")
    temporal_offset_npy = os.path.join(curves_dir, "temporal_offset.npy")
    temporal_offset_png = os.path.join(curves_dir, "temporal_offset.png")
    frame_to_frame_no_diag_npy = os.path.join(heatmaps_dir, "frame_to_frame_no_diag.npy")
    frame_to_frame_no_diag_png = os.path.join(heatmaps_dir, "frame_to_frame_no_diag.png")
    temporal_offset_no_diag_npy = os.path.join(curves_dir, "temporal_offset_no_diag.npy")
    temporal_offset_no_diag_png = os.path.join(curves_dir, "temporal_offset_no_diag.png")
    frame_to_frame_cross_segment_npy = os.path.join(heatmaps_dir, "frame_to_frame_cross_segment.npy")
    frame_to_frame_cross_segment_png = os.path.join(heatmaps_dir, "frame_to_frame_cross_segment.png")
    head_std_frame_to_frame_npy = os.path.join(heatmaps_dir, "head_std_frame_to_frame.npy")
    head_std_frame_to_frame_png = os.path.join(heatmaps_dir, "head_std_frame_to_frame.png")
    segment_attention_by_query_npy = os.path.join(heatmaps_dir, "segment_attention_by_query.npy")
    segment_attention_by_query_png = os.path.join(heatmaps_dir, "segment_attention_by_query.png")
    segment_attention_summary_json = os.path.join(metadata_dir, "segment_attention_summary.json")
    query_metrics_json = os.path.join(metadata_dir, "query_metric_curves.json")
    global_frequency_json = os.path.join(metadata_dir, "global_frequency_analysis.json")

    np.save(frame_to_frame_npy, frame_to_frame.astype(np.float32))
    np.save(temporal_offset_npy, temporal_offset.astype(np.float32))
    np.save(frame_to_frame_no_diag_npy, frame_to_frame_no_diag.astype(np.float32))
    np.save(temporal_offset_no_diag_npy, temporal_offset_no_diag.astype(np.float32))
    np.save(frame_to_frame_cross_segment_npy, frame_to_frame_cross_segment.astype(np.float32))
    np.save(head_std_frame_to_frame_npy, head_std_frame_to_frame.astype(np.float32))
    np.save(segment_attention_by_query_npy, segment_attention_by_query.astype(np.float32))
    save_heatmap_png(
        frame_to_frame,
        frame_to_frame_png,
        row_boundaries=boundaries,
        col_boundaries=boundaries,
    )
    save_curve_png(temporal_offset, temporal_offset_png)
    save_heatmap_png(
        frame_to_frame_no_diag,
        frame_to_frame_no_diag_png,
        row_boundaries=boundaries,
        col_boundaries=boundaries,
    )
    save_curve_png(temporal_offset_no_diag, temporal_offset_no_diag_png)
    save_heatmap_png(
        frame_to_frame_cross_segment,
        frame_to_frame_cross_segment_png,
        row_boundaries=boundaries,
        col_boundaries=boundaries,
    )
    save_heatmap_png(
        head_std_frame_to_frame,
        head_std_frame_to_frame_png,
        row_boundaries=boundaries,
        col_boundaries=boundaries,
    )
    save_heatmap_png(segment_attention_by_query, segment_attention_by_query_png, row_boundaries=boundaries)
    save_json(
        segment_attention_summary_json,
        {
            "segment_names": segment_names,
            "segment_attention_mass_mean": segment_attention_summary,
        },
    )
    save_json(
        query_metrics_json,
        {name: values.tolist() for name, values in query_metric_curves.items()},
    )
    save_json(
        global_frequency_json,
        {
            "frequencies": global_frequency["frequencies"].tolist(),
            "frequencies_no_dc": global_frequency["frequencies_no_dc"].tolist(),
            "mean_spectrum": global_frequency["mean_spectrum"].tolist(),
            "mean_spectrum_no_dc": global_frequency["mean_spectrum_no_dc"].tolist(),
        },
    )

    for metric_name, values in query_metric_curves.items():
        npy_path = os.path.join(curves_dir, f"{metric_name}.npy")
        png_path = os.path.join(curves_dir, f"{metric_name}.png")
        np.save(npy_path, values.astype(np.float32))
        save_series_png(values, png_path, boundaries=boundaries, zero_line=(metric_name == "past_future_bias"))

    global_spectrum_npy = os.path.join(frequency_dir, "frame_to_frame_no_diag_spectrum.npy")
    global_spectrum_png = os.path.join(frequency_dir, "frame_to_frame_no_diag_spectrum.png")
    global_mean_spectrum_npy = os.path.join(frequency_dir, "frame_to_frame_no_diag_mean_spectrum.npy")
    global_mean_spectrum_png = os.path.join(frequency_dir, "frame_to_frame_no_diag_mean_spectrum.png")
    global_high_freq_ratio_npy = os.path.join(frequency_dir, "frame_to_frame_no_diag_high_frequency_ratio.npy")
    global_high_freq_ratio_png = os.path.join(frequency_dir, "frame_to_frame_no_diag_high_frequency_ratio.png")
    global_peak_freq_npy = os.path.join(frequency_dir, "frame_to_frame_no_diag_peak_frequency.npy")
    global_peak_freq_png = os.path.join(frequency_dir, "frame_to_frame_no_diag_peak_frequency.png")

    np.save(global_spectrum_npy, global_frequency["spectrum_no_dc"].astype(np.float32))
    np.save(global_mean_spectrum_npy, global_frequency["mean_spectrum_no_dc"].astype(np.float32))
    np.save(global_high_freq_ratio_npy, global_frequency["high_frequency_ratio"].astype(np.float32))
    np.save(global_peak_freq_npy, global_frequency["peak_frequency"].astype(np.float32))
    save_heatmap_png(global_frequency["spectrum_no_dc"], global_spectrum_png, row_boundaries=boundaries)
    if global_frequency["frequencies_no_dc"].size > 0:
        mean_curve = np.stack(
            [global_frequency["frequencies_no_dc"], global_frequency["mean_spectrum_no_dc"]],
            axis=1,
        )
        save_curve_png(mean_curve, global_mean_spectrum_png)
    save_series_png(global_frequency["high_frequency_ratio"], global_high_freq_ratio_png, boundaries=boundaries)
    save_series_png(global_frequency["peak_frequency"], global_peak_freq_png, boundaries=boundaries)

    segment_index = {name: (start, end) for name, start, end in segments}
    if "target" in segment_index:
        target_start, target_end = segment_index["target"]
        target_queries = frame_to_frame[target_start:target_end]
        target_queries_no_diag = np.array(target_queries, copy=True)
        target_queries_external = np.array(target_queries, copy=True)
        target_query_metric_curves = {name: values[target_start:target_end] for name, values in query_metric_curves.items()}
        for row_offset, frame_idx in enumerate(range(target_start, target_end)):
            target_queries_no_diag[row_offset, frame_idx] = 0.0
        target_queries_external[:, target_start:target_end] = 0.0
        target_segment_attention_by_query = segment_attention_by_query[target_start:target_end]
        target_external_frequency = compute_frequency_analysis(target_queries_external)

        target_queries_npy = os.path.join(target_dir, "target_queries_frame_to_frame.npy")
        target_queries_png = os.path.join(target_dir, "target_queries_frame_to_frame.png")
        target_queries_no_diag_npy = os.path.join(target_dir, "target_queries_no_diag.npy")
        target_queries_no_diag_png = os.path.join(target_dir, "target_queries_no_diag.png")
        target_queries_external_npy = os.path.join(target_dir, "target_queries_external.npy")
        target_queries_external_png = os.path.join(target_dir, "target_queries_external.png")
        target_segment_attention_by_query_npy = os.path.join(target_dir, "target_segment_attention_by_query.npy")
        target_segment_attention_by_query_png = os.path.join(target_dir, "target_segment_attention_by_query.png")
        target_query_metrics_json = os.path.join(metadata_dir, "target_query_metric_curves.json")
        target_frequency_json = os.path.join(metadata_dir, "target_external_frequency_analysis.json")

        np.save(target_queries_npy, target_queries.astype(np.float32))
        np.save(target_queries_no_diag_npy, target_queries_no_diag.astype(np.float32))
        np.save(target_queries_external_npy, target_queries_external.astype(np.float32))
        np.save(target_segment_attention_by_query_npy, target_segment_attention_by_query.astype(np.float32))
        save_heatmap_png(target_queries, target_queries_png, col_boundaries=boundaries)
        save_heatmap_png(target_queries_no_diag, target_queries_no_diag_png, col_boundaries=boundaries)
        save_heatmap_png(target_queries_external, target_queries_external_png, col_boundaries=boundaries)
        save_heatmap_png(target_segment_attention_by_query, target_segment_attention_by_query_png)
        save_json(
            target_query_metrics_json,
            {name: values.tolist() for name, values in target_query_metric_curves.items()},
        )
        save_json(
            target_frequency_json,
            {
                "frequencies": target_external_frequency["frequencies"].tolist(),
                "frequencies_no_dc": target_external_frequency["frequencies_no_dc"].tolist(),
                "mean_spectrum": target_external_frequency["mean_spectrum"].tolist(),
                "mean_spectrum_no_dc": target_external_frequency["mean_spectrum_no_dc"].tolist(),
            },
        )
        for metric_name, values in target_query_metric_curves.items():
            npy_path = os.path.join(target_dir, f"target_{metric_name}.npy")
            png_path = os.path.join(target_dir, f"target_{metric_name}.png")
            np.save(npy_path, values.astype(np.float32))
            save_series_png(values, png_path, zero_line=(metric_name == "past_future_bias"))

        target_spectrum_npy = os.path.join(frequency_dir, "target_queries_external_spectrum.npy")
        target_spectrum_png = os.path.join(frequency_dir, "target_queries_external_spectrum.png")
        target_mean_spectrum_npy = os.path.join(frequency_dir, "target_queries_external_mean_spectrum.npy")
        target_mean_spectrum_png = os.path.join(frequency_dir, "target_queries_external_mean_spectrum.png")
        target_high_freq_ratio_npy = os.path.join(frequency_dir, "target_queries_external_high_frequency_ratio.npy")
        target_high_freq_ratio_png = os.path.join(frequency_dir, "target_queries_external_high_frequency_ratio.png")
        target_peak_freq_npy = os.path.join(frequency_dir, "target_queries_external_peak_frequency.npy")
        target_peak_freq_png = os.path.join(frequency_dir, "target_queries_external_peak_frequency.png")

        np.save(target_spectrum_npy, target_external_frequency["spectrum_no_dc"].astype(np.float32))
        np.save(target_mean_spectrum_npy, target_external_frequency["mean_spectrum_no_dc"].astype(np.float32))
        np.save(target_high_freq_ratio_npy, target_external_frequency["high_frequency_ratio"].astype(np.float32))
        np.save(target_peak_freq_npy, target_external_frequency["peak_frequency"].astype(np.float32))
        save_heatmap_png(target_external_frequency["spectrum_no_dc"], target_spectrum_png)
        if target_external_frequency["frequencies_no_dc"].size > 0:
            mean_curve = np.stack(
                [target_external_frequency["frequencies_no_dc"], target_external_frequency["mean_spectrum_no_dc"]],
                axis=1,
            )
            save_curve_png(mean_curve, target_mean_spectrum_png)
        save_series_png(target_external_frequency["high_frequency_ratio"], target_high_freq_ratio_png)
        save_series_png(target_external_frequency["peak_frequency"], target_peak_freq_png)

    return {
        "snapshot_path": snapshot_path,
        "output_dir": output_dir,
        "frame_to_frame_npy": frame_to_frame_npy,
        "frame_to_frame_png": frame_to_frame_png,
        "temporal_offset_npy": temporal_offset_npy,
        "temporal_offset_png": temporal_offset_png,
        "frame_to_frame_no_diag_npy": frame_to_frame_no_diag_npy,
        "frame_to_frame_no_diag_png": frame_to_frame_no_diag_png,
        "temporal_offset_no_diag_npy": temporal_offset_no_diag_npy,
        "temporal_offset_no_diag_png": temporal_offset_no_diag_png,
        "frame_to_frame_cross_segment_npy": frame_to_frame_cross_segment_npy,
        "frame_to_frame_cross_segment_png": frame_to_frame_cross_segment_png,
        "head_std_frame_to_frame_npy": head_std_frame_to_frame_npy,
        "head_std_frame_to_frame_png": head_std_frame_to_frame_png,
        "segment_attention_by_query_npy": segment_attention_by_query_npy,
        "segment_attention_by_query_png": segment_attention_by_query_png,
        "segment_attention_summary_json": segment_attention_summary_json,
        "query_metrics_json": query_metrics_json,
    }


def main():
    args = parse_args()
    jobs = resolve_snapshot_jobs(
        args.input_path,
        step=args.step,
        layer=args.layer,
        output_dir=args.output_dir,
    )
    device = choose_device(args.device)
    for snapshot_path, output_dir in jobs:
        result = analyze_snapshot(snapshot_path, output_dir, device, args.query_chunk_size)
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
