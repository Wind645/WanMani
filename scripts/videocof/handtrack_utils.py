#!/usr/bin/env python

import glob
import json
import os
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image


KEYPOINT_ARRAY_KEYS = ("keypoints_2d", "hand_keypoints_2d", "pose_keypoints_2d")


def nan_keypoints(source_frames: int, max_hands: int) -> np.ndarray:
    return np.full((source_frames, max_hands, 21, 3), np.nan, dtype=np.float32)


def normalize_keypoints_array(array, source_frames: int, max_hands: int):
    arr = np.asarray(array, dtype=np.float32)
    if arr.ndim == 5 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim == 3:
        if arr.shape[1] == 42 and arr.shape[2] >= 3:
            arr = arr.reshape(arr.shape[0], 2, 21, arr.shape[2])
        elif arr.shape[1] == 21 and arr.shape[2] >= 3:
            arr = arr[:, None, :, :]
        else:
            return None
    elif arr.ndim == 4:
        if arr.shape[0] <= max_hands and arr.shape[1] >= 1 and arr.shape[2] == 21:
            arr = np.transpose(arr, (1, 0, 2, 3))
        elif arr.shape[1] <= max_hands and arr.shape[2] == 21:
            pass
        else:
            return None
    else:
        return None

    if arr.shape[-1] < 3 or arr.shape[2] != 21:
        return None
    arr = arr[..., :3].astype(np.float32, copy=False)

    if arr.shape[0] != source_frames:
        if arr.shape[0] < 1:
            return None
        indices = np.rint(np.linspace(0, arr.shape[0] - 1, source_frames)).astype(np.int64)
        arr = arr[indices]

    if arr.shape[1] > max_hands:
        arr = arr[:, :max_hands]
    if arr.shape[1] < max_hands:
        padded = nan_keypoints(source_frames, max_hands)
        padded[:, : arr.shape[1]] = arr
        arr = padded
    return arr


def load_npz_keypoints(path, source_frames: int, max_hands: int):
    if not path or not os.path.isfile(path):
        return None
    with np.load(path, allow_pickle=True) as payload:
        for key in KEYPOINT_ARRAY_KEYS:
            if key not in payload.files:
                continue
            keypoints = normalize_keypoints_array(payload[key], source_frames, max_hands)
            if keypoints is not None:
                return keypoints
    return None


def keypoints_from_person(person):
    for key in KEYPOINT_ARRAY_KEYS:
        value = person.get(key)
        if value is None:
            continue
        arr = np.asarray(value, dtype=np.float32)
        if arr.ndim == 1 and arr.size >= 63:
            arr = arr[:63].reshape(21, 3)
        if arr.shape == (21, 3):
            return arr
        if arr.ndim == 2 and arr.shape[0] >= 21 and arr.shape[1] >= 3:
            return arr[:21, :3].astype(np.float32, copy=False)
    return None


def load_track_json_keypoints(work_dir, source_frames: int, max_hands: int):
    if not work_dir:
        return None, None
    track_root = os.path.join(work_dir, "dynhamr", "track_preds", "video")
    if not os.path.isdir(track_root):
        return None, None
    track_dirs = [path for path in sorted(glob.glob(os.path.join(track_root, "*"))) if os.path.isdir(path)]
    if not track_dirs:
        return None, None

    keypoints = nan_keypoints(source_frames, max_hands)
    used_tracks = []
    for hand_idx, track_dir in enumerate(track_dirs[:max_hands]):
        files = sorted(glob.glob(os.path.join(track_dir, "*_keypoints.json")))
        numbered = []
        for path in files:
            match = re.search(r"(\d+)_keypoints\.json$", os.path.basename(path))
            if match:
                numbered.append((int(match.group(1)), path))
        if not numbered:
            continue
        min_frame = min(frame_no for frame_no, _ in numbered)
        for frame_no, path in numbered:
            frame_idx = frame_no - min_frame
            if frame_idx < 0 or frame_idx >= source_frames:
                continue
            try:
                with open(path, "r", encoding="utf-8") as f:
                    payload = json.load(f)
            except (OSError, json.JSONDecodeError):
                continue
            people = payload.get("people") if isinstance(payload, dict) else None
            if not people:
                continue
            person_keypoints = keypoints_from_person(people[0])
            if person_keypoints is None:
                continue
            keypoints[frame_idx, hand_idx] = person_keypoints
        used_tracks.append(track_dir)
    if not used_tracks:
        return None, None
    return keypoints, ",".join(used_tracks)


def load_keypoints_2d(entry, source_frames: int, max_hands: int, hand_recon_key: str):
    hand_recon = entry.get(hand_recon_key)
    if not isinstance(hand_recon, dict):
        hand_recon = {}

    npz_paths = [
        hand_recon.get("keypoints_npz"),
        hand_recon.get("keypoints_2d_npz"),
        hand_recon.get("hamer_npz"),
        entry.get("keypoints_npz"),
        entry.get("keypoints_2d_npz"),
        entry.get("hamer_npz"),
    ]
    for path in npz_paths:
        keypoints = load_npz_keypoints(path, source_frames, max_hands)
        if keypoints is not None:
            return keypoints, str(path)

    keypoints, source = load_track_json_keypoints(hand_recon.get("work_dir"), source_frames, max_hands)
    if keypoints is not None:
        return keypoints, source
    return None, ""


def load_explicit_keypoints(path, source_frames: int, max_hands: int):
    if not path:
        return None, ""
    suffix = os.path.splitext(path)[1].lower()
    if suffix == ".npz":
        keypoints = load_npz_keypoints(path, source_frames, max_hands)
        return keypoints, path if keypoints is not None else ""
    if suffix != ".json" or not os.path.isfile(path):
        return None, ""
    try:
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
    except (OSError, json.JSONDecodeError):
        return None, ""
    keypoints = keypoints_from_json_payload(payload, source_frames=source_frames, max_hands=max_hands)
    return keypoints, path if keypoints is not None else ""


def keypoints_from_json_payload(payload, source_frames: int, max_hands: int):
    if payload is None:
        return None
    if isinstance(payload, dict):
        for key in KEYPOINT_ARRAY_KEYS:
            if key in payload:
                return normalize_keypoints_array(payload[key], source_frames, max_hands)
        people = payload.get("people")
        if isinstance(people, list) and people:
            keypoints = keypoints_from_person(people[0])
            if keypoints is None:
                return None
            return normalize_keypoints_array(keypoints[None, None, :, :], source_frames, max_hands)
        for nested_key in ("frames", "tracks", "detections", "predictions"):
            nested = payload.get(nested_key)
            keypoints = keypoints_from_json_payload(nested, source_frames=source_frames, max_hands=max_hands)
            if keypoints is not None:
                return keypoints
        return None
    if isinstance(payload, list):
        frames: List[np.ndarray] = []
        for item in payload:
            frame_arr = _frame_keypoints_from_json_item(item, max_hands=max_hands)
            if frame_arr is None:
                frame_arr = nan_keypoints(1, max_hands)[0]
            frames.append(frame_arr)
        if not frames:
            return None
        return normalize_keypoints_array(np.stack(frames, axis=0), source_frames, max_hands)
    return None


def _frame_keypoints_from_json_item(item, max_hands: int):
    if isinstance(item, dict):
        for key in KEYPOINT_ARRAY_KEYS:
            if key in item:
                arr = normalize_keypoints_array(np.asarray(item[key])[None, ...], 1, max_hands)
                if arr is not None:
                    return arr[0]
        people = item.get("people")
        if isinstance(people, list) and people:
            hands = []
            for person in people[:max_hands]:
                person_keypoints = keypoints_from_person(person)
                if person_keypoints is not None:
                    hands.append(person_keypoints)
            if hands:
                frame = nan_keypoints(1, max_hands)[0]
                frame[: len(hands)] = np.stack(hands, axis=0)
                return frame
        candidates = item.get("hands") or item.get("tracks") or item.get("detections")
        if isinstance(candidates, list):
            hands = []
            for candidate in candidates[:max_hands]:
                if isinstance(candidate, dict):
                    person_keypoints = keypoints_from_person(candidate)
                    if person_keypoints is not None:
                        hands.append(person_keypoints)
                else:
                    arr = np.asarray(candidate, dtype=np.float32)
                    if arr.shape == (21, 3):
                        hands.append(arr)
            if hands:
                frame = nan_keypoints(1, max_hands)[0]
                frame[: len(hands)] = np.stack(hands, axis=0)
                return frame
    else:
        arr = np.asarray(item, dtype=np.float32)
        normalized = normalize_keypoints_array(arr[None, ...], 1, max_hands)
        if normalized is not None:
            return normalized[0]
    return None


def has_valid_keypoints(keypoints, confidence_threshold: float):
    if keypoints is None:
        return False
    valid = (
        np.isfinite(keypoints[..., 0])
        & np.isfinite(keypoints[..., 1])
        & np.isfinite(keypoints[..., 2])
        & (keypoints[..., 2] > confidence_threshold)
    )
    return bool(np.any(valid))


def resolve_keypoint_frame_shape(entry, hand_recon_key: str):
    hand_recon = entry.get(hand_recon_key)
    if not isinstance(hand_recon, dict):
        hand_recon = {}
    work_dir = hand_recon.get("work_dir")
    if work_dir:
        image_candidates = sorted(glob.glob(os.path.join(work_dir, "images", "video", "*.jpg")))
        image_candidates.extend(sorted(glob.glob(os.path.join(work_dir, "images", "video", "*.png"))))
        for path in image_candidates:
            try:
                with Image.open(path) as image:
                    width, height = image.size
                return int(height), int(width), path
            except OSError:
                continue
    return 0, 0, ""


def resize_center_crop_xy(xy, src_h, src_w, dst_h, dst_w):
    if src_h <= 0 or src_w <= 0 or dst_h <= 0 or dst_w <= 0:
        return xy
    scale = max(dst_h / float(src_h), dst_w / float(src_w))
    new_h = int(round(src_h * scale))
    new_w = int(round(src_w * scale))
    x0 = max((new_w - dst_w) // 2, 0)
    y0 = max((new_h - dst_h) // 2, 0)
    out = xy.copy()
    out[..., 0] = out[..., 0] * scale - float(x0)
    out[..., 1] = out[..., 1] * scale - float(y0)
    return out


def resize_short_side_center_crop_xy(xy, src_h, src_w, dst_h, dst_w):
    if src_h <= 0 or src_w <= 0 or dst_h <= 0 or dst_w <= 0:
        return xy
    short_side = min(dst_h, dst_w)
    scale = short_side / float(min(src_h, src_w))
    new_h = int(round(src_h * scale))
    new_w = int(round(src_w * scale))
    x0 = max((new_w - dst_w) // 2, 0)
    y0 = max((new_h - dst_h) // 2, 0)
    out = xy.copy()
    out[..., 0] = out[..., 0] * scale - float(x0)
    out[..., 1] = out[..., 1] * scale - float(y0)
    return out


def map_keypoints_to_processed_xy(keypoints, source_h, source_w, align_h, align_w, final_h, final_w):
    xy = keypoints[..., :2].copy()
    xy = resize_center_crop_xy(xy, source_h, source_w, align_h, align_w)
    xy = resize_short_side_center_crop_xy(xy, align_h, align_w, final_h, final_w)
    return xy


def batch_value(batch, key, offset, default=None):
    value = batch.get(key)
    if value is None:
        return default
    if torch.is_tensor(value):
        item = value[offset]
        if item.numel() == 1:
            return item.item()
        return item
    if isinstance(value, (list, tuple)):
        return value[offset]
    return value


def batch_string(batch, key, offset, default=""):
    value = batch_value(batch, key, offset, default)
    if value is None:
        return default
    return str(value)


def copy_patch_feature(src_latents, sample_offset, source_y, source_x, latent_t, target_y, target_x, radius):
    _, _, _, latent_h, latent_w = src_latents.shape
    dy_min = max(-radius, -source_y, -target_y)
    dy_max = min(radius, latent_h - 1 - source_y, latent_h - 1 - target_y)
    dx_min = max(-radius, -source_x, -target_x)
    dx_max = min(radius, latent_w - 1 - source_x, latent_w - 1 - target_x)
    if dy_min > dy_max or dx_min > dx_max:
        return 0

    source_y0 = source_y + dy_min
    source_y1 = source_y + dy_max + 1
    source_x0 = source_x + dx_min
    source_x1 = source_x + dx_max + 1
    target_y0 = target_y + dy_min
    target_y1 = target_y + dy_max + 1
    target_x0 = target_x + dx_min
    target_x1 = target_x + dx_max + 1

    feature_patch = src_latents[sample_offset, :, 0, source_y0:source_y1, source_x0:source_x1].clone()
    src_latents[sample_offset, :, latent_t, target_y0:target_y1, target_x0:target_x1] = feature_patch
    return int((dy_max - dy_min + 1) * (dx_max - dx_min + 1))


def copy_keypoint_features_into_latents(
    src_latents,
    batch,
    source_frames: int,
    confidence_threshold: float,
    keypoint_copy_radius: int,
):
    batch_size, _, latent_frames, latent_h, latent_w = src_latents.shape
    write_counts = [0 for _ in range(batch_size)]
    valid_counts = [0 for _ in range(batch_size)]
    radius = max(0, int(keypoint_copy_radius))

    for sample_offset in range(batch_size):
        mode = batch_string(batch, "source_latent_mode", sample_offset)
        if mode != "target_first_frame_keypoints":
            continue

        keypoints_tensor = batch_value(batch, "keypoints_2d", sample_offset)
        if keypoints_tensor is None:
            continue
        keypoints = keypoints_tensor.detach().cpu().float().numpy()

        source_h = int(batch_value(batch, "keypoint_source_height", sample_offset, 0) or 0)
        source_w = int(batch_value(batch, "keypoint_source_width", sample_offset, 0) or 0)
        align_h = int(batch_value(batch, "keypoint_align_height", sample_offset, 0) or 0)
        align_w = int(batch_value(batch, "keypoint_align_width", sample_offset, 0) or 0)
        final_h = int(batch_value(batch, "keypoint_image_height", sample_offset, 0) or 0)
        final_w = int(batch_value(batch, "keypoint_image_width", sample_offset, 0) or 0)
        if min(source_h, source_w, align_h, align_w, final_h, final_w) <= 0:
            continue

        xy = map_keypoints_to_processed_xy(keypoints, source_h, source_w, align_h, align_w, final_h, final_w)
        valid = (
            np.isfinite(xy[..., 0])
            & np.isfinite(xy[..., 1])
            & np.isfinite(keypoints[..., 2])
            & (keypoints[..., 2] > confidence_threshold)
            & (xy[..., 0] >= 0.0)
            & (xy[..., 0] <= float(final_w - 1))
            & (xy[..., 1] >= 0.0)
            & (xy[..., 1] <= float(final_h - 1))
        )
        if not np.any(valid):
            continue

        safe_x = np.where(valid, xy[..., 0], 0.0)
        safe_y = np.where(valid, xy[..., 1], 0.0)
        latent_x = np.rint(safe_x * (latent_w - 1) / max(final_w - 1, 1)).astype(np.int64)
        latent_y = np.rint(safe_y * (latent_h - 1) / max(final_h - 1, 1)).astype(np.int64)
        latent_x = np.clip(latent_x, 0, latent_w - 1)
        latent_y = np.clip(latent_y, 0, latent_h - 1)

        for hand_idx in range(keypoints.shape[1]):
            for point_idx in range(keypoints.shape[2]):
                valid_frames = np.flatnonzero(valid[:, hand_idx, point_idx])
                if valid_frames.size == 0:
                    continue
                valid_counts[sample_offset] += 1
                first_valid_frame = int(valid_frames[0])
                source_x = int(latent_x[first_valid_frame, hand_idx, point_idx])
                source_y = int(latent_y[first_valid_frame, hand_idx, point_idx])

                for latent_t in range(latent_frames):
                    pixel_t = int(round(latent_t * (source_frames - 1) / max(latent_frames - 1, 1)))
                    pixel_t = max(0, min(source_frames - 1, pixel_t))
                    if not valid[pixel_t, hand_idx, point_idx]:
                        continue
                    target_x = int(latent_x[pixel_t, hand_idx, point_idx])
                    target_y = int(latent_y[pixel_t, hand_idx, point_idx])
                    write_counts[sample_offset] += copy_patch_feature(
                        src_latents,
                        sample_offset,
                        source_y,
                        source_x,
                        latent_t,
                        target_y,
                        target_x,
                        radius,
                    )

    return src_latents, valid_counts, write_counts


def copy_keypoints_into_single_latent_batch(
    src_latents: torch.Tensor,
    keypoints: np.ndarray,
    *,
    source_frames: int,
    confidence_threshold: float,
    keypoint_copy_radius: int,
    source_h: int,
    source_w: int,
    align_h: int,
    align_w: int,
    final_h: int,
    final_w: int,
) -> Tuple[torch.Tensor, int, int]:
    batch = {
        "source_latent_mode": ["target_first_frame_keypoints"],
        "keypoints_2d": torch.from_numpy(keypoints[None, ...]),
        "keypoint_source_height": [int(source_h)],
        "keypoint_source_width": [int(source_w)],
        "keypoint_align_height": [int(align_h)],
        "keypoint_align_width": [int(align_w)],
        "keypoint_image_height": [int(final_h)],
        "keypoint_image_width": [int(final_w)],
    }
    copied, valid_counts, write_counts = copy_keypoint_features_into_latents(
        src_latents,
        batch,
        source_frames=source_frames,
        confidence_threshold=confidence_threshold,
        keypoint_copy_radius=keypoint_copy_radius,
    )
    return copied, int(valid_counts[0]), int(write_counts[0])


def resolve_keypoints_from_sources(
    *,
    entry: Optional[Dict[str, Any]],
    source_frames: int,
    max_hands: int,
    hand_recon_key: str,
    keypoints_path: Optional[str] = None,
    hand_recon_json: Optional[str] = None,
) -> Tuple[Optional[np.ndarray], str, Dict[str, Any]]:
    meta: Dict[str, Any] = {}
    merged_entry = dict(entry or {})
    if hand_recon_json:
        try:
            with open(hand_recon_json, "r", encoding="utf-8") as f:
                hand_recon_payload = json.load(f)
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"Failed to load --hand_recon_json={hand_recon_json}: {exc}") from exc
        if isinstance(hand_recon_payload, dict):
            if hand_recon_key in hand_recon_payload and isinstance(hand_recon_payload[hand_recon_key], dict):
                merged_entry[hand_recon_key] = hand_recon_payload[hand_recon_key]
            else:
                merged_entry[hand_recon_key] = hand_recon_payload
        meta["hand_recon_json"] = hand_recon_json

    keypoints, source = load_keypoints_2d(
        merged_entry,
        source_frames=source_frames,
        max_hands=max_hands,
        hand_recon_key=hand_recon_key,
    )
    if keypoints is not None:
        meta["priority"] = "hand_recon_or_manifest"
        return keypoints, source, meta

    explicit_keypoints, explicit_source = load_explicit_keypoints(
        keypoints_path,
        source_frames=source_frames,
        max_hands=max_hands,
    )
    if explicit_keypoints is not None:
        meta["priority"] = "explicit_keypoints_path"
        return explicit_keypoints, explicit_source, meta
    return None, "", meta
