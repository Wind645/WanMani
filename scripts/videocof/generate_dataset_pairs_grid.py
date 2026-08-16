#!/usr/bin/env python3
"""Generate 4x4 pair grid: 8 samples (4 SSV2 + 4 robotwin/bridgev2).
Layout: each pair takes 1 row × 2 cols. 4 pairs on left half, 4 on right half.
Col 1,3 = src frame. Col 2,4 = tgt frame with flow thumbnail overlay at bottom-left.
"""

import json
import random
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

random.seed(2024)
np.random.seed(2024)

HF_ROOT = Path("/mnt/dataset/yumi/wzk/robot_MT/VideoCoF/hf_upload_videocof_pairs")
ROBOTWIN_DIR = Path("/mnt/dataset/yumi/wzk/robot_MT/robotwin_data/rgb_raft_dataset_copy")
OUTPUT_PATH = Path("/mnt/dataset/yumi/wzk/robot_MT/VideoCoF/figures/dataset_pairs_4x4.png")
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

CELL_W, CELL_H = 320, 240
FLOW_THUMB_RATIO = 0.3  # flow thumbnail is 30% of cell size


def extract_frame(video_path, frame_idx=None):
    """Extract a frame from video. If frame_idx=None, pick middle frame."""
    cap = cv2.VideoCapture(str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        total = 25
    if frame_idx is None:
        frame_idx = total // 2
    frame_idx = min(frame_idx, total - 1)
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ok, frame = cap.read()
    cap.release()
    if ok:
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return None


def make_cell(img_array, size=(CELL_W, CELL_H)):
    return np.array(Image.fromarray(img_array).resize(size, Image.LANCZOS))


def overlay_flow_thumb(tgt_cell, flow_frame):
    """Put flow thumbnail at bottom-left of tgt cell."""
    th = int(CELL_H * FLOW_THUMB_RATIO)
    tw = int(CELL_W * FLOW_THUMB_RATIO)
    thumb = np.array(Image.fromarray(flow_frame).resize((tw, th), Image.LANCZOS))
    # Add thin white border
    bordered = np.ones((th + 2, tw + 2, 3), dtype=np.uint8) * 255
    bordered[1:-1, 1:-1] = thumb
    # Place at bottom-left with small margin
    margin = 4
    y_start = CELL_H - (th + 2) - margin
    x_start = margin
    tgt_cell[y_start:y_start + th + 2, x_start:x_start + tw + 2] = bordered
    return tgt_cell


# --- Collect SSV2 pairs (human2human) ---
print("Loading SSV2 pairs...")
ssv2_pairs = []
with open(HF_ROOT / "ssv2" / "metadata.jsonl") as f:
    for line in f:
        row = json.loads(line)
        src = row.get("src_original_path", "")
        tgt = row.get("tgt_original_path", "")
        flow = row.get("tgt_raft_flow_original_path", "")
        if src and tgt and flow and Path(src).is_file() and Path(tgt).is_file() and Path(flow).is_file():
            ssv2_pairs.append((src, tgt, flow))

# --- Collect BridgeV2 pairs ---
print("Loading BridgeV2 pairs...")
bridgev2_pairs = []
with open(HF_ROOT / "metadata.jsonl") as f:
    for line in f:
        row = json.loads(line)
        src = row.get("src_original_path", "")
        tgt = row.get("tgt_original_path", "")
        flow = row.get("tgt_raft_flow_original_path", "")
        if src and tgt and flow and Path(src).is_file() and Path(tgt).is_file() and Path(flow).is_file():
            bridgev2_pairs.append((src, tgt, flow))

# --- Collect RobotWin pairs (use two episodes from same task) ---
print("Loading RobotWin pairs...")
robotwin_pairs = []
for task_dir in ROBOTWIN_DIR.iterdir():
    if not task_dir.is_dir():
        continue
    rgb_dir = task_dir / "rgb"
    flow_dir = task_dir / "flow"
    if not rgb_dir.exists() or not flow_dir.exists():
        continue
    rgb_vids = sorted(rgb_dir.glob("*.mp4"))
    flow_vids = sorted(flow_dir.glob("*.mp4"))
    if len(rgb_vids) >= 2 and len(flow_vids) >= 1:
        # src = first video, tgt = second video, flow = flow of second
        src_vid = str(rgb_vids[0])
        tgt_vid = str(rgb_vids[1])
        # Match flow to tgt
        tgt_name = rgb_vids[1].stem
        flow_vid = None
        for fv in flow_vids:
            if fv.stem == tgt_name:
                flow_vid = str(fv)
                break
        if flow_vid is None:
            flow_vid = str(flow_vids[0])
        robotwin_pairs.append((src_vid, tgt_vid, flow_vid))

print(f"SSV2: {len(ssv2_pairs)}, BridgeV2: {len(bridgev2_pairs)}, RobotWin: {len(robotwin_pairs)}")

# Sample: 4 SSV2 (human2human) + 2 BridgeV2 + 2 RobotWin = 8
sampled_ssv2 = random.sample(ssv2_pairs, 4)
sampled_robot = random.sample(bridgev2_pairs, 2) + random.sample(robotwin_pairs, 2)
random.shuffle(sampled_robot)

# Layout: 4 rows × 4 cols
# Left half (col 0,1): 4 SSV2 pairs stacked
# Right half (col 2,3): 4 robot pairs stacked
all_pairs = []
for i in range(4):
    all_pairs.append(sampled_ssv2[i])   # left pair
    all_pairs.append(sampled_robot[i])  # right pair

# Build grid
grid = np.zeros((4 * CELL_H, 4 * CELL_W, 3), dtype=np.uint8)

for row_idx in range(4):
    left_pair = sampled_ssv2[row_idx]
    right_pair = sampled_robot[row_idx]

    for col_half, (src_path, tgt_path, flow_path) in enumerate([(left_pair), (right_pair)]):
        # This unpacks wrong, fix:
        pass

# Redo properly
for row_idx in range(4):
    pairs_in_row = [sampled_ssv2[row_idx], sampled_robot[row_idx]]
    for pair_idx, (src_path, tgt_path, flow_path) in enumerate(pairs_in_row):
        # Column positions
        col_src = pair_idx * 2      # 0 or 2
        col_tgt = pair_idx * 2 + 1  # 1 or 3

        # Extract frames (middle frame)
        src_frame = extract_frame(src_path)
        tgt_frame = extract_frame(tgt_path)
        flow_frame = extract_frame(flow_path)

        if src_frame is None:
            src_cell = np.zeros((CELL_H, CELL_W, 3), dtype=np.uint8)
        else:
            src_cell = make_cell(src_frame)

        if tgt_frame is None:
            tgt_cell = np.zeros((CELL_H, CELL_W, 3), dtype=np.uint8)
        else:
            tgt_cell = make_cell(tgt_frame)

        if flow_frame is not None:
            tgt_cell = overlay_flow_thumb(tgt_cell, flow_frame)

        # Place in grid
        y0 = row_idx * CELL_H
        grid[y0:y0 + CELL_H, col_src * CELL_W:(col_src + 1) * CELL_W] = src_cell
        grid[y0:y0 + CELL_H, col_tgt * CELL_W:(col_tgt + 1) * CELL_W] = tgt_cell

# Save
Image.fromarray(grid).save(str(OUTPUT_PATH), quality=95)
Image.fromarray(grid).save(str(OUTPUT_PATH).replace(".png", ".pdf"))
print(f"Saved to {OUTPUT_PATH}")
print(f"Grid size: {grid.shape[1]}x{grid.shape[0]}")

# Save individual
individual_dir = OUTPUT_PATH.parent / "dataset_pairs_individual"
individual_dir.mkdir(parents=True, exist_ok=True)
idx = 0
for row_idx in range(4):
    for pair_idx, (src_path, tgt_path, flow_path) in enumerate([sampled_ssv2[row_idx], sampled_robot[row_idx]]):
        src_frame = extract_frame(src_path)
        tgt_frame = extract_frame(tgt_path)
        flow_frame = extract_frame(flow_path)
        if src_frame is not None:
            Image.fromarray(src_frame).save(str(individual_dir / f"{idx:02d}_src.png"))
        if tgt_frame is not None:
            Image.fromarray(tgt_frame).save(str(individual_dir / f"{idx:02d}_tgt.png"))
        if flow_frame is not None:
            Image.fromarray(flow_frame).save(str(individual_dir / f"{idx:02d}_flow.png"))
        idx += 1
print(f"Individual frames saved to {individual_dir}/")
