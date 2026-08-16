#!/usr/bin/env python3
"""Sample 16 random videos from 30K data, extract random frame each, tile 4x4."""

import json
import random
import subprocess
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

random.seed(42)
np.random.seed(42)

HF_ROOT = Path("/mnt/dataset/yumi/wzk/robot_MT/VideoCoF/hf_upload_videocof_pairs")
ROBOTWIN_DIR = Path("/mnt/dataset/yumi/wzk/robot_MT/robotwin_data/rgb_raft_dataset_copy")
OUTPUT_PATH = Path("/mnt/dataset/yumi/wzk/robot_MT/VideoCoF/figures/dataset_samples_4x4.png")
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

TILE_SIZE = (320, 240)  # w, h per cell

# --- Collect video paths per dataset ---
bridgev2_videos = []
ssv2_videos = []
robotwin_videos = []

# BridgeV2
print("Loading BridgeV2...")
with open(HF_ROOT / "metadata.jsonl") as f:
    for line in f:
        row = json.loads(line)
        tgt = row.get("tgt_original_path", "")
        src = row.get("src_original_path", "")
        if tgt and Path(tgt).is_file():
            bridgev2_videos.append(tgt)
        elif src and Path(src).is_file():
            bridgev2_videos.append(src)

# SSV2
print("Loading SSV2...")
with open(HF_ROOT / "ssv2" / "metadata.jsonl") as f:
    for line in f:
        row = json.loads(line)
        tgt = row.get("tgt_original_path", "")
        src = row.get("src_original_path", "")
        if tgt and Path(tgt).is_file():
            ssv2_videos.append(tgt)
        elif src and Path(src).is_file():
            ssv2_videos.append(src)

# RobotWin - use RGB videos
print("Loading RobotWin...")
for vid in ROBOTWIN_DIR.glob("*/rgb/*.mp4"):
    robotwin_videos.append(str(vid))

print(f"BridgeV2: {len(bridgev2_videos)}, SSV2: {len(ssv2_videos)}, RobotWin: {len(robotwin_videos)}")

# Sample: 2 bridgev2, 8 ssv2, 6 robotwin = 16
sampled = (
    random.sample(bridgev2_videos, min(2, len(bridgev2_videos))) +
    random.sample(ssv2_videos, min(8, len(ssv2_videos))) +
    random.sample(robotwin_videos, min(6, len(robotwin_videos)))
)
random.shuffle(sampled)

# --- Extract random frame from each ---
frames = []
for vid_path in sampled:
    cap = cv2.VideoCapture(vid_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        total = 25
    # Pick a random frame (avoid first/last few)
    frame_idx = random.randint(min(2, total - 1), max(2, total - 3))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ok, frame = cap.read()
    cap.release()
    if ok:
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(frame).resize(TILE_SIZE, Image.LANCZOS)
        frames.append(np.array(img))
    else:
        # Fallback: black frame
        frames.append(np.zeros((TILE_SIZE[1], TILE_SIZE[0], 3), dtype=np.uint8))

print(f"Extracted {len(frames)} frames")

# --- Tile 4x4, no gap ---
rows = []
for r in range(4):
    row_frames = frames[r * 4 : r * 4 + 4]
    while len(row_frames) < 4:
        row_frames.append(np.zeros((TILE_SIZE[1], TILE_SIZE[0], 3), dtype=np.uint8))
    rows.append(np.concatenate(row_frames, axis=1))
grid = np.concatenate(rows, axis=0)

Image.fromarray(grid).save(str(OUTPUT_PATH), quality=95)
Image.fromarray(grid).save(str(OUTPUT_PATH).replace(".png", ".pdf"))
print(f"Saved to {OUTPUT_PATH}")
print(f"Grid size: {grid.shape[1]}x{grid.shape[0]}")

# Save individual frames
individual_dir = OUTPUT_PATH.parent / "dataset_samples_individual"
individual_dir.mkdir(parents=True, exist_ok=True)
for i, frame in enumerate(frames):
    Image.fromarray(frame).save(str(individual_dir / f"{i:02d}.png"), quality=95)
print(f"Individual frames saved to {individual_dir}/")
