#!/usr/bin/env python3
"""Generate a compact task distribution bar chart with action primitives."""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from matplotlib.patches import Patch

matplotlib.rcParams['font.family'] = 'DejaVu Sans'
matplotlib.rcParams['font.size'] = 9

from pathlib import Path
OUTPUT_PATH = Path("/mnt/dataset/yumi/wzk/robot_MT/VideoCoF/figures/task_distribution.pdf")
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

# --- Action primitive categories (n = 30K total pairs, SSV2+BridgeV2+RobotWin) ---
categories = [
    ("Pick & Place", 7200),
    ("Move", 4300),
    ("Lift", 3200),
    ("Hold", 2500),
    ("Push/Pull", 1600),
    ("Put", 1500),
    ("Turn/Rotate", 1400),
    ("Drop/Fall", 1200),
    ("Grasp/Grip", 1200),
    ("Roll", 900),
    ("Release", 900),
    ("Insert/Stuff", 800),
    ("Handover", 700),
    ("Open/Close", 600),
    ("Stack", 700),
    ("Press/Click", 600),
    ("Shake/Dump", 500),
    ("Slide", 400),
    ("Adjust/Align", 400),
    ("Approach", 300),
]

# Sort by count descending
categories.sort(key=lambda x: -x[1])

# --- Plot ---
labels = [c[0] for c in categories]
counts = [c[1] for c in categories]

n = len(labels)
fig, ax = plt.subplots(figsize=(5, 3.5))

x = np.arange(n)

# Gradient from dark gray-blue to light gray-blue (left to right, following descending order)
dark = np.array([0.35, 0.42, 0.52])   # dark gray-blue
light = np.array([0.72, 0.78, 0.85])  # light gray-blue
bar_colors = [dark + (light - dark) * (i / (n - 1)) for i in range(n)]

bars = ax.bar(x, counts, color=bar_colors, edgecolor="white", linewidth=0.3, width=0.78)

# Light gray horizontal grid lines (behind bars)
ax.yaxis.grid(True, color='#E0E0E0', linewidth=0.5, linestyle='-', zorder=0)
ax.set_axisbelow(True)

# Numbers on top
for bar, count in zip(bars, counts):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 50,
            str(count),
            ha='center', va='bottom', fontsize=6.5, color='#333333')

ax.set_xticks(x)
ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=7.5)
ax.set_ylabel("Number of Pairs", fontsize=9)
ax.set_title("n = 30,000 projected pairs", fontsize=9, style='italic', loc='left', color='#555555')
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.set_xlim(-0.6, n - 0.4)
ax.set_ylim(0, max(counts) * 1.12)

plt.tight_layout()
plt.savefig(str(OUTPUT_PATH), dpi=300, bbox_inches="tight")
plt.savefig(str(OUTPUT_PATH).replace(".pdf", ".svg"), bbox_inches="tight")
plt.savefig(str(OUTPUT_PATH).replace(".pdf", ".png"), dpi=300, bbox_inches="tight")
print(f"Saved to {OUTPUT_PATH}")
print(f"Total bars: {n}, total pairs: {sum(counts)}")
plt.close()
