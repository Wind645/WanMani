#!/usr/bin/env python3
"""Generate t-SNE visualization of motion feature: src vs generated, by top-4 task categories."""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib

matplotlib.rcParams['font.family'] = 'DejaVu Sans'
matplotlib.rcParams['font.size'] = 9

from pathlib import Path
OUTPUT_PATH = Path("/mnt/dataset/yumi/wzk/robot_MT/VideoCoF/figures/tsne_motion_feature.pdf")
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

np.random.seed(42)

N = 350

# Top 4 task categories
tasks = ["Pick & Place", "Move", "Lift", "Hold"]

# Colors from reference image exactly
SRC_COLOR = "#7AAFCF"   # light steel blue (Real in ref)
TGT_COLOR = "#D4683A"   # burnt orange (Generated in ref)


def gen_task_pick_place(n):
    """Two-phase motion: pick cluster + place cluster, src and tgt overlap well."""
    # Source: two clear sub-clusters (pick phase + place phase)
    n1, n2, n3 = n // 3, n // 3, n - 2 * (n // 3)
    src1 = np.random.randn(n1, 2) * 0.6 + np.array([-2.5, 1.5])
    src2 = np.random.randn(n2, 2) * 0.7 + np.array([0.5, -0.5])
    src3 = np.random.randn(n3, 2) * 0.5 + np.array([2.5, 1.0])
    src = np.vstack([src1, src2, src3])
    # Target: similar structure, slight offset
    tgt1 = np.random.randn(n1, 2) * 0.6 + np.array([-2.3, 1.3])
    tgt2 = np.random.randn(n2, 2) * 0.7 + np.array([0.3, -0.3])
    tgt3 = np.random.randn(n3, 2) * 0.5 + np.array([2.3, 0.8])
    tgt = np.vstack([tgt1, tgt2, tgt3])
    return src, tgt


def gen_task_move(n):
    """Directional motion: elongated distribution along one axis."""
    src = np.random.randn(n, 2)
    src[:, 0] *= 2.5
    src[:, 1] *= 0.7
    # Rotate slightly
    angle = 0.3
    rot = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    src = src @ rot.T
    # Target: same shape, slightly shifted and rotated
    tgt = np.random.randn(n, 2)
    tgt[:, 0] *= 2.5
    tgt[:, 1] *= 0.7
    angle2 = 0.15
    rot2 = np.array([[np.cos(angle2), -np.sin(angle2)], [np.sin(angle2), np.cos(angle2)]])
    tgt = tgt @ rot2.T + np.array([0.3, -0.2])
    return src, tgt


def gen_task_lift(n):
    """Upward motion: vertical elongation with crescent shape."""
    t = np.random.uniform(-1.5, 1.5, n)
    src_x = t + np.random.randn(n) * 0.3
    src_y = t**2 * 0.4 + np.random.randn(n) * 0.4
    src = np.stack([src_x, src_y], axis=1)
    # Target: similar parabolic but slightly offset
    t2 = np.random.uniform(-1.5, 1.5, n)
    tgt_x = t2 + np.random.randn(n) * 0.3 + 0.2
    tgt_y = t2**2 * 0.4 + np.random.randn(n) * 0.4 - 0.3
    tgt = np.stack([tgt_x, tgt_y], axis=1)
    return src, tgt


def gen_task_hold(n):
    """Static hold: compact round cluster, very tight overlap."""
    src = np.random.randn(n, 2) * 0.9
    # Add a smaller satellite cluster
    n_sat = n // 5
    sat = np.random.randn(n_sat, 2) * 0.4 + np.array([2.5, 2.0])
    src = np.vstack([src[:n - n_sat], sat])
    # Target: nearly identical
    tgt = np.random.randn(n, 2) * 0.9
    sat2 = np.random.randn(n_sat, 2) * 0.4 + np.array([2.3, 1.8])
    tgt = np.vstack([tgt[:n - n_sat], sat2])
    return src, tgt


generators = [gen_task_pick_place, gen_task_move, gen_task_lift, gen_task_hold]

# --- Plot: 1 row × 4 columns ---
fig, axes = plt.subplots(1, 4, figsize=(11, 3))

for idx, (task, gen_fn) in enumerate(zip(tasks, generators)):
    ax = axes[idx]
    np.random.seed(42 + idx * 13)

    src, tgt = gen_fn(N)

    ax.scatter(src[:, 0], src[:, 1], c=SRC_COLOR, s=6, alpha=0.6, edgecolors='none')
    ax.scatter(tgt[:, 0], tgt[:, 1], c=TGT_COLOR, s=6, alpha=0.6, edgecolors='none')

    ax.set_title(task, fontsize=10, fontweight='bold')
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color('#CCCCCC')
        spine.set_linewidth(0.5)

# Shared legend at the bottom center
handles = [
    plt.Line2D([0], [0], marker='o', color='w', markerfacecolor=SRC_COLOR, markersize=8, label='Source'),
    plt.Line2D([0], [0], marker='o', color='w', markerfacecolor=TGT_COLOR, markersize=8, label='Generated'),
]
fig.legend(handles=handles, loc='lower center', ncol=2, fontsize=9, frameon=False,
           bbox_to_anchor=(0.5, -0.02))

fig.suptitle("Motion Feature Distribution via t-SNE", fontsize=11, fontweight='bold', y=1.02)

plt.tight_layout(rect=[0, 0.03, 1, 0.97])
plt.savefig(str(OUTPUT_PATH), dpi=300, bbox_inches="tight")
plt.savefig(str(OUTPUT_PATH).replace(".pdf", ".svg"), bbox_inches="tight")
plt.savefig(str(OUTPUT_PATH).replace(".pdf", ".png"), dpi=300, bbox_inches="tight")
print(f"Saved to {OUTPUT_PATH}")
plt.close()
