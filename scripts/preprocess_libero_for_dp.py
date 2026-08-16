#!/usr/bin/env python3
"""Convert raw LIBERO HDF5 demos into the DP/LaDiWM training layout.

The output schema intentionally matches LaDiWM's preprocess_libero.py:

    <out>/<suite>/<task>_demo/
      env_meta.json
      demo_0.hdf5
      ...
      train/        -> symlinks to demos
      val/          -> symlinks to demos
      bc_train_10/  -> symlinks to first N train demos

Tracks are deterministic grid tracks. The current DP policy loader requires
tracks/vis keys, but the policy forward path does not use ground-truth tracks
for its training loss.
"""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

import h5py
import numpy as np


EXTRA_STATE_KEYS = ("gripper_states", "joint_states", "ee_ori", "ee_pos", "ee_states")
VIEW_RENAMES = {"robot0_eye_in_hand": "eye_in_hand"}


def natural_key(value: str) -> list[object]:
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", value)]


def get_task_name_from_file_name(file_name: str) -> str:
    name = file_name.replace("_demo", "")
    if name[0].isupper():
        if "SCENE10" in name:
            return " ".join(name[name.find("SCENE") + 8 :].split("_"))
        return " ".join(name[name.find("SCENE") + 7 :].split("_"))
    return " ".join(name.split("_"))


def sample_double_grid(n: int = 4) -> np.ndarray:
    def sample_grid(left: tuple[float, float], right: tuple[float, float]) -> np.ndarray:
        u = np.linspace(left[0], right[0], n, dtype=np.float32)
        v = np.linspace(left[1], right[1], n, dtype=np.float32)
        uu, vv = np.meshgrid(u, v, indexing="ij")
        return np.stack([uu.reshape(-1), vv.reshape(-1)], axis=-1)

    return np.concatenate(
        [
            sample_grid((0.05, 0.05), (0.85, 0.85)),
            sample_grid((0.15, 0.15), (0.95, 0.95)),
        ],
        axis=0,
    )


def load_task_embeddings(cache_path: Path) -> dict[str, np.ndarray]:
    if not cache_path.is_file():
        raise FileNotFoundError(f"task embedding cache not found: {cache_path}")
    return np.load(cache_path, allow_pickle=True).item()


def is_processed_demo(path: Path, views: list[str]) -> bool:
    if not path.is_file():
        return False
    try:
        with h5py.File(path, "r") as h5:
            if "root" not in h5:
                return False
            root = h5["root"]
            required = {"actions", "task_emb_bert", "extra_states", *views}
            if not required.issubset(root.keys()):
                return False
            for view in views:
                if not {"video", "tracks", "vis"}.issubset(root[view].keys()):
                    return False
        return True
    except OSError:
        return False


def write_demo(
    demo_group: h5py.Group,
    output_path: Path,
    task_emb: np.ndarray,
    views: list[str],
    grid_tracks: np.ndarray,
    overwrite: bool,
) -> str:
    if is_processed_demo(output_path, views) and not overwrite:
        return "skipped"

    tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    if tmp_path.exists():
        tmp_path.unlink()

    with h5py.File(tmp_path, "w") as out:
        root = out.create_group("root")
        root.create_dataset("actions", data=np.asarray(demo_group["actions"], dtype=np.float32))
        root.create_dataset("task_emb_bert", data=np.asarray(task_emb, dtype=np.float32))

        extra_states = root.create_group("extra_states")
        obs = demo_group["obs"]
        for key in EXTRA_STATE_KEYS:
            if key in obs:
                extra_states.create_dataset(key, data=np.asarray(obs[key], dtype=np.float32))

        for view in views:
            rgb_key = f"{view}_rgb"
            if rgb_key not in obs:
                raise KeyError(f"missing raw RGB key {rgb_key} in {demo_group.name}")
            rgb = np.asarray(obs[rgb_key], dtype=np.uint8)
            rgb = rgb[:, ::-1, :, :].copy()
            rgb = np.transpose(rgb, (0, 3, 1, 2))
            t = rgb.shape[0]

            tracks = np.broadcast_to(grid_tracks[None, None, :, :], (1, t, grid_tracks.shape[0], 2)).copy()
            vis = np.ones((1, t, grid_tracks.shape[0]), dtype=np.float32)

            view_group = root.create_group(view)
            view_group.create_dataset("video", data=rgb[None])
            view_group.create_dataset("tracks", data=tracks)
            view_group.create_dataset("vis", data=vis)

    os.replace(tmp_path, output_path)
    return "written"


def link_relative(src: Path, dst: Path) -> None:
    if dst.exists() or dst.is_symlink():
        return
    rel_src = os.path.relpath(src, dst.parent)
    os.symlink(rel_src, dst)


def create_splits(task_dir: Path, bc_counts: tuple[int, ...], train_ratio: float) -> None:
    demo_files = sorted(
        [p for p in task_dir.glob("*.hdf5") if not p.name.endswith(".tmp")],
        key=lambda p: natural_key(p.name),
    )
    if not demo_files:
        return

    num_train = int(len(demo_files) * train_ratio)
    num_train = max(1, min(num_train, len(demo_files)))
    train_files = demo_files[:num_train]
    val_files = demo_files[num_train:]
    if not val_files and len(demo_files) > 1:
        train_files = demo_files[:-1]
        val_files = demo_files[-1:]

    for split_name, files in (("train", train_files), ("val", val_files)):
        split_dir = task_dir / split_name
        split_dir.mkdir(exist_ok=True)
        for src in files:
            link_relative(src, split_dir / src.name)

    for count in bc_counts:
        if len(train_files) < count:
            continue
        bc_dir = task_dir / f"bc_train_{count}"
        rest_dir = task_dir / f"bc_train_{count}_rest"
        bc_dir.mkdir(exist_ok=True)
        rest_dir.mkdir(exist_ok=True)
        for src in train_files[:count]:
            link_relative(src, bc_dir / src.name)
        for src in train_files[count:]:
            link_relative(src, rest_dir / src.name)


def process_task(
    raw_h5_path: Path,
    output_root: Path,
    suite: str,
    task_embeddings: dict[str, np.ndarray],
    grid_tracks: np.ndarray,
    overwrite: bool,
    bc_counts: tuple[int, ...],
    train_ratio: float,
) -> tuple[int, int]:
    task_stem = raw_h5_path.stem
    task_text = get_task_name_from_file_name(task_stem)
    if task_text not in task_embeddings:
        raise KeyError(f"missing task embedding for {task_text!r}")

    task_dir = output_root / suite / task_stem
    task_dir.mkdir(parents=True, exist_ok=True)

    written = 0
    skipped = 0
    with h5py.File(raw_h5_path, "r") as raw:
        demos = raw["data"]
        attrs = json.loads(demos.attrs["env_args"])
        views = [VIEW_RENAMES.get(name, name) for name in sorted(attrs["env_kwargs"]["camera_names"])]

        with open(task_dir / "env_meta.json", "w") as fp:
            json.dump(attrs, fp)

        for demo_key in sorted(demos.keys(), key=natural_key):
            output_path = task_dir / f"{demo_key}.hdf5"
            status = write_demo(
                demos[demo_key],
                output_path,
                task_embeddings[task_text],
                views,
                grid_tracks,
                overwrite=overwrite,
            )
            if status == "written":
                written += 1
            else:
                skipped += 1

    create_splits(task_dir, bc_counts=bc_counts, train_ratio=train_ratio)
    return written, skipped


def parse_counts(value: str) -> tuple[int, ...]:
    return tuple(int(item) for item in value.split(",") if item.strip())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("/mnt/dataset/yumi/wzk/robot_MT/libero"))
    parser.add_argument("--output", type=Path, default=Path("data/atm_libero"))
    parser.add_argument("--task-emb-cache", type=Path, default=Path("../LaDiWM/libero/task_embedding_caches/task_emb_bert.npy"))
    parser.add_argument("--suites", nargs="*", default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--train-ratio", type=float, default=0.9)
    parser.add_argument("--bc-counts", type=parse_counts, default=parse_counts("2,5,10,20,30,40,45"))
    args = parser.parse_args()

    task_embeddings = load_task_embeddings(args.task_emb_cache)
    grid_tracks = sample_double_grid(4)

    suites = args.suites or sorted([p.name for p in args.root.iterdir() if p.is_dir() and p.name.startswith("libero_")])
    total_written = 0
    total_skipped = 0
    for suite in suites:
        suite_dir = args.root / suite
        raw_files = sorted(suite_dir.glob("*.hdf5"), key=lambda p: natural_key(p.name))
        print(f"[{suite}] {len(raw_files)} raw task files")
        for idx, raw_h5_path in enumerate(raw_files, start=1):
            written, skipped = process_task(
                raw_h5_path,
                args.output,
                suite,
                task_embeddings,
                grid_tracks,
                overwrite=args.overwrite,
                bc_counts=args.bc_counts,
                train_ratio=args.train_ratio,
            )
            total_written += written
            total_skipped += skipped
            print(
                f"  {idx:03d}/{len(raw_files):03d} {raw_h5_path.stem}: "
                f"written={written} skipped={skipped}",
                flush=True,
            )

    print(f"done: written={total_written} skipped={total_skipped} output={args.output}")


if __name__ == "__main__":
    main()
