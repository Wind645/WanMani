#!/usr/bin/env python3

import argparse
import json
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(
        description="Build a VideoCoF triplet manifest from trimmed ego-pair videos and prompts."
    )
    parser.add_argument("--input-root", type=Path, required=True, help="Root containing videos/, raft_flow_videos/, and prompts.txt.")
    parser.add_argument("--output", type=Path, required=True, help="Output manifest JSON path.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    input_root = args.input_root.resolve()
    videos_dir = input_root / "videos"
    flow_dir = input_root / "raft_flow_videos"
    prompts_path = input_root / "prompts.txt"

    prompts = [line.strip() for line in prompts_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(prompts) != 8:
        raise ValueError(f"Expected exactly 8 non-empty prompts in {prompts_path}, found {len(prompts)}")

    rows = []
    for pair_idx, prompt in enumerate(prompts, start=1):
        src = videos_dir / f"pair{pair_idx:02d}_a.mp4"
        tgt = videos_dir / f"pair{pair_idx:02d}_b.mp4"
        ground = flow_dir / f"pair{pair_idx:02d}_b.mp4"
        for path in (src, tgt, ground):
            if not path.is_file():
                raise FileNotFoundError(path)
        rows.append(
            {
                "sample_id": f"pair{pair_idx:02d}",
                "type": "video",
                "original_video": str(src),
                "grounded_video": str(ground),
                "ground_video": str(ground),
                "edited_video": str(tgt),
                "text": prompt,
            }
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2, ensure_ascii=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
