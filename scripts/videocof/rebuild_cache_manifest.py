#!/usr/bin/env python3

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Rebuild a simple cache manifest by scanning cache/*.pt.")
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--output-manifest", type=Path, default=None)
    parser.add_argument("--source-dataset", type=str, default=None)
    return parser.parse_args()


def parse_index(path: Path) -> int:
    try:
        return int(path.stem)
    except ValueError as exc:
        raise ValueError(f"Cache file is not numeric-named: {path}") from exc


def main() -> int:
    args = parse_args()
    cache_dir = args.cache_dir.resolve()
    if not cache_dir.is_dir():
        raise FileNotFoundError(f"cache-dir does not exist: {cache_dir}")

    output_manifest = args.output_manifest or (cache_dir.parent / "manifest.json")
    source_dataset = args.source_dataset or cache_dir.parent.name

    cache_files = sorted(cache_dir.glob("*.pt"), key=parse_index)
    if not cache_files:
        raise ValueError(f"No .pt cache files found under {cache_dir}")

    rows = []
    for merged_index, cache_file in enumerate(cache_files):
        source_index = parse_index(cache_file)
        rows.append(
            {
                "index": merged_index,
                "cache_path": str(cache_file),
                "source_dataset": source_dataset,
                "source_index": source_index,
            }
        )

    output_manifest.parent.mkdir(parents=True, exist_ok=True)
    output_manifest.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Wrote {len(rows)} entries to {output_manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
