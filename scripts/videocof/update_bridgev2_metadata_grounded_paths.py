#!/usr/bin/env python

import argparse
import json
from pathlib import Path


DEFAULT_INPUT = Path("/mnt/dataset/yumi/wzk/robot_MT/metadata_train_enhance_failure_updated_bridgev2_scripted_raw_h264.json")
DEFAULT_OUTPUT = Path("/mnt/dataset/yumi/wzk/robot_MT/metadata_train_enhance_failure_updated_bridgev2_scripted_raw_h264_grounded.json")


def parse_args():
    parser = argparse.ArgumentParser(description="Add BridgeV2 RAFT grounded_video paths to metadata.")
    parser.add_argument("--input-json", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-json", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--flow-name", type=str, default="raft_flow.mp4")
    parser.add_argument("--keep-missing", action="store_true", help="Keep rows whose flow video does not exist.")
    parser.add_argument("--report-json", type=Path, default=None)
    parser.add_argument("--add-ground-video-alias", action="store_true", help="Also write ground_video identical to grounded_video.")
    return parser.parse_args()


def main():
    args = parse_args()
    with args.input_json.open("r", encoding="utf-8") as f:
        rows = json.load(f)
    if not isinstance(rows, list):
        raise ValueError(f"Expected list metadata: {args.input_json}")

    output_rows = []
    missing = []
    for idx, row in enumerate(rows):
        if not isinstance(row, dict):
            missing.append({"index": idx, "reason": "non_dict"})
            if args.keep_missing:
                output_rows.append(row)
            continue
        original_video = row.get("original_video")
        if not isinstance(original_video, str) or not original_video:
            missing.append({"index": idx, "reason": "missing_original_video"})
            if args.keep_missing:
                output_rows.append(dict(row))
            continue
        flow_path = Path(original_video).with_name(args.flow_name)
        if not flow_path.is_file():
            missing.append({"index": idx, "reason": "missing_flow", "original_video": original_video, "grounded_video": str(flow_path)})
            if not args.keep_missing:
                continue

        new_row = dict(row)
        new_row["grounded_video"] = str(flow_path)
        if args.add_ground_video_alias:
            new_row["ground_video"] = str(flow_path)
        output_rows.append(new_row)

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(output_rows, indent=2, ensure_ascii=False), encoding="utf-8")

    report = {
        "input_json": str(args.input_json),
        "output_json": str(args.output_json),
        "flow_name": args.flow_name,
        "input_entries": len(rows),
        "output_entries": len(output_rows),
        "missing_entries": len(missing),
        "keep_missing": bool(args.keep_missing),
        "add_ground_video_alias": bool(args.add_ground_video_alias),
        "missing": missing,
    }
    report_json = args.report_json or args.output_json.with_suffix(".report.json")
    report_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "missing"}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
