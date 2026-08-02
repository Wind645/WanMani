#!/usr/bin/env python3

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
import re
import sys
import time
import traceback
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
import requests
from PIL import Image
from tqdm.auto import tqdm


def parse_args():
    parser = argparse.ArgumentParser(
        description="Prepare Gemini caption requests for motion-transfer manifests. "
        "Does not call the API unless --allow-api is set."
    )
    parser.add_argument("--manifest", type=Path, required=True, help="Input manifest JSON.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Output directory for requests/results.")
    parser.add_argument(
        "--eval-gemini-path",
        type=Path,
        default=Path(__file__).resolve().parents[4] / "eval_gemini.py",
        help="Path to eval_gemini.py. The script parses this file to reuse the API URL and bearer token.",
    )
    parser.add_argument(
        "--caption-mode",
        choices=("conditioning_triplet", "full_triplet", "target_only"),
        default="conditioning_triplet",
        help=(
            "conditioning_triplet: source video + grounded optical-flow video + first frame of edited video; "
            "full_triplet: source + grounded + full edited video; "
            "target_only: only the edited video."
        ),
    )
    parser.add_argument(
        "--frames-per-video",
        type=int,
        default=6,
        help="Default sampled frame count for video streams unless overridden by a more specific argument.",
    )
    parser.add_argument("--source-frames", type=int, default=None, help="Optional override for original_video frame count.")
    parser.add_argument(
        "--grounded-frames",
        type=int,
        default=None,
        help="Optional override for grounded_video frame count.",
    )
    parser.add_argument(
        "--edited-frames",
        type=int,
        default=None,
        help="Optional override for edited_video frame count. In conditioning_triplet mode, defaults to 1.",
    )
    parser.add_argument("--jpeg-quality", type=int, default=90, help="JPEG quality for frame payloads.")
    parser.add_argument("--max-side", type=int, default=768, help="Resize frames so the longer side is at most this.")
    parser.add_argument("--max-samples", type=int, default=None, help="Optional sample cap for debugging.")
    parser.add_argument("--start-index", type=int, default=0, help="Start index in the manifest.")
    parser.add_argument(
        "--allow-api",
        action="store_true",
        help="Actually call the Gemini endpoint. Keep this off unless you explicitly want remote API usage.",
    )
    parser.add_argument(
        "--update-manifest",
        action="store_true",
        help="If --allow-api is enabled, also write an updated manifest with `text` replaced by returned captions.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.01,
        help="Sampling temperature for the Gemini request payload.",
    )
    parser.add_argument("--top-p", type=float, default=0.8, help="Top-p for the Gemini request payload.")
    parser.add_argument("--max-tokens", type=int, default=300, help="Max tokens in the Gemini response.")
    parser.add_argument(
        "--save-every",
        type=int,
        default=50,
        help="Write updated_manifest checkpoints every N processed entries when --update-manifest is enabled.",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=1,
        help="How many caption jobs to run in parallel.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from existing output_dir files instead of starting over.",
    )
    return parser.parse_args()


def log(message: str):
    print(message, file=sys.stderr, flush=True)


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def write_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def append_jsonl(path: Path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def parse_eval_gemini_config(path: Path):
    source = path.read_text(encoding="utf-8")
    bearer_match = re.search(r'"Authorization"\s*:\s*"Bearer\s+([^"]+)"', source)
    url_match = re.search(r'requests\.post\("([^"]+)"', source)
    model_match = re.search(r'"model"\s*:\s*"([^"]+)"', source)
    if not bearer_match or not url_match:
        raise ValueError(f"Could not parse API bearer/url from {path}")
    return {
        "api_key": bearer_match.group(1),
        "url": url_match.group(1),
        "model": model_match.group(1) if model_match else "Gemini-2.5-pro",
    }


def resize_frame(frame_rgb: np.ndarray, max_side: int) -> np.ndarray:
    h, w = frame_rgb.shape[:2]
    if max(h, w) <= max_side:
        return frame_rgb
    scale = max_side / float(max(h, w))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(frame_rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)


def encode_frame_to_data_url(frame_rgb: np.ndarray, jpeg_quality: int) -> str:
    image = Image.fromarray(frame_rgb)
    buffer = BytesIO()
    image.save(buffer, format="JPEG", quality=jpeg_quality)
    encoded = base64.b64encode(buffer.getvalue()).decode("utf-8")
    return f"data:image/jpeg;base64,{encoded}"


def sample_video_frames(video_path: str, num_frames: int, max_side: int, jpeg_quality: int):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Failed to open video: {video_path}")
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        cap.release()
        raise ValueError(f"Video has no readable frames: {video_path}")

    sample_indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)
    frames = []
    for idx in sample_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame_bgr = cap.read()
        if not ok or frame_bgr is None:
            continue
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        frame_rgb = resize_frame(frame_rgb, max_side=max_side)
        frames.append(
            {
                "frame_index": int(idx),
                "image_url": encode_frame_to_data_url(frame_rgb, jpeg_quality=jpeg_quality),
            }
        )
    cap.release()
    if not frames:
        raise ValueError(f"Failed to decode sampled frames from {video_path}")
    return frames


def build_motion_summary(entry):
    fields = []
    for key in (
        "motion_transfer_direction",
        "action_sequence",
        "direction_sequence",
        "motion_group",
        "group_name",
        "label_text",
    ):
        value = entry.get(key)
        if isinstance(value, str) and value.strip():
            fields.append(f"{key}: {value.strip()}")
    score = entry.get("grounded_similarity_score")
    if score is not None:
        try:
            fields.append(f"grounded_similarity_score: {float(score):.4f}")
        except (TypeError, ValueError):
            pass
    return "\n".join(fields) if fields else "No structured motion metadata available."


def resolve_requested_frame_count(args, stream_name: str) -> int:
    if stream_name == "original_video" and args.source_frames is not None:
        return args.source_frames
    if stream_name == "grounded_video" and args.grounded_frames is not None:
        return args.grounded_frames
    if stream_name == "edited_video" and args.edited_frames is not None:
        return args.edited_frames
    if stream_name == "edited_video" and args.caption_mode == "conditioning_triplet":
        return 1
    return args.frames_per_video


def build_caption_prompt(entry, caption_mode: str):
    dataset_name = entry.get("dataset_name", "unknown_dataset")
    motion_summary = build_motion_summary(entry)
    if caption_mode == "conditioning_triplet":
        goal = (
            "Infer the TARGET video from three conditioning signals: the source video, the optical-flow / grounded "
            "video derived from the source motion, and the first frame of the target video."
        )
        evidence = (
            "Use the source video to identify the action progression, use the grounded optical-flow video to track "
            "motion direction and dynamics, and use the target first frame to anchor the target subject/object, "
            "appearance, viewpoint, and scene."
        )
        length_rule = "Keep the caption detailed but compact, within 35 to 80 words."
    elif caption_mode == "full_triplet":
        goal = (
            "Describe the TARGET video using the source video, grounded optical-flow video, and the target video "
            "itself as context."
        )
        evidence = (
            "Use the source and grounded videos to understand transferred motion, and use the target video to verify "
            "appearance, interaction, and outcome."
        )
        length_rule = "Keep the caption detailed but compact, within 35 to 80 words."
    else:
        goal = "Describe the TARGET video as a standalone caption."
        evidence = "Use only the target video frames."
        length_rule = "Keep the caption within 20 to 45 words."

    return (
        "You are writing a training caption for a motion-transfer text-to-video model.\n\n"
        "Goal:\n"
        f"{goal}\n\n"
        "Input semantics:\n"
        f"{evidence}\n\n"
        "Rules:\n"
        "- The final caption must describe the TARGET video only.\n"
        "- Focus on the main actor/object, motion trajectory, interaction, and outcome.\n"
        "- Preserve the target identity, object type, embodiment, and scene implied by the target reference.\n"
        "- Transfer motion tempo, direction, and action ordering from the source/grounded evidence when applicable.\n"
        "- Do not mention source video, transfer, optical flow, grounding, inference, or first-frame guidance in the caption.\n"
        "- Do not speculate beyond what is strongly supported by the inputs.\n"
        "- Use exactly one sentence for the caption.\n"
        f"- {length_rule}\n\n"
        f"Dataset: {dataset_name}\n"
        "Auxiliary source-motion summary:\n"
        f"{motion_summary}\n\n"
        "Return JSON only:\n"
        "{\n"
        '  "caption": "...",\n'
        '  "subject_tags": ["..."],\n'
        '  "action_tags": ["..."],\n'
        '  "direction_tags": ["..."],\n'
        '  "scene_tags": ["..."]\n'
        "}"
    )


def append_frames_to_content(content, frames, label_prefix: str):
    for index, frame in enumerate(frames):
        content.append({"type": "text", "text": f"{label_prefix} frame {index + 1} at decoded index {frame['frame_index']}."})
        content.append({"type": "image_url", "image_url": {"url": frame["image_url"]}})


def build_request_payload(entry, multimodal_inputs, model_name: str, temperature: float, top_p: float, max_tokens: int, caption_mode: str):
    content = [{"type": "text", "text": build_caption_prompt(entry, caption_mode=caption_mode)}]
    if multimodal_inputs.get("original_video"):
        append_frames_to_content(content, multimodal_inputs["original_video"], "Source video")
    if multimodal_inputs.get("grounded_video"):
        append_frames_to_content(content, multimodal_inputs["grounded_video"], "Grounded optical-flow video")
    if multimodal_inputs.get("edited_video"):
        target_label = "Target video reference" if caption_mode == "conditioning_triplet" else "Target video"
        append_frames_to_content(content, multimodal_inputs["edited_video"], target_label)
    return {
        "model": model_name,
        "messages": [{"role": "user", "content": content}],
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tokens,
        "stream": False,
    }


def call_api_with_retry(url: str, api_key: str, payload):
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    attempts = 0
    while attempts < 10:
        try:
            response = requests.post(url, json=payload, headers=headers, timeout=120)
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as exc:
            log(f"Network/API error: {exc}. Retrying in 5 seconds...")
            time.sleep(5)
            attempts += 1
        except (json.JSONDecodeError, KeyError, IndexError) as exc:
            log(f"Response parse error: {exc}. Retrying in 5 seconds...")
            try:
                log(f"Response text: {response.text}")
            except Exception:
                pass
            time.sleep(5)
            attempts += 1
        except Exception as exc:
            log(f"Unexpected error: {exc}. Retrying in 5 seconds...")
            traceback.print_exc()
            time.sleep(5)
            attempts += 1
    return ""


def extract_caption_from_response(raw_response: str):
    if not raw_response:
        return "", None
    if isinstance(raw_response, dict) and "choices" in raw_response:
        try:
            raw_response = raw_response["choices"][0]["message"]["content"]
        except Exception:
            pass
    if isinstance(raw_response, dict):
        caption = raw_response.get("caption", "")
        if isinstance(caption, str) and caption.strip():
            return caption.strip(), raw_response
        if isinstance(raw_response.get("text"), str):
            raw_response = raw_response["text"]
        elif isinstance(raw_response.get("content"), str):
            raw_response = raw_response["content"]
        elif isinstance(raw_response.get("parts"), list):
            text_chunks = []
            for item in raw_response["parts"]:
                if isinstance(item, str):
                    text_chunks.append(item)
                elif isinstance(item, dict) and isinstance(item.get("text"), str):
                    text_chunks.append(item["text"])
            raw_response = "\n".join(chunk for chunk in text_chunks if chunk.strip())
        else:
            raw_response = json.dumps(raw_response, ensure_ascii=False)
    elif isinstance(raw_response, list):
        text_chunks = []
        for item in raw_response:
            if isinstance(item, str):
                text_chunks.append(item)
            elif isinstance(item, dict):
                if isinstance(item.get("text"), str):
                    text_chunks.append(item["text"])
                elif isinstance(item.get("caption"), str):
                    text_chunks.append(item["caption"])
        raw_response = "\n".join(chunk for chunk in text_chunks if chunk.strip())
    elif not isinstance(raw_response, str):
        raw_response = str(raw_response)

    raw_response = raw_response.strip()
    if raw_response.startswith("```"):
        raw_response = re.sub(r"^```(?:json)?\s*", "", raw_response)
        raw_response = re.sub(r"\s*```$", "", raw_response)
    try:
        payload = json.loads(raw_response)
        return payload.get("caption", "").strip(), payload
    except json.JSONDecodeError:
        match = re.search(r'"caption"\s*:\s*"([^"]+)"', raw_response)
        if match:
            return match.group(1).strip(), {"raw_text": raw_response}
    return raw_response, {"raw_text": raw_response}


def count_jsonl_lines(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open("r", encoding="utf-8") as f:
        return sum(1 for _ in f)


def load_existing_results(results_path: Path):
    done_indices = set()
    status_counts = {"ok": 0, "empty": 0, "prepared_only": 0, "error": 0, "skipped": 0}
    if not results_path.exists():
        return done_indices, status_counts
    with results_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row.get("index"), int):
                done_indices.add(row["index"])
            status = row.get("status")
            if status in status_counts:
                status_counts[status] += 1
    return done_indices, status_counts


def process_entry_task(task):
    entry = task["entry"]
    local_idx = task["local_idx"]
    args = task["args"]
    config = task["config"]

    original_video = entry.get("original_video")
    grounded_video = entry.get("grounded_video", entry.get("ground_video"))
    edited_video = entry.get("edited_video")
    if args["caption_mode"] in ("conditioning_triplet", "full_triplet"):
        missing_keys = [
            key
            for key, value in (
                ("original_video", original_video),
                ("grounded_video", grounded_video),
                ("edited_video", edited_video),
            )
            if not value
        ]
    else:
        missing_keys = [key for key, value in (("edited_video", edited_video),) if not value]
    if missing_keys:
        return {
            "index": local_idx,
            "request_row": None,
            "result_row": {"index": local_idx, "status": "skipped", "reason": f"missing {', '.join(missing_keys)}"},
            "caption": "",
        }

    try:
        multimodal_inputs = {}
        if args["caption_mode"] in ("conditioning_triplet", "full_triplet"):
            multimodal_inputs["original_video"] = sample_video_frames(
                video_path=original_video,
                num_frames=args["source_frames"],
                max_side=args["max_side"],
                jpeg_quality=args["jpeg_quality"],
            )
            multimodal_inputs["grounded_video"] = sample_video_frames(
                video_path=grounded_video,
                num_frames=args["grounded_frames"],
                max_side=args["max_side"],
                jpeg_quality=args["jpeg_quality"],
            )
            multimodal_inputs["edited_video"] = sample_video_frames(
                video_path=edited_video,
                num_frames=args["edited_frames"],
                max_side=args["max_side"],
                jpeg_quality=args["jpeg_quality"],
            )
        else:
            multimodal_inputs["edited_video"] = sample_video_frames(
                video_path=edited_video,
                num_frames=args["edited_frames"],
                max_side=args["max_side"],
                jpeg_quality=args["jpeg_quality"],
            )

        payload = build_request_payload(
            entry=entry,
            multimodal_inputs=multimodal_inputs,
            model_name=config["model"],
            temperature=args["temperature"],
            top_p=args["top_p"],
            max_tokens=args["max_tokens"],
            caption_mode=args["caption_mode"],
        )
        request_row = {
            "index": local_idx,
            "dataset_name": entry.get("dataset_name"),
            "caption_mode": args["caption_mode"],
            "original_video": original_video,
            "grounded_video": grounded_video,
            "edited_video": edited_video,
            "request": payload,
        }

        if args["allow_api"]:
            api_response = call_api_with_retry(config["url"], config["api_key"], payload)
            caption, parsed = extract_caption_from_response(api_response)
            result_row = {
                "index": local_idx,
                "dataset_name": entry.get("dataset_name"),
                "edited_video": edited_video,
                "status": "ok" if caption else "empty",
                "caption": caption,
                "response": parsed,
                "raw_api_response": api_response,
            }
            return {"index": local_idx, "request_row": request_row, "result_row": result_row, "caption": caption}

        result_row = {
            "index": local_idx,
            "dataset_name": entry.get("dataset_name"),
            "caption_mode": args["caption_mode"],
            "original_video": original_video,
            "grounded_video": grounded_video,
            "edited_video": edited_video,
            "status": "prepared_only",
            "num_frames": {key: len(value) for key, value in multimodal_inputs.items()},
        }
        return {"index": local_idx, "request_row": request_row, "result_row": result_row, "caption": ""}
    except Exception as exc:
        result_row = {
            "index": local_idx,
            "dataset_name": entry.get("dataset_name"),
            "caption_mode": args["caption_mode"],
            "edited_video": edited_video,
            "status": "error",
            "error": str(exc),
        }
        return {"index": local_idx, "request_row": None, "result_row": result_row, "caption": ""}


def main():
    args = parse_args()
    manifest = load_json(args.manifest)
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    requests_path = output_dir / "requests.jsonl"
    results_path = output_dir / "results.jsonl"
    metadata_path = output_dir / "metadata.json"
    updated_manifest_path = output_dir / "updated_manifest.json"

    config = parse_eval_gemini_config(args.eval_gemini_path.resolve())
    selected = manifest[args.start_index :]
    if args.max_samples is not None:
        selected = selected[: args.max_samples]

    if args.resume and updated_manifest_path.exists():
        updated_manifest = load_json(updated_manifest_path)
    else:
        updated_manifest = list(manifest)

    if args.resume:
        done_indices, status_counts = load_existing_results(results_path)
        prepared_requests = count_jsonl_lines(requests_path)
        written_results = len(done_indices)
    else:
        done_indices = set()
        status_counts = {"ok": 0, "empty": 0, "prepared_only": 0, "error": 0, "skipped": 0}
        prepared_requests = 0
        written_results = 0
        requests_path.write_text("", encoding="utf-8")
        results_path.write_text("", encoding="utf-8")

    log(f"Preparing caption requests for {len(selected)} entries")
    log(f"Referencing endpoint config from {args.eval_gemini_path.resolve()}")
    if args.allow_api:
        log("API invocation is enabled for this run.")
    else:
        log("API invocation is disabled. Writing request payloads only.")
    if args.resume:
        log(f"Resume mode is enabled. Found {written_results} completed entries already.")

    metadata = {
        "manifest": str(args.manifest.resolve()),
        "eval_gemini_path": str(args.eval_gemini_path.resolve()),
        "model": config["model"],
        "url": config["url"],
        "allow_api": args.allow_api,
        "update_manifest": args.update_manifest,
        "caption_mode": args.caption_mode,
        "frames_per_video": args.frames_per_video,
        "source_frames": args.source_frames,
        "grounded_frames": args.grounded_frames,
        "edited_frames": args.edited_frames,
        "start_index": args.start_index,
        "max_samples": args.max_samples,
        "save_every": args.save_every,
        "num_workers": args.num_workers,
        "resume": args.resume,
        "prepared_requests": prepared_requests,
        "results": written_results,
        "status_counts": dict(status_counts),
    }
    save_json(metadata_path, metadata)

    progress = tqdm(
        total=len(selected),
        desc="Gemini captioning",
        unit="sample",
        dynamic_ncols=True,
        file=sys.stderr,
        initial=written_results,
    )
    runtime_args = {
        "caption_mode": args.caption_mode,
        "frames_per_video": args.frames_per_video,
        "source_frames": resolve_requested_frame_count(args, "original_video"),
        "grounded_frames": resolve_requested_frame_count(args, "grounded_video"),
        "edited_frames": resolve_requested_frame_count(args, "edited_video"),
        "max_side": args.max_side,
        "jpeg_quality": args.jpeg_quality,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "max_tokens": args.max_tokens,
        "allow_api": args.allow_api,
    }

    pending = []
    for offset, entry in enumerate(selected):
        local_idx = args.start_index + offset
        if local_idx in done_indices:
            continue
        pending.append({"local_idx": local_idx, "entry": entry, "args": runtime_args, "config": config})

    with ThreadPoolExecutor(max_workers=max(1, int(args.num_workers))) as executor:
        future_map = {executor.submit(process_entry_task, task): task["local_idx"] for task in pending}
        for completed_count, future in enumerate(as_completed(future_map), start=1):
            outcome = future.result()
            request_row = outcome["request_row"]
            result_row = outcome["result_row"]
            local_idx = outcome["index"]
            if request_row is not None:
                append_jsonl(requests_path, request_row)
                prepared_requests += 1
            append_jsonl(results_path, result_row)
            written_results += 1
            status = result_row.get("status")
            if status in status_counts:
                status_counts[status] += 1
            if args.update_manifest and outcome["caption"]:
                updated_manifest[local_idx]["text"] = outcome["caption"]
                updated_manifest[local_idx]["text_source"] = f"gemini_caption_{args.caption_mode}"

            if args.update_manifest and written_results % max(1, args.save_every) == 0:
                save_json(updated_manifest_path, updated_manifest)

            metadata["prepared_requests"] = prepared_requests
            metadata["results"] = written_results
            metadata["status_counts"] = dict(status_counts)
            save_json(metadata_path, metadata)
            progress.update(1)
            progress.set_postfix(
                ok=status_counts["ok"],
                empty=status_counts["empty"],
                err=status_counts["error"],
                refresh=False,
            )

    progress.close()

    metadata["prepared_requests"] = prepared_requests
    metadata["results"] = written_results
    metadata["status_counts"] = dict(status_counts)
    save_json(metadata_path, metadata)

    if args.update_manifest:
        save_json(updated_manifest_path, updated_manifest)


if __name__ == "__main__":
    main()
