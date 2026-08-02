#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoImageProcessor, AutoProcessor, CLIPModel, ViTModel


@dataclass
class SampleRecord:
    method: str
    sample_id: str
    debug_path: Path
    info_path: Path
    prompt_text: str
    core_prompt_text: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate ablation cache-infer outputs on the generated target clip, defined as the last 25 frames "
            "of each debug.mp4. Implements VBench-style subject/background consistency plus CLIP-based "
            "text alignment and appearance consistency."
        )
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("/mnt/dataset/yumi/wzk/robot_MT/VideoCoF/ablation/cache_infer_random100"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/mnt/dataset/yumi/wzk/robot_MT/VideoCoF/ablation/cache_infer_random100_metrics"),
    )
    parser.add_argument("--methods", nargs="*", default=None, help="Optional method directory names to score.")
    parser.add_argument("--debug-name", type=str, default="debug.mp4")
    parser.add_argument("--info-name", type=str, default="info.json")
    parser.add_argument("--generated-frames", type=int, default=25, help="Use the last N frames of debug.mp4.")
    parser.add_argument(
        "--source-frames",
        type=int,
        default=25,
        help="Number of source frames at the front of debug.mp4; used to choose the appearance reference frame.",
    )
    parser.add_argument(
        "--appearance-ref",
        type=str,
        choices=("source_first", "source_last"),
        default="source_first",
        help="Reference frame for appearance consistency.",
    )
    parser.add_argument(
        "--text-prompt-mode",
        type=str,
        choices=("auto", "full", "core"),
        default="auto",
        help="Prompt variant used for CLIP text alignment.",
    )
    parser.add_argument(
        "--clip-model-path",
        type=str,
        default=None,
        help="Local CLIP model directory, e.g. a snapshot of openai/clip-vit-base-patch32.",
    )
    parser.add_argument(
        "--dino-model-path",
        type=str,
        default=None,
        help="Local DINO model directory, e.g. a snapshot of facebook/dino-vits16.",
    )
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument(
        "--intersection-only",
        action="store_true",
        help="Only score sample_ids shared by all methods. This is recommended for fair ablation comparison.",
    )
    parser.add_argument(
        "--export-last25-dir",
        type=Path,
        default=None,
        help="Optional directory to save each generated last-25-frame clip as mp4.",
    )
    return parser.parse_args()


def discover_method_dirs(root: Path, requested: list[str] | None) -> list[Path]:
    if requested:
        dirs = [root / name for name in requested]
    else:
        dirs = sorted([path for path in root.iterdir() if path.is_dir()])
    missing = [str(path) for path in dirs if not path.is_dir()]
    if missing:
        raise FileNotFoundError(f"Missing method directories: {missing}")
    return dirs


def extract_core_prompt(prompt_text: str) -> str:
    if not isinstance(prompt_text, str):
        return ""
    prefix = "and finally "
    suffix = ", with motion inferred"
    if prefix in prompt_text and suffix in prompt_text:
        start = prompt_text.find(prefix) + len(prefix)
        end = prompt_text.find(suffix, start)
        if end > start:
            return prompt_text[start:end].strip()
    return prompt_text.strip()


def load_records(method_dir: Path, debug_name: str, info_name: str) -> dict[str, SampleRecord]:
    results: dict[str, SampleRecord] = {}
    for sample_dir in sorted(method_dir.glob("cache_*")):
        debug_path = sample_dir / debug_name
        info_path = sample_dir / info_name
        if not debug_path.is_file() or not info_path.is_file():
            continue
        info = json.loads(info_path.read_text(encoding="utf-8"))
        prompt_text = str(info.get("prompt_text") or "").strip()
        results[sample_dir.name] = SampleRecord(
            method=method_dir.name,
            sample_id=sample_dir.name,
            debug_path=debug_path,
            info_path=info_path,
            prompt_text=prompt_text,
            core_prompt_text=extract_core_prompt(prompt_text),
        )
    if not results:
        raise RuntimeError(f"No valid cache_* records found under {method_dir}")
    return results


def common_sample_ids(records_by_method: dict[str, dict[str, SampleRecord]], intersection_only: bool) -> list[str]:
    sample_sets = [set(records.keys()) for records in records_by_method.values()]
    if not sample_sets:
        return []
    if intersection_only:
        common = set.intersection(*sample_sets)
    else:
        common = set.union(*sample_sets)
    return sorted(common)


def read_video_rgb(path: Path) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {path}")
    frames: list[np.ndarray] = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    if not frames:
        raise RuntimeError(f"No readable frames in {path}")
    return frames


def save_rgb_video(frames: list[np.ndarray], path: Path, fps: float = 10.0) -> None:
    if not frames:
        raise ValueError(f"No frames to save for {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    height, width = frames[0].shape[:2]
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        float(fps),
        (int(width), int(height)),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open writer: {path}")
    try:
        for frame in frames:
            writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    finally:
        writer.release()


def cosine_value(x: torch.Tensor, y: torch.Tensor) -> float:
    return float(F.cosine_similarity(x, y, dim=-1).item())


def mean_or_nan(values: Iterable[float]) -> float:
    vals = [float(v) for v in values if not math.isnan(float(v))]
    if not vals:
        return float("nan")
    return float(sum(vals) / len(vals))


class ClipFeatureModel:
    def __init__(self, model_path: str, device: torch.device):
        self.device = device
        self.processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
        self.model = CLIPModel.from_pretrained(model_path, local_files_only=True).to(device).eval()

    @staticmethod
    def _unwrap_feature_output(output) -> torch.Tensor:
        if torch.is_tensor(output):
            return output
        if hasattr(output, "image_embeds") and torch.is_tensor(output.image_embeds):
            return output.image_embeds
        if hasattr(output, "text_embeds") and torch.is_tensor(output.text_embeds):
            return output.text_embeds
        if hasattr(output, "pooler_output") and torch.is_tensor(output.pooler_output):
            return output.pooler_output
        if hasattr(output, "last_hidden_state") and torch.is_tensor(output.last_hidden_state):
            return output.last_hidden_state[:, 0]
        raise TypeError(f"Unsupported CLIP feature output type: {type(output)}")

    @torch.inference_mode()
    def encode_images(self, frames: list[np.ndarray], batch_size: int) -> torch.Tensor:
        feats: list[torch.Tensor] = []
        pil_images = [Image.fromarray(frame) for frame in frames]
        for start in range(0, len(pil_images), batch_size):
            batch = pil_images[start : start + batch_size]
            inputs = self.processor(images=batch, return_tensors="pt")
            pixel_values = inputs["pixel_values"].to(self.device, non_blocking=True)
            image_features = self._unwrap_feature_output(self.model.get_image_features(pixel_values=pixel_values))
            image_features = F.normalize(image_features, dim=-1, p=2)
            feats.append(image_features.cpu())
        return torch.cat(feats, dim=0)

    @torch.inference_mode()
    def encode_text(self, text: str) -> torch.Tensor:
        inputs = self.processor(text=[text], return_tensors="pt", padding=True, truncation=True)
        inputs = {key: value.to(self.device, non_blocking=True) for key, value in inputs.items()}
        text_features = self._unwrap_feature_output(self.model.get_text_features(**inputs))
        return F.normalize(text_features, dim=-1, p=2).cpu()[0]


class DinoFeatureModel:
    def __init__(self, model_path: str, device: torch.device):
        self.device = device
        self.processor = AutoImageProcessor.from_pretrained(model_path, local_files_only=True)
        self.model = ViTModel.from_pretrained(model_path, local_files_only=True).to(device).eval()

    @torch.inference_mode()
    def encode_images(self, frames: list[np.ndarray], batch_size: int) -> torch.Tensor:
        feats: list[torch.Tensor] = []
        pil_images = [Image.fromarray(frame) for frame in frames]
        for start in range(0, len(pil_images), batch_size):
            batch = pil_images[start : start + batch_size]
            inputs = self.processor(images=batch, return_tensors="pt")
            pixel_values = inputs["pixel_values"].to(self.device, non_blocking=True)
            outputs = self.model(pixel_values=pixel_values)
            image_features = outputs.last_hidden_state[:, 0]
            image_features = F.normalize(image_features, dim=-1, p=2)
            feats.append(image_features.cpu())
        return torch.cat(feats, dim=0)


def vbench_style_consistency(features: torch.Tensor) -> tuple[float, float, int]:
    if features.shape[0] <= 1:
        return float("nan"), float("nan"), 0
    first = features[0:1]
    former = first
    total = 0.0
    per_frame: list[float] = []
    for i in range(1, features.shape[0]):
        cur = features[i : i + 1]
        sim_pre = max(0.0, cosine_value(former, cur))
        sim_fir = max(0.0, cosine_value(first, cur))
        score = (sim_pre + sim_fir) / 2.0
        total += score
        per_frame.append(score)
        former = cur
    return float(total / (features.shape[0] - 1)), float(total), len(per_frame)


def appearance_consistency(
    clip_features: torch.Tensor,
    reference_feature: torch.Tensor,
) -> float:
    sims = torch.matmul(clip_features, reference_feature.unsqueeze(-1)).squeeze(-1)
    return float(sims.mean().item())


def text_alignment_score(
    clip_features: torch.Tensor,
    text_feature: torch.Tensor,
) -> float:
    sims = torch.matmul(clip_features, text_feature.unsqueeze(-1)).squeeze(-1)
    return float(sims.mean().item())


def pick_prompt(record: SampleRecord, mode: str) -> str:
    if mode == "full":
        return record.prompt_text
    if mode == "core":
        return record.core_prompt_text
    return record.core_prompt_text or record.prompt_text


def pick_reference_frame(all_frames: list[np.ndarray], source_frames: int, mode: str) -> np.ndarray:
    if mode == "source_last":
        index = max(0, min(len(all_frames) - 1, int(source_frames) - 1))
    else:
        index = 0
    return all_frames[index]


def score_method(
    method: str,
    records: dict[str, SampleRecord],
    sample_ids: list[str],
    output_dir: Path,
    generated_frames: int,
    source_frames: int,
    appearance_ref: str,
    text_prompt_mode: str,
    clip_model: ClipFeatureModel | None,
    dino_model: DinoFeatureModel | None,
    batch_size: int,
    export_last25_dir: Path | None,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    rows: list[dict[str, object]] = []
    subject_video_scores: list[float] = []
    background_video_scores: list[float] = []
    text_scores: list[float] = []
    appearance_scores: list[float] = []
    subject_total = 0.0
    subject_cnt = 0
    background_total = 0.0
    background_cnt = 0

    for sample_id in sample_ids:
        record = records.get(sample_id)
        if record is None:
            continue
        all_frames = read_video_rgb(record.debug_path)
        gen_frames = all_frames[-int(generated_frames) :]
        if export_last25_dir is not None:
            save_rgb_video(gen_frames, export_last25_dir / method / f"{sample_id}.mp4")

        row: dict[str, object] = {
            "method": method,
            "sample_id": sample_id,
            "debug_path": str(record.debug_path),
            "prompt_text": record.prompt_text,
            "core_prompt_text": record.core_prompt_text,
        }

        clip_features = None
        if clip_model is not None:
            clip_features = clip_model.encode_images(gen_frames, batch_size=batch_size)
            bg_mean, bg_sum, bg_count = vbench_style_consistency(clip_features)
            row["background_consistency"] = bg_mean
            if not math.isnan(bg_mean):
                background_video_scores.append(bg_mean)
                background_total += bg_sum
                background_cnt += bg_count

            ref_frame = pick_reference_frame(all_frames, source_frames=source_frames, mode=appearance_ref)
            ref_feature = clip_model.encode_images([ref_frame], batch_size=1)[0]
            app_score = appearance_consistency(clip_features, ref_feature)
            row["appearance_consistency"] = app_score
            appearance_scores.append(app_score)

            prompt = pick_prompt(record, text_prompt_mode)
            if prompt:
                text_feature = clip_model.encode_text(prompt)
                txt_score = text_alignment_score(clip_features, text_feature)
                row["text_alignment"] = txt_score
                text_scores.append(txt_score)
            else:
                row["text_alignment"] = float("nan")
        else:
            row["background_consistency"] = float("nan")
            row["appearance_consistency"] = float("nan")
            row["text_alignment"] = float("nan")

        if dino_model is not None:
            dino_features = dino_model.encode_images(gen_frames, batch_size=batch_size)
            subj_mean, subj_sum, subj_count = vbench_style_consistency(dino_features)
            row["subject_consistency"] = subj_mean
            if not math.isnan(subj_mean):
                subject_video_scores.append(subj_mean)
                subject_total += subj_sum
                subject_cnt += subj_count
        else:
            row["subject_consistency"] = float("nan")

        rows.append(row)

    summary = {
        "method": method,
        "num_scored_samples": len(rows),
        "subject_consistency_mean_video": mean_or_nan(subject_video_scores),
        "subject_consistency_mean_frame_weighted": float(subject_total / subject_cnt) if subject_cnt > 0 else float("nan"),
        "background_consistency_mean_video": mean_or_nan(background_video_scores),
        "background_consistency_mean_frame_weighted": float(background_total / background_cnt) if background_cnt > 0 else float("nan"),
        "text_alignment_mean": mean_or_nan(text_scores),
        "appearance_consistency_mean": mean_or_nan(appearance_scores),
    }
    return rows, summary


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = sorted({key for row in rows for key in row.keys()})
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main() -> int:
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() and str(args.device).startswith("cuda") else "cpu")

    method_dirs = discover_method_dirs(args.root, args.methods)
    records_by_method = {path.name: load_records(path, args.debug_name, args.info_name) for path in method_dirs}
    sample_ids = common_sample_ids(records_by_method, intersection_only=bool(args.intersection_only))
    if not sample_ids:
        raise RuntimeError("No sample ids found to score.")

    clip_model = ClipFeatureModel(args.clip_model_path, device) if args.clip_model_path else None
    dino_model = DinoFeatureModel(args.dino_model_path, device) if args.dino_model_path else None

    args.output_dir.mkdir(parents=True, exist_ok=True)
    all_rows: list[dict[str, object]] = []
    summaries: list[dict[str, object]] = []

    for method in sorted(records_by_method):
        rows, summary = score_method(
            method=method,
            records=records_by_method[method],
            sample_ids=sample_ids,
            output_dir=args.output_dir,
            generated_frames=int(args.generated_frames),
            source_frames=int(args.source_frames),
            appearance_ref=str(args.appearance_ref),
            text_prompt_mode=str(args.text_prompt_mode),
            clip_model=clip_model,
            dino_model=dino_model,
            batch_size=int(args.batch_size),
            export_last25_dir=args.export_last25_dir,
        )
        all_rows.extend(rows)
        summaries.append(summary)

    summary_payload = {
        "root": str(args.root),
        "methods": [path.name for path in method_dirs],
        "num_common_sample_ids": len(sample_ids),
        "intersection_only": bool(args.intersection_only),
        "generated_frames": int(args.generated_frames),
        "source_frames": int(args.source_frames),
        "appearance_ref": str(args.appearance_ref),
        "text_prompt_mode": str(args.text_prompt_mode),
        "clip_model_path": args.clip_model_path,
        "dino_model_path": args.dino_model_path,
        "summaries": summaries,
    }

    (args.output_dir / "summary.json").write_text(json.dumps(summary_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    (args.output_dir / "per_sample.json").write_text(json.dumps(all_rows, indent=2, ensure_ascii=False), encoding="utf-8")
    write_csv(args.output_dir / "per_sample.csv", all_rows)
    write_csv(args.output_dir / "summary.csv", summaries)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
