#!/usr/bin/env python

import argparse
import fcntl
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import imageio
import numpy as np
import torch
import torch.distributed as dist
from diffusers import FlowMatchEulerDiscreteScheduler
from omegaconf import OmegaConf
from PIL import Image
from tqdm.auto import tqdm

current_file_path = os.path.abspath(__file__)
project_roots = [
    os.path.dirname(current_file_path),
    os.path.dirname(os.path.dirname(current_file_path)),
    os.path.dirname(os.path.dirname(os.path.dirname(current_file_path))),
]
for project_root in project_roots:
    if project_root not in sys.path:
        sys.path.insert(0, project_root)

from scripts.videocof.handtrack_utils import (
    copy_keypoints_into_single_latent_batch,
    has_valid_keypoints,
    load_explicit_keypoints,
    resolve_keypoint_frame_shape,
    resolve_keypoints_from_sources,
)
from scripts.videocof.scratch_hamer import run_scratch_hamer, sample_scratch_video
from scripts.videocof.train import encode_prompt_batch
from videox_fun.models import (
    AutoTokenizer,
    AutoencoderKLWan,
    WanT5EncoderModel,
    WanTransformer3DModel,
)
from videox_fun.pipeline import WanPipeline
from videox_fun.utils.fm_solvers import FlowDPMSolverMultistepScheduler
from videox_fun.utils.fm_solvers_unipc import FlowUniPCMultistepScheduler
from videox_fun.utils.fp8_optimization import (
    convert_model_weight_to_float8,
    convert_weight_dtype_wrapper,
    replace_parameters_by_name,
)
from videox_fun.utils.lora_utils import (
    load_videocof_extra_state,
    merge_lora,
    split_videocof_checkpoint_state_dict,
    unmerge_lora,
)
from videox_fun.utils.triplet_ablation import (
    TEMPORAL_INDEX_MODE_SHARED_SOURCE_GROUND,
    TEMPORAL_INDEX_MODES,
    TRIPLET_ATTENTION_MODE_SOURCE_SELF_ONLY,
    TRIPLET_ATTENTION_MODES,
)
from videox_fun.utils.utils import filter_kwargs, save_videos_grid


GPU_memory_mode = "model_full_load"
config_path = "config/wan2.1/wan_civitai.yaml"
sampler_name = "Flow_Unipc"
fps = 10
weight_dtype = torch.bfloat16
negative_prompt = (
    "Bright tones, overexposed, static, blurred details, subtitles, style, works, paintings, images, "
    "static, overall gray, worst quality, low quality, JPEG compression residue, ugly, incomplete, "
    "extra fingers, poorly drawn hands, poorly drawn faces, deformed, disfigured, misshapen limbs, "
    "fused fingers, still picture, messy background, three legs, many people in the background, walking backwards"
)
PROMPT_TEMPLATE = (
    "A video sequence showing three parts: first a video which is an image spanned with customized motion trajectory, "
    "then a predicted optical flow of the video that would happen with the given motion under the scenario in the first part, "
    "and finally {edit_instruction}, with motion inferred from the first video and the corresponding optical flow video."
)
PROMPT_TEMPLATE_CACHE_TRACKING_FINAL = (
    "A video sequence showing three parts: first the original video, then an optical flow video recording the motion of the first video, "
    "and finally {edit_instruction}, with motion transferred from the first video and the optical flow video."
)


def parse_args():
    parser = argparse.ArgumentParser(description="Handtrack-aware VideoCoF inference")
    parser.add_argument("--mode", type=str, required=True, choices=["video", "image_keypoints", "cache", "scratch", "hybrid"])
    parser.add_argument("--model_name", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--videocof_path", type=str, required=True)
    parser.add_argument(
        "--gpu_memory_mode",
        type=str,
        default=GPU_memory_mode,
        choices=[
            "model_full_load",
            "sequential_cpu_offload",
            "model_cpu_offload",
            "model_cpu_offload_and_qfloat8",
            "model_full_load_and_qfloat8",
        ],
    )
    parser.add_argument("--lora_path", type=str, default=None)
    parser.add_argument("--enable_acceleration_lora", action="store_true")
    parser.add_argument("--acceleration_lora_path", type=str, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--width", type=int, default=832)
    parser.add_argument("--num_frames", type=int, default=75)
    parser.add_argument("--source_frames", type=int, default=25)
    parser.add_argument("--reasoning_frames", type=int, default=25)
    parser.add_argument("--num_inference_steps", type=int, default=50)
    parser.add_argument("--shift", type=int, default=3)
    parser.add_argument("--guidance_scale", type=float, default=5.0)
    parser.add_argument("--repeat_rope", action="store_true")
    parser.add_argument("--rope_segment_gap", type=int, default=3)
    parser.add_argument(
        "--motion_transfer_temporal_index_mode",
        type=str,
        choices=TEMPORAL_INDEX_MODES,
        default=TEMPORAL_INDEX_MODE_SHARED_SOURCE_GROUND,
    )
    parser.add_argument("--future_prediction_mode", action="store_true")
    parser.add_argument("--source_condition_latents", type=int, default=4)
    parser.add_argument("--use_motion_transfer_temporal_positions", action="store_true")
    parser.add_argument(
        "--triplet_attention_mode",
        type=str,
        choices=TRIPLET_ATTENTION_MODES,
        default=TRIPLET_ATTENTION_MODE_SOURCE_SELF_ONLY,
    )
    parser.add_argument("--no_flow_reasoning", action="store_true")
    parser.add_argument("--include_source_in_cot_output", action="store_true")
    parser.add_argument("--dump_attention_qk", action="store_true")
    parser.add_argument("--attention_steps", type=str, default="25,45")
    parser.add_argument("--attention_layers", type=str, default="16,29")
    parser.add_argument("--attention_output_subdir", type=str, default="attention_qk")
    parser.add_argument("--overwrite", action="store_true")

    parser.add_argument("--video_path", type=str, default=None)
    parser.add_argument("--source_image_path", type=str, default=None)
    parser.add_argument("--target_image_path", type=str, default=None)
    parser.add_argument("--keypoints_path", type=str, default=None)
    parser.add_argument("--hand_recon_json", type=str, default=None)
    parser.add_argument("--prompt", type=str, default=None)
    parser.add_argument("--sample_id", type=str, default=None)
    parser.add_argument("--manifest_entry_json", type=str, default=None)

    parser.add_argument("--cached_data_dir", type=str, default=None)
    parser.add_argument("--cached_data_meta", type=str, default=None)
    parser.add_argument("--hybrid_manifest", type=str, default=None)
    parser.add_argument("--indices", type=str, default=None)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--target_image_key", type=str, default="target_image_path")
    parser.add_argument("--target_video_key", type=str, default="edited_video")
    parser.add_argument("--target_first_frame_key", type=str, default="target_first_frame")
    parser.add_argument("--target_anchor_source_key", type=str, default="other_first_frame")
    parser.add_argument("--text_key", type=str, default="text")
    parser.add_argument("--hand_recon_key", type=str, default="hand_reconstruction")
    parser.add_argument("--target_flow_key", type=str, default="target_optical_flow_video")
    parser.add_argument("--keypoint_conf_threshold", type=float, default=0.2)
    parser.add_argument("--max_keypoint_hands", type=int, default=2)
    parser.add_argument("--keypoint_copy_radius", type=int, default=2)
    parser.add_argument("--scratch_hamer_root", type=str, default=None)
    parser.add_argument("--scratch_hamer_yolo_model", type=str, default=None)
    parser.add_argument("--scratch_hamer_batch_size", type=int, default=64)
    parser.add_argument("--scratch_hamer_num_workers", type=int, default=0)
    parser.add_argument("--scratch_hamer_rescale_factor", type=float, default=1.3)
    parser.add_argument("--scratch_hamer_save_vertices", action="store_true")
    return parser.parse_args()


def resize_and_crop_image(image: Image.Image, target_height: int, target_width: int) -> Image.Image:
    scale = max(target_width / image.size[0], target_height / image.size[1])
    resized = image.resize(
        (int(round(image.size[0] * scale)), int(round(image.size[1] * scale))),
        Image.Resampling.BICUBIC,
    )
    left = max((resized.size[0] - target_width) // 2, 0)
    top = max((resized.size[1] - target_height) // 2, 0)
    return resized.crop((left, top, left + target_width, top + target_height))


def load_video_frames(video_path: str, source_frames: int, target_height: int, target_width: int):
    reader = imageio.get_reader(video_path)
    try:
        total_frames = reader.count_frames()
    except Exception:
        total_frames = sum(1 for _ in reader)
        reader = imageio.get_reader(video_path)

    frame_indices = np.linspace(0, max(total_frames - 1, 0), source_frames, dtype=int)
    frames = []
    raw_height = raw_width = None
    for idx in frame_indices:
        frame = reader.get_data(idx)
        pil_frame = Image.fromarray(frame).convert("RGB")
        raw_width, raw_height = pil_frame.size
        pil_frame = resize_and_crop_image(pil_frame, target_height=target_height, target_width=target_width)
        frames.append(np.array(pil_frame))
    reader.close()

    while len(frames) < source_frames:
        frames.append(frames[-1].copy())

    tensor = torch.from_numpy(np.stack(frames, axis=0)).permute(3, 0, 1, 2).unsqueeze(0).float()
    tensor = tensor * (2.0 / 255.0) - 1.0
    return tensor, raw_height or target_height, raw_width or target_width


def load_image_tensor(image_path: str, height: int, width: int):
    image = Image.open(image_path).convert("RGB")
    raw_width, raw_height = image.size
    image = resize_and_crop_image(image, target_height=height, target_width=width)
    image_np = np.array(image)
    tensor = torch.from_numpy(image_np).permute(2, 0, 1).unsqueeze(0).float()
    tensor = tensor * (2.0 / 255.0) - 1.0
    return tensor, image_np, raw_height, raw_width


def load_first_frame_image(image_path: str, height: int, width: int):
    tensor, _, _, _ = load_image_tensor(image_path, height, width)
    return tensor.unsqueeze(2)


def load_first_frame_from_video(video_path: str, height: int, width: int):
    reader = imageio.get_reader(video_path)
    try:
        frame = reader.get_data(0)
    finally:
        reader.close()
    pil_frame = Image.fromarray(frame).convert("RGB")
    raw_width, raw_height = pil_frame.size
    pil_frame = resize_and_crop_image(pil_frame, target_height=height, target_width=width)
    image_np = np.array(pil_frame)
    tensor = torch.from_numpy(image_np).permute(2, 0, 1).unsqueeze(0).float()
    tensor = tensor * (2.0 / 255.0) - 1.0
    return tensor.unsqueeze(2), raw_height, raw_width


def repeat_source_image(source_image_path: str, source_frames: int, height: int, width: int):
    tensor, _, raw_height, raw_width = load_image_tensor(source_image_path, height, width)
    repeated = tensor.unsqueeze(2).repeat(1, 1, source_frames, 1, 1)
    return repeated, raw_height, raw_width
def parse_indices_arg(indices: Optional[str]) -> Optional[List[int]]:
    if not indices:
        return None
    parsed = []
    for part in indices.split(","):
        text = part.strip()
        if text:
            parsed.append(int(text))
    return parsed


def parse_csv_ints(text: str, field_name: str) -> List[int]:
    values: List[int] = []
    seen = set()
    for part in str(text or "").split(","):
        item = part.strip()
        if not item:
            continue
        value = int(item)
        if value not in seen:
            values.append(value)
            seen.add(value)
    if not values:
        raise ValueError(f"{field_name} must include at least one integer value.")
    return values


def load_json_entry(path: Optional[str]) -> Dict[str, Any]:
    if not path:
        return {}
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected dict JSON at {path}, got {type(payload).__name__}")
    return payload


def build_prompt(edit_text: str, template: str = PROMPT_TEMPLATE) -> str:
    if not isinstance(edit_text, str) or not edit_text.strip():
        raise ValueError("A non-empty edit prompt/text is required.")
    return template.format(edit_instruction=edit_text.strip())


def save_results(tensor: torch.Tensor, file_path: str, fps_out: int = 16):
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    save_videos_grid(tensor, file_path, fps=fps_out)


def save_debug_video(source_video: torch.Tensor, sample_tensor: torch.Tensor, file_path: str, fps_out: int = 16):
    sample = sample_tensor.detach().cpu().clamp(0.0, 1.0)
    save_videos_grid(sample, file_path, fps=fps_out)


def build_scheduler(config):
    scheduler_cls = {
        "Flow": FlowMatchEulerDiscreteScheduler,
        "Flow_Unipc": FlowUniPCMultistepScheduler,
        "Flow_DPM++": FlowDPMSolverMultistepScheduler,
    }[sampler_name]
    if sampler_name in ["Flow_Unipc", "Flow_DPM++"]:
        config["scheduler_kwargs"]["shift"] = 1
    return scheduler_cls(**filter_kwargs(scheduler_cls, OmegaConf.to_container(config["scheduler_kwargs"])))


def init_distributed():
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size > 1:
        try:
            dist.init_process_group(backend="nccl", device_id=torch.device(f"cuda:{local_rank}"))
        except TypeError:
            dist.init_process_group(backend="nccl")
        rank = dist.get_rank()
        world_size = dist.get_world_size()
    else:
        rank = 0
        world_size = 1
    return rank, world_size, local_rank


def rank_print(rank: int, message: str):
    print(f"[GPU {rank}] {message}")


def build_pipeline(args, device, rank: int):
    config = OmegaConf.load(config_path)
    transformer = WanTransformer3DModel.from_pretrained(
        os.path.join(args.model_name, config["transformer_additional_kwargs"].get("transformer_subpath", "transformer")),
        transformer_additional_kwargs=OmegaConf.to_container(config["transformer_additional_kwargs"]),
        low_cpu_mem_usage=True,
        torch_dtype=weight_dtype,
    )
    vae = AutoencoderKLWan.from_pretrained(
        os.path.join(args.model_name, config["vae_kwargs"].get("vae_subpath", "vae")),
        additional_kwargs=OmegaConf.to_container(config["vae_kwargs"]),
    ).to(weight_dtype)
    tokenizer = AutoTokenizer.from_pretrained(
        os.path.join(args.model_name, config["text_encoder_kwargs"].get("tokenizer_subpath", "tokenizer")),
    )
    text_encoder = WanT5EncoderModel.from_pretrained(
        os.path.join(args.model_name, config["text_encoder_kwargs"].get("text_encoder_subpath", "text_encoder")),
        additional_kwargs=OmegaConf.to_container(config["text_encoder_kwargs"]),
        low_cpu_mem_usage=True,
        torch_dtype=weight_dtype,
    )
    pipeline = WanPipeline(
        transformer=transformer,
        vae=vae,
        tokenizer=tokenizer,
        text_encoder=text_encoder,
        scheduler=build_scheduler(config),
    )

    if args.enable_acceleration_lora:
        default_acc_path = os.path.join(args.model_name, "Wan2.1_Text_to_Video_14B_FusionX_LoRA.safetensors")
        acc_lora_path = args.acceleration_lora_path or default_acc_path
        if os.path.exists(acc_lora_path):
            rank_print(rank, f"Merge Acceleration LoRA: {acc_lora_path}")
            pipeline = merge_lora(pipeline, acc_lora_path, multiplier=1.0, device=device)
        else:
            rank_print(rank, f"Warning: Acceleration LoRA not found at {acc_lora_path}")

    from safetensors.torch import load_file

    primary_lora_path = args.lora_path or args.videocof_path
    state_dict = load_file(primary_lora_path)
    lora_state_dict, extra_state_dict = split_videocof_checkpoint_state_dict(state_dict)
    loaded_extra_keys = load_videocof_extra_state(pipeline.transformer, extra_state_dict)
    pipeline = merge_lora(pipeline, primary_lora_path, 1.0, device=device, state_dict=lora_state_dict)
    if loaded_extra_keys:
        rank_print(rank, f"Loaded VideoCoF extra weights: {loaded_extra_keys}")
    if args.lora_path:
        rank_print(rank, f"Loaded primary LoRA from --lora_path only: {primary_lora_path}")
    else:
        rank_print(rank, f"Loaded primary LoRA from --videocof_path: {primary_lora_path}")

    if args.gpu_memory_mode == "sequential_cpu_offload":
        replace_parameters_by_name(transformer, ["modulation"], device=device)
        transformer.freqs = transformer.freqs.to(device=device)
        pipeline.enable_sequential_cpu_offload(device=device)
    elif args.gpu_memory_mode == "model_cpu_offload_and_qfloat8":
        convert_model_weight_to_float8(transformer, exclude_module_name=["modulation"], device=device)
        convert_weight_dtype_wrapper(transformer, weight_dtype)
        pipeline.enable_model_cpu_offload(device=device)
    elif args.gpu_memory_mode == "model_cpu_offload":
        pipeline.enable_model_cpu_offload(device=device)
    elif args.gpu_memory_mode == "model_full_load_and_qfloat8":
        convert_model_weight_to_float8(transformer, exclude_module_name=["modulation"], device=device)
        convert_weight_dtype_wrapper(transformer, weight_dtype)
        pipeline.to(device=device)
    else:
        pipeline.to(device=device)
    pipeline._videocof_keep_models_loaded = args.gpu_memory_mode in {
        "model_full_load",
        "model_full_load_and_qfloat8",
    }
    transformer_device = next(pipeline.transformer.parameters()).device
    vae_device = next(pipeline.vae.parameters()).device
    text_encoder_device = next(pipeline.text_encoder.parameters()).device
    rank_print(
        rank,
        "Pipeline devices: "
        f"transformer={transformer_device}, vae={vae_device}, text_encoder={text_encoder_device}, "
        f"keep_loaded={pipeline._videocof_keep_models_loaded}",
    )
    return pipeline


def make_prompt_embeds(tokenizer, text_encoder, prompt: str, device):
    return encode_prompt_batch(
        tokenizer=tokenizer,
        text_encoder=text_encoder,
        prompts=[prompt],
        device=device,
        max_length=512,
    )


def prompt_embeds_from_cache(payload, tokenizer, text_encoder, device):
    prompt_embeds = payload.get("prompt_embeds")
    prompt_seq_len = payload.get("prompt_seq_len")
    if torch.is_tensor(prompt_embeds) and prompt_seq_len is not None:
        seq_len = int(prompt_seq_len)
        return [prompt_embeds[:seq_len].to(device=device, dtype=weight_dtype)]
    prompt_text = payload.get("text")
    if not isinstance(prompt_text, str) or not prompt_text.strip():
        raise ValueError("Cache mode requires prompt_embeds/prompt_seq_len or a non-empty cached text field.")
    return make_prompt_embeds(tokenizer, text_encoder, prompt_text, device)


def compute_segment_latent_counts(pipeline, args):
    compression_ratio = getattr(pipeline.vae, "temporal_compression_ratio", 4)
    source_latent_count = 1 if args.source_frames == 1 else (args.source_frames - 1) // compression_ratio + 1
    ground_frames = args.reasoning_frames
    target_frames = max(args.num_frames - args.source_frames - args.reasoning_frames, 1)
    if ground_frames == 0:
        ground_latent_count = 0
    else:
        ground_latent_count = 1 if ground_frames <= 1 else (ground_frames - 1) // compression_ratio + 1
    target_latent_count = 1 if target_frames <= 1 else (target_frames - 1) // compression_ratio + 1
    return source_latent_count, ground_latent_count, target_latent_count, target_frames


def source_condition_count(args, source_latent_count: int):
    if not args.future_prediction_mode:
        return source_latent_count
    return max(1, min(int(args.source_condition_latents), source_latent_count))


def build_cache_mode_latents(
    pipeline,
    src_latents: torch.Tensor,
    other_first_frame: torch.Tensor,
    args,
    device,
    generator,
    target_anchor_latents: Optional[torch.Tensor] = None,
    ground_latents: Optional[torch.Tensor] = None,
):
    _, ground_latent_count, target_latent_count, _ = compute_segment_latent_counts(pipeline, args)
    src_latents = src_latents.to(device=device, dtype=weight_dtype)
    batch_size, latent_channels, _, latent_h, latent_w = src_latents.shape
    source_keep_count = source_condition_count(args, src_latents.shape[2])
    if source_keep_count < src_latents.shape[2]:
        source_tail_noise = torch.randn(
            (batch_size, latent_channels, src_latents.shape[2] - source_keep_count, latent_h, latent_w),
            generator=generator,
            device=device,
            dtype=weight_dtype,
        )
        src_latents = torch.cat([src_latents[:, :, :source_keep_count], source_tail_noise], dim=2)
    if ground_latent_count > 0:
        ground_block = torch.randn(
            (batch_size, latent_channels, ground_latent_count, latent_h, latent_w),
            generator=generator,
            device=device,
            dtype=weight_dtype,
        )
    else:
        ground_block = None
    if target_anchor_latents is not None:
        anchor_latent = target_anchor_latents.to(device=device, dtype=weight_dtype)
        if anchor_latent.dim() == 4:
            anchor_latent = anchor_latent.unsqueeze(0)
        if anchor_latent.dim() != 5:
            raise ValueError(f"Expected target_anchor_latents rank 4 or 5, got {anchor_latent.dim()}")
        anchor_latent = anchor_latent[:, :, :1]
    else:
        anchor_latent = pipeline.vae.encode(other_first_frame.to(device=device, dtype=weight_dtype))[0].mode()
    target_noise_count = max(target_latent_count - anchor_latent.shape[2], 0)
    if target_noise_count > 0:
        target_noise = torch.randn(
            (batch_size, latent_channels, target_noise_count, latent_h, latent_w),
            generator=generator,
            device=device,
            dtype=weight_dtype,
        )
        target_latents = torch.cat([anchor_latent, target_noise], dim=2)
    else:
        target_latents = anchor_latent[:, :, :target_latent_count]
    if ground_block is not None:
        return torch.cat([src_latents, ground_block, target_latents], dim=2)
    else:
        return torch.cat([src_latents, target_latents], dim=2)


def align_handtrack_source_latents(
    pipeline,
    source_video: torch.Tensor,
    keypoints: np.ndarray,
    *,
    source_frames: int,
    confidence_threshold: float,
    keypoint_copy_radius: int,
    source_h: int,
    source_w: int,
    align_h: int,
    align_w: int,
    final_h: int,
    final_w: int,
    device,
    ) -> Tuple[torch.Tensor, int, int]:
    src_latents = pipeline.vae.encode(source_video.to(device=device, dtype=weight_dtype))[0].mode().clone()
    return copy_keypoints_into_single_latent_batch(
        src_latents,
        keypoints,
        source_frames=source_frames,
        confidence_threshold=confidence_threshold,
        keypoint_copy_radius=keypoint_copy_radius,
        source_h=source_h,
        source_w=source_w,
        align_h=align_h,
        align_w=align_w,
        final_h=final_h,
        final_w=final_w,
    )


def encode_source_video_latents(
    pipeline,
    source_video: torch.Tensor,
    *,
    device,
) -> torch.Tensor:
    return pipeline.vae.encode(source_video.to(device=device, dtype=weight_dtype))[0].mode()


def output_paths(output_dir: str, sample_id: str):
    sample_dir = os.path.join(output_dir, sample_id)
    return {
        "dir": sample_dir,
        "edit": os.path.join(sample_dir, "edit.mp4"),
        "debug": os.path.join(sample_dir, "debug.mp4"),
        "info": os.path.join(sample_dir, "info.json"),
    }


def scratch_assets_dir(output_dir: str, sample_id: str) -> str:
    return os.path.join(output_dir, sample_id, "scratch_assets")


def is_complete(paths) -> bool:
    return all(os.path.exists(paths[key]) for key in ("edit", "debug", "info"))


def init_progress_counter(progress_path: str):
    tmp_path = progress_path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        f.write("0\n")
    os.replace(tmp_path, progress_path)


def read_progress_counter(progress_path: str) -> int:
    try:
        with open(progress_path, "r", encoding="utf-8") as f:
            text = f.read().strip()
    except FileNotFoundError:
        return 0
    return int(text) if text else 0


def increment_progress_counter(progress_path: str, lock_path: str) -> int:
    os.makedirs(os.path.dirname(progress_path), exist_ok=True)
    with open(lock_path, "a", encoding="utf-8") as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX)
        try:
            current = read_progress_counter(progress_path)
            next_value = current + 1
            tmp_path = progress_path + ".tmp"
            with open(tmp_path, "w", encoding="utf-8") as f:
                f.write(f"{next_value}\n")
            os.replace(tmp_path, progress_path)
            return next_value
        finally:
            fcntl.flock(lock_file, fcntl.LOCK_UN)


def save_info(paths, info: Dict[str, Any]):
    os.makedirs(paths["dir"], exist_ok=True)
    with open(paths["info"], "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)


def build_attention_qk_config(paths, sample_id: str, args) -> Optional[Dict[str, Any]]:
    if not args.dump_attention_qk:
        return None
    return {
        "enabled": True,
        "sample_id": sample_id,
        "steps": list(args.attention_steps),
        "layers": list(args.attention_layers),
        "output_dir": os.path.join(paths["dir"], args.attention_output_subdir),
    }


def cache_manifest_entries(args) -> List[Tuple[int, Dict[str, Any]]]:
    with open(args.cached_data_meta, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    if not isinstance(manifest, list):
        raise ValueError(f"Expected list manifest at {args.cached_data_meta}")
    selected = parse_indices_arg(args.indices)
    if selected is not None:
        indices = selected
    else:
        start = max(int(args.offset), 0)
        stop = len(manifest) if args.limit is None else min(len(manifest), start + max(int(args.limit), 0))
        indices = list(range(start, stop))
    return [(idx, manifest[idx]) for idx in indices]


def hybrid_manifest_entries(args) -> List[Tuple[int, Dict[str, Any]]]:
    if not args.hybrid_manifest or not os.path.isfile(args.hybrid_manifest):
        raise ValueError(f"Hybrid mode requires a valid --hybrid_manifest, got: {args.hybrid_manifest}")
    rows: List[Dict[str, Any]] = []
    with open(args.hybrid_manifest, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError("Expected each hybrid manifest row to be a JSON object.")
            rows.append(row)
    selected = parse_indices_arg(args.indices)
    if selected is not None:
        indices = selected
    else:
        start = max(int(args.offset), 0)
        stop = len(rows) if args.limit is None else min(len(rows), start + max(int(args.limit), 0))
        indices = list(range(start, stop))
    return [(idx, rows[idx]) for idx in indices]


def resolve_cache_file(entry: Dict[str, Any], cached_data_dir: str):
    cache_path = entry.get("cache_path")
    if not cache_path and "index" in entry:
        cache_path = os.path.join("cache", f"{int(entry['index']):06d}.pt")
    if not cache_path:
        raise ValueError(f"Cache manifest entry is missing cache_path: {entry}")
    if not os.path.isabs(cache_path):
        cache_path = os.path.join(cached_data_dir, cache_path)
    return cache_path


def required_entry_path(entry: Dict[str, Any], key: str) -> str:
    value = entry.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Manifest entry is missing required path field '{key}': {entry}")
    return value


def to_cpu_serializable_shape(tensor: Optional[torch.Tensor]):
    return list(tensor.shape) if torch.is_tensor(tensor) else None


def load_source_latents_from_payload(payload: Dict[str, Any]) -> torch.Tensor:
    src_latents = payload.get("src_latents")
    if not torch.is_tensor(src_latents):
        raise ValueError("Cache payload is missing src_latents.")
    if src_latents.dim() == 4:
        src_latents = src_latents.unsqueeze(0)
    if src_latents.dim() != 5:
        raise ValueError(f"Expected src_latents rank 4 or 5, got {src_latents.dim()}")
    return src_latents


def load_target_anchor_latents_from_payload(payload: Dict[str, Any]) -> torch.Tensor:
    tgt_latents = payload.get("tgt_latents")
    if not torch.is_tensor(tgt_latents):
        raise ValueError("Cache payload is missing tgt_latents for target first-frame anchoring.")
    if tgt_latents.dim() == 4:
        tgt_latents = tgt_latents.unsqueeze(0)
    if tgt_latents.dim() != 5:
        raise ValueError(f"Expected tgt_latents rank 4 or 5, got {tgt_latents.dim()}")
    if tgt_latents.shape[2] < 1:
        raise ValueError("Cache payload tgt_latents has no temporal frames.")
    return tgt_latents[:, :, :1]


def load_ground_latents_from_payload(payload: Dict[str, Any]) -> torch.Tensor:
    ground_latents = payload.get("ground_latents")
    if not torch.is_tensor(ground_latents):
        raise ValueError("Cache payload is missing ground_latents.")
    if ground_latents.dim() == 4:
        ground_latents = ground_latents.unsqueeze(0)
    if ground_latents.dim() != 5:
        raise ValueError(f"Expected ground_latents rank 4 or 5, got {ground_latents.dim()}")
    return ground_latents


def run_sample(
    pipeline,
    args,
    rank: int,
    sample_id: str,
    source_video: torch.Tensor,
    other_first_frame: torch.Tensor,
    prompt: Optional[str],
    prompt_embeds,
    latents: Optional[torch.Tensor],
    generator,
    info: Dict[str, Any],
):
    paths = output_paths(args.output_dir, sample_id)
    attention_manifest_path = os.path.join(paths["dir"], args.attention_output_subdir, "manifest.json")
    attention_complete = (not args.dump_attention_qk) or os.path.exists(attention_manifest_path)
    if not args.overwrite and is_complete(paths) and attention_complete:
        rank_print(rank, f"skip existing sample {sample_id}: {paths['dir']}")
        return False

    os.makedirs(paths["dir"], exist_ok=True)
    attention_qk_config = build_attention_qk_config(paths, sample_id, args)
    rank_print(rank, f"start inference for {sample_id}")
    with torch.no_grad():
        sample = pipeline(
            video=source_video,
            other_first_frame=other_first_frame,
            prompt=prompt,
            prompt_embeds=prompt_embeds,
            num_frames=args.num_frames,
            source_frames=args.source_frames,
            reasoning_frames=args.reasoning_frames,
            negative_prompt=negative_prompt,
            height=args.height,
            width=args.width,
            generator=generator,
            guidance_scale=args.guidance_scale,
            num_inference_steps=args.num_inference_steps,
            shift=args.shift,
            latents=latents,
            repeat_rope=args.repeat_rope,
            rope_segment_gap=args.rope_segment_gap,
            future_prediction_mode=args.future_prediction_mode,
            source_condition_latents=args.source_condition_latents,
            use_motion_transfer_temporal_positions=args.use_motion_transfer_temporal_positions,
            motion_transfer_temporal_index_mode=args.motion_transfer_temporal_index_mode,
            include_source_in_cot_output=args.include_source_in_cot_output,
            triplet_attention_mode=args.triplet_attention_mode,
            no_flow_reasoning=args.no_flow_reasoning,
            cot=True,
            attention_qk_config=attention_qk_config,
        )
    full_video = sample.videos
    target_frames = max(args.num_frames - args.source_frames - args.reasoning_frames, 1)
    edit_video = full_video[:, :, -target_frames:, :, :]
    save_results(edit_video, paths["edit"], fps)
    save_debug_video(source_video, full_video, paths["debug"], fps)
    info["source_latent_shape"] = to_cpu_serializable_shape(sample.source_latents)
    info["ground_latent_shape"] = to_cpu_serializable_shape(sample.ground_latents)
    info["target_latent_shape"] = to_cpu_serializable_shape(sample.target_latents)
    if "attention_qk" in info:
        info["attention_qk"].update(
            {
                "output_dir": sample.attention_qk_dir,
                "manifest_path": sample.attention_qk_manifest,
                "snapshot_count": int(sample.attention_qk_snapshot_count or 0),
            }
        )
    save_info(paths, info)
    rank_print(rank, f"finished inference for {sample_id}")
    return True


def main():
    args = parse_args()
    args.attention_steps = parse_csv_ints(args.attention_steps, "attention_steps")
    args.attention_layers = parse_csv_ints(args.attention_layers, "attention_layers")
    if not args.attention_output_subdir or not args.attention_output_subdir.strip():
        raise ValueError("attention_output_subdir must be a non-empty path component.")
    if args.dump_attention_qk and args.mode != "cache":
        raise ValueError("Attention Q/K dumping currently supports cache mode only.")
    rank, world_size, local_rank = init_distributed()
    device = torch.device(f"cuda:{local_rank}")
    os.makedirs(args.output_dir, exist_ok=True)
    pipeline = None
    generator = torch.Generator(device=device).manual_seed(args.seed + rank)

    work_items: List[Dict[str, Any]] = []
    if args.mode == "cache":
        for manifest_index, entry in cache_manifest_entries(args):
            work_items.append({"manifest_index": manifest_index, "entry": entry})
    elif args.mode == "hybrid":
        for manifest_index, entry in hybrid_manifest_entries(args):
            work_items.append({"manifest_index": manifest_index, "entry": entry})
    else:
        work_items.append({"manifest_index": 0, "entry": load_json_entry(args.manifest_entry_json)})
    if args.dump_attention_qk and len(work_items) != 1:
        raise ValueError("Attention Q/K dumping currently supports exactly one cache sample per invocation.")

    total_items = len(work_items)
    shard_items = work_items[rank::world_size]
    use_global_progress = args.mode == "cache" and world_size > 1
    progress_counter_path = os.path.join(args.output_dir, ".sample_progress")
    progress_counter_lock_path = progress_counter_path + ".lock"
    global_progress_bar = None
    global_progress_seen = 0
    if use_global_progress and rank == 0:
        init_progress_counter(progress_counter_path)
    if use_global_progress and dist.is_available() and dist.is_initialized():
        dist.barrier()
    if use_global_progress and rank == 0:
        global_progress_bar = tqdm(
            total=total_items,
            desc=f"infer[{args.mode}]",
            unit="sample",
            dynamic_ncols=True,
            position=0,
        )
    rank_print(rank, f"processing {len(shard_items)} shard items out of {total_items} total")
    progress_bar = tqdm(
        total=len(shard_items),
        desc=f"infer[{args.mode}][gpu{rank}]",
        unit="sample",
        dynamic_ncols=True,
        position=rank,
        disable=use_global_progress,
    )

    loop_completed = False
    try:
        for shard_offset, item in enumerate(shard_items):
            entry = item["entry"]
            manifest_index = item["manifest_index"]
            default_sample_id = "scratch_000000" if args.mode == "scratch" else f"{args.mode}_{manifest_index:06d}"
            sample_id = args.sample_id or entry.get("sample_id") or default_sample_id
            info: Dict[str, Any] = {
                "mode": args.mode,
                "sample_id": sample_id,
                "manifest_index": manifest_index,
                "generation_args": {
                    "num_frames": args.num_frames,
                    "source_frames": args.source_frames,
                    "reasoning_frames": args.reasoning_frames,
                    "height": args.height,
                    "width": args.width,
                    "num_inference_steps": args.num_inference_steps,
                    "shift": args.shift,
                    "repeat_rope": bool(args.repeat_rope),
                    "rope_segment_gap": int(args.rope_segment_gap),
                    "future_prediction_mode": bool(args.future_prediction_mode),
                    "source_condition_latents": int(args.source_condition_latents),
                    "use_motion_transfer_temporal_positions": bool(args.use_motion_transfer_temporal_positions),
                    "motion_transfer_temporal_index_mode": args.motion_transfer_temporal_index_mode,
                    "triplet_attention_mode": args.triplet_attention_mode,
                    "no_flow_reasoning": bool(args.no_flow_reasoning),
                    "include_source_in_cot_output": bool(args.include_source_in_cot_output),
                },
                "attention_qk": {
                    "enabled": bool(args.dump_attention_qk),
                    "steps": list(args.attention_steps),
                    "layers": list(args.attention_layers),
                    "output_subdir": args.attention_output_subdir,
                    "cfg_branch": "conditional",
                },
            }

            if args.mode == "video":
                if pipeline is None:
                    pipeline = build_pipeline(args, device, rank)
                video_path = args.video_path or entry.get("original_video") or entry.get("source_video_path")
                target_image_path = args.target_image_path or entry.get(args.target_anchor_source_key) or entry.get("edited_image")
                text = args.prompt or entry.get(args.text_key) or entry.get("prompt") or entry.get("edit_instruction")
                source_video, raw_h, raw_w = load_video_frames(video_path, args.source_frames, args.height, args.width)
                other_first_frame = load_first_frame_image(target_image_path, args.height, args.width)
                src_latents = encode_source_video_latents(
                    pipeline,
                    source_video,
                    device=device,
                )
                latents = build_cache_mode_latents(
                    pipeline,
                    src_latents,
                    other_first_frame,
                    args,
                    device,
                    generator,
                )
                prompt = build_prompt(text, template=PROMPT_TEMPLATE_CACHE_TRACKING_FINAL)
                prompt_embeds = None
                info.update(
                    {
                        "prompt_text": prompt,
                        "prompt_template_version": "cache_tracking_final",
                        "source_latent_recipe": "raw_source_video_latents+random_ground+anchored_target_first+random_target_tail",
                        "source_video_path": os.path.abspath(video_path),
                        "source_video_raw_size": [int(raw_h), int(raw_w)],
                        "target_anchor_source": target_image_path,
                        "handtrack_copy_stats": None,
                    }
                )
                run_sample(
                    pipeline,
                    args,
                    rank,
                    sample_id,
                    source_video,
                    other_first_frame,
                    prompt,
                    prompt_embeds,
                    latents,
                    generator,
                    info,
                )
            elif args.mode == "image_keypoints":
                if pipeline is None:
                    pipeline = build_pipeline(args, device, rank)
                source_image_path = args.source_image_path or entry.get("original_image")
                target_image_path = args.target_image_path or entry.get("edited_image") or source_image_path
                text = args.prompt or entry.get(args.text_key) or entry.get("prompt") or entry.get("edit_instruction")
                source_video, raw_h, raw_w = repeat_source_image(source_image_path, args.source_frames, args.height, args.width)
                other_first_frame = load_first_frame_image(target_image_path, args.height, args.width)
                keypoints, keypoint_source, keypoint_meta = resolve_keypoints_from_sources(
                    entry=entry,
                    source_frames=args.source_frames,
                    max_hands=args.max_keypoint_hands,
                    hand_recon_key=args.hand_recon_key,
                    keypoints_path=args.keypoints_path,
                    hand_recon_json=args.hand_recon_json,
                )
                if keypoints is None:
                    keypoints, keypoint_source = load_explicit_keypoints(args.keypoints_path, args.source_frames, args.max_keypoint_hands)
                    keypoint_meta["priority"] = "explicit_keypoints_path"
                if keypoints is None or not has_valid_keypoints(keypoints, args.keypoint_conf_threshold):
                    raise ValueError("image_keypoints mode requires explicit valid keypoints.")
                src_latents, valid_count, write_count = align_handtrack_source_latents(
                    pipeline,
                    source_video,
                    keypoints,
                    source_frames=args.source_frames,
                    confidence_threshold=args.keypoint_conf_threshold,
                    keypoint_copy_radius=args.keypoint_copy_radius,
                    source_h=raw_h,
                    source_w=raw_w,
                    align_h=args.height,
                    align_w=args.width,
                    final_h=args.height,
                    final_w=args.width,
                    device=device,
                )
                latents = build_cache_mode_latents(
                    pipeline,
                    src_latents,
                    other_first_frame,
                    args,
                    device,
                    generator,
                )
                prompt = build_prompt(text)
                info.update(
                    {
                        "prompt_text": prompt,
                        "source_latent_recipe": "replicated_source_image+handtrack_copy+random_ground+anchored_target_first+random_target_tail",
                        "keypoint_source": keypoint_source,
                        "target_anchor_source": target_image_path,
                        "handtrack_copy_stats": {
                            "num_valid_keypoints": int(valid_count),
                            "num_keypoint_latent_writes": int(write_count),
                            "keypoint_copy_radius": int(args.keypoint_copy_radius),
                            "keypoint_meta": keypoint_meta,
                        },
                    }
                )
                run_sample(
                    pipeline,
                    args,
                    rank,
                    sample_id,
                    source_video,
                    other_first_frame,
                    prompt,
                    None,
                    latents,
                    generator,
                    info,
                )
            elif args.mode == "scratch":
                video_path = args.video_path or entry.get("original_video") or entry.get("source_video_path")
                text = args.prompt or entry.get(args.text_key) or entry.get("prompt") or entry.get("edit_instruction")
                if not video_path or not os.path.isfile(video_path):
                    raise ValueError(f"Scratch mode requires a valid source video, got: {video_path}")
                assets_dir = scratch_assets_dir(args.output_dir, sample_id)
                scratch_sample = sample_scratch_video(
                    video_path,
                    source_frames=args.source_frames,
                    height=args.height,
                    width=args.width,
                    scratch_assets_dir=assets_dir,
                    overwrite=args.overwrite,
                )
                scratch_summary = run_scratch_hamer(
                    raw_frame_paths=scratch_sample["raw_frame_paths"],
                    scratch_assets_dir=assets_dir,
                    dynhamr_root=args.scratch_hamer_root,
                    yolo_model=args.scratch_hamer_yolo_model,
                    batch_size=args.scratch_hamer_batch_size,
                    num_workers=args.scratch_hamer_num_workers,
                    rescale_factor=args.scratch_hamer_rescale_factor,
                    save_vertices=args.scratch_hamer_save_vertices,
                    summary_metadata={
                        "source_video": os.path.abspath(video_path),
                        "sampled_frame_count": int(scratch_sample["sampled_frame_count"]),
                        "sampled_frame_indices": scratch_sample["sampled_frame_indices"],
                        "raw_source_size": [
                            int(scratch_sample["raw_source_height"]),
                            int(scratch_sample["raw_source_width"]),
                        ],
                        "processed_size": [
                            int(scratch_sample["processed_height"]),
                            int(scratch_sample["processed_width"]),
                        ],
                        "sampled_frames_raw_dir": os.path.join(assets_dir, "sampled_frames_raw"),
                        "sampled_frames_processed_dir": os.path.join(assets_dir, "sampled_frames_processed"),
                        "sampling_json": os.path.join(assets_dir, "sampling.json"),
                    },
                )
                keypoints, keypoint_source = load_explicit_keypoints(
                    scratch_summary["hamer_npz"],
                    args.source_frames,
                    args.max_keypoint_hands,
                )
                keypoint_meta = {
                    "priority": "scratch_hamer_npz",
                    "summary_json": scratch_summary.get("summary_json", ""),
                    "dynhamr_root": scratch_summary.get("dynhamr_root", ""),
                }
                if keypoints is None or not has_valid_keypoints(keypoints, args.keypoint_conf_threshold):
                    raise ValueError("Scratch mode requires valid handtrack keypoints from generated HaMeR artifacts.")
                if pipeline is None:
                    pipeline = build_pipeline(args, device, rank)
                src_latents, valid_count, write_count = align_handtrack_source_latents(
                    pipeline,
                    scratch_sample["source_video"],
                    keypoints,
                    source_frames=args.source_frames,
                    confidence_threshold=args.keypoint_conf_threshold,
                    keypoint_copy_radius=args.keypoint_copy_radius,
                    source_h=int(scratch_sample["raw_source_height"]),
                    source_w=int(scratch_sample["raw_source_width"]),
                    align_h=args.height,
                    align_w=args.width,
                    final_h=args.height,
                    final_w=args.width,
                    device=device,
                )
                latents = build_cache_mode_latents(
                    pipeline,
                    src_latents,
                    scratch_sample["other_first_frame"],
                    args,
                    device,
                    generator,
                )
                prompt = build_prompt(text, template=PROMPT_TEMPLATE_CACHE_TRACKING_FINAL)
                info.update(
                    {
                        "prompt_text": prompt,
                        "prompt_template_version": "cache_tracking_final",
                        "source_latent_recipe": "source_first_frame_repeat+scratch_hamer_handtrack_copy+random_ground+anchored_target_first+random_target_tail",
                        "scratch_source_video": os.path.abspath(video_path),
                        "scratch_assets_dir": assets_dir,
                        "keypoint_source": keypoint_source,
                        "keypoint_shape_source": scratch_sample["raw_frame_paths"][0],
                        "target_anchor_source": scratch_sample["processed_frame_paths"][0],
                        "sampled_frame_count": int(scratch_sample["sampled_frame_count"]),
                        "sampled_frame_indices": scratch_sample["sampled_frame_indices"],
                        "raw_source_size": [
                            int(scratch_sample["raw_source_height"]),
                            int(scratch_sample["raw_source_width"]),
                        ],
                        "processed_size": [
                            int(scratch_sample["processed_height"]),
                            int(scratch_sample["processed_width"]),
                        ],
                        "handtrack_copy_stats": {
                            "num_valid_keypoints": int(valid_count),
                            "num_keypoint_latent_writes": int(write_count),
                            "keypoint_copy_radius": int(args.keypoint_copy_radius),
                            "keypoint_meta": keypoint_meta,
                        },
                        "scratch_hamer": {
                            "summary_json": scratch_summary.get("summary_json", ""),
                            "hamer_npz": scratch_summary.get("hamer_npz", ""),
                            "frame_count": int(scratch_summary.get("frame_count", 0) or 0),
                            "num_detections": int(scratch_summary.get("num_detections", 0) or 0),
                            "frames_with_any_hand": int(scratch_summary.get("frames_with_any_hand", 0) or 0),
                            "frames_with_both_hands": int(scratch_summary.get("frames_with_both_hands", 0) or 0),
                            "left_hand_frames": int(scratch_summary.get("left_hand_frames", 0) or 0),
                            "right_hand_frames": int(scratch_summary.get("right_hand_frames", 0) or 0),
                        },
                    }
                )
                run_sample(
                    pipeline,
                    args,
                    rank,
                    sample_id,
                    scratch_sample["source_video"],
                    scratch_sample["other_first_frame"],
                    prompt,
                    None,
                    latents,
                    generator,
                    info,
                )
            elif args.mode == "hybrid":
                if pipeline is None:
                    pipeline = build_pipeline(args, device, rank)
                hybrid_mode = entry.get("mode")
                cache_path = required_entry_path(entry, "cache_path")
                payload = torch.load(cache_path, map_location="cpu")
                if hybrid_mode == "browse_source_cache_target_prompt":
                    browse_video_path = required_entry_path(entry, "browse_video_path")
                    source_video, raw_h, raw_w = load_video_frames(
                        browse_video_path,
                        args.source_frames,
                        args.height,
                        args.width,
                    )
                    src_latents = encode_source_video_latents(
                        pipeline,
                        source_video,
                        device=device,
                    )
                    target_anchor_latents = load_target_anchor_latents_from_payload(payload)
                    other_first_frame = torch.zeros((1, 3, 1, args.height, args.width), dtype=torch.float32)
                    latents = build_cache_mode_latents(
                        pipeline,
                        src_latents,
                        other_first_frame,
                        args,
                        device,
                        generator,
                        target_anchor_latents=target_anchor_latents,
                    )
                    prompt_embeds = prompt_embeds_from_cache(payload, pipeline.tokenizer, pipeline.text_encoder, device)
                    info.update(
                        {
                            "mode": "hybrid",
                            "hybrid_mode": hybrid_mode,
                            "prompt_text": payload.get("text", ""),
                            "prompt_source": "cache_prompt_embeds",
                            "source_latent_recipe": "browse_source_video_latents+random_ground+cache_target_first_latent+random_target_tail",
                            "source_video_path": os.path.abspath(browse_video_path),
                            "source_video_raw_size": [int(raw_h), int(raw_w)],
                            "target_anchor_source": "cache_tgt_latents_first",
                            "cache_path": cache_path,
                            "cache_manifest_index": entry.get("cache_manifest_index"),
                            "pair_index": entry.get("pair_index"),
                            "browse_meta_path": entry.get("browse_meta_path", ""),
                        }
                    )
                    run_sample(
                        pipeline,
                        args,
                        rank,
                        sample_id,
                        source_video,
                        other_first_frame,
                        None,
                        prompt_embeds,
                        latents,
                        generator,
                        info,
                    )
                elif hybrid_mode == "cache_source_browse_target_prompt":
                    cache_source_video_path = required_entry_path(entry, "cache_source_video_path")
                    browse_video_path = required_entry_path(entry, "browse_video_path")
                    browse_prompt = entry.get("browse_prompt")
                    if not isinstance(browse_prompt, str) or not browse_prompt.strip():
                        raise ValueError(f"Hybrid cache->browse sample requires browse_prompt, got: {browse_prompt}")
                    source_video, raw_h, raw_w = load_video_frames(
                        cache_source_video_path,
                        args.source_frames,
                        args.height,
                        args.width,
                    )
                    other_first_frame, _, _ = load_first_frame_from_video(
                        browse_video_path,
                        args.height,
                        args.width,
                    )
                    src_latents = load_source_latents_from_payload(payload)
                    latents = build_cache_mode_latents(
                        pipeline,
                        src_latents,
                        other_first_frame,
                        args,
                        device,
                        generator,
                    )
                    prompt = build_prompt(browse_prompt, template=PROMPT_TEMPLATE_CACHE_TRACKING_FINAL)
                    info.update(
                        {
                            "mode": "hybrid",
                            "hybrid_mode": hybrid_mode,
                            "prompt_text": prompt,
                            "prompt_source": "browse_prompt_t5",
                            "source_latent_recipe": "cache_src_latents+random_ground+browse_target_first_frame+random_target_tail",
                            "source_video_path": os.path.abspath(cache_source_video_path),
                            "source_video_raw_size": [int(raw_h), int(raw_w)],
                            "target_anchor_source": browse_video_path + "#frame0",
                            "cache_path": cache_path,
                            "cache_manifest_index": entry.get("cache_manifest_index"),
                            "pair_index": entry.get("pair_index"),
                            "browse_meta_path": entry.get("browse_meta_path", ""),
                            "cached_prompt_embeds": bool(
                                torch.is_tensor(payload.get("prompt_embeds")) and payload.get("prompt_seq_len") is not None
                            ),
                        }
                    )
                    run_sample(
                        pipeline,
                        args,
                        rank,
                        sample_id,
                        source_video,
                        other_first_frame,
                        prompt,
                        None,
                        latents,
                        generator,
                        info,
                    )
                else:
                    raise ValueError(f"Unsupported hybrid manifest mode: {hybrid_mode}")
            else:
                if pipeline is None:
                    pipeline = build_pipeline(args, device, rank)
                cache_path = resolve_cache_file(entry, args.cached_data_dir)
                payload = torch.load(cache_path, map_location="cpu")
                src_latents = load_source_latents_from_payload(payload)
                target_anchor_latents = load_target_anchor_latents_from_payload(payload)
                source_latent_count = src_latents.shape[2]
                _, ground_latent_count, _, _ = compute_segment_latent_counts(pipeline, args)
                target_anchor_latent_count = target_anchor_latents.shape[2]
                source_video = torch.zeros((1, 3, args.source_frames, args.height, args.width), dtype=torch.float32)
                other_first_frame = torch.zeros((1, 3, 1, args.height, args.width), dtype=torch.float32)
                latents = build_cache_mode_latents(
                    pipeline,
                    src_latents,
                    other_first_frame,
                    args,
                    device,
                    generator,
                    target_anchor_latents=target_anchor_latents,
                )
                prompt_embeds = prompt_embeds_from_cache(payload, pipeline.tokenizer, pipeline.text_encoder, device)
                prompt_text = payload.get("text", "")
                info.update(
                    {
                        "prompt_text": prompt_text,
                        "source_latent_recipe": "cached_src_latents+random_ground+cached_target_first_latent+random_target_tail",
                        "cache_path": cache_path,
                        "keypoint_source": payload.get("keypoint_source", ""),
                        "target_anchor_source": "cached_tgt_latents_first",
                        "ground_latent_source": "random_reasoning_latents",
                        "cached_prompt_embeds": bool(torch.is_tensor(payload.get("prompt_embeds")) and payload.get("prompt_seq_len") is not None),
                        "cached_source_latent_frames": int(source_latent_count),
                        "cached_ground_latent_frames": int(ground_latent_count),
                        "cached_target_anchor_latent_frames": int(target_anchor_latent_count),
                        "handtrack_copy_stats": {
                            "num_valid_keypoints": int(payload.get("num_valid_keypoints", 0) or 0),
                            "num_keypoint_latent_writes": int(payload.get("num_keypoint_latent_writes", 0) or 0),
                            "keypoint_copy_radius": int(payload.get("keypoint_copy_radius", args.keypoint_copy_radius) or args.keypoint_copy_radius),
                        },
                    }
                )
                run_sample(
                    pipeline,
                    args,
                    rank,
                    sample_id,
                    source_video,
                    other_first_frame,
                    None,
                    prompt_embeds,
                    latents,
                    generator,
                    info,
                )
            progress_bar.update(1)
            if use_global_progress:
                current_progress = increment_progress_counter(progress_counter_path, progress_counter_lock_path)
                if rank == 0 and global_progress_bar is not None and current_progress > global_progress_seen:
                    global_progress_bar.update(current_progress - global_progress_seen)
                    global_progress_seen = current_progress
        loop_completed = True
    finally:
        progress_bar.close()
        if use_global_progress and rank == 0 and global_progress_bar is not None:
            try:
                if loop_completed:
                    while global_progress_seen < total_items:
                        current_progress = read_progress_counter(progress_counter_path)
                        if current_progress > global_progress_seen:
                            global_progress_bar.update(current_progress - global_progress_seen)
                            global_progress_seen = current_progress
                        if global_progress_seen < total_items:
                            time.sleep(1.0)
            finally:
                global_progress_bar.close()

    try:
        if pipeline is not None and args.videocof_path:
            pipeline = unmerge_lora(pipeline, args.videocof_path, 1.0, device=device)
        if pipeline is not None and args.lora_path and os.path.exists(args.lora_path):
            pipeline = unmerge_lora(pipeline, args.lora_path, 1.0, device=device)
        if pipeline is not None and args.enable_acceleration_lora:
            acc_lora_path = args.acceleration_lora_path or os.path.join(
                args.model_name, "Wan2.1_Text_to_Video_14B_FusionX_LoRA.safetensors"
            )
            if os.path.exists(acc_lora_path):
                pipeline = unmerge_lora(pipeline, acc_lora_path, multiplier=1.0, device=device)
    except NotImplementedError as exc:
        if "meta tensor" not in str(exc):
            raise
        rank_print(rank, f"skip LoRA cleanup due to meta tensor offload state: {exc}")

    if dist.is_available() and dist.is_initialized():
        dist.barrier(device_ids=[local_rank])
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
