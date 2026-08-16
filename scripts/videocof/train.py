#!/usr/bin/env python

import argparse
import gc
import inspect
import json
import math
import os
import shutil
import sys
import time
from contextlib import nullcontext

import accelerate
import torch
import torch.nn.functional as F
from accelerate import Accelerator, DistributedType
from accelerate.logging import get_logger
from accelerate.state import AcceleratorState
from accelerate.utils import ProjectConfiguration, set_seed
from omegaconf import OmegaConf
from packaging import version
from safetensors.torch import load_file, save_file
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm
from transformers.utils import ContextManagers

current_file_path = os.path.abspath(__file__)
project_roots = [
    os.path.dirname(current_file_path),
    os.path.dirname(os.path.dirname(current_file_path)),
    os.path.dirname(os.path.dirname(os.path.dirname(current_file_path))),
]
for project_root in project_roots:
    if project_root not in sys.path:
        sys.path.insert(0, project_root)

from videox_fun.utils.triplet_ablation import (
    TEMPORAL_INDEX_MODE_SHARED_SOURCE_GROUND,
    TEMPORAL_INDEX_MODES,
    TRIPLET_ATTENTION_MODE_SOURCE_SELF_ONLY,
    TRIPLET_ATTENTION_MODES,
    build_motion_transfer_temporal_indices as build_triplet_temporal_indices,
)

logger = get_logger(__name__, log_level="INFO")
LORA_MODULE_NAME = "videocof_lora"
LORA_WEIGHTS_NAME = "pytorch_lora_weights.safetensors"
LORA_EMA_WEIGHTS_NAME = "pytorch_lora_weights_ema.safetensors"


def load_diffusers_training_symbols():
    local_diffusers_src = os.path.abspath(
        os.path.join(os.path.dirname(current_file_path), "..", "..", "..", "..", "GeoRemover", "diffusers", "src")
    )
    try:
        from diffusers import FlowMatchEulerDiscreteScheduler
        from diffusers.optimization import get_scheduler
        from diffusers.training_utils import compute_loss_weighting_for_sd3
        from diffusers.utils.torch_utils import is_compiled_module

        return FlowMatchEulerDiscreteScheduler, get_scheduler, compute_loss_weighting_for_sd3, is_compiled_module
    except ImportError as first_error:
        if os.path.isdir(local_diffusers_src) and local_diffusers_src not in sys.path:
            sys.path.insert(0, local_diffusers_src)
        for module_name in list(sys.modules):
            if module_name == "diffusers" or module_name.startswith("diffusers."):
                sys.modules.pop(module_name)
        try:
            from diffusers import FlowMatchEulerDiscreteScheduler
            from diffusers.optimization import get_scheduler
            from diffusers.training_utils import compute_loss_weighting_for_sd3
            from diffusers.utils.torch_utils import is_compiled_module

            return FlowMatchEulerDiscreteScheduler, get_scheduler, compute_loss_weighting_for_sd3, is_compiled_module
        except ImportError as second_error:
            raise RuntimeError(
                "VideoCoF training requires a diffusers build that provides "
                "`FlowMatchEulerDiscreteScheduler` and `compute_loss_weighting_for_sd3`. "
                "The installed environment is too old, and the local fallback diffusers checkout "
                "could not be imported cleanly."
            ) from second_error if second_error is not None else first_error


class VideoOnlyDataset(Dataset):
    def __init__(self, dataset):
        self.dataset = dataset
        metadata = getattr(dataset, "dataset", None)
        if metadata is None:
            raise ValueError("Expected dataset to expose a `.dataset` metadata list for validation.")
        if len(metadata) == 0:
            raise ValueError("No entries were found in the provided dataset metadata.")

        non_video_entries = []
        missing_key_entries = []
        missing_text_entries = []
        for idx, entry in enumerate(metadata):
            entry_type = entry.get("type", "video")
            if entry_type != "video":
                non_video_entries.append((idx, entry_type))
                continue

            required_keys = ["original_video", "edited_video"]
            missing_keys = [key for key in required_keys if not entry.get(key)]
            if not entry.get("grounded_video") and not entry.get("ground_video"):
                missing_keys.append("grounded_video|ground_video")
            if missing_keys:
                missing_key_entries.append((idx, missing_keys))

            instruction_text = None
            for key in ("text", "edit_instruction", "instruction"):
                value = entry.get(key)
                if isinstance(value, str) and value.strip():
                    instruction_text = value
                    break
            if instruction_text is None:
                missing_text_entries.append(idx)

        if non_video_entries:
            preview = ", ".join(f"idx={idx}:type={entry_type}" for idx, entry_type in non_video_entries[:5])
            raise ValueError(
                "VideoCoF v1 training only supports video entries. "
                f"Found non-video metadata entries: {preview}"
            )
        if missing_key_entries:
            preview = ", ".join(
                f"idx={idx}:missing={','.join(keys)}" for idx, keys in missing_key_entries[:5]
            )
            raise ValueError(
                "Training metadata is missing required video triplet keys. "
                f"Examples: {preview}"
            )
        if missing_text_entries:
            preview = ", ".join(f"idx={idx}" for idx in missing_text_entries[:5])
            raise ValueError(
                "Training metadata is missing a usable instruction text field. "
                f"Expected one of `text`, `edit_instruction`, or `instruction`. Examples: {preview}"
            )

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        return self.dataset[index]


class CachedVideoLatentDataset(Dataset):
    def __init__(self, manifest_path, data_root=None):
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)
        if not isinstance(manifest, list) or not manifest:
            raise ValueError("Cached data manifest must be a non-empty list.")
        self.data_root = data_root
        self.manifest = manifest

    def __len__(self):
        return len(self.manifest)

    def __getitem__(self, index):
        entry = self.manifest[index]
        cache_path = entry["cache_path"]
        if self.data_root is not None and not os.path.isabs(cache_path):
            cache_path = os.path.join(self.data_root, cache_path)
        payload = torch.load(cache_path, map_location="cpu")
        missing = [
            key
            for key in (
                "src_latents",
                "ground_latents",
                "tgt_latents",
                "full_latents",
                "prompt_embeds",
                "prompt_seq_len",
            )
            if key not in payload
        ]
        if missing:
            raise ValueError(
                f"Cached sample {cache_path} is incomplete, missing keys: {missing}. "
                "If you ran preprocessing with --cache_mode=vae_only, run the prompt pass with "
                "--cache_mode=prompt_only before cached training."
            )
        sample = {
            "src_latents": payload["src_latents"],
            "ground_latents": payload["ground_latents"],
            "tgt_latents": payload["tgt_latents"],
            "full_latents": payload["full_latents"],
            "prompt_embeds": payload["prompt_embeds"],
            "prompt_seq_len": int(payload["prompt_seq_len"]),
            "text": payload["text"],
            "data_type": "video",
            "idx": index,
        }
        return sample


class LoRAEMA:
    def __init__(self, module, decay):
        if not (0.0 < decay < 1.0):
            raise ValueError(f"--ema_decay must be in (0, 1), got {decay}")
        self.decay = float(decay)
        self.shadow_params = {}
        self.copy_from(module)

    def copy_from(self, module):
        self.shadow_params = {
            name: param.detach().float().cpu().clone()
            for name, param in module.named_parameters()
        }

    def step(self, module):
        with torch.no_grad():
            for name, param in module.named_parameters():
                current = param.detach().float().cpu()
                self.shadow_params[name].mul_(self.decay).add_(current, alpha=1.0 - self.decay)

    def export_state_dict(self, module, weight_dtype):
        state_dict = {}
        for key, value in module.state_dict().items():
            if not isinstance(value, torch.Tensor):
                state_dict[key] = value
                continue
            tensor = self.shadow_params.get(key, value.detach().cpu()).detach().cpu()
            if tensor.is_floating_point():
                tensor = tensor.to(weight_dtype)
            else:
                tensor = tensor.clone()
            state_dict[key] = tensor
        return state_dict

    def load_state_dict(self, module, state_dict):
        module_param_names = {name for name, _ in module.named_parameters()}
        missing = [name for name in module_param_names if name not in state_dict]
        if missing:
            raise ValueError(f"EMA state dict is missing LoRA parameters: {missing}")
        self.shadow_params = {
            name: state_dict[name].detach().float().cpu().clone()
            for name in module_param_names
        }


def clone_module_state_dict(module):
    cloned_state = {}
    for key, value in module.state_dict().items():
        if isinstance(value, torch.Tensor):
            cloned_state[key] = value.detach().cpu().clone()
        else:
            cloned_state[key] = value
    return cloned_state


def load_module_state_dict(module, state_dict):
    module.load_state_dict(state_dict, strict=True)


def filter_kwargs(cls, kwargs):
    sig = inspect.signature(cls.__init__)
    valid_params = set(sig.parameters.keys()) - {"self", "cls"}
    return {key: value for key, value in kwargs.items() if key in valid_params}


def build_motion_transfer_temporal_indices(
    segment_frames,
    segment_latent_lengths,
    device,
    segment_gap=0,
    temporal_index_mode=TEMPORAL_INDEX_MODE_SHARED_SOURCE_GROUND,
):
    return build_triplet_temporal_indices(
        segment_frames,
        segment_latent_lengths,
        device=device,
        segment_gap=segment_gap,
        temporal_index_mode=temporal_index_mode,
    )


def get_wandb_run_summary(accelerator):
    for tracker in getattr(accelerator, "trackers", []):
        if getattr(tracker, "name", None) != "wandb":
            continue
        run = getattr(tracker, "tracker", None)
        if run is None:
            continue
        return {
            "id": getattr(run, "id", None),
            "name": getattr(run, "name", None),
            "mode": getattr(run, "mode", None),
            "url": getattr(run, "url", None),
        }
    return None


def parse_args():
    parser = argparse.ArgumentParser(description="VideoCoF full finetuning trainer")
    parser.add_argument("--config_path", type=str, required=True)
    parser.add_argument("--pretrained_model_name_or_path", type=str, required=True)
    parser.add_argument("--train_data_meta", type=str, default=None)
    parser.add_argument("--train_data_dir", type=str, default=None)
    parser.add_argument("--cached_data_meta", type=str, default=None)
    parser.add_argument("--cached_data_dir", type=str, default=None)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--transformer_path", type=str, default=None)
    parser.add_argument("--vae_path", type=str, default=None)
    parser.add_argument("--video_sample_size", type=int, default=512)
    parser.add_argument("--video_sample_stride", type=int, default=1)
    parser.add_argument("--source_frames", type=int, default=25)
    parser.add_argument("--reasoning_frames", type=int, default=25)
    parser.add_argument("--target_frames", type=int, default=25)
    parser.add_argument("--train_batch_size", type=int, default=1)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    parser.add_argument("--dataloader_num_workers", type=int, default=4)
    parser.add_argument("--num_train_epochs", type=int, default=1)
    parser.add_argument("--max_train_steps", type=int, default=None)
    parser.add_argument("--checkpointing_steps", type=int, default=100)
    parser.add_argument("--checkpoints_total_limit", type=int, default=None)
    parser.add_argument("--resume_from_checkpoint", type=str, default=None)
    parser.add_argument("--learning_rate", type=float, default=2e-5)
    parser.add_argument("--scale_lr", action="store_true")
    parser.add_argument("--lr_scheduler", type=str, default="constant_with_warmup")
    parser.add_argument("--lr_warmup_steps", type=int, default=100)
    parser.add_argument("--adam_beta1", type=float, default=0.9)
    parser.add_argument("--adam_beta2", type=float, default=0.999)
    parser.add_argument("--adam_weight_decay", type=float, default=3e-2)
    parser.add_argument("--adam_epsilon", type=float, default=1e-10)
    parser.add_argument("--max_grad_norm", type=float, default=0.05)
    parser.add_argument("--vae_mini_batch", type=int, default=1)
    parser.add_argument("--tokenizer_max_length", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--allow_tf32", action="store_true")
    parser.add_argument("--gradient_checkpointing", action="store_true")
    parser.add_argument("--low_vram", action="store_true")
    parser.add_argument("--weighting_scheme", type=str, default="none")
    parser.add_argument("--trainable_modules", nargs="*", default=["."])
    parser.add_argument("--use_lora", action="store_true")
    parser.add_argument("--lora_rank", type=int, default=32)
    parser.add_argument("--lora_alpha", type=float, default=32.0)
    parser.add_argument("--lora_dropout", type=float, default=0.0)
    parser.add_argument("--lora_skip_name", type=str, default=None)
    parser.add_argument("--use_ema", action="store_true")
    parser.add_argument("--ema_decay", type=float, default=0.999)
    parser.add_argument("--tracker_backend", type=str, choices=["wandb", "tensorboard"], default="wandb")
    parser.add_argument("--tracker_project_name", type=str, default="wan-move")
    parser.add_argument(
        "--tracker_entity",
        type=str,
        default="wind645-southern-university-of-science-and-technology",
    )
    parser.add_argument("--tracker_run_name", type=str, default=None)
    parser.add_argument("--tracker_run_id", type=str, default=None)
    parser.add_argument("--tracker_resume", type=str, default="allow")
    parser.add_argument("--validation_data_meta", type=str, default=None)
    parser.add_argument("--validation_data_dir", type=str, default=None)
    parser.add_argument("--validation_steps", type=int, default=0)
    parser.add_argument("--num_validation_samples", type=int, default=1)
    parser.add_argument("--validation_num_inference_steps", type=int, default=25)
    parser.add_argument("--validation_guidance_scale", type=float, default=5.0)
    parser.add_argument("--validation_negative_prompt", type=str, default="bad detailed")
    parser.add_argument("--logging_dir", type=str, default="logs")
    parser.add_argument("--exclude_action_substring", action="append", default=None)
    parser.add_argument("--prompt_mode", type=str, choices=["default", "target", "source"], default="default")
    parser.add_argument("--rope_segment_gap", type=int, default=3)
    parser.add_argument(
        "--motion_transfer_temporal_index_mode",
        type=str,
        choices=TEMPORAL_INDEX_MODES,
        default=TEMPORAL_INDEX_MODE_SHARED_SOURCE_GROUND,
    )
    parser.add_argument(
        "--triplet_attention_mode",
        type=str,
        choices=TRIPLET_ATTENTION_MODES,
        default=TRIPLET_ATTENTION_MODE_SOURCE_SELF_ONLY,
    )
    parser.add_argument("--use_motion_transfer_temporal_positions", dest="use_motion_transfer_temporal_positions", action="store_true")
    parser.add_argument(
        "--disable_motion_transfer_temporal_positions",
        dest="use_motion_transfer_temporal_positions",
        action="store_false",
    )
    parser.set_defaults(use_motion_transfer_temporal_positions=True)
    parser.add_argument("--no_flow_reasoning", action="store_true")
    parser.add_argument(
        "--source_future_noise_prob",
        type=float,
        default=0.0,
        help=(
            "Per-sample probability of noising the final source latent frames at the sampled sigma "
            "and adding those frames to the denoising loss."
        ),
    )
    parser.add_argument(
        "--source_future_noise_latents",
        type=int,
        default=3,
        help="Number of final source latent frames to noise when --source_future_noise_prob triggers.",
    )
    args = parser.parse_args()

    if args.train_data_meta is None and args.cached_data_meta is None:
        raise ValueError("Provide either --train_data_meta or --cached_data_meta.")
    if args.use_ema and not args.use_lora:
        raise ValueError("--use_ema is only supported together with --use_lora.")
    if args.train_batch_size < 1:
        raise ValueError("--train_batch_size must be >= 1")
    if args.reasoning_frames < 0:
        raise ValueError("--reasoning_frames must be >= 0")
    if not 0.0 <= args.source_future_noise_prob <= 1.0:
        raise ValueError("--source_future_noise_prob must be in [0, 1]")
    if args.source_future_noise_latents < 0:
        raise ValueError("--source_future_noise_latents must be >= 0")
    return args


def build_dataset(args, ann_path, data_root, text_drop_ratio):
    from videox_fun.data.dataset_image_video import ImageVideoCoTDataset

    dataset = ImageVideoCoTDataset(
        ann_path=ann_path,
        data_root=data_root,
        video_sample_size=args.video_sample_size,
        video_sample_stride=args.video_sample_stride,
        source_frames=args.source_frames,
        reasoning_frames=args.reasoning_frames,
        target_frames=args.target_frames,
        text_drop_ratio=text_drop_ratio,
        enable_bucket=False,
        exclude_action_substrings=args.exclude_action_substring,
        prompt_mode=args.prompt_mode,
    )
    return VideoOnlyDataset(dataset)


def build_cached_dataset(manifest_path, data_root=None):
    return CachedVideoLatentDataset(manifest_path=manifest_path, data_root=data_root)


def deepspeed_zero_init_disabled_context_manager():
    deepspeed_plugin = AcceleratorState().deepspeed_plugin if accelerate.state.is_initialized() else None
    if deepspeed_plugin is None:
        return []
    return [deepspeed_plugin.zero3_init_context_manager(enable=False)]


def unwrap_model(accelerator, model, is_compiled_module_fn):
    if accelerator.distributed_type == DistributedType.DEEPSPEED:
        model = accelerator.unwrap_model(model)
    else:
        if hasattr(model, "module"):
            model = model.module
    model = model._orig_mod if is_compiled_module_fn(model) else model
    return model


def get_sigmas(noise_scheduler, timesteps, device, n_dim, dtype):
    sigmas = noise_scheduler.sigmas.to(device=device, dtype=dtype)
    schedule_timesteps = noise_scheduler.timesteps.to(device)
    timesteps = timesteps.to(device)
    step_indices = [(schedule_timesteps == t).nonzero().item() for t in timesteps]
    sigma = sigmas[step_indices].flatten()
    while len(sigma.shape) < n_dim:
        sigma = sigma.unsqueeze(-1)
    return sigma


def encode_prompt_batch(tokenizer, text_encoder, prompts, device, max_length):
    prompt_ids = tokenizer(
        prompts,
        padding="max_length",
        max_length=max_length,
        truncation=True,
        add_special_tokens=True,
        return_tensors="pt",
    )
    attention_mask = prompt_ids.attention_mask.to(device, non_blocking=True)
    text_input_ids = prompt_ids.input_ids.to(device, non_blocking=True)
    seq_lens = attention_mask.gt(0).sum(dim=1).long()
    prompt_embeds = text_encoder(text_input_ids, attention_mask=attention_mask)[0]
    return [embed[:seq_len] for embed, seq_len in zip(prompt_embeds, seq_lens)]


def encode_video_latents(vae, video_tensor, mini_batch):
    latents = []
    for start in range(0, video_tensor.shape[0], mini_batch):
        latent_dist = vae.encode(video_tensor[start : start + mini_batch])[0]
        latents.append(latent_dist.sample())
    return torch.cat(latents, dim=0)


def compute_expected_latent_count(frame_count, compression_ratio):
    return 1 if frame_count <= 1 else (frame_count - 1) // compression_ratio + 1


def build_videocof_latents(batch, vae, args, weight_dtype, device):
    src_video = batch["pixel_values_src_video"].to(device=device, dtype=weight_dtype, non_blocking=True)
    ground_video = batch["pixel_values_ground_video"].to(device=device, dtype=weight_dtype, non_blocking=True)
    tgt_video = batch["pixel_values_tgt_video"].to(device=device, dtype=weight_dtype, non_blocking=True)

    src_video = src_video.permute(0, 2, 1, 3, 4).contiguous()
    ground_video = ground_video.permute(0, 2, 1, 3, 4).contiguous()
    tgt_video = tgt_video.permute(0, 2, 1, 3, 4).contiguous()

    src_latents = encode_video_latents(vae, src_video, args.vae_mini_batch)
    ground_latents = encode_video_latents(vae, ground_video, args.vae_mini_batch)
    tgt_latents = encode_video_latents(vae, tgt_video, args.vae_mini_batch)

    compression_ratio = getattr(vae, "temporal_compression_ratio", None)
    if compression_ratio is None:
        compression_ratio = getattr(getattr(vae, "config", None), "temporal_compression_ratio", 4)

    expected_src = compute_expected_latent_count(args.source_frames, compression_ratio)
    expected_ground = compute_expected_latent_count(args.reasoning_frames, compression_ratio)
    expected_tgt = compute_expected_latent_count(args.target_frames, compression_ratio)

    if src_latents.shape[2] != expected_src:
        raise ValueError(
            f"Source latent length mismatch: got {src_latents.shape[2]}, expected {expected_src} "
            f"from source_frames={args.source_frames} and compression_ratio={compression_ratio}"
        )
    if ground_latents.shape[2] != expected_ground:
        raise ValueError(
            f"Ground latent length mismatch: got {ground_latents.shape[2]}, expected {expected_ground} "
            f"from reasoning_frames={args.reasoning_frames} and compression_ratio={compression_ratio}"
        )
    if tgt_latents.shape[2] != expected_tgt:
        raise ValueError(
            f"Target latent length mismatch: got {tgt_latents.shape[2]}, expected {expected_tgt} "
            f"from target_frames={args.target_frames} and compression_ratio={compression_ratio}"
        )

    full_latents = torch.cat([src_latents, ground_latents, tgt_latents], dim=2)
    return (
        src_latents,
        ground_latents,
        tgt_latents,
        full_latents,
    )


def load_cached_batch(batch, weight_dtype, device, no_flow_reasoning=False, reasoning_frames=25):
    src_latents = batch["src_latents"].to(device=device, dtype=weight_dtype, non_blocking=True)
    tgt_latents = batch["tgt_latents"].to(device=device, dtype=weight_dtype, non_blocking=True)
    if reasoning_frames == 0:
        ground_latents = src_latents[:, :, :0]  # empty tensor with 0 frames
        full_latents = torch.cat([src_latents, tgt_latents], dim=2)
    elif no_flow_reasoning:
        cached_ground_latents = batch["ground_latents"].to(device=device, dtype=weight_dtype, non_blocking=True)
        ground_latents = torch.randn(
            cached_ground_latents.shape,
            device=device,
            dtype=weight_dtype,
        )
        full_latents = torch.cat([src_latents, ground_latents, tgt_latents], dim=2)
    else:
        ground_latents = batch["ground_latents"].to(device=device, dtype=weight_dtype, non_blocking=True)
        full_latents = batch["full_latents"].to(device=device, dtype=weight_dtype, non_blocking=True)
    prompt_embeds_padded = batch["prompt_embeds"].to(device=device, dtype=weight_dtype, non_blocking=True)
    prompt_seq_lens = batch["prompt_seq_len"].tolist()
    prompt_embeds = [embed[:seq_len] for embed, seq_len in zip(prompt_embeds_padded, prompt_seq_lens)]
    return src_latents, ground_latents, tgt_latents, full_latents, prompt_embeds


def compute_seq_len(transformer, latents):
    _, _, frames, height, width = latents.shape
    patch_size = transformer.config.patch_size
    spatial_tokens = (height * width) / (patch_size[1] * patch_size[2])
    return math.ceil(spatial_tokens * frames)


def extract_lora_state_dict(full_state_dict):
    prefix = f"{LORA_MODULE_NAME}."
    return {
        key[len(prefix):]: value
        for key, value in full_state_dict.items()
        if key.startswith(prefix)
    }


def export_transformer_extra_state_dict(accelerator, model, weight_dtype, is_compiled_module_fn):
    unwrapped_model = unwrap_model(accelerator, model, is_compiled_module_fn)
    extra_keys = list(getattr(unwrapped_model, "videocof_extra_state_keys", lambda: ())())
    if not extra_keys:
        return {}

    named_extra_parameters = [(name, param) for name, param in unwrapped_model.named_parameters() if name in extra_keys]

    def materialize_extra_state_dict(source_state_dict):
        extra_state_dict = {}
        for key in extra_keys:
            if key not in source_state_dict:
                continue
            value = source_state_dict[key]
            if not isinstance(value, torch.Tensor):
                continue
            if value.device.type == "meta":
                raise ValueError(f"Extra transformer tensor {key} is still on meta device during checkpoint export.")
            tensor = value.detach().cpu()
            if tensor.is_floating_point():
                tensor = tensor.to(weight_dtype)
            extra_state_dict[key] = tensor
        return extra_state_dict

    use_deepspeed_gather = any(hasattr(parameter, "ds_id") for _, parameter in named_extra_parameters)
    if use_deepspeed_gather:
        import deepspeed

        with deepspeed.zero.GatheredParameters(
            [parameter for _, parameter in named_extra_parameters],
            modifier_rank=0,
        ):
            if accelerator.is_main_process:
                return materialize_extra_state_dict(unwrapped_model.state_dict())
        return None

    if accelerator.is_main_process:
        try:
            return materialize_extra_state_dict(unwrapped_model.state_dict())
        except ValueError:
            full_state_dict = accelerator.get_state_dict(model, unwrap=True)
            return materialize_extra_state_dict(full_state_dict)
    return None


def export_lora_state_dict(accelerator, model, weight_dtype, is_compiled_module_fn, override_state_dict=None):
    unwrapped_model = unwrap_model(accelerator, model, is_compiled_module_fn)
    lora_module = getattr(unwrapped_model, LORA_MODULE_NAME)
    named_lora_parameters = list(lora_module.named_parameters())

    def materialize_lora_state_dict():
        state_dict = {}
        empty_tensor_keys = []
        source_state_dict = override_state_dict if override_state_dict is not None else lora_module.state_dict()
        for key, value in source_state_dict.items():
            if not isinstance(value, torch.Tensor):
                state_dict[key] = value
                continue
            if value.device.type == "meta":
                raise ValueError(f"LoRA tensor {key} is still on meta device during checkpoint export.")
            tensor = value.detach().cpu()
            if tensor.is_floating_point():
                tensor = tensor.to(weight_dtype)
            if tensor.numel() == 0:
                empty_tensor_keys.append(key)
            state_dict[key] = tensor
        if empty_tensor_keys:
            raise ValueError(
                "Refusing to save LoRA weights with empty tensors. This usually means parameters were not consolidated "
                "correctly: " + ", ".join(empty_tensor_keys)
            )
        return state_dict

    use_deepspeed_gather = any(hasattr(parameter, "ds_id") for _, parameter in named_lora_parameters)
    if use_deepspeed_gather:
        import deepspeed

        with deepspeed.zero.GatheredParameters(
            [parameter for _, parameter in named_lora_parameters],
            modifier_rank=0,
        ):
            if accelerator.is_main_process:
                return materialize_lora_state_dict()
        return None

    if accelerator.is_main_process:
        try:
            return materialize_lora_state_dict()
        except ValueError:
            full_state_dict = accelerator.get_state_dict(model, unwrap=True)
            lora_state_dict = extract_lora_state_dict(full_state_dict)
            return {
                key: value.detach().to(device="cpu", dtype=weight_dtype) if value.is_floating_point() else value.detach().cpu()
                for key, value in lora_state_dict.items()
            }
    return None


def log_validation(
    vae,
    text_encoder,
    tokenizer,
    transformer,
    args,
    config,
    accelerator,
    weight_dtype,
    global_step,
    scheduler_cls,
    is_compiled_module_fn,
    lora_ema=None,
):
    if args.validation_data_meta is None or args.validation_steps <= 0:
        return

    from videox_fun.pipeline import WanPipeline
    from videox_fun.utils.utils import save_videos_grid

    logger.info("Running VideoCoF validation")
    scheduler = scheduler_cls(**filter_kwargs(scheduler_cls, OmegaConf.to_container(config["scheduler_kwargs"])))

    validation_dataset = build_dataset(
        args,
        ann_path=args.validation_data_meta,
        data_root=args.validation_data_dir,
        text_drop_ratio=0.0,
    )

    pipeline = WanPipeline(
        vae=vae,
        text_encoder=text_encoder,
        tokenizer=tokenizer,
        transformer=unwrap_model(accelerator, transformer, is_compiled_module_fn),
        scheduler=scheduler,
    ).to(accelerator.device)

    validation_backup_state = None
    if lora_ema is not None:
        lora_module = getattr(unwrap_model(accelerator, transformer, is_compiled_module_fn), LORA_MODULE_NAME)
        validation_backup_state = clone_module_state_dict(lora_module)
        load_module_state_dict(lora_module, lora_ema.export_state_dict(lora_module, weight_dtype))

    autocast_context = (
        torch.autocast(device_type=accelerator.device.type, dtype=weight_dtype)
        if accelerator.device.type == "cuda"
        else nullcontext()
    )

    generator = None
    if args.seed is not None:
        generator = torch.Generator(device=accelerator.device).manual_seed(args.seed + accelerator.process_index)

    os.makedirs(os.path.join(args.output_dir, "validation"), exist_ok=True)

    with torch.no_grad():
        with autocast_context:
            for sample_index in range(min(args.num_validation_samples, len(validation_dataset))):
                sample = validation_dataset[sample_index]
                prompt = sample["text"]
                src_video = sample["pixel_values_src_video"].unsqueeze(0).permute(0, 2, 1, 3, 4).to(
                    device=accelerator.device, dtype=weight_dtype
                )
                tgt_first_frame = sample["pixel_values_tgt_video"][0].unsqueeze(0).to(
                    device=accelerator.device, dtype=weight_dtype
                )
                output = pipeline(
                    prompt=prompt,
                    negative_prompt=args.validation_negative_prompt,
                    video=src_video,
                    other_first_frame=tgt_first_frame,
                    source_frames=args.source_frames,
                    reasoning_frames=args.reasoning_frames,
                    num_frames=args.source_frames + args.reasoning_frames + args.target_frames,
                    height=src_video.shape[-2],
                    width=src_video.shape[-1],
                    num_inference_steps=args.validation_num_inference_steps,
                    guidance_scale=args.validation_guidance_scale,
                    generator=generator,
                    repeat_rope=True,
                    rope_segment_gap=args.rope_segment_gap,
                    use_motion_transfer_temporal_positions=args.use_motion_transfer_temporal_positions,
                    motion_transfer_temporal_index_mode=args.motion_transfer_temporal_index_mode,
                    triplet_attention_mode=args.triplet_attention_mode,
                    cot=True,
                )

                videos = output.videos
                if isinstance(videos, torch.Tensor):
                    videos = videos.cpu()
                else:
                    videos = torch.from_numpy(videos)
                save_videos_grid(
                    videos,
                    os.path.join(args.output_dir, "validation", f"step-{global_step:06d}-sample-{sample_index}.mp4"),
                    fps=10,
                )

    del pipeline
    if validation_backup_state is not None:
        lora_module = getattr(unwrap_model(accelerator, transformer, is_compiled_module_fn), LORA_MODULE_NAME)
        load_module_state_dict(lora_module, validation_backup_state)
    gc.collect()
    if accelerator.device.type == "cuda":
        torch.cuda.empty_cache()


def main():
    args = parse_args()
    use_cached_data = args.cached_data_meta is not None
    FlowMatchEulerDiscreteScheduler, get_scheduler, compute_loss_weighting_for_sd3, is_compiled_module = (
        load_diffusers_training_symbols()
    )
    from videox_fun.models import AutoTokenizer, AutoencoderKLWan, WanT5EncoderModel, WanTransformer3DModel
    if args.use_lora:
        from videox_fun.utils.lora_utils import (
            combine_videocof_checkpoint_state_dict,
            create_network,
            load_videocof_extra_state,
            split_videocof_checkpoint_state_dict,
        )

    logging_dir = os.path.join(args.output_dir, args.logging_dir)
    accelerator_project_config = ProjectConfiguration(project_dir=args.output_dir, logging_dir=logging_dir)
    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        log_with=args.tracker_backend,
        project_config=accelerator_project_config,
    )

    if args.seed is not None:
        set_seed(args.seed + accelerator.process_index)

    if accelerator.is_main_process:
        os.makedirs(args.output_dir, exist_ok=True)

    if args.allow_tf32 and torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True

    weight_dtype = torch.float32
    if accelerator.mixed_precision == "fp16":
        weight_dtype = torch.float16
    elif accelerator.mixed_precision == "bf16":
        weight_dtype = torch.bfloat16

    config = OmegaConf.load(args.config_path)

    need_runtime_encoders = (not use_cached_data) or (args.validation_data_meta is not None and args.validation_steps > 0)
    tokenizer = None
    text_encoder = None
    vae = None
    if need_runtime_encoders:
        tokenizer = AutoTokenizer.from_pretrained(
            os.path.join(args.pretrained_model_name_or_path, config["text_encoder_kwargs"].get("tokenizer_subpath", "tokenizer"))
        )

        with ContextManagers(deepspeed_zero_init_disabled_context_manager()):
            text_encoder = WanT5EncoderModel.from_pretrained(
                os.path.join(
                    args.pretrained_model_name_or_path,
                    config["text_encoder_kwargs"].get("text_encoder_subpath", "text_encoder"),
                ),
                additional_kwargs=OmegaConf.to_container(config["text_encoder_kwargs"]),
                low_cpu_mem_usage=True,
                torch_dtype=weight_dtype,
            ).eval()

            vae = AutoencoderKLWan.from_pretrained(
                os.path.join(args.pretrained_model_name_or_path, config["vae_kwargs"].get("vae_subpath", "vae")),
                additional_kwargs=OmegaConf.to_container(config["vae_kwargs"]),
            ).eval()

    noise_scheduler = FlowMatchEulerDiscreteScheduler(
        **filter_kwargs(FlowMatchEulerDiscreteScheduler, OmegaConf.to_container(config["scheduler_kwargs"]))
    )

    transformer = WanTransformer3DModel.from_pretrained(
        os.path.join(
            args.pretrained_model_name_or_path,
            config["transformer_additional_kwargs"].get("transformer_subpath", "transformer"),
        ),
        transformer_additional_kwargs=OmegaConf.to_container(config["transformer_additional_kwargs"]),
        low_cpu_mem_usage=True,
        torch_dtype=weight_dtype,
    )

    if args.transformer_path is not None:
        state_dict = torch.load(args.transformer_path, map_location="cpu")
        state_dict = state_dict["state_dict"] if "state_dict" in state_dict else state_dict
        for key in getattr(transformer, "videocof_extra_state_keys", lambda: ())():
            if key not in state_dict:
                state_dict[key] = transformer.state_dict()[key].detach().cpu().clone()
        try:
            transformer.load_state_dict(state_dict, strict=True)
        except RuntimeError as error:
            raise RuntimeError(f"Failed to load transformer override strictly from {args.transformer_path}") from error

    if args.vae_path is not None and vae is not None:
        state_dict = torch.load(args.vae_path, map_location="cpu")
        state_dict = state_dict["state_dict"] if "state_dict" in state_dict else state_dict
        try:
            vae.load_state_dict(state_dict, strict=True)
        except RuntimeError as error:
            raise RuntimeError(f"Failed to load VAE override strictly from {args.vae_path}") from error

    if vae is not None:
        vae.requires_grad_(False)
    if text_encoder is not None:
        text_encoder.requires_grad_(False)
    transformer.requires_grad_(False)

    lora_network = None
    lora_ema = None
    if args.use_lora:
        lora_network = create_network(
            multiplier=1.0,
            network_dim=args.lora_rank,
            network_alpha=args.lora_alpha,
            text_encoder=None,
            transformer=transformer,
            neuron_dropout=args.lora_dropout if args.lora_dropout > 0 else None,
            skip_name=args.lora_skip_name,
        )
        lora_network.apply_to(text_encoder=None, unet=transformer, apply_text_encoder=False, apply_unet=True)
        transformer.add_module(LORA_MODULE_NAME, lora_network)
        getattr(transformer, LORA_MODULE_NAME).requires_grad_(True)
        if getattr(transformer, "use_segment_embedding", False):
            transformer.segment_embedding.requires_grad_(True)
            transformer.segment_embedding_scale.requires_grad_(True)
        if args.use_ema:
            lora_ema = LoRAEMA(getattr(transformer, LORA_MODULE_NAME), decay=args.ema_decay)
    elif "." in args.trainable_modules:
        transformer.requires_grad_(True)
    else:
        for name, param in transformer.named_parameters():
            if any(module_name in name for module_name in args.trainable_modules):
                param.requires_grad_(True)
    if getattr(transformer, "use_segment_embedding", False):
        transformer.segment_embedding.requires_grad_(True)
        transformer.segment_embedding_scale.requires_grad_(True)

    if args.gradient_checkpointing:
        transformer.enable_gradient_checkpointing()

    distributed_type = accelerator.distributed_type
    zero_stage = 0
    if distributed_type == DistributedType.DEEPSPEED and accelerator.state.deepspeed_plugin is not None:
        zero_stage = accelerator.state.deepspeed_plugin.zero_stage
    fsdp_enabled = distributed_type == DistributedType.FSDP

    if use_cached_data:
        train_dataset = build_cached_dataset(args.cached_data_meta, args.cached_data_dir)
    else:
        train_dataset = build_dataset(args, args.train_data_meta, args.train_data_dir, text_drop_ratio=0.1)
    dataloader_kwargs = {
        "batch_size": args.train_batch_size,
        "shuffle": True,
        "num_workers": args.dataloader_num_workers,
        "persistent_workers": args.dataloader_num_workers > 0,
        "pin_memory": torch.cuda.is_available(),
    }
    if args.dataloader_num_workers > 0:
        dataloader_kwargs["prefetch_factor"] = 2
    train_dataloader = DataLoader(train_dataset, **dataloader_kwargs)

    trainable_params = [param for param in transformer.parameters() if param.requires_grad]
    if not trainable_params:
        raise ValueError("No trainable parameters were enabled on the transformer.")

    if args.scale_lr:
        args.learning_rate = args.learning_rate * args.gradient_accumulation_steps * args.train_batch_size * accelerator.num_processes

    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=args.learning_rate,
        betas=(args.adam_beta1, args.adam_beta2),
        weight_decay=args.adam_weight_decay,
        eps=args.adam_epsilon,
    )

    overrode_max_train_steps = False
    num_update_steps_per_epoch = math.ceil(len(train_dataloader) / args.gradient_accumulation_steps)
    if args.max_train_steps is None:
        args.max_train_steps = args.num_train_epochs * num_update_steps_per_epoch
        overrode_max_train_steps = True

    lr_scheduler = get_scheduler(
        args.lr_scheduler,
        optimizer=optimizer,
        num_warmup_steps=args.lr_warmup_steps * accelerator.num_processes,
        num_training_steps=args.max_train_steps * accelerator.num_processes,
    )

    if version.parse(accelerate.__version__) >= version.parse("0.16.0"):
        def save_model_hook(models, weights, output_dir):
            if args.use_lora:
                if accelerator.is_main_process:
                    lora_state_dict = export_lora_state_dict(
                        accelerator=accelerator,
                        model=models[-1],
                        weight_dtype=weight_dtype,
                        is_compiled_module_fn=is_compiled_module,
                    )
                    extra_state_dict = export_transformer_extra_state_dict(
                        accelerator=accelerator,
                        model=models[-1],
                        weight_dtype=weight_dtype,
                        is_compiled_module_fn=is_compiled_module,
                    )
                    combined_state_dict = combine_videocof_checkpoint_state_dict(
                        lora_state_dict=lora_state_dict,
                        extra_state_dict=extra_state_dict,
                    )
                    save_file(combined_state_dict, os.path.join(output_dir, LORA_WEIGHTS_NAME), metadata={})
                    if lora_ema is not None:
                        ema_override_state = lora_ema.export_state_dict(
                            getattr(unwrap_model(accelerator, models[-1], is_compiled_module), LORA_MODULE_NAME),
                            weight_dtype,
                        )
                        ema_state_dict = export_lora_state_dict(
                            accelerator=accelerator,
                            model=models[-1],
                            weight_dtype=weight_dtype,
                            is_compiled_module_fn=is_compiled_module,
                            override_state_dict=ema_override_state,
                        )
                        ema_combined_state_dict = combine_videocof_checkpoint_state_dict(
                            lora_state_dict=ema_state_dict,
                            extra_state_dict=extra_state_dict,
                        )
                        save_file(ema_combined_state_dict, os.path.join(output_dir, LORA_EMA_WEIGHTS_NAME), metadata={})
            else:
                if zero_stage == 3 or fsdp_enabled:
                    if accelerator.is_main_process:
                        state_dict = accelerator.get_state_dict(models[-1], unwrap=True)
                        state_dict = {key: value.to(dtype=weight_dtype, device="cpu") for key, value in state_dict.items()}
                        torch.save(state_dict, os.path.join(output_dir, "diffusion_pytorch_model.bin"))
                else:
                    if accelerator.is_main_process:
                        models[0].save_pretrained(os.path.join(output_dir, "transformer"))
            while weights:
                weights.pop()

        def load_model_hook(models, input_dir):
            if args.use_lora:
                weight_path = os.path.join(input_dir, LORA_WEIGHTS_NAME)
                state_dict = load_file(weight_path)
                lora_state_dict, extra_state_dict = split_videocof_checkpoint_state_dict(state_dict)
                ema_state_dict = None
                ema_weight_path = os.path.join(input_dir, LORA_EMA_WEIGHTS_NAME)
                if lora_ema is not None and os.path.exists(ema_weight_path):
                    ema_state_dict, _ = split_videocof_checkpoint_state_dict(load_file(ema_weight_path))
                while models:
                    model = models.pop()
                    unwrapped_model = unwrap_model(accelerator, model, is_compiled_module)
                    lora_module = getattr(unwrapped_model, LORA_MODULE_NAME)
                    lora_module.load_state_dict(lora_state_dict, strict=True)
                    load_videocof_extra_state(unwrapped_model, extra_state_dict)
                    if lora_ema is not None:
                        if ema_state_dict is not None:
                            lora_ema.load_state_dict(lora_module, ema_state_dict)
                        else:
                            lora_ema.copy_from(lora_module)
            else:
                if zero_stage == 3 or fsdp_enabled:
                    state_path = os.path.join(input_dir, "diffusion_pytorch_model.bin")
                    state_dict = torch.load(state_path, map_location="cpu")
                    while models:
                        model = models.pop()
                        model.load_state_dict(state_dict, strict=True)
                else:
                    while models:
                        model = models.pop()
                        load_model = WanTransformer3DModel.from_pretrained(
                            input_dir,
                            subfolder="transformer",
                            transformer_additional_kwargs=OmegaConf.to_container(config["transformer_additional_kwargs"]),
                        )
                        model.register_to_config(**load_model.config)
                        model.load_state_dict(load_model.state_dict(), strict=True)
                        del load_model

        accelerator.register_save_state_pre_hook(save_model_hook)
        accelerator.register_load_state_pre_hook(load_model_hook)

    transformer, optimizer, train_dataloader, lr_scheduler = accelerator.prepare(
        transformer, optimizer, train_dataloader, lr_scheduler
    )

    if distributed_type in {DistributedType.DEEPSPEED, DistributedType.FSDP} and text_encoder is not None:
        from functools import partial

        from videox_fun.dist import shard_model

        shard_fn = partial(shard_model, device_id=accelerator.device, param_dtype=weight_dtype)
        module_to_wrapper = getattr(text_encoder, "blocks", ())
        text_encoder = shard_fn(text_encoder, module_to_wrapper=tuple(module_to_wrapper))

    if vae is not None:
        vae.to(accelerator.device if not args.low_vram else "cpu", dtype=weight_dtype)
    if text_encoder is not None:
        text_encoder.to(accelerator.device if not args.low_vram else "cpu", dtype=weight_dtype)
    if args.use_lora:
        trainable_params = [param for param in transformer.parameters() if param.requires_grad]
    else:
        trainable_params = [param for param in transformer.parameters() if param.requires_grad]

    num_update_steps_per_epoch = math.ceil(len(train_dataloader) / args.gradient_accumulation_steps)
    if overrode_max_train_steps:
        args.max_train_steps = args.num_train_epochs * num_update_steps_per_epoch
    args.num_train_epochs = math.ceil(args.max_train_steps / num_update_steps_per_epoch)

    if accelerator.is_main_process:
        allowed_tracker_types = (int, float, str, bool, torch.Tensor)
        tracker_config = {
            key: value
            for key, value in vars(args).items()
            if value is not None and isinstance(value, allowed_tracker_types)
        }
        tracker_init_kwargs = {}
        if args.tracker_backend == "wandb":
            output_dir_name = os.path.basename(os.path.abspath(args.output_dir.rstrip("/")))
            tracker_run_name = args.tracker_run_name or output_dir_name
            tracker_run_id = args.tracker_run_id or tracker_run_name.replace(" ", "_")
            tracker_init_kwargs = {
                "wandb": {
                    "entity": args.tracker_entity,
                    "name": tracker_run_name,
                    "id": tracker_run_id,
                    "resume": args.tracker_resume,
                    "dir": args.output_dir,
                }
            }
        accelerator.init_trackers(
            args.tracker_project_name,
            tracker_config,
            init_kwargs=tracker_init_kwargs,
        )
        if args.tracker_backend == "wandb":
            wandb_summary = get_wandb_run_summary(accelerator)
            if wandb_summary is None:
                raise RuntimeError("W&B tracker was requested but no W&B run was initialized.")
            logger.info(
                "Initialized W&B run: id=%s name=%s mode=%s url=%s",
                wandb_summary.get("id"),
                wandb_summary.get("name"),
                wandb_summary.get("mode"),
                wandb_summary.get("url"),
            )

    logger.info("  Tracker backend = %s", args.tracker_backend)
    logger.info("  Tracker project = %s", args.tracker_project_name)
    if args.tracker_backend == "wandb":
        logger.info("  Tracker entity = %s", args.tracker_entity)
        logger.info(
            "  Tracker run = %s",
            args.tracker_run_name or os.path.basename(os.path.abspath(args.output_dir.rstrip("/"))),
        )

    logger.info("***** Running VideoCoF training *****")
    logger.info("  Num examples = %s", len(train_dataset))
    logger.info("  Num epochs = %s", args.num_train_epochs)
    logger.info("  Batch size per device = %s", args.train_batch_size)
    logger.info("  Gradient accumulation = %s", args.gradient_accumulation_steps)
    logger.info("  Total optimization steps = %s", args.max_train_steps)

    global_step = 0
    first_epoch = 0
    resume_step = 0
    checkpoint_name = None
    if args.resume_from_checkpoint:
        if args.resume_from_checkpoint != "latest":
            checkpoint_name = os.path.basename(args.resume_from_checkpoint.rstrip("/"))
        else:
            checkpoints = [name for name in os.listdir(args.output_dir) if name.startswith("checkpoint-")]
            checkpoints = sorted(checkpoints, key=lambda item: int(item.split("-")[1]))
            checkpoint_name = checkpoints[-1] if checkpoints else None

        if checkpoint_name is not None:
            checkpoint_path = (
                args.resume_from_checkpoint
                if args.resume_from_checkpoint != "latest"
                else os.path.join(args.output_dir, checkpoint_name)
            )
            accelerator.load_state(checkpoint_path)
            global_step = int(checkpoint_name.split("-")[1])
            first_epoch = global_step // max(1, num_update_steps_per_epoch)
            resume_step = (global_step % max(1, num_update_steps_per_epoch)) * args.gradient_accumulation_steps
            logger.info("Resumed from checkpoint %s", checkpoint_path)
            if accelerator.is_main_process:
                accelerator.log(
                    {
                        "train/resumed_from_step": float(global_step),
                        "train/resume_epoch": float(first_epoch),
                        "train/resume_skip_batches": float(resume_step),
                    },
                    step=global_step,
                )
            if resume_step > 0:
                accelerator.print(
                    f"[train] Resumed from {checkpoint_name}; skipping {resume_step} already-consumed dataloader batches in epoch {first_epoch}."
                )

    progress_bar = tqdm(
        total=args.max_train_steps,
        initial=global_step,
        desc="Steps",
        disable=not accelerator.is_local_main_process,
    )
    if accelerator.is_main_process:
        accelerator.log(
            {
                "train/heartbeat": 1.0,
                "train/resume_requested": float(args.resume_from_checkpoint is not None),
                "train/start_global_step": float(global_step),
            },
            step=global_step,
        )

    skipped_nonfinite_batches = 0
    end_of_previous_iteration = time.perf_counter()
    accumulation_window_start = None
    accumulation_data_time = 0.0
    accumulation_tokens = 0
    accumulation_samples = 0
    accumulation_source_future_samples = 0.0
    accumulation_source_future_total = 0.0
    if accelerator.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(accelerator.device)

    for epoch in range(first_epoch, args.num_train_epochs):
        transformer.train()
        train_loss = 0.0

        for step, batch in enumerate(train_dataloader):
            iteration_start_time = time.perf_counter()
            data_time = iteration_start_time - end_of_previous_iteration
            display_data_time = accumulation_data_time
            display_tokens_per_sec = 0.0

            if epoch == first_epoch and step < resume_step:
                end_of_previous_iteration = time.perf_counter()
                continue
            if epoch == first_epoch and resume_step > 0 and step == resume_step:
                accelerator.print(f"[train] Finished skipping {resume_step} resumed batches for epoch {epoch}.")
                resume_step = 0

            if accumulation_window_start is None:
                accumulation_window_start = iteration_start_time - data_time
                accumulation_data_time = 0.0
                accumulation_tokens = 0
                accumulation_samples = 0
                accumulation_source_future_samples = 0.0
                accumulation_source_future_total = 0.0
            accumulation_data_time += data_time

            with accelerator.accumulate(transformer):
                data_types = batch["data_type"]
                if any(data_type != "video" for data_type in data_types):
                    raise ValueError("VideoCoF v1 trainer only supports video samples.")

                if use_cached_data:
                    with torch.no_grad():
                        src_latents, ground_latents, tgt_latents, full_latents, prompt_embeds = load_cached_batch(
                            batch=batch,
                            weight_dtype=weight_dtype,
                            device=accelerator.device,
                            no_flow_reasoning=args.no_flow_reasoning,
                            reasoning_frames=args.reasoning_frames,
                        )
                else:
                    if args.low_vram:
                        vae.to(accelerator.device, dtype=weight_dtype)
                        text_encoder.to("cpu")
                        if accelerator.device.type == "cuda":
                            torch.cuda.empty_cache()

                    with torch.no_grad():
                        (
                            src_latents,
                            ground_latents,
                            tgt_latents,
                            full_latents,
                        ) = build_videocof_latents(
                            batch=batch,
                            vae=vae,
                            args=args,
                            weight_dtype=weight_dtype,
                            device=accelerator.device,
                        )

                    if args.low_vram:
                        vae.to("cpu")
                        text_encoder.to(accelerator.device, dtype=weight_dtype)
                        if accelerator.device.type == "cuda":
                            torch.cuda.empty_cache()

                    prompts = list(batch["text"])
                    with torch.no_grad():
                        prompt_embeds = encode_prompt_batch(
                            tokenizer=tokenizer,
                            text_encoder=text_encoder,
                            prompts=prompts,
                            device=accelerator.device,
                            max_length=args.tokenizer_max_length,
                        )

                    if args.low_vram:
                        text_encoder.to("cpu")
                        if accelerator.device.type == "cuda":
                            torch.cuda.empty_cache()

                noise = torch.randn_like(full_latents)
                batch_size = full_latents.shape[0]
                step_indices = torch.randint(
                    0,
                    noise_scheduler.config.num_train_timesteps,
                    (batch_size,),
                    device="cpu",
                )
                timesteps = noise_scheduler.timesteps[step_indices].to(device=accelerator.device)
                sigmas = get_sigmas(
                    noise_scheduler=noise_scheduler,
                    timesteps=timesteps,
                    device=accelerator.device,
                    n_dim=full_latents.ndim,
                    dtype=full_latents.dtype,
                )

                condition_count = src_latents.shape[2]
                ground_count = ground_latents.shape[2]
                target_anchor_start = condition_count + ground_count
                target_anchor_stop = min(target_anchor_start + 1, full_latents.shape[2])
                supervision_mask = torch.zeros_like(full_latents, dtype=torch.bool)
                if ground_count > 0:
                    supervision_mask[:, :, condition_count:condition_count + ground_count] = True
                if target_anchor_stop < full_latents.shape[2]:
                    supervision_mask[:, :, target_anchor_stop:] = True
                source_future_noise_start = condition_count
                source_future_samples = None
                source_future_applied = torch.zeros(1, device=accelerator.device, dtype=torch.float32)
                source_future_total = torch.tensor([batch_size], device=accelerator.device, dtype=torch.float32)
                if args.source_future_noise_prob > 0.0 and args.source_future_noise_latents > 0 and condition_count > 0:
                    source_future_noise_start = condition_count - min(args.source_future_noise_latents, condition_count)
                    source_future_samples = torch.rand(batch_size, device=accelerator.device) < args.source_future_noise_prob
                    if torch.any(source_future_samples):
                        supervision_mask[source_future_samples, :, source_future_noise_start:condition_count] = True
                        source_future_applied = source_future_samples.float().sum().view(1)
                    else:
                        source_future_noise_start = condition_count
                if accelerator.num_processes > 1:
                    source_future_applied_count = accelerator.gather(source_future_applied).sum().item()
                    source_future_total_count = accelerator.gather(source_future_total).sum().item()
                else:
                    source_future_applied_count = source_future_applied.item()
                    source_future_total_count = source_future_total.item()
                accumulation_source_future_samples += source_future_applied_count
                accumulation_source_future_total += source_future_total_count
                noisy_latents = full_latents.clone()
                noisy_latents = torch.where(
                    supervision_mask,
                    (1.0 - sigmas) * full_latents + sigmas * noise,
                    noisy_latents,
                )
                target = noise - full_latents

                seq_len = compute_seq_len(unwrap_model(accelerator, transformer, is_compiled_module), full_latents)
                frame_split_indices = [condition_count] * batch_size
                if ground_count > 0:
                    ground_frame_indices = [(condition_count, condition_count + ground_count)] * batch_size
                else:
                    ground_frame_indices = None
                temporal_position_indices = None
                if args.use_motion_transfer_temporal_positions:
                    if ground_count > 0:
                        seg_frames = (args.source_frames, args.reasoning_frames, args.target_frames)
                        seg_latent_lengths = (condition_count, ground_count, tgt_latents.shape[2])
                    else:
                        seg_frames = (args.source_frames, args.target_frames)
                        seg_latent_lengths = (condition_count, tgt_latents.shape[2])
                    temporal_position_indices = build_motion_transfer_temporal_indices(
                        segment_frames=seg_frames,
                        segment_latent_lengths=seg_latent_lengths,
                        device=accelerator.device,
                        segment_gap=args.rope_segment_gap,
                        temporal_index_mode=args.motion_transfer_temporal_index_mode,
                    ).unsqueeze(0).expand(batch_size, -1)
                accumulation_tokens += int(seq_len) * batch_size * accelerator.num_processes
                accumulation_samples += batch_size * accelerator.num_processes

                autocast_context = (
                    torch.autocast(device_type=accelerator.device.type, dtype=weight_dtype)
                    if accelerator.device.type == "cuda"
                    else nullcontext()
                )
                with autocast_context:
                    noise_pred = transformer(
                        x=noisy_latents,
                        context=prompt_embeds,
                        t=timesteps,
                        seq_len=seq_len,
                        frame_split_indices=frame_split_indices,
                        ground_frame_indices=ground_frame_indices,
                        temporal_position_indices=temporal_position_indices,
                        triplet_attention_mode=args.triplet_attention_mode,
                    )

                noise_pred[:, :, :source_future_noise_start] = 0
                if source_future_noise_start < condition_count:
                    noise_pred[~source_future_samples, :, source_future_noise_start:condition_count] = 0
                if target_anchor_stop > target_anchor_start:
                    noise_pred[:, :, target_anchor_start:target_anchor_stop] = 0
                weighting = compute_loss_weighting_for_sd3(
                    weighting_scheme=args.weighting_scheme,
                    sigmas=sigmas,
                )
                mse = F.mse_loss(noise_pred.float(), target.float(), reduction="none")
                valid_count = supervision_mask.sum().clamp_min(1).to(dtype=mse.dtype)
                loss = (mse * weighting.float() * supervision_mask.float()).sum() / valid_count

                finite_flag = torch.tensor(
                    [1 if torch.isfinite(loss.detach()) else 0],
                    device=accelerator.device,
                    dtype=torch.int32,
                )
                if accelerator.num_processes > 1:
                    finite_values = accelerator.gather(finite_flag)
                    loss_is_finite = bool(torch.all(finite_values > 0).item())
                else:
                    loss_is_finite = bool(finite_flag.item())
                if not loss_is_finite:
                    skipped_nonfinite_batches += 1
                    accelerator.print(
                        f"[train] Non-finite loss detected at epoch={epoch} step={step} global_step={global_step}; "
                        "clearing gradients and skipping this batch."
                    )
                    optimizer.zero_grad(set_to_none=True)
                    accumulation_window_start = None
                    accumulation_data_time = 0.0
                    accumulation_tokens = 0
                    accumulation_samples = 0
                    accumulation_source_future_samples = 0.0
                    accumulation_source_future_total = 0.0
                    end_of_previous_iteration = time.perf_counter()
                    continue

                avg_loss = accelerator.gather(loss.detach().unsqueeze(0)).mean()
                train_loss += avg_loss.item() / args.gradient_accumulation_steps

                grad_norm = None
                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    grad_norm = accelerator.clip_grad_norm_(trainable_params, args.max_grad_norm)
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            if accelerator.sync_gradients:
                if lora_ema is not None:
                    lora_module = getattr(unwrap_model(accelerator, transformer, is_compiled_module), LORA_MODULE_NAME)
                    lora_ema.step(lora_module)
                progress_bar.update(1)
                global_step += 1
                step_time = time.perf_counter() - accumulation_window_start if accumulation_window_start is not None else 0.0
                tokens_per_sec = accumulation_tokens / max(step_time, 1e-6)
                samples_per_sec = accumulation_samples / max(step_time, 1e-6)
                metrics = {
                    "train_loss": train_loss,
                    "lr": lr_scheduler.get_last_lr()[0],
                    "data_time": accumulation_data_time,
                    "step_time": step_time,
                    "data_wait_ratio": accumulation_data_time / max(step_time, 1e-6),
                    "samples_per_sec": samples_per_sec,
                    "tokens_per_sec": tokens_per_sec,
                    "seq_len": float(seq_len),
                    "skipped_nonfinite_batches": float(skipped_nonfinite_batches),
                    "source_future_noise_applied_ratio": accumulation_source_future_samples
                    / max(accumulation_source_future_total, 1.0),
                    "source_future_noise_applied_samples": accumulation_source_future_samples,
                }
                if grad_norm is not None:
                    metrics["grad_norm"] = float(grad_norm.detach().float().item() if isinstance(grad_norm, torch.Tensor) else grad_norm)
                if accelerator.device.type == "cuda":
                    metrics["peak_vram_gb"] = torch.cuda.max_memory_allocated(accelerator.device) / (1024 ** 3)
                    torch.cuda.reset_peak_memory_stats(accelerator.device)
                accelerator.log(metrics, step=global_step)
                display_data_time = metrics["data_time"]
                display_tokens_per_sec = tokens_per_sec
                train_loss = 0.0
                accumulation_window_start = None
                accumulation_data_time = 0.0
                accumulation_tokens = 0
                accumulation_samples = 0
                accumulation_source_future_samples = 0.0
                accumulation_source_future_total = 0.0

                if global_step % args.checkpointing_steps == 0:
                    if args.checkpoints_total_limit is not None and accelerator.is_main_process:
                        checkpoints = [name for name in os.listdir(args.output_dir) if name.startswith("checkpoint-")]
                        checkpoints = sorted(checkpoints, key=lambda item: int(item.split("-")[1]))
                        if len(checkpoints) >= args.checkpoints_total_limit:
                            num_to_remove = len(checkpoints) - args.checkpoints_total_limit + 1
                            for checkpoint in checkpoints[:num_to_remove]:
                                shutil.rmtree(os.path.join(args.output_dir, checkpoint))

                    if distributed_type in {DistributedType.DEEPSPEED, DistributedType.FSDP} or accelerator.is_main_process:
                        save_path = os.path.join(args.output_dir, f"checkpoint-{global_step}")
                        accelerator.save_state(save_path)
                        logger.info("Saved state to %s", save_path)

                if args.validation_steps > 0 and global_step % args.validation_steps == 0:
                    transformer.eval()
                    text_encoder.to(accelerator.device, dtype=weight_dtype)
                    vae.to(accelerator.device, dtype=weight_dtype)
                    log_validation(
                        vae=vae,
                        text_encoder=text_encoder,
                        tokenizer=tokenizer,
                        transformer=transformer,
                        args=args,
                        config=config,
                        accelerator=accelerator,
                        weight_dtype=weight_dtype,
                        global_step=global_step,
                        scheduler_cls=FlowMatchEulerDiscreteScheduler,
                        is_compiled_module_fn=is_compiled_module,
                        lora_ema=lora_ema,
                    )
                    if args.low_vram:
                        text_encoder.to("cpu")
                        vae.to("cpu")
                    transformer.train()
            else:
                display_data_time = accumulation_data_time
                if accumulation_window_start is not None:
                    display_tokens_per_sec = accumulation_tokens / max(time.perf_counter() - accumulation_window_start, 1e-6)

            progress_bar.set_postfix(
                step_loss=f"{loss.detach().item():.4f}",
                lr=f"{lr_scheduler.get_last_lr()[0]:.2e}",
                data_t=f"{display_data_time:.3f}",
                toks_s=f"{display_tokens_per_sec:.1f}",
            )
            end_of_previous_iteration = time.perf_counter()

            if global_step >= args.max_train_steps:
                break

        if global_step >= args.max_train_steps:
            break

    accelerator.wait_for_everyone()
    if distributed_type in {DistributedType.DEEPSPEED, DistributedType.FSDP} or accelerator.is_main_process:
        save_path = os.path.join(args.output_dir, f"checkpoint-{global_step}")
        accelerator.save_state(save_path)
        logger.info("Saved final state to %s", save_path)
        if args.use_lora and lora_ema is not None and accelerator.is_main_process:
            ema_override_state = lora_ema.export_state_dict(
                getattr(unwrap_model(accelerator, transformer, is_compiled_module), LORA_MODULE_NAME),
                weight_dtype,
            )
            final_ema_state_dict = export_lora_state_dict(
                accelerator=accelerator,
                model=transformer,
                weight_dtype=weight_dtype,
                is_compiled_module_fn=is_compiled_module,
                override_state_dict=ema_override_state,
            )
            final_extra_state_dict = export_transformer_extra_state_dict(
                accelerator=accelerator,
                model=transformer,
                weight_dtype=weight_dtype,
                is_compiled_module_fn=is_compiled_module,
            )
            final_combined_state_dict = combine_videocof_checkpoint_state_dict(
                lora_state_dict=final_ema_state_dict,
                extra_state_dict=final_extra_state_dict,
            )
            save_file(final_combined_state_dict, os.path.join(args.output_dir, LORA_WEIGHTS_NAME), metadata={})
            save_file(final_combined_state_dict, os.path.join(args.output_dir, LORA_EMA_WEIGHTS_NAME), metadata={})
            logger.info("Exported EMA LoRA weights to %s", os.path.join(args.output_dir, LORA_WEIGHTS_NAME))

    accelerator.end_training()


if __name__ == "__main__":
    main()
