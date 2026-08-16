import inspect
import math
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
from diffusers import FlowMatchEulerDiscreteScheduler
from diffusers.callbacks import MultiPipelineCallbacks, PipelineCallback
from diffusers.pipelines.pipeline_utils import DiffusionPipeline
from diffusers.utils import BaseOutput, logging, replace_example_docstring
from diffusers.utils.torch_utils import randn_tensor
from diffusers.video_processor import VideoProcessor

from ..models import (AutoencoderKLWan, AutoTokenizer,
                              WanT5EncoderModel, WanTransformer3DModel)
from ..utils.attention_qk_recorder import AttentionQKRecorder, build_attention_layout_metadata
from ..utils.fm_solvers import (FlowDPMSolverMultistepScheduler,
                                get_sampling_sigmas)
from ..utils.fm_solvers_unipc import FlowUniPCMultistepScheduler
from ..utils.triplet_ablation import (
    TEMPORAL_INDEX_MODE_SHARED_SOURCE_GROUND,
    TRIPLET_ATTENTION_MODE_SOURCE_SELF_ONLY,
    build_motion_transfer_temporal_indices,
)

logger = logging.get_logger(__name__)  # pylint: disable=invalid-name


def _prompt_embed_batch_size(prompt_embeds):
    if isinstance(prompt_embeds, list):
        return len(prompt_embeds)
    return prompt_embeds.shape[0]


def _patch_grid_dim(size: int, patch: int) -> int:
    if patch <= 0:
        raise ValueError(f"Patch size must be positive, got {patch}")
    if size < patch:
        raise ValueError(f"Input size {size} must be >= patch size {patch}")
    return ((int(size) - int(patch)) // int(patch)) + 1


EXAMPLE_DOC_STRING = """
    Examples:
        ```python
        pass
        ```
"""


# Copied from diffusers.pipelines.stable_diffusion.pipeline_stable_diffusion.retrieve_timesteps
def retrieve_timesteps(
    scheduler,
    num_inference_steps: Optional[int] = None,
    device: Optional[Union[str, torch.device]] = None,
    timesteps: Optional[List[int]] = None,
    sigmas: Optional[List[float]] = None,
    **kwargs,
):
    """
    Calls the scheduler's `set_timesteps` method and retrieves timesteps from the scheduler after the call. Handles
    custom timesteps. Any kwargs will be supplied to `scheduler.set_timesteps`.

    Args:
        scheduler (`SchedulerMixin`):
            The scheduler to get timesteps from.
        num_inference_steps (`int`):
            The number of diffusion steps used when generating samples with a pre-trained model. If used, `timesteps`
            must be `None`.
        device (`str` or `torch.device`, *optional*):
            The device to which the timesteps should be moved to. If `None`, the timesteps are not moved.
        timesteps (`List[int]`, *optional*):
            Custom timesteps used to override the timestep spacing strategy of the scheduler. If `timesteps` is passed,
            `num_inference_steps` and `sigmas` must be `None`.
        sigmas (`List[float]`, *optional*):
            Custom sigmas used to override the timestep spacing strategy of the scheduler. If `sigmas` is passed,
            `num_inference_steps` and `timesteps` must be `None`.

    Returns:
        `Tuple[torch.Tensor, int]`: A tuple where the first element is the timestep schedule from the scheduler and the
        second element is the number of inference steps.
    """
    if timesteps is not None and sigmas is not None:
        raise ValueError("Only one of `timesteps` or `sigmas` can be passed. Please choose one to set custom values")
    if timesteps is not None:
        accepts_timesteps = "timesteps" in set(inspect.signature(scheduler.set_timesteps).parameters.keys())
        if not accepts_timesteps:
            raise ValueError(
                f"The current scheduler class {scheduler.__class__}'s `set_timesteps` does not support custom"
                f" timestep schedules. Please check whether you are using the correct scheduler."
            )
        scheduler.set_timesteps(timesteps=timesteps, device=device, **kwargs)
        timesteps = scheduler.timesteps
        num_inference_steps = len(timesteps)
    elif sigmas is not None:
        accept_sigmas = "sigmas" in set(inspect.signature(scheduler.set_timesteps).parameters.keys())
        if not accept_sigmas:
            raise ValueError(
                f"The current scheduler class {scheduler.__class__}'s `set_timesteps` does not support custom"
                f" sigmas schedules. Please check whether you are using the correct scheduler."
            )
        scheduler.set_timesteps(sigmas=sigmas, device=device, **kwargs)
        timesteps = scheduler.timesteps
        num_inference_steps = len(timesteps)
    else:
        scheduler.set_timesteps(num_inference_steps, device=device, **kwargs)
        timesteps = scheduler.timesteps
    return timesteps, num_inference_steps


@dataclass
class WanPipelineOutput(BaseOutput):
    r"""
    Output class for Wan pipelines.

    Args:
        videos: full decoded video tensor
        ground_videos: decoded grounding segment (optional)
        edit_videos: decoded edited segment (optional)
    """

    videos: Optional[torch.Tensor] = None
    ground_videos: Optional[torch.Tensor] = None
    edit_videos: Optional[torch.Tensor] = None
    latents: Optional[torch.Tensor] = None
    source_latents: Optional[torch.Tensor] = None
    ground_latents: Optional[torch.Tensor] = None
    target_latents: Optional[torch.Tensor] = None
    attention_qk_dir: Optional[str] = None
    attention_qk_manifest: Optional[str] = None
    attention_qk_snapshot_count: int = 0


class WanPipeline(DiffusionPipeline):
    r"""
    Pipeline for text-to-video generation using Wan.

    This model inherits from [`DiffusionPipeline`]. Check the superclass documentation for the generic methods the
    library implements for all the pipelines (such as downloading or saving, running on a particular device, etc.)
    """

    _optional_components = []
    model_cpu_offload_seq = "text_encoder->transformer->vae"

    _callback_tensor_inputs = [
        "latents",
        "prompt_embeds",
        "negative_prompt_embeds",
    ]

    def __init__(
        self,
        tokenizer: AutoTokenizer,
        text_encoder: WanT5EncoderModel,
        vae: AutoencoderKLWan,
        transformer: WanTransformer3DModel,
        scheduler: FlowMatchEulerDiscreteScheduler,
    ):
        super().__init__()

        self.register_modules(
            tokenizer=tokenizer, text_encoder=text_encoder, vae=vae, transformer=transformer, scheduler=scheduler
        )
        self.video_processor = VideoProcessor(vae_scale_factor=self.vae.spatial_compression_ratio)

    @staticmethod
    def _module_device(module):
        for tensor in module.parameters():
            return tensor.device
        for tensor in module.buffers():
            return tensor.device
        return torch.device("cpu")

    @staticmethod
    def _move_module(module, *, device, dtype=None):
        kwargs = {"device": device}
        if dtype is not None:
            kwargs["dtype"] = dtype
        module.to(**kwargs)

    @staticmethod
    def _offload_module(module):
        hook = getattr(module, "_hf_hook", None)
        if hook is not None and hasattr(hook, "init_hook"):
            hook.init_hook(module)
            return
        module.to(device=torch.device("cpu"))

    def _offload_for_dit_sampling(self):
        if getattr(self, "_videocof_keep_models_loaded", False):
            return
        moved = False
        for module in (self.text_encoder, self.vae):
            if self._module_device(module).type != "cpu" or hasattr(module, "_hf_hook"):
                self._offload_module(module)
                moved = True
        if moved and torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _prepare_for_decode(self, device):
        if getattr(self, "_videocof_keep_models_loaded", False):
            for module in (self.transformer, self.vae):
                if not hasattr(module, "_hf_hook") and self._module_device(module) != device:
                    self._move_module(module, device=device, dtype=getattr(module, "dtype", None))
            return
        moved = False
        if self._module_device(self.transformer).type != "cpu" or hasattr(self.transformer, "_hf_hook"):
            self._offload_module(self.transformer)
            moved = True
        if not hasattr(self.vae, "_hf_hook") and self._module_device(self.vae) != device:
            self._move_module(self.vae, device=device, dtype=self.vae.dtype)
            moved = True
        if moved and torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _get_t5_prompt_embeds(
        self,
        prompt: Union[str, List[str]] = None,
        num_videos_per_prompt: int = 1,
        max_sequence_length: int = 512,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ):
        device = device or self._execution_device
        dtype = dtype or self.text_encoder.dtype

        prompt = [prompt] if isinstance(prompt, str) else prompt
        batch_size = len(prompt)

        text_inputs = self.tokenizer(
            prompt,
            padding="max_length",
            max_length=max_sequence_length,
            truncation=True,
            add_special_tokens=True,
            return_tensors="pt",
        )
        text_input_ids = text_inputs.input_ids
        prompt_attention_mask = text_inputs.attention_mask
        untruncated_ids = self.tokenizer(prompt, padding="longest", return_tensors="pt").input_ids

        if untruncated_ids.shape[-1] >= text_input_ids.shape[-1] and not torch.equal(text_input_ids, untruncated_ids):
            removed_text = self.tokenizer.batch_decode(untruncated_ids[:, max_sequence_length - 1 : -1])
            logger.warning(
                "The following part of your input was truncated because `max_sequence_length` is set to "
                f" {max_sequence_length} tokens: {removed_text}"
            )

        seq_lens = prompt_attention_mask.gt(0).sum(dim=1).long()
        prompt_embeds = self.text_encoder(text_input_ids.to(device), attention_mask=prompt_attention_mask.to(device))[0]
        prompt_embeds = prompt_embeds.to(dtype=dtype, device=device)

        # duplicate text embeddings for each generation per prompt, using mps friendly method
        _, seq_len, _ = prompt_embeds.shape
        prompt_embeds = prompt_embeds.repeat(1, num_videos_per_prompt, 1)
        prompt_embeds = prompt_embeds.view(batch_size * num_videos_per_prompt, seq_len, -1)

        return [u[:v] for u, v in zip(prompt_embeds, seq_lens)]

    def encode_prompt(
        self,
        prompt: Union[str, List[str]],
        negative_prompt: Optional[Union[str, List[str]]] = None,
        do_classifier_free_guidance: bool = True,
        num_videos_per_prompt: int = 1,
        prompt_embeds: Optional[torch.Tensor] = None,
        negative_prompt_embeds: Optional[torch.Tensor] = None,
        max_sequence_length: int = 512,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ):
        r"""
        Encodes the prompt into text encoder hidden states.

        Args:
            prompt (`str` or `List[str]`, *optional*):
                prompt to be encoded
            negative_prompt (`str` or `List[str]`, *optional*):
                The prompt or prompts not to guide the image generation. If not defined, one has to pass
                `negative_prompt_embeds` instead. Ignored when not using guidance (i.e., ignored if `guidance_scale` is
                less than `1`).
            do_classifier_free_guidance (`bool`, *optional*, defaults to `True`):
                Whether to use classifier free guidance or not.
            num_videos_per_prompt (`int`, *optional*, defaults to 1):
                Number of videos that should be generated per prompt. torch device to place the resulting embeddings on
            prompt_embeds (`torch.Tensor`, *optional*):
                Pre-generated text embeddings. Can be used to easily tweak text inputs, *e.g.* prompt weighting. If not
                provided, text embeddings will be generated from `prompt` input argument.
            negative_prompt_embeds (`torch.Tensor`, *optional*):
                Pre-generated negative text embeddings. Can be used to easily tweak text inputs, *e.g.* prompt
                weighting. If not provided, negative_prompt_embeds will be generated from `negative_prompt` input
                argument.
            device: (`torch.device`, *optional*):
                torch device
            dtype: (`torch.dtype`, *optional*):
                torch dtype
        """
        device = device or self._execution_device

        prompt = [prompt] if isinstance(prompt, str) else prompt
        if prompt is not None:
            batch_size = len(prompt)
        else:
            batch_size = _prompt_embed_batch_size(prompt_embeds)

        if prompt_embeds is None:
            prompt_embeds = self._get_t5_prompt_embeds(
                prompt=prompt,
                num_videos_per_prompt=num_videos_per_prompt,
                max_sequence_length=max_sequence_length,
                device=device,
                dtype=dtype,
            )

        if do_classifier_free_guidance and negative_prompt_embeds is None:
            negative_prompt = negative_prompt or ""
            negative_prompt = batch_size * [negative_prompt] if isinstance(negative_prompt, str) else negative_prompt

            if prompt is not None and type(prompt) is not type(negative_prompt):
                raise TypeError(
                    f"`negative_prompt` should be the same type to `prompt`, but got {type(negative_prompt)} !="
                    f" {type(prompt)}."
                )
            elif batch_size != len(negative_prompt):
                raise ValueError(
                    f"`negative_prompt`: {negative_prompt} has batch size {len(negative_prompt)}, but `prompt`:"
                    f" {prompt} has batch size {batch_size}. Please make sure that passed `negative_prompt` matches"
                    " the batch size of `prompt`."
                )

            negative_prompt_embeds = self._get_t5_prompt_embeds(
                prompt=negative_prompt,
                num_videos_per_prompt=num_videos_per_prompt,
                max_sequence_length=max_sequence_length,
                device=device,
                dtype=dtype,
            )

        return prompt_embeds, negative_prompt_embeds

    def prepare_latents(
        self, batch_size, num_channels_latents, num_frames, height, width, dtype, device, generator, latents=None
    ):
        if isinstance(generator, list) and len(generator) != batch_size:
            raise ValueError(
                f"You have passed a list of generators of length {len(generator)}, but requested an effective batch"
                f" size of {batch_size}. Make sure the batch size matches the length of the generators."
            )

        shape = (
            batch_size,
            num_channels_latents,
            (num_frames - 1) // self.vae.temporal_compression_ratio + 1,
            height // self.vae.spatial_compression_ratio,
            width // self.vae.spatial_compression_ratio,
        )

        if latents is None:
            latents = randn_tensor(shape, generator=generator, device=device, dtype=dtype)
        else:
            latents = latents.to(device)

        # scale the initial noise by the standard deviation required by the scheduler
        if hasattr(self.scheduler, "init_noise_sigma"):
            latents = latents * self.scheduler.init_noise_sigma
        return latents

    def prepare_video_latents(
        self,
        video: torch.Tensor,
        batch_size: int = 1,
        num_channels_latents: int = 16,
        height: int = 480,
        width: int = 832,
        dtype: torch.dtype = torch.float32,
        device: torch.device = None,
        generator: torch.Generator = None,
        condition_count: int = None,
        latents: torch.Tensor = None,
        timestep: torch.Tensor = None,
    ):

        video = video.to(device=device, dtype=dtype)
        num_latent_frames = (video.shape[2] - 1) // self.vae.temporal_compression_ratio + 1

        shape = (
            batch_size,
            num_channels_latents,
            num_latent_frames,
            height // self.vae.spatial_compression_ratio,
            width // self.vae.spatial_compression_ratio,
        )

        if latents is not None:
            return latents.to(device=device, dtype=dtype)

        video_latents = []
        print('video',video.shape)
        for i in range(video.shape[0]):
            # 假设 self.vae.encode 返回的是 (LatentDistribution, …)
            latent_dist = self.vae.encode(video[i : i + 1])[0]
            latent = latent_dist.mode()          # 直接取 mode，不做 mean/std
            video_latents.append(latent)
        init_latents = torch.cat(video_latents, dim=0)  # (B, C, T, H', W')
    
        # 再往前 condition_count 帧注入随机 noise
        noise = randn_tensor(shape, generator=generator, device=device, dtype=dtype)
        init_latents[:, :, condition_count:, :, :] = noise[:, :, condition_count:, :, :]

        # 现在可以正确调用 add_noise
        # init_latents[:, :, condition_count:, :, :] = self.scheduler.add_noise(
        #     init_latents[:, :, condition_count:, :, :], 
        #     noise[:, :, condition_count:, :, :], 
        #     timestep
        # )
        # print('init_latents shape',init_latents.shape)
        return init_latents

    def prepare_video_latents_new(
        self,
        video: torch.Tensor,
        batch_size: int = 1,
        num_channels_latents: int = 16,
        height: int = 480,
        width: int = 832,
        dtype: torch.dtype = torch.float32,
        device: torch.device = None,
        generator: torch.Generator = None,
        condition_count: int = None,
        latents: torch.Tensor = None,
        timestep: torch.Tensor = None,
    ):

        video = video.to(device=device, dtype=dtype)
        
        if latents is not None:
            return latents.to(device=device, dtype=dtype)

        video_latents = []
        print('video',video.shape)
        for i in range(video.shape[0]):
            # 假设 self.vae.encode 返回的是 (LatentDistribution, …)
            latent_dist = self.vae.encode(video[i : i + 1])[0]
            latent = latent_dist.mode()          # 直接取 mode，不做 mean/std
            video_latents.append(latent)
        org_latents = torch.cat(video_latents, dim=0)  # (B, C, T, H', W')
        print('org_latents',org_latents.shape)
        
        # 再往后 condition_count 帧注入随机 noise，shape和org_latents一样
        noise = randn_tensor(org_latents.shape, generator=generator, device=device, dtype=dtype)
        print('noise',noise.shape)
        init_latents = torch.cat([org_latents, noise], dim=2)
        print('init_latents',init_latents.shape)
        return init_latents


    def prepare_cot_video_latents(
        self,
        video: torch.Tensor,
        reasoning_latent_count: int = 1,
        batch_size: int = 1,
        num_channels_latents: int = 16,
        height: int = 480,
        width: int = 832,
        dtype: torch.dtype = torch.float32,
        device: torch.device = None,
        generator: torch.Generator = None,
        condition_count: int = None,
        latents: torch.Tensor = None,
        timestep: torch.Tensor = None,
    ):

        video = video.to(device=device, dtype=dtype)
        
        if latents is not None:
            return latents.to(device=device, dtype=dtype)

        video_latents = []
        #print('video',video.shape)
        for i in range(video.shape[0]):
            # 假设 self.vae.encode 返回的是 (LatentDistribution, …)
            latent_dist = self.vae.encode(video[i : i + 1])[0]
            latent = latent_dist.mode()          # 直接取 mode，不做 mean/std
            video_latents.append(latent)
        org_latents = torch.cat(video_latents, dim=0)  # (B, C, T, H', W')
        print('org_latents',org_latents.shape)
        batch_size, num_channels_latents, num_frames_latent, height_latent, width_latent = org_latents.shape
        tgt_frames = num_frames_latent + reasoning_latent_count
        noise_latents_shape = (batch_size, num_channels_latents, tgt_frames, height_latent, width_latent)
        # 再往后 condition_count 帧注入随机 noise，shape和org_latents一样
        noise = randn_tensor(noise_latents_shape, generator=generator, device=device, dtype=dtype)
        print('noise',noise.shape)
        init_latents = torch.cat([org_latents, noise], dim=2)
        print('init_latents',init_latents.shape)
        return init_latents

    @staticmethod
    def build_motion_transfer_temporal_indices(
        segment_frames,
        segment_latent_lengths,
        device,
        segment_gap=0,
        temporal_index_mode=TEMPORAL_INDEX_MODE_SHARED_SOURCE_GROUND,
    ):
        return build_motion_transfer_temporal_indices(
            segment_frames,
            segment_latent_lengths,
            device=device,
            segment_gap=segment_gap,
            temporal_index_mode=temporal_index_mode,
        )

    def prepare_motion_transfer_latents(
        self,
        video: torch.Tensor,
        other_first_frame: Optional[torch.Tensor],
        ground_latent_count: int,
        target_latent_count: int,
        source_condition_latent_count: Optional[int],
        dtype: torch.dtype,
        device: torch.device,
        generator: Optional[Union[torch.Generator, List[torch.Generator]]],
        latents: Optional[torch.Tensor] = None,
    ):
        video = video.to(device=device, dtype=dtype)

        if latents is not None:
            return latents.to(device=device, dtype=dtype)

        source_latents = []
        for i in range(video.shape[0]):
            latent_dist = self.vae.encode(video[i : i + 1])[0]
            source_latents.append(latent_dist.mode())
        source_latents = torch.cat(source_latents, dim=0)

        batch_size, num_channels_latents, source_latent_count, height_latent, width_latent = source_latents.shape
        if source_condition_latent_count is None:
            source_condition_latent_count = source_latent_count
        else:
            source_condition_latent_count = max(1, min(int(source_condition_latent_count), source_latent_count))
        if source_condition_latent_count < source_latent_count:
            source_tail_noise = randn_tensor(
                (
                    batch_size,
                    num_channels_latents,
                    source_latent_count - source_condition_latent_count,
                    height_latent,
                    width_latent,
                ),
                generator=generator,
                device=device,
                dtype=dtype,
            )
            source_latents = torch.cat(
                [source_latents[:, :, :source_condition_latent_count], source_tail_noise],
                dim=2,
            )

        ground_noise = randn_tensor(
            (batch_size, num_channels_latents, ground_latent_count, height_latent, width_latent),
            generator=generator,
            device=device,
            dtype=dtype,
        )

        if other_first_frame is not None:
            if other_first_frame.dim() == 4:
                other_first_frame = other_first_frame.unsqueeze(2)
            other_first_frame = other_first_frame.to(device=device, dtype=dtype)
            first_frame_latents = []
            for i in range(other_first_frame.shape[0]):
                latent_dist = self.vae.encode(other_first_frame[i : i + 1])[0]
                first_frame_latents.append(latent_dist.mode())
            first_frame_latents = torch.cat(first_frame_latents, dim=0)
        else:
            first_frame_latents = randn_tensor(
                (batch_size, num_channels_latents, 1, height_latent, width_latent),
                generator=generator,
                device=device,
                dtype=dtype,
            )

        target_noise_count = max(target_latent_count - first_frame_latents.shape[2], 0)
        if target_noise_count > 0:
            target_noise = randn_tensor(
                (batch_size, num_channels_latents, target_noise_count, height_latent, width_latent),
                generator=generator,
                device=device,
                dtype=dtype,
            )
            target_latents = torch.cat([first_frame_latents, target_noise], dim=2)
        else:
            target_latents = first_frame_latents[:, :, :target_latent_count]

        return torch.cat([source_latents, ground_noise, target_latents], dim=2)



    def decode_latents(self, latents: torch.Tensor) -> torch.Tensor:
        frames = self.vae.decode(latents.to(self.vae.dtype)).sample
        frames = (frames / 2 + 0.5).clamp(0, 1)
        # we always cast to float32 as this does not cause significant overhead and is compatible with bfloa16
        frames = frames.cpu().float().numpy()
        return frames

    # Copied from diffusers.pipelines.stable_diffusion.pipeline_stable_diffusion.StableDiffusionPipeline.prepare_extra_step_kwargs
    def prepare_extra_step_kwargs(self, generator, eta):
        # prepare extra kwargs for the scheduler step, since not all schedulers have the same signature
        # eta (η) is only used with the DDIMScheduler, it will be ignored for other schedulers.
        # eta corresponds to η in DDIM paper: https://arxiv.org/abs/2010.02502
        # and should be between [0, 1]

        accepts_eta = "eta" in set(inspect.signature(self.scheduler.step).parameters.keys())
        extra_step_kwargs = {}
        if accepts_eta:
            extra_step_kwargs["eta"] = eta

        # check if the scheduler accepts generator
        accepts_generator = "generator" in set(inspect.signature(self.scheduler.step).parameters.keys())
        if accepts_generator:
            extra_step_kwargs["generator"] = generator
        return extra_step_kwargs

    # Copied from diffusers.pipelines.latte.pipeline_latte.LattePipeline.check_inputs
    def check_inputs(
        self,
        prompt,
        height,
        width,
        negative_prompt,
        callback_on_step_end_tensor_inputs,
        prompt_embeds=None,
        negative_prompt_embeds=None,
    ):
        if height % 8 != 0 or width % 8 != 0:
            raise ValueError(f"`height` and `width` have to be divisible by 8 but are {height} and {width}.")

        if callback_on_step_end_tensor_inputs is not None and not all(
            k in self._callback_tensor_inputs for k in callback_on_step_end_tensor_inputs
        ):
            raise ValueError(
                f"`callback_on_step_end_tensor_inputs` has to be in {self._callback_tensor_inputs}, but found {[k for k in callback_on_step_end_tensor_inputs if k not in self._callback_tensor_inputs]}"
            )
        if prompt is not None and prompt_embeds is not None:
            raise ValueError(
                f"Cannot forward both `prompt`: {prompt} and `prompt_embeds`: {prompt_embeds}. Please make sure to"
                " only forward one of the two."
            )
        elif prompt is None and prompt_embeds is None:
            raise ValueError(
                "Provide either `prompt` or `prompt_embeds`. Cannot leave both `prompt` and `prompt_embeds` undefined."
            )
        elif prompt is not None and (not isinstance(prompt, str) and not isinstance(prompt, list)):
            raise ValueError(f"`prompt` has to be of type `str` or `list` but is {type(prompt)}")

        if prompt is not None and negative_prompt_embeds is not None:
            raise ValueError(
                f"Cannot forward both `prompt`: {prompt} and `negative_prompt_embeds`:"
                f" {negative_prompt_embeds}. Please make sure to only forward one of the two."
            )

        if negative_prompt is not None and negative_prompt_embeds is not None:
            raise ValueError(
                f"Cannot forward both `negative_prompt`: {negative_prompt} and `negative_prompt_embeds`:"
                f" {negative_prompt_embeds}. Please make sure to only forward one of the two."
            )

        if prompt_embeds is not None and negative_prompt_embeds is not None:
            if isinstance(prompt_embeds, list) or isinstance(negative_prompt_embeds, list):
                if not isinstance(prompt_embeds, list) or not isinstance(negative_prompt_embeds, list):
                    raise ValueError(
                        "`prompt_embeds` and `negative_prompt_embeds` must both be lists or both be tensors when "
                        "passed directly."
                    )
                if len(prompt_embeds) != len(negative_prompt_embeds):
                    raise ValueError(
                        "`prompt_embeds` and `negative_prompt_embeds` must have the same batch size when passed "
                        f"directly, but got {len(prompt_embeds)} != {len(negative_prompt_embeds)}."
                    )
            elif prompt_embeds.shape != negative_prompt_embeds.shape:
                raise ValueError(
                    "`prompt_embeds` and `negative_prompt_embeds` must have the same shape when passed directly, but"
                    f" got: `prompt_embeds` {prompt_embeds.shape} != `negative_prompt_embeds`"
                    f" {negative_prompt_embeds.shape}."
                )

    @property
    def guidance_scale(self):
        return self._guidance_scale

    @property
    def num_timesteps(self):
        return self._num_timesteps

    @property
    def attention_kwargs(self):
        return self._attention_kwargs

    @property
    def interrupt(self):
        return self._interrupt

    @torch.no_grad()
    @replace_example_docstring(EXAMPLE_DOC_STRING)
    def __call__(
        self,
        video: Union[torch.FloatTensor] = None,
        other_first_frame: Optional[torch.FloatTensor] = None,
        prompt: Optional[Union[str, List[str]]] = None,
        negative_prompt: Optional[Union[str, List[str]]] = None,
        height: int = 480,
        width: int = 720,
        num_frames: int = 75,
        source_frames: int = 25,
        reasoning_frames: int = 25,
        num_inference_steps: int = 50,
        timesteps: Optional[List[int]] = None,
        guidance_scale: float = 6,
        num_videos_per_prompt: int = 1,
        eta: float = 0.0,
        generator: Optional[Union[torch.Generator, List[torch.Generator]]] = None,
        latents: Optional[torch.FloatTensor] = None,
        prompt_embeds: Optional[torch.FloatTensor] = None,
        negative_prompt_embeds: Optional[torch.FloatTensor] = None,
        output_type: str = "numpy",
        return_dict: bool = False,
        callback_on_step_end: Optional[
            Union[Callable[[int, int, Dict], None], PipelineCallback, MultiPipelineCallbacks]
        ] = None,
        attention_kwargs: Optional[Dict[str, Any]] = None,
        callback_on_step_end_tensor_inputs: List[str] = ["latents"],
        max_sequence_length: int = 512,
        comfyui_progressbar: bool = False,
        shift: int = 5,
        repeat_rope: bool = True,
        cot: bool = False,
        rope_segment_gap: int = 3,
        use_motion_transfer_temporal_positions: bool = False,
        motion_transfer_temporal_index_mode: str = TEMPORAL_INDEX_MODE_SHARED_SOURCE_GROUND,
        future_prediction_mode: bool = False,
        source_condition_latents: int = 4,
        include_source_in_cot_output: bool = False,
        triplet_attention_mode: str = TRIPLET_ATTENTION_MODE_SOURCE_SELF_ONLY,
        no_flow_reasoning: bool = False,
        attention_qk_config: Optional[Dict[str, Any]] = None,
    ) -> Union[WanPipelineOutput, Tuple]:
        """
        Function invoked when calling the pipeline for generation.
        Args:

        Examples:

        Returns:

        """

        if isinstance(callback_on_step_end, (PipelineCallback, MultiPipelineCallbacks)):
            callback_on_step_end_tensor_inputs = callback_on_step_end.tensor_inputs
        num_videos_per_prompt = 1

        # 1. Check inputs. Raise error if not correct
        self.check_inputs(
            prompt,
            height,
            width,
            negative_prompt,
            callback_on_step_end_tensor_inputs,
            prompt_embeds,
            negative_prompt_embeds,
        )
        self._guidance_scale = guidance_scale
        self._attention_kwargs = attention_kwargs
        self._interrupt = False

        # 2. Default call parameters
        if prompt is not None and isinstance(prompt, str):
            batch_size = 1
        elif prompt is not None and isinstance(prompt, list):
            batch_size = len(prompt)
        else:
            batch_size = _prompt_embed_batch_size(prompt_embeds)

        device = self._execution_device
        weight_dtype = self.text_encoder.dtype

        # here `guidance_scale` is defined analog to the guidance weight `w` of equation (2)
        # of the Imagen paper: https://arxiv.org/pdf/2205.11487.pdf . `guidance_scale = 1`
        # corresponds to doing no classifier free guidance.
        do_classifier_free_guidance = guidance_scale > 1.0

        # 3. Encode input prompt
        prompt_embeds, negative_prompt_embeds = self.encode_prompt(
            prompt,
            negative_prompt,
            do_classifier_free_guidance,
            num_videos_per_prompt=num_videos_per_prompt,
            prompt_embeds=prompt_embeds,
            negative_prompt_embeds=negative_prompt_embeds,
            max_sequence_length=max_sequence_length,
            device=device,
        )
        if do_classifier_free_guidance:
            in_prompt_embeds = negative_prompt_embeds + prompt_embeds
        else:
            in_prompt_embeds = prompt_embeds

        # 4. Prepare timesteps
        if isinstance(self.scheduler, FlowMatchEulerDiscreteScheduler):
            timesteps, num_inference_steps = retrieve_timesteps(self.scheduler, num_inference_steps, device, timesteps, mu=1)
        elif isinstance(self.scheduler, FlowUniPCMultistepScheduler):
            self.scheduler.set_timesteps(num_inference_steps, device=device, shift=shift)
            timesteps = self.scheduler.timesteps
        elif isinstance(self.scheduler, FlowDPMSolverMultistepScheduler):
            sampling_sigmas = get_sampling_sigmas(num_inference_steps, shift)
            timesteps, _ = retrieve_timesteps(
                self.scheduler,
                device=device,
                sigmas=sampling_sigmas)
        else:
            timesteps, num_inference_steps = retrieve_timesteps(self.scheduler, num_inference_steps, device, timesteps)
        self._num_timesteps = len(timesteps)
        if comfyui_progressbar:
            from comfy.utils import ProgressBar
            pbar = ProgressBar(num_inference_steps + 1)

        # compute latent source length consistent with training: (F-1)//ratio + 1, or 1 when F==1
        compression_ratio = getattr(self.vae, "temporal_compression_ratio", 4)
        condition_count = 1 if source_frames == 1 else (source_frames - 1) // compression_ratio + 1
        target_frames = max(num_frames - source_frames - reasoning_frames, 1)
        target_latent_count = 1 if target_frames <= 1 else (target_frames - 1) // compression_ratio + 1

        # 5. Prepare latents (unified across org/repeat/cot)
        latent_channels = self.transformer.config.in_channels
        motion_transfer_temporal_positions = None
        other_anchor_slice = None
        ground_latent_count = 0
        if cot:
            # latent grounding segment length from pixel-space reasoning_frames (used only when cot=True)
            ground_latent_count = 0 if reasoning_frames == 0 else (1 if reasoning_frames <= 1 else (reasoning_frames - 1) // compression_ratio + 1)
            if other_first_frame is not None:
                source_condition_latent_count = condition_count if not future_prediction_mode else source_condition_latents
                latents = self.prepare_motion_transfer_latents(
                    video=video,
                    other_first_frame=other_first_frame,
                    ground_latent_count=ground_latent_count,
                    target_latent_count=target_latent_count,
                    source_condition_latent_count=source_condition_latent_count,
                    dtype=weight_dtype,
                    device=device,
                    generator=generator,
                    latents=latents,
                )
                anchor_start = condition_count + ground_latent_count
                other_anchor_slice = slice(anchor_start, min(anchor_start + 1, anchor_start + target_latent_count))
            else:
                latents = self.prepare_cot_video_latents(
                    video,
                    ground_latent_count,
                    batch_size,
                    latent_channels,
                    height,
                    width,
                    weight_dtype,
                    device,
                    generator,
                    condition_count,
                    latents,
                )
            if use_motion_transfer_temporal_positions:
                if ground_latent_count > 0:
                    seg_frames = (source_frames, reasoning_frames, target_frames)
                    seg_latent_lengths = (condition_count, ground_latent_count, target_latent_count)
                else:
                    seg_frames = (source_frames, target_frames)
                    seg_latent_lengths = (condition_count, target_latent_count)
                motion_transfer_temporal_positions = self.build_motion_transfer_temporal_indices(
                    segment_frames=seg_frames,
                    segment_latent_lengths=seg_latent_lengths,
                    device=device,
                    segment_gap=rope_segment_gap,
                    temporal_index_mode=motion_transfer_temporal_index_mode,
                )
        elif repeat_rope:
            latents = self.prepare_video_latents_new(
                video,
                batch_size,
                latent_channels,
                height,
                width,
                weight_dtype,
                device,
                generator,
                condition_count,
                latents,
            )
        else:
            latents = self.prepare_video_latents_new(
                video,
                batch_size,
                latent_channels,
                height,
                width,
                weight_dtype,
                device,
                generator,
                condition_count,
                latents,
            )
        if comfyui_progressbar:
            pbar.update(1)

        # 6. Prepare extra step kwargs. TODO: Logic should ideally just be moved out of the pipeline
        extra_step_kwargs = self.prepare_extra_step_kwargs(generator, eta)

        # Get actual latent dimensions (consistent with training)
        #print('latents',latents.shape)
        bsz, channel, actual_num_frames, actual_height, actual_width = latents.size()
        target_shape = (self.vae.latent_channels, actual_num_frames, actual_height, actual_width)
        #print('target_shape',target_shape)
        seq_len = math.ceil((target_shape[2] * target_shape[3]) / (self.transformer.config.patch_size[1] * self.transformer.config.patch_size[2]) * target_shape[1]) 

        self._offload_for_dit_sampling()

        attention_qk_dir = None
        attention_qk_manifest = None
        attention_qk_snapshot_count = 0
        attention_recorder = None
        self.transformer.attention_qk_recorder = None
        if attention_qk_config is not None and attention_qk_config.get("enabled", True):
            if batch_size != 1:
                raise ValueError("Attention Q/K dumping currently supports exactly one sample per run.")
            if self.transformer.sp_world_size > 1:
                raise NotImplementedError(
                    "Attention Q/K dumping does not support sequence-parallel self-attention overrides."
                )

            patch_size = tuple(int(value) for value in self.transformer.config.patch_size)
            token_grid_size = [
                _patch_grid_dim(actual_num_frames, patch_size[0]),
                _patch_grid_dim(actual_height, patch_size[1]),
                _patch_grid_dim(actual_width, patch_size[2]),
            ]
            source_condition_latent_count = (
                condition_count if not future_prediction_mode else min(source_condition_latents, condition_count)
            )
            frame_split_indices_meta = None
            ground_frame_indices_meta = None
            temporal_position_indices_meta = None
            if (repeat_rope or cot) and video is not None:
                frame_split_indices_meta = [int(condition_count)]
                if cot and ground_latent_count > 0:
                    ground_frame_indices_meta = [[int(condition_count), int(condition_count + ground_latent_count)]]
            if motion_transfer_temporal_positions is not None:
                temporal_position_indices_meta = motion_transfer_temporal_positions.detach().cpu().tolist()

            token_layout, segment_metadata = build_attention_layout_metadata(
                token_grid_size,
                condition_count=condition_count,
                ground_latent_count=ground_latent_count,
                target_latent_count=target_latent_count,
                source_condition_latent_count=source_condition_latent_count,
                patch_size=patch_size,
                frame_split_index=frame_split_indices_meta[0] if frame_split_indices_meta else None,
                ground_frame_index=tuple(ground_frame_indices_meta[0]) if ground_frame_indices_meta else None,
                temporal_position_indices=temporal_position_indices_meta,
            )

            attention_qk_dir = str(attention_qk_config["output_dir"])
            attention_recorder = AttentionQKRecorder(
                attention_qk_dir,
                steps=attention_qk_config["steps"],
                layers=attention_qk_config["layers"],
                run_metadata={
                    "sample_id": attention_qk_config.get("sample_id"),
                    "latent_shape": [int(channel), int(actual_num_frames), int(actual_height), int(actual_width)],
                    "latent_frame_count": int(actual_num_frames),
                    "latent_spatial_size": [int(actual_height), int(actual_width)],
                    "patch_size": list(patch_size),
                    "condition_count": int(condition_count),
                    "source_condition_latent_count": int(source_condition_latent_count),
                    "ground_latent_count": int(ground_latent_count),
                    "target_latent_count": int(target_latent_count),
                    "frame_split_indices": frame_split_indices_meta,
                    "ground_frame_indices": ground_frame_indices_meta,
                    "temporal_position_indices": temporal_position_indices_meta,
                    "ablation_settings": {
                        "use_motion_transfer_temporal_positions": bool(use_motion_transfer_temporal_positions),
                        "motion_transfer_temporal_index_mode": motion_transfer_temporal_index_mode,
                        "triplet_attention_mode": triplet_attention_mode,
                        "no_flow_reasoning": bool(no_flow_reasoning),
                        "rope_segment_gap": int(rope_segment_gap),
                    },
                    "token_layout": token_layout,
                    "segment_metadata": segment_metadata,
                },
                sample_index=0,
                base_batch_size=batch_size,
                cfg_enabled=do_classifier_free_guidance,
            )
            self.transformer.attention_qk_recorder = attention_recorder

        result_video = None
        ground_video = None
        edit_video = None
        source_latents = None
        ground_latents = None
        target_latents = None

        try:
            # 7. Denoising loop
            num_warmup_steps = max(len(timesteps) - num_inference_steps * self.scheduler.order, 0)
            self.transformer.num_inference_steps = num_inference_steps
            with self.progress_bar(total=num_inference_steps) as progress_bar:
                for i, t in enumerate(timesteps):
                    self.transformer.current_steps = i
                    if attention_recorder is not None:
                        attention_recorder.set_step(i, t)

                    if self.interrupt:
                        continue

                    latent_model_input = torch.cat([latents] * 2) if do_classifier_free_guidance else latents
                    if hasattr(self.scheduler, "scale_model_input"):
                        latent_model_input = self.scheduler.scale_model_input(latent_model_input, t)

                    # broadcast to batch dimension in a way that's compatible with ONNX/Core ML
                    timestep = t.expand(latent_model_input.shape[0])

                    # predict noise model_output
                    active_device = latent_model_input.device if latent_model_input.device.type == "cuda" else device
                    autocast_context = (
                        torch.amp.autocast("cuda", dtype=weight_dtype)
                        if torch.cuda.is_available()
                        else nullcontext()
                    )
                    device_context = (
                        torch.cuda.device(device=active_device)
                        if active_device.type == "cuda"
                        else nullcontext()
                    )
                    with autocast_context, device_context:
                        # frame_split_indices enables repeat temporal RoPE for paired (src+tgt) inputs
                        frame_split_indices = None
                        ground_frame_indices = None
                        temporal_position_indices = None
                        if (repeat_rope or cot) and video is not None:
                            frame_split_indices = [condition_count] * latent_model_input.shape[0]
                            if cot and ground_latent_count > 0:
                                ground_frame_indices = [
                                    (condition_count, condition_count + ground_latent_count)
                                ] * latent_model_input.shape[0]
                        if motion_transfer_temporal_positions is not None:
                            temporal_position_indices = motion_transfer_temporal_positions.unsqueeze(0).expand(
                                latent_model_input.shape[0], -1
                            )
                        noise_pred = self.transformer(
                            x=latent_model_input,
                            context=in_prompt_embeds,
                            t=timestep,
                            seq_len=seq_len,
                            frame_split_indices=frame_split_indices,
                            ground_frame_indices=ground_frame_indices,
                            temporal_position_indices=temporal_position_indices,
                            triplet_attention_mode=triplet_attention_mode,
                        )

                    # perform guidance
                    if do_classifier_free_guidance:
                        noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
                        noise_pred = noise_pred_uncond + self.guidance_scale * (noise_pred_text - noise_pred_uncond)

                    ######source video no noise pred################
                    source_condition_latent_count = (
                        condition_count if not future_prediction_mode else min(source_condition_latents, condition_count)
                    )
                    noise_pred[:, :, :source_condition_latent_count] = 0
                    if other_anchor_slice is not None and other_anchor_slice.stop > other_anchor_slice.start:
                        noise_pred[:, :, other_anchor_slice] = 0
                    ######source video no noise pred################

                    # compute the previous noisy sample x_t -> x_t-1
                    latents = self.scheduler.step(noise_pred, t, latents, **extra_step_kwargs, return_dict=False)[0]

                    if callback_on_step_end is not None:
                        callback_kwargs = {}
                        for k in callback_on_step_end_tensor_inputs:
                            callback_kwargs[k] = locals()[k]
                        callback_outputs = callback_on_step_end(self, i, t, callback_kwargs)

                        latents = callback_outputs.pop("latents", latents)
                        prompt_embeds = callback_outputs.pop("prompt_embeds", prompt_embeds)
                        negative_prompt_embeds = callback_outputs.pop("negative_prompt_embeds", negative_prompt_embeds)

                    if i == len(timesteps) - 1 or ((i + 1) > num_warmup_steps and (i + 1) % self.scheduler.order == 0):
                        progress_bar.update()
                    if comfyui_progressbar:
                        pbar.update(1)

            # Optionally decode outputs. For cot=True, segment into src/ground/edit; otherwise decode whole latents
            self._prepare_for_decode(device)
            if cot:
                ground_start = condition_count
                ground_end = condition_count + ground_latent_count
                source_latents = latents[:, :, :ground_start] if ground_start > 0 else None
                ground_latents = (
                    latents[:, :, ground_start:ground_end]
                    if ground_end > ground_start and ground_start < latents.shape[2]
                    else None
                )
                target_latents = latents[:, :, ground_end:] if ground_end < latents.shape[2] else None
                if output_type == "numpy":
                    parts = []
                    if include_source_in_cot_output and source_latents is not None and source_latents.shape[2] > 0:
                        parts.append(self.decode_latents(source_latents))
                    if ground_latents is not None and ground_latents.shape[2] > 0:
                        ground_video = self.decode_latents(ground_latents)
                        parts.append(ground_video)
                    if target_latents is not None and target_latents.shape[2] > 0:
                        edit_video = self.decode_latents(target_latents)
                        parts.append(edit_video)
                    result_video = np.concatenate(parts, axis=2)
            else:
                # org/repeat: split by condition_count -> src + edit, then temporal concat
                source_latents = latents[:, :, :condition_count] if condition_count > 0 else None
                target_latents = latents[:, :, condition_count:] if condition_count < latents.shape[2] else None
                if output_type == "numpy":
                    ## only decode edit video
                    if target_latents is not None and target_latents.shape[2] > 0:
                        edit_video = self.decode_latents(target_latents)
                    result_video = edit_video
        finally:
            if attention_recorder is not None:
                attention_qk_manifest = attention_recorder.flush_manifest()
                attention_qk_snapshot_count = len(attention_recorder.snapshots)
            self.transformer.attention_qk_recorder = None

        # Keep fully-loaded inference pipelines resident across samples.
        if not getattr(self, "_videocof_keep_models_loaded", False):
            self.maybe_free_model_hooks()

        if not return_dict:
            if result_video is not None and isinstance(result_video, np.ndarray):
                result_video = torch.from_numpy(result_video)
            if ground_video is not None and isinstance(ground_video, np.ndarray):
                ground_video = torch.from_numpy(ground_video)
            if edit_video is not None and isinstance(edit_video, np.ndarray):
                edit_video = torch.from_numpy(edit_video)

        return WanPipelineOutput(
            videos=result_video,
            ground_videos=ground_video,
            edit_videos=edit_video,
            latents=latents,
            source_latents=source_latents,
            ground_latents=ground_latents,
            target_latents=target_latents,
            attention_qk_dir=attention_qk_dir,
            attention_qk_manifest=attention_qk_manifest,
            attention_qk_snapshot_count=attention_qk_snapshot_count,
        )
