from typing import Sequence

import torch

TEMPORAL_INDEX_MODE_SHARED_SOURCE_GROUND = "shared_source_ground"
TEMPORAL_INDEX_MODE_DECOUPLED_MONOTONIC = "decoupled_monotonic"
TEMPORAL_INDEX_MODES = (
    TEMPORAL_INDEX_MODE_SHARED_SOURCE_GROUND,
    TEMPORAL_INDEX_MODE_DECOUPLED_MONOTONIC,
)

TRIPLET_ATTENTION_MODE_SOURCE_SELF_ONLY = "source_self_only"
TRIPLET_ATTENTION_MODE_FULL_SELF_ATTENTION = "full_self_attention"
TRIPLET_ATTENTION_MODES = (
    TRIPLET_ATTENTION_MODE_SOURCE_SELF_ONLY,
    TRIPLET_ATTENTION_MODE_FULL_SELF_ATTENTION,
)


def build_motion_transfer_temporal_indices(
    segment_frames: Sequence[int],
    segment_latent_lengths: Sequence[int],
    *,
    device,
    segment_gap: int = 0,
    temporal_index_mode: str = TEMPORAL_INDEX_MODE_SHARED_SOURCE_GROUND,
):
    if len(segment_frames) != len(segment_latent_lengths):
        raise ValueError(
            "segment_frames and segment_latent_lengths must have the same length for motion-transfer RoPE."
        )
    if temporal_index_mode not in TEMPORAL_INDEX_MODES:
        raise ValueError(
            f"Unsupported temporal_index_mode {temporal_index_mode!r}. Expected one of {TEMPORAL_INDEX_MODES}."
        )

    def sample_segment_indices(frame_count, latent_length, offset):
        if latent_length <= 1:
            return torch.full((1,), int(offset), dtype=torch.long, device=device)
        return torch.linspace(0, frame_count - 1, latent_length, device=device).round().long() + int(offset)

    if len(segment_frames) == 3:
        source_frames, ground_frames, target_frames = (int(value) for value in segment_frames)
        source_latent_length, ground_latent_length, target_latent_length = (
            int(value) for value in segment_latent_lengths
        )
        source_indices = sample_segment_indices(source_frames, source_latent_length, offset=0)

        if temporal_index_mode == TEMPORAL_INDEX_MODE_SHARED_SOURCE_GROUND:
            if source_latent_length != ground_latent_length:
                raise ValueError(
                    "Triplet motion-transfer RoPE requires source and ground latent lengths to match exactly "
                    f"so they can share temporal indices, got source={source_latent_length} and "
                    f"ground={ground_latent_length}."
                )
            ground_indices = source_indices.clone()
        else:
            ground_offset = int(source_indices.max().item()) + 1 + int(segment_gap)
            ground_indices = sample_segment_indices(ground_frames, ground_latent_length, offset=ground_offset)

        target_offset = int(ground_indices.max().item()) + 1 + int(segment_gap)
        target_indices = sample_segment_indices(target_frames, target_latent_length, offset=target_offset)
        return torch.cat([source_indices, ground_indices, target_indices], dim=0)

    indices = []
    offset = 0
    last_segment = len(segment_frames) - 1
    for segment_idx, (frame_count, latent_length) in enumerate(zip(segment_frames, segment_latent_lengths)):
        indices.append(sample_segment_indices(int(frame_count), int(latent_length), offset))
        offset += int(frame_count)
        if segment_idx < last_segment:
            offset += int(segment_gap)
    return torch.cat(indices, dim=0)
