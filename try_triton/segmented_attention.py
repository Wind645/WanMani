from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import torch

try:
    import flash_attn_interface  # type: ignore
    FLASH_ATTN_3_AVAILABLE = True
except ModuleNotFoundError:
    flash_attn_interface = None
    FLASH_ATTN_3_AVAILABLE = False

try:
    import flash_attn  # type: ignore
    FLASH_ATTN_2_AVAILABLE = True
except ModuleNotFoundError:
    flash_attn = None
    FLASH_ATTN_2_AVAILABLE = False


@dataclass(frozen=True)
class _Segment:
    batch_idx: int
    q_start: int
    q_end: int
    kv_end: int

    @property
    def q_len(self) -> int:
        return self.q_end - self.q_start


def _as_long_tensor(values, *, device=None) -> torch.Tensor:
    if torch.is_tensor(values):
        return values.to(device=device, dtype=torch.long)
    return torch.tensor(list(values), device=device, dtype=torch.long)


def _resolve_triplet_frame_spans(total_frames: int, frame_split_index, ground_frame_index):
    if frame_split_index is None or ground_frame_index is None:
        return None

    source_end = int(frame_split_index)
    ground_start, ground_end = (int(value) for value in ground_frame_index)
    if ground_start != source_end:
        raise ValueError(
            "Triplet segment metadata is inconsistent: ground segment must start exactly at the source split, "
            f"got source_end={source_end} and ground_start={ground_start}."
        )
    if not (0 <= source_end <= ground_end <= int(total_frames)):
        raise ValueError(
            "Triplet segment metadata is out of range for the current latent grid: "
            f"source_end={source_end}, ground_end={ground_end}, total_frames={int(total_frames)}."
        )
    return source_end, ground_end - ground_start, int(total_frames) - ground_end


def build_source_self_only_segment_metadata(
    seq_lens,
    grid_sizes,
    frame_split_indices=None,
    ground_frame_indices=None,
):
    if frame_split_indices is None or ground_frame_indices is None:
        return None

    seq_lens = _as_long_tensor(seq_lens)
    grid_sizes = _as_long_tensor(grid_sizes, device=seq_lens.device)
    src_token_ends = torch.zeros_like(seq_lens)

    for sample_idx, (frame_count, grid_h, grid_w) in enumerate(grid_sizes.tolist()):
        if sample_idx >= len(frame_split_indices) or sample_idx >= len(ground_frame_indices):
            raise ValueError("frame_split_indices and ground_frame_indices must match batch size.")

        valid_len = int(seq_lens[sample_idx].item())
        triplet_spans = _resolve_triplet_frame_spans(
            int(frame_count),
            frame_split_indices[sample_idx],
            ground_frame_indices[sample_idx],
        )
        if triplet_spans is None:
            continue

        source_frames, _, _ = triplet_spans
        tokens_per_frame = int(grid_h * grid_w)
        source_token_end = int(source_frames * tokens_per_frame)
        total_token_count = int(frame_count * tokens_per_frame)

        if total_token_count != valid_len:
            raise ValueError(
                "Triplet self-attention mask expects seq_lens to match the latent token grid, "
                f"got seq_len={valid_len} and frame_count*H*W={total_token_count}."
            )
        if source_token_end > valid_len:
            raise ValueError(
                "Triplet source token span exceeds the available token count, "
                f"got source_token_end={source_token_end} and seq_len={valid_len}."
            )

        src_token_ends[sample_idx] = source_token_end

    return src_token_ends


def build_source_self_only_dense_mask(
    seq_lens,
    src_token_ends,
    max_seq_len: Optional[int] = None,
    device: Optional[torch.device] = None,
):
    if src_token_ends is None:
        return None

    seq_lens = _as_long_tensor(seq_lens, device=device)
    src_token_ends = _as_long_tensor(src_token_ends, device=seq_lens.device)

    if max_seq_len is None:
        max_seq_len = int(seq_lens.max().item()) if seq_lens.numel() > 0 else 0
    if device is None:
        device = seq_lens.device

    batch_size = int(seq_lens.shape[0])
    mask = torch.zeros((batch_size, 1, max_seq_len, max_seq_len), dtype=torch.bool, device=device)

    for sample_idx in range(batch_size):
        valid_len = int(seq_lens[sample_idx].item())
        if valid_len <= 0:
            continue

        mask[sample_idx, 0, :, :valid_len] = True
        source_token_end = int(src_token_ends[sample_idx].item())
        if source_token_end > valid_len:
            raise ValueError(
                "source token end exceeds available sequence length, "
                f"got source_token_end={source_token_end} and seq_len={valid_len}."
            )
        if source_token_end > 0:
            mask[sample_idx, 0, :source_token_end, :valid_len] = False
            mask[sample_idx, 0, :source_token_end, :source_token_end] = True

    return mask


def _sdpa(q, k, v, *, attn_mask=None):
    kwargs = {"dropout_p": 0.0, "is_causal": False}
    if attn_mask is not None:
        kwargs["attn_mask"] = attn_mask
    return torch.nn.functional.scaled_dot_product_attention(q, k, v, **kwargs)


def segmented_attention_dense_reference(q, k, v, seq_lens, src_token_ends):
    mask = build_source_self_only_dense_mask(
        seq_lens,
        src_token_ends,
        max_seq_len=q.shape[1],
        device=q.device,
    )
    return _sdpa(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=mask).transpose(1, 2).contiguous()


def segmented_attention_reference(q, k, v, seq_lens, src_token_ends):
    seq_lens = _as_long_tensor(seq_lens, device=q.device)
    src_token_ends = _as_long_tensor(src_token_ends, device=q.device)
    out = torch.zeros_like(v)
    full_seq_len = int(q.shape[1])

    for b in range(q.shape[0]):
        valid_len = int(seq_lens[b].item())
        src_end = int(src_token_ends[b].item())
        if valid_len <= 0:
            continue

        if src_end > 0:
            out[b : b + 1, :src_end] = _sdpa(
                q[b : b + 1, :src_end].transpose(1, 2),
                k[b : b + 1, :src_end].transpose(1, 2),
                v[b : b + 1, :src_end].transpose(1, 2),
            ).transpose(1, 2)

        if full_seq_len > src_end:
            out[b : b + 1, src_end:full_seq_len] = _sdpa(
                q[b : b + 1, src_end:full_seq_len].transpose(1, 2),
                k[b : b + 1, :valid_len].transpose(1, 2),
                v[b : b + 1, :valid_len].transpose(1, 2),
            ).transpose(1, 2)

    return out


def _build_segments(seq_lens, src_token_ends) -> List[_Segment]:
    seq_lens = _as_long_tensor(seq_lens)
    src_token_ends = _as_long_tensor(src_token_ends, device=seq_lens.device)
    segments: List[_Segment] = []
    max_query_len = int(seq_lens.max().item()) if seq_lens.numel() > 0 else 0

    for b in range(seq_lens.shape[0]):
        valid_len = int(seq_lens[b].item())
        src_end = int(src_token_ends[b].item())
        if valid_len <= 0:
            continue
        if src_end > 0:
            segments.append(_Segment(b, 0, src_end, src_end))
        if max_query_len > src_end:
            segments.append(_Segment(b, src_end, max_query_len, valid_len))

    return segments


def _can_use_flash(q: torch.Tensor) -> bool:
    return (
        q.is_cuda
        and q.dtype in (torch.float16, torch.bfloat16)
        and q.shape[-1] <= 256
        and (FLASH_ATTN_2_AVAILABLE or FLASH_ATTN_3_AVAILABLE)
    )


def _pack_segments(q, k, v, segments: Sequence[_Segment]):
    q_chunks = []
    k_chunks = []
    v_chunks = []
    q_lens = []
    k_lens = []
    restore = []

    for seg_idx, seg in enumerate(segments):
        q_chunks.append(q[seg.batch_idx, seg.q_start : seg.q_end])
        k_chunks.append(k[seg.batch_idx, : seg.kv_end])
        v_chunks.append(v[seg.batch_idx, : seg.kv_end])
        q_lens.append(seg.q_len)
        k_lens.append(seg.kv_end)
        restore.append((seg.batch_idx, seg.q_start, seg.q_end))

    packed_q = torch.cat(q_chunks, dim=0) if q_chunks else q.new_empty((0, q.shape[2], q.shape[3]))
    packed_k = torch.cat(k_chunks, dim=0) if k_chunks else k.new_empty((0, k.shape[2], k.shape[3]))
    packed_v = torch.cat(v_chunks, dim=0) if v_chunks else v.new_empty((0, v.shape[2], v.shape[3]))

    cu_q = torch.zeros(len(q_lens) + 1, device=q.device, dtype=torch.int32)
    cu_k = torch.zeros(len(k_lens) + 1, device=q.device, dtype=torch.int32)
    if q_lens:
        cu_q[1:] = torch.tensor(q_lens, device=q.device, dtype=torch.int32).cumsum(0)
        cu_k[1:] = torch.tensor(k_lens, device=q.device, dtype=torch.int32).cumsum(0)

    return packed_q, packed_k, packed_v, cu_q, cu_k, restore


def _flash_varlen_attention(packed_q, packed_k, packed_v, cu_q, cu_k):
    if FLASH_ATTN_3_AVAILABLE and flash_attn_interface is not None:
        return flash_attn_interface.flash_attn_varlen_func(
            q=packed_q,
            k=packed_k,
            v=packed_v,
            cu_seqlens_q=cu_q,
            cu_seqlens_k=cu_k,
            seqused_q=None,
            seqused_k=None,
            max_seqlen_q=int((cu_q[1:] - cu_q[:-1]).max().item()) if cu_q.numel() > 1 else 0,
            max_seqlen_k=int((cu_k[1:] - cu_k[:-1]).max().item()) if cu_k.numel() > 1 else 0,
            softmax_scale=None,
            causal=False,
            deterministic=False,
        )
    if FLASH_ATTN_2_AVAILABLE and flash_attn is not None:
        return flash_attn.flash_attn_varlen_func(
            q=packed_q,
            k=packed_k,
            v=packed_v,
            cu_seqlens_q=cu_q,
            cu_seqlens_k=cu_k,
            max_seqlen_q=int((cu_q[1:] - cu_q[:-1]).max().item()) if cu_q.numel() > 1 else 0,
            max_seqlen_k=int((cu_k[1:] - cu_k[:-1]).max().item()) if cu_k.numel() > 1 else 0,
            dropout_p=0.0,
            softmax_scale=None,
            causal=False,
            window_size=(-1, -1),
            deterministic=False,
        )
    raise RuntimeError("flash_attn backend requested, but flash_attn is not available.")


def _sdpa_grouped_attention(q, k, v, segments: Sequence[_Segment]):
    out = torch.zeros_like(v)
    grouped: Dict[Tuple[int, int], List[_Segment]] = defaultdict(list)
    for seg in segments:
        grouped[(seg.q_len, seg.kv_end)].append(seg)

    for (q_len, kv_len), segs in grouped.items():
        q_batch = torch.stack([q[s.batch_idx, s.q_start : s.q_end] for s in segs], dim=0)
        k_batch = torch.stack([k[s.batch_idx, :kv_len] for s in segs], dim=0)
        v_batch = torch.stack([v[s.batch_idx, :kv_len] for s in segs], dim=0)
        out_batch = _sdpa(
            q_batch.transpose(1, 2),
            k_batch.transpose(1, 2),
            v_batch.transpose(1, 2),
        ).transpose(1, 2)
        for i, seg in enumerate(segs):
            out[seg.batch_idx, seg.q_start : seg.q_end] = out_batch[i]

    return out


def segmented_attention(q, k, v, seq_lens, src_token_ends, backend_preference="auto"):
    backend_preference = backend_preference.lower().strip()
    if backend_preference not in {"auto", "flash_attn", "sdpa"}:
        raise ValueError("backend_preference must be one of 'auto', 'flash_attn', or 'sdpa'.")

    segments = _build_segments(seq_lens, src_token_ends)
    if not segments:
        return torch.zeros_like(v)

    if backend_preference == "flash_attn":
        if not _can_use_flash(q):
            raise RuntimeError("flash_attn requested, but the current tensor/device configuration is unsupported.")
        packed_q, packed_k, packed_v, cu_q, cu_k, restore = _pack_segments(q, k, v, segments)
        packed_out = _flash_varlen_attention(packed_q, packed_k, packed_v, cu_q, cu_k)
        out = torch.zeros_like(v)
        offset = 0
        for batch_idx, q_start, q_end in restore:
            q_len = q_end - q_start
            out[batch_idx, q_start:q_end] = packed_out[offset : offset + q_len]
            offset += q_len
        return out

    if backend_preference == "sdpa":
        return _sdpa_grouped_attention(q, k, v, segments)

    if _can_use_flash(q):
        try:
            return segmented_attention(q, k, v, seq_lens, src_token_ends, backend_preference="flash_attn")
        except Exception:
            pass

    return segmented_attention(q, k, v, seq_lens, src_token_ends, backend_preference="sdpa")
