import json
import os
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import torch


def _to_int_list(values: Iterable[int]) -> List[int]:
    return [int(value) for value in values]


def _jsonable(value: Any) -> Any:
    if torch.is_tensor(value):
        if value.dim() == 0:
            return value.item()
        return value.detach().cpu().tolist()
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _segment_entry(
    name: str,
    frame_start: int,
    frame_end: int,
    tokens_per_frame: int,
    conditioned_frame_end: Optional[int] = None,
) -> Dict[str, Any]:
    entry: Dict[str, Any] = {
        "name": name,
        "frame_range": [int(frame_start), int(frame_end)],
        "frame_count": int(max(frame_end - frame_start, 0)),
        "token_range": [int(frame_start * tokens_per_frame), int(frame_end * tokens_per_frame)],
    }
    if conditioned_frame_end is not None:
        entry["conditioned_frame_range"] = [int(frame_start), int(conditioned_frame_end)]
        entry["conditioned_frame_count"] = int(max(conditioned_frame_end - frame_start, 0))
        if conditioned_frame_end < frame_end:
            entry["noised_tail_frame_range"] = [int(conditioned_frame_end), int(frame_end)]
            entry["noised_tail_token_range"] = [
                int(conditioned_frame_end * tokens_per_frame),
                int(frame_end * tokens_per_frame),
            ]
    return entry


def build_attention_layout_metadata(
    grid_size: Sequence[int],
    *,
    condition_count: int,
    ground_latent_count: int,
    target_latent_count: int,
    source_condition_latent_count: Optional[int],
    patch_size: Sequence[int],
    frame_split_index: Optional[int] = None,
    ground_frame_index: Optional[Tuple[int, int]] = None,
    temporal_position_indices: Optional[Sequence[int]] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    frame_count, grid_h, grid_w = (int(value) for value in grid_size)
    patch_size = _to_int_list(patch_size)
    tokens_per_frame = int(grid_h * grid_w)

    source_end = max(0, min(int(condition_count), frame_count))
    ground_start = source_end
    ground_end = max(ground_start, min(ground_start + int(ground_latent_count), frame_count))
    target_start = ground_end
    target_end = max(target_start, min(target_start + int(target_latent_count), frame_count))
    conditioned_source_end = max(0, min(int(source_condition_latent_count or source_end), source_end))

    token_layout: Dict[str, Any] = {
        "grid_size": [frame_count, int(grid_h), int(grid_w)],
        "frame_count": frame_count,
        "tokens_per_frame": tokens_per_frame,
        "token_count": int(frame_count * tokens_per_frame),
        "patch_size": patch_size,
        "frame_token_ranges": [
            [int(frame_idx * tokens_per_frame), int((frame_idx + 1) * tokens_per_frame)]
            for frame_idx in range(frame_count)
        ],
        "frame_split_index": int(frame_split_index) if frame_split_index is not None else None,
        "ground_frame_index": _to_int_list(ground_frame_index) if ground_frame_index is not None else None,
        "temporal_position_indices": _to_int_list(temporal_position_indices) if temporal_position_indices is not None else None,
    }

    segment_metadata = {
        "source": _segment_entry(
            "source",
            0,
            source_end,
            tokens_per_frame,
            conditioned_frame_end=conditioned_source_end,
        ),
        "ground": _segment_entry("ground", ground_start, ground_end, tokens_per_frame),
        "target": _segment_entry("target", target_start, target_end, tokens_per_frame),
        "frame_count_matches_grid": bool(target_end == frame_count),
    }

    return token_layout, segment_metadata


class AttentionQKRecorder:
    format_version = "attention_qk_v1"

    def __init__(
        self,
        output_dir: str,
        *,
        steps: Sequence[int],
        layers: Sequence[int],
        run_metadata: Dict[str, Any],
        sample_index: int = 0,
        base_batch_size: int = 1,
        cfg_enabled: bool = True,
    ):
        self.output_dir = output_dir
        self.selected_steps = sorted({int(step) for step in steps})
        self.selected_layers = sorted({int(layer) for layer in layers})
        self.run_metadata = _jsonable(run_metadata)
        self.sample_index = int(sample_index)
        self.base_batch_size = int(base_batch_size)
        self.cfg_enabled = bool(cfg_enabled)
        self.current_step_idx: Optional[int] = None
        self.current_timestep: Optional[float] = None
        self.snapshots: List[Dict[str, Any]] = []
        self._saved_keys = set()
        os.makedirs(self.output_dir, exist_ok=True)

    def set_step(self, step_idx: int, timestep: Any) -> None:
        self.current_step_idx = int(step_idx)
        if torch.is_tensor(timestep):
            if timestep.numel() == 0:
                self.current_timestep = None
            else:
                self.current_timestep = float(timestep.detach().flatten()[0].item())
        elif timestep is None:
            self.current_timestep = None
        else:
            self.current_timestep = float(timestep)

    def should_capture(self, step_idx: int, layer_idx: int) -> bool:
        key = (int(step_idx), int(layer_idx))
        return key not in self._saved_keys and int(step_idx) in self.selected_steps and int(layer_idx) in self.selected_layers

    def _resolve_batch_index(self, batch_size: int) -> int:
        if self.cfg_enabled and batch_size == self.base_batch_size * 2:
            batch_index = self.base_batch_size + self.sample_index
        elif batch_size == self.base_batch_size:
            batch_index = self.sample_index
        elif batch_size == 1 and self.sample_index == 0:
            batch_index = 0
        else:
            raise ValueError(
                f"Unsupported attention batch shape for recorder: batch_size={batch_size}, "
                f"base_batch_size={self.base_batch_size}, cfg_enabled={self.cfg_enabled}"
            )
        if not 0 <= batch_index < batch_size:
            raise ValueError(f"Resolved invalid attention batch index {batch_index} for batch_size={batch_size}")
        return batch_index

    def capture(
        self,
        *,
        layer_idx: int,
        q: torch.Tensor,
        k: torch.Tensor,
        seq_lens: torch.Tensor,
        grid_sizes: torch.Tensor,
    ) -> Optional[str]:
        if self.current_step_idx is None:
            raise RuntimeError("Recorder step state must be set before capture().")

        step_idx = int(self.current_step_idx)
        layer_idx = int(layer_idx)
        if not self.should_capture(step_idx, layer_idx):
            return None

        batch_index = self._resolve_batch_index(int(q.shape[0]))
        valid_len = int(seq_lens[batch_index].item())
        grid_size = grid_sizes[batch_index].detach().cpu().to(torch.long).contiguous()
        q_sample = q[batch_index, :valid_len].detach().to(device="cpu").contiguous()
        k_sample = k[batch_index, :valid_len].detach().to(device="cpu").contiguous()

        filename = f"step_{step_idx:03d}_layer_{layer_idx:02d}.pt"
        snapshot_path = os.path.join(self.output_dir, filename)
        payload = {
            "q": q_sample,
            "k": k_sample,
            "step_idx": step_idx,
            "timestep": self.current_timestep,
            "layer_idx": layer_idx,
            "grid_sizes": grid_size,
            "seq_lens": valid_len,
            "patch_size": self.run_metadata.get("patch_size"),
            "num_heads": int(q_sample.shape[1]),
            "head_dim": int(q_sample.shape[2]),
            "token_layout": self.run_metadata.get("token_layout"),
            "segment_metadata": self.run_metadata.get("segment_metadata"),
            "frame_split_indices": self.run_metadata.get("frame_split_indices"),
            "ground_frame_indices": self.run_metadata.get("ground_frame_indices"),
            "temporal_position_indices": self.run_metadata.get("temporal_position_indices"),
            "sample_id": self.run_metadata.get("sample_id"),
        }
        torch.save(payload, snapshot_path)

        snapshot_info = {
            "file": filename,
            "path": snapshot_path,
            "step_idx": step_idx,
            "timestep": self.current_timestep,
            "layer_idx": layer_idx,
            "seq_lens": valid_len,
            "grid_sizes": grid_size.tolist(),
            "num_heads": int(q_sample.shape[1]),
            "head_dim": int(q_sample.shape[2]),
            "dtype": str(q_sample.dtype),
        }
        self.snapshots.append(snapshot_info)
        self._saved_keys.add((step_idx, layer_idx))
        return snapshot_path

    def flush_manifest(self) -> str:
        manifest_path = os.path.join(self.output_dir, "manifest.json")
        manifest = {
            "format_version": self.format_version,
            "selected_steps": self.selected_steps,
            "selected_layers": self.selected_layers,
            "conditional_branch_only": True,
            "sample_index": self.sample_index,
            "base_batch_size": self.base_batch_size,
            "cfg_enabled": self.cfg_enabled,
            "run_metadata": self.run_metadata,
            "snapshots": sorted(self.snapshots, key=lambda item: (item["step_idx"], item["layer_idx"])),
        }
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)
        return manifest_path
