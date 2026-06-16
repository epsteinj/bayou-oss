"""Disk-backed expert weight store.

Reads from a directory of per-layer .safetensors files where each expert
is stored as independent named tensors `expert_E.{proj}.{comp}` (produced
by scripts/convert_to_per_expert.py).

Why this layout: mx.load on a safetensors file is mmap-backed, but
slicing a stacked tensor (e.g. `t[5]` where t.shape=(128, 768, 256))
materializes the entire base tensor on mx.eval — not just the slice.
With unstacked named tensors, mx.eval on one tensor only allocates that
one tensor.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import mlx.core as mx


@dataclass
class StoreStats:
    bytes_read: int = 0
    expert_reads: int = 0
    read_time_sec: float = 0.0


PROJECTIONS = ("gate_proj", "up_proj", "down_proj")
COMPONENTS = ("weight", "scales", "biases")


class ExpertStore:
    """Per-expert read access into a directory of per-layer safetensors files."""

    def __init__(self, experts_dir: str | Path):
        self.experts_dir = Path(experts_dir)
        # layer_idx -> dict of tensor_name -> lazy mx.array
        # Loaded lazily on first access.
        self._layer_tensors: dict[int, dict[str, mx.array]] = {}
        self.stats = StoreStats()

    def _load_layer(self, layer_idx: int) -> dict[str, mx.array]:
        path = self.experts_dir / f"layer_{layer_idx:02d}.safetensors"
        if not path.exists():
            raise FileNotFoundError(f"missing {path}")
        return mx.load(str(path))

    def _get_layer(self, layer_idx: int) -> dict[str, mx.array]:
        if layer_idx not in self._layer_tensors:
            self._layer_tensors[layer_idx] = self._load_layer(layer_idx)
        return self._layer_tensors[layer_idx]

    def read_expert(
        self,
        layer_idx: int,
        expert_idx: int,
        drop_experts: list[int] | None = None,
    ) -> dict[str, dict[str, mx.array]]:
        """Read one expert's weights. Forces eval so the byte ranges are
        truly in MLX memory. See read_expert_lazy for the batch-friendly
        variant that returns lazy mx.arrays without eval."""
        out, arrs = self.read_expert_lazy(layer_idx, expert_idx, drop_experts=drop_experts)
        if arrs:
            t0 = time.perf_counter()
            mx.eval(*arrs)
            self.stats.read_time_sec += time.perf_counter() - t0
        return out

    def read_expert_lazy(
        self,
        layer_idx: int,
        expert_idx: int,
        drop_experts: list[int] | None = None,
    ) -> tuple[dict[str, dict[str, mx.array]], list[mx.array]]:
        """Read one expert's weights as LAZY mx.array views — DOES NOT call
        mx.eval. Returns (weights_dict, list_of_arrays_to_eval).

        This is the batch-friendly variant. Caller collects arrays from
        many experts and issues ONE `mx.eval(*all_arrays)` so MLX can
        parallelize the materialization across cores. Compared to calling
        `read_expert` per expert (serial mx.eval per expert), this can
        cut prefill overhead substantially when many unique experts are
        touched in one call.

        `drop_experts`: same as read_expert — drops listed experts' keys
        from the cached layer dict so MLX can free their buffers.
        """
        t0 = time.perf_counter()
        layer_dict = self._layer_tensors.get(layer_idx)
        if drop_experts and layer_dict is not None:
            for e in drop_experts:
                for proj in PROJECTIONS:
                    for comp in COMPONENTS:
                        layer_dict.pop(f"expert_{e}.{proj}.{comp}", None)

        target_key = f"expert_{expert_idx}.gate_proj.weight"
        if layer_dict is None or target_key not in layer_dict:
            layer_dict = self._load_layer(layer_idx)
            self._layer_tensors[layer_idx] = layer_dict

        out: dict[str, dict[str, mx.array]] = {p: {} for p in PROJECTIONS}
        arrs: list[mx.array] = []
        for proj in PROJECTIONS:
            for comp in COMPONENTS:
                key = f"expert_{expert_idx}.{proj}.{comp}"
                if key in layer_dict:
                    arr = layer_dict[key]
                    out[proj][comp] = arr
                    arrs.append(arr)
        nbytes = sum(a.nbytes for a in arrs)
        self.stats.bytes_read += nbytes
        self.stats.expert_reads += 1
        self.stats.read_time_sec += time.perf_counter() - t0
        return out, arrs

    def read_experts(self, layer_idx: int, expert_ids: Iterable[int]) -> None:
        for e in expert_ids:
            self.read_expert(layer_idx, e)

    def expert_size_bytes(self, layer_idx: int = 0) -> int:
        tensors = self._get_layer(layer_idx)
        return sum(t.nbytes for k, t in tensors.items() if k.startswith("expert_0."))

    def close(self) -> None:
        self._layer_tensors.clear()
