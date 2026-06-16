"""Data model + persistence for routing traces."""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from pathlib import Path
import json
import time

import numpy as np


@dataclass
class RouteRecord:
    """One MoE block call. step=-1 means a prefill call (multiple tokens in one shot)."""
    layer: int
    step: int
    # inds: [batch, seq_len, top_k] int32 - which experts fired
    inds: np.ndarray
    # scores: [batch, seq_len, top_k] float32 - their gating weights
    scores: np.ndarray
    # hidden: [batch, seq_len, hidden_dim] fp16 - the MoE input.
    # Only populated when capture was run with hidden states enabled.
    hidden: np.ndarray | None = None


@dataclass
class RoutingTrace:
    model_id: str
    num_layers: int                # total decoder layers
    num_experts: int               # experts per MoE layer
    top_k: int                     # active experts per token per layer
    moe_layer_indices: list = field(default_factory=list)  # which decoder layers are MoE
    records: list = field(default_factory=list)
    prompt: str = ""
    prompt_tokens: int = 0
    generated_tokens: int = 0
    prompt_tps: float = 0.0
    generation_tps: float = 0.0
    peak_memory_gb: float = 0.0
    timestamp: float = field(default_factory=time.time)

    # ------- IO -------

    def save(self, path: str | Path) -> Path:
        """Persist trace to a .npz (arrays) + .json (metadata) pair."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        # Pack records into arrays. Records may have varying seq_len during prefill.
        # We'll store as a list of (layer, step, inds, scores) tuples in a npz dict.
        np_dict = {}
        meta_records = []
        for i, r in enumerate(self.records):
            np_dict[f"inds_{i}"] = r.inds.astype(np.int32)
            np_dict[f"scores_{i}"] = r.scores.astype(np.float16)
            if r.hidden is not None:
                np_dict[f"hidden_{i}"] = r.hidden.astype(np.float16)
            meta_records.append(
                {
                    "layer": int(r.layer),
                    "step": int(r.step),
                    "idx": i,
                    "has_hidden": r.hidden is not None,
                }
            )

        np.savez_compressed(path.with_suffix(".npz"), **np_dict)

        meta = {
            "model_id": self.model_id,
            "num_layers": self.num_layers,
            "num_experts": self.num_experts,
            "top_k": self.top_k,
            "moe_layer_indices": self.moe_layer_indices,
            "prompt": self.prompt,
            "prompt_tokens": self.prompt_tokens,
            "generated_tokens": self.generated_tokens,
            "prompt_tps": self.prompt_tps,
            "generation_tps": self.generation_tps,
            "peak_memory_gb": self.peak_memory_gb,
            "timestamp": self.timestamp,
            "records": meta_records,
        }
        with open(path.with_suffix(".json"), "w") as f:
            json.dump(meta, f, indent=2)

        return path

    @classmethod
    def load(cls, path: str | Path) -> "RoutingTrace":
        path = Path(path)
        with open(path.with_suffix(".json")) as f:
            meta = json.load(f)
        arrays = np.load(path.with_suffix(".npz"))

        records = []
        for r in meta["records"]:
            i = r["idx"]
            hidden = None
            if r.get("has_hidden", False) and f"hidden_{i}" in arrays.files:
                hidden = arrays[f"hidden_{i}"]
            records.append(
                RouteRecord(
                    layer=r["layer"],
                    step=r["step"],
                    inds=arrays[f"inds_{i}"],
                    scores=arrays[f"scores_{i}"].astype(np.float32),
                    hidden=hidden,
                )
            )

        return cls(
            model_id=meta["model_id"],
            num_layers=meta["num_layers"],
            num_experts=meta["num_experts"],
            top_k=meta["top_k"],
            moe_layer_indices=meta["moe_layer_indices"],
            records=records,
            prompt=meta["prompt"],
            prompt_tokens=meta["prompt_tokens"],
            generated_tokens=meta["generated_tokens"],
            prompt_tps=meta["prompt_tps"],
            generation_tps=meta["generation_tps"],
            peak_memory_gb=meta["peak_memory_gb"],
            timestamp=meta["timestamp"],
        )

    # ------- views -------

    def decode_records(self) -> list[RouteRecord]:
        """Records from decode steps only (step >= 0, seq_len == 1)."""
        return [r for r in self.records if r.step >= 0]

    def prefill_records(self) -> list[RouteRecord]:
        return [r for r in self.records if r.step < 0]

    def active_experts_per_token(self) -> np.ndarray:
        """Return [num_decode_tokens, num_moe_layers, top_k] of expert indices."""
        decode = self.decode_records()
        if not decode:
            return np.zeros((0, 0, self.top_k), dtype=np.int32)
        steps = sorted({r.step for r in decode})
        layers = sorted({r.layer for r in decode})
        out = np.full((len(steps), len(layers), self.top_k), -1, dtype=np.int32)
        step_idx = {s: i for i, s in enumerate(steps)}
        layer_idx = {l: i for i, l in enumerate(layers)}
        for r in decode:
            # inds shape [1, 1, top_k] for decode (B=L=1)
            out[step_idx[r.step], layer_idx[r.layer]] = r.inds.reshape(-1)[: self.top_k]
        return out
