"""One-time conversion: unstack expert weights into per-expert tensors.

Reads the model's stacked `switch_mlp.{proj}.{comp}` tensors of shape
[num_experts, ...] and writes per-layer .safetensors files where each
expert is stored as an independent named tensor `expert_E.{proj}.{comp}`.

Why: mx.load(file)[stacked_key][i] materializes the entire base tensor on
mx.eval, not just the slice. With unstacked storage, mx.eval on one
tensor only materializes that one tensor.

Output layout:
  ~/.cache/moss_experts/layer_NN.safetensors
    expert_0.gate_proj.weight  (768, 256) uint32
    expert_0.gate_proj.scales  (768, 32)  bfloat16
    expert_0.gate_proj.biases  (768, 32)  bfloat16
    expert_0.up_proj.weight ...
    ...
    expert_127.down_proj.biases ...

Usage:
  uv run python scripts/convert_to_per_expert.py [--out ~/.cache/moss_experts]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import mlx.core as mx


PROJECTIONS = ("gate_proj", "up_proj", "down_proj")
COMPONENTS = ("weight", "scales", "biases")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(Path.home() / ".cache/moss_model"))
    ap.add_argument("--out", default=str(Path.home() / ".cache/moss_experts"))
    args = ap.parse_args()

    model_dir = Path(args.model)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(model_dir / "model.safetensors.index.json") as f:
        idx = json.load(f)

    # Group safetensors keys by layer. The model's key prefix varies
    # (`model.layers.N...` for pure-text Qwen3, `language_model.model.layers.N...`
    # for Qwen3.6's multimodal-ready architecture), so locate "layers" by index.
    by_layer: dict[int, dict[str, str]] = {}  # layer -> {full_key: shard}
    prefix: str | None = None  # everything before "model.layers.N..."
    for full_key, shard in idx["weight_map"].items():
        if ".mlp.switch_mlp." not in full_key:
            continue
        parts = full_key.split(".")
        try:
            li_at = parts.index("layers") + 1
            layer_idx = int(parts[li_at])
        except (ValueError, IndexError):
            continue
        if prefix is None:
            prefix = ".".join(parts[: parts.index("layers") - 1])  # e.g. "language_model" or ""
        by_layer.setdefault(layer_idx, {})[full_key] = shard

    print(f"discovered {len(by_layer)} MoE layers")

    # Open all shards once; mx.load is mmap-backed so this is cheap.
    shards: dict[str, dict[str, mx.array]] = {}
    for sh in sorted(set(idx["weight_map"].values())):
        if any(".mlp.switch_mlp." in k and v == sh for k, v in idx["weight_map"].items()):
            shards[sh] = mx.load(str(model_dir / sh))

    total_layers = len(by_layer)
    t0_total = time.perf_counter()

    for li, (layer_idx, keys) in enumerate(sorted(by_layer.items())):
        out_path = out_dir / f"layer_{layer_idx:02d}.safetensors"
        if out_path.exists():
            print(f"[{li+1}/{total_layers}] layer {layer_idx}: skipping (exists)")
            continue
        t0 = time.perf_counter()

        # Gather stacked tensors for this layer.
        stacked: dict[tuple[str, str], mx.array] = {}
        key_prefix = f"{prefix}.model.layers.{layer_idx}.mlp.switch_mlp" if prefix else f"model.layers.{layer_idx}.mlp.switch_mlp"
        for proj in PROJECTIONS:
            for comp in COMPONENTS:
                key = f"{key_prefix}.{proj}.{comp}"
                if key not in keys:
                    continue
                shard = keys[key]
                stacked[(proj, comp)] = shards[shard][key]

        # Determine num_experts from any stacked tensor.
        sample = next(iter(stacked.values()))
        num_experts = sample.shape[0]

        # Build a dict of per-expert tensors. Materialize the base tensors
        # *once* per layer, then slice cheaply.
        # mx.eval on the stacked tensor will allocate ~300 MB per layer.
        mx.eval(*stacked.values())

        unstacked: dict[str, mx.array] = {}
        for e in range(num_experts):
            for (proj, comp), t in stacked.items():
                unstacked[f"expert_{e}.{proj}.{comp}"] = t[e]
        mx.eval(*unstacked.values())

        # Save
        mx.save_safetensors(str(out_path), unstacked)

        # Free the per-layer materialized tensors
        del stacked
        del unstacked
        import gc
        gc.collect()
        mx.clear_cache()

        size = out_path.stat().st_size / 1e6
        print(
            f"[{li+1}/{total_layers}] layer {layer_idx}: "
            f"{num_experts} experts x 9 tensors -> {size:.0f} MB "
            f"in {time.perf_counter()-t0:.1f}s"
        )

    total = time.perf_counter() - t0_total
    print(f"\ndone in {total/60:.1f} min")
    print(f"output: {out_dir}")


if __name__ == "__main__":
    main()
