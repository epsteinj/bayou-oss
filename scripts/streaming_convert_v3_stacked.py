"""Streaming per-expert converter for V3-4bit (stacked layout) on small disk.

The mlx-community DeepSeek-V3-4bit safetensors uses STACKED expert tensors:
  model.layers.{L}.mlp.switch_mlp.gate_proj.weight  shape [256, out, in]
  model.layers.{L}.mlp.switch_mlp.gate_proj.scales  shape [256, out, in/gs]
  ... (3 projections × 3 components = 9 stacked tensors per layer)

We unstack each layer into per-expert tensors (keys `expert_{E}.{proj}.{comp}`)
and write one safetensors per MoE layer. At the same time, build a "stripped"
copy of the model without the switch_mlp tensors so mlx_lm.load() can load
it without trying to materialize the 340 GB of routed experts.

Disk math: V3-4bit is 378 GB on disk. Per-expert output is ~340 GB. Stripped
is ~40 GB. Source + per-expert + stripped = 758 GB, exceeds our 685 GB free.
Mitigation: with --delete-source, we delete each source shard the moment all
its layers' tensors have been unstacked and saved. Peak disk stays around the
source size.

Usage:
  uv run python scripts/streaming_convert_v3_stacked.py \
      --model ~/.cache/moss_v3_model \
      --experts ~/.cache/moss_v3_experts \
      --stripped ~/.cache/moss_v3_stripped \
      --delete-source
"""

from __future__ import annotations

import argparse
import gc
import json
import re
import shutil
import time
from collections import defaultdict
from pathlib import Path

import mlx.core as mx


SWITCH_MLP_RE = re.compile(
    r"^model\.layers\.(\d+)\.mlp\.switch_mlp\.(gate_proj|up_proj|down_proj)\.(weight|scales|biases)$"
)

PROJECTIONS = ("gate_proj", "up_proj", "down_proj")
COMPONENTS = ("weight", "scales", "biases")


def parse_index(model_dir: Path) -> tuple[dict[str, str], dict | None]:
    idx_path = model_dir / "model.safetensors.index.json"
    if not idx_path.exists():
        return {}, None
    with open(idx_path) as f:
        idx = json.load(f)
    return idx["weight_map"], idx


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--experts", required=True)
    ap.add_argument("--stripped", required=True)
    ap.add_argument("--delete-source", action="store_true")
    args = ap.parse_args()

    model_dir = Path(args.model)
    experts_dir = Path(args.experts)
    stripped_dir = Path(args.stripped)
    experts_dir.mkdir(parents=True, exist_ok=True)
    stripped_dir.mkdir(parents=True, exist_ok=True)

    # Copy metadata files
    for name in (
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "tokenizer.model",
        "generation_config.json",
        "special_tokens_map.json",
        "chat_template.json",
    ):
        src = model_dir / name
        if src.exists():
            shutil.copy(src, stripped_dir / name)

    weight_map, full_index = parse_index(model_dir)
    if not weight_map:
        print("ERROR: model.safetensors.index.json not found")
        return 1

    # Group keys by shard, and identify which shards each MoE layer's tensors live in.
    shard_to_keys: dict[str, list[str]] = defaultdict(list)
    for k, sh in weight_map.items():
        shard_to_keys[sh].append(k)

    # MoE-layer key map: layer_idx -> {(proj, comp): full_key}
    layer_keys: dict[int, dict[tuple[str, str], str]] = defaultdict(dict)
    # Reverse: layer -> set of shards
    layer_shards: dict[int, set[str]] = defaultdict(set)
    # Reverse: shard -> set of MoE layers it touches via switch_mlp
    shard_moe_layers: dict[str, set[int]] = defaultdict(set)

    for full_key, shard in weight_map.items():
        m = SWITCH_MLP_RE.match(full_key)
        if not m:
            continue
        li = int(m.group(1))
        proj = m.group(2)
        comp = m.group(3)
        layer_keys[li][(proj, comp)] = full_key
        layer_shards[li].add(shard)
        shard_moe_layers[shard].add(li)

    moe_layers = sorted(layer_keys.keys())
    all_shards = sorted(set(weight_map.values()))
    print(f"discovered {len(moe_layers)} MoE layers, {len(all_shards)} source shards")

    # Resume manifest
    manifest_path = experts_dir / "_convert_manifest.json"
    saved_layers: set[int] = set()
    written_stripped_shards: set[str] = set()
    if manifest_path.exists():
        with open(manifest_path) as f:
            man = json.load(f)
        saved_layers = set(man.get("saved_layers", []))
        written_stripped_shards = set(man.get("written_stripped_shards", []))
        print(f"resume: {len(saved_layers)} layers already saved, {len(written_stripped_shards)} stripped shards already written")

    def write_manifest():
        with open(manifest_path, "w") as f:
            json.dump({
                "saved_layers": sorted(saved_layers),
                "written_stripped_shards": sorted(written_stripped_shards),
            }, f, indent=2)

    # Track shards that still hold tensors needed by un-processed layers
    # OR that still hold non-switch_mlp tensors we haven't written to stripped yet.
    # A shard is "done" (deletable) when:
    #   - all its switch_mlp layers are saved, AND
    #   - its non-switch_mlp tensors are written to stripped/
    pending_layers_per_shard = {sh: set(shard_moe_layers[sh]) - saved_layers for sh in all_shards}

    # Pre-load each shard once when first needed; cache the dict so multi-layer shards aren't re-mmapped.
    # mx.load is mmap so cheap; the dict is the only thing held in Python memory.
    shard_cache: dict[str, dict] = {}

    def get_shard(sh):
        if sh not in shard_cache:
            shard_cache[sh] = mx.load(str(model_dir / sh))
        return shard_cache[sh]

    def free_shard(sh):
        if sh in shard_cache:
            del shard_cache[sh]
        gc.collect()
        mx.clear_cache()

    t0 = time.perf_counter()
    bytes_to_experts = 0
    bytes_to_stripped = 0

    # --- Phase 1: process each MoE layer ---
    for li in moe_layers:
        if li in saved_layers:
            continue
        t_l = time.perf_counter()
        # Load the 9 stacked tensors for this layer
        stacked = {}
        for (proj, comp), full_key in layer_keys[li].items():
            shard = weight_map[full_key]
            sh_dict = get_shard(shard)
            stacked[(proj, comp)] = sh_dict[full_key]

        # Materialize them all (this is the I/O moment)
        mx.eval(*stacked.values())

        # Determine n_experts from any stacked tensor
        sample = next(iter(stacked.values()))
        n_experts = sample.shape[0]

        # Unstack into per-expert tensors
        unstacked = {}
        for e in range(n_experts):
            for (proj, comp), t in stacked.items():
                unstacked[f"expert_{e}.{proj}.{comp}"] = t[e]
        mx.eval(*unstacked.values())

        out_path = experts_dir / f"layer_{li:02d}.safetensors"
        mx.save_safetensors(str(out_path), unstacked)
        size_gb = out_path.stat().st_size / 1e9
        bytes_to_experts += out_path.stat().st_size

        # Free this layer's tensors
        del stacked, unstacked
        gc.collect()
        mx.clear_cache()

        saved_layers.add(li)
        # Update which shards still have pending layers
        for sh in layer_shards[li]:
            pending_layers_per_shard[sh].discard(li)

        write_manifest()
        elapsed = time.perf_counter() - t_l
        print(f"[layer {li:02d}/{moe_layers[-1]:02d}] {n_experts} experts → {size_gb:.2f} GB in {elapsed:.1f}s")

        # Check if any shards can now be processed for their non-MoE tensors + deleted.
        # We do non-MoE writing + deletion when a shard has 0 pending layers AND hasn't been processed for stripped yet.
        for sh in sorted(layer_shards[li]):
            if not pending_layers_per_shard[sh] and sh not in written_stripped_shards:
                _process_stripped(
                    sh, weight_map, get_shard, stripped_dir, args.delete_source,
                    model_dir, written_stripped_shards, write_manifest,
                )
                free_shard(sh)

    # --- Phase 2: any shards that had NO switch_mlp tensors at all (e.g. attention-only shards)
    # still need to be written to stripped. ---
    for sh in all_shards:
        if sh in written_stripped_shards:
            continue
        # If a shard has zero MoE layers, pending_layers_per_shard[sh] is empty by definition.
        if not pending_layers_per_shard.get(sh):
            _process_stripped(
                sh, weight_map, get_shard, stripped_dir, args.delete_source,
                model_dir, written_stripped_shards, write_manifest,
            )
            free_shard(sh)

    # --- Phase 3: rebuild the safetensors index for stripped/ ---
    new_weight_map = {}
    for k, sh in weight_map.items():
        if SWITCH_MLP_RE.match(k):
            continue  # excluded from stripped
        if (stripped_dir / sh).exists():
            new_weight_map[k] = sh
    new_index = {
        "metadata": (full_index.get("metadata") if full_index else {}),
        "weight_map": new_weight_map,
    }
    with open(stripped_dir / "model.safetensors.index.json", "w") as f:
        json.dump(new_index, f, indent=2)
    print(f"wrote stripped index with {len(new_weight_map)} tensors")

    elapsed = time.perf_counter() - t0
    bytes_to_stripped = sum(p.stat().st_size for p in stripped_dir.glob("*.safetensors"))
    print(
        f"\ndone in {elapsed/60:.1f} min\n"
        f"  experts: {bytes_to_experts/1e9:.1f} GB across {len(saved_layers)} layers\n"
        f"  stripped: {bytes_to_stripped/1e9:.1f} GB"
    )
    return 0


def _process_stripped(
    shard, weight_map, get_shard, stripped_dir, delete_source,
    model_dir, written_stripped_shards, write_manifest,
):
    """Write the non-switch_mlp tensors of `shard` into stripped_dir/shard,
    then optionally delete the source. Marks the shard as processed.
    """
    out_path = stripped_dir / shard
    if out_path.exists():
        written_stripped_shards.add(shard)
        write_manifest()
        if delete_source and (model_dir / shard).exists():
            try:
                (model_dir / shard).unlink()
                print(f"    deleted source {shard} (stripped already existed)")
            except OSError as e:
                print(f"    WARN delete {shard}: {e}")
        return

    sh_dict = get_shard(shard)
    keep = {}
    for k, v in sh_dict.items():
        if not SWITCH_MLP_RE.match(k):
            keep[k] = v
    if keep:
        mx.eval(*keep.values())
        mx.save_safetensors(str(out_path), keep)
        size_gb = out_path.stat().st_size / 1e9
        print(f"    stripped {shard} ({len(keep)} tensors, {size_gb:.2f} GB)")
    written_stripped_shards.add(shard)
    write_manifest()
    del keep
    gc.collect()
    mx.clear_cache()

    if delete_source and (model_dir / shard).exists():
        try:
            (model_dir / shard).unlink()
            print(f"    deleted source {shard}")
        except OSError as e:
            print(f"    WARN delete {shard}: {e}")


if __name__ == "__main__":
    raise SystemExit(main())
