"""Streaming per-expert converter for V3-family models.

Reads the mlx-lm-converted DeepSeek-V3 (or Kimi K2 / K2.5 / K2.6) safetensors
shards, extracts the routed-expert tensors into per-layer files (the format
moss/expert_store.py reads from), and at the same time builds a "stripped"
version of the model that contains only the non-expert tensors (attention,
embeddings, gate, norms, shared experts).

Once conversion finishes:
  - ~/.cache/moss_v3_experts/  : per-layer files, key form `expert_{E}.{proj}.{comp}`
  - ~/.cache/moss_v3_stripped/ : "shell" model with no routed-expert tensors
The CachedSwitchGLU pipeline points at the experts dir; the stripped dir is
what mlx_lm.load() reads (so it doesn't try to load 378 GB into RAM).

Disk strategy: process source shards one at a time. After a shard is fully
processed, optionally delete it (--delete-source) — this lets us run with
peak disk usage ~= source size, instead of source + dest.

Usage:
  uv run python scripts/streaming_convert_v3.py --model ~/.cache/moss_v3_model \
      --experts ~/.cache/moss_v3_experts --stripped ~/.cache/moss_v3_stripped \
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


EXPERT_RE = re.compile(
    r"^model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.(weight|scales|biases)$"
)


def parse_index(model_dir: Path) -> tuple[dict[str, str], dict | None]:
    """Return (weight_map: full_key -> shard_filename, full_index_json)."""
    idx_path = model_dir / "model.safetensors.index.json"
    if not idx_path.exists():
        # Single-shard models put all weights in model.safetensors
        return {}, None
    with open(idx_path) as f:
        idx = json.load(f)
    return idx["weight_map"], idx


def shard_to_keys(weight_map: dict[str, str]) -> dict[str, list[str]]:
    """Invert the index: shard filename -> list of keys it contains."""
    out: dict[str, list[str]] = defaultdict(list)
    for k, sh in weight_map.items():
        out[sh].append(k)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="source model dir (mlx_lm format)")
    ap.add_argument("--experts", required=True, help="output dir for per-expert layer files")
    ap.add_argument("--stripped", required=True, help="output dir for stripped (no routed experts) model")
    ap.add_argument("--delete-source", action="store_true", help="delete each source shard after processing")
    args = ap.parse_args()

    model_dir = Path(args.model)
    experts_dir = Path(args.experts)
    stripped_dir = Path(args.stripped)

    experts_dir.mkdir(parents=True, exist_ok=True)
    stripped_dir.mkdir(parents=True, exist_ok=True)

    # Copy non-weight metadata files into stripped dir.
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
        # Single-shard model. Treat the lone safetensors as one shard.
        single = "model.safetensors"
        weight_map = {k: single for k in mx.load(str(model_dir / single)).keys()}

    shards = sorted(set(weight_map.values()))
    print(f"discovered {len(shards)} source shards, {len(weight_map)} tensors total")

    # Resume manifest: list of shards we've fully processed in a prior run.
    # On crash, re-running skips these (their source files were already
    # deleted, their per-layer / stripped outputs already written).
    manifest_path = experts_dir / "_convert_manifest.json"
    if manifest_path.exists():
        with open(manifest_path) as f:
            done_shards = set(json.load(f).get("done_shards", []))
        print(f"resume: skipping {len(done_shards)} shards from prior manifest")
    else:
        done_shards = set()

    def write_manifest():
        with open(manifest_path, "w") as f:
            json.dump({"done_shards": sorted(done_shards)}, f, indent=2)

    # Per-layer accumulators: {layer_idx -> {tensor_key -> mx.array}}
    layer_pending: dict[int, dict[str, mx.array]] = defaultdict(dict)
    # Track expected counts per layer so we know when a layer is complete
    # (we'd save+flush at that point). Built by scanning the full weight_map.
    layer_expected: dict[int, set[str]] = defaultdict(set)
    # shard -> set of layers whose experts touch that shard. Used to delay
    # deleting a shard until all its layers have been saved.
    shard_layers: dict[str, set[int]] = defaultdict(set)
    for full_key, sh in weight_map.items():
        m = EXPERT_RE.match(full_key)
        if m:
            li, ei, proj, comp = int(m.group(1)), int(m.group(2)), m.group(3), m.group(4)
            layer_expected[li].add(f"expert_{ei}.{proj}.{comp}")
            shard_layers[sh].add(li)

    # For deletion gating: shard -> set of *remaining* (unsaved) layers.
    # We'll decrement as layers save and delete shards whose set drops to 0.
    shard_remaining: dict[str, set[int]] = {sh: set(ls) for sh, ls in shard_layers.items()}

    saved_layers: set[int] = set()
    # Shards whose source file is still on disk and is referenced by at
    # least one pending layer. We try to delete these whenever a layer
    # save completes.
    pending_delete: set[str] = set()
    new_weight_map: dict[str, str] = {}
    new_shard_map: dict[str, dict[str, mx.array]] = defaultdict(dict)

    t0 = time.perf_counter()
    bytes_to_experts = 0
    bytes_to_stripped = 0

    for si, shard in enumerate(shards):
        if shard in done_shards:
            print(f"[{si+1}/{len(shards)}] {shard}: skipping (in manifest)")
            continue
        shard_path = model_dir / shard
        if not shard_path.exists():
            # Source was deleted but not recorded in manifest — treat as done.
            print(f"[{si+1}/{len(shards)}] {shard}: source missing, marking done")
            done_shards.add(shard)
            write_manifest()
            continue
        t_s = time.perf_counter()
        print(f"[{si+1}/{len(shards)}] processing {shard} ({shard_path.stat().st_size/1e9:.1f} GB)")
        tensors = mx.load(str(shard_path))
        keys_in_shard = sorted(tensors.keys())

        # Route each key.
        for full_key in keys_in_shard:
            arr = tensors[full_key]
            m = EXPERT_RE.match(full_key)
            if m:
                li, ei, proj, comp = int(m.group(1)), int(m.group(2)), m.group(3), m.group(4)
                out_key = f"expert_{ei}.{proj}.{comp}"
                layer_pending[li][out_key] = arr
                bytes_to_experts += arr.nbytes
            else:
                # Non-expert: goes to stripped output. Use the same shard
                # name as source to maximize cache locality of the rewrite.
                new_shard_map[shard][full_key] = arr
                new_weight_map[full_key] = shard
                bytes_to_stripped += arr.nbytes

        # Flush any layers whose expert set is now complete.
        newly_saved: list[int] = []
        for li in list(layer_pending.keys()):
            if layer_pending[li].keys() >= layer_expected[li] and li not in saved_layers:
                out_path = experts_dir / f"layer_{li:02d}.safetensors"
                if not out_path.exists():
                    mx.eval(list(layer_pending[li].values()))
                    mx.save_safetensors(str(out_path), layer_pending[li])
                    print(f"    saved layer {li} ({out_path.stat().st_size/1e9:.2f} GB)")
                saved_layers.add(li)
                newly_saved.append(li)
                # Free the pending mx.arrays for this layer.
                del layer_pending[li]
                gc.collect()
                mx.clear_cache()

        # For each newly-saved layer, decrement shard_remaining counters.
        # Any shard that drops to 0 can be safely deleted (we no longer
        # need its tensors for any pending layer).
        for li in newly_saved:
            for sh in list(shard_layers.keys()):
                if li in shard_layers[sh]:
                    shard_remaining[sh].discard(li)
                    if not shard_remaining[sh] and args.delete_source:
                        src = model_dir / sh
                        if src.exists():
                            try:
                                src.unlink()
                                print(f"    deleted source {sh} (no more pending layers)")
                            except OSError as e:
                                print(f"    WARN could not delete {sh}: {e}")

        # Write any non-expert tensors that landed in this shard into a
        # stripped-output shard with the same name. We write per-shard so
        # we can delete the source as soon as it's processed.
        if new_shard_map[shard]:
            out_shard = stripped_dir / shard
            if not out_shard.exists():
                mx.eval(list(new_shard_map[shard].values()))
                mx.save_safetensors(str(out_shard), new_shard_map[shard])
                print(f"    stripped {shard} ({out_shard.stat().st_size/1e9:.2f} GB)")
            # Free.
            del new_shard_map[shard]
            gc.collect()
            mx.clear_cache()
        else:
            # All-experts shard. Record that we don't emit a stripped shard for it.
            del new_shard_map[shard]

        # Release the source tensors dict.
        del tensors
        gc.collect()
        mx.clear_cache()

        # Mark this shard as processed in the manifest (so resume can skip
        # the load+route work, even if the source file is still around
        # because some of its layers aren't fully saved yet — the
        # per-expert and stripped outputs have been captured).
        done_shards.add(shard)
        write_manifest()

        # If this shard has no remaining pending layers (e.g. all-non-expert
        # or all its expert layers were already saved by this shard), it
        # can be deleted right away — otherwise we'll come back to it
        # once the relevant layers save.
        if args.delete_source and shard_path.exists() and not shard_remaining.get(shard):
            try:
                shard_path.unlink()
                print(f"    deleted source {shard}")
            except OSError as e:
                print(f"    WARN could not delete {shard}: {e}")

        print(f"    shard done in {time.perf_counter()-t_s:.1f}s")

    # After all shards processed, write the new index.
    # First, find shards that actually have stripped outputs.
    used_shards = sorted({sh for sh in new_weight_map.values() if (stripped_dir / sh).exists()})
    # Rebuild new_weight_map to drop entries pointing to shards that ended up empty (shouldn't happen, but safety).
    new_weight_map = {k: sh for k, sh in new_weight_map.items() if sh in used_shards}
    new_index = {
        "metadata": (full_index.get("metadata") if full_index else {}),
        "weight_map": new_weight_map,
    }
    with open(stripped_dir / "model.safetensors.index.json", "w") as f:
        json.dump(new_index, f, indent=2)
    print(f"wrote new index with {len(new_weight_map)} tensors across {len(used_shards)} shards")

    elapsed = time.perf_counter() - t0
    print(
        f"\ndone in {elapsed/60:.1f} min\n"
        f"  to experts: {bytes_to_experts/1e9:.1f} GB across {len(saved_layers)} layers\n"
        f"  to stripped: {bytes_to_stripped/1e9:.1f} GB"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
