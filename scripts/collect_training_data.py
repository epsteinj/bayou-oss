"""Collect (hidden_state, expert_inds) pairs across many prompts for predictor training.

Per prompt, we emit a single compact .npz:
  hidden:  [num_layers, num_tokens, hidden_dim]  fp16
  inds:    [num_layers, num_tokens, top_k]       int32

`num_tokens` is `prompt_tokens + decode_tokens` since each forward pass
through the model produces one hidden state per layer for every token in that
pass (prefill processes prompt_tokens at once; each decode step processes 1).

Usage:
  uv run python scripts/collect_training_data.py [--max-tokens 128] [--limit 60]
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from mlx_lm import stream_generate

from bayou.vendor.moss import instrument as moss_instrument
from bayou.vendor.moss.baseline import DEFAULT_MODEL, load_model


def model_moe_info(model) -> tuple[int, int, int]:
    """Returns (num_experts, top_k, hidden_dim). hidden_dim comes from
    model.args because reading it off a quantized gate.weight returns the
    packed dim, not the logical one."""
    from mlx_lm.models.qwen3_moe import Qwen3MoeSparseMoeBlock
    layers = model.layers if hasattr(model, "layers") else model.model.layers
    args = model.args if hasattr(model, "args") else model.model.args
    hidden_dim = args.hidden_size
    for layer in layers:
        if isinstance(layer.mlp, Qwen3MoeSparseMoeBlock):
            return (layer.mlp.num_experts, layer.mlp.top_k, hidden_dim)
    raise RuntimeError("No Qwen3MoeSparseMoeBlock found in model")


def consolidate_records(records, num_layers, top_k, hidden_dim):
    """Stack per-record arrays into per-layer matrices."""
    by_layer_h = defaultdict(list)
    by_layer_i = defaultdict(list)
    for r in records:
        if r.hidden is None:
            continue
        # r.hidden  shape [B, L, hidden] -- B always 1
        # r.inds    shape [B, L, top_k]
        h = r.hidden.reshape(-1, hidden_dim)            # [seq, hidden]
        i = r.inds.reshape(-1, top_k).astype(np.int32)  # [seq, top_k]
        by_layer_h[r.layer].append(h)
        by_layer_i[r.layer].append(i)

    # Stack into [num_layers, num_tokens, ...]. All layers should have the same
    # token count since each forward pass through the model touches every layer.
    sample_layer = next(iter(by_layer_h))
    expected_tokens = sum(h.shape[0] for h in by_layer_h[sample_layer])

    hidden_out = np.zeros((num_layers, expected_tokens, hidden_dim), dtype=np.float16)
    inds_out = np.zeros((num_layers, expected_tokens, top_k), dtype=np.int32)

    for L in range(num_layers):
        if L not in by_layer_h:
            continue
        h_cat = np.concatenate(by_layer_h[L], axis=0)
        i_cat = np.concatenate(by_layer_i[L], axis=0)
        assert h_cat.shape[0] == expected_tokens, (
            f"layer {L} has {h_cat.shape[0]} tokens, expected {expected_tokens}"
        )
        hidden_out[L] = h_cat
        inds_out[L] = i_cat

    return hidden_out, inds_out


def load_rows(path: str, limit: int | None) -> list[dict]:
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows[:limit] if limit else rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument(
        "--prompts", default=str(Path(__file__).parent.parent / "benchmarks/prompts/training.jsonl")
    )
    ap.add_argument("--out", default=str(Path(__file__).parent.parent / "data/training"))
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    print(f"loading model: {args.model}")
    model, tokenizer = load_model(args.model)

    num_experts, top_k, hidden_dim = model_moe_info(model)
    num_layers = len(model.layers if hasattr(model, "layers") else model.model.layers)
    print(
        f"moe config: layers={num_layers}, experts={num_experts}, "
        f"top_k={top_k}, hidden={hidden_dim}"
    )

    rows = load_rows(args.prompts, args.limit)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Save dataset metadata once
    with open(out_dir / "_meta.json", "w") as f:
        json.dump(
            {
                "model_id": args.model,
                "num_layers": num_layers,
                "num_experts": num_experts,
                "top_k": top_k,
                "hidden_dim": hidden_dim,
                "max_tokens": args.max_tokens,
                "prompts_file": args.prompts,
                "num_prompts": len(rows),
                "timestamp": time.time(),
            },
            f,
            indent=2,
        )

    # Warmup
    print("warmup...")
    for _ in stream_generate(model, tokenizer, "Hi.", max_tokens=2):
        pass

    t0_all = time.perf_counter()
    total_tokens = 0
    for i, row in enumerate(rows):
        pid = row["id"]
        prompt = row["prompt"]
        out_path = out_dir / f"{pid}.npz"
        if out_path.exists():
            print(f"[{i+1}/{len(rows)}] {pid}: skipping (exists)")
            continue

        messages = [{"role": "user", "content": prompt}]
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

        t0 = time.perf_counter()
        with moss_instrument.trace_with_hidden(model, args.model, num_experts, top_k) as tr:
            last = None
            for resp in stream_generate(model, tokenizer, text, max_tokens=args.max_tokens):
                moss_instrument.advance_step()
                last = resp

        hidden_arr, inds_arr = consolidate_records(
            tr.records, num_layers, top_k, hidden_dim
        )
        np.savez_compressed(out_path, hidden=hidden_arr, inds=inds_arr)

        elapsed = time.perf_counter() - t0
        n_tok = hidden_arr.shape[1]
        total_tokens += n_tok
        size_mb = out_path.stat().st_size / 1e6
        print(
            f"[{i+1}/{len(rows)}] {pid}: {n_tok} tok x {num_layers} layers, "
            f"{size_mb:.1f} MB, {elapsed:.1f}s "
            f"(decode_tps={(last.generation_tps if last else 0):.1f})"
        )

    elapsed_all = time.perf_counter() - t0_all
    print(
        f"\ndone: {total_tokens} tokens x {num_layers} layers in "
        f"{elapsed_all:.1f}s ({elapsed_all / 60:.1f} min)"
    )


if __name__ == "__main__":
    main()
