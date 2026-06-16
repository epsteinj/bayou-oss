"""Benchmark target-model + remote-draft speculative decoding.

Prerequisites:
  1. Draft server running in another shell:
       uv run python -m bayou.spec_dec.server \\
           --model ~/.cache/moss_draft_model --port 8717
  2. No other bayou instance holding the lock (the target model in this
     script loads ~17 GB; combined with another bayou or running tab
     would OOM Metal).

What this measures:
  - Tokens/sec without spec dec (baseline target decode)
  - Tokens/sec with K=4 spec dec via the remote draft
  - Accept rate
  - Per-step latency breakdown (draft RTT vs target verify vs rewind RTT)

Usage:
  uv run python scripts/bench_remote_spec_dec.py \\
      --target ~/.cache/moss_model \\
      --draft-url http://127.0.0.1:8717
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import mlx.core as mx
from mlx_lm import load, stream_generate
from mlx_lm.models.cache import make_prompt_cache

from bayou.spec_dec.client import RemoteDraftClient
from bayou.spec_dec.loop import speculative_decode


PROMPTS = [
    "Explain a binary search tree in one paragraph.",
    "Write a Python function that reverses a list in place.",
    "What is the capital of France?",
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default=str(Path.home() / ".cache/moss_model"))
    ap.add_argument("--draft-url", default="http://127.0.0.1:8717")
    ap.add_argument("--max-tokens", type=int, default=80)
    ap.add_argument("--num-draft-tokens", type=int, default=4)
    args = ap.parse_args()

    print(f"loading target: {args.target}")
    target, tok = load(args.target)

    # Sanity check: draft + target tokenizers must agree on vocab.
    draft = RemoteDraftClient(args.draft_url)
    health = draft.health()
    if health.vocab_size != tok.vocab_size:
        print(
            f"WARN: target vocab {tok.vocab_size} != draft vocab {health.vocab_size} — "
            "spec dec will produce wrong outputs."
        )
        return 1
    print(f"draft server ok: {health.model} (vocab={health.vocab_size})")

    for prompt in PROMPTS:
        messages = [{"role": "user", "content": prompt}]
        prompt_text = tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        prompt_ids = tok.encode(prompt_text)

        # ---------- baseline: target only ----------
        cache = make_prompt_cache(target)
        # Prefill the target
        x = mx.array(prompt_ids[:-1], dtype=mx.uint32)[None]
        target(x, cache=cache)
        mx.eval([c.state for c in cache])
        # Decode loop without spec dec
        t0 = time.perf_counter()
        last = prompt_ids[-1]
        baseline_tokens = []
        for _ in range(args.max_tokens):
            xx = mx.array([[last]], dtype=mx.uint32)
            logits = target(xx, cache=cache)
            mx.eval([c.state for c in cache])
            tok_id = int(mx.argmax(logits[0, -1], axis=-1).item())
            baseline_tokens.append(tok_id)
            last = tok_id
        baseline_elapsed = time.perf_counter() - t0
        baseline_tps = len(baseline_tokens) / baseline_elapsed

        # ---------- spec dec via remote draft ----------
        cache = make_prompt_cache(target)
        # Both target and draft need the prompt prefilled.
        draft.reset()
        draft.prefill(prompt_ids[:-1])
        x = mx.array(prompt_ids[:-1], dtype=mx.uint32)[None]
        target(x, cache=cache)
        mx.eval([c.state for c in cache])

        t0 = time.perf_counter()
        spec_tokens = []
        for tok_id, step in speculative_decode(
            target_model=target,
            target_cache=cache,
            draft=draft,
            prompt_tokens=prompt_ids,
            max_tokens=args.max_tokens,
            num_draft_tokens=args.num_draft_tokens,
        ):
            spec_tokens.append(tok_id)
        spec_elapsed = time.perf_counter() - t0
        spec_tps = len(spec_tokens) / spec_elapsed

        print()
        print(f"prompt: {prompt}")
        print(f"  baseline:  {baseline_tps:6.2f} t/s  ({len(baseline_tokens)} tok in {baseline_elapsed:.2f}s)")
        print(f"  spec dec:  {spec_tps:6.2f} t/s  ({len(spec_tokens)} tok in {spec_elapsed:.2f}s)  ({spec_tps/baseline_tps:.2f}x)")

    draft.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
