"""Train per-layer linear probes that predict layer L+lookahead's expert top-k
from layer L's hidden state. Evaluate top-N recall on a held-out prompt split.

Usage:
  uv run python scripts/train_predictor.py [--lookahead 1] [--epochs 5]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from bayou.vendor.moss.predictor import (
    DatasetSplit,
    LinearProbe,
    eval_topn_recall,
    load_layer_pair,
    save_probe,
    train_probe,
)


def split_prompts(prompts: list[str], holdout_per_kind: int = 1, seed: int = 0) -> tuple[list[str], list[str]]:
    """Hold out a fixed-per-kind sample for eval, keep the rest for training."""
    rng = np.random.default_rng(seed)
    by_kind: dict[str, list[str]] = {}
    for pid in prompts:
        kind = pid.rsplit("_", 1)[0]
        by_kind.setdefault(kind, []).append(pid)

    eval_set, train_set = [], []
    for kind, ids in by_kind.items():
        ids = sorted(ids)
        rng.shuffle(ids)
        eval_set.extend(ids[:holdout_per_kind])
        train_set.extend(ids[holdout_per_kind:])
    return train_set, eval_set


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(Path(__file__).parent.parent / "data/training"))
    ap.add_argument("--lookahead", type=int, default=1, help="Predict layer L + lookahead")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--ns", type=int, nargs="+", default=[8, 16, 32, 64])
    ap.add_argument("--layers", type=str, default=None,
                    help="Comma-separated layer indices to train (default: all valid)")
    ap.add_argument(
        "--out", default=str(Path(__file__).parent.parent / "data/predictors"),
    )
    args = ap.parse_args()

    data_dir = Path(args.data)
    meta_path = data_dir / "_meta.json"
    if not meta_path.exists():
        print(f"missing {meta_path} -- run collect_training_data.py first")
        return
    with open(meta_path) as f:
        meta = json.load(f)
    num_layers = meta["num_layers"]
    num_experts = meta["num_experts"]
    hidden_dim = meta["hidden_dim"]
    top_k = meta["top_k"]

    # Discover prompts from .npz files
    prompts = sorted({p.stem for p in data_dir.glob("*.npz")})
    if not prompts:
        print(f"no prompts in {data_dir}")
        return
    train_prompts, eval_prompts = split_prompts(prompts)
    print(f"prompts: {len(train_prompts)} train, {len(eval_prompts)} eval")
    print(f"holdout eval set: {eval_prompts}")

    # Layer pairs to train
    if args.layers:
        layers_from = [int(x) for x in args.layers.split(",")]
    else:
        layers_from = list(range(num_layers - args.lookahead))
    print(f"training {len(layers_from)} layer pairs at lookahead={args.lookahead}")

    out_dir = Path(args.out) / f"lookahead_{args.lookahead}"
    out_dir.mkdir(parents=True, exist_ok=True)

    results = []
    t0 = time.perf_counter()
    for layer_from in layers_from:
        layer_to = layer_from + args.lookahead
        if layer_to >= num_layers:
            continue
        t_l = time.perf_counter()
        split = load_layer_pair(
            data_dir, layer_from, layer_to, num_experts, train_prompts, eval_prompts
        )
        if split is None:
            print(f"  layer {layer_from} -> {layer_to}: no data, skipping")
            continue
        model, hist = train_probe(
            split,
            hidden_dim=hidden_dim,
            num_experts=num_experts,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
        )
        recalls = eval_topn_recall(model, split, ns=args.ns)
        elapsed = time.perf_counter() - t_l

        # Persist weights so the runtime can load them later.
        save_probe(model, out_dir / f"probe_L{layer_from:02d}_to_L{layer_to:02d}")

        line = f"L{layer_from:>2} -> L{layer_to:<2}  "
        line += "  ".join(f"top{N}={recalls.get(N, float('nan')):.3f}" for N in args.ns)
        line += f"  loss={hist['history'][-1]['loss']:.4f}  ({elapsed:.1f}s)"
        print(line)
        results.append({
            "layer_from": layer_from,
            "layer_to": layer_to,
            "recalls": {str(k): v for k, v in recalls.items()},
            "final_loss": hist["history"][-1]["loss"],
            "elapsed_s": elapsed,
        })

    total = time.perf_counter() - t0
    print(f"\ntotal: {total:.1f}s ({total/60:.1f} min)")

    # Aggregate stats
    print("\n=== aggregate ===")
    for N in args.ns:
        vals = [r["recalls"][str(N)] for r in results if str(N) in r["recalls"]]
        if vals:
            print(f"  top-{N:<3} recall   mean={np.mean(vals):.3f}  "
                  f"min={np.min(vals):.3f}  max={np.max(vals):.3f}  "
                  f"median={np.median(vals):.3f}")

    summary_path = out_dir / "summary.json"
    with open(summary_path, "w") as f:
        json.dump({
            "lookahead": args.lookahead,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "num_train_prompts": len(train_prompts),
            "num_eval_prompts": len(eval_prompts),
            "ns": args.ns,
            "results": results,
        }, f, indent=2)
    print(f"\nsaved {summary_path}")


if __name__ == "__main__":
    main()
