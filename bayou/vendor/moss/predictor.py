"""Linear-probe predictor: hidden state at layer L -> top-N experts at layer L+k.

This is the floor model for Phase 2. The router itself is a Linear(hidden, num_experts),
so a linear probe on layer L predicting layer L+1 is asking 'can a linear function
of h_L approximate the L+1 router?'  If even this gives modest recall the thesis
gets oxygen. If it doesn't, we need a non-linear predictor.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, asdict
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np


# ---------- persistence ----------

def save_probe(model: "LinearProbe", path: str | Path) -> None:
    """Save linear-probe weights to a .npz at the given path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    w = np.array(model.proj.weight.astype(mx.float32), copy=True)
    b = np.array(model.proj.bias.astype(mx.float32), copy=True)
    np.savez(path.with_suffix(".npz"), weight=w, bias=b)


def load_probe(path: str | Path, hidden_dim: int, num_experts: int) -> "LinearProbe":
    """Load a linear probe whose weights live at the given .npz."""
    path = Path(path).with_suffix(".npz")
    data = np.load(path)
    model = LinearProbe(hidden_dim, num_experts)
    model.proj.weight = mx.array(data["weight"].astype(np.float32))
    model.proj.bias = mx.array(data["bias"].astype(np.float32))
    mx.eval(model.parameters())
    return model


# ---------- model ----------

class LinearProbe(nn.Module):
    def __init__(self, hidden_dim: int, num_experts: int):
        super().__init__()
        self.proj = nn.Linear(hidden_dim, num_experts, bias=True)

    def __call__(self, x: mx.array) -> mx.array:
        return self.proj(x)


# ---------- data ----------

@dataclass
class DatasetSplit:
    """Train/eval split materialized into MLX arrays."""
    train_hidden: mx.array     # [N_train, hidden_dim]
    train_targets: mx.array    # [N_train, num_experts] multi-hot
    eval_hidden: mx.array      # [N_eval, hidden_dim]
    eval_targets_inds: mx.array  # [N_eval, top_k] (raw expert indices)
    num_experts: int
    top_k: int


def load_layer_pair(
    data_dir: Path,
    layer_from: int,
    layer_to: int,
    num_experts: int,
    train_prompts: list[str],
    eval_prompts: list[str],
) -> DatasetSplit | None:
    """Load the (hidden_at_L, inds_at_L+k) data for one layer pair across prompts.

    Returns None if no data found."""
    def collect(prompts):
        Hs, Is = [], []
        for pid in prompts:
            p = data_dir / f"{pid}.npz"
            if not p.exists():
                continue
            d = np.load(p)
            h = d["hidden"][layer_from]   # [tokens, hidden_dim]
            i = d["inds"][layer_to]       # [tokens, top_k]
            Hs.append(h)
            Is.append(i)
        if not Hs:
            return None, None
        return np.concatenate(Hs, axis=0), np.concatenate(Is, axis=0)

    train_h, train_i = collect(train_prompts)
    eval_h, eval_i = collect(eval_prompts)
    if train_h is None or eval_h is None:
        return None

    # Build multi-hot targets for training.
    n_train, top_k = train_i.shape
    train_targets = np.zeros((n_train, num_experts), dtype=np.float32)
    train_targets[np.arange(n_train)[:, None], train_i] = 1.0

    return DatasetSplit(
        train_hidden=mx.array(train_h.astype(np.float32)),
        train_targets=mx.array(train_targets),
        eval_hidden=mx.array(eval_h.astype(np.float32)),
        eval_targets_inds=mx.array(eval_i.astype(np.int32)),
        num_experts=num_experts,
        top_k=top_k,
    )


# ---------- training ----------

def train_probe(
    split: DatasetSplit,
    hidden_dim: int,
    num_experts: int,
    epochs: int = 5,
    batch_size: int = 256,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    seed: int = 0,
) -> tuple[LinearProbe, dict]:
    """Train a linear probe with BCE-with-logits on multi-hot targets."""
    rng = np.random.default_rng(seed)

    model = LinearProbe(hidden_dim, num_experts)
    optimizer = optim.AdamW(learning_rate=lr, weight_decay=weight_decay)

    def loss_fn(m, x, y):
        logits = m(x)
        # mean BCE with logits over experts and batch
        return nn.losses.binary_cross_entropy(logits, y, with_logits=True, reduction="mean")

    n = split.train_hidden.shape[0]
    loss_and_grad = nn.value_and_grad(model, loss_fn)

    history = []
    for epoch in range(epochs):
        order = rng.permutation(n)
        epoch_losses = []
        for start in range(0, n, batch_size):
            idx = order[start : start + batch_size]
            x_b = split.train_hidden[mx.array(idx)]
            y_b = split.train_targets[mx.array(idx)]
            loss, grads = loss_and_grad(model, x_b, y_b)
            optimizer.update(model, grads)
            mx.eval(model.parameters(), optimizer.state)
            epoch_losses.append(loss.item())
        history.append({"epoch": epoch, "loss": float(np.mean(epoch_losses))})

    return model, {"history": history}


# ---------- evaluation ----------

def eval_topn_recall(
    model: LinearProbe,
    split: DatasetSplit,
    ns: list[int] = (8, 16, 32),
) -> dict:
    """For each N, fraction of true top-k experts that appear in predictor's top-N."""
    logits = model(split.eval_hidden)
    # ensure on host
    logits_np = np.array(logits.astype(mx.float32), copy=True)
    targets_np = np.array(split.eval_targets_inds, copy=True)

    n_eval, num_experts = logits_np.shape
    top_k = targets_np.shape[1]

    recalls = {}
    for N in ns:
        if N > num_experts:
            continue
        # argpartition for top-N (descending). Get indices of top-N predictions per row.
        topN_inds = np.argpartition(-logits_np, kth=N - 1, axis=1)[:, :N]
        # For each row, count how many of the top_k actual experts are in topN_inds
        hits = 0
        total = 0
        for r in range(n_eval):
            actual = set(int(e) for e in targets_np[r])
            pred = set(int(e) for e in topN_inds[r])
            hits += len(actual & pred)
            total += top_k
        recalls[N] = hits / total
    return recalls
