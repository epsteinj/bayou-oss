"""Routing-capture hooks for Qwen3 MoE models.

Two capture modes:

  * `trace(...)` captures expert routing only (cheap).
  * `trace_with_hidden(...)` also captures the MoE block's input hidden
    state, which is the training input for the L -> L+k predictor.

Layer tagging is done by walking the model once; everything else is a
context manager that flips global capture state.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field

import mlx.core as mx
import numpy as np

from bayou.vendor.moss.trace import RouteRecord, RoutingTrace


@dataclass
class _InstrumentationContext:
    active: bool = False
    capture_hidden: bool = False
    trace: RoutingTrace | None = None
    current_step: int = -1  # -1 = prefill, 0..N = decode steps
    pending: list = field(default_factory=list)  # (layer, step, inds_mx, scores_mx, hidden_mx_or_None)


CTX = _InstrumentationContext()


def patch_qwen3_moe() -> None:
    """Install routing-capture hook on Qwen3MoeSparseMoeBlock."""
    from mlx_lm.models.qwen3_moe import Qwen3MoeSparseMoeBlock

    if getattr(Qwen3MoeSparseMoeBlock, "_moss_patched", False):
        return

    def instrumented_call(self, x: mx.array) -> mx.array:
        # Optionally retain x for hidden-state capture before any in-place ops.
        captured_x = x if (CTX.active and CTX.capture_hidden) else None

        gates = self.gate(x)
        gates = mx.softmax(gates, axis=-1, precise=True)
        k = self.top_k
        inds = mx.argpartition(gates, kth=-k, axis=-1)[..., -k:]
        scores = mx.take_along_axis(gates, inds, axis=-1)
        if self.norm_topk_prob:
            scores = scores / mx.sum(scores, axis=-1, keepdims=True)

        if CTX.active and CTX.trace is not None:
            layer_idx = getattr(self, "_moss_layer_idx", -1)
            CTX.pending.append((layer_idx, CTX.current_step, inds, scores, captured_x))

        y = self.switch_mlp(x, inds)
        y = (y * scores[..., None]).sum(axis=-2)
        return y

    Qwen3MoeSparseMoeBlock.__call__ = instrumented_call
    Qwen3MoeSparseMoeBlock._moss_patched = True


def patch_deepseek_v3_moe() -> None:
    """Install routing-capture hook on DeepseekV3MoE (also used by Kimi K2/K2.6).

    The MoE block's input `x` is what we train predictors on. The block's
    internal `gate` returns `(inds, scores)` rather than raw gate logits,
    so we capture those after the call. The shared expert path is left
    intact; we only record the routed-expert decisions."""
    try:
        from mlx_lm.models.deepseek_v3 import DeepseekV3MoE
    except ImportError:
        return

    if getattr(DeepseekV3MoE, "_moss_patched", False):
        return

    def instrumented_call(self, x: mx.array) -> mx.array:
        captured_x = x if (CTX.active and CTX.capture_hidden) else None

        # sharding_group sum_gradients is a no-op on single-rank, so we don't
        # replicate it here — just call the gate directly.
        inds, scores = self.gate(x)

        if CTX.active and CTX.trace is not None:
            layer_idx = getattr(self, "_moss_layer_idx", -1)
            CTX.pending.append((layer_idx, CTX.current_step, inds, scores, captured_x))

        y = self.switch_mlp(x, inds)
        y = (y * scores[..., None]).sum(axis=-2).astype(y.dtype)
        if self.config.n_shared_experts is not None:
            y = y + self.shared_experts(x)
        return y

    DeepseekV3MoE.__call__ = instrumented_call
    DeepseekV3MoE._moss_patched = True


def _moe_classes() -> tuple:
    classes = []
    try:
        from mlx_lm.models.qwen3_moe import Qwen3MoeSparseMoeBlock
        classes.append(Qwen3MoeSparseMoeBlock)
    except ImportError:
        pass
    try:
        from mlx_lm.models.deepseek_v3 import DeepseekV3MoE
        classes.append(DeepseekV3MoE)
    except ImportError:
        pass
    try:
        from mlx_lm.models.deepseek_v2 import DeepseekV2MoE
        classes.append(DeepseekV2MoE)
    except ImportError:
        pass
    return tuple(classes)


def tag_layers(model) -> list[int]:
    """Annotate each MoE block with its decoder-layer index. Returns the
    list of MoE-bearing layer indices. Works for both Qwen3 and V3-family."""
    classes = _moe_classes()
    moe_indices = []
    layers = model.layers if hasattr(model, "layers") else model.model.layers
    for i, layer in enumerate(layers):
        if isinstance(layer.mlp, classes):
            layer.mlp._moss_layer_idx = i
            moe_indices.append(i)
    return moe_indices


def _flush_pending() -> None:
    """Materialize all buffered mx.arrays and convert to numpy records.

    We cast to int32/float32 inside MLX before going to numpy because
    numpy can't read bfloat16/float16 via the buffer protocol. Hidden states
    are kept as fp16 on disk but cast to fp32 in-flight for numpy interop.
    """
    if not CTX.pending or CTX.trace is None:
        return

    cast = []
    for layer, step, inds, scores, hidden in CTX.pending:
        ci = inds.astype(mx.int32)
        cs = scores.astype(mx.float32)
        ch = hidden.astype(mx.float32) if hidden is not None else None
        cast.append((layer, step, ci, cs, ch))

    arrs = []
    for _, _, ci, cs, ch in cast:
        arrs.append(ci)
        arrs.append(cs)
        if ch is not None:
            arrs.append(ch)
    mx.eval(*arrs)

    for layer, step, ci, cs, ch in cast:
        inds_np = np.array(ci, copy=True)
        scores_np = np.array(cs, copy=True)
        hidden_np = None
        if ch is not None:
            hidden_np = np.array(ch, copy=True).astype(np.float16)
        CTX.trace.records.append(
            RouteRecord(
                layer=layer, step=step, inds=inds_np, scores=scores_np, hidden=hidden_np
            )
        )
    CTX.pending.clear()


def advance_step() -> None:
    """Call between decode steps; flushes pending arrays and increments step."""
    _flush_pending()
    CTX.current_step += 1


@contextmanager
def trace(model, model_id: str, num_experts: int, top_k: int):
    """Capture routing decisions only (no hidden states)."""
    yield from _trace(model, model_id, num_experts, top_k, capture_hidden=False)


@contextmanager
def trace_with_hidden(model, model_id: str, num_experts: int, top_k: int):
    """Capture routing decisions AND MoE-input hidden states.

    Hidden state size: [seq_len, hidden_dim] fp16 per call. For
    Qwen3-30B-A3B that's seq_len * 2048 * 2 bytes per layer per pass.
    A 128-decode-token prompt yields ~10 MB of hidden states. Allocate
    accordingly.
    """
    yield from _trace(model, model_id, num_experts, top_k, capture_hidden=True)


def _trace(model, model_id: str, num_experts: int, top_k: int, capture_hidden: bool):
    patch_qwen3_moe()
    patch_deepseek_v3_moe()
    moe_layers = tag_layers(model)
    num_layers = len(model.layers) if hasattr(model, "layers") else len(model.model.layers)

    CTX.trace = RoutingTrace(
        model_id=model_id,
        num_layers=num_layers,
        num_experts=num_experts,
        top_k=top_k,
        moe_layer_indices=moe_layers,
    )
    CTX.active = True
    CTX.capture_hidden = capture_hidden
    CTX.current_step = -1
    CTX.pending.clear()

    try:
        yield CTX.trace
    finally:
        _flush_pending()
        CTX.active = False
        CTX.capture_hidden = False
