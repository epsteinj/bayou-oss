"""Replace every SwitchGLU in a loaded model with a CachedSwitchGLU.

Strategy: load the model normally with mlx_lm (uses ~17 GB of expert
weights temporarily), then swap out each MoE layer's switch_mlp for a
CachedSwitchGLU. Python/MLX drops the original references and frees the
memory; CachedSwitchGLU only holds `cap` experts × 48 layers × ~2.65 MB
in MLX memory.

The model continues to work correctly because CachedSwitchGLU has the
same external interface as SwitchGLU (`__call__(x, indices)`).

When `predictors_dir` is given, each block also gets a linear-probe
predictor wired up plus a reference to the next MoE block, so during
forward each block predicts and warms its successor (see CachedSwitchGLU).
"""

from __future__ import annotations

import gc
import json
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np

from bayou.vendor.moss.cached_switchglu import CachedSwitchGLU
from bayou.vendor.moss.expert_store import ExpertStore


def _resolve_moe_classes():
    """Return the tuple of MoE block classes we can offload, in priority order.
    Each ships its routed experts in a `switch_mlp` attribute that's a
    SwitchGLU/QuantizedSwitchGLU — that's the interface CachedSwitchGLU
    drops in for. Shared experts (V3 family) are left alone."""
    classes = []
    try:
        from mlx_lm.models.qwen3_moe import Qwen3MoeSparseMoeBlock
        classes.append(Qwen3MoeSparseMoeBlock)
    except ImportError:
        pass
    try:
        # Qwen3.5 / Qwen3.6 (qwen3_5_moe) wraps a TextModel that uses
        # Qwen3NextSparseMoeBlock as its MoE block.
        from mlx_lm.models.qwen3_next import Qwen3NextSparseMoeBlock
        classes.append(Qwen3NextSparseMoeBlock)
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


def _cfg_get(cfg, *names):
    """Read a field from a model-config object that may be either an
    attribute-style ModelArgs or a plain dict (mlx_lm doesn't recursively
    wrap nested configs like Qwen3.6's text_config)."""
    for name in names:
        if isinstance(cfg, dict):
            if name in cfg and cfg[name] is not None:
                return cfg[name]
        else:
            if hasattr(cfg, name):
                v = getattr(cfg, name)
                if v is not None:
                    return v
    return None


_PROJECTIONS = ("gate_proj", "up_proj", "down_proj")


def _load_quant_config(model_dir: str | Path | None) -> dict | None:
    """Read the quantization sub-dict from config.json. Returns None if no
    model_dir given or no quantization recorded. mlx_lm strips this off the
    runtime args object after applying it, so we have to go back to disk."""
    if model_dir is None:
        return None
    cfg_path = Path(model_dir) / "config.json"
    if not cfg_path.exists():
        return None
    with open(cfg_path) as f:
        cfg = json.load(f)
    return cfg.get("quantization") or None


def _layer_switch_mlp_bits(
    quant_config: dict, layer_idx: int, default_bits: int, default_gs: int
) -> tuple[int, int] | None:
    """Determine (bits, group_size) for layer N's switch_mlp projections.
    Returns None if the projections have non-uniform bits/group_size (e.g.
    Qwen3.6 OptiQ layers 1/3/39 where gate_proj and up_proj differ) — those
    layers can't share a single compiled gather_qmm kernel and must stay
    resident as the model's original SwitchGLU.

    The path layout is `[language_model.]model.layers.{N}.mlp.switch_mlp.{proj}`.
    We try both prefixed and bare forms."""
    seen: set[tuple[int, int]] = set()
    for proj in _PROJECTIONS:
        candidates = [
            f"language_model.model.layers.{layer_idx}.mlp.switch_mlp.{proj}",
            f"model.layers.{layer_idx}.mlp.switch_mlp.{proj}",
        ]
        cfg = None
        for k in candidates:
            if k in quant_config:
                cfg = quant_config[k]
                break
        if cfg is None:
            # No per-tensor override → falls back to defaults.
            seen.add((default_bits, default_gs))
        else:
            seen.add((int(cfg.get("bits", default_bits)), int(cfg.get("group_size", default_gs))))
    if len(seen) != 1:
        return None
    return next(iter(seen))


def _num_routed_experts(args):
    """Different model families expose the routed-expert count differently."""
    v = _cfg_get(args, "num_experts", "n_routed_experts")
    if v is None:
        raise AttributeError("model args lacks num_experts / n_routed_experts")
    return v


def offload_experts(
    model,
    store: ExpertStore,
    cap: int,
    group_size: int = 64,
    bits: int = 4,
    predictors_dir: str | Path | None = None,
    predict_top_n: int = 16,
    predict_lookahead: int = 1,
    async_loader=None,
    model_dir: str | Path | None = None,
) -> int:
    """Replace every MoE layer's `switch_mlp` with a CachedSwitchGLU.
    Returns the number of layers replaced.

    Supports Qwen3 MoE (`Qwen3MoeSparseMoeBlock`) and DeepSeek V3 / Kimi K2
    (`DeepseekV3MoE`). In both cases the routed experts live in a
    `switch_mlp` SwitchGLU; shared experts (V3) stay resident."""
    moe_classes = _resolve_moe_classes()
    if not moe_classes:
        raise RuntimeError("no supported MoE classes found in mlx_lm")

    # Multimodal wrappers (Kimi K2.5, Qwen3.6 / qwen3_5_moe) wrap a TextModel
    # under .language_model whose .args is the real attribute-based config.
    # Prefer that over walking through .text_config (which on these wrappers
    # is a raw dict, not an attr object).
    if hasattr(model, "language_model") and hasattr(model.language_model, "args"):
        args = model.language_model.args
    elif hasattr(model, "args"):
        args = model.args
    else:
        args = model.model.args
    nested = _cfg_get(args, "text_config")
    if nested is not None:
        args = nested
    hidden_dim = _cfg_get(args, "hidden_size")
    intermediate_dim = _cfg_get(args, "moe_intermediate_size")
    num_experts = _num_routed_experts(args)

    layers = model.layers if hasattr(model, "layers") else model.model.layers

    # OptiQ models (e.g. Qwen3.6-A3B) quantize different (layer, projection)
    # combinations at different bit-widths. The CachedSwitchGLU compute kernel
    # bakes one `bits` value into its compiled gather_qmm, so we can only
    # offload a layer when all 3 switch_mlp projections share the same
    # (bits, group_size). Mixed-precision-within-layer layers stay resident.
    quant_config = _load_quant_config(model_dir)

    # Phase 1: scan layers. Decide per-layer whether to offload, and if so at
    # what bits. Drop the original switch_mlp only for layers we'll offload —
    # leave mixed-precision layers as-is.
    plan: list[tuple[int, int, int]] = []  # (layer_idx, bits, group_size)
    skipped_mixed: list[int] = []
    for layer_idx, layer in enumerate(layers):
        if not isinstance(layer.mlp, moe_classes):
            continue
        if quant_config is None:
            layer_bits, layer_gs = bits, group_size
        else:
            res = _layer_switch_mlp_bits(quant_config, layer_idx, bits, group_size)
            if res is None:
                skipped_mixed.append(layer_idx)
                continue
            layer_bits, layer_gs = res
        layer.mlp.switch_mlp = None
        plan.append((layer_idx, layer_bits, layer_gs))
    if skipped_mixed:
        print(
            f"[moss.offload] {len(skipped_mixed)} layer(s) have mixed bits across "
            f"switch_mlp projections (OptiQ); leaving resident: {skipped_mixed}",
            file=sys.stderr,
        )
    gc.collect()
    mx.clear_cache()

    # Phase 2: construct cached blocks one at a time, freeing constructor
    # intermediates between iterations.
    moe_layer_idxs = [li for li, _, _ in plan]
    for layer_idx, layer_bits, layer_gs in plan:
        cached = CachedSwitchGLU(
            hidden_dim=hidden_dim,
            intermediate_dim=intermediate_dim,
            num_experts=num_experts,
            cap=cap,
            store=store,
            layer_idx=layer_idx,
            group_size=layer_gs,
            bits=layer_bits,
        )
        layers[layer_idx].mlp.switch_mlp = cached
        gc.collect()
        mx.clear_cache()

    # Phase 3 (Phase 7 wiring): link siblings and load predictor probes.
    if predictors_dir is not None:
        pred_dir = Path(predictors_dir)
        wired = 0
        idx_set = set(moe_layer_idxs)
        for layer_idx in moe_layer_idxs:
            target = layer_idx + predict_lookahead
            if target not in idx_set:
                continue
            block = layers[layer_idx].mlp.switch_mlp
            next_block = layers[target].mlp.switch_mlp
            probe_path = pred_dir / f"probe_L{layer_idx:02d}_to_L{target:02d}.npz"
            if not probe_path.exists():
                continue
            data = np.load(probe_path)
            block.predictor_w = mx.array(data["weight"].astype(np.float32))
            block.predictor_b = mx.array(data["bias"].astype(np.float32))
            mx.eval(block.predictor_w, block.predictor_b)
            block.next_block = next_block
            block.predict_top_n = predict_top_n
            block.async_loader = async_loader
            wired += 1
        gc.collect()
        mx.clear_cache()

    return len(moe_layer_idxs)
