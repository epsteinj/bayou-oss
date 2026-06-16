"""Vendored subset of the `moss` MLX runtime: disk-backed, quantized MoE
expert offload with an LRU hot-cache.

This does NOT quantize models — `mlx_lm.convert -q` does that upstream. These
modules run the *already-quantized* experts efficiently on a modest Mac:

  - expert_store: mmap-backed per-layer store of the quantized experts
  - cached_switchglu: keeps K experts resident in MLX RAM (LRU), runs the
    quantized gather_qmm kernel per layer (honors per-layer bits/group_size),
    and warms predicted experts ahead of each block via a linear-probe
    predictor (predictor_w / next_block) when probes are wired.
  - offload: reads the model's quantization config, swaps each MoE block's
    SwitchGLU for the cached variant, and loads per-layer predictor probes
    from a predictors_dir when given (predictive prefetch).
  - lite_construct: skips eager expert allocation for V3-style MoE models
  - predictor / instrument / baseline / trace: probe model + routing-capture
    used by scripts/{collect_training_data,train_predictor}.py to TRAIN the
    prefetch probes (training only; not on the inference hot path).

To prepare a model for offload, see scripts/convert_to_per_expert.py (and
scripts/streaming_convert_v3.py for very large checkpoints). To train prefetch
probes, see scripts/collect_training_data.py + scripts/train_predictor.py.

Vendored under the bayou MIT license (original author: bayou project).
"""
