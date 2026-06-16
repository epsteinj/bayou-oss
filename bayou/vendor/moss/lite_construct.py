"""Skip-switch_mlp construction patch for V3-family models.

Problem: DeepSeek V3 has 256 routed experts × 60 layers × ~22 MB each ≈ 340 GB
of expert weights. Kimi K2.6 has 384 × 60 × ~22 MB ≈ 510 GB. The MLX
`SwitchGLU` / `QuantizedSwitchLinear` constructor allocates the full
`[n_experts, out, in]` quantized tensor at module init — long before
`mlx_lm.load()` ever calls `load_weights()` to put real values there. On
a 24 GB Mac, that allocation alone OOMs.

Fix: monkey-patch `DeepseekV3MoE.__init__` (and `DeepseekV2MoE.__init__`
for completeness) to skip the `switch_mlp` allocation. The block is
constructed with `switch_mlp = None`. Then later, `offload_experts`
replaces that None with a `CachedSwitchGLU` that reads from disk.

Use:
    from bayou.vendor.moss.lite_construct import patch_v3_lite_construction
    patch_v3_lite_construction()
    model, tok = mlx_lm.load("path/to/stripped_v3_dir")
    offload_experts(model, store, cap=...)

The stripped model dir is produced by streaming_convert_v3.py and contains
no routed-expert tensors — so the load step doesn't need to materialize
them. Only the shared experts, attention, embeddings, and gates load.
"""

from __future__ import annotations

import mlx.nn as nn


def patch_v3_lite_construction() -> None:
    """Replace DeepseekV3MoE.__init__ (and V2's) to skip switch_mlp allocation."""
    try:
        from mlx_lm.models.deepseek_v3 import DeepseekV3MoE, DeepseekV3MLP, MoEGate
        _install_lite_init(DeepseekV3MoE, DeepseekV3MLP, MoEGate)
    except ImportError:
        pass
    try:
        from mlx_lm.models.deepseek_v2 import DeepseekV2MoE, DeepseekV2MLP, MoEGate as MoEGateV2
        _install_lite_init(DeepseekV2MoE, DeepseekV2MLP, MoEGateV2)
    except ImportError:
        pass


def _install_lite_init(MoEClass, MLPClass, GateClass) -> None:
    """Install a lite __init__ on the given MoE module class."""
    if getattr(MoEClass, "_moss_lite_patched", False):
        return

    def lite_init(self, config):
        nn.Module.__init__(self)
        self.config = config
        self.num_experts_per_tok = config.num_experts_per_tok
        # Crucial: skip the SwitchGLU allocation. offload_experts will
        # later replace this with a CachedSwitchGLU.
        self.switch_mlp = None
        self.gate = GateClass(config)
        if config.n_shared_experts is not None:
            intermediate_size = config.moe_intermediate_size * config.n_shared_experts
            self.shared_experts = MLPClass(
                config=config, intermediate_size=intermediate_size
            )
        self.sharding_group = None

    MoEClass.__init__ = lite_init
    MoEClass._moss_lite_patched = True
