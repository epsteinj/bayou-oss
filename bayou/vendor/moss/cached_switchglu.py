"""Cached SwitchGLU: holds `cap` experts in MLX memory; reads others from disk on demand.

Drop-in replacement for `mlx_lm.models.switch_layers.SwitchGLU` inside
`Qwen3MoeSparseMoeBlock`. Each MoE block call:
  1. Determines the unique experts needed (from the routing indices).
  2. Loads any not-yet-resident experts from disk via ExpertStore.
  3. Stacks the `unique` experts (typically small, top-k≤8) into temporary
     tensors and runs `mx.gather_qmm` directly on those.
  4. Remaps indices from expert IDs to positions in the temp stack.

We avoid pre-allocating a `[cap, ...]` stacked tensor and writing into
slots — slot writes create large copies in MLX's graph and OOM the
machine. Instead we keep per-expert mx.arrays in a Python dict and
stack only what's needed per call.

Phase 7: if `predictor_w` and `next_block` are wired up, each call first
runs a linear-probe prediction on its input hidden state to guess the
NEXT MoE block's expert set, and either warms it sync (loads into MLX
cache directly) or async (asks AsyncExpertLoader to warm the OS page
cache so the next block's sync read hits memory).
"""

from __future__ import annotations

import time
from collections import OrderedDict

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from mlx_lm.models.activations import swiglu

from bayou.vendor.moss.expert_store import ExpertStore


class CachedSwitchGLU(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        intermediate_dim: int,
        num_experts: int,
        cap: int,
        store: ExpertStore,
        layer_idx: int,
        group_size: int = 64,
        bits: int = 4,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.intermediate_dim = intermediate_dim
        self.num_experts = num_experts
        self.cap = cap
        self.store = store
        self.layer_idx = layer_idx
        self.group_size = group_size
        self.bits = bits

        # Cache: expert_id -> dict of mx.arrays
        #   { "gate_proj": {"weight": ..., "scales": ..., "biases": ...},
        #     "up_proj":   {...}, "down_proj": {...} }
        self.cache: dict[int, dict] = {}
        self.lru: "OrderedDict[int, bool]" = OrderedDict()

        self.stats_hits = 0
        self.stats_misses = 0
        self.stats_load_time = 0.0
        # Separate accounting for warm-time vs call-time so we can tell if
        # the predictor actually moved the forward-pass hit rate. Warm-time
        # misses are guaranteed (the first time we load any expert), and
        # mixing them into the call-time metric obscures the real signal.
        self.stats_call_hits = 0
        self.stats_call_misses = 0
        self.stats_warm_hits = 0
        self.stats_warm_misses = 0
        # Tracks whether we are inside a warm() / predict_and_warm() call so
        # _ensure_loaded_transient can attribute the hit/miss correctly.
        self._in_warm = False

        # Telemetry taps for the desktop harness (last router selection /
        # last predictor prefetch for this block). Populated per forward.
        self.last_fired: list[int] = []
        self.last_predicted: list[int] = []

        # ------- Phase 7: predictor wiring (set after construction) -------
        # `predictor_w` and `predictor_b` are the linear probe trained to
        # map THIS block's input hidden state -> NEXT block's expert logits.
        # `next_block` is the sibling we warm. `async_loader` (if set) means
        # warm via OS page cache; otherwise warm sync into MLX cache.
        self.predictor_w: mx.array | None = None
        self.predictor_b: mx.array | None = None
        self.next_block: "CachedSwitchGLU | None" = None
        self.predict_top_n: int = 16
        self.async_loader = None  # AsyncExpertLoader | None

        self.stats_predicts = 0
        self.stats_predict_warmed = 0
        # Phase 6.5: periodic clear_cache. mx.clear_cache returns
        # freed-but-retained allocator buffers to the OS. Without it, evicted
        # experts' bytes stay in the MLX pool. Track evictions per block and
        # clear_cache when threshold hit.
        self._evictions_since_clear = 0
        self.clear_cache_every = 8

        # Skip-LRU-during-prefill (Phase 7 follow-up). Prefill calls have
        # T > 1 in the routing-index tensor; we set this flag at the top
        # of __call__ and the eviction loop respects it.
        self._prefill_mode = False

        # Compiled compute kernel: bind group_size + bits via closure so
        # only mx.array arguments cross into mx.compile's signature.
        # MLX caches the compiled Metal kernel keyed on input shapes;
        # the same kernel is reused for every layer and every call after
        # the first trace.
        gs = self.group_size
        bts = self.bits

        @mx.compile
        def _compute(
            x: mx.array,
            slot_indices: mx.array,
            gate_w: mx.array, gate_s: mx.array, gate_b: mx.array,
            up_w: mx.array, up_s: mx.array, up_b: mx.array,
            down_w: mx.array, down_s: mx.array, down_b: mx.array,
        ) -> mx.array:
            x_ex = mx.expand_dims(x, (-2, -3))
            x_up = mx.gather_qmm(
                x_ex, up_w, up_s, up_b,
                rhs_indices=slot_indices, transpose=True,
                group_size=gs, bits=bts, mode="affine",
            )
            x_gate = mx.gather_qmm(
                x_ex, gate_w, gate_s, gate_b,
                rhs_indices=slot_indices, transpose=True,
                group_size=gs, bits=bts, mode="affine",
            )
            h = swiglu(x_gate, x_up)
            out = mx.gather_qmm(
                h, down_w, down_s, down_b,
                rhs_indices=slot_indices, transpose=True,
                group_size=gs, bits=bts, mode="affine",
            )
            return out.squeeze(-2)

        self._compute_compiled = _compute

    # ------- Phase 7 prediction -------

    def predict_next(self, x: mx.array) -> list[int] | None:
        """Run the linear probe on `x` and return predicted top-N expert IDs
        for the next block. Returns None if predictor not wired."""
        if self.predictor_w is None or self.next_block is None:
            return None
        # Flatten to (N, hidden_dim) and average across tokens for stability;
        # decode is typically N=1 so this is a no-op.
        x2 = x.reshape(-1, x.shape[-1]).astype(mx.float32)
        if x2.shape[0] > 1:
            x2 = mx.mean(x2, axis=0, keepdims=True)
        logits = x2 @ self.predictor_w.T + self.predictor_b  # [1, num_experts]
        # Move to host to argpartition cheaply (num_experts=128, tiny).
        logits_np = np.array(logits[0].astype(mx.float32))
        n = min(self.predict_top_n, self.next_block.cap)
        n = max(1, min(n, logits_np.shape[0]))
        if n >= logits_np.shape[0]:
            top = list(range(logits_np.shape[0]))
        else:
            top = np.argpartition(-logits_np, kth=n - 1)[:n].tolist()
        return [int(e) for e in top]

    def fire_warm(self, predicted: list[int]) -> None:
        """Issue warming for the predicted experts on next_block."""
        if not predicted or self.next_block is None:
            return
        if self.async_loader is not None:
            self.async_loader.request_many(self.next_block.layer_idx, predicted)
        else:
            self.next_block.warm(predicted)
        self.stats_predict_warmed += len(predicted)

    # ------- slot management -------

    def _ensure_loaded_transient(self, expert_id: int) -> dict:
        """Return the expert's weights, loading from disk if not cached.

        The result is *also* placed into the LRU cache (subject to eviction)
        for the next call. But the caller holds a direct reference for the
        duration of this forward pass, so eviction can't pull it out from
        under them.

        During prefill (self._prefill_mode=True) we skip the LRU eviction
        loop entirely. Prefill processes many tokens in one shot and
        typically wants ALL the model's commonly-used experts; evicting
        between layers within a single prefill just causes thrash. The
        forward path holds direct refs so the cache growth is bounded by
        the prefill's actual unique-expert demand. After prefill, the next
        decode call's eviction loop will trim back to `cap`.
        """
        if expert_id in self.cache:
            self.stats_hits += 1
            if self._in_warm:
                self.stats_warm_hits += 1
            else:
                self.stats_call_hits += 1
            self.lru.move_to_end(expert_id)
            return self.cache[expert_id]
        self.stats_misses += 1
        if self._in_warm:
            self.stats_warm_misses += 1
        else:
            self.stats_call_misses += 1
        t0 = time.perf_counter()
        # Evict LRU to make room before the read, and pass the evicted IDs
        # to the store so it can drop their entries from its layer dict —
        # otherwise MLX can't free the buffers because the dict still holds
        # references.
        evicted_ids: list[int] = []
        if not self._prefill_mode:
            while len(self.cache) >= self.cap:
                evict_id, _ = self.lru.popitem(last=False)
                del self.cache[evict_id]
                evicted_ids.append(evict_id)
                self._evictions_since_clear += 1
        weights = self.store.read_expert(
            self.layer_idx, expert_id, drop_experts=evicted_ids
        )
        self.cache[expert_id] = weights
        self.lru[expert_id] = True
        self.stats_load_time += time.perf_counter() - t0

        # Phase 6.5: periodically force MLX allocator to return freed bytes
        # to the OS. Without this the allocator's retained pool grows
        # unboundedly even though no live references remain.
        if (
            self.clear_cache_every > 0
            and self._evictions_since_clear >= self.clear_cache_every
        ):
            mx.clear_cache()
            self._evictions_since_clear = 0

        return weights

    def warm(self, expert_ids) -> None:
        self._in_warm = True
        try:
            for e in expert_ids:
                self._ensure_loaded_transient(int(e))
        finally:
            self._in_warm = False

    # ------- forward -------

    def __call__(self, x: mx.array, indices: mx.array) -> mx.array:
        # Phase 7: predict-and-warm BEFORE the forward, so OS-page-cache
        # warming (async path) or MLX-cache warming (sync path) overlaps
        # with the upcoming compute and disk reads for THIS layer's experts.
        if self.predictor_w is not None and self.next_block is not None:
            predicted = self.predict_next(x)
            if predicted is not None:
                self.stats_predicts += 1
                self.last_predicted = list(predicted)   # telemetry tap
                self.fire_warm(predicted)

        # Snapshot indices on host to know which experts are needed.
        inds_np = np.array(indices.astype(mx.int32))
        unique = sorted({int(e) for e in inds_np.flatten()})
        # Telemetry tap: the experts the router actually selected this forward.
        # Read by the desktop harness to drive the live brain visualization.
        self.last_fired = unique

        # Prefill detection: indices has shape (B, T, top_k). Decode is T=1.
        # Prefill is T>1 (typically T == prompt length). Skip the LRU
        # eviction loop during prefill to avoid thrashing — we WILL grow the
        # cache above `cap` temporarily, then trim back at the end of the
        # call.
        t_dim = inds_np.shape[-2] if inds_np.ndim >= 2 else 1
        self._prefill_mode = t_dim > 1

        # PARALLEL EXPERT LOADING: split into cache hits + misses, batch the
        # misses' mx.evals into ONE call. Serial per-expert mx.eval blocks
        # the Python interpreter and MLX kernel queue per expert; batching
        # lets MLX parallelize the materialization. For prefill with many
        # unique misses this is the single biggest speedup.
        local: dict[int, dict] = {}
        to_load: list[int] = []
        for e in unique:
            if e in self.cache:
                self.stats_hits += 1
                self.stats_call_hits += 1
                self.lru.move_to_end(e)
                local[e] = self.cache[e]
            else:
                to_load.append(e)

        if to_load:
            self.stats_misses += len(to_load)
            self.stats_call_misses += len(to_load)

            # Eviction (only in decode mode; prefill skips for speed).
            evicted_ids: list[int] = []
            if not self._prefill_mode:
                while (
                    self.lru
                    and len(self.cache) + len(to_load) - len(evicted_ids) >= self.cap
                ):
                    evict_id, _ = self.lru.popitem(last=False)
                    del self.cache[evict_id]
                    evicted_ids.append(evict_id)
                    self._evictions_since_clear += 1

            # Gather lazy mx.array views for ALL missing experts at once.
            t0 = time.perf_counter()
            all_arrays: list[mx.array] = []
            for i, e in enumerate(to_load):
                drop = evicted_ids if i == 0 else None
                weights, arrs = self.store.read_expert_lazy(
                    self.layer_idx, e, drop_experts=drop
                )
                local[e] = weights
                all_arrays.extend(arrs)

            # ONE batched mx.eval — MLX parallelizes the underlying byte
            # reads + buffer materializations across cores.
            if all_arrays:
                mx.eval(*all_arrays)

            self.stats_load_time += time.perf_counter() - t0

            # Promote into cache + LRU.
            for e in to_load:
                self.cache[e] = local[e]
                self.lru[e] = True

            # Periodic clear_cache to return freed bytes to OS.
            if (
                self.clear_cache_every > 0
                and self._evictions_since_clear >= self.clear_cache_every
            ):
                mx.clear_cache()
                self._evictions_since_clear = 0

        sorted_ids = unique
        def stack_proj(proj_name, comp):
            return mx.stack([local[e][proj_name][comp] for e in sorted_ids])

        gate_w = stack_proj("gate_proj", "weight")
        gate_s = stack_proj("gate_proj", "scales")
        gate_b = stack_proj("gate_proj", "biases")
        up_w = stack_proj("up_proj", "weight")
        up_s = stack_proj("up_proj", "scales")
        up_b = stack_proj("up_proj", "biases")
        down_w = stack_proj("down_proj", "weight")
        down_s = stack_proj("down_proj", "scales")
        down_b = stack_proj("down_proj", "biases")

        # Remap indices: expert_id -> position in `sorted_ids`
        remap = {e: i for i, e in enumerate(sorted_ids)}
        slot_inds_np = np.vectorize(remap.get)(inds_np).astype(np.int32)
        slot_indices = mx.array(slot_inds_np)

        # Compiled compute (gather_qmm × 3 + swiglu). The kernel is cached
        # across calls by mx.compile; the first call traces and compiles,
        # subsequent calls reuse the kernel. Bound group_size/bits at
        # construction via closure so the @mx.compile signature is all
        # mx.arrays.
        out = self._compute_compiled(
            x, slot_indices,
            gate_w, gate_s, gate_b,
            up_w, up_s, up_b,
            down_w, down_s, down_b,
        )

        # After prefill, trim the LRU back to `cap`. The compute graph and
        # `local` dict still hold direct refs to the experts we just used,
        # so dropping them from self.cache doesn't pull them out from under
        # the gather_qmm calls. Store-side ref cleanup happens lazily on
        # the next miss (via the drop_experts plumbing in _ensure_loaded).
        if self._prefill_mode and len(self.cache) > self.cap:
            while len(self.cache) > self.cap:
                evict_id, _ = self.lru.popitem(last=False)
                del self.cache[evict_id]
                self._evictions_since_clear += 1
        self._prefill_mode = False
        # _compute_compiled already squeezes the trailing axis before return.
        return out
