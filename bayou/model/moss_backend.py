"""moss / mlx_lm backend.

Wraps mlx_lm.load + stream_generate. Applies the model's chat template with
the OpenAI-format tool schemas (Qwen3 understands them via the template).
Yields StreamEvents.

Two modes (controlled by --offload flag):
  - vanilla: mlx_lm.load only; full model weights in MLX memory
  - offload: vanilla load, then moss.offload.offload_experts() replaces the
    routed-expert SwitchGLUs with cap-bound CachedSwitchGLUs reading from
    ~/.cache/moss_experts/
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Iterator

import hashlib
import time

import numpy as np

from mlx_lm import load as mlx_load
from mlx_lm import stream_generate
from mlx_lm.models.cache import (
    make_prompt_cache,
    save_prompt_cache,
    load_prompt_cache,
)

from bayou.config import BAYOU_DIR
from bayou.conversation import Conversation
from bayou.model.backend import StreamEvent
from bayou.model.parser import StreamParser


KV_CACHE_DIR = BAYOU_DIR / "kv_cache"


DEFAULT_MODEL_DIR = Path.home() / ".cache" / "moss_model"
DEFAULT_EXPERTS_DIR = Path.home() / ".cache" / "moss_experts"


# Probe strings used to verify a draft tokenizer is identical to the target's.
# Chosen to exercise the parts of a BPE vocab most likely to diverge between
# model families: code + braces, contractions, CJK/unicode, digits, repeated
# whitespace, and the special tags our own tool-call protocol relies on.
_TOKENIZER_PROBES = [
    "The quick brown fox jumps over 13 lazy dogs.",
    "def f(x): return x**2  # comment\n\tindented",
    "<tool_call>\n{\"name\": \"bash\", \"arguments\": {\"command\": \"ls -la\"}}\n</tool_call>",
    "naïve café — résumé, 日本語のテキスト, emoji 🚀 done",
    "    leading and    repeated   whitespace\n\n\nblank lines",
]


def _encode_ids(tok, text: str) -> list[int] | None:
    """Encode `text` to token ids with `tok`, suppressing special tokens so
    we compare core tokenization. Returns None if the tokenizer can't encode."""
    try:
        try:
            return list(tok.encode(text, add_special_tokens=False))
        except TypeError:
            # mlx_lm's TokenizerWrapper.encode may not accept the kwarg.
            return list(tok.encode(text))
    except Exception:
        return None


def _draft_tokenizer_matches(target_tok, draft_tok) -> tuple[bool, str]:
    """Verify a draft tokenizer is interchangeable with the target's for
    speculative decoding. Correctness requires that identical text maps to
    identical token-id sequences AND that EOS agrees (spec-dec termination).

    Returns (ok, reason). `reason` describes the first divergence found.
    """
    # Fast pre-check: vocab size. Necessary, not sufficient.
    t_size = getattr(target_tok, "vocab_size", None)
    d_size = getattr(draft_tok, "vocab_size", None)
    if t_size is not None and d_size is not None and t_size != d_size:
        return False, f"vocab_size {d_size} != target {t_size}"

    # EOS must agree — a different EOS id means the draft can't signal stop
    # in a way the target's verification recognizes.
    t_eos = getattr(target_tok, "eos_token_id", None)
    d_eos = getattr(draft_tok, "eos_token_id", None)
    if t_eos is not None and d_eos is not None and t_eos != d_eos:
        return False, f"eos_token_id {d_eos} != target {t_eos}"

    # Definitive test: identical text → identical ids on every probe. This
    # catches merge-rule and special-token-map differences that equal
    # vocab_size would miss.
    for probe in _TOKENIZER_PROBES:
        t_ids = _encode_ids(target_tok, probe)
        d_ids = _encode_ids(draft_tok, probe)
        if t_ids is None or d_ids is None:
            return False, "tokenizer could not encode probe string"
        if t_ids != d_ids:
            return False, f"tokenization diverges on probe {probe[:24]!r}"

    return True, "ok"


def _parse_event_to_stream(ev) -> StreamEvent:
    """Map a parser ParseEvent to a StreamEvent. A parser 'error' (a
    <tool_call> body that's neither valid JSON nor the <function=…> form)
    becomes a 'tool_error' StreamEvent — NOT inert text — so the app loop can
    feed the malformed call back to the model for correction instead of the
    turn silently ending with no tool result."""
    if ev.kind == "tool_call":
        return StreamEvent(kind="tool_call", tool_call=ev.tool_call)
    if ev.kind in ("thinking", "thinking_start", "thinking_end"):
        return StreamEvent(kind=ev.kind, text=ev.text)
    if ev.kind == "error":
        return StreamEvent(kind="tool_error", text=ev.error or "unparseable tool call")
    return StreamEvent(kind="text", text=ev.text)


def _messages_for_template(conv: Conversation) -> list[dict[str, Any]]:
    """Convert our internal Conversation to the message format the HF chat
    template expects. Tool-call assistant messages and tool result messages
    get formatted in the OpenAI-compatible shape that Qwen3's template
    understands."""
    out = []
    for m in conv.messages:
        if m.role == "assistant" and m.tool_calls:
            entry: dict[str, Any] = {"role": "assistant", "content": m.content or ""}
            # Pass arguments as a dict (not a JSON string). Qwen3.5's
            # chat template calls .items() on this and crashes if it's a
            # string. Qwen3-30B's template handles either form. Dict is
            # the more native shape; mlx_lm's Qwen3 template accepts it.
            entry["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.name,
                        "arguments": tc.arguments if isinstance(tc.arguments, dict) else {},
                    },
                }
                for tc in m.tool_calls
            ]
            out.append(entry)
        elif m.role == "tool":
            out.append(
                {
                    "role": "tool",
                    "content": m.content,
                    "tool_call_id": m.tool_call_id,
                    "name": m.name,
                }
            )
        else:
            out.append({"role": m.role, "content": m.content})
    return out


class MossBackend:
    """Stream from a moss-hosted MLX model with optional expert offload."""

    def _resolve_predictors_dir(
        self, explicit: str | Path | None
    ) -> Path | None:
        """Decide which predictive-prefetch probe dir to use, if any.

        Prefetch only applies in offload mode. An explicit dir is honored
        (warning if it has no probes); otherwise we auto-detect a sibling of
        the experts dir by the naming convention
        ``moss_<x>_experts`` -> ``moss_<x>_predictors`` (or ``<name>_predictors``).
        Returns the dir only if it exists and contains ``probe_L*.npz`` files,
        so a missing/empty dir cleanly falls back to pure LRU offload.
        """
        if not self.offload:
            return None

        def has_probes(d: Path) -> bool:
            return d.is_dir() and any(d.glob("probe_L*.npz"))

        if explicit is not None:
            d = Path(explicit)
            if has_probes(d):
                return d
            print(
                f"[bayou] WARN: --predictors {d} has no probe_L*.npz files; "
                "running pure-LRU offload instead.",
                file=sys.stderr,
            )
            return None

        name = self.experts_dir.name
        cand_name = (
            name[: -len("_experts")] + "_predictors"
            if name.endswith("_experts")
            else name + "_predictors"
        )
        cand = self.experts_dir.with_name(cand_name)
        return cand if has_probes(cand) else None

    def __init__(
        self,
        model_dir: str | Path = DEFAULT_MODEL_DIR,
        offload: bool = False,
        experts_dir: str | Path = DEFAULT_EXPERTS_DIR,
        cap: int = 16,
        lite_construct: bool = False,
        draft_model_dir: str | Path | None = None,
        draft_url: str | None = None,
        num_draft_tokens: int = 4,
        cap_explicit: bool = True,
        force_unsafe: bool = False,
        kill_orphans: bool = False,
        predictors_dir: str | Path | None = None,
        predict_top_n: int = 16,
    ):
        from bayou.runtime_safety import (
            check_memory_safety, kill_orphans as _kill_orphans, recommend_cap,
        )

        self.model_dir = Path(model_dir)
        self.offload = offload
        self.experts_dir = Path(experts_dir)
        self.predict_top_n = predict_top_n
        # Predictive-prefetch probes. Explicit dir wins; otherwise auto-detect
        # a sibling of the experts dir (moss_<x>_experts -> moss_<x>_predictors).
        # Prefetch is on whenever a dir with probe_L*.npz files exists; absent
        # that, offload falls back to pure LRU. See _resolve_predictors_dir.
        self.predictors_dir = self._resolve_predictors_dir(predictors_dir)
        self.draft_model_dir = Path(draft_model_dir) if draft_model_dir else None
        self.draft_url = draft_url
        self.num_draft_tokens = num_draft_tokens
        self.draft_model = None
        # RemoteDraftClient lazy-instantiated on first stream() when draft_url is set.
        self._draft_client = None
        # Tri-state: None = not yet checked, True/False = remote draft tokenizer
        # verified compatible with the target. Checked once on first stream().
        self._remote_draft_verified: bool | None = None

        # Pre-flight memory check. Refuses to load when the system is
        # already pressuring swap or there's not enough physical RAM —
        # better a clear error message than a Metal SIGABRT five seconds
        # into model load. --force-unsafe overrides for the user who knows
        # what they're doing.
        report = check_memory_safety()
        print(report.render(), file=sys.stderr)
        # If the user passed --kill-orphans and there ARE orphans, kill
        # them, sleep briefly so the OS can release wired pages, then
        # re-check. Only re-check once — if still pressured, we refuse.
        if kill_orphans and report.orphans:
            killed = _kill_orphans(report.orphans)
            print(
                f"[bayou] killed {killed} lingering process(es); re-checking memory ...",
                file=sys.stderr,
            )
            import time
            time.sleep(1.0)
            report = check_memory_safety()
            print(report.render(), file=sys.stderr)
        if report.should_refuse and not force_unsafe:
            raise RuntimeError(
                "memory pre-flight failed — refusing to load to avoid a "
                "Metal Insufficient-Memory abort. Address the warnings "
                "above (try `sudo purge`, close memory-heavy apps, or "
                "reboot), or pass --force-unsafe to bypass."
            )

        # Hardware fit check — the "memory safe regardless of machine"
        # guarantee. Estimate this model's resident footprint from its on-disk
        # weight sizes and plan against THIS Mac (RAM + Metal budget, scaled).
        # Refuse if nothing fits; clamp the offload cap to what actually fits.
        from bayou.runtime_safety import (
            current_hardware, estimate_footprint, plan_load,
        )
        fp = estimate_footprint(
            self.model_dir,
            self.experts_dir if offload else None,
            requires_offload=bool(offload and lite_construct),
        )
        hw = current_hardware()
        plan = plan_load(hw, fp, requested_cap=cap)
        print(
            f"[bayou] load plan: {plan.decision} "
            f"(usable ~{plan.usable_gb:.1f} GB on a {hw.total_gb:.0f} GB Mac) — "
            f"{plan.reason}",
            file=sys.stderr,
        )
        if not plan.ok and not force_unsafe:
            raise RuntimeError(
                "memory pre-flight: " + plan.reason
                + " — or pass --force-unsafe to try anyway."
            )
        # Clamp the offload cap to what fits. Honor an explicit --cap only with
        # --force-unsafe; otherwise safety wins.
        if offload and plan.cap is not None and plan.cap < cap:
            if cap_explicit and not force_unsafe:
                print(
                    f"[bayou] WARN: requested cap={cap} won't fit; using "
                    f"{plan.cap} for safety (--force-unsafe to keep {cap}).",
                    file=sys.stderr,
                )
                cap = plan.cap
            elif not cap_explicit:
                print(
                    f"[bayou] offload cap {cap} → {plan.cap} to fit this Mac.",
                    file=sys.stderr,
                )
                cap = plan.cap
        self.cap = cap

        # `lite_construct` is only needed for V-family models too big to
        # load vanilla (V3 = 340+ GB of switch_mlp won't fit on a 24 GB Mac).
        # For Qwen3-30B and V2-Lite, leaving lite_construct off lets
        # mlx_lm.load() assign the stacked switch_mlp weights normally; we
        # then drop them when offload_experts replaces switch_mlp with
        # CachedSwitchGLU.
        if lite_construct:
            try:
                from bayou.vendor.moss.lite_construct import patch_v3_lite_construction
                patch_v3_lite_construction()
            except ImportError:
                pass

        print(f"[bayou] loading model from {self.model_dir} ...", file=sys.stderr)
        self.model, self.tokenizer = mlx_load(str(self.model_dir))
        print(f"[bayou] model loaded", file=sys.stderr)

        if self.offload:
            print(f"[bayou] applying moss expert offload (cap={cap}) ...", file=sys.stderr)
            # Lazy import: offload is optional, only needed for disk-backed MoE experts.
            from bayou.vendor.moss.expert_store import ExpertStore
            from bayou.vendor.moss.offload import offload_experts

            store = ExpertStore(str(self.experts_dir))
            n = offload_experts(
                self.model, store, cap=cap, model_dir=self.model_dir,
                predictors_dir=self.predictors_dir,
                predict_top_n=self.predict_top_n,
            )
            print(f"[bayou] offloaded {n} MoE layers", file=sys.stderr)
            if self.predictors_dir is not None:
                print(
                    f"[bayou] predictive prefetch ON "
                    f"(probes: {self.predictors_dir}, top_n={self.predict_top_n})",
                    file=sys.stderr,
                )
            else:
                print(
                    "[bayou] predictive prefetch OFF (no probes found); "
                    "pure LRU offload. Train probes to enable — see README.",
                    file=sys.stderr,
                )
            self._store = store

        # Optional draft model for speculative decoding. mlx_lm's
        # stream_generate accepts `draft_model=` and handles the spec-dec
        # loop internally (run draft for N tokens, verify with target,
        # accept prefix up to first mismatch + bonus token). We just load
        # the small model and pass it through.
        if self.draft_model_dir is not None:
            print(
                f"[bayou] loading draft model from {self.draft_model_dir} ...",
                file=sys.stderr,
            )
            self.draft_model, _draft_tok = mlx_load(str(self.draft_model_dir))
            # Spec-dec is only CORRECT when the draft and target tokenize
            # identical text into identical token ids (the target verifies the
            # draft's proposed ids against its own logits over the same id
            # space). A mismatch yields silent garbage — so we VERIFY here and
            # DISABLE spec-dec on mismatch rather than warning and proceeding.
            ok, reason = _draft_tokenizer_matches(self.tokenizer, _draft_tok)
            if not ok:
                print(
                    f"[bayou] WARN: draft model tokenizer does NOT match target "
                    f"({reason}). Disabling speculative decoding to avoid "
                    f"corrupt output — decoding normally with the target model.",
                    file=sys.stderr,
                )
                self.draft_model = None
            else:
                print(
                    f"[bayou] draft model ready — tokenizers verified, "
                    f"spec dec at K={self.num_draft_tokens}",
                    file=sys.stderr,
                )

        # Remote draft (iPhone / Mac dev server) — no local model load.
        # The RemoteDraftClient is constructed lazily on first stream() so
        # an unreachable URL doesn't take down model load.
        if self.draft_url is not None:
            print(
                f"[bayou] using remote draft at {self.draft_url} "
                f"(K={self.num_draft_tokens})",
                file=sys.stderr,
            )

        # KV-cache reuse across turns: pre-populated by stream() and reused
        # whenever the new prompt has the cached tokens as an exact prefix.
        # First turn pays full prefill; subsequent turns process only the
        # delta (the new user message + accumulated assistant response).
        self._prompt_cache: list | None = None
        self._cached_tokens: list[int] = []

        # Persistent KV cache state. Backed by ~/.bayou/kv_cache/. On stream()
        # we save the cache after each successful turn keyed by the model
        # dir + token-list hash. On the next launch with a matching prompt
        # prefix, we load instead of re-prefilling.
        self._persist_loaded = False  # did we load a cache file at init?
        KV_CACHE_DIR.mkdir(parents=True, exist_ok=True)

    def reset_cache(self) -> None:
        """Drop the cached KV state. Call after /clear, /load, /model swap,
        or any other operation that invalidates the cached prefix."""
        self._prompt_cache = None
        self._cached_tokens = []
        self._persist_loaded = False

    def close(self) -> None:
        """Explicit cleanup on shutdown. Drops model + tokenizer + KV cache
        references so Python releases the memory NOW rather than waiting
        for interpreter exit. Without this, mmap'd model pages linger as
        macOS 'inactive' cache and pressure the next bayou launch —
        cumulative across launches, this is what fills swap and triggers
        the next session's Insufficient-Memory abort."""
        from bayou.runtime_safety import cleanup_mlx, evict_model_pages

        # Capture paths before we drop refs — we still need them to
        # walk the safetensors files.
        model_dirs: list = []
        if getattr(self, "model_dir", None):
            model_dirs.append(self.model_dir)
        if getattr(self, "draft_model_dir", None):
            model_dirs.append(self.draft_model_dir)
        # In offload mode the per-expert layer_*.safetensors in experts_dir are
        # mmap'd by ExpertStore and are the BULK of the weights (a MoE's
        # experts dwarf its dense layers). Without evicting them too, the
        # largest chunk of mmap'd weight pages lingers as inactive cache after
        # the model is dropped — the main in-process "RAM stays full after the
        # model terminates" leak.
        if getattr(self, "offload", False) and getattr(self, "experts_dir", None):
            model_dirs.append(self.experts_dir)

        self._prompt_cache = None
        self._cached_tokens = []
        self.model = None
        self.tokenizer = None
        self.draft_model = None
        if hasattr(self, "_store"):
            self._store = None
        cleanup_mlx()

        # Now that refs are dropped + MLX pool is cleared, hint the
        # kernel to evict cached pages of the model weight files.
        # Without this, ~5-10 GB per launch lingers as inactive cache.
        for d in model_dirs:
            try:
                evict_model_pages(d)
            except Exception:
                pass

    # ---------- persistent cache helpers ----------

    def _cache_key(self, token_ids: list[int]) -> str:
        """Stable key for a (model, token-list) pair. Used as the cache filename."""
        h = hashlib.sha256()
        h.update(str(self.model_dir).encode())
        h.update(b"|")
        # Hash the actual tokens; this uniquely identifies a prefix.
        h.update(np.array(token_ids, dtype=np.int32).tobytes())
        return h.hexdigest()[:24]

    def _persist_cache_path(self, key: str) -> Path:
        return KV_CACHE_DIR / f"{key}.safetensors"

    def try_load_persistent_cache(self, prompt: str) -> int:
        """If a persisted cache exists whose token list is a prefix of the
        given prompt, load it and return how many tokens it covers. Returns
        0 if no usable cache was found."""
        # Tokenize the prompt to know what we're looking for.
        token_ids = self.tokenizer.encode(prompt)
        # Try progressively shorter prefixes of token_ids — most often the
        # cache covers exactly system+tools (a known length), but we'll
        # accept any saved cache that's a proper prefix of the current
        # prompt. Index files exist for each saved length.
        index_file = KV_CACHE_DIR / "index.json"
        if not index_file.exists():
            return 0
        try:
            import json
            with open(index_file) as f:
                idx = json.load(f)
            entries = idx.get(str(self.model_dir), [])
        except Exception:
            return 0

        # Find the longest cached prefix matching token_ids.
        best_len = 0
        best_key = None
        best_tokens: list[int] = []
        for entry in entries:
            cached_tokens = entry.get("tokens", [])
            n = min(len(cached_tokens), len(token_ids))
            if n == 0:
                continue
            if cached_tokens[:n] == token_ids[:n] and n > best_len:
                best_len = n
                best_key = entry["key"]
                best_tokens = cached_tokens[:n]
        if best_len == 0 or best_key is None:
            return 0
        cache_path = self._persist_cache_path(best_key)
        if not cache_path.exists():
            return 0
        try:
            t0 = time.perf_counter()
            cache = load_prompt_cache(str(cache_path))
            print(
                f"[bayou] loaded KV cache ({best_len} tokens, "
                f"{time.perf_counter()-t0:.1f}s) — first turn should be fast",
                flush=True,
            )
            self._prompt_cache = cache
            self._cached_tokens = best_tokens
            self._persist_loaded = True
            return best_len
        except Exception as e:
            print(f"[bayou] KV cache load failed: {type(e).__name__}: {e}", flush=True)
            return 0

    def save_persistent_cache(self) -> None:
        """Save the current cache state to disk + update the index."""
        if self._prompt_cache is None or not self._cached_tokens:
            return
        # When spec dec is on, we don't pass our prompt_cache to
        # stream_generate (mlx_lm builds its own target + draft caches
        # internally). So our cache is allocated but never populated —
        # its internal arrays are None. Detect that and skip saving.
        if self.draft_model is not None:
            return
        try:
            first_layer = self._prompt_cache[0]
            # Empty/un-populated caches have no .keys or it's None.
            if getattr(first_layer, "keys", None) is None:
                return
        except (IndexError, AttributeError):
            return
        # Reasonable lower bound — don't bother persisting tiny caches.
        if len(self._cached_tokens) < 200:
            return
        key = self._cache_key(self._cached_tokens)
        cache_path = self._persist_cache_path(key)
        if cache_path.exists():
            return  # already saved this exact prefix
        try:
            t0 = time.perf_counter()
            save_prompt_cache(str(cache_path), self._prompt_cache)
            elapsed = time.perf_counter() - t0
            # Update the index so the next launch can find it.
            import json
            index_file = KV_CACHE_DIR / "index.json"
            try:
                with open(index_file) as f:
                    idx = json.load(f)
            except Exception:
                idx = {}
            entries = idx.setdefault(str(self.model_dir), [])
            entries.append({
                "key": key,
                "tokens": self._cached_tokens,
                "n_tokens": len(self._cached_tokens),
                "saved_at": time.time(),
            })
            # Keep at most 8 recent entries per model to bound disk usage.
            entries = entries[-8:]
            idx[str(self.model_dir)] = entries
            with open(index_file, "w") as f:
                json.dump(idx, f)
            size_mb = cache_path.stat().st_size / 1e6
            print(
                f"[bayou] persisted KV cache ({len(self._cached_tokens)} tokens, "
                f"{size_mb:.0f} MB, {elapsed:.1f}s)",
                flush=True,
            )
        except Exception as e:
            print(f"[bayou] KV cache save failed: {type(e).__name__}: {e}", flush=True)

    def _stop_token_ids(self) -> set[int]:
        """Best-effort EOS/eot set so the spec-dec loop terminates naturally.
        Pulls from the tokenizer's configured eos + any extra chat-template
        terminators (Qwen3 has <|im_end|>, ChatML has <|endoftext|>, ...)."""
        ids: set[int] = set()
        eos = getattr(self.tokenizer, "eos_token_id", None)
        if isinstance(eos, int):
            ids.add(eos)
        elif isinstance(eos, list):
            ids.update(int(t) for t in eos if isinstance(t, int))
        for attr in ("eot_id", "im_end_id"):
            v = getattr(self.tokenizer, attr, None)
            if isinstance(v, int):
                ids.add(v)
        # Also try to look up by string for known chat-template terminators.
        for special in ("<|im_end|>", "<|endoftext|>", "<|eot_id|>"):
            try:
                tok = self.tokenizer.convert_tokens_to_ids(special)
                if isinstance(tok, int) and tok >= 0:
                    ids.add(tok)
            except Exception:
                pass
        return ids

    def _target_vocab_candidates(self) -> set[int]:
        """All the ways the target's vocab size can legitimately be reported.

        `tokenizer.vocab_size` is the base BPE vocab (e.g. 151643);
        `len(tokenizer)` adds the special/added tokens (151669); the model
        config's `vocab_size` is the padded EMBEDDING size (151936). A draft
        server may report any of these depending on its implementation, so we
        accept a match against ANY of them — comparing only against
        `tokenizer.vocab_size` produced false mismatches for identical
        tokenizers that merely measure vocab differently.
        """
        cands: set[int] = set()
        tvs = getattr(self.tokenizer, "vocab_size", None)
        if isinstance(tvs, int):
            cands.add(tvs)
        try:
            cands.add(len(self.tokenizer))
        except Exception:
            pass
        try:
            import json
            cfg = json.load(open(Path(self.model_dir) / "config.json"))
            v = cfg.get("vocab_size") or (cfg.get("text_config") or {}).get("vocab_size")
            if isinstance(v, int):
                cands.add(v)
        except Exception:
            pass
        return cands

    def _verify_remote_draft(self) -> bool:
        """One-time check that the remote draft's tokenizer matches the target.

        Spec-dec is only correct when the draft and target tokenize identical
        text into identical token ids. The remote server only exposes a
        vocab_size via /health (no /encode endpoint), so this is a NECESSARY
        but not sufficient gate: it reliably rejects a cross-family pairing
        (different vocab entirely), but cannot prove identical merge rules.
        For an airtight guarantee the iOS server needs an /encode probe
        endpoint (see _draft_tokenizer_matches for the local-path equivalent).

        Crucially, we accept the draft's reported size against ANY of the
        target's vocab measurements (base / +added / embedding) so we don't
        false-reject an identical tokenizer that just reports a different one.
        On a real mismatch (or unreachable server) we DISABLE the remote draft
        (self.draft_url = None) so stream() falls through to normal decoding.
        Returns True iff the remote draft is usable.
        """
        from bayou.spec_dec.client import RemoteDraftClient

        if self._draft_client is None:
            self._draft_client = RemoteDraftClient(self.draft_url)
        try:
            health = self._draft_client.health()
        except Exception as e:
            print(
                f"[bayou] WARN: remote draft unreachable "
                f"({type(e).__name__}: {e}); disabling spec dec, decoding normally.",
                file=sys.stderr,
            )
            self.draft_url = None
            self._draft_client = None
            return False

        candidates = self._target_vocab_candidates()
        if candidates and health.vocab_size not in candidates:
            print(
                f"[bayou] WARN: remote draft '{health.model}' tokenizer does NOT "
                f"match target (draft vocab {health.vocab_size}, target reports "
                f"{sorted(candidates)}). Disabling speculative decoding to avoid "
                f"corrupt output — decoding normally with the target model. Pair "
                f"the phone's draft with a model that shares the target's tokenizer.",
                file=sys.stderr,
            )
            self.draft_url = None
            return False

        print(
            f"[bayou] remote draft '{health.model}' verified "
            f"(vocab={health.vocab_size}) — spec dec at K={self.num_draft_tokens}",
            file=sys.stderr,
        )
        return True

    def _stream_remote_draft(
        self,
        prompt: str,
        token_ids: list[int],
        max_tokens: int,
    ) -> Iterator[StreamEvent]:
        """Stream a turn via remote-draft speculative decoding.

        Architecture:
          - Local target model runs as usual.
          - Remote draft model (e.g. iPhone) drafts K tokens, we send them
            in one target forward pass for verification, accept the prefix,
            emit the bonus, then ask draft to rewind by (K - accepted).
          - All managed by bayou.spec_dec.loop.speculative_decode.

        Cache lifecycle (v0.1):
          We RESET both target + remote caches every turn. No cross-turn
          reuse. Simpler; the remote draft state is hard to keep in sync
          with local mutations. The cost is full prefill each turn; the
          win is correctness + parallelism between Mac and phone."""
        import mlx.core as mx
        from mlx_lm.models.cache import make_prompt_cache

        from bayou.spec_dec.client import RemoteDraftClient
        from bayou.spec_dec.loop import speculative_decode
        from bayou.runtime_safety import OOMError, cleanup_mlx

        # Always probe /health to confirm reachability. If it fails, drop
        # the cached client so the NEXT turn re-instantiates and retries
        # — iOS app might've been suspended and just came back, USB tether
        # might've dropped + reconnected, etc.
        if self._draft_client is None:
            self._draft_client = RemoteDraftClient(self.draft_url)
        try:
            health = self._draft_client.health()
            print(
                f"[bayou] remote draft ready: {health.model} "
                f"(vocab={health.vocab_size})",
                file=sys.stderr,
            )
            # Tokenizer compatibility is verified once in stream() via
            # _verify_remote_draft() before we ever reach this path — a
            # mismatch disables the remote draft, so reaching here means
            # the vocab already matched.
        except Exception as e:
            # Force re-instantiation on the next turn.
            self._draft_client = None
            yield StreamEvent(
                kind="text",
                text=f"\n[remote-draft error: {type(e).__name__}: {e}]\n",
            )
            return

        # Reset both caches each turn (v0.1 simplification).
        self.reset_cache()
        self._prompt_cache = make_prompt_cache(self.model)
        self._cached_tokens = []
        try:
            self._draft_client.reset()
        except Exception as e:
            yield StreamEvent(kind="text", text=f"\n[remote-draft reset failed: {e}]\n")
            return

        # Prefill the target on the local model (chunked, same as the
        # local-path prefill). We process all but the last token; the spec
        # dec loop uses the last token as the seed for the first draft.
        prefill_ids = token_ids[:-1] if len(token_ids) > 1 else token_ids
        if prefill_ids:
            x_all = mx.array(prefill_ids, dtype=mx.uint32)[None]
            CHUNK = 256 if not self.offload else 64
            i = 0
            n = x_all.shape[1]
            while i < n:
                j = min(i + CHUNK, n)
                self.model(x_all[:, i:j], cache=self._prompt_cache)
                mx.eval([c.state for c in self._prompt_cache])
                i = j
                mx.clear_cache()

        # Prefill the remote draft with the same prefix.
        try:
            self._draft_client.prefill(prefill_ids)
        except Exception as e:
            yield StreamEvent(kind="text",
                              text=f"\n[remote-draft prefill failed: {e}]\n")
            return

        # Stream-decode through the spec-dec loop. We accumulate tokens and
        # compute incremental text by re-decoding (cheap for sub-1k token
        # outputs; a real streaming detokenizer would be a polish item).
        parser = StreamParser()
        generated_ids: list[int] = []
        last_text = ""
        stop_ids = self._stop_token_ids()
        from bayou.spec_dec.loop import SpecDecStats
        spec_stats = SpecDecStats()
        try:
            for tok, _step in speculative_decode(
                target_model=self.model,
                target_cache=self._prompt_cache,
                draft=self._draft_client,
                prompt_tokens=token_ids,
                max_tokens=max_tokens,
                num_draft_tokens=self.num_draft_tokens,
                stop_token_ids=stop_ids,
                stats_out=spec_stats,
            ):
                generated_ids.append(int(tok))
                # Naive incremental detokenize. For modest output lengths
                # this is fine; for >2k tokens we'd want a streaming
                # detokenizer (mlx_lm.tokenizer_utils.StreamingDetokenizer).
                full = self.tokenizer.decode(generated_ids)
                delta = full[len(last_text):]
                last_text = full
                if not delta:
                    continue
                for ev in parser.feed(delta):
                    yield _parse_event_to_stream(ev)
        except RuntimeError as e:
            if OOMError.is_oom(e):
                self.reset_cache()
                cleanup_mlx()
                raise OOMError(
                    "Metal ran out of memory during remote-draft generation. "
                    "Cache dropped. Original: " + str(e)
                ) from e
            raise

        for ev in parser.flush():
            yield _parse_event_to_stream(ev)

        # Update cached_tokens tracking (used by /mem and friends).
        self._cached_tokens = list(token_ids) + generated_ids

        # Per-turn spec-dec telemetry — the empirical proof of whether the
        # remote draft is actually helping. A near-zero accept rate means the
        # draft is useless (or tokenizers subtly diverge despite matching
        # vocab size); a healthy rate (~0.5-0.8) means real speedup.
        if spec_stats.total_drafted > 0:
            print(
                f"[bayou] spec-dec: accept_rate={spec_stats.accept_rate:.0%} "
                f"({spec_stats.total_accepted}/{spec_stats.total_drafted} drafted), "
                f"{spec_stats.total_emitted} tokens over {spec_stats.total_steps} steps",
                file=sys.stderr,
            )

    def stream(
        self,
        conv: Conversation,
        tool_schemas: list[dict[str, Any]],
        max_tokens: int = 1024,
        enable_thinking: bool = True,
    ) -> Iterator[StreamEvent]:
        messages = _messages_for_template(conv)
        # Qwen3 family's chat template accepts `enable_thinking=False` to skip
        # the <think>...</think> reasoning preamble. The worker disables this
        # so each prompt produces direct output instead of CoT scratchpad
        # (which small models routinely fail to wrap properly anyway).
        tmpl_kwargs: dict[str, Any] = {
            "tokenize": False,
            "add_generation_prompt": True,
        }
        if not enable_thinking:
            tmpl_kwargs["enable_thinking"] = False
        try:
            prompt = self.tokenizer.apply_chat_template(
                messages, tools=tool_schemas, **tmpl_kwargs
            )
        except TypeError:
            # Older tokenizer without tools= kwarg — fall back to message-only.
            try:
                prompt = self.tokenizer.apply_chat_template(messages, **tmpl_kwargs)
            except TypeError:
                # Tokenizer doesn't accept enable_thinking either; drop it.
                tmpl_kwargs.pop("enable_thinking", None)
                prompt = self.tokenizer.apply_chat_template(messages, **tmpl_kwargs)

        # Tokenize so we can verify cache reusability + track tokens.
        token_ids = self.tokenizer.encode(prompt)

        # Remote-draft path branches off here — uses our own spec-dec loop
        # (bayou.spec_dec.loop.speculative_decode) instead of mlx_lm's
        # built-in. Implementation in _stream_remote_draft below.
        #
        # Verify the remote draft's tokenizer matches the target ONCE. Spec-dec
        # is only correct when both tokenize identically; on a mismatch
        # _verify_remote_draft() nulls self.draft_url so we fall through to
        # normal decoding rather than streaming corrupt output.
        if self.draft_url is not None and self._remote_draft_verified is None:
            self._remote_draft_verified = self._verify_remote_draft()
        if self.draft_url is not None:
            yield from self._stream_remote_draft(prompt, token_ids, max_tokens)
            return

        # On the very first stream() call of the session, try to load a
        # persisted cache that matches this prompt's prefix. Saves the
        # ~11s cold prefill cost on relaunches with stable system+tools.
        if self._prompt_cache is None and not self._cached_tokens:
            self.try_load_persistent_cache(prompt)

        # Check that the current cache is a valid prefix of the new prompt.
        # If the user/model history diverged (cleared, edited, etc.), the
        # cache is invalid and must be rebuilt from scratch.
        if self._prompt_cache is not None and self._cached_tokens:
            common = 0
            for a, b in zip(token_ids, self._cached_tokens):
                if a == b:
                    common += 1
                else:
                    break
            if common < len(self._cached_tokens):
                # Cache has tokens that aren't in the new prompt — diverged.
                self.reset_cache()

        if self._prompt_cache is None:
            self._prompt_cache = make_prompt_cache(self.model)
            self._cached_tokens = []

        # Build stream_generate kwargs. When a draft model is loaded, pass
        # it via `draft_model=` so mlx_lm handles the speculative-decoding
        # loop internally (draft N tokens, verify in one target forward,
        # accept-up-to-first-mismatch + bonus).
        #
        # Note: mlx_lm's spec-dec path expects `prompt_cache` to be the
        # concatenation `target_layer_caches + draft_layer_caches`. Our
        # cache only has the target half, so when spec dec is on we have
        # to give up KV-cache reuse for now. Future: maintain both halves.
        gen_kwargs: dict[str, Any] = {
            "max_tokens": max_tokens,
            # Chunk the prefill into small batches so each Metal command
            # buffer stays under the GPU timeout. Without this, a long
            # prompt (or a chunky tool result coming back) queues many
            # MoE-offload gather_qmm calls in one buffer and Metal kills
            # the kernel. 128 tokens per chunk is conservative; raise it
            # for vanilla mode where one buffer can hold much more work.
            # 64 keeps the per-chunk MoE temps small enough to fit in
            # Metal's wired-memory budget (~18 GB by default on a 24 GB
            # Mac). Larger chunks blow up the stacked-expert tensors that
            # gather_qmm builds. Vanilla mode can use bigger chunks since
            # weights are already resident — no stack-on-demand work.
            "prefill_step_size": 256 if not self.offload else 64,
        }
        if self.draft_model is not None:
            gen_kwargs["draft_model"] = self.draft_model
            gen_kwargs["num_draft_tokens"] = self.num_draft_tokens
            # Don't pass prompt_cache — let mlx_lm build both target +
            # draft caches itself for spec dec.
        else:
            gen_kwargs["prompt_cache"] = self._prompt_cache

        from bayou.runtime_safety import OOMError, cleanup_mlx

        parser = StreamParser()
        generated_ids: list[int] = []
        # Wrap the Metal-touching path so an OOM raises a Python exception
        # the caller can recover from, instead of a C++ std::runtime_error
        # propagating past Python and aborting the process. The MLX wrapper
        # does forward most exceptions as Python RuntimeError; we just need
        # to catch them here, drop pool memory, and re-raise cleanly.
        try:
            for resp in stream_generate(
                self.model,
                self.tokenizer,
                prompt,
                **gen_kwargs,
            ):
                # Track generated token IDs so we can extend the cached-tokens
                # snapshot after streaming finishes.
                if getattr(resp, "token", None) is not None:
                    generated_ids.append(resp.token)
                for ev in parser.feed(resp.text):
                    yield _parse_event_to_stream(ev)
        except RuntimeError as e:
            if OOMError.is_oom(e):
                # Drop pool memory, invalidate cache (it's now in an
                # ambiguous state), and re-raise as OOMError so chat/daemon
                # can show a friendly message instead of crashing.
                self.reset_cache()
                cleanup_mlx()
                raise OOMError(
                    "Metal ran out of memory mid-generation. The KV cache "
                    "has been dropped. Try a shorter prompt, lower --cap, "
                    "or `sudo purge` between launches. Original: " + str(e)
                ) from e
            raise
        for ev in parser.flush():
            yield _parse_event_to_stream(ev)

        # Cache now represents prompt-tokens + generated-tokens. Next turn
        # will re-tokenize the full conversation (which now contains the
        # assistant response we just produced); the first common-prefix
        # length should equal len(self._cached_tokens) and only the new
        # user message will be processed.
        self._cached_tokens = list(token_ids) + generated_ids

        yield StreamEvent(kind="end")
