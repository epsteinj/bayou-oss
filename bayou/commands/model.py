"""/model — swap the loaded MLX model in place.

  /model               → show current model + known aliases
  /model <alias>       → swap to a known alias
  /model <path>        → swap to an arbitrary mlx_lm model directory
  /model <alias> --offload  → swap with moss expert offload enabled

Swap mechanics:
  1. Snapshot the current backend ref
  2. Set self.backend = None (drops App's strong ref)
  3. del the snapshot ref
  4. gc.collect() + mx.clear_cache() — actually returns buffers to OS
  5. Construct the new MossBackend, which mlx_lm.load()s the new model
  6. self.backend = new
"""

from __future__ import annotations

import gc
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx

from bayou.commands.registry import SlashCommand


@dataclass
class ModelSpec:
    """Everything /model needs to load a named model variant."""
    model_dir: Path
    experts_dir: Path | None = None
    default_offload: bool = False
    default_cap: int = 16
    description: str = ""
    requires_offload: bool = False  # V3-class: too big to fit vanilla


HOME = Path.home()


# Aliases mapping name → spec. `-moss` suffix marks the expert-offload variant
# of the same base model. Caps are per-model defaults; --cap N overrides.
ALIASES: dict[str, ModelSpec] = {
    "qwen9b": ModelSpec(
        model_dir=HOME / ".cache/moss_qwen9b_model",
        experts_dir=None,
        description="Qwen3.5-9B-4bit (Mar 2026)  •  dense, ~5 GB MLX, ~60-80 t/s, strong tool calling",
    ),
    "qwen35b": ModelSpec(
        model_dir=HOME / ".cache/moss_qwen35b_model",
        experts_dir=HOME / ".cache/moss_qwen35b_experts",
        description="Qwen3.6-35B-A3B-OptiQ-4bit (Apr 2026)  •  vanilla, ~15 GB MLX, agent-tuned, SWE-bench 73.4",
    ),
    "qwen35b-moss": ModelSpec(
        model_dir=HOME / ".cache/moss_qwen35b_model",
        experts_dir=HOME / ".cache/moss_qwen35b_experts",
        default_offload=True,
        default_cap=12,
        description="Qwen3.6-35B-A3B-OptiQ-4bit  •  moss offload cap=12, ~4 GB MLX, ~10 t/s",
    ),
    # Legacy aliases — kept so existing sessions keep working until you
    # delete the old model dirs manually. Old Qwen3-30B-A3B from mid-2025.
    "qwen30b": ModelSpec(
        model_dir=HOME / ".cache/moss_model",
        experts_dir=HOME / ".cache/moss_experts",
        description="Qwen3-30B-A3B-Instruct-2507-4bit (LEGACY — prefer qwen35b)",
    ),
    "qwen30b-moss": ModelSpec(
        model_dir=HOME / ".cache/moss_model",
        experts_dir=HOME / ".cache/moss_experts",
        default_offload=True,
        default_cap=16,
        description="Qwen3-30B-A3B-Instruct-2507-4bit (LEGACY — prefer qwen35b-moss)",
    ),
    "v2lite": ModelSpec(
        model_dir=HOME / ".cache/moss_v2lite_model",
        experts_dir=HOME / ".cache/moss_v2lite_experts",
        description="DeepSeek-V2-Lite-Chat-4bit  •  vanilla, ~9 GB MLX, ~150 t/s",
    ),
    "v2lite-moss": ModelSpec(
        model_dir=HOME / ".cache/moss_v2lite_model",
        experts_dir=HOME / ".cache/moss_v2lite_experts",
        default_offload=True,
        default_cap=8,
        description="DeepSeek-V2-Lite-Chat-4bit  •  moss offload cap=8, ~2 GB MLX, ~13 t/s",
    ),
    "v3-moss": ModelSpec(
        model_dir=HOME / ".cache/moss_v3_stripped",
        experts_dir=HOME / ".cache/moss_v3_experts",
        default_offload=True,
        default_cap=16,
        description="DeepSeek-V3-4bit  •  moss offload cap=16, ~20 GB MLX (REQUIRED — does not fit vanilla)",
        requires_offload=True,
    ),
}


def _human_path(p: Path) -> str:
    try:
        rel = p.relative_to(Path.home())
        return f"~/{rel}"
    except ValueError:
        return str(p)


def _spec_available(spec: ModelSpec) -> bool:
    """A spec is usable iff the model dir exists with a config.json AND
    (if it requires/uses offload) the experts dir exists with layer files."""
    if not spec.model_dir.exists() or not (spec.model_dir / "config.json").exists():
        return False
    if spec.default_offload or spec.requires_offload:
        if spec.experts_dir is None or not spec.experts_dir.exists():
            return False
        if not any(spec.experts_dir.glob("layer_*.safetensors")):
            return False
    return True


def _resolve(token: str) -> tuple[ModelSpec, bool]:
    """Return (spec, was_alias)."""
    if token in ALIASES:
        return ALIASES[token], True
    p = Path(token).expanduser()
    return ModelSpec(model_dir=p), False


def _run(app, arg: str) -> str | None:
    arg = arg.strip()
    if not arg:
        # Show current + alias menu.
        current = getattr(app.backend, "model_dir", None)
        cur_offload = getattr(app.backend, "offload", False)
        cur_cap = getattr(app.backend, "cap", None)
        head = f"current: {_human_path(current) if current else '?'}"
        if cur_offload:
            head += f"  (moss offload cap={cur_cap})"
        else:
            head += "  (vanilla)"
        lines = [head, ""]
        lines.append("aliases:")
        name_width = max(len(n) for n in ALIASES) + 2
        for name, spec in ALIASES.items():
            ok = _spec_available(spec)
            marker = "✓" if ok else "·"
            lines.append(f"  {marker} {name:<{name_width}}{spec.description}")
        lines.append("")
        lines.append("usage: /model <alias|path> [--offload] [--cap N]")
        return "\n".join(lines)

    # Parse: <name> [--offload] [--no-offload] [--cap N]
    parts = arg.split()
    token = parts[0]
    explicit_offload = "--offload" in parts
    explicit_no_offload = "--no-offload" in parts
    explicit_cap = None
    if "--cap" in parts:
        i = parts.index("--cap")
        try:
            explicit_cap = int(parts[i + 1])
        except (IndexError, ValueError):
            return "ERROR: --cap requires an integer"

    spec, was_alias = _resolve(token)
    # Apply user overrides on top of the spec defaults.
    if explicit_offload:
        spec.default_offload = True
    elif explicit_no_offload:
        spec.default_offload = False
    if explicit_cap is not None:
        spec.default_cap = explicit_cap

    if spec.requires_offload and not spec.default_offload:
        return (
            f"ERROR: {token} requires --offload (doesn't fit in 24 GB vanilla). "
            f"Re-issue without --no-offload."
        )

    if not _spec_available(spec):
        if not spec.model_dir.exists() or not (spec.model_dir / "config.json").exists():
            return f"ERROR: {_human_path(spec.model_dir)} is not an mlx_lm model dir"
        if (spec.default_offload or spec.requires_offload) and (
            not spec.experts_dir or not spec.experts_dir.exists()
            or not any(spec.experts_dir.glob("layer_*.safetensors"))
        ):
            return (
                f"ERROR: offload mode needs per-expert files at "
                f"{_human_path(spec.experts_dir)} — run the per-expert converter first."
            )

    # Lazy import to avoid loading mlx at startup.
    from bayou.model.moss_backend import MossBackend

    mode_str = f"moss offload cap={spec.default_cap}" if spec.default_offload else "vanilla"
    app.renderer.system(f"swapping model → {_human_path(spec.model_dir)} ({mode_str}) ...")

    # Swap to the SAME kind of backend bayou was launched with. Under
    # --isolated the model lives in a subprocess worker; loading the new
    # one in-process (the old behavior) both defeated isolation AND left
    # the old worker running — leaking a full model (~5-20 GB) per swap.
    isolated = getattr(app, "backend_isolated", False)
    base_kwargs = dict(getattr(app, "backend_kwargs", {}) or {})

    # mx.get_active_memory() only means anything in-process; under isolation
    # the model isn't in this process, so skip the (misleading) readout.
    before_active_gb = None if isolated else mx.get_active_memory() / 1e9

    # Tear the old backend down PROPERLY before constructing the new one.
    # close() terminates the subprocess worker (isolated) or drops the model
    # refs + clears the MLX pool + evicts mmap'd weight pages (in-process).
    # The previous code only nulled .model/.tokenizer on the wrapper, which
    # is a no-op for the subprocess proxy and skips page eviction in-process.
    old = app.backend
    app.backend = None
    if old is not None:
        try:
            old.close()
        except Exception:
            pass
    del old
    gc.collect()
    try:
        mx.clear_cache()
    except Exception:
        pass
    if not isolated:
        after_drop_gb = mx.get_active_memory() / 1e9
        app.renderer.system(
            f"freed MLX memory: {before_active_gb:.2f}G → {after_drop_gb:.2f}G"
        )

    # Merge the launch kwargs (draft model, force_unsafe, etc.) with this
    # swap's model selection so settings carry across swaps.
    new_kwargs = {
        **base_kwargs,
        "model_dir": str(spec.model_dir),
        "offload": spec.default_offload,
        "experts_dir": str(spec.experts_dir or HOME / ".cache/moss_experts"),
        "cap": spec.default_cap,
        # lite_construct only when the model is too big to load vanilla;
        # for ordinary moss-offload variants of small models, we WANT
        # mlx_lm.load() to populate the SwitchGLU weights so we can
        # later drop them and verify they were what we expected.
        "lite_construct": spec.requires_offload,
    }
    # If the user passed --cap explicitly to /model, honor it (don't let the
    # backend auto-tune it back down).
    if explicit_cap is not None:
        new_kwargs["cap_explicit"] = True

    if isolated:
        from bayou.model.subprocess_backend import SubprocessBackend
        backend_cls = SubprocessBackend
    else:
        backend_cls = MossBackend

    try:
        new = backend_cls(**new_kwargs)
    except Exception as e:
        return f"ERROR: load failed: {type(e).__name__}: {e}"

    app.backend = new
    app.backend_kwargs = new_kwargs
    if isolated:
        return f"loaded {_human_path(spec.model_dir)}  ({mode_str})  [isolated subprocess]"
    after_load_gb = mx.get_active_memory() / 1e9
    return (
        f"loaded {_human_path(spec.model_dir)}  ({mode_str})  mx_active={after_load_gb:.2f}G"
    )


MODEL = SlashCommand(
    name="model",
    description="Swap the active model (alias or path).",
    usage="/model <alias|path> [--offload] [--cap N]",
    execute=_run,
)
