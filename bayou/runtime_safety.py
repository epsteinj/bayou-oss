"""Memory-safety pre-flight + cleanup helpers.

Why this module exists: a Metal "Insufficient Memory" abort exits the
process with SIGABRT — instantly destroying the user's bayou session and
their trust. The fixes are mostly about catching dangerous conditions
*before* the abort:

  - Pre-flight check at backend construction: refuse / warn if the system
    is already pressuring swap or the available headroom is too thin.
  - Auto-tuned LRU cap for the moss expert cache, scaled to current
    available memory (more headroom → bigger cap → faster decode; less
    headroom → smaller cap → reliable).
  - Explicit cleanup on shutdown so mmap'd model pages don't linger as
    inactive cache and pressure the *next* bayou launch.
  - try/except around the Metal-touching code so a single OOM raises
    a Python exception instead of aborting the process.

`bayou/commands/mem.py` already exposes the runtime memory state to the
user via /mem — this module is the proactive complement.
"""

from __future__ import annotations

import gc
import sys
from dataclasses import dataclass, field
from typing import Optional

import psutil


@dataclass
class OrphanProcess:
    pid: int
    cmd: str
    uptime_seconds: float
    rss_mb: float


@dataclass
class SafetyReport:
    physical_gb_total: float
    physical_gb_available: float
    swap_gb_total: float
    swap_gb_used: float
    swap_used_pct: float
    metal_working_set_gb: float  # macOS "wired" budget for the GPU
    orphans: list[OrphanProcess] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    should_refuse: bool = False

    def render(self) -> str:
        lines = [
            "[bayou] memory pre-flight:",
            f"  RAM:  {self.physical_gb_available:.1f} / {self.physical_gb_total:.1f} GB available",
            f"  swap: {self.swap_gb_used:.1f} / {self.swap_gb_total:.1f} GB used ({self.swap_used_pct:.0f}%)",
            f"  Metal wired budget: ~{self.metal_working_set_gb:.1f} GB",
        ]
        if self.orphans:
            lines.append(f"  ⓘ {len(self.orphans)} lingering bayou process(es):")
            for o in self.orphans:
                hrs = o.uptime_seconds / 3600
                age = (f"{hrs:.1f}h" if hrs >= 1 else f"{o.uptime_seconds / 60:.0f}m")
                lines.append(f"      pid={o.pid} rss={o.rss_mb:.0f}MB age={age}  {o.cmd}")
        for w in self.warnings:
            lines.append(f"  ⚠ {w}")
        # When we'd refuse to load, give one copy-paste-able command. Pre-
        # composed in the right order so the user doesn't have to think.
        if self.should_refuse:
            steps: list[str] = []
            if self.orphans:
                steps.append("kill " + " ".join(str(o.pid) for o in self.orphans))
            steps.append("sudo purge")
            lines.append("")
            lines.append("  → fix and retry:  " + " && ".join(steps))
            if self.orphans:
                lines.append(
                    "    (or pass --kill-orphans to have bayou kill them for you next launch)"
                )
        return "\n".join(lines)


def check_memory_safety(*, min_available_gb: float = 6.0) -> SafetyReport:
    """Snapshot the system's memory state and decide whether it's safe to
    load a large model. `min_available_gb` is the floor for available
    physical RAM below which we refuse to start (overridable via flag)."""
    vm = psutil.virtual_memory()
    sw = psutil.swap_memory()

    metal_working_set_gb = _metal_working_set_gb()

    rep = SafetyReport(
        physical_gb_total=vm.total / 1e9,
        physical_gb_available=vm.available / 1e9,
        swap_gb_total=sw.total / 1e9,
        swap_gb_used=sw.used / 1e9,
        swap_used_pct=sw.percent,
        metal_working_set_gb=metal_working_set_gb,
        orphans=_find_orphan_bayou_processes(),
    )

    if rep.physical_gb_available < min_available_gb:
        rep.warnings.append(
            f"only {rep.physical_gb_available:.1f} GB of physical RAM is available "
            f"(threshold: {min_available_gb} GB). Loading a large MoE model now "
            f"will likely trigger a Metal Insufficient-Memory abort. Try "
            f"`sudo purge` to flush inactive pages from prior bayou launches, "
            f"or close memory-heavy apps."
        )
        rep.should_refuse = True

    if rep.swap_used_pct >= 80:
        rep.warnings.append(
            f"swap is {rep.swap_used_pct:.0f}% full ({rep.swap_gb_used:.1f} / "
            f"{rep.swap_gb_total:.1f} GB). macOS is already paging actively; "
            f"any large MLX allocation may crash. Recommended: `sudo purge` "
            f"and/or reboot."
        )
        # 80% is a warning; >95% is a hard refuse.
        if rep.swap_used_pct >= 95:
            rep.should_refuse = True

    return rep


def recommend_cap(
    default_cap: int,
    *,
    available_gb: Optional[float] = None,
    swap_pct: Optional[float] = None,
) -> int:
    """Scale the moss-offload LRU cap to current available memory.

    Rough model: each cached expert is ~1.5 MB, ~37 MoE layers, so each
    +1 to cap costs ~55 MB resident. We keep at least ~6 GB headroom above
    the base model footprint. When swap is already pressured we step down
    further — 'available' RAM is misleading when the OS would have to
    swap-out other apps to honor it. Returns at minimum 2 (decode still
    works but slowly), at most default_cap (never auto-INCREASE)."""
    if available_gb is None:
        available_gb = psutil.virtual_memory().available / 1e9
    if swap_pct is None:
        swap_pct = psutil.swap_memory().percent

    # Reserve 6 GB for prefill activations + KV growth + other apps.
    headroom_gb = 6.0
    # When swap is hot the OS won't be able to back our allocation cheaply.
    # Add headroom proportional to how much swap is in use, since each new
    # MLX alloc will fight other apps for physical pages.
    if swap_pct >= 60:
        headroom_gb += (swap_pct - 60) / 5  # +1 GB per 5 pct above 60
    usable_gb = max(0.0, available_gb - headroom_gb)
    # Each cap unit ≈ 0.06 GB across 37 layers.
    auto_cap = max(2, int(usable_gb / 0.06))
    return min(default_cap, auto_cap)


@dataclass
class HardwareProfile:
    """What memory planning needs to know about the machine. All in GB."""
    total_gb: float
    available_gb: float
    metal_budget_gb: float   # Metal's max recommended working-set size
    swap_used_pct: float = 0.0


@dataclass
class ModelFootprint:
    """Estimated resident memory of a model, derived from on-disk weight
    sizes (no model load needed — MLX mmaps, so resident ≈ touched weights)."""
    vanilla_gb: float          # full in-process footprint loaded vanilla
    base_offload_gb: float     # dense/always-resident part under offload
    per_cap_gb: float          # added resident memory per +1 of the LRU cap
    can_offload: bool          # experts dir present
    requires_offload: bool = False  # too big to ever load vanilla
    # Transient peak while the model is being CONSTRUCTED. Non-lite offload
    # loads vanilla-sized then drops the experts, so its peak ≈ vanilla even
    # though steady-state is small. lite/vanilla peak == their resident size.
    load_peak_gb: float = 0.0


@dataclass
class LoadPlan:
    decision: str              # "vanilla" | "offload" | "refuse"
    cap: int | None            # offload cap when decision == "offload"
    usable_gb: float           # budget the model was planned against (now)
    reason: str
    transient: bool = False    # refuse() that would succeed if RAM were freed
    tight_load: bool = False   # fits steady-state but load peak is over budget

    @property
    def ok(self) -> bool:
        return self.decision != "refuse"


# Below this cap, offload decode is too slow to be worth it / barely fits.
MIN_OFFLOAD_CAP = 1


def _reserve_gb(total_gb: float) -> float:
    """OS + KV cache + prefill-activation headroom, scaled to the machine."""
    return max(4.0, 0.25 * total_gb)


def _usable(budget_gb: float, total_gb: float, metal_gb: float) -> float:
    return max(0.0, min(metal_gb, budget_gb) - _reserve_gb(total_gb))


def _fit(usable: float, fp: ModelFootprint, requested_cap: int):
    """Return ('vanilla', None) / ('offload', cap) / (None, None) for a budget.
    Steady-state fit decides feasibility; the load peak is handled separately."""
    if not fp.requires_offload and fp.vanilla_gb <= usable:
        return "vanilla", None
    if fp.can_offload and fp.base_offload_gb <= usable:
        room = usable - fp.base_offload_gb
        max_cap = int(room / fp.per_cap_gb) if fp.per_cap_gb > 0 else requested_cap
        if max_cap >= MIN_OFFLOAD_CAP:
            return "offload", max(MIN_OFFLOAD_CAP, min(requested_cap, max_cap))
    return None, None


def plan_load(hw: HardwareProfile, fp: ModelFootprint, *,
              requested_cap: int) -> LoadPlan:
    """Decide how (or whether) to load a model on THIS machine — the
    before-load memory-safety guarantee. Hardware-relative, so it behaves on
    an 8 GB Air and a 128 GB Studio alike. Never returns a plan we expect to
    OOM. A refusal distinguishes 'too small, ever' (capacity) from 'not enough
    free RAM right now' (transient) so the guidance is actionable."""
    usable_now = _usable(hw.available_gb, hw.total_gb, hw.metal_budget_gb)
    usable_cap = _usable(hw.total_gb, hw.total_gb, hw.metal_budget_gb)  # if idle

    decision, cap = _fit(usable_now, fp, requested_cap)
    if decision:
        # Steady-state fits now. Flag a tight load when the construction peak
        # exceeds the budget (non-lite offload materializes vanilla briefly).
        peak = fp.vanilla_gb if decision == "vanilla" else fp.load_peak_gb
        tight = peak > usable_now + 1e-6
        detail = (f"{decision}"
                  + (f" cap={cap}" if cap is not None else "")
                  + f": fits ~{usable_now:.1f} GB usable")
        if tight:
            detail += (f"; ⚠ load peak ~{peak:.1f} GB may pressure memory during "
                       f"construction — close apps or `sudo purge` if it stalls")
        return LoadPlan(decision, cap, usable_now, detail, tight_load=tight)

    # Doesn't fit right now. Would it fit on an idle machine?
    idle_decision, _ = _fit(usable_cap, fp, requested_cap)
    need = fp.base_offload_gb if (fp.can_offload and not fp.requires_offload
                                  ) or fp.requires_offload else fp.vanilla_gb
    reserve = _reserve_gb(hw.total_gb)
    if idle_decision:
        return LoadPlan(
            "refuse", None, usable_now,
            f"only ~{usable_now:.1f} GB usable right now (~{hw.available_gb:.1f} GB "
            f"free − {reserve:.1f} GB safety reserve), but the model needs "
            f"~{need:.1f} GB. This Mac CAN run it once memory is freed — close "
            f"apps, `sudo purge`, or kill stray bayou processes, then retry.",
            transient=True)
    return LoadPlan(
        "refuse", None, usable_cap,
        f"this Mac is too small for this model: needs ~{need:.1f} GB but only "
        f"~{usable_cap:.1f} GB is usable even idle ({hw.total_gb:.0f} GB total − "
        f"{reserve:.1f} GB reserve, Metal budget {hw.metal_budget_gb:.0f} GB). Use "
        f"a smaller model" + ("" if fp.can_offload else " or add an experts dir") + ".")


def estimate_footprint(model_dir, experts_dir=None, *,
                       requires_offload: bool = False) -> ModelFootprint:
    """Estimate a model's resident footprint from on-disk weight sizes. MLX
    mmaps safetensors, so resident memory tracks the weights actually used:
    vanilla ≈ all weights; offload base ≈ the stripped model dir; each cap
    unit ≈ one cached expert per MoE layer."""
    from pathlib import Path

    def _dir_weight_gb(d) -> float:
        p = Path(d)
        if not p.exists():
            return 0.0
        total = 0
        for pat in ("*.safetensors", "*.npz", "*.gguf", "*.bin"):
            for f in p.glob(pat):
                try:
                    total += f.stat().st_size
                except OSError:
                    continue
        return total / 1e9

    model_gb = _dir_weight_gb(model_dir)
    experts_gb = _dir_weight_gb(experts_dir) if experts_dir else 0.0
    can_offload = experts_gb > 0

    # Per-cap cost: experts are split across MoE layers; one cached expert per
    # layer per cap unit. Estimate per-layer-per-expert from the experts dir.
    n_expert_files = 0
    per_cap_gb = 0.06  # fallback matching recommend_cap's heuristic
    if can_offload:
        from pathlib import Path as _P
        layers = list(_P(experts_dir).glob("layer_*.safetensors"))
        n_expert_files = len(layers)
        if n_expert_files:
            # crude: total experts bytes / (#layers) ≈ all experts of one
            # layer; one cached expert adds a fraction. Keep the conservative
            # heuristic but scale to actual sizes.
            per_cap_gb = max(0.02, (experts_gb / n_expert_files) / 8.0)

    # Layout note: model_dir holds the FULL vanilla weights (dense + stacked
    # experts). experts_dir, when present, is a SEPARATE on-disk copy of just
    # the experts for the offload reader — so it must NOT be added to the
    # vanilla footprint (that double-counts). Vanilla resident ≈ model_dir
    # (verified: matches measured mx_active within a few %). Offload keeps only
    # the dense part resident ≈ model_dir minus the experts portion.
    vanilla_gb = model_gb
    base_offload_gb = max(0.5, model_gb - experts_gb) if can_offload else model_gb

    # Construction peak: a lite/requires_offload model never materializes the
    # full weights (peak ≈ base). A non-lite offload loads vanilla then drops
    # experts (peak ≈ vanilla). Vanilla load peaks at its resident size.
    load_peak_gb = base_offload_gb if requires_offload else vanilla_gb

    return ModelFootprint(
        vanilla_gb=vanilla_gb,
        base_offload_gb=base_offload_gb,
        per_cap_gb=per_cap_gb,
        can_offload=can_offload,
        requires_offload=requires_offload,
        load_peak_gb=load_peak_gb,
    )


@dataclass
class ModelChoice:
    name: str
    model_dir: "object"
    experts_dir: "object | None"
    offload: bool
    cap: int
    plan: LoadPlan


def select_best_model(candidates, hw: HardwareProfile, *, requested_cap: int):
    """Pick the most-preferred installed model that FITS this machine.

    `candidates` is a list of (name, model_dir, experts_dir|None) in preference
    order (best/largest first). Returns (ModelChoice|None, plans) where plans is
    [(name, LoadPlan)] for every installed candidate — so the caller can explain
    why nothing fit. This is what makes the default launch memory-safe: an 8 GB
    Mac auto-lands on a small model instead of refusing the biggest one."""
    from pathlib import Path

    plans: list = []
    for name, md, ed in candidates:
        md = Path(md)
        if not md.exists() or not (md / "config.json").exists():
            continue
        has_experts = bool(
            ed and Path(ed).exists() and any(Path(ed).glob("layer_*.safetensors"))
        )
        fp = estimate_footprint(md, Path(ed) if has_experts else None)
        plan = plan_load(hw, fp, requested_cap=requested_cap)
        plans.append((name, plan))
        if plan.ok:
            choice = ModelChoice(
                name=name, model_dir=md,
                experts_dir=Path(ed) if has_experts else None,
                offload=(plan.decision == "offload"),
                cap=plan.cap or requested_cap, plan=plan,
            )
            return choice, plans
    return None, plans


def current_hardware() -> HardwareProfile:
    """Snapshot this machine for planning."""
    vm = psutil.virtual_memory()
    sw = psutil.swap_memory()
    return HardwareProfile(
        total_gb=vm.total / 1e9,
        available_gb=vm.available / 1e9,
        metal_budget_gb=_metal_working_set_gb() or (vm.total / 1e9) * 0.75,
        swap_used_pct=sw.percent,
    )


def kill_orphans(orphans: list[OrphanProcess], *, grace_seconds: float = 2.0) -> int:
    """Send SIGTERM to each orphan, wait briefly, then SIGKILL any that
    didn't exit. Returns the number successfully terminated."""
    import os
    import signal as _sig
    import time

    if not orphans:
        return 0

    pids = [o.pid for o in orphans]
    for pid in pids:
        try:
            os.kill(pid, _sig.SIGTERM)
        except (ProcessLookupError, PermissionError):
            continue

    # Brief wait for graceful exit.
    deadline = time.time() + grace_seconds
    while time.time() < deadline:
        if not any(_pid_alive(p) for p in pids):
            break
        time.sleep(0.1)

    killed = 0
    for pid in pids:
        if _pid_alive(pid):
            try:
                os.kill(pid, _sig.SIGKILL)
                killed += 1
            except (ProcessLookupError, PermissionError):
                pass
        else:
            killed += 1
    return killed


def _pid_alive(pid: int) -> bool:
    try:
        return psutil.Process(pid).is_running()
    except psutil.NoSuchProcess:
        return False


def _find_orphan_bayou_processes() -> list[OrphanProcess]:
    """Find bayou-related Python processes other than our own. Background
    daemons (capture, think queue) tend to accumulate if not shut down —
    surfacing them lets the user kill stragglers before they squeeze the
    next chat session out of RAM."""
    import os
    import time

    my_pid = os.getpid()
    parent_pid = os.getppid()
    out: list[OrphanProcess] = []
    now = time.time()

    for proc in psutil.process_iter(["pid", "name", "cmdline", "create_time", "memory_info"]):
        try:
            pid = proc.info["pid"]
            if pid == my_pid or pid == parent_pid:
                continue
            cmdline = proc.info.get("cmdline") or []
            if not cmdline:
                continue
            joined = " ".join(cmdline)
            # Match `-m bayou.*` (daemon / capture / think) and direct
            # `bayou` console-script invocations. Skip our own shell wrapper.
            if "bayou." not in joined and "/bayou " not in joined and not joined.endswith(" bayou"):
                continue
            # Skip if this is the bayou capture daemon's child workers
            # being double-counted via parent group — just take leaves.
            rss = proc.info.get("memory_info")
            rss_mb = (rss.rss / (1024 * 1024)) if rss else 0.0
            uptime = now - proc.info["create_time"]
            # Trim cmd for display.
            display = joined
            if len(display) > 80:
                display = display[:77] + "..."
            out.append(OrphanProcess(
                pid=pid, cmd=display, uptime_seconds=uptime, rss_mb=rss_mb,
            ))
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue

    # Sort by uptime descending — oldest stragglers first.
    out.sort(key=lambda o: o.uptime_seconds, reverse=True)
    return out


def _metal_working_set_gb() -> float:
    """Best-effort read of Metal's recommended wired-memory budget.
    On a 24 GB Mac this is ~18 GB. Returns 0.0 if unavailable."""
    try:
        import mlx.core as mx
        # mx.device_info() is the current API; mx.metal.device_info() exists
        # but is deprecated. Prefer the new one, fall back for older mlx.
        info_fn = getattr(mx, "device_info", None) or mx.metal.device_info
        info = info_fn()
        size = info.get("max_recommended_working_set_size")
        if size is None:
            size = info.get("memory_size", 0) * 0.75
        return float(size) / 1e9
    except Exception:
        return 0.0


def evict_model_pages(model_dir) -> int:
    """Hint the kernel to evict cached pages of model weight files.

    Why: MLX loads safetensors via mmap. When we drop the Python
    references to those tensors and call `mx.clear_cache()`, MLX's
    own pool is freed — but the underlying file-backed mappings stay
    on macOS's *inactive* list as filesystem cache, waiting for memory
    pressure that may never come in the current session. Across
    repeated launches this is what fills swap.

    Open each .safetensors, mmap briefly with PROT_READ, call
    MADV_DONTNEED (or MADV_FREE on Darwin where DONTNEED isn't
    exposed), close. That moves the pages from inactive → free
    *immediately* rather than waiting.

    Returns the count of files advised.
    """
    import mmap
    import os
    from pathlib import Path

    p = Path(model_dir)
    if not p.exists():
        return 0

    # Prefer DONTNEED (Linux semantics: drop pages now). On macOS that
    # constant may not be exposed in Python's mmap module — fall back
    # to MADV_FREE (Darwin semantics: kernel may reclaim lazily, still
    # better than leaving pages on the inactive list indefinitely).
    advise_const = getattr(mmap, "MADV_DONTNEED", None)
    if advise_const is None:
        advise_const = getattr(mmap, "MADV_FREE", None)
    if advise_const is None:
        return 0

    evicted = 0
    # Cover all the file extensions MLX loads weights from.
    patterns = ("*.safetensors", "*.npz", "*.gguf", "*.bin")
    for pattern in patterns:
        for f in p.glob(pattern):
            try:
                with open(f, "rb") as fp:
                    size = os.fstat(fp.fileno()).st_size
                    if size == 0:
                        continue
                    with mmap.mmap(
                        fp.fileno(), size, prot=mmap.PROT_READ
                    ) as mm:
                        mm.madvise(advise_const)
                evicted += 1
            except (OSError, ValueError):
                # File deleted mid-walk, permission denied, etc. — skip.
                continue
    return evicted


def cleanup_mlx() -> None:
    """Aggressively drop MLX pool memory + force a GC pass. Call on
    shutdown so the next bayou launch sees a clean inactive list rather
    than ~20 GB of leftover mmap'd model pages."""
    gc.collect()
    try:
        import mlx.core as mx
        mx.clear_cache()
    except Exception:
        pass


class OOMError(RuntimeError):
    """Raised when Metal command buffer execution hits Insufficient Memory.
    Caller can catch this and surface a user-friendly message instead of
    letting the C++ abort tear down the process."""

    @classmethod
    def is_oom(cls, exc: BaseException) -> bool:
        """Heuristic: does this exception look like a Metal OOM?"""
        msg = str(exc).lower()
        return any(p in msg for p in (
            "insufficient memory",
            "kiogpucommandbuffercallback",
            "out of memory",
            "metal command buffer",
        ))
