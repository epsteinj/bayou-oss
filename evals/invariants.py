"""Structural harness invariants — properties that must hold regardless of
the model. Unlike tasks (which exercise behavior over a conversation), these
assert internal structure directly. Run via `python -m evals.run --checks`.
"""

from __future__ import annotations

import os
import tempfile
from contextlib import contextmanager


@contextmanager
def _headless_app():
    """Construct a real App with no model / no TTY, for white-box checks."""
    import bayou.app as appmod
    from bayou.app import App, AppOptions
    from bayou.tools.registry import default_registry
    from evals.harness import _DummyInput, _Silent
    from evals.scripted_backend import ScriptedBackend

    orig_input = appmod.Input
    appmod.Input = _DummyInput
    app = App(ScriptedBackend([]), default_registry(), AppOptions())
    app.renderer = _Silent()
    try:
        yield app
    finally:
        try: app.scheduler.stop()
        except Exception: pass
        appmod.Input = orig_input


def check_prompt_cache_prefix() -> tuple[str, bool, str]:
    """#5: the system prompt's stable prefix must stay byte-identical as the
    volatile context (cwd, plan mode) changes, so the KV cache prefix survives."""
    with _headless_app() as app:
        stable = app.stable_system_prefix()
        prompts = []

        prompts.append(app._build_system_prompt())                 # baseline

        cwd0 = os.getcwd()
        d = tempfile.mkdtemp(prefix="bayou-inv-")
        try:
            os.chdir(d)
            prompts.append(app._build_system_prompt())             # different cwd
        finally:
            os.chdir(cwd0)
            os.rmdir(d)

        app.plan_mode = True
        prompts.append(app._build_system_prompt())                 # plan mode on
        app.plan_mode = False

    starts_ok = all(p.startswith(stable) for p in prompts)
    one_prefix = len({p[: len(stable)] for p in prompts}) == 1
    nontrivial = len(stable) > 100
    differ = len(set(prompts)) > 1   # volatile suffix actually varied
    ok = starts_ok and one_prefix and nontrivial and differ
    detail = (f"stable_len={len(stable)} variants={len(set(prompts))} "
              f"starts_ok={starts_ok} one_prefix={one_prefix}")
    return ("#5 system-prompt cacheable prefix stable across cwd/plan", ok, detail)


def check_truncation_line_aware() -> tuple[str, bool, str]:
    """#8: tool-result truncation cuts at line boundaries (no mid-line slice),
    honors cap<=0 as 'no truncation', and is a no-op on already-small output."""
    import re
    from bayou.app import _truncate_tool_result

    big = "\n".join(f"line {i:04d}" for i in range(2000))
    out = _truncate_tool_result(big, 500)
    has_marker = "[truncated" in out
    head = out.split("…[truncated")[0].rstrip("\n")
    last_line = head.split("\n")[-1] if head else ""
    head_intact = re.fullmatch(r"line \d{4}", last_line) is not None
    skip_when_zero = _truncate_tool_result(big, 0) == big
    noop_small = _truncate_tool_result("short output", 500) == "short output"

    ok = has_marker and head_intact and skip_when_zero and noop_small
    detail = (f"marker={has_marker} head_intact={head_intact} "
              f"(last_line={last_line!r}) skip0={skip_when_zero} noop={noop_small}")
    return ("#8 tool-result truncation is line-aware + cap-aware", ok, detail)


def check_parallel_speedup() -> tuple[str, bool, str]:
    """#9: multiple parallel-safe tool calls in one turn run concurrently —
    measured: 3 calls to a 0.15s tool finish in ~0.15s parallel vs ~0.45s
    serial. Also confirms results stay in the model's original order."""
    import time
    import bayou.app as appmod
    from bayou.app import App, AppOptions
    from bayou.tools.registry import Tool, default_registry
    from evals.harness import _DummyInput, _Silent
    from evals.scripted_backend import ScriptedBackend

    def _sleepy(args, ctx=None):
        time.sleep(0.15)
        return f"slept {args.get('n')}"

    def _timed(parallel: bool) -> float:
        backend = ScriptedBackend([
            [("tool", {"name": "sleepy", "arguments": {"n": i}}) for i in range(3)],
            [("text", "done")],
        ])
        orig = appmod.Input
        appmod.Input = _DummyInput
        app = App(backend, default_registry(),
                  AppOptions(auto_approve=True, parallel_tools=parallel))
        appmod.Input = orig
        app.renderer = _Silent()
        app.tools.register(Tool(
            name="sleepy", description="sleep then echo",
            parameters={"type": "object", "properties": {"n": {"type": "integer"}}},
            execute=_sleepy, parallel_safe=True))
        app.conv.add_user("go")
        t0 = time.perf_counter()
        app._one_turn()
        dt = time.perf_counter() - t0
        try: app.scheduler.stop()
        except Exception: pass
        return dt

    serial = _timed(False)
    parallel = _timed(True)
    ok = serial > 0.3 and parallel < serial * 0.6
    return ("#9 parallel-safe tools execute concurrently", ok,
            f"serial={serial:.2f}s parallel={parallel:.2f}s")


def check_memory_planner_matrix() -> tuple[str, bool, str]:
    """Memory safety regardless of hardware: plan_load must make the right
    refuse/offload/vanilla call across machines from 8 GB to 128 GB. Pure
    function — no model, no mlx — so the whole matrix runs anywhere."""
    from bayou.runtime_safety import HardwareProfile, ModelFootprint, plan_load

    def hw(total):  # fresh machine: available≈total, Metal budget ≈ 75%
        return HardwareProfile(total_gb=total, available_gb=total,
                               metal_budget_gb=total * 0.75)

    tiny = ModelFootprint(vanilla_gb=2.0, base_offload_gb=2.0, per_cap_gb=0.05,
                          can_offload=False)
    mid = ModelFootprint(vanilla_gb=9.0, base_offload_gb=5.0, per_cap_gb=0.10,
                         can_offload=True)
    big = ModelFootprint(vanilla_gb=18.0, base_offload_gb=3.0, per_cap_gb=0.06,
                         can_offload=True)
    huge = ModelFootprint(vanilla_gb=200.0, base_offload_gb=20.0, per_cap_gb=0.5,
                          can_offload=True, requires_offload=True)

    # (total_gb, model, expected_decision)
    matrix = [
        (8,  tiny, "vanilla"),   (8,  mid, "refuse"),  (8,  big, "refuse"), (8, huge, "refuse"),
        (16, tiny, "vanilla"),   (16, mid, "offload"), (16, big, "offload"), (16, huge, "refuse"),
        (24, mid,  "vanilla"),   (24, big, "offload"),
        (36, big,  "vanilla"),
        (64, big,  "vanilla"),   (64, huge, "offload"),
        (128, big, "vanilla"),   (128, huge, "offload"),
    ]
    failures = []
    for total, fp, expected in matrix:
        plan = plan_load(hw(total), fp, requested_cap=16)
        if plan.decision != expected:
            failures.append(f"{total}GB/{fp.vanilla_gb:.0f}GB-model: "
                            f"got {plan.decision}, want {expected}")
        # Safety property: an accepted plan must fit the usable budget.
        if plan.decision == "offload":
            need = fp.base_offload_gb + (plan.cap or 0) * fp.per_cap_gb
            if need > plan.usable_gb + 1e-6:
                failures.append(f"{total}GB offload over budget: {need:.1f}>{plan.usable_gb:.1f}")
        if plan.decision == "vanilla" and fp.vanilla_gb > plan.usable_gb + 1e-6:
            failures.append(f"{total}GB vanilla over budget")

    # #5: transient (busy now) vs capacity (too small ever) refusal.
    busy24 = HardwareProfile(total_gb=24, available_gb=5, metal_budget_gb=18)
    p_busy = plan_load(busy24, big, requested_cap=16)   # 24GB can run big, but only 5 free
    if not (p_busy.decision == "refuse" and p_busy.transient):
        failures.append(f"busy-24GB/big: want transient refuse, got {p_busy.decision} transient={p_busy.transient}")
    small8 = HardwareProfile(total_gb=8, available_gb=8, metal_budget_gb=6)
    p_small = plan_load(small8, big, requested_cap=16)   # 8GB can never run big
    if not (p_small.decision == "refuse" and not p_small.transient):
        failures.append(f"8GB/big: want capacity refuse, got transient={p_small.transient}")

    # #2: non-lite offload whose construction peak exceeds budget → tight_load.
    peaky = ModelFootprint(vanilla_gb=17.0, base_offload_gb=2.0, per_cap_gb=0.05,
                           can_offload=True, load_peak_gb=17.0)
    p_tight = plan_load(hw(24), peaky, requested_cap=16)  # steady fits, peak 17 > usable
    if not (p_tight.decision == "offload" and p_tight.tight_load):
        failures.append(f"peaky/24GB: want offload+tight_load, got {p_tight.decision} tight={p_tight.tight_load}")

    ok = not failures
    detail = "15 cells + transient/capacity/tight-load all correct" if ok else "; ".join(failures[:4])
    return ("memory planner safe across 8–128 GB hardware matrix", ok, detail)


def check_model_autoselect_fits() -> tuple[str, bool, str]:
    """Auto-select must pick the largest model that FITS, not always the biggest.
    Uses footprints injected via a stub so it runs without real model dirs."""
    from bayou.runtime_safety import (
        HardwareProfile, ModelFootprint, plan_load,
    )

    # Stand-in for select_best_model's loop using injected footprints (avoids
    # needing real dirs): walk preference order, take first that plans ok.
    big = ModelFootprint(18, 3, 0.06, can_offload=True, load_peak_gb=18)   # 35B
    mid = ModelFootprint(17, 0.9, 0.04, can_offload=True, load_peak_gb=17)  # 30B
    small = ModelFootprint(5, 5, 0.0, can_offload=False, load_peak_gb=5)    # 9B dense
    order = [("big", big), ("mid", mid), ("small", small)]

    def pick(total, avail):
        hw = HardwareProfile(total_gb=total, available_gb=avail,
                             metal_budget_gb=total * 0.75)
        for name, fp in order:
            if plan_load(hw, fp, requested_cap=16).ok:
                return name
        return None

    cases = [
        (64, 64, "big"),     # roomy → biggest
        (24, 24, "big"),     # 24GB idle → big offloads (base 3)
        (16, 16, "big"),     # base 3 still fits
        (8,  8,  "mid"),     # big base 3 fits? usable=6-4=2 <3 → mid base .9 fits
        (8,  3,  None),      # 8GB, only 3 free → nothing fits now
    ]
    failures = []
    for total, avail, expected in cases:
        got = pick(total, avail)
        if got != expected:
            failures.append(f"{total}GB/{avail}free: got {got}, want {expected}")
    ok = not failures
    return ("auto-select picks largest model that fits the hardware", ok,
            "all cases correct" if ok else "; ".join(failures))


ALL_CHECKS = [check_prompt_cache_prefix, check_truncation_line_aware,
              check_parallel_speedup, check_memory_planner_matrix,
              check_model_autoselect_fits]


def run_checks() -> bool:
    print(f"\n{'='*64}\nSTRUCTURAL INVARIANTS\n{'='*64}")
    all_ok = True
    for fn in ALL_CHECKS:
        try:
            name, ok, detail = fn()
        except Exception as e:
            name, ok, detail = (fn.__name__, False, f"raised {type(e).__name__}: {e}")
        all_ok &= ok
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}\n         {detail}")
    return all_ok
