"""Eval suite runner + scorecard.

  python -m evals.run            # scripted harness-behavior suite (no model)
  python -m evals.run --ab       # scripted, validation OFF vs ON (the #2 delta)
  python -m evals.run --real     # real local model (run on the Mac)
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter

from evals.harness import TaskResult, run_task
from evals.scripted_backend import ScriptedBackend
from evals.tasks import real_tasks, scripted_tasks


def _run_scripted(validate: bool = True, recover: bool = True,
                  detect_repeats: bool = True, compact: bool = True,
                  abort_skips: bool = True, recover_oom: bool = True,
                  only: str = "") -> list[TaskResult]:
    results = []
    for task in scripted_tasks():
        if only and not task.id.startswith(only):
            continue
        backend = ScriptedBackend(task.script)
        results.append(run_task(task, backend, validate=validate, recover=recover,
                                detect_repeats=detect_repeats, compact=compact,
                                abort_skips=abort_skips, recover_oom=recover_oom,
                                plan_mode=task.plan_mode))
    return results


def _run_real() -> list[TaskResult]:
    # Build the real backend ONCE (auto-select model like cli.py does).
    from pathlib import Path
    from bayou.model.moss_backend import MossBackend

    cache = Path.home() / ".cache"
    model = next((cache / n for n in ("moss_qwen35b_model", "moss_model")
                  if (cache / n / "config.json").exists()), None)
    if model is None:
        print("[evals] no model dir found under ~/.cache — cannot run --real",
              file=sys.stderr)
        return []
    print(f"[evals] loading real model {model.name} (one time) ...", file=sys.stderr)
    backend = MossBackend(model_dir=str(model))

    results = []
    try:
        for task in real_tasks():
            results.append(run_task(task, backend, validate=True,
                                    close_backend=False))
    finally:
        backend.close()
    return results


def _scorecard(results: list[TaskResult], title: str) -> float:
    print(f"\n{'='*64}\n{title}\n{'='*64}")
    n_pass = sum(r.passed for r in results)
    kinds: Counter = Counter()
    total_turns = 0
    for r in results:
        mark = "PASS" if r.passed else "FAIL"
        print(f"  [{mark}] {r.task_id}")
        if r.error:
            print(f"         ! harness error: {r.error.splitlines()[0]}")
        for name, ok in r.assertions:
            if not ok:
                print(f"         ✗ {name}")
        for t in r.ctx.tool_events:
            kinds[t.kind] += 1
        total_turns += r.ctx.n_turns
    n = len(results) or 1
    rate = n_pass / n
    print(f"\n  pass rate:     {n_pass}/{len(results)}  ({rate:.0%})")
    print(f"  tool calls:    {dict(kinds)}")
    print(f"  avg turns:     {total_turns / n:.1f}")
    return rate


def main() -> int:
    ap = argparse.ArgumentParser(prog="evals.run")
    ap.add_argument("--real", action="store_true", help="run real-model tasks")
    ap.add_argument("--ab", action="store_true",
                    help="scripted, validation OFF then ON (measures #2)")
    ap.add_argument("--ab-parse", action="store_true",
                    help="parser-recovery tasks, recovery OFF then ON (measures #3)")
    ap.add_argument("--ab-repeat", action="store_true",
                    help="repeat-detection tasks, detection OFF then ON (measures #6)")
    ap.add_argument("--ab-compact", action="store_true",
                    help="compaction tasks, compaction OFF then ON (measures #4)")
    ap.add_argument("--ab-abort", action="store_true",
                    help="abort tasks, skip-pending OFF then ON (measures #7)")
    ap.add_argument("--ab-oom", action="store_true",
                    help="OOM tasks, recovery OFF then ON")
    ap.add_argument("--checks", action="store_true",
                    help="run structural harness invariants (no model)")
    args = ap.parse_args()

    if args.checks:
        from evals.invariants import run_checks
        return 0 if run_checks() else 1

    if args.real:
        _scorecard(_run_real(), "REAL MODEL SUITE")
        return 0

    if args.ab:
        off = _scorecard(_run_scripted(validate=False),
                         "SCRIPTED — tool-arg validation OFF")
        on = _scorecard(_run_scripted(validate=True),
                        "SCRIPTED — tool-arg validation ON")
        print(f"\n>>> validation OFF pass rate {off:.0%}  →  ON {on:.0%}  "
              f"(Δ {on - off:+.0%})\n")
        return 0

    if args.ab_parse:
        off = _scorecard(_run_scripted(recover=False, only="parse_"),
                         "SCRIPTED — parser-error recovery OFF")
        on = _scorecard(_run_scripted(recover=True, only="parse_"),
                        "SCRIPTED — parser-error recovery ON")
        print(f"\n>>> recovery OFF pass rate {off:.0%}  →  ON {on:.0%}  "
              f"(Δ {on - off:+.0%})\n")
        return 0

    if args.ab_repeat:
        off = _scorecard(_run_scripted(detect_repeats=False, only="repeat_"),
                         "SCRIPTED — repeat detection OFF")
        on = _scorecard(_run_scripted(detect_repeats=True, only="repeat_"),
                        "SCRIPTED — repeat detection ON")
        print(f"\n>>> detection OFF pass rate {off:.0%}  →  ON {on:.0%}  "
              f"(Δ {on - off:+.0%})\n")
        return 0

    if args.ab_compact:
        off = _scorecard(_run_scripted(compact=False, only="compact_"),
                         "SCRIPTED — context compaction OFF")
        on = _scorecard(_run_scripted(compact=True, only="compact_"),
                        "SCRIPTED — context compaction ON")
        print(f"\n>>> compaction OFF pass rate {off:.0%}  →  ON {on:.0%}  "
              f"(Δ {on - off:+.0%})\n")
        return 0

    if args.ab_abort:
        off = _scorecard(_run_scripted(abort_skips=False, only="abort_"),
                         "SCRIPTED — abort skips pending tools OFF")
        on = _scorecard(_run_scripted(abort_skips=True, only="abort_"),
                        "SCRIPTED — abort skips pending tools ON")
        print(f"\n>>> abort-skip OFF pass rate {off:.0%}  →  ON {on:.0%}  "
              f"(Δ {on - off:+.0%})\n")
        return 0

    if args.ab_oom:
        off = _scorecard(_run_scripted(recover_oom=False, only="oom_"),
                         "SCRIPTED — OOM recovery OFF")
        on = _scorecard(_run_scripted(recover_oom=True, only="oom_"),
                        "SCRIPTED — OOM recovery ON")
        print(f"\n>>> OOM-recovery OFF pass rate {off:.0%}  →  ON {on:.0%}  "
              f"(Δ {on - off:+.0%})\n")
        return 0

    rate = _scorecard(_run_scripted(validate=True), "SCRIPTED HARNESS SUITE")
    return 0 if rate == 1.0 else 1


if __name__ == "__main__":
    sys.exit(main())
