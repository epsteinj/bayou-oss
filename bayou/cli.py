"""bayou CLI entry point."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from bayou.app import App, AppOptions, DEFAULT_SYSTEM_PROMPT
from bayou.config import ensure_dirs
from bayou.instance_lock import InstanceConflict, acquire as acquire_lock
from bayou.mcp import MCPRegistry, load_mcp_config
from bayou.mcp.bridge import register_mcp_tools
from bayou.model import MossBackend
from bayou.tools import default_registry


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="bayou",
        description="A local agent harness with speculative decoding for Apple Silicon (MLX).",
    )
    p.add_argument(
        "--model",
        default=None,  # auto-detect newest available model
        help="Path to an mlx_lm-compatible model directory.",
    )
    p.add_argument(
        "--offload",
        action=argparse.BooleanOptionalAction,
        default=None,  # auto-detect: on if experts dir is present
        help="Apply moss expert offload (cap-bound MLX memory; slower). "
             "Defaults to on if ~/.cache/moss_experts has per-expert files.",
    )
    p.add_argument(
        "--experts",
        default=None,  # auto-detect alongside --model
        help="Per-expert files dir (only used with --offload).",
    )
    p.add_argument(
        "--cap",
        type=int,
        default=8,
        help="LRU cap for --offload (default 8 — keeps RAM lean for multitasking; raise to 16 for ~20%% faster decode if you have memory headroom).",
    )
    p.add_argument(
        "--lite-construct",
        action="store_true",
        help="Skip SwitchGLU allocation at model construction (required for V3-class models that don't fit vanilla).",
    )
    p.add_argument(
        "--predictors",
        default=None,
        help="Dir of predictive-prefetch probes (probe_L*.npz) for --offload. "
             "Auto-detected as the experts dir's _predictors sibling if present; "
             "absent that, offload runs pure-LRU. Train probes via "
             "scripts/collect_training_data.py + scripts/train_predictor.py.",
    )
    p.add_argument(
        "--predict-top-n",
        type=int,
        default=16,
        help="How many predicted experts to warm per layer when prefetch is on (default 16).",
    )
    p.add_argument(
        "--draft-model",
        default=None,
        help="Path to a small draft model for speculative decoding (must share tokenizer with --model). "
             "Auto-detects ~/.cache/moss_draft_model if not specified. "
             "Mutually exclusive with --draft-url.",
    )
    p.add_argument(
        "--draft-url",
        default=None,
        help="URL of a remote draft server (e.g. an iPhone running BayouDraft at "
             "http://<iphone-ip>:8717). Routes spec-dec through HTTP instead of "
             "loading a local draft model — frees the Metal budget for the target "
             "model and uses the phone's neural engine in parallel. "
             "Pass `auto` to scan the Mac's USB-link-local peers for a running "
             "BayouDraft server (iPhone over USB-C tether). "
             "Mutually exclusive with --draft-model.",
    )
    p.add_argument(
        "--num-draft-tokens",
        type=int,
        default=4,
        help="Tokens drafted per spec-dec step (default 4).",
    )
    p.add_argument("--max-tokens", type=int, default=1024)
    p.add_argument(
        "--auto-approve",
        action="store_true",
        help="Skip destructive-op confirmation prompts. USE WITH CARE.",
    )
    p.add_argument("--system", default=DEFAULT_SYSTEM_PROMPT, help="System prompt override.")
    p.add_argument(
        "--allow-concurrent",
        action="store_true",
        help="Allow another bayou to start while one is already running. By default we refuse — "
             "two concurrent processes blow the Metal wired-memory budget at load time.",
    )
    p.add_argument(
        "--force-unsafe",
        action="store_true",
        help="Bypass the memory pre-flight check. Only use if you understand "
             "the risk — a low-memory load can crash Metal with SIGABRT.",
    )
    p.add_argument(
        "--kill-orphans",
        action="store_true",
        help="Before loading, kill any lingering bayou processes that the "
             "pre-flight surfaces. Saves you the kill-PID dance when a prior "
             "session crashed or a daemon got stuck.",
    )
    p.add_argument(
        "--in-process",
        action="store_true",
        help="Load the model in THIS process instead of a subprocess worker. "
             "Slightly lower IPC overhead, but macOS only reclaims the model's "
             "Metal wired memory when the process exits — so it accumulates "
             "across /model swaps and pressures the next launch. Isolated "
             "(the default) avoids that. Use only if you know you want it.",
    )
    # Back-compat: --isolated is now the default; keep the flag as a no-op so
    # existing scripts/muscle-memory don't error.
    p.add_argument("--isolated", action="store_true", help=argparse.SUPPRESS)
    return p


def main() -> int:
    args = build_parser().parse_args()
    ensure_dirs()

    # Refuse to launch if another bayou is already alive — two concurrent
    # processes peak >30 GB MLX during model load and crash Metal.
    try:
        acquire_lock(allow_concurrent=args.allow_concurrent)
    except InstanceConflict as e:
        print(f"[bayou] {e}", file=sys.stderr)
        return 1

    # Auto-pick a model that FITS this machine. Preference order is largest →
    # smallest; we select the most-preferred whose memory plan fits the current
    # hardware, so an 8 GB Mac (or a pressured 26 GB one) lands on a model that
    # loads instead of refusing the biggest one.
    _auto_offload: bool | None = None
    if args.model is None:
        from bayou.runtime_safety import current_hardware, select_best_model
        cache = Path.home() / ".cache"
        candidates = [
            ("qwen35b", cache / "moss_qwen35b_model", cache / "moss_qwen35b_experts"),
            ("qwen30b", cache / "moss_model",         cache / "moss_experts"),
            ("qwen9b",  cache / "moss_qwen9b_model",  None),   # dense, no offload
        ]
        hw = current_hardware()
        choice, plans = select_best_model(candidates, hw, requested_cap=args.cap)
        if choice is None:
            if not plans:
                print("[bayou] ERROR: no model found under ~/.cache. "
                      "Run with --model <path>.", file=sys.stderr)
                return 1
            print(f"[bayou] no installed model fits this Mac "
                  f"({hw.available_gb:.1f} GB free of {hw.total_gb:.0f} GB):",
                  file=sys.stderr)
            for name, plan in plans:
                tag = "transient" if plan.transient else "too big"
                print(f"    · {name}: {tag} — {plan.reason}", file=sys.stderr)
            transient = any(p.transient for _, p in plans)
            if not args.force_unsafe:
                print("[bayou] free up memory (`sudo purge`, close apps, kill stray "
                      "bayou) and retry"
                      + ("" if transient else ", or install a smaller model")
                      + ", or pass --force-unsafe.", file=sys.stderr)
                return 1
            # --force-unsafe: fall back to the SMALLEST installed candidate.
            name, md, ed = next((c for c in reversed(candidates)
                                 if Path(c[1]).exists()), candidates[-1])
            args.model = str(md)
            print(f"[bayou] --force-unsafe: trying smallest installed model "
                  f"({name}) anyway.", file=sys.stderr)
        else:
            args.model = str(choice.model_dir)
            if choice.experts_dir is not None:
                args.experts = str(choice.experts_dir)
            _auto_offload = choice.offload
            print(f"[bayou] auto-selected model: {choice.name} "
                  f"({choice.plan.decision}"
                  + (f" cap={choice.cap}" if choice.offload else "")
                  + f", ~{choice.plan.usable_gb:.1f} GB usable)", flush=True)
    if args.experts is None:
        # Pair experts dir to model dir using the conventional naming.
        model_path = Path(args.model)
        if model_path.name == "moss_qwen35b_model":
            args.experts = str(Path.home() / ".cache/moss_qwen35b_experts")
        elif model_path.name == "moss_model":
            args.experts = str(Path.home() / ".cache/moss_experts")
        else:
            # Best-guess: <model_dir>_experts
            args.experts = str(model_path.parent / f"{model_path.name}_experts")

    # Auto-detect offload mode: if the user didn't pass --offload/--no-offload
    # explicitly AND ~/.cache/moss_experts has per-expert layer files, default
    # to offload mode. That frees ~14 GB of MLX memory for everything else
    # (multitasking, V3 download, etc.) at the cost of ~3x slower decode.
    offload = args.offload
    if offload is None and _auto_offload is not None:
        # Hardware-aware select already decided vanilla vs offload for what fits.
        offload = _auto_offload
    elif offload is None:
        experts_dir = Path(args.experts)
        if experts_dir.exists() and any(experts_dir.glob("layer_*.safetensors")):
            offload = True
            print(
                f"[bayou] auto-enabling offload (cap={args.cap}); pass --no-offload to use vanilla.",
                flush=True,
            )
        else:
            offload = False

    # Spec dec is opt-in via --draft-model (local) or --draft-url (remote).
    # Auto-enabling local caused Metal command-buffer timeouts under combined
    # memory pressure (target + draft + tool results all in one forward).
    if args.draft_model and args.draft_url:
        print("[bayou] ERROR: --draft-model and --draft-url are mutually exclusive.",
              file=sys.stderr)
        return 1
    draft_model_dir = args.draft_model
    draft_url = args.draft_url
    if draft_url == "auto":
        from bayou.spec_dec.discover import discover_remote_draft_url
        found = discover_remote_draft_url()
        if found is None:
            print(
                "[bayou] --draft-url auto: no BayouDraft server found on any "
                "link-local interface. Is the iPhone plugged in + the app "
                "running? Falling back to no spec-dec.",
                file=sys.stderr,
            )
            draft_url = None
        else:
            draft_url = found

    # Tell MossBackend whether the user picked --cap explicitly. If not,
    # the backend's pre-flight will auto-tune downward when memory's tight.
    cap_explicit = any(a.startswith("--cap") for a in sys.argv[1:])
    backend_kwargs = dict(
        model_dir=args.model,
        offload=offload,
        experts_dir=args.experts,
        cap=args.cap,
        cap_explicit=cap_explicit,
        force_unsafe=args.force_unsafe,
        kill_orphans=args.kill_orphans,
        lite_construct=args.lite_construct,
        draft_model_dir=draft_model_dir,
        draft_url=draft_url,
        num_draft_tokens=args.num_draft_tokens,
        predictors_dir=args.predictors,
        predict_top_n=args.predict_top_n,
    )
    # Isolated (model in a subprocess worker) is the DEFAULT: when bayou exits
    # the worker dies and the kernel reclaims ALL its memory, including the
    # Metal wired pages that in-process mode can't free until the whole
    # process exits. Opt out with --in-process.
    isolated = not args.in_process
    if isolated:
        from bayou.model.subprocess_backend import SubprocessBackend
        print("[bayou] model runs in an isolated subprocess worker "
              "(--in-process to disable)", file=sys.stderr)
        backend = SubprocessBackend(**backend_kwargs)
    else:
        print("[bayou] WARNING: --in-process — Metal wired memory won't be "
              "reclaimed until bayou exits and accumulates across /model swaps.",
              file=sys.stderr)
        backend = MossBackend(**backend_kwargs)
    tools = default_registry()

    # MCP servers (opt-in via ~/.bayou/mcp.json). Connect at startup, expose
    # each remote tool as `mcp__<server>__<tool>` in the bayou registry.
    mcp_configs = load_mcp_config()
    mcp_registry = MCPRegistry()
    if mcp_configs:
        print(f"[bayou] starting {len(mcp_configs)} MCP server(s) ...", flush=True)
        mcp_registry.start_all(mcp_configs)
        n = register_mcp_tools(tools, mcp_registry)
        print(f"[bayou] connected {len(mcp_registry.servers)} server(s), exposed {n} MCP tools", flush=True)

    opts = AppOptions(
        max_tokens_per_turn=args.max_tokens,
        auto_approve=args.auto_approve,
        system_prompt=args.system,
    )
    app = App(backend, tools, opts)
    app.mcp = mcp_registry  # so /mcp can find it
    # Record how the backend was constructed so /model can swap by tearing
    # down the old backend and building a NEW one of the same kind (isolated
    # → fresh subprocess worker; vanilla → in-process). Without this the swap
    # path always loaded in-process and never killed the old worker, leaking
    # a full model per swap.
    app.backend_kwargs = dict(backend_kwargs)
    app.backend_isolated = isolated

    # Cleanup callable shared by finally / signal handlers / atexit so we
    # only define the order once. Idempotent — calling twice is harmless.
    cleaned = {"done": False}
    def _cleanup():
        if cleaned["done"]:
            return
        cleaned["done"] = True
        try:
            mcp_registry.stop_all()
        except Exception:
            pass
        try:
            backend.close()
        except Exception:
            pass

    # Signal handlers: SIGINT is already caught as KeyboardInterrupt, but
    # SIGTERM (kill <pid>) and SIGHUP (terminal closed) bypass that and
    # skip the `finally` block — leaving ~5-10 GB of mmap'd model pages
    # on macOS's inactive list. Install handlers that run _cleanup() and
    # exit cleanly.
    import atexit
    import signal
    atexit.register(_cleanup)
    def _on_signal(signum, _frame):
        try:
            name = signal.Signals(signum).name
        except ValueError:
            name = str(signum)
        print(f"\n[bayou] received {name}, shutting down ...", file=sys.stderr)
        _cleanup()
        sys.exit(128 + signum)
    for sig in (signal.SIGTERM, signal.SIGHUP):
        try:
            signal.signal(sig, _on_signal)
        except (OSError, ValueError):
            # SIGHUP unsupported on some platforms (Windows); skip.
            pass

    try:
        return app.run()
    except KeyboardInterrupt:
        print("\n[exit]")
        return 130
    finally:
        _cleanup()


if __name__ == "__main__":
    sys.exit(main())
