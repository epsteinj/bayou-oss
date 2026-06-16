# bayou

A local agent harness with **speculative decoding** for Apple Silicon, built on
[MLX](https://github.com/ml-explore/mlx). bayou runs a tool-using agent loop
against a local MLX model and can accelerate generation by verifying draft
tokens proposed by a smaller draft model — either a local one or a remote draft
server (e.g. a phone on your LAN) over HTTP.

> Ships the agent harness + speculative-decode engine + memory-safe model
> loading. Capture, ambient, and on-device knowledge subsystems are **not**
> part of this release.

## Features

- **Speculative decoding** — local or remote (HTTP) draft model, with a target
  model verifying drafts in a single forward pass (`bayou/spec_dec/`).
- **Tool-using agent loop** — bash, file read/write/edit, grep/glob, web fetch,
  subagents, MCP client, slash commands, plan mode, approval gates.
- **Memory-safe loading across hardware** — a hardware-adaptive load planner
  refuses-before-load on machines too small, clamps the expert-offload cap to
  what fits (8 GB Air → 128 GB Studio), distinguishes "free up RAM and retry"
  from "this Mac is too small," and degrades-and-retries on mid-run OOM. Runs
  the model in an isolated subprocess by default so Metal wired memory is
  reclaimed cleanly between model swaps.
- **Disk-backed MoE expert offload** — vendored from the `moss` runtime
  (`bayou/vendor/moss/`); keeps only K experts resident in MLX RAM and mmaps
  the rest, so large MoE models run on modest machines.
- **Predictive expert prefetch** — a per-layer linear probe predicts the next
  block's experts from the current hidden state and warms them before that
  block runs, turning cache misses into hits. On by default whenever trained
  probes are present; falls back to pure LRU otherwise.

## Requirements

- Apple Silicon Mac (M-series), macOS 14+
- Python 3.11+
- An MLX-format model on disk (see **Models** below)

## Install

```bash
git clone https://github.com/your-org/bayou
cd bayou
python -m venv .venv && source .venv/bin/activate
pip install -e .
```

## Models

**No model weights are shipped** — they are GBs each and carry the upstream
model license (e.g. Qwen/DeepSeek). You provide them locally. bayou auto-detects
models under `~/.cache/`:

| Name      | model dir                       | experts dir (offload)              |
|-----------|---------------------------------|------------------------------------|
| qwen35b   | `~/.cache/moss_qwen35b_model`   | `~/.cache/moss_qwen35b_experts`    |
| qwen30b   | `~/.cache/moss_model`           | `~/.cache/moss_experts`            |
| qwen9b    | `~/.cache/moss_qwen9b_model`    | — (dense, no offload)              |

You can always point at any dir explicitly with `--model` / `--experts` /
`--draft-model`.

**Quantization is done by standard MLX tooling, not by bayou.** `mlx_lm.convert -q`
produces the affine-quantized weights (uint32-packed `weight` + `scales` +
`biases`). What the vendored `moss` runtime adds is **quantized MoE inference
with disk-backed expert offload**: an LRU cache keeps K experts resident in MLX
RAM while the rest are mmap'd from disk and run through a quantized
`gather_qmm` kernel (`bayou/vendor/moss/`). That is how a large MoE runs on a
modest Mac — see "Offload mode" below.

### Vanilla mode (any MLX model)

Any standard MLX model directory works. Quantize a Hugging Face model with the
public MLX tooling:

```bash
python -m mlx_lm.convert --hf-path Qwen/Qwen3-8B -q --mlx-path ~/.cache/moss_qwen9b_model
```

Then `bayou --no-offload` runs it directly.

### Offload mode (large MoE on modest RAM)

Offload reads the routed experts from per-layer `layer_NN.safetensors` files
that the vendored `ExpertStore` mmaps. The full pipeline is **quantize → reshape
into the per-expert layout**:

```bash
# 1. fetch the checkpoint
python scripts/download_v3.py

# 2. quantize (standard MLX) — produces the stacked quantized model
python -m mlx_lm.convert --hf-path <model> -q --mlx-path ~/.cache/moss_model

# 3. unstack experts into the offload layout the runtime reads
python scripts/convert_to_per_expert.py --model ~/.cache/moss_model --out ~/.cache/moss_experts
```

For very large MoE models (e.g. DeepSeek-V3 / Kimi K2, hundreds of GB) that
cannot be loaded whole, use the streaming converter instead of step 3 — it
processes one source shard at a time and emits both the per-expert files and a
"stripped" shell model (non-expert tensors only) that `mlx_lm.load()` reads:

```bash
python scripts/streaming_convert_v3.py --model ~/.cache/moss_v3_model \
    --experts ~/.cache/moss_v3_experts --stripped ~/.cache/moss_v3_stripped --delete-source
```

(Conversion additionally needs `huggingface_hub`; it is not a runtime dependency
of bayou.) Offload turns on automatically when the experts dir has per-expert
files, or pass `--offload`. The LRU cap is `--cap` (default 8).

### Predictive expert prefetch (on by default)

In offload mode, a cache miss means reading an expert from disk mid-forward. To
hide that latency, bayou can run a small **linear probe** per MoE block that
predicts the *next* block's experts from the current hidden state and warms them
into the cache before that block executes (`bayou/vendor/moss/cached_switchglu.py`,
`offload.py`).

This is **on by default whenever trained probes are present**, and otherwise
silently falls back to pure LRU — so it never blocks a run. bayou auto-detects
the probe dir as the `_predictors` sibling of the experts dir:

```
~/.cache/moss_qwen35b_experts      ->  ~/.cache/moss_qwen35b_predictors
```

Override with `--predictors /path/to/probes` and tune how many experts are
warmed per layer with `--predict-top-n` (default 16). On startup bayou prints
whether prefetch is `ON` (with the probe dir) or `OFF` (pure LRU).

#### Training probes

Probes are tiny (`Linear(hidden_dim, num_experts)` per layer) and train in
minutes on captured routing traces:

```bash
# 1. capture (hidden_state, chosen-experts) pairs by running the model on prompts
python scripts/collect_training_data.py --model ~/.cache/moss_model --out data/training

# 2. train one probe per layer -> probe_LNN_to_LMM.npz in the predictors dir
python scripts/train_predictor.py --data data/training \
    --out ~/.cache/moss_qwen35b_predictors --lookahead 1
```

Probe files are named `probe_L<src>_to_L<dst>.npz` (e.g. `probe_L00_to_L01.npz`)
holding the probe `weight` + `bias`; the offload runtime loads each and wires it
to the matching block. Drop them in the auto-detected dir and prefetch turns on
the next launch.

## Usage

```bash
bayou                       # auto-select the largest model that fits this Mac
bayou --model ~/.cache/my_mlx_model
bayou --no-offload          # vanilla load, no expert offload
bayou --in-process          # disable the isolated worker (not recommended)
```

### Speculative decoding

```bash
# Local draft model
bayou --draft-model ~/.cache/moss_draft_model

# Remote draft server (e.g. a phone running the companion on your LAN)
bayou --draft-url http://192.168.1.42:8717
```

See `scripts/bench_remote_spec_dec.py` for a remote spec-dec benchmark and
`scripts/fake_iphone_bench.py` to simulate a remote draft server locally.

## Companion app (iOS draft server)

The Mac side can consume draft tokens from a phone over HTTP. The iOS draft
server **core** (an MLX model + HTTP/Bonjour server) is open and lives in the
companion repo; see [`COMPANION_IOS.md`](COMPANION_IOS.md) for its status and
the minimal-shell plan.

## Tests

```bash
python -m evals.run --checks    # hardware-safety matrix + structural invariants
```

## Repository layout

```
bayou/              agent harness + spec-dec engine
  app.py            main REPL/agent loop
  cli.py            entrypoint, hardware-aware model auto-select
  spec_dec/         speculative decoding: remote draft client + verify loop
  model/            Backend protocol, MossBackend, subprocess isolation
  runtime_safety.py hardware-adaptive load planner (refuse/clamp/degrade)
  tools/ commands/ agents/ mcp/ skills/ hooks/ ui/   agent surface
  vendor/moss/      vendored MoE offload runtime + prefetch-probe training (see its __init__)
evals/              hardware matrix + invariant checks
scripts/            model converters, probe training, spec-dec benchmarks
```

## License

MIT — see [LICENSE](LICENSE). Vendored `moss` modules under `bayou/vendor/moss/`
are included under the same MIT license. Model weights you supply remain under
their own upstream licenses.
