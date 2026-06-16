"""Vanilla MLX inference + benchmark harness."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

import mlx.core as mx
from mlx_lm import load, stream_generate

# Default model identifier. If a local copy exists at MOSS_LOCAL_MODEL_DIR,
# we prefer that to avoid re-downloading.
HF_MODEL_ID = "mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit"
_LOCAL_MODEL_DIR = Path(os.environ.get("MOSS_LOCAL_MODEL_DIR", str(Path.home() / ".cache/moss_model")))


def default_model_path() -> str:
    """Prefer the local cache if it has the required files; otherwise the HF id."""
    if _LOCAL_MODEL_DIR.is_dir() and (_LOCAL_MODEL_DIR / "config.json").exists():
        # Heuristic: if at least 4 safetensors shards are present, treat as local
        n_shards = len(list(_LOCAL_MODEL_DIR.glob("*.safetensors")))
        if n_shards >= 1:
            return str(_LOCAL_MODEL_DIR)
    return HF_MODEL_ID


DEFAULT_MODEL = default_model_path()


@dataclass
class BenchResult:
    prompt: str
    prompt_tokens: int
    generated_tokens: int
    prompt_tps: float
    generation_tps: float
    peak_memory_gb: float
    finish_reason: Optional[str]
    text: str


def load_model(model_id: str = DEFAULT_MODEL):
    """Load a model + tokenizer from a Hugging Face id."""
    return load(model_id)


def run_one(
    model,
    tokenizer,
    prompt: str,
    max_tokens: int = 64,
    on_token=None,
) -> BenchResult:
    """Stream-generate a response and return aggregated metrics."""
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )

    out_text = []
    last: Optional[object] = None
    for resp in stream_generate(model, tokenizer, text, max_tokens=max_tokens):
        out_text.append(resp.text)
        last = resp
        if on_token is not None:
            on_token(resp)

    assert last is not None, "stream_generate returned nothing"
    return BenchResult(
        prompt=prompt[:120],
        prompt_tokens=last.prompt_tokens,
        generated_tokens=last.generation_tokens,
        prompt_tps=last.prompt_tps,
        generation_tps=last.generation_tps,
        peak_memory_gb=last.peak_memory,
        finish_reason=last.finish_reason,
        text="".join(out_text),
    )


def run_suite(
    model,
    tokenizer,
    prompts: Iterable[str],
    max_tokens: int = 64,
    on_token=None,
) -> list[BenchResult]:
    results = []
    for p in prompts:
        results.append(run_one(model, tokenizer, p, max_tokens=max_tokens, on_token=on_token))
    return results


def format_result(r: BenchResult) -> str:
    return (
        f"prompt={r.prompt_tokens}t  gen={r.generated_tokens}t  "
        f"prefill={r.prompt_tps:6.1f} t/s  decode={r.generation_tps:6.2f} t/s  "
        f"peak_mem={r.peak_memory_gb:5.2f}GB"
    )
