"""Download mlx-community/DeepSeek-V3-4bit to ~/.cache/moss_v3_model.

Uses HF Xet + hf_transfer for parallel downloads. Resumable: if interrupted,
re-run and it'll pick up where it left off via huggingface_hub's local cache.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

# Enable fast transfer.
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")

from huggingface_hub import snapshot_download  # noqa: E402


REPO = "mlx-community/DeepSeek-V3-4bit"
DEST = Path.home() / ".cache" / "moss_v3_model"


def main() -> int:
    DEST.mkdir(parents=True, exist_ok=True)
    print(f"downloading {REPO} -> {DEST}")
    t0 = time.perf_counter()
    snapshot_download(
        repo_id=REPO,
        local_dir=str(DEST),
        # Skip the original FP weights — we only need MLX format.
        allow_patterns=[
            "*.safetensors",
            "*.json",
            "*.txt",
            "*.model",
            "tokenizer*",
        ],
        max_workers=8,
    )
    elapsed = time.perf_counter() - t0
    total = sum(p.stat().st_size for p in DEST.rglob("*") if p.is_file())
    print(f"\ndone in {elapsed/60:.1f} min, total {total/1e9:.1f} GB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
