"""Speculative decoding over the network.

Phase 1: validate the architecture with two Python processes on the same
Mac (target = current bayou model, draft = a separate process running
e.g. Qwen3-1.7B). Phase 2: rewrite the draft server in Swift + MLX-Swift
and run it on an iPhone over USB-C; same HTTP protocol, no bayou
changes.

Why this matters: keeps the draft model OUT of the Mac's MLX memory
pressure (which is the main reason in-process spec-dec was a memory tax
on a 24 GB Mac). The iPhone has its own ~10 GB usable RAM and a fast
Apple Silicon GPU — well-suited for a 1-2B draft model running while
the Mac handles the 30B+ target.
"""

from bayou.spec_dec.client import RemoteDraftClient
from bayou.spec_dec.loop import speculative_decode

__all__ = ["RemoteDraftClient", "speculative_decode"]
