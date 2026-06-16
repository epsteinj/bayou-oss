"""Model backends.

`Backend`/`StreamEvent` are pure-Python protocol types (no mlx). `MossBackend`
pulls in mlx_lm, so it's imported LAZILY on attribute access — importing
`bayou.model` (or `from bayou.model import StreamEvent`) must not require mlx.
This keeps the harness, the eval suite, and tooling importable on machines
without mlx installed; only actually constructing MossBackend needs it.
"""

from bayou.model.backend import Backend, StreamEvent

__all__ = ["Backend", "StreamEvent", "MossBackend"]


def __getattr__(name: str):  # PEP 562 lazy attribute import
    if name == "MossBackend":
        from bayou.model.moss_backend import MossBackend
        return MossBackend
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
