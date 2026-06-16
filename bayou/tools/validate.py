"""Lightweight JSON-schema-ish validation for tool-call arguments.

Why this exists: a local model emits tool-call arguments far less reliably
than a frontier model — missing required fields, wrong types (a string where
a bool is wanted), or a bare value instead of an object. Passing those
straight to `tool.run` yields either a Python stack trace ("TOOL CRASH:
TypeError …") the model can't act on, or — worse for a destructive tool — a
wrong-but-runnable call. Validating first lets us hand the model a precise,
correctable message instead.

We intentionally do NOT pull in `jsonschema` (heavy dep, and tool schemas
here only use the simple object/properties/required/type subset). This
checks exactly that subset: required keys present, and basic JSON-type
agreement for keys that declare a `type`. Unknown keys are allowed (lenient)
since extra context rarely hurts and small models sometimes add stray fields.
"""

from __future__ import annotations

from typing import Any

# JSON-schema primitive type → acceptable Python types. `integer`/`number`
# explicitly exclude bool (which is an int subclass in Python) so a stray
# `true` doesn't satisfy an integer field.
_TYPE_OK = {
    "string": lambda v: isinstance(v, str),
    "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
    "boolean": lambda v: isinstance(v, bool),
    "array": lambda v: isinstance(v, list),
    "object": lambda v: isinstance(v, dict),
    "null": lambda v: v is None,
}


def validate_arguments(parameters: dict[str, Any], args: Any) -> tuple[bool, str | None]:
    """Validate `args` against a tool's `parameters` schema.

    Returns (ok, reason). When ok is False, `reason` is a single actionable
    sentence naming the problem and the expected shape — written to be fed
    back to the model verbatim so it can re-issue a corrected call.
    """
    if not isinstance(parameters, dict):
        return True, None  # no/odd schema → nothing to check

    if not isinstance(args, dict):
        return False, (
            f"arguments must be a JSON object, got "
            f"{type(args).__name__}"
        )

    props: dict[str, Any] = parameters.get("properties") or {}
    required: list[str] = parameters.get("required") or []

    # 1. Required keys present (and not None).
    missing = [k for k in required if k not in args or args[k] is None]
    if missing:
        expected = _summarize_params(props, required)
        plural = "s" if len(missing) > 1 else ""
        return False, (
            f"missing required parameter{plural} {', '.join(repr(m) for m in missing)}. "
            f"Expected: {expected}"
        )

    # 2. Type agreement for keys that declare a type.
    for key, val in args.items():
        spec = props.get(key)
        if not isinstance(spec, dict):
            continue  # unknown/extra key — allowed
        want = spec.get("type")
        if not want:
            continue
        # `type` may be a list (e.g. ["string", "null"]); accept any match.
        wants = want if isinstance(want, list) else [want]
        checks = [_TYPE_OK[w] for w in wants if w in _TYPE_OK]
        if checks and not any(chk(val) for chk in checks):
            return False, (
                f"parameter {key!r} must be {' or '.join(wants)}, got "
                f"{type(val).__name__} ({val!r:.40}). Re-call with the correct type."
            )

    return True, None


def _summarize_params(props: dict[str, Any], required: list[str]) -> str:
    """One-line '{name: type (required), ...}' summary for the error message
    so the model sees the full expected shape, not just the missing key."""
    parts = []
    for name, spec in props.items():
        t = (spec or {}).get("type", "any") if isinstance(spec, dict) else "any"
        req = " (required)" if name in required else ""
        parts.append(f"{name}: {t}{req}")
    return "{" + ", ".join(parts) + "}"
