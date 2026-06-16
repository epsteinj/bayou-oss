"""Bayou eval harness.

Drives the REAL App loop (bayou.app.App) end-to-end so changes to the
harness — tool-arg validation, parser-error handling, compaction, prompt
structure — can be measured instead of eyeballed.

Two backend modes:
  - scripted (default): a deterministic ScriptedBackend replays canned
    StreamEvents, so harness BEHAVIOR (does validation catch bad args? does
    the loop recover? is a destructive tool blocked in plan mode?) can be
    tested anywhere, with no model and no mlx.
  - real (--real): the actual MossBackend/SubprocessBackend, for measuring
    the LOCAL MODEL's tool-use quality. Run on the Mac with the model present.

Run:  python -m evals.run            # scripted suite
      python -m evals.run --real     # real-model suite (on the Mac)
      python -m evals.run --ab       # scripted, validation OFF then ON
"""
