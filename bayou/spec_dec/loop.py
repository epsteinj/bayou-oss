"""Speculative-decoding loop with a remote draft.

Generates tokens by:
  1. Asking the remote draft for K candidate tokens.
  2. Running the target model on those K tokens in ONE forward pass to
     verify (each position produces a target prediction).
  3. Accepting drafted tokens up to the first divergence; appending the
     target's choice at the divergence position as a "bonus" token.
  4. Telling the remote draft to rewind its cache by (K - accepted).
  5. Repeat until end-of-turn or max_tokens.

Standard spec-dec arithmetic: in the best case (all drafted tokens
accepted), each iteration costs one target forward but yields K+1
tokens. With accept-rate p and K drafts, expected tokens per iteration
≈ (1 - p^(K+1)) / (1 - p) for greedy matching.

This implementation is greedy (argmax). For sampling variants you'd
need rejection-sampling tweaks — out of scope for the prosumer
local-decode use case.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Iterator

import mlx.core as mx

from bayou.spec_dec.client import RemoteDraftClient


@dataclass
class SpecDecStep:
    """Per-iteration breakdown for telemetry."""
    drafted: list[int]
    target_predictions: list[int]
    accepted: int       # number of drafted tokens accepted
    bonus_token: int    # target's choice at the divergence position
    draft_ms: float
    verify_ms: float
    rewind_ms: float


@dataclass
class SpecDecStats:
    total_steps: int = 0
    total_drafted: int = 0
    total_accepted: int = 0  # drafted tokens accepted (not including bonuses)
    total_emitted: int = 0   # accepted + bonus tokens emitted
    sum_draft_ms: float = 0.0
    sum_verify_ms: float = 0.0
    sum_rewind_ms: float = 0.0

    @property
    def accept_rate(self) -> float:
        return self.total_accepted / self.total_drafted if self.total_drafted else 0.0


def _target_logits_for_tokens(
    target_model,
    target_cache,
    tokens: list[int],
) -> mx.array:
    """Run the target model on a batch of tokens, return logits of shape
    (1, T, vocab). The target cache is updated to include all T tokens."""
    x = mx.array([tokens], dtype=mx.uint32)
    logits = target_model(x, cache=target_cache)
    mx.eval(logits, [c.state for c in target_cache])
    return logits  # shape (1, T, vocab)


def speculative_decode(
    target_model,
    target_cache,
    draft: RemoteDraftClient,
    prompt_tokens: list[int],
    *,
    max_tokens: int,
    num_draft_tokens: int = 4,
    stop_token_ids: set[int] | None = None,
    on_token=None,
    stats_out: "SpecDecStats | None" = None,
) -> Iterator[tuple[int, SpecDecStep]]:
    """Drive a speculative decoding loop.

    Yields (token_id, step_telemetry) tuples — token_id at a time so the
    caller can stream them through the parser. step_telemetry repeats
    for each token emitted in the same step (caller may dedupe).

    The caller is responsible for:
      - calling draft.reset() and draft.prefill(prompt_tokens) BEFORE
        invoking this function (so the draft is at the same offset as
        the target).
      - having target_cache populated with the prompt's prefix.
    """
    stop_token_ids = stop_token_ids or set()
    # If the caller passes stats_out, populate it in place so it can read the
    # acceptance rate / timings after the generator is exhausted (a for-loop
    # discards the generator's return value, so this is how stats escape).
    stats = stats_out if stats_out is not None else SpecDecStats()
    K = max(1, int(num_draft_tokens))

    # Last token the target emitted (or the last prompt token if none yet).
    # The draft needs this as the seed for its next round.
    last_target_token = prompt_tokens[-1] if prompt_tokens else 0
    emitted = 0

    while emitted < max_tokens:
        # ---------- 1. draft phase ----------
        t = time.perf_counter()
        drafted, draft_off = draft.draft(prev_token=last_target_token, n=K)
        draft_ms = (time.perf_counter() - t) * 1000

        if not drafted:
            # Draft refused — bail out cleanly.
            return

        # ---------- 2. verify phase ----------
        # Build the verification batch: [last_target_token, *drafted[:K-1]]
        # so each position predicts the NEXT token. The target's
        # prediction at position i should equal drafted[i] for acceptance.
        verify_inputs = [last_target_token] + drafted[:-1]
        t = time.perf_counter()
        logits = _target_logits_for_tokens(target_model, target_cache, verify_inputs)
        # logits shape: (1, len(verify_inputs), vocab)
        target_predictions = mx.argmax(logits[0], axis=-1).tolist()
        verify_ms = (time.perf_counter() - t) * 1000

        # ---------- 3. acceptance ----------
        accepted = 0
        for i in range(len(drafted)):
            if target_predictions[i] == drafted[i]:
                accepted += 1
            else:
                break

        # Bonus token: target's prediction at the position where we
        # diverged (or the position right after the last accepted draft).
        # Target now needs to "consume" the bonus token too, which means
        # one more forward step on (last_accepted_drafted, bonus_predictor).
        # Simplest: include the bonus by running ONE more target forward
        # with the last accepted drafted token (or last_target_token if
        # accepted=0). But we already have that prediction in logits!
        # target_predictions[accepted] is the bonus.
        if accepted < len(target_predictions):
            bonus_token = int(target_predictions[accepted])
        else:
            # All K drafted accepted — target hasn't predicted what comes
            # after yet. We need one more forward to get the K+1-th token.
            t2 = time.perf_counter()
            extra_logits = _target_logits_for_tokens(
                target_model, target_cache, [drafted[-1]]
            )
            verify_ms += (time.perf_counter() - t2) * 1000
            bonus_token = int(mx.argmax(extra_logits[0, -1], axis=-1).item())

        # ---------- 4. rewind draft ----------
        # The draft's cache currently has K drafted tokens appended. We
        # need to trim back to the position right after the accepted
        # prefix, then append the bonus. Net trim: K - (accepted + 1).
        # If accepted < K: rewind K - accepted on draft, then we need to
        #   inform the draft that the next prev_token is bonus_token (which
        #   it'll see on the next /draft call as prev_token).
        # If accepted == K: rewind K - K = 0; bonus is also a new token
        #   from the draft's perspective, also handled as prev_token next call.
        t = time.perf_counter()
        rewind_n = K - accepted
        if rewind_n > 0:
            draft.rewind(rewind_n)
        rewind_ms = (time.perf_counter() - t) * 1000

        # ---------- 5. emit accepted + bonus ----------
        # Trim the target cache: it processed `len(verify_inputs)` tokens
        # but we only "accepted" `accepted` of them as real tokens. The
        # bonus_token was the target's prediction at position `accepted`
        # but the target hasn't actually consumed it as input yet — and
        # we will on the next iteration's verify step. So we trim the
        # target cache back to: original_offset + accepted (we keep the
        # tokens that are confirmed valid). Then the next iteration's
        # verify will feed [bonus_token, ...new_drafts] and consume them.
        target_rewind = len(verify_inputs) - accepted
        if target_rewind > 0:
            from mlx_lm.models.cache import trim_prompt_cache
            trim_prompt_cache(target_cache, target_rewind)

        # Now emit: first the accepted drafted tokens, then the bonus.
        step = SpecDecStep(
            drafted=drafted,
            target_predictions=target_predictions,
            accepted=accepted,
            bonus_token=bonus_token,
            draft_ms=draft_ms,
            verify_ms=verify_ms,
            rewind_ms=rewind_ms,
        )
        stats.total_steps += 1
        stats.total_drafted += len(drafted)
        stats.total_accepted += accepted
        stats.sum_draft_ms += draft_ms
        stats.sum_verify_ms += verify_ms
        stats.sum_rewind_ms += rewind_ms

        for tok in (drafted[:accepted] + [bonus_token]):
            emitted += 1
            stats.total_emitted += 1
            yield tok, step
            if on_token is not None:
                on_token(tok)
            if tok in stop_token_ids:
                return
            if emitted >= max_tokens:
                return
        last_target_token = bonus_token

    # End of loop.
