"""Allowed-character sets and logit masking."""

from __future__ import annotations

import math
from functools import lru_cache

from prosody import (
    PING,
    ZE,
    chars_in_group,
    load_pingshuiyun,
    top_groups,
)

from .state import DecodeError, DecodeState


def _tone_matches(actual: str | None, required: str) -> bool:
    return actual is not None and required in actual


@lru_cache(maxsize=1)
def _recorded_chars() -> frozenset[str]:
    return frozenset(load_pingshuiyun())


@lru_cache(maxsize=2)
def _tone_chars(required: str) -> frozenset[str]:
    return frozenset(
        ch for ch, tone in load_pingshuiyun().items()
        if _tone_matches(tone, required)
    )


@lru_cache(maxsize=1)
def _default_rhyme_chars() -> frozenset[str]:
    """Rhyme characters from the corpus-frequency top ten level-tone groups."""
    allowed: set[str] = set()
    for group in top_groups(10):
        allowed.update(chars_in_group(group))
    return frozenset(ch for ch in allowed if _tone_matches(load_pingshuiyun().get(ch), PING))


def _is_rhyme_foot(state: DecodeState, position: int) -> bool:
    return (
        state.line_idx in state.template.rhyme_lines
        and position == len(state.current_pattern) - 1
    )


def allowed_chars(state: DecodeState, position: int | None = None) -> set[str]:
    """Return all characters allowed at the current or requested position.

    ``"PZ"`` characters are accepted at both level-tone and oblique-tone
    positions because the prosody checker accepts them in both readings.
    """
    if state.done:
        raise DecodeError("cannot compute allowed characters after decoding finished")

    pos = state.char_idx if position is None else position
    pattern = state.current_pattern
    if not 0 <= pos < len(pattern):
        raise DecodeError(f"position {pos} is outside a {len(pattern)}-character line")

    # "一三五不论" is represented here, never by rewriting the strict template.
    if not state.strict and pos % 2 == 0 and pos < len(pattern) - 1:
        return set(_recorded_chars())

    if _is_rhyme_foot(state, pos):
        if state.rhyme_group is None:
            return set(_default_rhyme_chars())
        group_chars = chars_in_group(state.rhyme_group)
        return set(
            ch for ch in group_chars
            if _tone_matches(load_pingshuiyun().get(ch), PING)
        )

    required = pattern[pos]
    if required not in {PING, ZE}:
        raise DecodeError(f"unsupported template symbol {required!r}")
    return set(_tone_chars(required))


def _last_vector(logits):
    """Convert a scalar/list/tensor-like batch into a one-dimensional list."""
    if hasattr(logits, "detach"):
        logits = logits.detach().cpu().tolist()
    elif hasattr(logits, "tolist") and not isinstance(logits, (list, tuple)):
        logits = logits.tolist()

    if not isinstance(logits, (list, tuple)):
        raise TypeError("model logits must be a sequence or tensor-like object")

    values = list(logits)
    while values and isinstance(values[0], (list, tuple)):
        values = list(values[0])
    if not values:
        raise ValueError("model returned an empty logits vector")
    return [float(value) for value in values]


def _allowed_ids(allowed: set[str], tokenizer) -> dict[int, str]:
    ids: dict[int, str] = {}
    for ch in allowed:
        try:
            token_id = tokenizer.id_of(ch)
        except (KeyError, ValueError, TypeError):
            continue
        if not isinstance(token_id, int) or token_id < 0:
            continue
        try:
            actual = tokenizer.char_of(token_id)
        except (IndexError, KeyError, TypeError):
            continue
        # A's CharTokenizer maps unknown characters to <unk>. Do not let an
        # out-of-vocabulary allowed character smuggle the <unk> token into the
        # mask: that would produce a multi-character "next token".
        if actual == ch:
            ids[token_id] = ch
    return ids


def mask_logits(logits, allowed: set[str], tokenizer) -> list[float]:
    """Set every disallowed logit to ``-inf`` and return a 1-D list."""
    values = _last_vector(logits)
    ids = _allowed_ids(allowed, tokenizer)
    if not ids:
        raise DecodeError("the allowed character set has no tokenizer tokens")

    masked = [-math.inf] * len(values)
    for token_id in ids:
        if token_id >= len(values):
            raise DecodeError(
                f"tokenizer id {token_id} is outside vocab size {len(values)}"
            )
        masked[token_id] = values[token_id]
    return masked


def softmax(logits: list[float]) -> list[float]:
    """Numerically stable softmax for a one-dimensional list of logits."""
    finite = [value for value in logits if math.isfinite(value)]
    if not finite:
        raise DecodeError("all logits are non-finite")
    maximum = max(finite)
    exponents = [
        math.exp(value - maximum) if math.isfinite(value) else 0.0
        for value in logits
    ]
    total = sum(exponents)
    if total <= 0:
        raise DecodeError("softmax normalization failed")
    return [value / total for value in exponents]


def masked_probability(logits, allowed: set[str], tokenizer) -> float:
    """Return the raw model probability mass removed by the mask."""
    values = _last_vector(logits)
    ids = _allowed_ids(allowed, tokenizer)
    if not ids:
        raise DecodeError("the allowed character set has no tokenizer tokens")

    probabilities = softmax(values)
    allowed_mass = sum(probabilities[token_id] for token_id in ids if token_id < len(probabilities))
    return min(1.0, max(0.0, 1.0 - allowed_mass))


def log_softmax(logits: list[float]) -> list[float]:
    probabilities = softmax(logits)
    return [math.log(probability) if probability > 0 else -math.inf for probability in probabilities]
