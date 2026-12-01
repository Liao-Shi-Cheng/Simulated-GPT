"""Main constrained-generation loop.

W1 uses a dependency-free random model so the full decoding path can be tested
before A's Transformer and checkpoint are available.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from dataclasses import dataclass
from typing import Protocol

from prosody import Template, all_templates, build_template, check, check_line, load_pingshuiyun

from .mask import allowed_chars, mask_logits, masked_probability, softmax
from .state import DecodeError, DecodeState, advance


class LogitsModel(Protocol):
    def logits_at(self, idx) -> object:
        """Return the next-token logits, shaped ``(vocab,)`` or ``(1, vocab)``."""


class CharTokenizer(Protocol):
    vocab_size: int

    def encode(self, text: str) -> list[int]:
        ...

    def decode(self, ids: list[int]) -> str:
        ...

    def id_of(self, ch: str) -> int:
        ...

    def char_of(self, token_id: int) -> str:
        ...


@dataclass
class GenerationResult:
    poem: str
    template: Template
    per_char_logprob: list[float]
    masked_prob: list[float]
    line_retries: list[int]
    used_teao: bool
    strict: bool = True
    elapsed_seconds: float = 0.0


class SmokeTokenizer:
    """Small byte-free temporary vocabulary backed by the Pingshui dictionary."""

    def __init__(self) -> None:
        special = ["<unk>", "\n", "，", "。"]
        characters = sorted(set(load_pingshuiyun()) - set(special))
        self.itos = special + characters
        self.stoi = {ch: i for i, ch in enumerate(self.itos)}
        self.vocab_size = len(self.itos)

    def encode(self, text: str) -> list[int]:
        return [self.stoi.get(ch, 0) for ch in text]

    def decode(self, ids: list[int]) -> str:
        return "".join(self.char_of(int(token_id)) for token_id in ids)

    def id_of(self, ch: str) -> int:
        return self.stoi[ch]

    def char_of(self, token_id: int) -> str:
        return self.itos[int(token_id)]


class RandomLogitsModel:
    """Deterministic random logits used only by the W1 smoke test."""

    def __init__(self, vocab_size: int, seed: int = 0) -> None:
        self.vocab_size = vocab_size
        self._rng = random.Random(seed)

    def logits_at(self, idx) -> list[float]:
        return [self._rng.gauss(0.0, 1.0) for _ in range(self.vocab_size)]


def _sample(probabilities: list[float], rng: random.Random) -> int:
    threshold = rng.random()
    cumulative = 0.0
    for token_id, probability in enumerate(probabilities):
        cumulative += probability
        if threshold <= cumulative:
            return token_id
    return max(range(len(probabilities)), key=probabilities.__getitem__)


def _model_ids(tokenizer: CharTokenizer, state: DecodeState) -> list[int]:
    text = "\n" + "\n".join(state.lines)
    if state.pending:
        text += "\n" + state.current_line
    ids = tokenizer.encode(text)
    if ids:
        return ids
    try:
        return [tokenizer.id_of("\n")]
    except (KeyError, ValueError):
        raise DecodeError("tokenizer has no usable starting token") from None


def _line_uses_teao(line: str, pattern: str) -> bool:
    base = check_line(line, pattern, strict=True, allow_teao=False).ok
    variant = check_line(line, pattern, strict=True, allow_teao=True).ok
    return variant and not base


def _generate_line(
    model: LogitsModel,
    tokenizer: CharTokenizer,
    state: DecodeState,
    rng: random.Random,
    temperature: float,
) -> tuple[DecodeState, list[float], list[float]]:
    working = state.clone()
    logprobs: list[float] = []
    masked_probabilities: list[float] = []

    if working.pending:
        raise DecodeError("a new line must start without pending characters")

    start_line = working.line_idx
    while not working.done and working.line_idx == start_line:
        ids = _model_ids(tokenizer, working)
        raw_logits = model.logits_at(ids)
        allowed = allowed_chars(working)
        masked_probabilities.append(masked_probability(raw_logits, allowed, tokenizer))

        allowed_logits = mask_logits(raw_logits, allowed, tokenizer)
        scaled = [value / temperature for value in allowed_logits]
        probabilities = softmax(scaled)
        token_id = _sample(probabilities, rng)
        ch = tokenizer.char_of(token_id)

        selected_logprob = math.log(probabilities[token_id])
        if not math.isfinite(selected_logprob):
            raise DecodeError("sampled a token with non-finite log probability")
        logprobs.append(selected_logprob)
        advance(working, ch)

    return working, logprobs, masked_probabilities


def generate(
    model,
    tokenizer,
    first: str | None = None,
    strategy: str = "fixed",
    strict: bool = True,
    temperature: float = 0.8,
    max_line_retry: int = 20,
    seed: int | None = None,
) -> GenerationResult:
    """Generate one five-character quatrain.

    W1 implements the ``fixed`` strategy. The ``sample`` and ``search``
    strategies are added in W3.
    """
    if strategy != "fixed":
        raise NotImplementedError(f"strategy {strategy!r} is not implemented in W1")
    if first is None:
        raise ValueError("the fixed strategy requires a first-line pattern A/B/C/D")
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    if max_line_retry < 0:
        raise ValueError("max_line_retry must be non-negative")

    template = build_template(first, form="五绝")
    actual_seed = random.SystemRandom().randrange(2**32) if seed is None else int(seed)
    decode_rng = random.Random(actual_seed)
    initial = DecodeState(template=template, strict=strict)
    state = initial
    started = time.perf_counter()

    all_logprobs: list[float] = []
    all_masked_probabilities: list[float] = []
    line_retries: list[int] = []
    used_teao = False

    for line_idx, pattern in enumerate(template.lines):
        line_start = state.clone()
        for retry in range(max_line_retry + 1):
            attempt, logprobs, masked_values = _generate_line(
                model, tokenizer, line_start, decode_rng, temperature
            )
            line = attempt.lines[line_idx]
            verdict = check_line(line, pattern, strict=strict, allow_teao=False)
            if verdict.ok:
                state = attempt
                all_logprobs.extend(logprobs)
                all_masked_probabilities.extend(masked_values)
                line_retries.append(retry)
                used_teao = used_teao or _line_uses_teao(line, pattern)
                break
        else:
            raise DecodeError(
                f"line {line_idx + 1} failed after {max_line_retry} retries: "
                f"{verdict.errors}"
            )

    poem = "\n".join(state.lines)
    final = check(poem, template, strict=strict, allow_teao=False)
    if not final.ok:
        raise DecodeError(f"generated poem failed final validation: {final.errors}")

    return GenerationResult(
        poem=poem,
        template=template,
        per_char_logprob=all_logprobs,
        masked_prob=all_masked_probabilities,
        line_retries=line_retries,
        used_teao=used_teao,
        strict=strict,
        elapsed_seconds=time.perf_counter() - started,
    )


def _result_payload(result: GenerationResult) -> dict:
    return {
        "poem": result.poem,
        "first": result.template.first,
        "valid": check(
            result.poem,
            result.template,
            strict=result.strict,
            allow_teao=result.used_teao,
        ).ok,
        "masked_prob_mean": (
            sum(result.masked_prob) / len(result.masked_prob)
            if result.masked_prob else 0.0
        ),
        "line_retries": result.line_retries,
        "elapsed_seconds": result.elapsed_seconds,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="W1 constrained-decoding smoke test")
    parser.add_argument("--first", choices=list("ABCD"), default="A")
    parser.add_argument("--strategy", default="fixed", choices=["fixed"])
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--max-line-retry", type=int, default=20)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument(
        "--all-templates",
        action="store_true",
        help="run the smoke test for A/B/C/D instead of only --first",
    )
    args = parser.parse_args()

    tokenizer = SmokeTokenizer()
    model = RandomLogitsModel(tokenizer.vocab_size, seed=args.seed + 1)
    first_values = tuple("ABCD") if args.all_templates else (args.first,)
    payloads = []
    for first in first_values:
        result = generate(
            model,
            tokenizer,
            first=first,
            strategy=args.strategy,
            temperature=args.temperature,
            max_line_retry=args.max_line_retry,
            seed=args.seed,
        )
        payloads.append(_result_payload(result))
    payload = json.dumps(payloads, ensure_ascii=False, indent=2)
    try:
        print(payload)
    except UnicodeEncodeError:
        # Windows terminals may default to GBK; emit UTF-8 bytes for rare CJK
        # characters selected by the W1 random model.
        import sys
        sys.stdout.buffer.write((payload + "\n").encode("utf-8"))


if __name__ == "__main__":
    main()
