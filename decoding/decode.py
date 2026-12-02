"""Main constrained-generation loop.

The W1 random smoke model remains dependency-free. W2 loads A's Transformer
checkpoint and runs the same mask-based decoding path with real tokenizer ids.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from prosody import (
    Template,
    build_template,
    check,
    check_line,
    load_pingshuiyun,
    top_groups,
)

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
    strategy: str = "fixed"
    rhyme_group: str | None = None
    candidate_count: int = 1


class SmokeTokenizer:
    """Small byte-free temporary vocabulary backed by the Pingshui dictionary."""

    def __init__(self, characters=None) -> None:
        special = ["<unk>", "\n", "，", "。"]
        source = set(load_pingshuiyun()) if characters is None else set(characters)
        ordered = sorted(source - set(special))
        self.itos = special + ordered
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


class TorchCheckpointModel:
    """Adapter from A's Tensor-based ``GPT.logits_at`` to the decode loop."""

    def __init__(self, model, device) -> None:
        self.model = model
        self.device = device

    def logits_at(self, idx):
        import torch

        with torch.inference_mode():
            context = torch.tensor([idx], dtype=torch.long, device=self.device)
            return self.model.logits_at(context)[0]


def _resolve_meta_path(ckpt_path: Path, meta_path: str | Path | None) -> Path:
    if meta_path is not None:
        path = Path(meta_path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"找不到 tokenizer 元数据: {path}")
        return path

    candidates = (
        ckpt_path.parent.parent / "data" / "processed" / "meta.json",
        Path.cwd() / "data" / "processed" / "meta.json",
        ckpt_path.parent / "meta.json",
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    tried = "\n".join(f"  - {path.resolve()}" for path in candidates)
    raise FileNotFoundError(
        "找不到 data/processed/meta.json。请用 --meta 显式指定：\n" + tried
    )


def _resolve_device(requested: str):
    import torch

    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("请求了 CUDA，但当前 PyTorch 环境不可用")
    return device


def load_checkpoint(
    ckpt_path: str | Path,
    meta_path: str | Path | None = None,
    device: str = "auto",
) -> tuple[TorchCheckpointModel, object]:
    """Load A's checkpoint and tokenizer into C's decoding interface."""
    try:
        import torch
        from model.gpt import GPT
        from model.tokenizer import CharTokenizer
    except ImportError as error:
        raise RuntimeError(
            "真实模型运行需要 PyTorch；请先安装 requirements.txt"
        ) from error

    path = Path(ckpt_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"找不到 checkpoint: {path}")

    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        checkpoint = torch.load(path, map_location="cpu")
    if not isinstance(checkpoint, dict) or "model_args" not in checkpoint:
        raise ValueError("checkpoint 缺少 model_args，无法实例化 GPT")
    if "state_dict" not in checkpoint:
        raise ValueError("checkpoint 缺少 state_dict")

    resolved_meta = _resolve_meta_path(path, meta_path)
    tokenizer = CharTokenizer(resolved_meta)
    model_args = dict(checkpoint["model_args"])
    if int(model_args.get("vocab_size", -1)) != tokenizer.vocab_size:
        raise ValueError(
            "checkpoint 与 tokenizer 词表不一致："
            f"model={model_args.get('vocab_size')} tokenizer={tokenizer.vocab_size}"
        )

    target_device = _resolve_device(device)
    model = GPT(**model_args)
    model.load_state_dict(checkpoint["state_dict"])
    model.to(target_device)
    model.eval()
    return TorchCheckpointModel(model, target_device), tokenizer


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


SAMPLE_FORMAT_WEIGHTS = {
    # B's data report: 1,327 / 59 / 468 / 153 valid five-character quatrains.
    "A": 1327,
    "B": 59,
    "C": 468,
    "D": 153,
}


def _choose_sample_first(rng: random.Random) -> str:
    names = tuple(SAMPLE_FORMAT_WEIGHTS)
    return rng.choices(
        names,
        weights=[SAMPLE_FORMAT_WEIGHTS[name] for name in names],
        k=1,
    )[0]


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


def _generate_one(
    model,
    tokenizer,
    first: str,
    strategy: str,
    strict: bool,
    temperature: float,
    max_line_retry: int,
    seed: int,
    rhyme_group: str | None = None,
    candidate_count: int = 1,
) -> GenerationResult:
    template = build_template(first, form="五绝")
    decode_rng = random.Random(seed)
    initial = DecodeState(
        template=template,
        strict=strict,
        rhyme_group=rhyme_group,
    )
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
        strategy=strategy,
        rhyme_group=state.rhyme_group,
        candidate_count=candidate_count,
    )


def generate(
    model,
    tokenizer,
    first: str | None = None,
    strategy: str = "fixed",
    strict: bool = True,
    temperature: float = 0.8,
    max_line_retry: int = 20,
    seed: int | None = None,
    rhyme_groups: int = 10,
) -> GenerationResult:
    """Generate one five-character quatrain with a W3 format strategy.

    ``fixed`` uses the supplied first-line pattern; ``sample`` samples a
    pattern from corpus frequencies; ``search`` generates across formats and
    high-frequency rhyme groups, then returns the highest-likelihood poem.
    """
    if strategy not in {"fixed", "sample", "search"}:
        raise ValueError(f"unknown strategy: {strategy!r}")
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    if max_line_retry < 0:
        raise ValueError("max_line_retry must be non-negative")
    if rhyme_groups <= 0:
        raise ValueError("rhyme_groups must be positive")

    actual_seed = random.SystemRandom().randrange(2**32) if seed is None else int(seed)
    strategy_rng = random.Random(actual_seed)

    if strategy == "fixed":
        if first is None:
            raise ValueError("the fixed strategy requires a first-line pattern A/B/C/D")
        return _generate_one(
            model,
            tokenizer,
            first=first,
            strategy=strategy,
            strict=strict,
            temperature=temperature,
            max_line_retry=max_line_retry,
            seed=strategy_rng.randrange(2**32),
        )

    if strategy == "sample":
        sampled_first = _choose_sample_first(strategy_rng)
        return _generate_one(
            model,
            tokenizer,
            first=sampled_first,
            strategy=strategy,
            strict=strict,
            temperature=temperature,
            max_line_retry=max_line_retry,
            seed=strategy_rng.randrange(2**32),
        )

    groups = top_groups(rhyme_groups)
    if not groups:
        raise DecodeError("no high-frequency rhyme groups are available")
    first_values = (first,) if first is not None else tuple("ABCD")

    started = time.perf_counter()
    valid_results: list[GenerationResult] = []
    errors: list[str] = []
    for candidate_first in first_values:
        for group in groups:
            try:
                valid_results.append(
                    _generate_one(
                        model,
                        tokenizer,
                        first=candidate_first,
                        strategy=strategy,
                        strict=strict,
                        temperature=temperature,
                        max_line_retry=max_line_retry,
                        seed=strategy_rng.randrange(2**32),
                        rhyme_group=group,
                        candidate_count=len(first_values) * len(groups),
                    )
                )
            except DecodeError as error:
                errors.append(f"{candidate_first}/{group}: {error}")

    if not valid_results:
        detail = "; ".join(errors[:5])
        raise DecodeError(f"all search candidates failed: {detail}")

    best = max(
        valid_results,
        key=lambda result: (
            sum(result.per_char_logprob) / len(result.per_char_logprob),
            -int(result.template.first in {"B", "D"}),  # deterministic tie break
        ),
    )
    best.elapsed_seconds = time.perf_counter() - started
    return best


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
        "masked_prob": result.masked_prob,
        "per_char_logprob": result.per_char_logprob,
        "line_retries": result.line_retries,
        "elapsed_seconds": result.elapsed_seconds,
        "strategy": result.strategy,
        "rhyme_group": result.rhyme_group,
        "candidate_count": result.candidate_count,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Constraint-decoded five-character quatrain")
    parser.add_argument("--ckpt", help="A 交付的 out/ckpt.pt；省略时运行随机烟雾测试")
    parser.add_argument("--meta", help="可选的 data/processed/meta.json 路径")
    parser.add_argument("--device", default="auto", help="auto / cpu / cuda")
    parser.add_argument("--first", choices=list("ABCD"))
    parser.add_argument("--strategy", default="fixed", choices=["fixed", "sample", "search"])
    parser.add_argument("--rhyme-groups", type=int, default=10)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--max-line-retry", type=int, default=20)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument(
        "--all-templates",
        action="store_true",
        help="run the smoke test for A/B/C/D instead of only --first",
    )
    args = parser.parse_args()

    if args.ckpt:
        model, tokenizer = load_checkpoint(
            args.ckpt,
            meta_path=args.meta,
            device=args.device,
        )
    else:
        tokenizer = SmokeTokenizer()
        model = RandomLogitsModel(tokenizer.vocab_size, seed=args.seed + 1)
    if args.strategy == "fixed" and args.first is None and not args.all_templates:
        args.first = "A"
    first_values = tuple("ABCD") if args.all_templates else (args.first,)
    payloads = []
    for index, first in enumerate(first_values):
        result = generate(
            model,
            tokenizer,
            first=first,
            strategy=args.strategy,
            temperature=args.temperature,
            max_line_retry=args.max_line_retry,
            seed=args.seed + index,
            rhyme_groups=args.rhyme_groups,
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
