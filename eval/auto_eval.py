"""W1 automatic-evaluation skeleton."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from statistics import mean

from decoding.decode import (
    GenerationResult,
    RandomLogitsModel,
    SmokeTokenizer,
    generate,
    load_checkpoint,
)
from prosody import check


def _cleaned_text(poem: str) -> str:
    return "".join(ch for ch in poem if not ch.isspace() and ch not in "，。！？；：、,.!?;:")


def distinct_n(texts: list[str], n: int) -> float:
    if n <= 0:
        raise ValueError("n must be positive")
    total = 0
    unique: set[tuple[str, ...]] = set()
    for text in texts:
        clean = _cleaned_text(text)
        ngrams = [tuple(clean[i:i + n]) for i in range(max(0, len(clean) - n + 1))]
        total += len(ngrams)
        unique.update(ngrams)
    return len(unique) / total if total else 0.0


def _ppl(results: list[GenerationResult]) -> float:
    values = [value for result in results for value in result.per_char_logprob]
    if not values:
        return math.inf
    return math.exp(-sum(values) / len(values))


def evaluate_results(results: list[GenerationResult]) -> dict:
    """Compute the W1 metric set over one experiment group."""
    if not results:
        return {
            "count": 0,
            "valid_rate": 0.0,
            "ppl": math.inf,
            "masked_prob": 0.0,
            "distinct_1": 0.0,
            "distinct_2": 0.0,
            "seconds_per_poem": 0.0,
            "retry_mean": 0.0,
            "retry_total": 0,
        }

    valid = sum(
        check(
            result.poem,
            result.template,
            strict=result.strict,
            allow_teao=result.used_teao,
        ).ok
        for result in results
    )
    masked_values = [value for result in results for value in result.masked_prob]
    retries = [value for result in results for value in result.line_retries]
    poems = [result.poem for result in results]

    return {
        "count": len(results),
        "valid_rate": valid / len(results),
        "ppl": _ppl(results),
        "masked_prob": mean(masked_values) if masked_values else 0.0,
        "distinct_1": distinct_n(poems, 1),
        "distinct_2": distinct_n(poems, 2),
        "seconds_per_poem": mean(result.elapsed_seconds for result in results),
        "retry_mean": mean(retries) if retries else 0.0,
        "retry_total": sum(retries),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Automatic constrained-generation evaluation")
    parser.add_argument("--ckpt", help="A 交付的 out/ckpt.pt；省略时运行随机烟雾测试")
    parser.add_argument("--meta", help="可选的 data/processed/meta.json 路径")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--first", choices=list("ABCD"), help="固定首句格式；默认轮流 A/B/C/D")
    parser.add_argument(
        "--strategy",
        default="fixed",
        choices=["fixed", "sample", "search"],
    )
    parser.add_argument("--rhyme-groups", type=int, default=10)
    parser.add_argument("--count", type=int, default=8)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--temperature", type=float, default=0.8)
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
    results = [
        generate(
            model,
            tokenizer,
            first=args.first or "ABCD"[i % 4],
            strategy=args.strategy,
            temperature=args.temperature,
            seed=args.seed + i,
            rhyme_groups=args.rhyme_groups,
        )
        for i in range(args.count)
    ]
    print(json.dumps(evaluate_results(results), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
