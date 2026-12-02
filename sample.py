"""无约束采样入口（A 组）。

用法::

    python sample.py --ckpt out/ckpt.pt --prompt "春江" --n 5 \
        --temperature 0.8 --max_new_tokens 80

只做无约束自回归生成，不加入平仄 / 押韵 / 诗体规则；
带约束的解码由 C 组的 `decoding/` 负责，它直接调用 `GPT.logits_at()`。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from model.gpt import GPT
from model.tokenizer import CharTokenizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="从 checkpoint 加载模型并生成文本（无约束）")
    parser.add_argument("--ckpt", default="out/ckpt.pt", help="checkpoint 路径")
    parser.add_argument("--prompt", default="春", help="提示词（中文），留空则从换行开始")
    parser.add_argument("--n", type=int, default=5, help="生成样本数")
    parser.add_argument("--temperature", type=float, default=0.8, help="采样温度，<=0 为贪心")
    parser.add_argument("--max_new_tokens", type=int, default=200, help="每个样本新生成的 token 数")
    parser.add_argument("--meta", default="data/processed/meta.json", help="词表 meta.json 路径")
    parser.add_argument("--device", default="auto", help="auto / cpu / cuda / mps")
    parser.add_argument(
        "--seed", type=int, default=None, help="采样随机种子（默认不固定）"
    )
    parser.add_argument("--out", default=None, help="可选：把结果另存到文本文件")
    return parser.parse_args()


def resolve_device(name: str) -> str:
    if name and name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_checkpoint(path: Path) -> dict:
    """加载 checkpoint（兼容 torch 新旧版本的 weights_only 默认值）。"""
    if not path.exists():
        raise FileNotFoundError(
            f"找不到 checkpoint {path}；请先运行 python train.py --config configs/small.yaml"
        )
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:  # torch < 2.0 不支持 weights_only 参数
        return torch.load(path, map_location="cpu")


def build_model(ckpt: dict, device: str) -> GPT:
    """用 checkpoint 里的 model_args 直接实例化 GPT 并载入权重。"""
    if "model_args" not in ckpt:
        raise KeyError("checkpoint 缺少 model_args，无法恢复模型结构")
    model_args = ckpt["model_args"]
    model = GPT(**model_args)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device)
    model.eval()
    return model


def main() -> None:
    args = parse_args()
    if args.seed is not None:
        torch.manual_seed(args.seed)

    device = resolve_device(args.device)
    ckpt_path = Path(args.ckpt)
    ckpt = load_checkpoint(ckpt_path)
    model = build_model(ckpt, device)
    tokenizer = CharTokenizer(args.meta)

    model_args = ckpt["model_args"]
    if tokenizer.vocab_size != model_args["vocab_size"]:
        raise ValueError(
            f"词表不匹配：meta.json vocab_size={tokenizer.vocab_size}，"
            f"checkpoint vocab_size={model_args['vocab_size']}"
        )

    print(
        f"checkpoint: {ckpt_path} | iter {ckpt.get('iter', '?')} | "
        f"best_val_loss {ckpt.get('best_val_loss', float('nan')):.4f}"
    )
    print(f"模型: {model.get_num_params() / 1e6:.3f} M 参数 | 设备: {device}")

    # prompt -> ids；空 prompt 从换行符开始
    prompt = args.prompt or ""
    ids = tokenizer.encode(prompt)
    if not ids:
        ids = [tokenizer.id_of("\n") if "\n" in tokenizer.stoi else tokenizer.unk_id]
        prompt = tokenizer.decode(ids)
    if len(ids) > model.block_size:
        print(f"[warn] prompt 超过 block_size={model.block_size}，只保留尾部")
        ids = ids[-model.block_size :]
        prompt = tokenizer.decode(ids)

    x = torch.tensor([ids], dtype=torch.long, device=device)

    outputs: list[str] = []
    for i in range(args.n):
        out = model.generate(
            x,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
        )
        text = tokenizer.decode(out[0].tolist())
        outputs.append(text)
        print(f"\n===== 样本 {i + 1}/{args.n} (prompt={prompt!r}) =====")
        print(text)

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(
                json.dumps(
                    {
                        "ckpt": str(ckpt_path),
                        "prompt": prompt,
                        "temperature": args.temperature,
                        "max_new_tokens": args.max_new_tokens,
                        "samples": outputs,
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
        print(f"\n结果已写入 {out_path.resolve()}")


if __name__ == "__main__":
    main()
