"""A 组端到端冒烟测试（不依赖 B 组的真实全唐诗数据）。

用法::

    python tests/smoke_test.py

在 `.smoke_tmp/`（工作区内，测完自动删除）造一份合成的中文数据
（train.bin / val.bin / meta.json），然后用 CLI 跑 4 步训练 + 采样，验证：

1. GPT 能独立初始化、参数量与 weight tying 正确；
2. 初始 loss ≈ ln(vocab_size)（标签对齐正确）；
3. CharTokenizer 编解码可逆、未知字符映射到 <unk>；
4. train.py 能读 memmap 数据、记录 loss、保存 checkpoint；
5. checkpoint 的 model_args 可直接实例化 GPT；
6. sample.py 能从 checkpoint 生成中文文本；
7. logits_at() 返回 (B, vocab_size)。
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.gpt import GPT  # noqa: E402
from model.tokenizer import CharTokenizer  # noqa: E402

WORK_DIR = ROOT / ".smoke_tmp"


def make_synthetic_data(data_dir: Path) -> dict:
    """生成一份可跑通流程的合成语料（重复的“诗句”片段）。"""
    lines = [
        "春江潮水连海平，海上明月共潮生。",
        "滟滟随波千万里，何处春江无月明。",
        "江流宛转绕芳甸，月照花林皆似霰。",
        "空里流霜不觉飞，汀上白沙看不见。",
    ]
    text = "\n".join(lines * 400)
    chars = sorted(set(text))
    itos = ["<unk>"] + [c for c in chars if c != "<unk>"]
    stoi = {c: i for i, c in enumerate(itos)}
    ids = np.array([stoi[c] for c in text], dtype=np.uint16)

    n = int(len(ids) * 0.9)
    data_dir.mkdir(parents=True, exist_ok=True)
    ids[:n].tofile(data_dir / "train.bin")
    ids[n:].tofile(data_dir / "val.bin")
    meta = {"vocab_size": len(itos), "itos": itos}
    (data_dir / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False), encoding="utf-8"
    )
    return meta


def write_config(path: Path, data_dir: Path, out_dir: Path) -> None:
    path.write_text(
        "\n".join(
            [
                f"data_dir: {data_dir.as_posix()}",
                f"out_dir: {out_dir.as_posix()}",
                "n_layer: 2",
                "n_head: 2",
                "n_embd: 64",
                "block_size: 32",
                "dropout: 0.0",
                "batch_size: 4",
                "grad_accum: 1",
                "max_iters: 4",
                "lr: 3.0e-4",
                "warmup_iters: 2",
                "min_lr: 3.0e-5",
                "eval_interval: 2",
                "eval_iters: 3",
                "seed: 1337",
                "log_interval: 1",
                "device: cpu",
            ]
        ),
        encoding="utf-8",
    )


def run_cli(args: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, *args],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )


def check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)
    print(f"  [ok] {msg}")


def test_model_and_tokenizer(meta: dict, meta_path: Path) -> None:
    print("[1] 模型结构 / weight tying / 初始 loss / logits_at")
    torch.manual_seed(0)
    vocab_size, block_size = meta["vocab_size"], 32
    model = GPT(vocab_size=vocab_size, block_size=block_size, n_layer=2, n_head=2, n_embd=64)

    check(model.lm_head.bias is None, "lm_head 无 bias（weight tying 约定）")
    check(
        model.lm_head.weight is model.token_embedding_table.weight,
        "lm_head 与 token embedding 共享同一权重张量",
    )
    check(model.get_num_params() > 0, f"参数量可统计: {model.get_num_params():,}")

    x = torch.randint(0, vocab_size, (4, block_size))
    y = torch.randint(0, vocab_size, (4, block_size))
    logits, loss = model(x, y)
    check(logits.shape == (4, block_size, vocab_size), f"forward logits 形状 {tuple(logits.shape)}")
    check(abs(loss.item() - math.log(vocab_size)) < 0.1, f"初始 loss≈ln(V): {loss.item():.4f}")

    logits_only, loss_none = model(x)
    check(loss_none is None and logits_only.shape == logits.shape, "无 targets 时返回 (logits, None)")

    out = model.logits_at(x)
    check(out.shape == (4, vocab_size), f"logits_at 形状 {tuple(out.shape)}")

    long_idx = torch.randint(0, vocab_size, (1, block_size + 10))
    check(model.logits_at(long_idx).shape == (1, vocab_size), "logits_at 自动裁剪超长上下文")

    gen = model.generate(x[:1, :5], max_new_tokens=8, temperature=0.9)
    check(gen.shape == (1, 13), f"generate 形状 {tuple(gen.shape)}")
    greedy1 = model.generate(x[:1, :5], max_new_tokens=4, temperature=0.0)
    greedy2 = model.generate(x[:1, :5], max_new_tokens=4, temperature=0.0)
    check(torch.equal(greedy1, greedy2), "temperature<=0 时退化为确定性贪心解码")

    try:
        model(x[:, :1].repeat(1, block_size + 1))
    except ValueError:
        print("  [ok] 超过 block_size 的 forward 会给出明确报错")
    else:
        raise AssertionError("超长序列应报错")

    print("[2] CharTokenizer 编解码")
    tok = CharTokenizer(meta_path)
    sample = "春江潮水连海平"
    check(tok.decode(tok.encode(sample)) == sample, "encode/decode 往返一致")
    check(tok.vocab_size == len(tok), "vocab_size 与 __len__ 一致")
    check(tok.id_of("龘") == tok.unk_id, "未收录字符映射到 <unk>")
    check(tok.char_of(tok.unk_id) == "<unk>", "char_of 能取回 <unk>")
    check(tok.decode([tok.id_of("春"), tok.id_of("江")]) == "春江", "decode 按 id 还原文本")


def run_all(work_dir: Path) -> None:
    data_dir = work_dir / "processed"
    out_dir = work_dir / "out"
    meta = make_synthetic_data(data_dir)

    test_model_and_tokenizer(meta, data_dir / "meta.json")

    print("[3] train.py 端到端（合成数据，4 步）")
    config_path = work_dir / "smoke.yaml"
    write_config(config_path, data_dir, out_dir)
    proc = run_cli(["train.py", "--config", str(config_path)])
    if proc.returncode != 0:
        print(proc.stdout[-4000:])
        print(proc.stderr[-4000:])
        raise AssertionError(f"train.py 失败 (exit {proc.returncode})")
    log_text = (out_dir / "train_log.txt").read_text(encoding="utf-8")
    check("理论初始 loss" in log_text, "日志记录了初始 loss 参考值")
    check("val" in log_text and "step 0" in log_text, "日志记录了 train/val loss")

    ckpt_path = out_dir / "ckpt.pt"
    check(ckpt_path.exists(), f"checkpoint 已保存: {ckpt_path.name}")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    for key in ("model_args", "state_dict", "iter", "best_val_loss"):
        check(key in ckpt, f"checkpoint 含字段 {key}")
    check(
        ckpt["model_args"]
        == {"vocab_size": meta["vocab_size"], "block_size": 32, "n_layer": 2, "n_head": 2, "n_embd": 64},
        f"model_args 可直接实例化: {ckpt['model_args']}",
    )
    check(math.isfinite(ckpt["best_val_loss"]), f"best_val_loss 有限: {ckpt['best_val_loss']:.3f}")
    check((out_dir / "config_used.json").exists(), "已输出 config_used.json（复现用）")
    restored = GPT(**ckpt["model_args"])
    restored.load_state_dict(ckpt["state_dict"])
    print("  [ok] 用 model_args + state_dict 独立恢复模型成功")

    print("[4] sample.py 从 checkpoint 生成")
    proc = run_cli(
        [
            "sample.py",
            "--ckpt", str(ckpt_path),
            "--meta", str(data_dir / "meta.json"),
            "--prompt", "春江",
            "--n", "2",
            "--temperature", "0.8",
            "--max_new_tokens", "16",
            "--device", "cpu",
            "--seed", "0",
        ]
    )
    if proc.returncode != 0:
        print(proc.stdout[-4000:])
        print(proc.stderr[-4000:])
        raise AssertionError(f"sample.py 失败 (exit {proc.returncode})")
    check("样本 1/2" in proc.stdout and "样本 2/2" in proc.stdout, "生成了指定数量的样本")
    check("春江" in proc.stdout, "输出包含 prompt 与续写文本")

    print("[5] --resume 断点续训")
    proc = run_cli(["train.py", "--config", str(config_path), "--resume"])
    if proc.returncode != 0:
        print(proc.stdout[-4000:])
        print(proc.stderr[-4000:])
        raise AssertionError(f"--resume 失败 (exit {proc.returncode})")
    log_text = (out_dir / "train_log.txt").read_text(encoding="utf-8")
    check("续训" in log_text, "--resume 从 checkpoint 继续训练")


def main() -> int:
    if WORK_DIR.exists():
        shutil.rmtree(WORK_DIR, ignore_errors=True)
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    try:
        run_all(WORK_DIR)
    finally:
        shutil.rmtree(WORK_DIR, ignore_errors=True)
    print("\n全部冒烟测试通过 (ALL PASSED)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
