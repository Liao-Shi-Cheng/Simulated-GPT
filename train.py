"""训练入口（A 组）。

用法::

    python train.py --config configs/small.yaml

数据接口（B 组产出）::

    data/processed/train.bin   uint16 token ids
    data/processed/val.bin     uint16 token ids
    data/processed/meta.json   {"vocab_size": int, "itos": [...]}

产物::

    out/ckpt.pt          最佳 val loss 的 checkpoint
    out/train_log.txt    训练日志
    out/config_used.json 本次实际生效的配置（复现用）
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch

try:  # PyYAML 是首选；缺省时退化为内置的扁平 YAML 解析（便于离线运行）
    import yaml
except ImportError:  # pragma: no cover
    yaml = None

from model.gpt import GPT
from model.tokenizer import CharTokenizer

# 默认配置：与 configs/small.yaml 保持一致，缺省项也能跑
DEFAULT_CONFIG: dict = {
    "data_dir": "data/processed",
    "out_dir": "out",
    "ckpt_name": "ckpt.pt",
    "log_name": "train_log.txt",
    "n_layer": 6,
    "n_head": 4,
    "n_embd": 192,
    "block_size": 256,
    "dropout": 0.0,
    "batch_size": 32,
    "grad_accum": 1,
    "max_iters": 5000,
    "lr": 3.0e-4,
    "warmup_iters": 200,
    "min_lr": 3.0e-5,
    "eval_interval": 250,
    "eval_iters": 100,
    "seed": 1337,
    "weight_decay": 0.1,
    "grad_clip": 1.0,
    "log_interval": 10,
    "device": "auto",
}

INT_KEYS = (
    "n_layer", "n_head", "n_embd", "block_size", "batch_size",
    "grad_accum", "max_iters", "warmup_iters", "eval_interval",
    "eval_iters", "seed", "log_interval",
)
FLOAT_KEYS = ("dropout", "lr", "min_lr", "weight_decay", "grad_clip")
STR_KEYS = ("data_dir", "out_dir", "ckpt_name", "log_name", "device")

# 项目目标参数量（含 embedding），仅用于训练前核验
TARGET_PARAMS = 3.0e6
PARAM_TOLERANCE = 0.15  # ±15%


# --------------------------------------------------------------------- utils
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="训练全唐诗字符级 GPT")
    parser.add_argument("--config", default="configs/small.yaml", help="YAML 配置文件")
    parser.add_argument("--data-dir", default=None, help="覆盖配置里的 data_dir")
    parser.add_argument("--out-dir", default=None, help="覆盖配置里的 out_dir")
    parser.add_argument("--device", default=None, help="auto / cpu / cuda / mps")
    parser.add_argument("--max-iters", type=int, default=None, help="覆盖 max_iters")
    parser.add_argument("--eval-interval", type=int, default=None, help="覆盖 eval_interval")
    parser.add_argument("--seed", type=int, default=None, help="覆盖 seed")
    parser.add_argument("--resume", action="store_true", help="从 out_dir/ckpt.pt 继续训练")
    return parser.parse_args()


def _strip_yaml_comment(line: str) -> str:
    """去掉行内 # 注释（忽略引号内的 #）。"""
    out, quote = [], ""
    for ch in line:
        if quote:
            out.append(ch)
            if ch == quote:
                quote = ""
        elif ch in "\"'":
            quote = ch
            out.append(ch)
        elif ch == "#":
            break
        else:
            out.append(ch)
    return "".join(out)


def _parse_yaml_scalar(text: str):
    """把 YAML 标量转成 int / float / bool / None / str。"""
    value = text.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
        return value[1:-1]
    lowered = value.lower()
    if lowered in ("true", "yes", "on"):
        return True
    if lowered in ("false", "no", "off"):
        return False
    if lowered in ("", "null", "none", "~"):
        return None
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        pass
    return value


def _load_minimal_yaml(text: str, path: Path) -> dict:
    """内置的极小 YAML 解析：只支持扁平的 key: value（本项目配置足够）。"""
    cfg: dict = {}
    for lineno, raw in enumerate(text.splitlines(), 1):
        line = _strip_yaml_comment(raw).rstrip()
        if not line.strip():
            continue
        if line[0] in " \t":
            raise ValueError(
                f"{path}:{lineno} 内置解析器不支持嵌套 YAML，请安装 PyYAML（pip install pyyaml）"
            )
        key, sep, value = line.partition(":")
        if not sep or not key.strip():
            raise ValueError(f"{path}:{lineno} 不是合法的 'key: value' 行: {line!r}")
        cfg[key.strip()] = _parse_yaml_scalar(value)
    return cfg


def load_config(path: str | Path) -> dict:
    """读取 YAML，与默认配置合并，并把数值类型规范好。"""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"找不到配置文件: {path}")
    text = path.read_text(encoding="utf-8")
    if yaml is not None:
        user_cfg = yaml.safe_load(text) or {}
    else:
        print("[warn] 未安装 PyYAML，使用内置的简易 YAML 解析（仅支持扁平 key: value）")
        user_cfg = _load_minimal_yaml(text, path)
    if not isinstance(user_cfg, dict):
        raise ValueError(f"配置文件 {path} 的顶层必须是映射（dict）")

    unknown = sorted(set(user_cfg) - set(DEFAULT_CONFIG))
    if unknown:
        print(f"[warn] 配置中出现未知字段，将被忽略: {unknown}")

    cfg = dict(DEFAULT_CONFIG)
    cfg.update({k: v for k, v in user_cfg.items() if k in DEFAULT_CONFIG})

    for key in INT_KEYS:
        cfg[key] = int(cfg[key])
    for key in FLOAT_KEYS:
        cfg[key] = float(cfg[key])
    for key in STR_KEYS:
        cfg[key] = str(cfg[key])
    cfg["config_path"] = str(path)
    return cfg


def resolve_device(name: str) -> str:
    """auto 时按 cuda > mps > cpu 选择。"""
    if name and name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class TrainLogger:
    """同时写 stdout 与日志文件。"""

    def __init__(self, log_path: Path):
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self.file = open(log_path, "a", encoding="utf-8")

    def __call__(self, msg: str) -> None:
        print(msg, flush=True)
        self.file.write(msg + "\n")
        self.file.flush()

    def close(self) -> None:
        self.file.close()


# ---------------------------------------------------------------------- data
def load_data(data_dir: Path) -> tuple[np.memmap, np.memmap, dict]:
    """用 np.memmap 读取 uint16 二进制数据与词表元信息。"""
    train_path = data_dir / "train.bin"
    val_path = data_dir / "val.bin"
    if not val_path.exists():
        # B 组目前交付的是 test.bin（5% 留出集），等价于 val.bin
        alt_path = data_dir / "test.bin"
        if alt_path.exists():
            print(f"[note] 未找到 val.bin，改用 {alt_path.name} 作为验证集")
            val_path = alt_path
    meta_path = data_dir / "meta.json"
    for p in (train_path, val_path, meta_path):
        if not p.exists():
            raise FileNotFoundError(
                f"缺少数据文件 {p}；请先运行 B 组的 prepare.py 生成 train.bin/val.bin/meta.json"
            )

    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    vocab_size = int(meta["vocab_size"])
    if vocab_size > 65536:
        raise ValueError(f"vocab_size={vocab_size} 超出 uint16 可表示范围，需要改用 uint32")

    train_data = np.memmap(train_path, dtype=np.uint16, mode="r")
    val_data = np.memmap(val_path, dtype=np.uint16, mode="r")
    if len(train_data) == 0 or len(val_data) == 0:
        raise ValueError("train.bin 或 val.bin 为空")
    return train_data, val_data, meta


def get_batch(
    data: np.ndarray,
    batch_size: int,
    block_size: int,
    device: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """随机抽取 batch_size 个长度为 block_size 的连续窗口。

    x 是窗口本身，y 是右移一位的目标（下一个字符）。
    uint16 -> int64，再搬到 device。
    """
    if len(data) <= block_size:
        raise ValueError(f"数据长度 {len(data)} 不足以切出 block_size={block_size} 的窗口")
    ix = torch.randint(len(data) - block_size, (batch_size,))
    # 逐窗口取连续片段，避免整份数据常驻内存
    x = torch.stack(
        [torch.from_numpy(np.asarray(data[i : i + block_size], dtype=np.int64)) for i in ix]
    )
    y = torch.stack(
        [torch.from_numpy(np.asarray(data[i + 1 : i + 1 + block_size], dtype=np.int64)) for i in ix]
    )
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss(
    model: GPT,
    splits: dict[str, np.ndarray],
    batch_size: int,
    block_size: int,
    eval_iters: int,
    device: str,
) -> dict[str, float]:
    """在 train / val 上各估一次平均 loss。"""
    model.eval()
    out: dict[str, float] = {}
    for split, data in splits.items():
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            x, y = get_batch(data, batch_size, block_size, device)
            _, loss = model(x, y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


def get_lr(
    it: int,
    max_iters: int,
    lr: float,
    min_lr: float,
    warmup_iters: int,
) -> float:
    """线性 warmup + cosine 衰减到 min_lr。"""
    if it < warmup_iters:
        return lr * (it + 1) / max(1, warmup_iters)
    if it >= max_iters:
        return min_lr
    ratio = (it - warmup_iters) / max(1, max_iters - warmup_iters)
    coeff = 0.5 * (1.0 + math.cos(math.pi * ratio))
    return min_lr + coeff * (lr - min_lr)


# ---------------------------------------------------------------- checkpoint
def save_checkpoint(
    path: Path,
    model: GPT,
    optimizer: torch.optim.Optimizer,
    iter_num: int,
    best_val_loss: float,
    config: dict,
) -> None:
    """保存为 out/ckpt.pt（原子写入，避免中断时留下半个文件）。

    格式固定（项目文档 §6.4）：
        model_args / state_dict / iter / best_val_loss
    额外附带 optimizer 与 config，供 --resume 与复现使用。
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    ckpt = {
        "model_args": model.config_dict(),
        "state_dict": model.state_dict(),
        "iter": int(iter_num),
        "best_val_loss": float(best_val_loss),
        "optimizer": optimizer.state_dict(),
        "config": {k: v for k, v in config.items() if k != "resume"},
    }
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(ckpt, tmp_path)
    os.replace(tmp_path, path)


def load_checkpoint(path: Path, model: GPT, optimizer=None) -> dict:
    """恢复模型（可选优化器），返回 checkpoint 字典。"""
    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:  # torch < 2.0 不支持 weights_only
        ckpt = torch.load(path, map_location="cpu")
    model.load_state_dict(ckpt["state_dict"])
    if optimizer is not None and "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])
    return ckpt


# ---------------------------------------------------------------------- main
def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    # 命令行覆盖
    overrides = {
        "data_dir": args.data_dir,
        "out_dir": args.out_dir,
        "device": args.device,
        "max_iters": args.max_iters,
        "eval_interval": args.eval_interval,
        "seed": args.seed,
    }
    for key, value in overrides.items():
        if value is not None:
            cfg[key] = int(value) if key in INT_KEYS else str(value)

    data_dir = Path(cfg["data_dir"])
    out_dir = Path(cfg["out_dir"])
    ckpt_path = out_dir / cfg["ckpt_name"]
    out_dir.mkdir(parents=True, exist_ok=True)

    device = resolve_device(cfg["device"])
    cfg["device"] = device
    set_seed(cfg["seed"])
    logger = TrainLogger(out_dir / cfg["log_name"])

    try:
        logger("=" * 72)
        logger(f"配置文件: {cfg['config_path']} -> {out_dir / 'config_used.json'}")
        logger(f"设备: {device} | seed: {cfg['seed']} | PyTorch: {torch.__version__}")

        # ---- 数据 ----
        train_data, val_data, meta = load_data(data_dir)
        vocab_size = int(meta["vocab_size"])
        logger(
            f"数据: train {len(train_data):,} tokens | val {len(val_data):,} tokens "
            f"| vocab {vocab_size}"
        )
        logger(f"理论初始 loss ≈ ln(V) = {math.log(max(vocab_size, 1)):.4f}")
        if len(train_data) <= cfg["block_size"]:
            raise ValueError(
                f"train.bin 只有 {len(train_data)} 个 token，"
                f"不足以切出 block_size={cfg['block_size']}"
            )

        # 用 tokenizer 解码一段训练数据，确认词表与二进制的 id 空间一致
        tokenizer = CharTokenizer(data_dir / "meta.json")
        if tokenizer.vocab_size != vocab_size:
            raise ValueError(
                f"meta.json 的 vocab_size={vocab_size} 与 tokenizer 不一致"
            )
        preview = tokenizer.decode(np.asarray(train_data[:120]).tolist())
        logger("train 数据预览: " + preview.replace("\n", "\\n"))

        # ---- 模型 ----
        model = GPT(
            vocab_size=vocab_size,
            block_size=cfg["block_size"],
            n_layer=cfg["n_layer"],
            n_head=cfg["n_head"],
            n_embd=cfg["n_embd"],
            dropout=cfg["dropout"],
        ).to(device)
        n_params = model.get_num_params()
        logger(
            f"模型: {cfg['n_layer']}L/{cfg['n_head']}H/{cfg['n_embd']}D, "
            f"block_size={cfg['block_size']}, dropout={cfg['dropout']} | "
            f"参数量 {n_params / 1e6:.3f} M"
        )
        in_target = TARGET_PARAMS * (1 - PARAM_TOLERANCE) <= n_params <= TARGET_PARAMS * (1 + PARAM_TOLERANCE)
        logger(f"参数量对照: 目标 ~{TARGET_PARAMS / 1e6:.1f}M | 实际 {n_params / 1e6:.3f}M")
        if not in_target:
            logger(
                f"[note] 实际参数量是目标的 {n_params / TARGET_PARAMS:.2f}×，"
                f"主要由 vocab_size={vocab_size} 决定（每个字符 {cfg['n_embd']} 个参数，"
                f"weight tying 已让 lm_head 与 embedding 共享）；"
                f"如需严格对齐 ~3M，应与 B 组核对词表规模，而不是改模型结构"
            )

        # ---- 优化器 ----
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=cfg["lr"],
            betas=(0.9, 0.95),
            weight_decay=cfg["weight_decay"],
        )

        # ---- 断点续训 ----
        start_iter = 0
        best_val_loss = float("inf")
        if args.resume:
            if not ckpt_path.exists():
                raise FileNotFoundError(f"--resume 需要已存在的 {ckpt_path}")
            ckpt = load_checkpoint(ckpt_path, model, optimizer)
            start_iter = int(ckpt.get("iter", 0)) + 1
            best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
            logger(f"从 {ckpt_path} 续训: iter={start_iter}, best_val_loss={best_val_loss:.4f}")

        splits = {"train": train_data, "val": val_data}
        tokens_per_iter = cfg["batch_size"] * cfg["grad_accum"] * cfg["block_size"]
        logger(f"每步 token 数: {tokens_per_iter:,} | 计划训练 {cfg['max_iters']} 步")

        if cfg["eval_interval"] <= 0:
            raise ValueError("eval_interval 必须为正整数")

        with open(out_dir / "config_used.json", "w", encoding="utf-8") as f:
            json.dump(cfg, f, ensure_ascii=False, indent=2)

        # ---- 训练循环 ----
        model.train()
        t_start = time.perf_counter()
        t_iter = time.perf_counter()
        running_loss = 0.0
        running_count = 0

        for iter_num in range(start_iter, cfg["max_iters"]):
            lr = get_lr(
                iter_num, cfg["max_iters"], cfg["lr"], cfg["min_lr"], cfg["warmup_iters"]
            )
            for param_group in optimizer.param_groups:
                param_group["lr"] = lr

            # 评估
            if iter_num % cfg["eval_interval"] == 0 or iter_num == cfg["max_iters"] - 1:
                losses = estimate_loss(
                    model,
                    splits,
                    cfg["batch_size"],
                    cfg["block_size"],
                    cfg["eval_iters"],
                    device,
                )
                logger(
                    f"step {iter_num} | train {losses['train']:.4f} | "
                    f"val {losses['val']:.4f} | lr {lr:.2e} | "
                    f"累计 {time.perf_counter() - t_start:.1f}s"
                )
                if losses["val"] < best_val_loss:
                    best_val_loss = losses["val"]
                    save_checkpoint(
                        ckpt_path, model, optimizer, iter_num, best_val_loss, cfg
                    )
                    logger(f"  -> 新的最佳 val loss {best_val_loss:.4f}，已保存 {ckpt_path}")

            # 前向 + 反向（梯度累积）
            optimizer.zero_grad(set_to_none=True)
            for _ in range(cfg["grad_accum"]):
                x, y = get_batch(
                    train_data, cfg["batch_size"], cfg["block_size"], device
                )
                _, loss = model(x, y)
                loss = loss / cfg["grad_accum"]
                loss.backward()
                running_loss += loss.item()
                running_count += 1

            if cfg["grad_clip"] > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            optimizer.step()

            # 训练过程日志
            if (iter_num + 1) % cfg["log_interval"] == 0:
                avg = running_loss / max(running_count, 1)
                t_now = time.perf_counter()
                logger(
                    f"iter {iter_num + 1} | loss {avg:.4f} | lr {lr:.2e} | "
                    f"{tokens_per_iter / max(t_now - t_iter, 1e-9):,.0f} tok/s | "
                    f"累计 {t_now - t_start:.1f}s"
                )
                running_loss = 0.0
                running_count = 0
                t_iter = time.perf_counter()

        # 保证一定存在 checkpoint（例如训练步数很少、从未触发保存的情况）
        if not ckpt_path.exists():
            save_checkpoint(ckpt_path, model, optimizer, cfg["max_iters"], best_val_loss, cfg)

        logger(
            f"训练结束: 共 {cfg['max_iters']} 步, 用时 {time.perf_counter() - t_start:.1f}s, "
            f"最佳 val loss {best_val_loss:.4f}"
        )
        logger(f"checkpoint: {ckpt_path.resolve()}")
    finally:
        logger.close()


if __name__ == "__main__":
    main()
