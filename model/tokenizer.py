"""字符级 tokenizer：与 B 组 `data/processed/meta.json` 对齐。

约定（见项目文档 §3.2）：

    meta.json = {"vocab_size": int, "itos": ["<unk>", "…"]}

本模块只做「字符 <-> id」的映射，不重新处理原始语料，也不重新建词表。
未知字符一律映射到 `<unk>`，保证 C 组的约束解码拿到的是同一个 id 空间。
"""

from __future__ import annotations

import json
from pathlib import Path

UNK_TOKEN = "<unk>"


class CharTokenizer:
    """从 `meta.json` 加载字符表，实现 encode / decode。

    参数
    ----
    meta_path : `data/processed/meta.json` 的路径（str 或 Path）
    """

    def __init__(self, meta_path: str | Path):
        self.meta_path = Path(meta_path)
        with open(self.meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)

        if "itos" not in meta:
            raise KeyError(f"{self.meta_path} 缺少 'itos' 字段")
        itos = list(meta["itos"])
        if len(itos) == 0:
            raise ValueError(f"{self.meta_path} 的 'itos' 为空")

        vocab_size = int(meta.get("vocab_size", len(itos)))
        if vocab_size != len(itos):
            raise ValueError(
                f"meta.json 不一致：vocab_size={vocab_size} 但 itos 长度={len(itos)}"
            )
        if UNK_TOKEN not in itos:
            raise ValueError(
                f"{self.meta_path} 的 itos 中缺少 {UNK_TOKEN!r}；"
                "请让 B 组把 <unk> 放在词表首位（id=0）后重新生成 meta.json"
            )

        self.itos: list[str] = itos
        self.stoi: dict[str, int] = {ch: i for i, ch in enumerate(itos)}
        if len(self.stoi) != len(self.itos):
            raise ValueError("meta.json 的 itos 中存在重复字符")
        self.vocab_size: int = vocab_size
        self.unk_id: int = self.stoi[UNK_TOKEN]

    # ------------------------------------------------------------- encoding
    def encode(self, s: str) -> list[int]:
        """字符串 -> id 列表；未收录字符映射到 `<unk>`。"""
        stoi = self.stoi
        unk_id = self.unk_id
        return [stoi.get(ch, unk_id) for ch in s]

    def decode(self, ids) -> str:
        """id 列表（或 tensor / numpy 数组）-> 字符串。"""
        itos = self.itos
        n = len(itos)
        out = []
        for i in ids:
            i = int(i)
            if i < 0 or i >= n:
                raise IndexError(f"token id {i} 超出词表范围 [0, {n})")
            out.append(itos[i])
        return "".join(out)

    # --------------------------------------------------------------- lookups
    def id_of(self, ch: str) -> int:
        """查询单个字符的 id；未收录返回 `<unk>` 的 id。"""
        return self.stoi.get(ch, self.unk_id)

    def char_of(self, idx: int) -> str:
        """查询单个 id 对应的字符。"""
        return self.itos[int(idx)]

    # ---------------------------------------------------------------- dunder
    def __len__(self) -> int:
        return self.vocab_size

    def __repr__(self) -> str:
        return f"CharTokenizer(vocab_size={self.vocab_size}, meta={str(self.meta_path)!r})"


__all__ = ["CharTokenizer", "UNK_TOKEN"]
