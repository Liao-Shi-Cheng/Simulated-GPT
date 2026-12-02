"""Decoder-only Transformer（字符级 GPT），全唐诗项目 A 组。

相对 Karpathy `character_level_GPT_train.py` 的改动：

1. 所有超参数显式传递，不再依赖模块级全局变量；
2. 删除数据读取、tokenizer、get_batch/estimate_loss、训练循环（迁移到
   `train.py` / `sample.py` / `model/tokenizer.py`）；
3. `forward()` 统一返回 `(B, T, vocab_size)` 的 logits（以及可选的 loss）；
4. 增加 weight tying：输出层与字符 embedding 共享权重；
5. 增加 `logits_at()`，供 C 组约束解码做单步预测；
6. `generate()` 使用 `self.block_size`，并支持 `temperature`。

设计原则：保留 Transformer 核心结构（因果自注意力、Pre-LN、残差、
可学习绝对位置编码），只做接口层面的解耦。
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.nn import functional as F


class Head(nn.Module):
    """单头因果自注意力。"""

    def __init__(self, n_embd: int, head_size: int, block_size: int, dropout: float):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        # 因果掩码：非持久 buffer，不进 state_dict（避免 checkpoint 里存无用矩阵）
        self.register_buffer(
            "tril",
            torch.tril(torch.ones(block_size, block_size)),
            persistent=False,
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, C) -> (B, T, head_size)
        _, T, _ = x.shape
        k = self.key(x)    # (B, T, hs)
        q = self.query(x)  # (B, T, hs)
        # 注意力分数，缩放因子 1/sqrt(head_size)
        wei = q @ k.transpose(-2, -1) * k.shape[-1] ** -0.5  # (B, T, T)
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float("-inf"))
        wei = F.softmax(wei, dim=-1)
        wei = self.dropout(wei)
        v = self.value(x)  # (B, T, hs)
        return wei @ v     # (B, T, hs)


class MultiHeadAttention(nn.Module):
    """多头自注意力：多个 Head 并行后拼接、投影。"""

    def __init__(self, n_embd: int, n_head: int, block_size: int, dropout: float):
        super().__init__()
        if n_embd % n_head != 0:
            raise ValueError(f"n_embd ({n_embd}) 必须能被 n_head ({n_head}) 整除")
        head_size = n_embd // n_head
        self.heads = nn.ModuleList(
            [Head(n_embd, head_size, block_size, dropout) for _ in range(n_head)]
        )
        self.proj = nn.Linear(head_size * n_head, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        return self.dropout(self.proj(out))


class FeedForward(nn.Module):
    """逐位置的前馈网络：Linear -> ReLU -> Linear -> Dropout。"""

    def __init__(self, n_embd: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Block(nn.Module):
    """Pre-LN Transformer block：先通信（attention）再计算（FFN）。"""

    def __init__(self, n_embd: int, n_head: int, block_size: int, dropout: float):
        super().__init__()
        self.sa = MultiHeadAttention(n_embd, n_head, block_size, dropout)
        self.ffwd = FeedForward(n_embd, dropout)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x


class GPT(nn.Module):
    """字符级 decoder-only GPT。

    参数
    ----
    vocab_size : 词表大小（来自 data/processed/meta.json 的 vocab_size）
    block_size : 最大上下文长度（= 位置 embedding 行数）
    n_layer    : Transformer block 数量
    n_head     : 注意力头数
    n_embd     : 隐层维度
    dropout    : dropout 比例（小语料/小模型阶段可以为 0.0）
    """

    def __init__(
        self,
        vocab_size: int,
        block_size: int,
        n_layer: int = 6,
        n_head: int = 4,
        n_embd: int = 192,
        dropout: float = 0.0,
    ):
        super().__init__()
        if n_embd % n_head != 0:
            raise ValueError(f"n_embd ({n_embd}) 必须能被 n_head ({n_head}) 整除")
        if vocab_size <= 0 or block_size <= 0:
            raise ValueError("vocab_size 与 block_size 必须为正整数")

        self.vocab_size = int(vocab_size)
        self.block_size = int(block_size)
        self.n_layer = int(n_layer)
        self.n_head = int(n_head)
        self.n_embd = int(n_embd)
        self.dropout = float(dropout)

        # 每个 token 直接查表得到 embedding
        self.token_embedding_table = nn.Embedding(self.vocab_size, self.n_embd)
        self.position_embedding_table = nn.Embedding(self.block_size, self.n_embd)
        self.blocks = nn.Sequential(
            *[
                Block(self.n_embd, self.n_head, self.block_size, self.dropout)
                for _ in range(self.n_layer)
            ]
        )
        self.ln_f = nn.LayerNorm(self.n_embd)  # final layer norm
        self.lm_head = nn.Linear(self.n_embd, self.vocab_size, bias=False)

        # 初始化权重（含 embedding / linear），再绑定权重：
        # 先初始化再绑定，保证 lm_head 用的是 embedding 的初始化结果。
        self.apply(self._init_weights)
        self.lm_head.weight = self.token_embedding_table.weight  # weight tying

    # ------------------------------------------------------------------ utils
    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def get_num_params(self, non_embedding: bool = False) -> int:
        """返回参数量。

        weight tying 下共享参数只计一次（nn.Module.parameters() 会去重）。
        `non_embedding=True` 时扣除字符 embedding 与位置 embedding。
        """
        n_params = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n_params -= self.position_embedding_table.weight.numel()
            n_params -= self.token_embedding_table.weight.numel()
        return n_params

    def config_dict(self) -> dict:
        """可直接用于实例化本模型的参数字典（写入 checkpoint 的 model_args）。"""
        return {
            "vocab_size": self.vocab_size,
            "block_size": self.block_size,
            "n_layer": self.n_layer,
            "n_head": self.n_head,
            "n_embd": self.n_embd,
        }

    # ---------------------------------------------------------------- forward
    def forward(
        self, idx: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """前向传播。

        参数
        ----
        idx     : (B, T) 的 token id，T <= block_size
        targets : (B, T) 的右移一位目标；为 None 时不计算 loss

        返回
        ----
        logits : (B, T, vocab_size)（始终返回未压平的 logits）
        loss   : 标量或 None
        """
        B, T = idx.shape
        if T > self.block_size:
            raise ValueError(
                f"序列长度 {T} 超过 block_size={self.block_size}；"
                "请裁剪输入（或使用 logits_at / generate，它们会自动裁剪）"
            )

        tok_emb = self.token_embedding_table(idx)                          # (B, T, C)
        pos_emb = self.position_embedding_table(
            torch.arange(T, device=idx.device)
        )                                                                  # (T, C)
        x = tok_emb + pos_emb                                              # (B, T, C)
        x = self.blocks(x)                                                 # (B, T, C)
        x = self.ln_f(x)                                                   # (B, T, C)
        logits = self.lm_head(x)                                           # (B, T, V)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
            )
        return logits, loss

    # -------------------------------------------------------------- inference
    @torch.no_grad()
    def logits_at(self, idx: torch.Tensor) -> torch.Tensor:
        """单步预测接口（C 组约束解码用）。

        参数
        ----
        idx : (B, T) 的上下文 token id，T 可以超过 block_size（自动取尾部）

        返回
        ----
        (B, vocab_size)，即最后一个位置的 logits
        """
        idx = idx[:, -self.block_size:]
        logits, _ = self.forward(idx)
        return logits[:, -1, :]

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
    ) -> torch.Tensor:
        """自回归采样（无任何格律约束）。

        idx         : (B, T) 的初始上下文
        max_new_tokens : 新生成的 token 数
        temperature : 1.0 为原始分布；<1 更保守；<=0 时退化为贪心解码
        """
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.block_size:]  # 裁剪到最大上下文
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :]             # 只关心最后一个时间步 -> (B, V)
            if temperature <= 0:
                idx_next = logits.argmax(dim=-1, keepdim=True)  # (B, 1)
            else:
                probs = F.softmax(logits / temperature, dim=-1)
                idx_next = torch.multinomial(probs, num_samples=1)  # (B, 1)
            idx = torch.cat((idx, idx_next), dim=1)  # (B, T+1)
        return idx


__all__ = ["GPT", "Block", "MultiHeadAttention", "FeedForward", "Head"]
