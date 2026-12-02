# A 组交付说明：模型与推理接口

> 给 C 组（约束解码）和 demo 用。A 组负责 `model/`、`train.py`、`sample.py`、`configs/`。

## 1. 目录与职责

| 文件 | 职责 |
|---|---|
| `model/gpt.py` | `GPT` 模型（Pre-LN、因果注意力、weight tying、`logits_at()`） |
| `model/tokenizer.py` | `CharTokenizer`：读 B 的 `meta.json`，字符 ↔ id |
| `train.py` | 训练：memmap 读数据、warmup+cosine、日志、checkpoint |
| `sample.py` | 无约束生成（不含任何格律规则） |
| `configs/small.yaml` | 唯一超参来源 |

## 2. Checkpoint 格式（固定，C 组依赖）

`out/ckpt.pt` 是一个 `dict`：

```python
{
    "model_args": {"vocab_size": 5000, "block_size": 256,
                   "n_layer": 6, "n_head": 4, "n_embd": 192},
    "state_dict": ...,          # 可直接 load_state_dict
    "iter": 4250,               # 保存时的训练步数
    "best_val_loss": 2.83,      # 保存时的验证集 loss
    "optimizer": ...,           # 仅 --resume 用，推理可忽略
    "config": {...},            # 训练配置快照，复现用
}
```

`model_args` 可以直接展开实例化：`GPT(**ckpt["model_args"])`。

## 3. 最小加载示例（C 组）

```python
import torch
from model.gpt import GPT
from model.tokenizer import CharTokenizer

ckpt = torch.load("out/ckpt.pt", map_location="cpu", weights_only=True)
model = GPT(**ckpt["model_args"]).eval()
model.load_state_dict(ckpt["state_dict"])
tokenizer = CharTokenizer("data/processed/meta.json")

assert tokenizer.vocab_size == ckpt["model_args"]["vocab_size"]
```

## 4. 逐字符预测接口

```python
logits = model.logits_at(ctx)   # ctx: (1, T) 的 long tensor
# logits.shape == (1, vocab_size)，只取最后一个位置的预测
```

- `T` 超过 `block_size` 时会自动裁剪到尾部，C 组不必手动截断。
- 返回的是**未 softmax 的 logits**，mask 时直接对 logits 置 `-inf` 即可。
- `ctx` 必须与模型在同一 device 上（`model.to(device)` 后 `ctx.to(device)`）。

约束解码的逐字循环大致是：

```python
logits = model.logits_at(ctx)[0]        # (vocab,)
masked = logits.masked_fill(~allow_mask, float("-inf"))
probs = torch.softmax(masked / temperature, dim=-1)
next_id = torch.multinomial(probs, 1)
```

注意：`torch.multinomial` 要求概率非负且至少有一个正值；全 `-inf` 行会得到 `nan`，
所以 mask 后应先确认存在合法 token（这是 C 组的 `allowed_chars()` 该保证的事）。

## 5. Tokenizer 约定

- `encode(s)`：未收录字符 → `<unk>` 的 id（`<unk>` 由 B 放在 `itos[0]`）。
- `decode(ids)`：id 越界直接 `IndexError`，不做静默兜底。
- `id_of(ch)` / `char_of(id)` / `vocab_size` / `len(tok)` 可直接用。
- 显存/耗时：`vocab_size` ≈ 5000，`block_size` 256 时，单步 `logits_at` 在 CPU 上约 5–15ms。

## 6. 命令行

```bash
# 训练（B 的数据就绪后）
python train.py --config configs/small.yaml

# 断点续训
python train.py --config configs/small.yaml --resume

# 无约束采样
python sample.py --ckpt out/ckpt.pt --prompt "春江" --n 5 \
    --temperature 0.8 --max_new_tokens 80

# 自检（不需要真实数据，会自己造合成语料）
python tests/smoke_test.py
```

产物：`out/ckpt.pt`（最佳 val loss）、`out/train_log.txt`、`out/config_used.json`。

## 7. 首轮真实数据训练结果（2026-12-01）

B 组数据：`train.bin` 3,501,553 tokens，`test.bin` 193,253 tokens（5% 留出，等价 val），
`vocab_size=6466`，`<unk>` 占实词 0.078%，id 全部落在词表内。

| 项 | 值 |
|---|---|
| 模型 | 6L / 4H / 192D，block 256，dropout 0，**3.957 M** 参数 |
| 设备 | RTX 5060 Laptop 8G，torch 2.11.0+cu128 |
| 训练 | 5000 步，batch 32，约 15,400 tok/s，**346 s** |
| 结果 | train 4.2847 / **val 4.4148**（iter 4999，best），ppl ≈ 82.7 |
| checkpoint | `out/ckpt.pt`，45.4 MB（含 optimizer 状态，便于续训） |

`logits_at()` 实测单步：CPU 3.6 ms，GPU 4.8 ms（batch=1，满足 C 组 <20 ms 的要求）。
无约束采样已能写出七言/五言混排的“像诗”片段，但**不合律**（这本来就是 C 组要解决的问题）。

已知数据问题（转告 B）：语料里混有注释/出处文字，模型会学着输出“（见同书”“（见宋宋地纪编《三部”这类片段，
建议在 `prepare.py` 里过滤含“（见”“（案”等括注的行或片段。

## 8. 参数量说明

`n_layer=6 / n_head=4 / n_embd=192` 固定，参数量随 B 的词表大小线性变化：

    params(V) = 192·V + 2.72 M      # 2.72M 为位置编码 + 6 层 Transformer

| vocab_size | 参数量（含 embedding，weight tying） |
|---:|---:|
| 4000 | ≈ 3.48 M |
| 5000 | ≈ 3.67 M |
| 6466（B 当前交付） | ≈ 3.96 M |

B 的实际词表是 6466，因此真实模型是 3.96M，比文档的 "~3.0M" 高 32%。
按上面的公式，要压到 3.0M 需要 V≈1500，这与文档自己给的 "vocab_size ~5000" 矛盾，
所以文档里的 3M 应理解为量级而非精确值。**不要为此改模型结构**；如果答辩必须强调 3M，
应和 B 商量提高 `min_freq`（B 现在用 3）压缩词表，并在报告里如实记录。
