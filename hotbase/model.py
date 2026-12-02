"""真实的小型语言模型: 字符级 MLP (numpy 前向) + LoRA 式补丁。

结构 (由基座清单 arch 描述, 运行时只依赖文件里的配置):

    token ids (B, C)
      -> emb.weight: (V, d) 查表
      -> reshape (B, C*d)
      -> Linear(C*d -> H0) + tanh
      -> Linear(H0 -> H1) + tanh
      -> Linear(H1 -> V)           # 输出每个字符的 logits

补丁是挂在任意 ``layers.<i>.weight`` 上的低秩增量:
    W' x = W x + scale * (x @ A^T) @ B^T
其中 A: (r, in), B: (out, r)。补丁文件只保存 A/B, 体积远小于基座。

贪心解码确定性 (argmax), 因此审计方可以从同一组文件逐字节重算并比对 token 序列。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

PAD = "<pad>"
BOS = "<bos>"
EOS = "<eos>"
SPECIAL_TOKENS = [PAD, BOS, EOS]
PAD_ID = 0
BOS_ID = 1
EOS_ID = 2

ARCH_NAME = "char-mlp-v1"


@dataclass(frozen=True)
class ModelConfig:
    arch: str
    context: int
    embed_dim: int
    hidden: tuple[int, ...]
    vocab: tuple[str, ...]

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    @property
    def pad_id(self) -> int:
        return PAD_ID

    @property
    def eos_id(self) -> int:
        return EOS_ID

    @classmethod
    def from_arch(cls, arch: dict[str, Any]) -> "ModelConfig":
        if arch.get("arch") != ARCH_NAME:
            raise ValueError(f"不支持的模型结构 {arch.get('arch')!r}; 本运行时支持 {ARCH_NAME!r}")
        vocab = tuple(arch["vocab"])
        if vocab[:3] != tuple(SPECIAL_TOKENS):
            raise ValueError("arch.vocab 必须以特殊 token <pad>/<bos>/<eos> 开头")
        return cls(
            arch=arch["arch"],
            context=int(arch["context"]),
            embed_dim=int(arch["embed_dim"]),
            hidden=tuple(int(h) for h in arch["hidden"]),
            vocab=vocab,
        )

    def to_arch(self) -> dict[str, Any]:
        return {
            "arch": self.arch,
            "context": self.context,
            "embed_dim": self.embed_dim,
            "hidden": list(self.hidden),
            "vocab": list(self.vocab),
        }


class CharVocab:
    def __init__(self, cfg: ModelConfig) -> None:
        self.cfg = cfg
        self.itos: list[str] = list(cfg.vocab)
        self.stoi: dict[str, int] = {t: i for i, t in enumerate(self.itos)}

    @classmethod
    def from_texts(cls, texts: Sequence[str], context: int, embed_dim: int,
                   hidden: Sequence[int]) -> "CharVocab":
        chars = sorted(set("".join(texts)))
        vocab = SPECIAL_TOKENS + chars
        cfg = ModelConfig(ARCH_NAME, context, embed_dim, tuple(hidden), tuple(vocab))
        return cls(cfg)

    def encode(self, text: str) -> list[int]:
        ids: list[int] = []
        for ch in text:
            if ch not in self.stoi:
                # 所有训练/提示字符都来自构建语料; 遇到未知字符用 pad 占位并可观测
                ids.append(PAD_ID)
            else:
                ids.append(self.stoi[ch])
        return ids

    def decode(self, ids: Sequence[int], keep_special: bool = False) -> str:
        out: list[str] = []
        for i in ids:
            if 0 <= i < len(self.itos):
                tok = self.itos[i]
                if tok in SPECIAL_TOKENS and not keep_special:
                    continue
                out.append(tok)
        return "".join(out)


def linear_with_lora(x: np.ndarray, W: np.ndarray, b: np.ndarray,
                     lora: dict[str, Any] | None = None,
                     tensor_name: str | None = None) -> np.ndarray:
    """y = x @ W.T + b [+ scale * (x @ A.T) @ B.T]。"""
    y = x @ W.T + b
    if lora is not None and tensor_name is not None and tensor_name in lora:
        spec = lora[tensor_name]
        A = spec["A"]  # (r, in)
        B = spec["B"]  # (out, r)
        scale = spec.get("scale", 1.0)
        # LoRA 增量: x @ (B @ A).T = (x @ A.T) @ B.T
        y = y + ((x @ A.T) @ B.T) * scale
    return y


def forward_logits(tokens: np.ndarray, tensors: dict[str, np.ndarray],
                   cfg: ModelConfig, lora: dict[str, dict[str, Any]] | None = None) -> np.ndarray:
    """tokens: (B, C) int。返回 logits (B, V)。只读, 不修改任何权重。"""
    if tokens.ndim != 2 or tokens.shape[1] != cfg.context:
        raise ValueError(f"tokens 形状应为 (B, {cfg.context}), 实际 {tokens.shape}")
    B = tokens.shape[0]
    E = tensors["emb.weight"]
    x = E[tokens].reshape(B, cfg.context * cfg.embed_dim)

    n_layers = len(cfg.hidden) + 1  # hidden 层 + 输出层
    for i in range(n_layers):
        w_name = f"layers.{i}.weight"
        b_name = f"layers.{i}.bias"
        W = tensors[w_name]
        b = tensors[b_name]
        x = linear_with_lora(x, W, b, lora=lora, tensor_name=w_name)
        if i < n_layers - 1:
            x = np.tanh(x)
    return x


def context_window(ids: Sequence[int], context: int, pad_id: int = PAD_ID) -> np.ndarray:
    """取最后 context 个 id; 不足则左侧 pad。"""
    tail = list(ids[-context:])
    if len(tail) < context:
        tail = [pad_id] * (context - len(tail)) + tail
    return np.asarray(tail, dtype=np.int64)[None, :]


def generate_greedy(tensors: dict[str, np.ndarray], cfg: ModelConfig, vocab: CharVocab,
                    prompt_ids: Sequence[int], max_new_tokens: int = 24,
                    lora: dict[str, dict[str, Any]] | None = None,
                    stop_on_eos: bool = True) -> list[int]:
    """贪心自回归生成, 返回完整 token id 序列 (prompt + 新生成)。确定性。"""
    ids = list(prompt_ids)
    for _ in range(max_new_tokens):
        ctx = context_window(ids, cfg.context, cfg.pad_id)
        logits = forward_logits(ctx, tensors, cfg, lora=lora)[0]
        nxt = int(np.argmax(logits))
        ids.append(nxt)
        if stop_on_eos and nxt == cfg.eos_id:
            break
    return ids


def generate_text(tensors: dict[str, np.ndarray], cfg: ModelConfig, vocab: CharVocab,
                  prompt: str, max_new_tokens: int = 24,
                  lora: dict[str, dict[str, Any]] | None = None) -> dict[str, Any]:
    prompt_ids = vocab.encode(prompt)
    full_ids = generate_greedy(tensors, cfg, vocab, prompt_ids, max_new_tokens, lora)
    new_ids = full_ids[len(prompt_ids):]
    return {
        "prompt": prompt,
        "prompt_ids": prompt_ids,
        "token_ids": full_ids,
        "new_token_ids": new_ids,
        "text": vocab.decode(full_ids),
        "new_text": vocab.decode(new_ids),
    }
