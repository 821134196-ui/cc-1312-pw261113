"""用 numpy 训练真实的字符级 MLP 基座与 LoRA 补丁。

训练只是构建期工具: 运行时 (hotbase.runtime) 只做前向。所有优化器/反向传播
都在这里, 保证仓库不依赖 torch。权重以 float32 写入 HBW1 容器。
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from .model import ModelConfig


# --------------------------------------------------------------------------- #
# 参数初始化
# --------------------------------------------------------------------------- #

def init_base_params(cfg: ModelConfig, rng: np.random.Generator) -> dict[str, np.ndarray]:
    V, d = cfg.vocab_size, cfg.embed_dim
    Hs = list(cfg.hidden)
    D = cfg.context * d
    params: dict[str, np.ndarray] = {"emb.weight": rng.normal(0.0, 0.1, size=(V, d)).astype(np.float32)}
    dims = [D] + Hs + [V]
    for i in range(len(dims) - 1):
        fan_in, fan_out = dims[i], dims[i + 1]
        # He 初始化 (tanh 网络用稍小的增益也可)
        W = rng.normal(0.0, np.sqrt(2.0 / fan_in), size=(fan_out, fan_in)).astype(np.float32)
        b = np.zeros(fan_out, dtype=np.float32)
        params[f"layers.{i}.weight"] = W
        params[f"layers.{i}.bias"] = b
    return params


def init_lora_params(cfg: ModelConfig, base_params: dict[str, np.ndarray],
                     targets: Sequence[str], rank: int,
                     rng: np.random.Generator) -> dict[str, np.ndarray]:
    """B 初始为 0 -> 补丁初始输出严格等于基座; A 用 Kaiming 均匀。"""
    out: dict[str, np.ndarray] = {}
    for name in targets:
        W = base_params[name]  # (out, in)
        out_f, in_f = W.shape
        bound = np.sqrt(5.0 / in_f)
        A = rng.uniform(-bound, bound, size=(rank, in_f)).astype(np.float32)
        B = np.zeros((out_f, rank), dtype=np.float32)
        out[f"lora.{name}.A"] = A
        out[f"lora.{name}.B"] = B
    return out


# --------------------------------------------------------------------------- #
# Adam
# --------------------------------------------------------------------------- #

class Adam:
    def __init__(self, params: dict[str, np.ndarray], lr: float = 1e-3,
                 betas: tuple[float, float] = (0.9, 0.999), eps: float = 1e-8) -> None:
        self.lr = lr
        self.b1, self.b2 = betas
        self.eps = eps
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}
        self.t = 0

    def step(self, params: dict[str, np.ndarray], grads: dict[str, np.ndarray]) -> None:
        self.t += 1
        bc1 = 1.0 - self.b1 ** self.t
        bc2 = 1.0 - self.b2 ** self.t
        for k, p in params.items():
            g = grads[k].astype(np.float32)
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * g
            self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * (g * g)
            mhat = self.m[k] / bc1
            vhat = self.v[k] / bc2
            p -= self.lr * mhat / (np.sqrt(vhat) + self.eps)


def softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def corpus_to_ids(text: str, stoi: dict[str, int]) -> np.ndarray:
    return np.asarray([stoi[ch] for ch in text if ch in stoi], dtype=np.int64)


def sample_windows(ids: np.ndarray, context: int, batch: int,
                   rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    max_start = len(ids) - context - 1
    if max_start <= 0:
        raise ValueError("语料太短, 无法切出 context 窗口")
    starts = rng.integers(0, max_start, size=batch)
    X = np.stack([ids[s:s + context] for s in starts]).astype(np.int64)
    Y = ids[starts + context].astype(np.int64)
    return X, Y


# --------------------------------------------------------------------------- #
# 基座训练 (无 LoRA)
# --------------------------------------------------------------------------- #

def train_base(cfg: ModelConfig, text: str, seed: int = 1234, steps: int = 400,
               batch_size: int = 256, lr: float = 1.5e-3,
               log_every: int = 50, verbose: bool = True) -> tuple[dict[str, np.ndarray], list[dict[str, float]]]:
    rng = np.random.default_rng(seed)
    vocab = list(cfg.vocab)
    stoi = {t: i for i, t in enumerate(vocab)}
    ids = corpus_to_ids(text, stoi)
    params = init_base_params(cfg, rng)
    opt = Adam(params, lr=lr)
    history: list[dict[str, float]] = []
    t0 = time.time()
    for step in range(1, steps + 1):
        X, Y = sample_windows(ids, cfg.context, batch_size, rng)
        loss, grads = _base_step(params, cfg, X, Y)
        opt.step(params, grads)
        if step % log_every == 0 or step == 1:
            history.append({"step": step, "loss": float(loss),
                            "elapsed_s": round(time.time() - t0, 2)})
            if verbose:
                print(f"  [base seed={seed}] step {step:4d}/{steps} loss={loss:.4f} "
                      f"({time.time() - t0:.1f}s)")
    return params, history


def _base_forward(params: dict[str, np.ndarray], cfg: ModelConfig, X: np.ndarray):
    B = X.shape[0]
    E = params["emb.weight"]
    emb = E[X]
    x = emb.reshape(B, cfg.context * cfg.embed_dim)
    cache: dict[str, Any] = {"X": X, "emb": emb, "xs": [x], "zs": [], "as": []}
    n_layers = len(cfg.hidden) + 1
    for i in range(n_layers):
        W = params[f"layers.{i}.weight"]
        b = params[f"layers.{i}.bias"]
        z = x @ W.T + b
        cache["zs"].append(z)
        if i < n_layers - 1:
            a = np.tanh(z)
            cache["as"].append(a)
            x = a
        else:
            x = z
    logits = x
    return logits, cache


def _base_step(params: dict[str, np.ndarray], cfg: ModelConfig,
               X: np.ndarray, Y: np.ndarray) -> tuple[float, dict[str, np.ndarray]]:
    B = X.shape[0]
    logits, cache = _base_forward(params, cfg, X)
    probs = softmax(logits)
    loss = float(-np.log(probs[np.arange(B), Y] + 1e-12).mean())

    dlogits = (probs - np.eye(cfg.vocab_size, dtype=np.float32)[Y]) / B
    grads: dict[str, np.ndarray] = {}
    dz = dlogits
    n_layers = len(cfg.hidden) + 1
    for i in reversed(range(n_layers)):
        a_prev = cache["xs"][i] if i == 0 else cache["as"][i - 1]
        W = params[f"layers.{i}.weight"]
        grads[f"layers.{i}.weight"] = dz.T @ a_prev
        grads[f"layers.{i}.bias"] = dz.sum(axis=0)
        dx = dz @ W
        if i > 0:
            z = cache["zs"][i - 1]
            dz = dx * (1.0 - np.tanh(z) ** 2)
        else:
            demb = dx.reshape(B, cfg.context, cfg.embed_dim)
            gE = np.zeros_like(params["emb.weight"])
            np.add.at(gE, X, demb)
            grads["emb.weight"] = gE
    return loss, grads


# --------------------------------------------------------------------------- #
# LoRA 补丁训练 (基座冻结)
# --------------------------------------------------------------------------- #

def train_lora(base_params: dict[str, np.ndarray], cfg: ModelConfig, text: str,
               targets: Sequence[str] = ("layers.0.weight", "layers.1.weight", "layers.2.weight"),
               rank: int = 8, seed: int = 777, steps: int = 220, batch_size: int = 256,
               lr: float = 3e-3, scale: float = 1.0, log_every: int = 40,
               verbose: bool = True) -> tuple[dict[str, np.ndarray], list[dict[str, float]], float]:
    rng = np.random.default_rng(seed)
    stoi = {t: i for i, t in enumerate(cfg.vocab)}
    ids = corpus_to_ids(text, stoi)
    lora = init_lora_params(cfg, base_params, targets, rank, rng)
    opt = Adam(lora, lr=lr)
    history: list[dict[str, float]] = []
    base_loss0 = _eval_loss(base_params, cfg, ids, rng, batches=8, batch_size=batch_size)
    t0 = time.time()
    for step in range(1, steps + 1):
        X, Y = sample_windows(ids, cfg.context, batch_size, rng)
        loss, grads = _lora_step(base_params, lora, cfg, targets, rank, scale, X, Y)
        opt.step(lora, grads)
        if step % log_every == 0 or step == 1:
            history.append({"step": step, "loss": float(loss),
                            "elapsed_s": round(time.time() - t0, 2)})
            if verbose:
                print(f"  [lora seed={seed} rank={rank}] step {step:4d}/{steps} loss={loss:.4f} "
                      f"({time.time() - t0:.1f}s)")
    final_loss = _eval_loss(base_params, cfg, ids, rng, batches=8, batch_size=batch_size,
                            lora=lora, targets=targets, rank=rank, scale=scale)
    if verbose:
        print(f"  [lora] 基座在补丁语料上 loss={base_loss0:.4f} -> 补丁后 loss={final_loss:.4f}")
    return lora, history, float(base_loss0)


def _lora_forward(base_params, lora, cfg, targets, rank, scale, X):
    B = X.shape[0]
    E = base_params["emb.weight"]
    emb = E[X]
    x = emb.reshape(B, cfg.context * cfg.embed_dim)
    cache: dict[str, Any] = {"X": X, "emb": emb, "xs": [x], "layers": []}
    n_layers = len(cfg.hidden) + 1
    target_set = set(targets)
    for i in range(n_layers):
        wn = f"layers.{i}.weight"
        bn = f"layers.{i}.bias"
        W = base_params[wn]
        b = base_params[bn]
        z_base = x @ W.T + b
        rec = {"wn": wn, "x_in": x, "z_base": z_base, "has_lora": wn in target_set}
        z = z_base
        if wn in target_set:
            A = lora[f"lora.{wn}.A"]
            Bm = lora[f"lora.{wn}.B"]
            u = x @ A.T          # (B, r)
            lz = u @ Bm.T        # (B, out)
            z = z_base + scale * lz
            rec.update({"A": A, "B": Bm, "u": u, "lz": lz})
        cache["layers"].append(rec)
        if i < n_layers - 1:
            a = np.tanh(z)
            cache["as"] = cache.get("as", [])
            cache["as"].append(a)
            x = a
            cache["xs"].append(a)
        else:
            x = z
    return x, cache


def _lora_step(base_params, lora, cfg, targets, rank, scale, X, Y):
    B = X.shape[0]
    logits, cache = _lora_forward(base_params, lora, cfg, targets, rank, scale, X)
    probs = softmax(logits)
    loss = float(-np.log(probs[np.arange(B), Y] + 1e-12).mean())
    dlogits = (probs - np.eye(cfg.vocab_size, dtype=np.float32)[Y]) / B

    grads: dict[str, np.ndarray] = {k: np.zeros_like(v) for k, v in lora.items()}
    dz = dlogits
    n_layers = len(cfg.hidden) + 1
    for i in reversed(range(n_layers)):
        rec = cache["layers"][i]
        wn = rec["wn"]
        x_in = rec["x_in"]
        W = base_params[wn]
        dx = dz @ W  # 经冻结基座的梯度
        if rec["has_lora"]:
            A, Bm, u = rec["A"], rec["B"], rec["u"]
            dl = scale * dz
            grads[f"lora.{wn}.B"] = dl.T @ u
            du = dl @ Bm
            grads[f"lora.{wn}.A"] = du.T @ x_in
            dx = dx + du @ A
        if i > 0:
            # 上一层合并 LoRA 后的预激活 z
            z_prev = cache["layers"][i - 1]["z_base"]
            if cache["layers"][i - 1]["has_lora"]:
                z_prev = z_prev + scale * cache["layers"][i - 1]["lz"]
            dz = dx * (1.0 - np.tanh(z_prev) ** 2)
        else:
            # emb 冻结, 梯度无需继续回传
            pass
    return loss, grads


def _eval_loss(base_params, cfg, ids, rng, batches=8, batch_size=256,
               lora=None, targets=(), rank: int = 8, scale: float = 1.0) -> float:
    losses = []
    for _ in range(batches):
        X, Y = sample_windows(ids, cfg.context, batch_size, rng)
        if lora is None:
            logits, _ = _base_forward(base_params, cfg, X)
        else:
            logits, _ = _lora_forward(base_params, lora, cfg, targets, rank, scale, X)
        probs = softmax(logits)
        losses.append(float(-np.log(probs[np.arange(len(Y)), Y] + 1e-12).mean()))
    return float(np.mean(losses))
