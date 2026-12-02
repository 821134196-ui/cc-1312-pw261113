#!/usr/bin/env python3
"""构建真实权重库: 训练两个基座版本 + 四个 LoRA 补丁, 原子发布到 store。

用法 (在 /workspace 下):
    .venv/bin/python scripts/build_weights.py            # 完整训练
    .venv/bin/python scripts/build_weights.py --quick    # 冒烟: 少量步数
    .venv/bin/python scripts/build_weights.py --root /tmp/hb-store
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from hotbase.corpora import ARITHMETIC, COMMON_V1, COMMON_V2, POETRY  # noqa: E402
from hotbase.format import LoRATarget  # noqa: E402
from hotbase.model import CharVocab, ModelConfig  # noqa: E402
from hotbase.store import WeightStore  # noqa: E402
from hotbase.train import train_base, train_lora  # noqa: E402

CONTEXT = 8
EMBED_DIM = 96
HIDDEN = (1536, 1536)
RANK = 8
LORA_TARGETS = ("layers.0.weight", "layers.1.weight", "layers.2.weight")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT / "data" / "store"))
    ap.add_argument("--corpora-dir", default=str(ROOT / "data" / "corpora"))
    ap.add_argument("--report", default=str(ROOT / "reports" / "build_summary.json"))
    ap.add_argument("--quick", action="store_true", help="少量训练步, 用于冒烟")
    ap.add_argument("--base1-steps", type=int, default=None)
    ap.add_argument("--base2-steps", type=int, default=None)
    ap.add_argument("--lora-steps", type=int, default=None)
    args = ap.parse_args()

    # 默认值即 2026-12-02 报告 (reports/build_summary.json) 对应的完整训练预算;
    # --quick 为 1–2 分钟冒烟配置。
    b1_steps = args.base1_steps or (24 if args.quick else 320)
    b2_steps = args.base2_steps or (24 if args.quick else 480)
    lora_steps = args.lora_steps or (12 if args.quick else 180)

    store = WeightStore(args.root)
    store.ensure_dirs()
    corpora_dir = Path(args.corpora_dir)
    corpora_dir.mkdir(parents=True, exist_ok=True)
    (corpora_dir / "common_v1.txt").write_text(COMMON_V1, encoding="utf-8")
    (corpora_dir / "common_v2.txt").write_text(COMMON_V2, encoding="utf-8")
    (corpora_dir / "poetry.txt").write_text(POETRY, encoding="utf-8")
    (corpora_dir / "arithmetic.txt").write_text(ARITHMETIC, encoding="utf-8")

    all_text = COMMON_V1 + COMMON_V2 + POETRY + ARITHMETIC
    vocab = CharVocab.from_texts([all_text], CONTEXT, EMBED_DIM, HIDDEN)
    cfg = vocab.cfg
    print(f"[build] vocab size = {cfg.vocab_size}, context={CONTEXT}, "
          f"embed={EMBED_DIM}, hidden={HIDDEN}")
    arch = cfg.to_arch()

    summary: dict = {"config": {"context": CONTEXT, "embed_dim": EMBED_DIM,
                                "hidden": list(HIDDEN), "rank": RANK,
                                "vocab_size": cfg.vocab_size},
                     "bases": {}, "patches": {}}

    # ------------------------------------------------------------ base v1
    t = time.time()
    print("[build] === 训练基座 base 1.0.0 (common_v1) ===")
    base1, hist1 = train_base(cfg, COMMON_V1, seed=1101, steps=b1_steps,
                               batch_size=256, lr=1.6e-3)
    m1 = store.publish_base_weights("1.0.0", base1, arch=arch,
                                    note="共享基座 v1: 通用句式字符 MLP (numpy 训练)")
    summary["bases"]["1.0.0"] = {
        "manifest": m1.to_dict(), "train_history": hist1, "train_s": round(time.time() - t, 1),
        "param_bytes": int(sum(p.nbytes for p in base1.values())),
    }
    print(f"[build] base-1.0.0 发布: {m1.file} sha={m1.sha256[:16]} size={m1.size/1e6:.2f} MB")

    # ------------------------------------------------------------ base v2
    t = time.time()
    print("[build] === 训练基座 base 2.0.0 (common_v2 扩充语料) ===")
    base2, hist2 = train_base(cfg, COMMON_V2, seed=2202, steps=b2_steps,
                               batch_size=256, lr=1.4e-3)
    m2 = store.publish_base_weights("2.0.0", base2, arch=arch,
                                    note="共享基座 v2: 扩充语料 + 更多训练步; 结构与 v1 相同")
    summary["bases"]["2.0.0"] = {
        "manifest": m2.to_dict(), "train_history": hist2, "train_s": round(time.time() - t, 1),
        "param_bytes": int(sum(p.nbytes for p in base2.values())),
    }
    print(f"[build] base-2.0.0 发布: {m2.file} sha={m2.sha256[:16]} size={m2.size/1e6:.2f} MB")

    # ------------------------------------------------------------ patches
    patch_specs = [
        ("poetry-1", "1.0.0", base1, POETRY, 3301, "诗歌风格 LoRA 补丁, 声明兼容 base 1.0.0"),
        ("math-1", "1.0.0", base1, ARITHMETIC, 3302, "算术语料 LoRA 补丁, 声明兼容 base 1.0.0"),
        ("poetry-2", "2.0.0", base2, POETRY, 4401, "诗歌风格 LoRA 补丁, 声明兼容 base 2.0.0"),
        ("math-2", "2.0.0", base2, ARITHMETIC, 4402, "算术语料 LoRA 补丁, 声明兼容 base 2.0.0"),
    ]
    for pid, bver, base_params, text, seed, note in patch_specs:
        t = time.time()
        print(f"[build] === 训练补丁 {pid} (base {bver}) ===")
        lora, hist, base_loss = train_lora(
            base_params, cfg, text, targets=LORA_TARGETS, rank=RANK,
            seed=seed, steps=lora_steps, batch_size=256, lr=3.0e-3)
        tensors = {k: v for k, v in lora.items()}
        targets = [
            LoRATarget(base_tensor=tn,
                       a_tensor=f"lora.{tn}.A", b_tensor=f"lora.{tn}.B",
                       rank=RANK, scale=1.0)
            for tn in LORA_TARGETS
        ]
        pm = store.publish_patch_weights(pid, bver, tensors, targets, note=note)
        summary["patches"][pid] = {
            "manifest": pm.to_dict(), "train_history": hist,
            "base_corpus_loss": base_loss, "train_s": round(time.time() - t, 1),
            "param_bytes": int(sum(v.nbytes for v in tensors.values())),
        }
        print(f"[build] patch {pid} 发布: {pm.file} sha={pm.sha256[:16]} "
              f"size={pm.size/1024:.1f} KB")

    report = Path(args.report)
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[build] 完成. 报告 -> {report}")
    print(f"[build] store 根: {args.root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
