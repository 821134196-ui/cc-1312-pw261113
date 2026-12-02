#!/usr/bin/env python3
"""同一基座上「无补丁 vs 挂补丁」的直接 A/B 推理对照。

用于直观证明: 多个小模型共用同一份基础权重, 差异完全来自各自加载的补丁
(补丁只含 LoRA A/B, 不修改基座文件)。输出确定性贪心解码结果, 可重复运行。

用法:
    .venv/bin/python -I scripts/ab_check.py
    .venv/bin/python -I scripts/ab_check.py --root data/store --out reports/ab_check.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from hotbase.corpora import PROMPTS  # noqa: E402
from hotbase.model import CharVocab, ModelConfig, generate_text  # noqa: E402
from hotbase.store import WeightStore  # noqa: E402

# (展示组, 基座版本, 补丁 id, 提示组)
CASES = [
    ("poetry", "1.0.0", "poetry-1", PROMPTS["poetry"]),
    ("math", "1.0.0", "math-1", PROMPTS["math"]),
    ("poetry-v2", "2.0.0", "poetry-2", PROMPTS["poetry"]),
    ("math-v2", "2.0.0", "math-2", PROMPTS["math"]),
]
MAX_NEW = 16


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT / "data" / "store"))
    ap.add_argument("--out", default=str(ROOT / "reports" / "ab_check.json"))
    args = ap.parse_args()

    store = WeightStore(args.root)
    results = []
    for group, base_ver, patch_id, prompts in CASES:
        bg = store.load_base_generation(base_ver)
        cfg = ModelConfig.from_arch(bg.manifest.arch)
        vocab = CharVocab(cfg)
        pg = store.load_patch_generation(patch_id, base=bg)
        for prompt in prompts:
            t0 = time.perf_counter()
            bare = generate_text(bg.tensors, cfg, vocab, prompt,
                                 max_new_tokens=MAX_NEW, lora=None)
            with_patch = generate_text(bg.tensors, cfg, vocab, prompt,
                                        max_new_tokens=MAX_NEW, lora=pg.lora)
            row = {
                "group": group, "base_version": base_ver, "patch_id": patch_id,
                "prompt": prompt,
                "bare_base_new_text": bare["new_text"],
                "with_patch_new_text": with_patch["new_text"],
                "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
            }
            results.append(row)
            print(f"[{group:9s} base={base_ver} patch={patch_id}] {prompt!r}")
            print(f"    裸基座      -> {row['bare_base_new_text']!r}")
            print(f"    挂补丁      -> {row['with_patch_new_text']!r}")
        bg.close()
        pg.close()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"max_new_tokens": MAX_NEW, "results": results},
                              ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[output] {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
