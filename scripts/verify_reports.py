#!/usr/bin/env python3
"""独立进程审计: 读取 run_demo 写出的 responses.jsonl, 从磁盘文件重新校验+复算。

这是对 "任何成功响应都来自一组完整且兼容的文件" 的第三方式复核:
审计进程不接触运行时内存对象, 只依赖 store 里的清单与权重文件。

用法:
    .venv/bin/python scripts/verify_reports.py [--jsonl reports/responses.jsonl]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from hotbase.audit import Auditor  # noqa: E402
from hotbase.store import WeightStore  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT / "data" / "store"))
    ap.add_argument("--jsonl", default=str(ROOT / "reports" / "responses.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "reports" / "audit_report.json"))
    args = ap.parse_args()

    jsonl = Path(args.jsonl)
    if not jsonl.exists():
        print(f"找不到 {jsonl}; 请先运行 scripts/run_demo.py")
        return 2
    store = WeightStore(args.root)
    auditor = Auditor(store)
    report = auditor.audit_jsonl(jsonl)
    Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=2),
                              encoding="utf-8")
    print(f"[verify] 响应 {report['records']} 条, 通过 {report['verified']}, "
          f"失败 {report['failed']}, all_ok={report['all_ok']}")
    for r in report["results"]:
        if not r["ok"]:
            print("  FAIL seq=%s route=%s errors=%s" % (r["seq"], r["route"], r["errors"]))
    print(f"[verify] 详细报告 -> {args.out}")
    return 0 if report["all_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
