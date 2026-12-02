#!/usr/bin/env bash
# 一键复现: 建 venv(如需要) -> 装 numpy -> 训练真实权重 -> 单元测试
#          -> 端到端演示+审计 -> 独立复核 -> 内存对比
set -euo pipefail
cd "$(dirname "$0")/.."

PY="${PYTHON:-python3}"
if [ ! -d .venv ]; then
  "$PY" -m venv .venv
  .venv/bin/python -m pip install --quiet --upgrade pip
  .venv/bin/python -m pip install --quiet numpy
fi

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1

echo "== [1/5] 训练并发布真实权重 (约 15-25 分钟) =="
.venv/bin/python -I scripts/build_weights.py "$@"

echo "== [2/5] 单元测试 =="
.venv/bin/python -I -m unittest discover -s tests -v

echo "== [3/5] 端到端演示 (并发流量 + 故障加载 + 全量审计) =="
.venv/bin/python -I scripts/run_demo.py

echo "== [4/5] 独立进程复核 responses.jsonl =="
.venv/bin/python -I scripts/verify_reports.py

echo "== [5/5] 双映射 vs 分时接管 峰值内存对比 =="
.venv/bin/python -I scripts/bench_memory.py

echo "全部完成。关键报告: reports/demo_report.json reports/audit_report.json reports/memory_compare.json"
