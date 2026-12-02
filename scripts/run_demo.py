#!/usr/bin/env python3
"""端到端演示: 不停服务替换共享基座 + 故障并发加载 + 逐条来源审计。

场景时间线 (默认约 10s):
  t0      启动 HotBaseRuntime(双映射 RCU), 注册 v1 路由 poetry/math
  t0+     N 个客户端线程持续推理 (真实小权重, 贪心解码)
  ~2s     加载线程并发发起: 损坏补丁 / 半截新基座 / 错版本补丁 / 缺清单基座
          —— 全部必须失败, 且客户端成功响应不中断
  ~4s     并发发布好基座 2.0.0 + 兼容补丁 poetry-2/math-2, 新路由即时可用
  结束    Auditor 从磁盘重新校验每个响应对应的文件集并复算 token 序列
          注销旧路由、回收 v1 映射, 对比回收前后权重驻留

产物:
  reports/responses.jsonl   每条成功响应 (含 provenance)
  reports/demo_report.json   汇总 / 故障事件 / 审计 / 内存 / 样例输出

退出码非 0 表示存在审计失败或意外服务错误。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from pathlib import Path

# 必须在 import numpy / hotbase 之前设置, 保证服务与审计用同一套单线程内核,
# 贪心 argmax 结果逐位可复现。
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from hotbase import faults  # noqa: E402
from hotbase.audit import Auditor  # noqa: E402
from hotbase.corpora import PROMPTS  # noqa: E402
from hotbase.memory import MemorySampler, kb_to_mb, weight_mapping_rss  # noqa: E402
from hotbase.runtime import HotBaseRuntime  # noqa: E402
from hotbase.store import WeightStore  # noqa: E402

ROUTE_PROMPTS = {
    "poetry": PROMPTS["poetry"],
    "math": PROMPTS["math"],
    "poetry-v2": PROMPTS["poetry"],
    "math-v2": PROMPTS["math"],
}


class Collector:
    def __init__(self) -> None:
        self.records: list[dict] = []
        self.errors: list[dict] = []
        self._lock = threading.Lock()

    def add(self, rec: dict) -> None:
        with self._lock:
            self.records.append(rec)

    def add_error(self, route: str, err: BaseException, thread: int) -> None:
        with self._lock:
            self.errors.append({"route": route, "thread": thread,
                               "error": f"{type(err).__name__}: {err}"})


def client_worker(wid: int, deadline: float, active: dict[str, int],
                  active_lock: threading.Lock, collector: Collector) -> None:
    """active: route -> 提示词游标 (共享); 路由表由主线程原子增删。"""
    rng_i = 0
    while time.perf_counter() < deadline:
        with active_lock:
            routes = list(active.keys())
        if not routes:
            time.sleep(0.005)
            continue
        # 各线程错开选路, 保证所有路由都有流量
        route = routes[(wid + rng_i) % len(routes)]
        prompts = ROUTE_PROMPTS[route]
        prompt = prompts[rng_i % len(prompts)]
        rng_i += 1
        try:
            # runtime 由闭包注入 (见 main)
            resp = RUNTIME.generate(route, prompt, max_new_tokens=16, thread_id=wid)
            collector.add(resp.to_record())
        except Exception as e:  # 服务路径上的任何异常都记录为意外错误
            collector.add_error(route, e, wid)


RUNTIME: HotBaseRuntime | None = None  # 由 main 注入, 供 worker 闭包使用


def timed_load_event(name: str, fn, events: list[dict], events_lock: threading.Lock,
                     expect_ok: bool) -> None:
    t0 = time.perf_counter()
    try:
        detail = fn()
        ok = True
        err = ""
    except Exception as e:
        ok = False
        err = f"{type(e).__name__}: {e}"
        detail = None
    dt = (time.perf_counter() - t0) * 1000
    with events_lock:
        events.append({"name": name, "expect_ok": expect_ok, "ok": ok,
                       "expected_behavior": "成功" if expect_ok else "被拒绝且旧服务不受影响",
                       "error": err, "detail": detail, "ms": round(dt, 2),
                       "t_s": round(time.perf_counter() - T0, 3)})
    status = "OK" if ok == expect_ok else "!!! 不符合预期"
    print(f"  [load] {name:28s} ok={ok} ({dt:7.1f}ms) {status} {err[:120]}")


T0 = 0.0


def run(args) -> int:
    global RUNTIME, T0
    store = WeightStore(args.root)
    store.ensure_dirs()
    rt = HotBaseRuntime(store)
    RUNTIME = rt

    print("=" * 78)
    print("hotbase 不停服务换基演示  (双映射 RCU 运行时)")
    print(f"store: {args.root}")
    print("=" * 78)

    # 初始路由: 两个小模型共用 base 1.0.0, 各自挂不同补丁
    rt.register_route("poetry", "poetry-1")
    rt.register_route("math", "math-1")
    print(f"[init] 已注册路由: {rt.route_names()}")
    for rn in rt.route_names():
        print(f"       {rt.route_info(rn)}")

    sampler = MemorySampler(store.root, interval_s=0.005, smaps_interval_s=0.02).start()
    snap_initial = weight_mapping_rss(store.root)
    print(f"[mem] 初始权重映射驻留: {kb_to_mb(snap_initial['total_rss_kb'])} MB "
          f"({snap_initial['count']} 个映射)")

    collector = Collector()
    active: dict[str, int] = {"poetry": 0, "math": 0}
    active_lock = threading.Lock()
    T0 = time.perf_counter()
    deadline = T0 + args.duration

    threads = [threading.Thread(target=client_worker,
                                args=(w, deadline, active, active_lock, collector),
                                name=f"client-{w}", daemon=True)
               for w in range(args.workers)]
    for t in threads:
        t.start()
    print(f"[traffic] {args.workers} 个客户端线程开始推理, 持续 {args.duration}s")

    events: list[dict] = []
    events_lock = threading.Lock()

    def missing_manifest_attempt() -> str:
        faults.missing_base_manifest(store)  # 数据文件已拷贝, 清单尚未发布
        return rt.load_base("3.0.0-draft").manifest.id  # 预期抛 ManifestError

    def concurrent_faults_and_rollout() -> None:
        # 与流量并发: 6 个加载动作同时发生 (5 个坏加载 + 1 个好 rollout)
        barrier = threading.Barrier(6)

        def job(name, fn, expect_ok):
            barrier.wait()
            timed_load_event(name, fn, events, events_lock, expect_ok)

        jobs = [
            ("corrupt-patch(broken-1)",
             lambda: (faults.corrupt_patch(store), rt.register_route("broken", "broken-1"))[1],
             False),
            ("partial-base(2.1.0)",
             lambda: (faults.partial_base(store), rt.load_base("2.1.0"))[1],
             False),
            ("unknown-base-patch(wrongver-1)",
             lambda: (faults.wrong_version_patch(store),
                      rt.register_route("wrongver", "wrongver-1"))[1],
             False),
            ("shape-mismatch-patch(shapebad-1)",
             lambda: (faults.shape_mismatch_patch(store),
                      rt.register_route("shapebad", "shapebad-1"))[1],
             False),
            ("missing-manifest-base(3.0.0-draft)",
             missing_manifest_attempt,
             False),
            ("good-rollout-base2-routes",
             lambda: _good_rollout(rt, active, active_lock),
             True),
        ]
        lt = [threading.Thread(target=job, args=(n, f, ok), name=f"load-{i}", daemon=True)
              for i, (n, f, ok) in enumerate(jobs)]
        # 让流量先跑 ~2.2s 再发起并发加载
        time.sleep(2.2)
        for t in lt:
            t.start()
        for t in lt:
            t.join(timeout=30)

    loader = threading.Thread(target=concurrent_faults_and_rollout, name="loader", daemon=True)
    loader.start()
    loader.join(timeout=args.duration + 30)

    for t in threads:
        t.join(timeout=30)
    print(f"[traffic] 结束: 成功响应 {len(collector.records)} 条, 意外错误 {len(collector.errors)} 条")

    mem_peak = sampler.stop()
    snap_after = weight_mapping_rss(store.root)
    print(f"[mem] 峰值进程 RSS: {kb_to_mb(mem_peak['peak_vm_rss_kb'])} MB "
          f"(ru_maxrss {kb_to_mb(mem_peak['peak_process_ru_maxrss_kb'])} MB); "
          f"峰值权重映射驻留: {kb_to_mb(mem_peak['peak_weight_mapping_rss_kb'])} MB")
    print(f"[mem] 结束时权重映射驻留: {kb_to_mb(snap_after['total_rss_kb'])} MB; "
          f"当前基座代: {rt.mapped_base_versions()}")

    # ------------------------------------------------------------- audit
    print("[audit] 从磁盘独立校验全部响应并复算 token 序列 ...")
    auditor = Auditor(store)
    audit_summary = auditor.audit_records_grouped(collector.records)
    print(f"[audit] 记录 {audit_summary['records']} / 通过 {audit_summary['verified']} / "
          f"失败 {audit_summary['failed']} / all_ok={audit_summary['all_ok']}")
    if audit_summary["failed"]:
        for r in audit_summary["results"][:10]:
            if not r["ok"]:
                print("   AUDIT FAIL:", r)

    # ------------------------------------------------- RCU 回收旧基座
    print("[reclaim] 注销 v1 路由并 retire base 1.0.0 (模拟旧模型流量下线) ...")
    rt.unregister_route("poetry")
    rt.unregister_route("math")
    rt.retire_base("1.0.0")
    time.sleep(0.5)
    snap_reclaim = weight_mapping_rss(store.root)
    print(f"[reclaim] 回收后权重映射驻留: {kb_to_mb(snap_reclaim['total_rss_kb'])} MB; "
          f"剩余基座代: {rt.mapped_base_versions()}")

    # ------------------------------------------------------------- outputs
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "responses.jsonl"
    with open(jsonl_path, "w", encoding="utf-8") as f:
        for rec in collector.records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # 样例输出: 每个路由取第一条
    samples: dict[str, list[dict]] = {}
    seen: dict[str, int] = {}
    for rec in collector.records:
        rn = rec["route"]
        if seen.get(rn, 0) < 2:
            samples.setdefault(rn, []).append(
                {"prompt": rec["prompt"], "new_text": rec["new_text"],
                 "bundle_id": rec["provenance"]["bundle_id"],
                 "base": rec["provenance"]["base_version"],
                 "patch": rec["provenance"]["patch_id"]})
            seen[rn] = seen.get(rn, 0) + 1

    expected_faults = {"corrupt-patch(broken-1)", "partial-base(2.1.0)",
                       "unknown-base-patch(wrongver-1)", "shape-mismatch-patch(shapebad-1)",
                       "missing-manifest-base(3.0.0-draft)"}
    fault_events = [e for e in events if e["name"] in expected_faults]
    faults_handled = all((not e["ok"]) for e in fault_events) and len(fault_events) == 5
    rollout_events = [e for e in events if e["name"].startswith("good-rollout")]
    rollout_ok = any(e["ok"] for e in rollout_events)

    report = {
        "scenario": "hotbase-demo-dual-rcu",
        "store": args.root,
        "config": {"workers": args.workers, "duration_s": args.duration,
                   "max_new_tokens": 16},
        "counts": {"responses": len(collector.records),
                   "client_errors": len(collector.errors),
                   "load_events": len(events)},
        "client_errors": collector.errors[:20],
        "load_events": events,
        "faults_rejected_as_expected": faults_handled,
        "good_rollout_succeeded": rollout_ok,
        "audit": {k: v for k, v in audit_summary.items() if k != "results"},
        "audit_failures": [r for r in audit_summary["results"] if not r["ok"]][:20],
        "memory": {
            "initial_weight_rss_mb": kb_to_mb(snap_initial["total_rss_kb"]),
            "initial_mappings": snap_initial["mappings"],
            "peak": mem_peak,
            "end_weight_rss_mb": kb_to_mb(snap_after["total_rss_kb"]),
            "end_mappings": snap_after["mappings"],
            "after_reclaim_weight_rss_mb": kb_to_mb(snap_reclaim["total_rss_kb"]),
            "after_reclaim_mappings": snap_reclaim["mappings"],
        },
        "samples": samples,
        "responses_jsonl": str(jsonl_path),
    }
    report_path = out_dir / "demo_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[output] {jsonl_path}")
    print(f"[output] {report_path}")

    print("\n--- 各路由样例推理 (真实权重, 贪心解码) ---")
    for rn, ss in samples.items():
        for s in ss[:1]:
            print(f"  [{rn}] base={s['base']} patch={s['patch']} bundle={s['bundle_id']}")
            print(f"    prompt={s['prompt']!r}")
            print(f"    gen   ={s['new_text']!r}")

    ok = (audit_summary["all_ok"] and not collector.errors and faults_handled
          and rollout_ok and len(collector.records) > 0)
    print("\n" + ("✅ 演示全部通过: 所有成功响应均通过完整兼容文件集复算; "
                  "坏加载全部被拒且旧服务未中断" if ok else "❌ 演示存在未通过项, 见报告"))
    return 0 if ok else 1


def _good_rollout(rt: HotBaseRuntime, active: dict[str, int], active_lock: threading.Lock) -> dict:
    """并发发布好基座 v2 与两个兼容补丁路由, 然后把新路由加入客户端选路。"""
    r1 = rt.register_route("poetry-v2", "poetry-2")
    r2 = rt.register_route("math-v2", "math-2")
    with active_lock:
        active["poetry-v2"] = 0
        active["math-v2"] = 0
    return {"poetry-v2": r1.gset.provenance.bundle_id,
            "math-v2": r2.gset.provenance.bundle_id,
            "base_versions": rt.mapped_base_versions()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT / "data" / "store"))
    ap.add_argument("--out-dir", default=str(ROOT / "reports"))
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--duration", type=float, default=9.0)
    args = ap.parse_args()
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
