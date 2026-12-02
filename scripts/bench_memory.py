#!/usr/bin/env python3
"""峰值内存对比: 保留两份映射 (dual RCU) vs 分时接管 (timeshare barrier)。

用法:
    .venv/bin/python scripts/bench_memory.py                 # 跑两种模式并出对比表
    .venv/bin/python scripts/bench_memory.py --mode dual --out reports/bench/dual.json
    .venv/bin/python scripts/bench_memory.py --mode timeshare --out reports/bench/ts.json

两种模式在各自独立子进程中运行 (compare 子命令负责拉起), 保证 ru_maxrss
只统计该策略的干净峰值。负载脚本相同: 10 个客户端线程, 阶段一打 v1 路由,
切基时刻并发故障加载 + 换基, 阶段二打 v2 路由; 结束后对全部响应做磁盘复算审计。
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from hotbase import faults  # noqa: E402
from hotbase.audit import Auditor  # noqa: E402
from hotbase.corpora import PROMPTS  # noqa: E402
from hotbase.memory import MemorySampler, kb_to_mb, weight_mapping_rss  # noqa: E402
from hotbase.runtime import HotBaseRuntime, TimeshareRuntime  # noqa: E402
from hotbase.store import WeightStore  # noqa: E402

MAX_NEW = 12
WORKERS = 10
PHASE1_S = 3.0
TOTAL_S = 8.0


def percentile(xs: list[float], q: float) -> float:
    if not xs:
        return 0.0
    xs = sorted(xs)
    k = (len(xs) - 1) * q
    lo = int(k)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def _dual_good_rollout(rt: HotBaseRuntime) -> dict:
    r1 = rt.register_route("alpha2", "poetry-2")
    r2 = rt.register_route("beta2", "math-2")
    return {"alpha2": r1.gset.provenance.bundle_id, "beta2": r2.gset.provenance.bundle_id}


def worker_dual(wid: int, deadline: float, state: dict, records: list,
                call_ms: list, errors: list, rt: HotBaseRuntime) -> None:
    prompts = PROMPTS["poetry"] if wid % 2 == 0 else PROMPTS["math"]
    old_route = "alpha" if wid % 2 == 0 else "beta"
    new_route = "alpha2" if wid % 2 == 0 else "beta2"
    i = 0
    while time.perf_counter() < deadline:
        route = new_route if state["cut"] else old_route
        prompt = prompts[i % len(prompts)]
        i += 1
        t0 = time.perf_counter()
        try:
            resp = rt.generate(route, prompt, max_new_tokens=MAX_NEW, thread_id=wid)
            call_ms.append((time.perf_counter() - t0) * 1000.0)
            records.append(resp.to_record())
        except Exception as e:
            errors.append({"route": route, "error": f"{type(e).__name__}: {e}"})


def worker_ts(wid: int, deadline: float, state: dict, records: list,
               call_ms: list, errors: list, rt: TimeshareRuntime) -> None:
    prompts = PROMPTS["poetry"] if wid % 2 == 0 else PROMPTS["math"]
    route = "alpha" if wid % 2 == 0 else "beta"  # 逻辑路由名在接管后绑定到 v2 补丁
    i = 0
    while time.perf_counter() < deadline:
        prompt = prompts[i % len(prompts)]
        i += 1
        t0 = time.perf_counter()
        try:
            resp = rt.generate(route, prompt, max_new_tokens=MAX_NEW, thread_id=wid)
            call_ms.append((time.perf_counter() - t0) * 1000.0)
            records.append(resp.to_record())
        except Exception as e:
            errors.append({"route": route, "error": f"{type(e).__name__}: {e}"})


def latency_stats(call_ms: list[tuple[float, float]]) -> dict:
    ms = [m for _, m in call_ms]
    before = [m for tag, m in call_ms if tag == "before"]
    after = [m for tag, m in call_ms if tag == "after"]
    return {
        "n": len(ms),
        "p50_ms": round(percentile(ms, 0.50), 2),
        "p95_ms": round(percentile(ms, 0.95), 2),
        "p99_ms": round(percentile(ms, 0.99), 2),
        "max_ms": round(max(ms), 2) if ms else 0.0,
        "mean_ms": round(statistics.fmean(ms), 2) if ms else 0.0,
        "phase1_p99_ms": round(percentile(before, 0.99), 2) if before else None,
        "phase2_p99_ms": round(percentile(after, 0.99), 2) if after else None,
        "phase2_max_ms": round(max(after), 2) if after else None,
    }


def run_dual(store: WeightStore, sampler: MemorySampler) -> dict:
    rt = HotBaseRuntime(store)
    rt.register_route("alpha", "poetry-1")
    rt.register_route("beta", "math-1")
    snap_initial = weight_mapping_rss(store.root)

    records: list[dict] = []
    call_ms: list[tuple[str, float]] = []
    errors: list[dict] = []
    state = {"cut": False, "cut_perf": None}
    t_start = time.perf_counter()
    deadline = t_start + TOTAL_S

    threads = [threading.Thread(target=worker_dual,
                                args=(w, deadline, state, records, call_ms, errors, rt),
                                daemon=True) for w in range(WORKERS)]
    for t in threads:
        t.start()

    swap_events: list[dict] = []
    ev_lock = threading.Lock()

    def cutover() -> None:
        time.sleep(PHASE1_S)
        cut_t0 = time.perf_counter()
        barrier = threading.Barrier(6)

        def job(name, fn, expect_ok):
            barrier.wait()
            t0 = time.perf_counter()
            try:
                detail = fn()
                ok, err = True, ""
            except Exception as e:
                ok, err, detail = False, f"{type(e).__name__}: {e}", None
            with ev_lock:
                swap_events.append({"name": name, "ok": ok, "expect_ok": expect_ok,
                                    "ms": round((time.perf_counter() - t0) * 1000, 1),
                                    "error": err, "detail": detail})

        jobs = [
            ("corrupt-patch", lambda: (faults.corrupt_patch(store),
                                       rt.register_route("broken", "broken-1"))[1], False),
            ("partial-base", lambda: (faults.partial_base(store),
                                      rt.load_base("2.1.0"))[1], False),
            ("unknown-base-patch", lambda: (faults.wrong_version_patch(store),
                                            rt.register_route("wrongver", "wrongver-1"))[1], False),
            ("shape-mismatch-patch", lambda: (faults.shape_mismatch_patch(store),
                                              rt.register_route("shapebad", "shapebad-1"))[1], False),
            ("missing-manifest", lambda: (faults.missing_base_manifest(store),
                                          rt.load_base("3.0.0-draft"))[1], False),
            ("good-rollout", lambda: _dual_good_rollout(rt), True),
        ]
        ts = [threading.Thread(target=job, args=j, daemon=True) for j in jobs]
        for t in ts:
            t.start()
        for t in ts:
            t.join(timeout=30)
        state["cut_perf"] = time.perf_counter()
        state["cut"] = True
        swap_events.append({"name": "_cutover_wall_ms", "ok": True, "expect_ok": True,
                            "ms": round((time.perf_counter() - cut_t0) * 1000, 1)})

    ct = threading.Thread(target=cutover, daemon=True)
    ct.start()
    ct.join(timeout=40)
    for t in threads:
        t.join(timeout=30)

    # 给第二阶段一点时间让 v2 页全部驻留
    time.sleep(0.3)
    snap_overlap = weight_mapping_rss(store.root)
    mem = sampler.stop()

    # RCU 回收旧代
    rt.unregister_route("alpha")
    rt.unregister_route("beta")
    rt.retire_base("1.0.0")
    time.sleep(0.4)
    snap_reclaimed = weight_mapping_rss(store.root)

    audit = Auditor(store).audit_records_grouped(records)
    # 阶段标签: dual 按路由区分 (旧 alpha/beta = v1 阶段, alpha2/beta2 = v2 阶段)
    tagged = [("after" if r["route"] in ("alpha2", "beta2") else "before", m)
              for r, m in zip(records, call_ms)]
    return {
        "mode": "dual",
        "workload": {"workers": WORKERS, "phase1_s": PHASE1_S, "total_s": TOTAL_S,
                     "max_new_tokens": MAX_NEW},
        "counts": {"responses": len(records), "client_errors": len(errors)},
        "client_errors": errors[:10],
        "latency": latency_stats(tagged),
        "swap_events": swap_events,
        "faults_rejected": all((not e["ok"]) for e in swap_events if not e["expect_ok"])
                            and sum(1 for e in swap_events if not e["expect_ok"]) == 5,
        "good_rollout_ok": any(e["name"] == "good-rollout" and e["ok"] for e in swap_events),
        "memory": {
            "peak_vm_rss_mb": kb_to_mb(mem["peak_vm_rss_kb"]),
            "peak_ru_maxrss_mb": kb_to_mb(mem["peak_process_ru_maxrss_kb"]),
            "peak_weight_mapping_rss_mb": kb_to_mb(mem["peak_weight_mapping_rss_kb"]),
            "initial_weight_rss_mb": kb_to_mb(snap_initial["total_rss_kb"]),
            "overlap_weight_rss_mb": kb_to_mb(snap_overlap["total_rss_kb"]),
            "overlap_mappings": snap_overlap["mappings"],
            "reclaimed_weight_rss_mb": kb_to_mb(snap_reclaimed["total_rss_kb"]),
            "reclaimed_mappings": snap_reclaimed["mappings"],
        },
        "audit": {"records": audit["records"], "verified": audit["verified"],
                  "failed": audit["failed"], "all_ok": audit["all_ok"],
                  "bundles_audited": audit["bundles_audited"]},
    }


def run_timeshare(store: WeightStore, sampler: MemorySampler) -> dict:
    rt = TimeshareRuntime(store)
    rt.install("1.0.0", {"alpha": "poetry-1", "beta": "math-1"})
    snap_initial = weight_mapping_rss(store.root)

    records: list[dict] = []
    call_ms: list[tuple[str, float]] = []
    errors: list[dict] = []
    state: dict = {"cut_perf": None}
    t_start = time.perf_counter()
    deadline = t_start + TOTAL_S

    threads = [threading.Thread(target=worker_ts,
                                args=(w, deadline, state, records, call_ms, errors, rt),
                                daemon=True) for w in range(WORKERS)]
    for t in threads:
        t.start()

    swap_events: list[dict] = []
    ev_lock = threading.Lock()
    takeover_info: dict | None = None
    failed_takeovers: list[dict] = []

    def cutover() -> None:
        nonlocal takeover_info
        time.sleep(PHASE1_S)
        # 1) 并发的坏接管尝试: 都必须在屏障之前的校验阶段失败, 旧 bundle 不动
        barrier = threading.Barrier(3)

        def bad_job(name, base, patches):
            barrier.wait()
            t0 = time.perf_counter()
            ok, err, info = rt.try_takeover(base, patches)
            with ev_lock:
                swap_events.append({"name": name, "ok": ok, "expect_ok": False,
                                    "ms": round((time.perf_counter() - t0) * 1000, 1),
                                    "error": err})
                if not ok:
                    failed_takeovers.append(name)

        bads = [
            ("bad-corrupt-patch", "1.0.0", {"alpha": "broken-1", "beta": "math-1"}),
            ("bad-partial-base", "2.1.0", {"alpha": "poetry-2"}),
            ("bad-cross-version", "2.0.0", {"alpha": "poetry-1", "beta": "math-1"}),
        ]
        bts = [threading.Thread(target=bad_job, args=b, daemon=True) for b in bads]
        for t in bts:
            t.start()
        for t in bts:
            t.join(timeout=30)
        # 故障期间活跃基座必须仍是 v1
        assert rt.mapped_base_version() == "1.0.0", rt.mapped_base_version()

        # 2) 真正的分时接管
        t0 = time.perf_counter()
        takeover_info = rt.takeover("2.0.0", {"alpha": "poetry-2", "beta": "math-2"})
        takeover_info["wall_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        state["cut_perf"] = time.perf_counter()
        with ev_lock:
            swap_events.append({"name": "good-takeover-2.0.0", "ok": True, "expect_ok": True,
                                "ms": takeover_info["wall_ms"], "detail": takeover_info})

    ct = threading.Thread(target=cutover, daemon=True)
    ct.start()
    ct.join(timeout=40)
    for t in threads:
        t.join(timeout=30)

    time.sleep(0.3)
    snap_after = weight_mapping_rss(store.root)
    mem = sampler.stop()

    audit = Auditor(store).audit_records_grouped(records)
    # 阶段标签: 按响应 provenance 的基座版本区分 (接管前 v1 / 接管后 v2)
    tagged = [("before" if r["provenance"]["base_version"] == "1.0.0" else "after", m)
              for r, m in zip(records, call_ms)]
    return {
        "mode": "timeshare",
        "workload": {"workers": WORKERS, "phase1_s": PHASE1_S, "total_s": TOTAL_S,
                     "max_new_tokens": MAX_NEW},
        "counts": {"responses": len(records), "client_errors": len(errors)},
        "client_errors": errors[:10],
        "latency": latency_stats(tagged),
        "swap_events": swap_events,
        "failed_takeovers": failed_takeovers,
        "faults_rejected": len(failed_takeovers) == 3 and not errors,
        "takeover": takeover_info,
        "memory": {
            "peak_vm_rss_mb": kb_to_mb(mem["peak_vm_rss_kb"]),
            "peak_ru_maxrss_mb": kb_to_mb(mem["peak_process_ru_maxrss_kb"]),
            "peak_weight_mapping_rss_mb": kb_to_mb(mem["peak_weight_mapping_rss_kb"]),
            "initial_weight_rss_mb": kb_to_mb(snap_initial["total_rss_kb"]),
            "after_takeover_weight_rss_mb": kb_to_mb(snap_after["total_rss_kb"]),
            "after_takeover_mappings": snap_after["mappings"],
        },
        "audit": {"records": audit["records"], "verified": audit["verified"],
                  "failed": audit["failed"], "all_ok": audit["all_ok"],
                  "bundles_audited": audit["bundles_audited"]},
    }


def run_one(mode: str, root: str, out: str | None) -> int:
    store = WeightStore(root)
    store.ensure_dirs()
    sampler = MemorySampler(store.root, interval_s=0.004, smaps_interval_s=0.02).start()
    if mode == "dual":
        result = run_dual(store, sampler)
        healthy = (result["audit"]["all_ok"] and result["counts"]["client_errors"] == 0
                   and result["faults_rejected"] and result["good_rollout_ok"])
    elif mode == "timeshare":
        result = run_timeshare(store, sampler)
        healthy = (result["audit"]["all_ok"] and result["counts"]["client_errors"] == 0
                   and result["faults_rejected"])
    else:
        raise SystemExit(f"未知模式 {mode}")
    text = json.dumps(result, ensure_ascii=False, indent=2)
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(text, encoding="utf-8")
    print(f"[{mode}] responses={result['counts']['responses']} "
          f"errors={result['counts']['client_errors']} "
          f"audit_all_ok={result['audit']['all_ok']} "
          f"peak_weight_rss={result['memory']['peak_weight_mapping_rss_mb']}MB "
          f"peak_vm_rss={result['memory']['peak_vm_rss_mb']}MB "
          f"p99={result['latency']['p99_ms']}ms max={result['latency']['max_ms']}ms")
    return 0 if healthy else 1


def compare(root: str) -> int:
    bench_dir = ROOT / "reports" / "bench"
    bench_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    env = dict(os.environ)
    env.update({"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1"})
    for mode in ("dual", "timeshare"):
        out = bench_dir / f"{mode}.json"
        cmd = [sys.executable, str(Path(__file__).resolve()),
               "--mode", mode, "--root", root, "--out", str(out)]
        print(f"[compare] 子进程运行 {mode}: {' '.join(cmd)}")
        proc = subprocess.run(cmd, env=env, cwd=str(ROOT), timeout=600,
                              capture_output=True, text=True)
        print(proc.stdout.strip())
        if proc.returncode != 0:
            print(proc.stderr[-4000:])
            return proc.returncode
        results[mode] = json.loads(out.read_text(encoding="utf-8"))

    d, t = results["dual"], results["timeshare"]
    cmp = {
        "workload": d["workload"],
        "dual": d, "timeshare": t,
        "comparison": {
            "peak_weight_mapping_rss_mb": {
                "dual_two_mappings": d["memory"]["peak_weight_mapping_rss_mb"],
                "timeshare_one_slot": t["memory"]["peak_weight_mapping_rss_mb"],
                "ratio_dual_over_ts": round(
                    d["memory"]["peak_weight_mapping_rss_mb"]
                    / max(t["memory"]["peak_weight_mapping_rss_mb"], 0.01), 2),
                "extra_mb_dual": round(
                    d["memory"]["peak_weight_mapping_rss_mb"]
                    - t["memory"]["peak_weight_mapping_rss_mb"], 2),
            },
            "peak_process_rss_mb": {
                "dual": d["memory"]["peak_vm_rss_mb"],
                "timeshare": t["memory"]["peak_vm_rss_mb"],
                "dual_ru_maxrss": d["memory"]["peak_ru_maxrss_mb"],
                "timeshare_ru_maxrss": t["memory"]["peak_ru_maxrss_mb"],
            },
            "latency_p99_ms": {"dual": d["latency"]["p99_ms"],
                               "timeshare": t["latency"]["p99_ms"]},
            "latency_max_ms": {"dual": d["latency"]["max_ms"],
                               "timeshare": t["latency"]["max_ms"]},
            "timeshare_takeover": t.get("takeover"),
            "dual_rollout_events": [e for e in d["swap_events"] if e["name"] == "good-rollout"],
            "correctness": {
                "dual_audit_all_ok": d["audit"]["all_ok"],
                "timeshare_audit_all_ok": t["audit"]["all_ok"],
                "dual_responses": d["counts"]["responses"],
                "timeshare_responses": t["counts"]["responses"],
                "dual_client_errors": d["counts"]["client_errors"],
                "timeshare_client_errors": t["counts"]["client_errors"],
                "dual_faults_rejected": d["faults_rejected"],
                "timeshare_faults_rejected": t["faults_rejected"],
                "dual_good_rollout_ok": d.get("good_rollout_ok"),
                "timeshare_takeover_ok": bool(t.get("takeover")),
            },
        },
    }
    out_path = ROOT / "reports" / "memory_compare.json"
    out_path.write_text(json.dumps(cmp, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n" + "=" * 86)
    print("峰值内存对比 (真实 14.48MB/基座 × 2 版本, 真实并发推理)")
    print("=" * 86)
    w = cmp["comparison"]["peak_weight_mapping_rss_mb"]
    p = cmp["comparison"]["peak_process_rss_mb"]
    print(f"{'指标':<34}{'保留两份映射(dual RCU)':>26}{'分时接管(timeshare)':>24}")
    print("-" * 86)
    print(f"{'权重映射峰值驻留 (MB)':<32}{w['dual_two_mappings']:>26}"
          f"{w['timeshare_one_slot']:>24}")
    print(f"{'进程峰值 VmRSS (MB)':<33}{p['dual']:>26}{p['timeshare']:>24}")
    print(f"{'ru_maxrss (MB)':<37}{p['dual_ru_maxrss']:>26}{p['timeshare_ru_maxrss']:>24}")
    print(f"{'请求延迟 p99 (ms)':<34}{cmp['comparison']['latency_p99_ms']['dual']:>26}"
          f"{cmp['comparison']['latency_p99_ms']['timeshare']:>24}")
    print(f"{'请求延迟 max (ms)':<34}{cmp['comparison']['latency_max_ms']['dual']:>26}"
          f"{cmp['comparison']['latency_max_ms']['timeshare']:>24}")
    tk = t.get("takeover") or {}
    print(f"{'分时接管关键区 (ms)':<34}{'-':>26}{tk.get('total_ms', '-'):>24}")
    print(f"  其中校验 {tk.get('verify_ms','-')} ms, 屏障排空+unmap+map "
          f"{tk.get('barrier_ms','-')} ms")
    c = cmp["comparison"]["correctness"]
    print("-" * 86)
    print(f"响应数: dual={c['dual_responses']} ts={c['timeshare_responses']}; "
          f"客户端错误: {c['dual_client_errors']}/{c['timeshare_client_errors']}; "
          f"审计全通过: {c['dual_audit_all_ok']}/{c['timeshare_audit_all_ok']}; "
          f"故障全部拒绝: {c['dual_faults_rejected']}/{c['timeshare_faults_rejected']}")
    print(f"\n[output] {out_path}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["dual", "timeshare"])
    ap.add_argument("--root", default=str(ROOT / "data" / "store"))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.mode:
        return run_one(args.mode, args.root, args.out)
    return compare(args.root)


if __name__ == "__main__":
    raise SystemExit(main())
