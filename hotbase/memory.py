"""内存测量: 进程 RSS 采样 + 权重 mmap 驻留页精确统计 (/proc/self/smaps)。"""

from __future__ import annotations

import os
import re
import resource
import threading
import time
from pathlib import Path
from typing import Any


def read_vm_rss_kb() -> int:
    """从 /proc/self/status 读取 VmRSS (kB)。失败回退 ru_maxrss。"""
    try:
        with open("/proc/self/status", "r", encoding="ascii") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1])
    except OSError:
        pass
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def max_rss_kb() -> int:
    """Linux 上 ru_maxrss 单位为 kB。"""
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


_SMAPS_BLOCK_HEADER = re.compile(r"^[0-9a-f]+-[0-9a-f]+\s+\S+\s+[0-9a-f]+\s+\S+\s+\d+\s*(.*)$")


def weight_mapping_rss(store_root: str | Path | None = None,
                       name_suffixes: tuple[str, ...] = (".wb", ".wp")) -> dict[str, Any]:
    """解析 /proc/self/smaps, 汇总权重文件映射的驻留页。

    返回 {"total_rss_kb": int, "mappings": [{path, rss_kb, size_kb}], "count": n}。
    只统计路径位于 store_root (若给出) 且后缀匹配的映射。
    """
    root = str(Path(store_root).resolve()) if store_root else None
    mappings: list[dict[str, Any]] = []
    current_path: str | None = None
    current_rss = 0
    current_size = 0

    def flush() -> None:
        nonlocal current_path, current_rss, current_size
        if current_path is not None:
            p = current_path
            ok_suffix = p.endswith(name_suffixes)
            ok_root = root is None or p.startswith(root)
            if ok_suffix and ok_root:
                mappings.append({"path": p, "rss_kb": current_rss, "size_kb": current_size})
        current_path = None
        current_rss = 0
        current_size = 0

    try:
        with open("/proc/self/smaps", "r", encoding="ascii", errors="replace") as f:
            for line in f:
                if line and line[0] in "0123456789abcdef":
                    m = _SMAPS_BLOCK_HEADER.match(line)
                    flush()
                    if m:
                        rest = m.group(1).strip()
                        # 映射行最后一列是路径 (可能为空, 匿名映射)
                        current_path = rest if rest and not rest.startswith(("[")) else None
                        # 虚拟大小在 VmFlags 之前的字段里不易取; 用 smaps 的 Size
                    continue
                if current_path is not None:
                    if line.startswith("Rss:"):
                        current_rss = int(line.split()[1])
                    elif line.startswith("Size:"):
                        current_size = int(line.split()[1])
        flush()
    except OSError:
        return {"total_rss_kb": 0, "mappings": [], "count": 0, "error": "smaps unavailable"}

    # 同一文件可能有多个 VMA (我们的场景每个代一个 mmap); 按路径汇总
    agg: dict[str, dict[str, int]] = {}
    for mm in mappings:
        a = agg.setdefault(mm["path"], {"rss_kb": 0, "size_kb": 0})
        a["rss_kb"] += mm["rss_kb"]
        a["size_kb"] += mm["size_kb"]
    out = [{"path": p, **v} for p, v in sorted(agg.items())]
    return {"total_rss_kb": sum(m["rss_kb"] for m in out),
            "mappings": out, "count": len(out)}


class MemorySampler:
    """后台线程高频采样 VmRSS; 低频扫描权重映射 RSS。"""

    def __init__(self, store_root: str | Path | None = None,
                 interval_s: float = 0.005, smaps_interval_s: float = 0.05) -> None:
        self.store_root = store_root
        self.interval = interval_s
        self.smaps_interval = smaps_interval_s
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.peak_vm_rss_kb = 0
        self.peak_weight_rss_kb = 0
        self.peak_weight_snapshot: dict[str, Any] = {}
        self.samples = 0

    def start(self) -> "MemorySampler":
        self._thread = threading.Thread(target=self._run, name="mem-sampler", daemon=True)
        self._thread.start()
        return self

    def _run(self) -> None:
        last_smaps = 0.0
        while not self._stop.is_set():
            rss = read_vm_rss_kb()
            if rss > self.peak_vm_rss_kb:
                self.peak_vm_rss_kb = rss
            self.samples += 1
            now = time.perf_counter()
            if now - last_smaps >= self.smaps_interval:
                last_smaps = now
                snap = weight_mapping_rss(self.store_root)
                if snap["total_rss_kb"] > self.peak_weight_rss_kb:
                    self.peak_weight_rss_kb = snap["total_rss_kb"]
                    self.peak_weight_snapshot = snap
            self._stop.wait(self.interval)

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        # 停止前再取一次权威值
        self.peak_vm_rss_kb = max(self.peak_vm_rss_kb, read_vm_rss_kb(), max_rss_kb())
        snap = weight_mapping_rss(self.store_root)
        if snap["total_rss_kb"] >= self.peak_weight_rss_kb:
            self.peak_weight_rss_kb = snap["total_rss_kb"]
            self.peak_weight_snapshot = snap
        return self.report()

    def report(self) -> dict[str, Any]:
        return {
            "peak_vm_rss_kb": self.peak_vm_rss_kb,
            "peak_process_ru_maxrss_kb": max_rss_kb(),
            "peak_weight_mapping_rss_kb": self.peak_weight_rss_kb,
            "peak_weight_snapshot": self.peak_weight_snapshot,
            "samples": self.samples,
        }


def kb_to_mb(kb: int) -> float:
    return round(kb / 1024.0, 2)
