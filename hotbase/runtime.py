"""加载运行时。

两种换基策略, 共享同一套 "先完整校验、再原子发布、句柄保活" 的安全内核:

* :class:`HotBaseRuntime` —— 保留两份(多份)映射的 RCU 运行时。
  新基座在旧代继续服务时完成校验与 mmap, 路由指针原子切到新代;
  旧代由在途请求的句柄引用计数保活, 最后一个句柄释放且路由注销后才 unmap。
  不同补丁按清单声明钉在各自兼容的基座版本上, 因此 v1 补丁可与 v2 新基座并存。

* :class:`TimeshareRuntime` —— 分时接管运行时。
  新包先做无映射的全量校验; 然后在屏障处等在途请求排空, unmap 旧基座,
  再 map 新基座并放行等待请求。任一成功响应仍来自一组完整且兼容的文件,
  代价是接管窗口内请求排队 (延迟尖峰), 峰值权重驻留约为一份基座。
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from .format import (
    BaseManifest,
    PatchManifest,
    bundle_fingerprint,
)
from .model import CharVocab, ModelConfig, generate_text
from .store import BaseGeneration, PatchGeneration, WeightStore


@dataclass(frozen=True)
class Provenance:
    """每条成功响应携带的 "文件集身份证"。审计器据此从磁盘独立复核。"""

    bundle_id: str
    base_id: str
    base_version: str
    base_file: str
    base_sha256: str
    base_size: int
    patch_id: str
    patch_declares_base: str
    patch_file: str
    patch_sha256: str
    patch_size: int

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


@dataclass
class Response:
    route: str
    text: str
    new_text: str
    token_ids: list[int]
    new_token_ids: list[int]
    prompt: str
    provenance: Provenance
    latency_ms: float
    mode: str = "dual"
    thread: int = 0
    seq: int = 0

    def to_record(self) -> dict[str, Any]:
        return {
            "route": self.route,
            "mode": self.mode,
            "prompt": self.prompt,
            "text": self.text,
            "new_text": self.new_text,
            "token_ids": self.token_ids,
            "new_token_ids": self.new_token_ids,
            "latency_ms": round(self.latency_ms, 3),
            "thread": self.thread,
            "seq": self.seq,
            "provenance": self.provenance.to_dict(),
        }


class GenerationSet:
    """一组可服务的完整文件集 = 一个基座代 + 一个补丁代 (补丁可为 None)。

    自身也是引用计数对象: 请求通过 :meth:`acquire` 持有句柄; 路由注销后
    :meth:`retire` 会在所有句柄释放时关闭底层映射。
    """

    def __init__(self, base: BaseGeneration, patch: PatchGeneration | None,
                 provenance: Provenance) -> None:
        self.base = base
        self.patch = patch
        self.provenance = provenance
        self._rc = 0
        self._retired = False
        self._lock = threading.Lock()
        self.base.retain()
        if patch is not None:
            patch.retain()

    def acquire(self) -> "GenerationSet":
        with self._lock:
            self._rc += 1
        return self

    def release(self) -> None:
        with self._lock:
            self._rc -= 1
            should_close = self._retired and self._rc == 0
        if should_close:
            self.close()

    def retire(self) -> None:
        with self._lock:
            self._retired = True
            should_close = self._rc == 0
        if should_close:
            self.close()

    @property
    def refs(self) -> int:
        with self._lock:
            return self._rc

    def close(self) -> None:
        self.base.release()
        if self.patch is not None:
            self.patch.release()


class Handle:
    def __init__(self, gset: GenerationSet) -> None:
        self.gset = gset

    def __enter__(self) -> GenerationSet:
        self.gset.acquire()
        return self.gset

    def __exit__(self, *exc: Any) -> None:
        self.gset.release()


@dataclass
class Route:
    name: str
    patch_id: str
    base_version: str
    gset: GenerationSet


def build_provenance(base_m: BaseManifest, patch_m: PatchManifest | None) -> Provenance:
    if patch_m is None:
        raise ValueError("本运行时的路由必须绑定补丁")
    return Provenance(
        bundle_id=bundle_fingerprint(base_m, patch_m),
        base_id=base_m.id, base_version=base_m.version,
        base_file=base_m.file, base_sha256=base_m.sha256, base_size=base_m.size,
        patch_id=patch_m.id, patch_declares_base=patch_m.declares_base,
        patch_file=patch_m.file, patch_sha256=patch_m.sha256, patch_size=patch_m.size,
    )


class HotBaseRuntime:
    """双映射 RCU 运行时 (产品默认策略)。"""

    mode = "dual"

    def __init__(self, store: WeightStore) -> None:
        self.store = store
        self._lock = threading.RLock()
        self._bases: dict[str, BaseGeneration] = {}
        self._patches: dict[str, PatchGeneration] = {}
        self._routes: dict[str, Route] = {}
        self._seq = 0
        self._seq_lock = threading.Lock()

    # ------------------------------------------------------------- loading
    def load_base(self, version: str) -> BaseGeneration:
        """校验并映射指定基座版本; 成功后缓存为一个代。失败抛异常且无副作用。"""
        gen = self.store.load_base_generation(version)
        with self._lock:
            old = self._bases.get(version)
            if old is not None and old is not gen:
                # 同版本重复加载: 保留先到的已发布代, 关掉新来的
                gen.close()
                return old
            self._bases[version] = gen
        return gen

    def load_patch(self, patch_id: str) -> PatchGeneration:
        pm = self.store.read_patch_manifest(patch_id)
        base_m = self.store.read_base_manifest(pm.declares_base)
        gen = self.store.load_patch_generation(pm, base_m)
        with self._lock:
            old = self._patches.get(patch_id)
            if old is not None:
                gen.close()
                return old
            self._patches[patch_id] = gen
        return gen

    def register_route(self, route_name: str, patch_id: str) -> Route:
        """注册一个具名模型路由 = 补丁 + 其清单声明的基座 (兼容性硬门禁)。

        完整校验通过、映射建立后才发布路由; 任何失败都不会改动现有路由表。
        """
        pm = self.store.read_patch_manifest(patch_id)
        with self._lock:
            base_gen = self._bases.get(pm.declares_base)
            if base_gen is None:
                base_gen = self.store.load_base_generation(pm.declares_base)
                self._bases[pm.declares_base] = base_gen
            # 结构 + 版本兼容性在 load_patch_generation 内再次强制校验
            patch_gen = self.store.load_patch_generation(pm, base_gen.manifest)
            old_patch = self._patches.get(patch_id)
            if old_patch is not None and old_patch is not patch_gen:
                patch_gen.close()
                patch_gen = old_patch
            else:
                self._patches[patch_id] = patch_gen
            prov = build_provenance(base_gen.manifest, patch_gen.manifest)
            gset = GenerationSet(base_gen, patch_gen, prov)
            route = Route(route_name, patch_id, pm.declares_base, gset)
            self._routes[route_name] = route  # 原子发布: 字典赋值对其他线程可见
            return route

    def unregister_route(self, route_name: str) -> None:
        with self._lock:
            route = self._routes.pop(route_name, None)
        if route is not None:
            route.gset.retire()  # 在途句柄走完后关闭文件映射

    def retire_base(self, version: str) -> None:
        """注销基座代缓存; 仍被路由/在途请求引用时等引用归零后 unmap。"""
        with self._lock:
            gen = self._bases.pop(version, None)
        if gen is not None:
            gen.retire()

    def route_names(self) -> list[str]:
        with self._lock:
            return sorted(self._routes)

    def route_info(self, route_name: str) -> dict[str, Any]:
        r = self._routes[route_name]
        return {
            "route": r.name, "patch": r.patch_id, "base_version": r.base_version,
            "bundle_id": r.gset.provenance.bundle_id, "active_handles": r.gset.refs,
        }

    def mapped_base_versions(self) -> list[str]:
        with self._lock:
            return [v for v, g in self._bases.items() if not g.is_closed]

    # ------------------------------------------------------------- serving
    def _next_seq(self) -> int:
        with self._seq_lock:
            self._seq += 1
            return self._seq

    def generate(self, route_name: str, prompt: str, max_new_tokens: int = 24,
                 thread_id: int = 0) -> Response:
        with self._lock:
            route = self._routes.get(route_name)
        if route is None:
            raise KeyError(f"路由 {route_name!r} 未注册 (服务仍可用的路由: {self.route_names()})")
        t0 = time.perf_counter()
        with Handle(route.gset) as gset:
            cfg = ModelConfig.from_arch(gset.base.manifest.arch)
            vocab = CharVocab(cfg)
            lora = gset.patch.lora if gset.patch is not None else None
            result = generate_text(
                gset.base.tensors, cfg, vocab, prompt,
                max_new_tokens=max_new_tokens, lora=lora,
            )
        latency = (time.perf_counter() - t0) * 1000.0
        return Response(
            route=route_name, text=result["text"], new_text=result["new_text"],
            token_ids=result["token_ids"], new_token_ids=result["new_token_ids"],
            prompt=prompt, provenance=gset.provenance, latency_ms=latency,
            mode=self.mode, thread=thread_id, seq=self._next_seq(),
        )


@dataclass
class TimeshareBundle:
    base: BaseGeneration
    sets: dict[str, GenerationSet]   # 逻辑路由名 -> 该 bundle 内的完整集

    def close(self) -> None:
        """丢弃整个旧槽位: 先标记各代退役, 再释放每个 set 的持有引用。

        引用计数归零且 retired 时 RefCounted 才真正 mmap.close(),
        保证旧基座映射在接管屏障内被解除 (峰值只留一份)。
        """
        self.base.retire()
        for s in self.sets.values():
            if s.patch is not None:
                s.patch.retire()
        for s in self.sets.values():
            s.close()


class TimeshareRuntime:
    """单映射槽位 + 接管屏障的分时换基运行时。"""

    mode = "timeshare"

    def __init__(self, store: WeightStore) -> None:
        self.store = store
        self._cond = threading.Condition(threading.Lock())
        self._bundle: TimeshareBundle | None = None
        self._switching = False
        self._inflight = 0
        self._seq = 0
        self._seq_lock = threading.Lock()
        self.takeover_count = 0
        self.last_takeover_ms: float = 0.0
        self.last_barrier_wait_ms: float = 0.0

    # ------------------------------------------------------------- lifecycle
    def install(self, base_version: str, route_patches: dict[str, str]) -> None:
        """首次安装一个完整 bundle (路由名 -> 补丁 id; 所有补丁声明同一基座版本)。"""
        bm = self.store.read_base_manifest(base_version)
        self.store.verify_base(bm)
        base_gen = self.store.load_base_generation(bm)
        sets: dict[str, GenerationSet] = {}
        try:
            for route, pid in route_patches.items():
                pm = self.store.read_patch_manifest(pid)
                self.store.verify_patch(pm, bm)
                pg = self.store.load_patch_generation(pm, bm)
                prov = build_provenance(bm, pm)
                sets[route] = GenerationSet(base_gen, pg, prov)
        except Exception:
            base_gen.close()
            raise
        self._bundle = TimeshareBundle(base=base_gen, sets=sets)

    def verify_new_bundle(self, base_version: str, route_patches: dict[str, str]
                          ) -> tuple[BaseManifest, list[PatchManifest]]:
        """接管前的无映射全量校验; 坏包在这里被拒, 活跃旧 bundle 完全不受影响。"""
        patch_ids = list(route_patches.values())
        return self.store.verify_bundle_without_mapping(base_version, patch_ids)

    def takeover(self, base_version: str, route_patches: dict[str, str],
                 verify_first: bool = True) -> dict[str, Any]:
        """分时接管: 校验新包 -> 屏障排空 -> unmap 旧槽 -> map 新槽 -> 放行。

        等待中的请求不报错, 只在屏障上排队 (体现为延迟)。返回接管计时信息。
        """
        t_start = time.perf_counter()
        if verify_first:
            bm, pms = self.verify_new_bundle(base_version, route_patches)
        else:
            bm = self.store.read_base_manifest(base_version)
            pms = [self.store.read_patch_manifest(p) for p in route_patches.values()]
        t_verified = time.perf_counter()

        with self._cond:
            self._switching = True
            # 等待所有已进入的在途请求结束
            drain_polls = 0
            while self._inflight > 0:
                self._cond.wait(timeout=1.0)
                drain_polls += 1
            t_barrier = time.perf_counter()
            self.last_barrier_wait_ms = (t_barrier - t_verified) * 1000.0

            try:
                old = self._bundle
                if old is not None:
                    old.close()  # 释放旧基座/补丁映射 (引用计数归零 -> mmap close)
                # 建立新映射 (文件已通过全量校验)
                base_gen = self.store.load_base_generation(bm)
                sets: dict[str, GenerationSet] = {}
                try:
                    for route, pid in route_patches.items():
                        pm = next(p for p in pms if p.id == pid)
                        pg = self.store.load_patch_generation(pm, bm)
                        prov = build_provenance(bm, pm)
                        sets[route] = GenerationSet(base_gen, pg, prov)
                except Exception:
                    for s in sets.values():
                        s.close()
                    base_gen.close()
                    raise
                self._bundle = TimeshareBundle(base=base_gen, sets=sets)
            except Exception:
                # 接管失败: 解除切换态并放行等待请求 (旧槽位已不可用的极端情况
                # 只会出现在已通过校验后的映射建立失败; 故障注入全部在前置校验阶段被拒)
                self._switching = False
                self._cond.notify_all()
                raise
            self._switching = False
            self.takeover_count += 1
            self._cond.notify_all()
        self.last_takeover_ms = (time.perf_counter() - t_start) * 1000.0
        return {
            "base_version": base_version,
            "total_ms": round(self.last_takeover_ms, 2),
            "verify_ms": round((t_verified - t_start) * 1000.0, 2),
            "barrier_ms": round(self.last_barrier_wait_ms, 2),
            "drain_polls": drain_polls,
        }

    def try_takeover(self, base_version: str, route_patches: dict[str, str]) -> tuple[bool, str, dict[str, Any] | None]:
        """供故障注入使用: 失败时旧 bundle 继续服务, 返回 (ok, error, info)。"""
        try:
            info = self.takeover(base_version, route_patches)
            return True, "", info
        except Exception as e:  # 校验/加载失败必须被捕获且不影响旧服务
            return False, f"{type(e).__name__}: {e}", None

    def route_names(self) -> list[str]:
        b = self._bundle
        return sorted(b.sets) if b else []

    def mapped_base_version(self) -> str | None:
        return self._bundle.base.manifest.version if self._bundle else None

    def mapped_base_rss_files(self) -> list[str]:
        b = self._bundle
        return [b.base.manifest.file] if b else []

    # ------------------------------------------------------------- serving
    def generate(self, route: str, prompt: str, max_new_tokens: int = 24,
                 thread_id: int = 0) -> Response:
        # 接管期间新请求在条件变量上排队, 不失败
        with self._cond:
            while self._switching:
                self._cond.wait()
            self._inflight += 1
        t0 = time.perf_counter()
        try:
            bundle = self._bundle
            if bundle is None or route not in bundle.sets:
                raise KeyError(f"路由 {route!r} 不存在; 当前路由 {self.route_names()}")
            gset = bundle.sets[route]
            with Handle(gset):
                cfg = ModelConfig.from_arch(gset.base.manifest.arch)
                vocab = CharVocab(cfg)
                lora = gset.patch.lora if gset.patch is not None else None
                result = generate_text(
                    gset.base.tensors, cfg, vocab, prompt,
                    max_new_tokens=max_new_tokens, lora=lora,
                )
        finally:
            with self._cond:
                self._inflight -= 1
                self._cond.notify_all()
        latency = (time.perf_counter() - t0) * 1000.0
        with self._seq_lock:
            self._seq += 1
            seq = self._seq
        return Response(
            route=route, text=result["text"], new_text=result["new_text"],
            token_ids=result["token_ids"], new_token_ids=result["new_token_ids"],
            prompt=prompt, provenance=gset.provenance, latency_ms=latency,
            mode=self.mode, thread=thread_id, seq=seq,
        )
