"""WeightStore: 权重文件与清单的落盘 / 原子发布 / 校验 / mmap 加载。

关键不变量:
  * 数据文件只通过 ``stage_*`` 写入 ``tmp/``, 再用 ``os.replace`` 原子进入正式目录;
  * 清单 JSON 同样先写临时文件再 rename;
  * 运行时加载任何代 (generation) 之前, 对文件做 size + sha256 + 容器结构三重校验;
  * 校验通过后才建立 mmap 视图; 校验失败绝不会产生新的活跃代, 旧代不受影响。
"""

from __future__ import annotations

import json
import mmap
import os
import threading
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .format import (
    BaseManifest,
    PatchManifest,
    IntegrityError,
    ManifestError,
    assert_compatible,
    read_weight_header,
    sha256_file,
    verify_container_against_manifest,
    write_weight_file,
)


class RefCounted:
    """带 retire 语义的引用计数基类。

    retain/release 表示正在使用的句柄数; retire 表示资源不再发布给新请求。
    当且仅当 retired 且计数归零时调用 close()。
    """

    def __init__(self) -> None:
        self._rc = 0
        self._retired = False
        self._lock = threading.Lock()
        self._closed = False

    def retain(self) -> None:
        with self._lock:
            if self._closed:
                raise RuntimeError("对已关闭的代调用 retain")
            self._rc += 1

    def release(self) -> None:
        with self._lock:
            self._rc -= 1
            if self._rc < 0:
                raise RuntimeError("RefCounted 引用计数为负")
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

    @property
    def is_closed(self) -> bool:
        return self._closed

    def close(self) -> None:  # pragma: no cover - 子类覆盖
        self._closed = True


@dataclass
class BaseGeneration(RefCounted):
    """一个已验证的基座权重代: 清单 + 只读 mmap + 张量视图。"""

    manifest: BaseManifest
    mm: mmap.mmap
    data_start: int
    tensors: dict[str, np.ndarray]

    def __post_init__(self) -> None:
        RefCounted.__init__(self)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self.mm.close()
        except BufferError:
            # 仍有 numpy 视图存活时 mmap.close 可能抛 BufferError;
            # 视图随 Generation 对象一起被释放, 这里兜底
            pass


@dataclass
class PatchGeneration(RefCounted):
    """一个已验证的补丁代: 补丁张量视图 + 按基座目标组织的 LoRA 参数。"""

    manifest: PatchManifest
    mm: mmap.mmap
    data_start: int
    views: dict[str, np.ndarray]
    lora: dict[str, dict[str, Any]]  # base_tensor_name -> {A,B,scale}

    def __post_init__(self) -> None:
        RefCounted.__init__(self)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self.mm.close()
        except BufferError:
            pass


class WeightStore:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.base_dir = self.root / "bases"
        self.patch_dir = self.root / "patches"
        self.manifest_base_dir = self.root / "manifests" / "bases"
        self.manifest_patch_dir = self.root / "manifests" / "patches"
        self.tmp_dir = self.root / "tmp"
        self.fault_dir = self.root / "fault"

    def ensure_dirs(self) -> None:
        for d in (self.base_dir, self.patch_dir, self.manifest_base_dir,
                  self.manifest_patch_dir, self.tmp_dir, self.fault_dir):
            d.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ paths
    def base_path(self, version: str) -> Path:
        return self.base_dir / f"base-{version}.wb"

    def base_manifest_path(self, version: str) -> Path:
        return self.manifest_base_dir / f"base-{version}.json"

    def patch_path(self, patch_id: str) -> Path:
        return self.patch_dir / f"{patch_id}.wp"

    def patch_manifest_path(self, patch_id: str) -> Path:
        return self.manifest_patch_dir / f"{patch_id}.json"

    def rel(self, p: Path) -> str:
        return str(p.relative_to(self.root))

    # ------------------------------------------------------- atomic publish IO
    def staging_path(self, suffix: str = ".tmp") -> Path:
        self.ensure_dirs()
        return self.tmp_dir / f"stage-{os.getpid()}-{threading.get_ident()}-{uuid.uuid4().hex[:12]}{suffix}"

    def publish_file(self, staging: Path, dest: Path, fsync_dir: bool = True) -> Path:
        """同文件系统内原子 rename 发布; 目标已存在时 os.replace 原子覆盖。"""
        dest.parent.mkdir(parents=True, exist_ok=True)
        os.replace(staging, dest)
        if fsync_dir:
            self._fsync_dir(dest.parent)
        return dest

    @staticmethod
    def _fsync_dir(d: Path) -> None:
        try:
            fd = os.open(str(d), os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        except OSError:
            # 某些文件系统不支持目录 fsync; rename 本身在本地 POSIX 上仍原子
            pass

    def write_manifest_dict(self, kind: str, manifest_id: str, data: dict[str, Any]) -> Path:
        if kind == "base":
            dest = self.manifest_base_dir / f"{manifest_id}.json"
        elif kind == "patch":
            dest = self.manifest_patch_dir / f"{manifest_id}.json"
        else:
            raise ValueError(kind)
        self.ensure_dirs()
        tmp = self.staging_path(".json.tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2, sort_keys=True)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, dest)
        self._fsync_dir(dest.parent)
        return dest

    def read_base_manifest(self, version: str) -> BaseManifest:
        p = self.base_manifest_path(version)
        if not p.exists():
            raise ManifestError(f"基座 {version!r} 的清单不存在: {p}")
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as e:
            raise ManifestError(f"基座清单损坏 {p}: {e}") from e
        return BaseManifest.from_dict(data)

    def read_patch_manifest(self, patch_id: str) -> PatchManifest:
        p = self.patch_manifest_path(patch_id)
        if not p.exists():
            raise ManifestError(f"补丁 {patch_id!r} 的清单不存在: {p}")
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as e:
            raise ManifestError(f"补丁清单损坏 {p}: {e}") from e
        return PatchManifest.from_dict(data)

    def list_base_versions(self) -> list[str]:
        if not self.manifest_base_dir.exists():
            return []
        return sorted(p.stem.removeprefix("base-") for p in self.manifest_base_dir.glob("base-*.json"))

    def list_patch_ids(self) -> list[str]:
        if not self.manifest_patch_dir.exists():
            return []
        return sorted(p.stem for p in self.manifest_patch_dir.glob("*.json"))

    # ------------------------------------------------------------ build helpers
    def publish_base_weights(self, version: str, tensors: dict[str, np.ndarray],
                             arch: dict[str, Any], note: str = "") -> BaseManifest:
        """训练/构建侧使用: 写暂存权重 -> 计算哈希 -> 原子发布数据与清单。"""
        self.ensure_dirs()
        dest = self.base_path(version)
        staging = self.staging_path(".wb.tmp")
        header = write_weight_file(staging, tensors, extra={"arch": arch})
        digest = sha256_file(staging)
        size = staging.stat().st_size
        self.publish_file(staging, dest)
        manifest = BaseManifest(
            id=f"base-{version}", version=version, file=self.rel(dest),
            sha256=digest, size=size,
            tensors=[__import__("hotbase.format", fromlist=["TensorSpec"]).TensorSpec(
                name=t["name"], dtype=t["dtype"], shape=tuple(t["shape"])) for t in header["tensors"]],
            arch=arch, note=note,
        )
        self.write_manifest_dict("base", manifest.id, manifest.to_dict())
        return manifest

    def publish_patch_weights(self, patch_id: str, declares_base: str,
                              tensors: dict[str, np.ndarray],
                              targets: list[Any], note: str = "") -> PatchManifest:
        self.ensure_dirs()
        dest = self.patch_path(patch_id)
        staging = self.staging_path(".wp.tmp")
        header = write_weight_file(staging, tensors)
        digest = sha256_file(staging)
        size = staging.stat().st_size
        self.publish_file(staging, dest)
        from .format import TensorSpec

        manifest = PatchManifest(
            id=patch_id, declares_base=declares_base, file=self.rel(dest),
            sha256=digest, size=size,
            targets=targets,
            tensors=[TensorSpec(name=t["name"], dtype=t["dtype"], shape=tuple(t["shape"]))
                     for t in header["tensors"]],
            note=note,
        )
        self.write_manifest_dict("patch", patch_id, manifest.to_dict())
        return manifest

    # -------------------------------------------------------------- load path
    def _resolve(self, rel_path: str) -> Path:
        p = Path(rel_path)
        return p if p.is_absolute() else self.root / p

    def verify_base(self, m: BaseManifest) -> None:
        verify_container_against_manifest(
            self._resolve(m.file), m.tensors, expected_size=m.size, expected_sha256=m.sha256)

    def verify_patch(self, m: PatchManifest, base: BaseManifest | None = None) -> None:
        verify_container_against_manifest(
            self._resolve(m.file), m.tensors, expected_size=m.size, expected_sha256=m.sha256)
        if base is not None:
            assert_compatible(m, base)

    def load_base_generation(self, version_or_manifest: str | BaseManifest,
                             verify: bool = True) -> BaseGeneration:
        if isinstance(version_or_manifest, str):
            m = self.read_base_manifest(version_or_manifest)
        else:
            m = version_or_manifest
        path = self._resolve(m.file)
        if verify:
            verify_container_against_manifest(
                path, m.tensors, expected_size=m.size, expected_sha256=m.sha256)
        header, data_start = read_weight_header(path)
        f = open(path, "rb")
        try:
            mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        finally:
            f.close()
        tensors: dict[str, np.ndarray] = {}
        for ent in header["tensors"]:
            offset = data_start + int(ent["offset"])
            count = int(ent["nbytes"]) // 4
            arr = np.frombuffer(mm, dtype=np.float32, count=count, offset=offset)
            tensors[ent["name"]] = arr.reshape(tuple(ent["shape"]))
        return BaseGeneration(manifest=m, mm=mm, data_start=data_start, tensors=tensors)

    def load_patch_generation(self, patch_id_or_manifest: str | PatchManifest,
                              base: BaseManifest | BaseGeneration | None = None,
                              verify: bool = True) -> PatchGeneration:
        if isinstance(patch_id_or_manifest, str):
            pm = self.read_patch_manifest(patch_id_or_manifest)
        else:
            pm = patch_id_or_manifest
        bm = base.manifest if isinstance(base, BaseGeneration) else base
        path = self._resolve(pm.file)
        if verify:
            verify_container_against_manifest(
                path, pm.tensors, expected_size=pm.size, expected_sha256=pm.sha256)
            if bm is not None:
                assert_compatible(pm, bm)
        header, data_start = read_weight_header(path)
        f = open(path, "rb")
        try:
            mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        finally:
            f.close()
        views: dict[str, np.ndarray] = {}
        for ent in header["tensors"]:
            offset = data_start + int(ent["offset"])
            count = int(ent["nbytes"]) // 4
            views[ent["name"]] = np.frombuffer(mm, dtype=np.float32, count=count,
                                               offset=offset).reshape(tuple(ent["shape"]))
        lora: dict[str, dict[str, Any]] = {}
        for tgt in pm.targets:
            lora[tgt.base_tensor] = {
                "A": views[tgt.a_tensor],
                "B": views[tgt.b_tensor],
                "scale": tgt.scale,
            }
        return PatchGeneration(manifest=pm, mm=mm, data_start=data_start,
                               views=views, lora=lora)

    def verify_bundle_without_mapping(self, base_version: str,
                                       patch_ids: list[str]) -> tuple[BaseManifest, list[PatchManifest]]:
        """分时接管路径使用: 只做流式校验 (不建立 mmap), 确保坏新包在屏障之前被拒。"""
        bm = self.read_base_manifest(base_version)
        self.verify_base(bm)
        pms = []
        for pid in patch_ids:
            pm = self.read_patch_manifest(pid)
            self.verify_patch(pm, bm)
            pms.append(pm)
        return bm, pms
