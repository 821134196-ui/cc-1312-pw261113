"""权重容器格式、清单模型与兼容性规则。

HBW1 (HotBase Weight v1) 二进制布局::

    [0:8]   magic   = b"HOTBASE1"
    [8:12]  header_len : uint32 LE
    [12:12+header_len]  header : UTF-8 JSON
    其后    data 区: 每个张量按 header.tensors[*].offset 存放连续 float32 字节,
                    offset 相对于 data 区起点, 并按 64 字节对齐。

清单 (manifest) 是独立的小 JSON 文件, 通过同目录临时文件 + os.replace 原子发布。
清单记录整个权重文件的 sha256 / size 与张量规格; 加载时必须逐字节复核。
"""

from __future__ import annotations

import hashlib
import json
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

MAGIC = b"HOTBASE1"
HEADER_FIXED = 8 + 4  # magic + header_len
ALIGN = 64
FORMAT_VERSION = "hotbase-weight/1"
MANIFEST_VERSION = 1


class IntegrityError(RuntimeError):
    """文件不完整 / 校验失败 / 结构不符。"""


class ManifestError(IntegrityError):
    """清单缺失或格式错误。"""


class CompatibilityError(IntegrityError):
    """补丁声明的基座版本 / 张量结构与基座不匹配。"""


# --------------------------------------------------------------------------- #
# 哈希与规范化指纹
# --------------------------------------------------------------------------- #

def sha256_file(path: str | Path, bufsize: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(bufsize)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical_json(obj: Any) -> bytes:
    """确定性 JSON 编码, 用于 bundle 指纹。"""
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def bundle_fingerprint(base: "BaseManifest", patch: "PatchManifest | None") -> str:
    payload = {
        "manifest_version": MANIFEST_VERSION,
        "base": {
            "kind": "base",
            "id": base.id,
            "version": base.version,
            "file": base.file,
            "sha256": base.sha256,
            "size": base.size,
        },
    }
    if patch is not None:
        payload["patch"] = {
            "kind": "patch",
            "id": patch.id,
            "declares_base": patch.declares_base,
            "file": patch.file,
            "sha256": patch.sha256,
            "size": patch.size,
        }
    return hashlib.sha256(canonical_json(payload)).hexdigest()[:20]


# --------------------------------------------------------------------------- #
# HBW1 容器读写
# --------------------------------------------------------------------------- #

def _align(n: int, a: int = ALIGN) -> int:
    return (n + a - 1) // a * a


def build_weight_header(tensors: dict[str, "Any"], extra: dict[str, Any] | None = None) -> dict[str, Any]:
    """根据 {name: np.ndarray(float32)} 构造 header, 分配对齐偏移。"""
    entries: list[dict[str, Any]] = []
    cursor = 0
    for name, arr in tensors.items():
        if arr.dtype != __import__("numpy").float32:
            raise ValueError(f"tensor {name!r} dtype 必须是 float32, 实际 {arr.dtype}")
        arr = arr.contiguous() if hasattr(arr, "contiguous") else arr
        nbytes = int(arr.nbytes)
        offset = _align(cursor)
        entries.append(
            {
                "name": name,
                "dtype": "float32",
                "shape": [int(d) for d in arr.shape],
                "offset": offset,
                "nbytes": nbytes,
            }
        )
        cursor = offset + nbytes
    header: dict[str, Any] = {
        "format": FORMAT_VERSION,
        "tensor_dtype": "float32",
        "data_size": _align(cursor),
        "tensors": entries,
    }
    if extra:
        header.update(extra)
    return header


def write_weight_file(path: str | Path, tensors: dict[str, "Any"], extra: dict[str, Any] | None = None,
                      fsync: bool = True) -> dict[str, Any]:
    """把张量字典写成 HBW1 文件 (调用方负责传入暂存路径)。返回 header。"""
    import numpy as np

    path = Path(path)
    header = build_weight_header(tensors, extra)
    header_bytes = json.dumps(header, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<I", len(header_bytes)))
        f.write(header_bytes)
        data_start = HEADER_FIXED + len(header_bytes)
        # 数据区按 header.data_size 对齐填充
        f.seek(data_start)
        written = 0
        for entry in header["tensors"]:
            f.seek(data_start + entry["offset"])
            arr = np.ascontiguousarray(tensors[entry["name"]], dtype=np.float32)
            if arr.nbytes != entry["nbytes"]:
                raise AssertionError("tensor nbytes mismatch")
            f.write(arr.tobytes())
            written += entry["nbytes"]
        # 填充到 data_size, 使布局与 header 一致
        end = data_start + header["data_size"]
        f.truncate(end)
        if fsync:
            f.flush()
            os_fsync(f.fileno())
    return header


def os_fsync(fd: int) -> None:
    import os

    os.fsync(fd)


def read_weight_header(path: str | Path) -> tuple[dict[str, Any], int]:
    """只读取头部, 返回 (header, data_start)。不映射数据区。"""
    with open(path, "rb") as f:
        magic = f.read(len(MAGIC))
        if magic != MAGIC:
            raise IntegrityError(f"{path}: 不是合法的 HBW1 权重文件 (magic 不匹配)")
        raw_len = f.read(4)
        if len(raw_len) < 4:
            raise IntegrityError(f"{path}: 文件过短, 缺少 header_len")
        (header_len,) = struct.unpack("<I", raw_len)
        if header_len <= 0 or header_len > 64 * 1024 * 1024:
            raise IntegrityError(f"{path}: header_len 非法: {header_len}")
        header_bytes = f.read(header_len)
        if len(header_bytes) != header_len:
            raise IntegrityError(f"{path}: header 被截断 (期望 {header_len} 字节, 实得 {len(header_bytes)})")
        try:
            header = json.loads(header_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as e:
            raise IntegrityError(f"{path}: header JSON 损坏: {e}") from e
    if header.get("format") != FORMAT_VERSION:
        raise IntegrityError(f"{path}: 不支持的容器格式 {header.get('format')!r}")
    return header, HEADER_FIXED + header_len


def tensor_index(header: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {t["name"]: t for t in header["tensors"]}


# --------------------------------------------------------------------------- #
# 清单
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class TensorSpec:
    name: str
    dtype: str
    shape: tuple[int, ...]

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "TensorSpec":
        return cls(name=d["name"], dtype=d.get("dtype", "float32"), shape=tuple(d["shape"]))

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "dtype": self.dtype, "shape": list(self.shape)}


@dataclass
class BaseManifest:
    id: str                # 例如 "base-1.0.0"
    version: str           # 例如 "1.0.0"
    file: str              # 相对 store 根的路径, 例如 "bases/base-1.0.0.wb"
    sha256: str
    size: int
    tensors: list[TensorSpec] = field(default_factory=list)
    arch: dict[str, Any] = field(default_factory=dict)
    note: str = ""
    kind: str = "base"

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "BaseManifest":
        if d.get("kind") != "base":
            raise ManifestError(f"期望 base 清单, 得到 kind={d.get('kind')!r}")
        return cls(
            id=d["id"], version=d["version"], file=d["file"],
            sha256=d["sha256"], size=int(d["size"]),
            tensors=[TensorSpec.from_dict(t) for t in d.get("tensors", [])],
            arch=d.get("arch", {}), note=d.get("note", ""),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind, "id": self.id, "version": self.version,
            "file": self.file, "sha256": self.sha256, "size": self.size,
            "tensors": [t.to_dict() for t in self.tensors],
            "arch": self.arch, "note": self.note,
            "manifest_version": MANIFEST_VERSION,
        }


@dataclass
class LoRATarget:
    base_tensor: str   # 基座中被补丁修改的张量名, 如 "layers.0.weight"
    a_tensor: str      # 补丁文件中 A 矩阵 (r, in)
    b_tensor: str      # 补丁文件中 B 矩阵 (out, r)
    rank: int
    scale: float = 1.0

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "LoRATarget":
        return cls(
            base_tensor=d["base_tensor"], a_tensor=d["a_tensor"], b_tensor=d["b_tensor"],
            rank=int(d["rank"]), scale=float(d.get("scale", 1.0)),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "base_tensor": self.base_tensor, "a_tensor": self.a_tensor,
            "b_tensor": self.b_tensor, "rank": self.rank, "scale": self.scale,
        }


@dataclass
class PatchManifest:
    id: str                       # 例如 "poetry-1"
    declares_base: str            # 声明兼容的基座版本 (精确匹配), 例如 "1.0.0"
    file: str                     # 相对 store 根, 例如 "patches/poetry-1.wp"
    sha256: str
    size: int
    patch_format: str = "lora/1"
    targets: list[LoRATarget] = field(default_factory=list)
    tensors: list[TensorSpec] = field(default_factory=list)
    note: str = ""
    kind: str = "patch"

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "PatchManifest":
        if d.get("kind") != "patch":
            raise ManifestError(f"期望 patch 清单, 得到 kind={d.get('kind')!r}")
        if d.get("patch_format") != "lora/1":
            raise ManifestError(f"不支持的补丁格式 {d.get('patch_format')!r}")
        return cls(
            id=d["id"], declares_base=d["declares_base"], file=d["file"],
            sha256=d["sha256"], size=int(d["size"]),
            patch_format=d.get("patch_format", "lora/1"),
            targets=[LoRATarget.from_dict(t) for t in d.get("targets", [])],
            tensors=[TensorSpec.from_dict(t) for t in d.get("tensors", [])],
            note=d.get("note", ""),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind, "id": self.id, "declares_base": self.declares_base,
            "patch_format": self.patch_format, "file": self.file,
            "sha256": self.sha256, "size": self.size,
            "targets": [t.to_dict() for t in self.targets],
            "tensors": [t.to_dict() for t in self.tensors],
            "note": self.note, "manifest_version": MANIFEST_VERSION,
        }


# --------------------------------------------------------------------------- #
# 兼容性规则: 补丁只能搭配声明的基座版本, 且张量结构必须对得上
# --------------------------------------------------------------------------- #

def assert_compatible(patch: PatchManifest, base: BaseManifest) -> None:
    if patch.declares_base != base.version:
        raise CompatibilityError(
            f"补丁 {patch.id!r} 声明只兼容基座版本 {patch.declares_base!r}, "
            f"但当前基座是 {base.version!r} (base id={base.id!r}); 拒绝搭配"
        )
    base_specs = {t.name: t for t in base.tensors}
    patch_specs = {t.name: t for t in patch.tensors}
    if not patch.targets:
        raise CompatibilityError(f"补丁 {patch.id!r} 没有声明任何目标张量")
    for tgt in patch.targets:
        bs = base_specs.get(tgt.base_tensor)
        if bs is None:
            raise CompatibilityError(
                f"补丁 {patch.id!r} 的目标张量 {tgt.base_tensor!r} 不存在于基座 {base.version!r}"
            )
        if len(bs.shape) != 2:
            raise CompatibilityError(f"目标基座张量 {tgt.base_tensor!r} 不是二维矩阵: {bs.shape}")
        out_f, in_f = bs.shape
        a_spec = patch_specs.get(tgt.a_tensor)
        b_spec = patch_specs.get(tgt.b_tensor)
        if a_spec is None or b_spec is None:
            raise CompatibilityError(f"补丁 {patch.id!r} 缺少 LoRA 张量 {tgt.a_tensor!r}/{tgt.b_tensor!r}")
        if tuple(a_spec.shape) != (tgt.rank, in_f):
            raise CompatibilityError(
                f"补丁 {patch.id!r} 的 {tgt.a_tensor} 形状 {a_spec.shape} 与目标 "
                f"{tgt.base_tensor} ({out_f},{in_f}) + rank={tgt.rank} 不符, 期望 ({tgt.rank},{in_f})"
            )
        if tuple(b_spec.shape) != (out_f, tgt.rank):
            raise CompatibilityError(
                f"补丁 {patch.id!r} 的 {tgt.b_tensor} 形状 {b_spec.shape} 与目标 "
                f"{tgt.base_tensor} ({out_f},{in_f}) + rank={tgt.rank} 不符, 期望 ({out_f},{tgt.rank})"
            )


def verify_container_against_manifest(path: Path, manifest_tensors: Iterable[TensorSpec],
                                      expected_size: int | None = None,
                                      expected_sha256: str | None = None) -> dict[str, Any]:
    """对一个权重文件做完整完整性校验: 大小 -> sha256 -> 容器头/张量边界。

    任何一步失败都抛 IntegrityError。成功返回容器 header。
    """
    if not path.exists():
        raise IntegrityError(f"权重文件不存在: {path}")
    st = path.stat()
    if expected_size is not None and st.st_size != expected_size:
        raise IntegrityError(
            f"{path}: 文件大小 {st.st_size} != 清单声明 {expected_size} "
            f"(文件可能只写了一部分或被截断)"
        )
    if expected_sha256 is not None:
        actual = sha256_file(path)
        if actual != expected_sha256:
            raise IntegrityError(
                f"{path}: sha256 校验失败\n  期望 {expected_sha256}\n  实际 {actual} "
                f"(文件损坏或内容不完整)"
            )
    header, data_start = read_weight_header(path)
    idx = tensor_index(header)
    for spec in manifest_tensors:
        ent = idx.get(spec.name)
        if ent is None:
            raise IntegrityError(f"{path}: 容器缺少清单声明的张量 {spec.name!r}")
        if ent["dtype"] != spec.dtype:
            raise IntegrityError(f"{path}: 张量 {spec.name!r} dtype {ent['dtype']} != {spec.dtype}")
        if tuple(ent["shape"]) != tuple(spec.shape):
            raise IntegrityError(
                f"{path}: 张量 {spec.name!r} 形状 {list(ent['shape'])} != 清单 {list(spec.shape)}"
            )
        end = data_start + int(ent["offset"]) + int(ent["nbytes"])
        if end > st.st_size:
            raise IntegrityError(f"{path}: 张量 {spec.name!r} 数据越界 (end={end} > size={st.st_size})")
    # 反向: 容器里的每个张量都应在清单中 (防止张冠李戴)
    manifest_names = {s.name for s in manifest_tensors}
    for name in idx:
        if name not in manifest_names:
            raise IntegrityError(f"{path}: 容器含未在清单声明的张量 {name!r}")
    return header
