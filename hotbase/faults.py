"""故障注入: 在 store 中制造三类 "坏新文件", 用于验证加载失败时旧版继续服务。

  1. corrupt_patch  : 已发布补丁的文件字节被损坏 (清单哈希仍是好文件的) -> sha256 拒绝
  2. partial_base   : 新基座文件只写了一部分 (崩溃的写入方) -> size/截断/哈希拒绝
  3. wrong_version  : 补丁文件完好但清单声明了不匹配的基座版本 -> 兼容性门禁拒绝

所有故障产物都放在正式 store 目录下 (模拟真实发布目录里的坏文件),
加载它们的尝试必须失败; 运行时中已发布的旧代不受任何影响。
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from .format import sha256_file
from .store import WeightStore


def _write_manifest(store: WeightStore, kind: str, manifest_id: str, data: dict) -> Path:
    return store.write_manifest_dict(kind, manifest_id, data)


def corrupt_patch(store: WeightStore, src_patch_id: str = "poetry-1",
                   fault_id: str = "broken-1", flip_bytes: int = 96) -> dict:
    """复制一个好补丁并翻转数据区若干字节, 但清单保留好文件的哈希/大小。"""
    src_pm = store.read_patch_manifest(src_patch_id)
    src_file = store._resolve(src_pm.file)
    dst_file = store.patch_path(fault_id)
    raw = bytearray(src_file.read_bytes())
    # 在数据区中部翻转 (跳过文件头), 保证 magic/header 仍可解析而张量数据损坏
    start = min(len(raw) // 2, len(raw) - flip_bytes - 16)
    for i in range(start, start + flip_bytes):
        raw[i] ^= 0xFF
    dst_file.write_bytes(bytes(raw))
    dst_file.flush() if hasattr(dst_file, "flush") else None

    manifest = json.loads(json.dumps(src_pm.to_dict()))
    manifest["id"] = fault_id
    manifest["file"] = store.rel(dst_file)
    # 故意保留 src 的 sha256/size (真实场景: 清单已发布, 文件事后损坏/同步不全)
    manifest["note"] = f"故障注入: {src_patch_id} 的损坏副本 (字节翻转 {flip_bytes})"
    mp = _write_manifest(store, "patch", fault_id, manifest)
    return {"fault_id": fault_id, "file": str(dst_file), "manifest": str(mp),
            "expected": "sha256 IntegrityError", "declares_base": src_pm.declares_base}


def partial_base(store: WeightStore, template_version: str = "2.0.0",
                 fault_version: str = "2.1.0", fraction: float = 0.35) -> dict:
    """模拟新基座写了 fraction 就崩溃: 目标文件是完整模板的前缀, 清单声明完整大小/哈希。"""
    tm = store.read_base_manifest(template_version)
    template = store._resolve(tm.file)
    full = template.read_bytes()
    cut = int(len(full) * fraction)
    dst_file = store.base_path(fault_version)
    dst_file.parent.mkdir(parents=True, exist_ok=True)
    with open(dst_file, "wb") as f:
        f.write(full[:cut])
        f.flush()
        import os
        os.fsync(f.fileno())

    manifest = {
        "kind": "base", "id": f"base-{fault_version}", "version": fault_version,
        "file": store.rel(dst_file),
        # 清单描述的是 "应该完整发布" 的文件: 大小/哈希借用同结构模板
        "sha256": tm.sha256, "size": tm.size,
        "tensors": [t.to_dict() for t in tm.tensors],
        "arch": tm.arch,
        "note": f"故障注入: 写入到 {fraction:.0%} 时进程崩溃的半截新基座",
        "manifest_version": 1,
    }
    mp = _write_manifest(store, "base", f"base-{fault_version}", manifest)
    return {"fault_version": fault_version, "file": str(dst_file), "manifest": str(mp),
            "actual_size": dst_file.stat().st_size, "declared_size": tm.size,
            "expected": "size/Truncated IntegrityError"}


def wrong_version_patch(store: WeightStore, src_patch_id: str = "math-1",
                        fault_id: str = "wrongver-1", declares: str = "9.9.9") -> dict:
    """补丁文件本身完好 (哈希自洽), 但清单声明了不存在/不匹配的基座版本。"""
    src_pm = store.read_patch_manifest(src_patch_id)
    src_file = store._resolve(src_pm.file)
    dst_file = store.patch_path(fault_id)
    shutil.copyfile(src_file, dst_file)
    digest = sha256_file(dst_file)
    manifest = src_pm.to_dict()
    manifest["id"] = fault_id
    manifest["declares_base"] = declares
    manifest["file"] = store.rel(dst_file)
    manifest["sha256"] = digest
    manifest["size"] = dst_file.stat().st_size
    manifest["note"] = f"故障注入: 补丁错误声明兼容基座 {declares}"
    mp = _write_manifest(store, "patch", fault_id, manifest)
    return {"fault_id": fault_id, "file": str(dst_file), "manifest": str(mp),
            "declares": declares, "expected": "CompatibilityError"}


def shape_mismatch_patch(store: WeightStore, src_patch_id: str = "poetry-1",
                         fault_id: str = "shapebad-1", tampered_rank: int = 16) -> dict:
    """补丁文件完好、哈希自洽、声明的基座版本也存在, 但清单里 LoRA 秩/形状被篡改。

    兼容性门禁的形状校验必须拒绝它 (CompatibilityError), 防止 "看起来版本对、
    张量结构却对不上" 的补丁被加载。
    """
    src_pm = store.read_patch_manifest(src_patch_id)
    src_file = store._resolve(src_pm.file)
    dst_file = store.patch_path(fault_id)
    shutil.copyfile(src_file, dst_file)
    digest = sha256_file(dst_file)
    manifest = src_pm.to_dict()
    manifest["id"] = fault_id
    manifest["file"] = store.rel(dst_file)
    manifest["sha256"] = digest
    manifest["size"] = dst_file.stat().st_size
    # 篡改目标秩, 但张量规格 (来自真实文件) 仍是 rank=8 的形状 -> 形状校验失败
    for t in manifest["targets"]:
        t["rank"] = tampered_rank
    manifest["note"] = f"故障注入: 清单 LoRA rank 被篡改为 {tampered_rank}, 与文件张量形状不符"
    mp = _write_manifest(store, "patch", fault_id, manifest)
    return {"fault_id": fault_id, "file": str(dst_file), "manifest": str(mp),
            "tampered_rank": tampered_rank, "expected": "CompatibilityError (张量形状)"}


def missing_base_manifest(store: WeightStore, fault_version: str = "3.0.0-draft") -> dict:
    """模拟新基座数据文件已拷贝但清单尚未原子发布 (加载者找不到清单)。"""
    tm = store.read_base_manifest("2.0.0")
    src = store._resolve(tm.file)
    dst = store.base_path(fault_version)
    shutil.copyfile(src, dst)
    return {"fault_version": fault_version, "file": str(dst),
            "expected": "ManifestError (清单不存在)"}
