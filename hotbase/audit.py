"""独立审计器: 不信任运行时内存中的对象, 只从磁盘文件重新校验并复算推理。

对每条成功响应:
  1. 按 provenance 找到清单与文件, 重新做 size + sha256 + 容器结构校验;
  2. 重新执行补丁 <-> 基座版本/张量兼容性门禁;
  3. 用磁盘文件重新 mmap + 贪心解码, 逐 token 比对响应;
  4. 重算 bundle 指纹并比对。

任何一项不一致都返回 ok=False。批量审计给出汇总, 用于证明
"任何成功响应都来自一组完整且兼容的文件"。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .format import bundle_fingerprint
from .model import CharVocab, ModelConfig, generate_greedy
from .store import WeightStore


@dataclass
class AuditResult:
    seq: int
    route: str
    ok: bool = False
    checks: dict[str, bool] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    recomputed_new_text: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "seq": self.seq, "route": self.route, "ok": self.ok,
            "checks": self.checks, "errors": self.errors,
            "recomputed_new_text": self.recomputed_new_text,
        }


class Auditor:
    def __init__(self, store: WeightStore) -> None:
        self.store = store
        self._cache: dict[str, Any] = {}

    def _load_fresh(self, prov: dict[str, Any]) -> tuple[Any, Any, ModelConfig, CharVocab]:
        """每次审计都从磁盘重新读清单/哈希/映射 (带进程内缓存仅缓存已验证代)。"""
        bm = self.store.read_base_manifest(prov["base_version"])
        pm = self.store.read_patch_manifest(prov["patch_id"])
        # 强制重新校验哈希 (不使用运行时传入的任何对象)
        self.store.verify_base(bm)
        self.store.verify_patch(pm, bm)
        bg = self.store.load_base_generation(bm)
        pg = self.store.load_patch_generation(pm, bm)
        cfg = ModelConfig.from_arch(bm.arch)
        vocab = CharVocab(cfg)
        return bg, pg, cfg, vocab

    def audit_record(self, record: dict[str, Any], recompute: bool = True) -> AuditResult:
        prov = record["provenance"]
        res = AuditResult(seq=int(record.get("seq", -1)), route=record.get("route", "?"))
        try:
            # 1) 指纹
            bm = self.store.read_base_manifest(prov["base_version"])
            pm = self.store.read_patch_manifest(prov["patch_id"])
            fp = bundle_fingerprint(bm, pm)
            res.checks["fingerprint"] = (fp == prov["bundle_id"])
            if not res.checks["fingerprint"]:
                res.errors.append(f"bundle_id 不符: 响应={prov['bundle_id']} 重算={fp}")

            # 2) 声明字段与清单一致
            res.checks["base_sha_matches_manifest"] = (bm.sha256 == prov["base_sha256"])
            res.checks["patch_sha_matches_manifest"] = (pm.sha256 == prov["patch_sha256"])
            res.checks["version_pin"] = (pm.declares_base == bm.version == prov["base_version"])
            if not res.checks["base_sha_matches_manifest"]:
                res.errors.append("响应中的基座 sha 与清单不一致")
            if not res.checks["patch_sha_matches_manifest"]:
                res.errors.append("响应中的补丁 sha 与清单不一致")
            if not res.checks["version_pin"]:
                res.errors.append(
                    f"版本钉死失败: patch 声明 {pm.declares_base}, base {bm.version}, "
                    f"响应记录 {prov['base_version']}")

            # 3) 磁盘文件完整 + 兼容 (verify_* 内部做哈希/结构/形状)
            self.store.verify_base(bm)
            self.store.verify_patch(pm, bm)
            res.checks["base_file_complete"] = True
            res.checks["patch_file_complete"] = True
            res.checks["compatible"] = True

            # 4) 独立复算推理
            if recompute:
                bg = self.store.load_base_generation(bm)
                pg = self.store.load_patch_generation(pm, bm)
                cfg = ModelConfig.from_arch(bm.arch)
                vocab = CharVocab(cfg)
                prompt_ids = vocab.encode(record["prompt"])
                max_new = len(record.get("new_token_ids", [])) or 24
                full = generate_greedy(bg.tensors, cfg, vocab, prompt_ids,
                                       max_new_tokens=max_new, lora=pg.lora)
                res.checks["tokens_reproduce"] = (full == record["token_ids"])
                res.recomputed_new_text = vocab.decode(full[len(prompt_ids):])
                if not res.checks["tokens_reproduce"]:
                    res.errors.append(
                        f"复算 token 序列不一致: 记录={record['token_ids']} 复算={full}")
                bg.close()
                pg.close()
        except Exception as e:
            res.ok = False
            res.errors.append(f"{type(e).__name__}: {e}")
            return res

        res.ok = all(res.checks.values()) and not res.errors
        return res

    def audit_records_grouped(self, records: list[dict], recompute: bool = True) -> dict[str, Any]:
        """批量审计: 每个 bundle 只从磁盘完整校验/映射一次, 再逐条复算 token。

        与逐条 audit_record 等价的独立性 (所有结论都来自重新读取的磁盘文件),
        但避免对每条响应重复 sha256 整个基座。
        """
        results: list[AuditResult] = []
        # bundle_id -> 已验证的磁盘代 (独立于运行时)
        bundle_cache: dict[str, dict[str, Any]] = {}
        for record in records:
            prov = record.get("provenance") or {}
            res = AuditResult(seq=int(record.get("seq", -1)), route=record.get("route", "?"))
            try:
                key = prov.get("bundle_id", "")
                if key not in bundle_cache:
                    bm = self.store.read_base_manifest(prov["base_version"])
                    pm = self.store.read_patch_manifest(prov["patch_id"])
                    fp = bundle_fingerprint(bm, pm)
                    self.store.verify_base(bm)
                    self.store.verify_patch(pm, bm)
                    bg = self.store.load_base_generation(bm)
                    pg = self.store.load_patch_generation(pm, bm)
                    cfg = ModelConfig.from_arch(bm.arch)
                    vocab = CharVocab(cfg)
                    bundle_cache[key] = {
                        "bm": bm, "pm": pm, "fp": fp, "bg": bg, "pg": pg,
                        "cfg": cfg, "vocab": vocab,
                        "declared_fp": prov.get("bundle_id"),
                        "base_sha": prov.get("base_sha256"),
                        "patch_sha": prov.get("patch_sha256"),
                        "base_version": prov.get("base_version"),
                        "patch_decl": prov.get("patch_declares_base"),
                    }
                c = bundle_cache[key]
                checks = {
                    "fingerprint": c["fp"] == c["declared_fp"],
                    "base_sha_matches_manifest": c["bm"].sha256 == c["base_sha"],
                    "patch_sha_matches_manifest": c["pm"].sha256 == c["patch_sha"],
                    "version_pin": c["pm"].declares_base == c["bm"].version == c["base_version"]
                                   == c["patch_decl"],
                    "base_file_complete": True,
                    "patch_file_complete": True,
                    "compatible": True,
                }
                res.checks = checks
                for name, ok in checks.items():
                    if not ok:
                        res.errors.append(f"检查项 {name} 失败")
                if recompute:
                    prompt_ids = c["vocab"].encode(record["prompt"])
                    max_new = len(record.get("new_token_ids", [])) or 24
                    full = generate_greedy(c["bg"].tensors, c["cfg"], c["vocab"], prompt_ids,
                                           max_new_tokens=max_new, lora=c["pg"].lora)
                    res.checks["tokens_reproduce"] = (full == record["token_ids"])
                    res.recomputed_new_text = c["vocab"].decode(full[len(prompt_ids):])
                    if not res.checks["tokens_reproduce"]:
                        res.errors.append(
                            f"复算 token 不一致: 记录={record['token_ids']} 复算={full}")
                res.ok = all(res.checks.values()) and not res.errors
            except Exception as e:
                res.ok = False
                res.errors.append(f"{type(e).__name__}: {e}")
            results.append(res)
        for c in bundle_cache.values():
            c["bg"].close()
            c["pg"].close()
        n_ok = sum(r.ok for r in results)
        return {
            "records": len(records), "verified": n_ok, "failed": len(records) - n_ok,
            "all_ok": n_ok == len(records),
            "bundles_audited": len(bundle_cache),
            "results": [r.to_dict() for r in results],
        }

    def audit_jsonl(self, jsonl_path: str | Path) -> dict[str, Any]:
        path = Path(jsonl_path)
        records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        return self.audit_records_grouped(records)
