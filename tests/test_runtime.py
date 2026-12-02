"""hotbase 运行时的离线单元测试 (合成小权重, 无需训练)。

运行: .venv/bin/python -m unittest discover -s tests -v
"""

from __future__ import annotations

import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from hotbase import faults  # noqa: E402
from hotbase.audit import Auditor  # noqa: E402
from hotbase.format import CompatibilityError, IntegrityError, assert_compatible  # noqa: E402
from hotbase.model import ModelConfig  # noqa: E402
from hotbase.runtime import HotBaseRuntime, TimeshareRuntime  # noqa: E402
from hotbase.store import WeightStore  # noqa: E402

VOCAB = ["<pad>", "<bos>", "<eos>"] + list("abcde .\n")
CFG = ModelConfig("char-mlp-v1", context=4, embed_dim=8, hidden=(16, 16),
                  vocab=tuple(VOCAB))
D_IN = CFG.context * CFG.embed_dim  # 32
DIMS = [D_IN, 16, 16, CFG.vocab_size]
TARGETS = ("layers.0.weight", "layers.1.weight", "layers.2.weight")
RANK = 4


def make_base_tensors(seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    t: dict[str, np.ndarray] = {
        "emb.weight": rng.normal(0, 0.1, (CFG.vocab_size, CFG.embed_dim)).astype(np.float32)}
    for i in range(3):
        fan_in, fan_out = DIMS[i], DIMS[i + 1]
        t[f"layers.{i}.weight"] = rng.normal(
            0, np.sqrt(2.0 / fan_in), (fan_out, fan_in)).astype(np.float32)
        t[f"layers.{i}.bias"] = np.zeros(fan_out, dtype=np.float32)
    return t


def make_patch_tensors(seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    t: dict[str, np.ndarray] = {}
    for i, tn in enumerate(TARGETS):
        out_f, in_f = DIMS[i + 1], DIMS[i]
        t[f"lora.{tn}.A"] = rng.normal(0, 0.05, (RANK, in_f)).astype(np.float32)
        t[f"lora.{tn}.B"] = np.zeros((out_f, RANK), dtype=np.float32)
    return t


def make_targets():
    from hotbase.format import LoRATarget

    return [LoRATarget(base_tensor=tn, a_tensor=f"lora.{tn}.A",
                       b_tensor=f"lora.{tn}.B", rank=RANK, scale=1.0)
            for tn in TARGETS]


class StoreFixture:
    def __init__(self, tmp: Path) -> None:
        self.tmp = tmp
        self.store = WeightStore(tmp / "store")
        self.store.ensure_dirs()
        self.arch = CFG.to_arch()
        self.b1 = self.store.publish_base_weights("1.0.0", make_base_tensors(1), arch=self.arch)
        self.b2 = self.store.publish_base_weights("2.0.0", make_base_tensors(2), arch=self.arch)
        self.p1a = self.store.publish_patch_weights("alpha-1", "1.0.0",
                                                    make_patch_tensors(10), make_targets())
        self.p1b = self.store.publish_patch_weights("beta-1", "1.0.0",
                                                    make_patch_tensors(11), make_targets())
        self.p2a = self.store.publish_patch_weights("alpha-2", "2.0.0",
                                                    make_patch_tensors(12), make_targets())


class TestRuntime(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.fx = StoreFixture(Path(self._td.name))
        self.store = self.fx.store

    def tearDown(self) -> None:
        self._td.cleanup()

    def test_deterministic_inference_and_audit(self) -> None:
        rt = HotBaseRuntime(self.store)
        rt.register_route("alpha", "alpha-1")
        r1 = rt.generate("alpha", "abc ", max_new_tokens=8)
        r2 = rt.generate("alpha", "abc ", max_new_tokens=8)
        self.assertEqual(r1.token_ids, r2.token_ids)  # 贪心确定性
        self.assertEqual(r1.provenance.base_version, "1.0.0")
        self.assertEqual(r1.provenance.patch_id, "alpha-1")
        self.assertTrue(r1.provenance.bundle_id)
        aud = Auditor(self.store)
        res = aud.audit_record(r1.to_record())
        self.assertTrue(res.ok, res.errors)

    def test_compatibility_version_gate(self) -> None:
        # 补丁 alpha-1 声明 1.0.0, 搭配 base 2.0.0 必须被门禁拒绝
        with self.assertRaises(CompatibilityError):
            assert_compatible(self.fx.p1a, self.fx.b2)
        # Timeshare 安装跨版本 bundle 同样拒绝
        ts = TimeshareRuntime(self.store)
        with self.assertRaises(CompatibilityError):
            ts.install("2.0.0", {"alpha": "alpha-1"})
        # 同版本可以安装
        ts.install("1.0.0", {"alpha": "alpha-1"})
        self.assertEqual(ts.mapped_base_version(), "1.0.0")

    def test_corrupt_and_partial_loads_leave_old_serving(self) -> None:
        rt = HotBaseRuntime(self.store)
        rt.register_route("alpha", "alpha-1")
        good = rt.generate("alpha", "abc ", max_new_tokens=6)

        faults.corrupt_patch(self.store, src_patch_id="alpha-1", fault_id="bad")
        with self.assertRaises(IntegrityError):
            rt.register_route("bad", "bad")

        faults.partial_base(self.store, template_version="1.0.0", fault_version="2.1.0")
        with self.assertRaises(IntegrityError):
            rt.load_base("2.1.0")

        faults.shape_mismatch_patch(self.store, src_patch_id="alpha-1", fault_id="shapebad")
        with self.assertRaises(CompatibilityError):
            rt.register_route("shapebad", "shapebad")

        # 旧路由全程可用, 且响应仍能通过独立审计
        again = rt.generate("alpha", "abc ", max_new_tokens=6)
        self.assertEqual(again.token_ids, good.token_ids)
        res = Auditor(self.store).audit_record(again.to_record())
        self.assertTrue(res.ok, res.errors)
        self.assertEqual(rt.route_names(), ["alpha"])

    def test_concurrent_traffic_and_loads(self) -> None:
        rt = HotBaseRuntime(self.store)
        rt.register_route("alpha", "alpha-1")
        rt.register_route("beta", "beta-1")
        records: list[dict] = []
        errors: list[dict] = []
        lock = threading.Lock()
        deadline = __import__("time").perf_counter() + 1.5

        def client(wid: int) -> None:
            i = 0
            prompts = ["abc ", "abd ", "abe "]
            while __import__("time").perf_counter() < deadline:
                route = "alpha" if wid % 2 == 0 else "beta"
                try:
                    r = rt.generate(route, prompts[i % len(prompts)], max_new_tokens=6,
                                    thread_id=wid)
                    with lock:
                        records.append(r.to_record())
                except Exception as e:  # pragma: no cover
                    with lock:
                        errors.append(str(e))
                i += 1

        def loader() -> None:
            faults.corrupt_patch(self.store, "alpha-1", "badc")
            faults.partial_base(self.store, "1.0.0", "2.1.0")
            for fn in (
                lambda: rt.register_route("badc", "badc"),
                lambda: rt.load_base("2.1.0"),
                lambda: rt.register_route("alpha2", "alpha-2"),
            ):
                try:
                    fn()
                except Exception:
                    pass

        ts = [threading.Thread(target=client, args=(w,)) for w in range(8)]
        lt = threading.Thread(target=loader)
        for t in ts:
            t.start()
        lt.start()
        for t in ts:
            t.join()
        lt.join()
        self.assertEqual(errors, [])
        self.assertGreater(len(records), 50)
        self.assertIn("alpha2", rt.route_names())
        report = Auditor(self.store).audit_records_grouped(records)
        self.assertTrue(report["all_ok"], [r for r in report["results"] if not r["ok"]][:3])

    def test_rcu_refcount_closes_after_drain(self) -> None:
        rt = HotBaseRuntime(self.store)
        route = rt.register_route("alpha", "alpha-1")
        base_gen = rt._bases["1.0.0"]
        gset = route.gset
        gset.acquire()  # 模拟一个在途请求句柄
        rt.unregister_route("alpha")
        self.assertFalse(base_gen.is_closed)  # 句柄未释放, 映射保活
        gset.release()
        # set 已退役且句柄归零 -> set 关闭并释放 base 引用; 但 runtime 缓存仍持有代
        self.assertFalse(base_gen.is_closed)
        rt.retire_base("1.0.0")
        self.assertTrue(base_gen.is_closed)  # 最后一个引用释放 -> unmap

    def test_timeshare_takeover_releases_old_mapping(self) -> None:
        ts = TimeshareRuntime(self.store)
        ts.install("1.0.0", {"alpha": "alpha-1", "beta": "beta-1"})
        old_base = ts._bundle.base
        r = ts.generate("alpha", "abc ", max_new_tokens=6)
        self.assertEqual(r.provenance.base_version, "1.0.0")

        # 坏接管 (跨版本) 被拒, 旧槽位继续
        ok, err, _ = ts.try_takeover("2.0.0", {"alpha": "alpha-1"})
        self.assertFalse(ok)
        self.assertIn("CompatibilityError", err)
        self.assertEqual(ts.mapped_base_version(), "1.0.0")
        self.assertTrue(ts.generate("alpha", "abc ", max_new_tokens=6).provenance
                        .base_version == "1.0.0")

        info = ts.takeover("2.0.0", {"alpha": "alpha-2"})
        self.assertGreater(info["total_ms"], 0)
        self.assertEqual(ts.mapped_base_version(), "2.0.0")
        self.assertTrue(old_base.is_closed)  # 旧映射已在屏障内解除
        r2 = ts.generate("alpha", "abc ", max_new_tokens=6)
        self.assertEqual(r2.provenance.base_version, "2.0.0")
        res = Auditor(self.store).audit_record(r2.to_record())
        self.assertTrue(res.ok, res.errors)

    def test_audit_detects_post_hoc_corruption(self) -> None:
        rt = HotBaseRuntime(self.store)
        rt.register_route("alpha", "alpha-1")
        rec = rt.generate("alpha", "abc ", max_new_tokens=6).to_record()
        # 响应之后文件被损坏 (模拟磁盘位腐烂)
        p = self.store._resolve(self.fx.p1a.file)
        raw = bytearray(p.read_bytes())
        raw[len(raw) // 2] ^= 0xFF
        p.write_bytes(bytes(raw))
        res = Auditor(self.store).audit_record(rec)
        self.assertFalse(res.ok)
        self.assertTrue(any("sha256" in e for e in res.errors))


if __name__ == "__main__":
    unittest.main(verbosity=2)
