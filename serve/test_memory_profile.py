from __future__ import annotations

import copy
import hashlib
import json
import os
import sys
import tempfile
import time
import unittest
from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import patch

from serve.memory import calibration, profile
from serve.memory.calibration import Calibrated, Unavailable
from serve.memory.mini import MIB
from serve.memory.policy import MAX_AGE_NS, decide, replay, trace
from serve.test_memory_calibration import CARD, DEVICE, HOST, LINK
from serve.test_memory_mini import EDIT, TEAM
from serve.test_memory_mini import LINK as BW

WORKER = "a" * 64
CATALOG = b"14," * 8191 + b"16\n"
MACHINE = replace(HOST, cpu="AMD Ryzen 9 9900X 12-Core Processor")


def fixture(root: Path, work=TEAM):
    n = work.sessions
    batch = n == 4
    catalog = root / "approved.csv"
    file = root / "test.json"
    catalog.write_bytes(CATALOG)
    catalog.chmod(0o600)
    file.write_text(json.dumps({"link": LINK}))
    file.chmod(0o600)
    policy = {"calibration": str(file), "workload": asdict(work), "quality": "evaluated"}
    if batch:
        policy["catalog"] = str(catalog)
    flags = profile.PREFILL | profile.CONTROLS | DEVICE | {
        "IK2_BATCH": str(n), "IK2_CACHE_SLOTS": str(n), "TINTERO_PREFIX_SCOPE": "synthetic", "IK2_WARM": ""}
    cfg = {"backend": "hip", "model_name": "inkling-2-mini", "memory_policy": policy,
           "sampling": {"temperature": 0.0, "top_p": 1.0}, "env": flags}
    args = ["--model", "unused.gguf", "--max-context", "40960" if batch else "32768",
            "--chunk", "1024" if batch else "4096"]
    spawn = ("./worker", args, str(root), None, flags | {"TINTERO_PREFIX_SCOPE": WORKER})
    return cfg, spawn


def load(cfg):
    return profile.Profile.load(cfg, authenticated=True, worker_scope=WORKER)


def fake_inventory():
    return replace(MACHINE, sampled_ns=time.monotonic_ns())


class CatalogTest(unittest.TestCase):
    def test_preset(self):
        path = Path(__file__).resolve().parents[1] / "docs/inkling2-mini/ik2-mini-gfx1201-prefill.json"
        self.assertEqual(profile.PREFILL, json.loads(path.read_text(encoding="utf-8"))["env"])

    def test_catalog_bounds(self):
        rows = [b"0," * 1023 + str(i).encode() for i in range(129)]
        self.assertEqual(profile.cuts(b"\n".join(rows[:128])), (1024,) * 128)
        self.assertEqual(profile.cuts(b"0," * 9215 + b"0"), (9216,))
        with self.assertRaisesRegex(Unavailable, "catalog_entries"):
            profile.cuts(b"\n".join(rows))

    def test_exact_vocabulary_and_lengths(self):
        self.assertEqual(profile.cuts(CATALOG), (8192,))
        row = b"0," * 1023 + b"200057"
        self.assertEqual(profile.cuts(row + b"\n" + CATALOG), (1024, 8192))
        for bad in (b"", b"7", row + b"\n\n", row + b",", CATALOG * 2,
                    row[:-1] + b"8", b"0" + row, b"-" + row, b" " + row,
                    b"1," * 10239 + b"0"):
            with self.assertRaises(Unavailable):
                profile.cuts(bad)


@unittest.skipUnless(sys.platform == "linux", "Mini HIP forecast needs Linux")
class ProfileTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.cfg, self.spawn = fixture(self.root)
        for mock in (patch.object(calibration, "validate", return_value=Calibrated(CARD, BW)),
                     patch.object(profile, "inventory", side_effect=fake_inventory)):
            mock.start()
            self.addCleanup(mock.stop)

    def test_no_authority_by_path_or_name(self):
        for changed in ({"backend": "cuda"}, {"backend": "metal"}, {"model_name": "glimmer"},
                        {"env": {"TINTERO_PREFIX_SCOPE": ""}}, {"vision": {"exe": "ignored"}}, {"sampling": {}},
                        {"memory_policy": {}}, {"memory_policy": self.cfg["memory_policy"] | {"apply": True}}):
            with self.assertRaises(Unavailable):
                load(self.cfg | changed)
        with self.assertRaises(Unavailable):
            profile.Profile.load(self.cfg, authenticated=False, worker_scope=WORKER)

    def test_bad_declarations(self):
        for config in (None, {"env": False}, {"sampling": {"temperature": False, "top_p": True}}):
            with self.assertRaises(Unavailable):
                load(self.cfg | config if config is not None else None)
        for override in ({"workload": []}, {"workload": {"unexpected": True}},
                         {"workload": asdict(TEAM) | {"share_pages": 1}},
                         {"calibration": 1}, {"catalog": None}):
            with self.assertRaises(Unavailable):
                load(self.cfg | {"memory_policy": self.cfg["memory_policy"] | override})
        policy = load(self.cfg)
        for spawn in (None, (), (None,) * 5, (*self.spawn[:4], [])):
            with self.assertRaises(Unavailable):
                policy.inputs(spawn)

    def test_binding_precedes_any_file_access(self):
        with patch.object(profile, "private_file", side_effect=AssertionError):
            for authenticated, label in ((False, WORKER), ("false", WORKER), (1, WORKER),
                                         (True, None), (True, "b" * 63), (True, "A" * 64)):
                with self.assertRaises(Unavailable):
                    profile.Profile.load(self.cfg, authenticated=authenticated, worker_scope=label)
        policy = load(self.cfg)
        other = self.spawn[4] | {"TINTERO_PREFIX_SCOPE": "b" * 64}
        with patch.object(calibration, "load_record", side_effect=AssertionError):
            with self.assertRaisesRegex(Unavailable, "worker_scope"):
                policy.prepare((*self.spawn[:4], other))

    def test_effective_arguments_and_explicit_choices(self):
        policy = load(self.cfg)
        exe, args, cwd, log, env = self.spawn
        self.assertEqual(policy.inputs(self.spawn), (self.root / "worker", self.root / "unused.gguf"))
        for change in ({"IK2_PREFIX_STEP": "0"}, {"IK2_SLOT_PARK_MIB": "0"}, {"IK2_BATCH_PREFIX": "off"},
                       {"IK2_LIVE_LORA": "1"}, {"IK2_SUFFIX": "1"}, {"IK2_GATE_BF16": "0"},
                       {"TINTERO_PREFIX_PERSIST_DIR": ""}, {"TINTERO_API_KEY": "secret"},
                       {"IK2_KV": "fp4"}, {"TINTERO_PREFIX_SCOPE": "unbound"}, {"IK2_UNKNOWN": "1"},
                       {"TINTERO_IK2_LIVE_LORA": "1"}, {"TINTERO_SKIP_WMMA_PROBE": "1"},
                       {"TINTERO_QWEN4_HOST_BG_WARM": "0"}, {"ROCR_VISIBLE_DEVICES": False},
                       {"ROCBLAS_USE_HIPBLASLT": "1"}, {"ROCBLAS_DEFAULT_ATOMICS_MODE": "1"},
                       {"HIPBLASLT_TUNING_OVERRIDE_FILE": ""}, {"ROCBLAS_USE_HIPBLASLT_BATCHED": "0"},
                       {"CUBLAS_WORKSPACE_CONFIG": ""}, {"NVIDIA_TF32_OVERRIDE": "0"}):
            with self.subTest(change=change), self.assertRaises(Unavailable):
                policy.inputs((exe, args, cwd, log, env | change))
        for extra in (["--draft", "x"], ["--max-context", "40960"], ["--cache-slots", "4"]):
            with self.assertRaises(Unavailable):
                policy.inputs((exe, args + extra, cwd, log, env))
        with self.assertRaises(Unavailable):
            policy.inputs(("tintero", args, cwd, log, env))
        with self.assertRaisesRegex(Unavailable, "engine_flags"):
            policy.inputs((exe, args, cwd, log, {k: v for k, v in env.items() if k != "IK2_WARM"}))

    def test_inherited_scope_requires_the_same_authenticated_binding(self):
        self.cfg["env"].pop("TINTERO_PREFIX_SCOPE")
        with patch.dict(os.environ, {"TINTERO_PREFIX_SCOPE": "worker"}):
            policy = load(self.cfg)
            policy.inputs(self.spawn)
            with self.assertRaisesRegex(Unavailable, "dedicated_scope"):
                profile.Profile.load(self.cfg, authenticated=False, worker_scope=WORKER)
            with self.assertRaisesRegex(Unavailable, "worker_scope"):
                policy.inputs((*self.spawn[:-1], self.spawn[-1] | {"TINTERO_PREFIX_SCOPE": "worker"}))
            self.cfg["env"]["TINTERO_PREFIX_SCOPE"] = ""
            with self.assertRaisesRegex(Unavailable, "dedicated_scope"):
                load(self.cfg)

    def test_profile_limits_and_policy_bounds(self):
        base = self.cfg["memory_policy"]
        for change, reason in (
                ({"quality": "unchecked"}, "quality"),
                ({"latency_ms": -1}, None), ({"latency_ms": True}, None),
                ({"latency_ms": 86400001}, None),
                ({"limit_mib": {"disk": 1}}, "limits"),
                ({"limit_mib": {"ram": -1}}, None),
                ({"limit_mib": {"ram": True}}, None),
                ({"limit_mib": {"ram": (1 << 30) + 1}}, None),
                ({"workload": asdict(TEAM) | {"sessions": 2}}, "sessions")):
            with self.subTest(change=change):
                cfg = self.cfg | {"memory_policy": base | change}
                with self.assertRaises(Unavailable if reason else ValueError) as caught:
                    load(cfg)
                if reason:
                    self.assertEqual(str(caught.exception), reason)
        cfg = self.cfg | {"memory_policy": base | {"limit_mib": {"ram": 4096, "gpu": 20000}}}
        plan = load(cfg).prepare(self.spawn)
        self.assertEqual(plan.available["ram"], 4096 * MIB)
        self.assertEqual(plan.available[CARD.resource], 20000 * MIB)
        self.assertNotIn("gpu", plan.available)
        cfg = self.cfg | {"memory_policy": base | {"workload": asdict(TEAM) | {"prompt_tokens": 16384}}}
        with self.assertRaisesRegex(ValueError, "outside four-reader calibration"):
            load(cfg).prepare(self.spawn)

    def test_private_catalog_and_calibration_permissions(self):
        catalog = self.root / "approved.csv"
        catalog.chmod(0o644)
        with self.assertRaisesRegex(Unavailable, "private_permissions"):
            load(self.cfg)
        catalog.chmod(0o600)
        self.cfg["memory_policy"]["catalog"] = "approved.csv"
        with self.assertRaisesRegex(Unavailable, "private_path"):
            load(self.cfg)
        alias = self.root / "alias.csv"
        alias.symlink_to(catalog)
        self.cfg["memory_policy"]["catalog"] = str(alias)
        with self.assertRaisesRegex(Unavailable, "invalid_catalog"):
            load(self.cfg)
        self.cfg["memory_policy"]["catalog"] = str(catalog)
        policy = load(self.cfg)
        calibration_file = self.root / "test.json"
        calibration_file.chmod(0o644)
        with self.assertRaisesRegex(Unavailable, "private_permissions"):
            policy.prepare(self.spawn)
        calibration_file.chmod(0o600)
        self.cfg["memory_policy"]["calibration"] = "test.json"
        policy = load(self.cfg)
        with self.assertRaisesRegex(Unavailable, "private_path"):
            policy.prepare(self.spawn)

    def test_catalog_is_explicitly_batch_only(self):
        cfg, spawn = fixture(self.root, EDIT)
        cfg["memory_policy"]["catalog"] = str(self.root / "approved.csv")
        with self.assertRaisesRegex(Unavailable, "unexpected_catalog"):
            load(cfg)

    def test_qualified_device_and_worker_scope(self):
        policy = load(self.cfg)
        for card in (replace(CARD, local_memory=False), replace(CARD, power_limit_uw=230000000)):
            with self.subTest(card=card), \
                    patch.object(calibration, "validate", return_value=Calibrated(card, BW)):
                with self.assertRaisesRegex(Unavailable, "cost_profile"):
                    policy.prepare(self.spawn)
        for cpu in ("Other CPU", "AMD Ryzen 9 9900X3D 12-Core Processor", "Intel Core i9-9900X"):
            with patch.object(profile, "inventory", return_value=replace(fake_inventory(), cpu=cpu)):
                with self.assertRaisesRegex(Unavailable, "cost_profile"):
                    policy.prepare(self.spawn)
        single_cfg, single_spawn = fixture(self.root, EDIT)
        single = load(single_cfg)
        exe, args, cwd, log, env = single_spawn
        self.assertEqual(single.prepare(single_spawn).profile, "ik2/hip/1")
        with self.assertRaisesRegex(Unavailable, "command"):
            single.inputs((exe, ["--model", "unused.gguf", "--max-context", "32768",
                                 "--chunk", "1024"], cwd, log, env))
        for change in ({"TINTERO_PREFIX_SCOPE": "A" * 64}, {"MAYA_API_KEY": "secret"},
                       {"STRATA_API_KEY": "secret"}, {"IK2_SLOT_TRACE": "true"}):
            with self.subTest(change=change), self.assertRaises(Unavailable):
                single.inputs((exe, args, cwd, log, env | change))
        single.inputs((exe, args, cwd, log, env | {"IK2_SLOT_TRACE": "1"}))

    def test_unobserved_capacity_cannot_be_supplied_by_a_limit(self):
        with patch.object(profile, "inventory", return_value=replace(fake_inventory(), ram_usable=None)):
            request = load(self.cfg).prepare(self.spawn)
            self.assertNotIn("ram", request.available)
            self.assertFalse(decide(request).admitted)
            self.cfg["memory_policy"]["limit_mib"] = {"ram": 100000}
            with self.assertRaisesRegex(Unavailable, "unobserved_resource"):
                load(self.cfg).prepare(self.spawn)

    def test_missing_or_unmatched_catalog_only_allows_baseline(self):
        spec = self.cfg["memory_policy"]
        spec.pop("catalog")
        for catalog in (None, b"0," * 1023 + b"0"):
            if catalog:
                path = self.root / "approved.csv"
                path.write_bytes(catalog)
                spec["catalog"] = str(path)
            choice = decide(load(self.cfg).prepare(self.spawn))
            self.assertEqual(choice.selected, "original")
            for alternative in ("copy", "share"):
                self.assertIn("no_approved_hit", choice.rejected[alternative])

    def test_forecast_does_not_run_mutate_or_disclose_the_launch(self):
        original = copy.deepcopy((self.cfg, self.spawn))
        with patch("subprocess.Popen", side_effect=AssertionError), \
                patch.object(calibration, "calibrate", side_effect=AssertionError):
            policy = load(self.cfg)
            request = policy.prepare(self.spawn)
        self.assertEqual(original, (self.cfg, self.spawn))
        for value in (str(self.root), WORKER, policy.catalog_stamp.hex(), "14,14,14", "unused.gguf"):
            self.assertNotIn(value, repr(policy))
            self.assertNotIn(value, json.dumps(asdict(request)))
            self.assertNotIn(value, json.dumps(trace(request)))

    def test_aged_facts_and_trace_follow_published_policy(self):
        plan = load(self.cfg).prepare(self.spawn)
        record = trace(plan)
        self.assertEqual(replay(json.loads(json.dumps(record))), record)
        lowered = replay(json.loads(json.dumps(record)), limits={"ram": 1024 * MIB})
        self.assertEqual(lowered["decision"]["selected"], "original")
        with patch.object(profile, "inventory", return_value=replace(
                MACHINE, sampled_ns=time.monotonic_ns() - MAX_AGE_NS)):
            stale = load(self.cfg).prepare(self.spawn)
        decision = decide(stale)
        self.assertFalse(decision.admitted)
        self.assertEqual(decision.selected, "original")
        self.assertIn("stale", decision.rejected["share"])

    def test_catalog_replaced_after_initialization(self):
        policy = load(self.cfg)
        policy.catalog.write_bytes(CATALOG.replace(b"14", b"15"))
        with self.assertRaisesRegex(Unavailable, "catalog_changed"):
            policy.prepare(self.spawn)
        policy.catalog.write_bytes(CATALOG)
        policy.catalog.chmod(0o644)
        with self.assertRaisesRegex(Unavailable, "private_permissions"):
            policy.prepare(self.spawn)
        policy.catalog.unlink()
        with self.assertRaisesRegex(Unavailable, "^invalid_catalog$"):
            policy.prepare(self.spawn)

    def test_capacity_limits_only_lower_and_quality_defaults(self):
        cfg = self.cfg
        for limits, chosen in (({}, "share"), ({"ram": 3072}, "original"), ({"gpu": 20000}, "original"),
                               ({"ram": 100000}, "share")):
            cfg["memory_policy"]["limit_mib"] = limits
            policy = load(cfg)
            plan = policy.prepare(self.spawn)
            self.assertLessEqual(plan.available["ram"], MACHINE.ram_usable)
            self.assertEqual(decide(plan).selected, chosen)
        cfg["memory_policy"].pop("quality")
        policy = load(cfg)
        self.assertEqual(decide(policy.prepare(self.spawn)).selected, "original")
        cfg["memory_policy"].update(quality="evaluated", latency_ms=3000)
        policy = load(cfg)
        self.assertFalse(decide(policy.prepare(self.spawn)).admitted)


    def test_batch_plan_alone_cannot_confirm_prefix_reuse(self):
        for mode in ("copy", "share"):
            cfg, spawn = fixture(self.root, replace(TEAM, share_pages=mode == "share"))
            plan = load(cfg).snapshot(spawn)
            choice = decide(plan.request)
            self.assertEqual(choice.selected, mode)
            env = spawn[4] | plan.change(choice, 17)
            # A worker predating batch grants still reports the requested memory plan.
            legacy = dict(engine_kind="ik2", kv="fp8", gpus=1, ctx=10240, chunk=1024, cache_slots=4,
                          dflash=0, mtp=0, live_lora=0, ablate=0, experts_disk=0, experts_ram=0,
                          experts_total=3072, experts_vram=3072, plan_pci=CARD.pci, plan_hip=LINK["runtime"],
                          prefix_step=0, slot_park_mib=int(env["IK2_SLOT_PARK_MIB"]),
                          plan_ram_bytes=100, plan_vram_bytes=123)
            grant = dict(batch_prefix=mode, prefix_policy="lru", prefix_ttl=64, prefix_device_mib=0)

            def confirm(info):
                plan.confirm(choice, spawn, (info, 10240, 4, True, None), env)

            confirm(legacy | grant)
            with self.assertRaisesRegex(Unavailable, "engine_receipt"):
                confirm(legacy)
            for name in (*grant, "plan_pci", "plan_hip"):
                incomplete = legacy | grant
                del incomplete[name]
                with self.subTest(mode=mode, missing=name), self.assertRaisesRegex(Unavailable, "engine_receipt"):
                    confirm(incomplete)

    def test_only_approved_changes_and_expired_facts(self):
        for work, name in ((TEAM, "share"), (replace(TEAM, share_pages=False), "copy"), (EDIT, "points")):
            cfg, spawn = fixture(self.root, work)
            plan = load(cfg).snapshot(spawn)
            choice = decide(plan.request)
            edits = plan.change(choice, 17 if name != "points" else None)
            self.assertFalse(edits.keys() & spawn[4].keys())
            self.assertEqual(choice.selected, name)
            if name == "points":
                self.assertEqual(edits, {"IK2_PREFIX_STEP": "4096", "IK2_REPORT_PLAN": "1"})
            else:
                self.assertEqual(edits["IK2_BATCH_PREFIX_FILE"], "/proc/self/fd/17")
                self.assertEqual(edits["IK2_SLOT_PARK_MIB"], "212")
            with self.assertRaisesRegex(Unavailable, "stale"):
                replace(plan, sampled_ns=plan.sampled_ns - MAX_AGE_NS).change(choice, None if name == "points" else 17)


@unittest.skipUnless(sys.platform == "linux", "Mini HIP forecast needs Linux")
class CalibrationBindingTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.cfg, self.spawn = fixture(self.root)
        exe, args, cwd, log, env = self.spawn
        self.engine = self.root / "worker"
        self.model = self.root / args[1]
        self.engine.write_bytes(b"engine")
        self.model.write_bytes(b"model")
        self.runtime = self.root / "runtime"
        self.runtime.write_bytes(b"hip")
        for mock in (
                patch.object(profile, "inventory", side_effect=fake_inventory),
                patch.object(calibration, "RUNTIME", self.runtime),
                patch.object(calibration, "MODEL_BYTES", 5),
                patch.object(calibration, "MODEL_SHA", hashlib.sha256(b"model").hexdigest()),
                patch.object(calibration, "visible_card", return_value=CARD),
                patch.object(calibration, "_platform", return_value="synthetic")):
            mock.start()
            self.addCleanup(mock.stop)
        self.record = {
            "version": 1, "platform": "synthetic", "measured_ns": time.monotonic_ns(),
            "model": calibration._artifact(self.model),
            "engine": calibration._artifact(self.engine),
            "probe": calibration._artifact(self.engine),
            "runtime": calibration._stat(self.runtime.stat()),
            "link": LINK, "idle": [[CARD.pci, 2500, 16]],
        }

    def write_record(self, record):
        path = self.root / "test.json"
        path.write_text(json.dumps(record))
        path.chmod(0o600)

    def test_ambiguous_record_never_reaches_estimator(self):
        path = self.root / "test.json"
        path.write_text('{"version":1,"version":2}')
        path.chmod(0o600)
        with patch.object(calibration, "validate") as use, self.assertRaisesRegex(Unavailable, "invalid_record"):
            load(self.cfg).prepare(self.spawn)
        use.assert_not_called()

    def test_calibration_expires_and_binds_files(self):
        self.write_record(self.record)
        plan = load(self.cfg).prepare(self.spawn)
        self.assertIn(CARD.resource, plan.available)
        cases = (
            ("expired", self.record | {"measured_ns": 0}, calibration.VALID_NS, "calibration_expired"),
            ("future", self.record | {"measured_ns": calibration.VALID_NS + 1},
             calibration.VALID_NS, "calibration_expired"),
            ("platform", self.record | {"platform": "changed"}, None, "platform_changed"),
            ("runtime", self.record | {"runtime": [0]*5}, None, "runtime_changed"),
            ("shape", self.record | {"idle": [[]]}, None, "route_changed"),
        )
        for label, record, sampled_ns, reason in cases:
            with self.subTest(case=label):
                self.write_record(record)
                with self.assertRaises(Unavailable) as caught:
                    if sampled_ns is None:
                        load(self.cfg).prepare(self.spawn)
                    else:
                        with patch.object(profile, "inventory", return_value=replace(
                                MACHINE, sampled_ns=sampled_ns)):
                            load(self.cfg).prepare(self.spawn)
                self.assertEqual(str(caught.exception), reason)
        self.write_record(self.record)
        self.engine.write_bytes(b"engine-changed")
        with self.assertRaisesRegex(Unavailable, "engine_changed"):
            load(self.cfg).prepare(self.spawn)
