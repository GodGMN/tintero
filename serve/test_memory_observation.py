import contextlib
import copy
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from serve.memory import calibration, profile
from serve.memory.observation import Observer
from serve.memory.policy import replay
from serve.test_memory_mini import TEAM
from serve.test_memory_profile import BW, CARD, fake_inventory, fixture as offline_fixture


def fixture(root, work=TEAM):
    import os
    from serve.server import worker_env

    cfg, spawn = offline_fixture(root, work)
    cfg["env"]["TINTERO_WORKER_DOMAIN"] = cfg["env"].pop("TINTERO_PREFIX_SCOPE")
    with patch.dict(os.environ, {}, clear=True):
        env = worker_env(cfg, "fixture", None, None)
    if "catalog" in cfg["memory_policy"]:
        worker = root / ("scope-" + env["TINTERO_PREFIX_SCOPE"])
        worker.mkdir(mode=0o700, exist_ok=True)
        path = Path(cfg["memory_policy"]["catalog"])
        cfg["memory_policy"]["catalog"] = str(path.replace(worker / path.name))
    return cfg, (*spawn[:4], env)


def observer_inputs(cfg, scope):
    return cfg | {"env": {"TINTERO_PREFIX_SCOPE": scope}}


class ObserverTest(unittest.TestCase):
    @unittest.skipUnless(sys.platform == "linux", "Mini HIP profile")
    def test_observation_leaves_command_alone_and_replays(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg, spawn = fixture(Path(tmp))
            control = copy.deepcopy(spawn)
            observer = Observer(observer_inputs(cfg, spawn[4]["TINTERO_PREFIX_SCOPE"]), authenticated=True,
                                worker_scope=spawn[4]["TINTERO_PREFIX_SCOPE"])
            out = io.StringIO()
            with patch.object(calibration, "validate", return_value=calibration.Calibrated(CARD, BW)), \
                    patch.object(profile, "inventory", side_effect=fake_inventory), \
                    patch("subprocess.Popen", side_effect=AssertionError), contextlib.redirect_stdout(out):
                observer.observe(spawn)
            self.assertEqual(spawn, control)
            self.assertNotIn(str(tmp), out.getvalue())
            receipt = json.loads(out.getvalue().split(" memory ")[1])
            self.assertEqual(receipt["reason"], "shadow")
            self.assertEqual(replay(receipt["trace"])["decision"]["selected"], "share")
            self.assertFalse(receipt["claimed"])
            self.assertIsNone(receipt["applied"])
            self.assertEqual(receipt["attempts"], 0)

    @unittest.skipUnless(sys.platform == "linux", "Mini HIP profile")
    def test_reentry_drops_old_forecast_on_scope_change(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg, spawn = fixture(Path(tmp))
            scope = spawn[4]["TINTERO_PREFIX_SCOPE"]
            observer = Observer(observer_inputs(cfg, scope), authenticated=True, worker_scope=scope)
            out = io.StringIO()
            with patch.object(calibration, "validate", return_value=calibration.Calibrated(CARD, BW)), \
                    patch.object(profile, "inventory", side_effect=fake_inventory) as probe, \
                    patch("subprocess.Popen", side_effect=AssertionError), contextlib.redirect_stdout(out):
                observer.observe(spawn)
                self.assertIsNotNone(observer.last["trace"])
                changed = (*spawn[:4], spawn[4] | {"TINTERO_PREFIX_SCOPE": "f" * 64})
                observer.observe(changed)
                self.assertEqual(observer.last["reason"], "worker_scope")
                self.assertIsNone(observer.last["trace"])
                self.assertIsNone(observer.last["applied"])
                self.assertEqual(probe.call_count, 1)
            for value in (scope, "f" * 64, str(tmp)):
                self.assertNotIn(value, out.getvalue())

    @unittest.skipUnless(sys.platform == "linux", "Mini HIP profile")
    def test_wrong_catalog_parent_declines_before_reading_any_grant(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg, spawn = fixture(Path(tmp))
            scope = spawn[-1]["TINTERO_PREFIX_SCOPE"]
            other = "0" * 64
            with patch.object(profile, "_catalog", side_effect=AssertionError):
                observer = Observer(observer_inputs(cfg, other), authenticated=True, worker_scope=other)
                self.assertEqual(observer.disabled, "catalog_domain")
            observer = Observer(observer_inputs(cfg, scope), authenticated=True, worker_scope=scope)
            Path(cfg["memory_policy"]["catalog"]).parent.chmod(0o750)
            with patch.object(profile, "_catalog", side_effect=AssertionError), contextlib.redirect_stdout(io.StringIO()):
                observer.observe(spawn)
            self.assertEqual(observer.last["reason"], "catalog_permissions")
            self.assertIsNone(observer.last["trace"])

    @unittest.skipUnless(sys.platform == "linux", "Mini HIP profile")
    def test_failed_setup_needs_a_new_observer(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg, spawn = fixture(Path(tmp))
            scope = spawn[-1]["TINTERO_PREFIX_SCOPE"]
            inputs = observer_inputs(cfg, scope)
            directory = Path(cfg["memory_policy"]["catalog"]).parent
            directory.chmod(0o750)
            with patch.object(profile.Profile, "load", side_effect=AssertionError), \
                    contextlib.redirect_stdout(io.StringIO()):
                observer = Observer(inputs, authenticated=True, worker_scope=scope)
                directory.chmod(0o700)
                observer.observe(spawn)
            self.assertEqual(observer.last["reason"], "catalog_permissions")
            self.assertIsNone(observer.last["trace"])
            fresh = Observer(inputs, authenticated=True, worker_scope=scope)
            self.assertIsNone(fresh.disabled)

    def test_missing_bound_identity_never_opens_profile(self):
        with patch.object(profile.Profile, "load", side_effect=AssertionError):
            for authenticated, scope in [(False, "a" * 64), ("false", "a" * 64), (True, None), (True, "")]:
                observer = Observer({}, authenticated=authenticated, worker_scope=scope)
                self.assertEqual(observer.disabled, "worker_scope")

    @unittest.skipUnless(sys.platform == "linux", "Mini HIP profile")
    def test_reentry_drops_trace_after_catalog_change_or_permission_loss(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg, spawn = fixture(Path(tmp))
            before = copy.deepcopy(spawn)
            path = Path(cfg["memory_policy"]["catalog"])
            scope = spawn[-1]["TINTERO_PREFIX_SCOPE"]
            original = path.read_bytes()
            observer = Observer(observer_inputs(cfg, scope), authenticated=True, worker_scope=scope)
            out = io.StringIO()
            with patch.object(calibration, "validate", return_value=calibration.Calibrated(CARD, BW)), \
                    patch.object(profile, "inventory", side_effect=fake_inventory) as probe, \
                    patch("subprocess.Popen", side_effect=AssertionError), contextlib.redirect_stdout(out):
                for content, mode, reason in [(original, 0o600, "shadow"),
                                              (original, 0o700, "private_permissions"),
                                              (original, 0o644, "private_permissions"),
                                              (original.replace(b"14", b"16"), 0o600, "catalog_changed"),
                                              (original, 0o400, "shadow")]:
                    path.write_bytes(content)
                    path.chmod(mode)
                    observer.observe(spawn)
                    self.assertEqual(observer.last["reason"], reason)
                    self.assertEqual(observer.last["trace"] is not None, reason == "shadow")
                    self.assertIsNone(observer.last["applied"])
                    self.assertFalse(observer.last["claimed"])
                    self.assertEqual(observer.last["attempts"], 0)
                    self.assertEqual(spawn, before)
            self.assertEqual(probe.call_count, 2)
            for value in (scope, str(tmp), "14,14,14", "16,16,16"):
                self.assertNotIn(value, out.getvalue())

    def test_invalid_facts_do_not_launch_or_expose_paths(self):
        observer = Observer({}, authenticated=False)
        with patch("subprocess.Popen", side_effect=AssertionError), contextlib.redirect_stdout(io.StringIO()):
            observer.observe(("./worker", [], None, None, {}))
        self.assertIsNone(observer.last["trace"])
        self.assertFalse(observer.last["claimed"])

    def test_lazy_worker_launch_and_restart_are_passive(self):
        from unittest.mock import Mock
        from serve.server import StrataEngine

        worker = ("./worker", ["--model", "unused.gguf"], None, None, {"MARK": "untouched"})
        baseline = copy.deepcopy(worker)
        observer = Mock()

        def hello(*args, **kwargs):
            return Mock(pid=None, stdout=io.StringIO("INFO engine=ik2\nREADY 32768 stop\n"))

        with patch("subprocess.Popen", side_effect=hello) as start, \
                patch("serve.server.threading.Thread"):
            engine = StrataEngine(*worker, start=False, memory=observer)
            observer.observe.assert_not_called()
            start.assert_not_called()
            engine.restart()
            first = start.call_args
            self.assertEqual(engine.spawn, baseline)
            engine.restart()
            self.assertEqual(start.call_args, first)
            self.assertEqual(observer.observe.call_count, 2)
            observer.observe.assert_called_with(baseline)
            plain = StrataEngine(*worker)
            self.assertIsNone(plain._memory)
            self.assertEqual(start.call_args, first)
            self.assertEqual(start.call_count, 3)
            self.assertEqual(worker, baseline)

    def test_observer_has_no_write_path_to_launch_or_restart(self):
        from unittest.mock import Mock
        from serve.server import StrataEngine

        worker = ("./worker", ["--model", "unused.gguf"], None, None, {"MARK": "untouched"})
        baseline = copy.deepcopy(worker)

        def write_to_copy(spawn):
            spawn[1].append("--unused")
            spawn[4]["MARK"] = "changed"
            return "ignore this"

        observer = Mock()
        observer.observe.side_effect = write_to_copy

        def hello(args, **kw):
            self.assertEqual(args, [baseline[0], "--serve", *baseline[1]])
            self.assertEqual(kw["env"], baseline[4])
            return Mock(pid=None, stdout=io.StringIO("READY 32768 stop\n"))

        with patch("subprocess.Popen", side_effect=hello) as start, patch("serve.server.threading.Thread"):
            engine = StrataEngine(*worker, memory=observer)
            engine.restart()
            self.assertEqual(observer.observe.call_count, 2)
            self.assertEqual(start.call_count, 2)
            self.assertEqual(engine.spawn, baseline)
            self.assertEqual(worker, baseline)

    def test_transient_observation_failure_clears_the_prediction(self):
        from unittest.mock import Mock

        with patch.object(profile.Profile, "load") as load:
            load.return_value = Mock()
            observer = Observer({}, authenticated=True, worker_scope="a" * 64)
        observer.last = {"trace": "stale"}
        observer.profile.prepare.side_effect = RuntimeError("private diagnostic")
        with contextlib.redirect_stdout(io.StringIO()) as capture:
            observer.observe(("./worker", [], None, None, {}))
        self.assertEqual(observer.last["reason"], "unavailable")
        self.assertIsNone(observer.last["trace"])
        self.assertIsNone(observer.last["applied"])
        self.assertFalse(observer.last["claimed"])
        self.assertEqual(observer.last["attempts"], 0)
        self.assertNotIn("private diagnostic", capture.getvalue())

    @unittest.skipUnless(sys.platform == "linux", "Mini HIP profile")
    def test_share_forecast_cannot_enable_batch_prefixes(self):
        import os
        from unittest.mock import Mock
        from serve.server import StrataEngine, worker_env

        def fresh(*args, **kwargs):
            return Mock(pid=None, **{"poll.return_value": None}, stdin=io.StringIO(), stdout=io.StringIO("READY 10240 stop multi=4\n"))

        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {}, clear=True):
            cfg, (exe, args, cwd, log, _) = fixture(Path(tmp))
            env = worker_env(cfg, "fixture", None, None)
            inputs = dict(env)
            observer = Observer(observer_inputs(cfg, env["TINTERO_PREFIX_SCOPE"]), authenticated=True,
                                worker_scope=env["TINTERO_PREFIX_SCOPE"])
            with patch.object(calibration, "validate", return_value=calibration.Calibrated(CARD, BW)), \
                    patch.object(profile, "inventory", side_effect=fake_inventory), \
                    patch("threading.Thread.start"), patch("subprocess.Popen", side_effect=fresh) as launch, \
                    contextlib.redirect_stdout(io.StringIO()):
                baseline = StrataEngine(exe, args, cwd, log, env)
                worker = StrataEngine(exe, args, cwd, log, env, start=False, memory=observer)
                self.assertIsNone(observer.last)
                for _ in range(2):
                    worker.restart()
                    self.assertTrue(worker.ready())
                    self.assertEqual(worker.spawn, baseline.spawn)
                    self.assertEqual(launch.call_args, launch.call_args_list[0])
                    self.assertEqual(dict(env), inputs)
                    self.assertFalse(any(k.startswith("IK2_BATCH_PREFIX") for k in env))
                    self.assertEqual(observer.last["reason"], "shadow")
                    self.assertEqual(replay(observer.last["trace"])["decision"]["selected"], "share")
                    self.assertEqual([observer.last[k] for k in ("attempts", "claimed", "applied", "confirm_us")],
                                     [0, False, None, 0])
                self.assertEqual(launch.call_count, 3)

    def test_observer_failure_cannot_prevent_ordinary_launch(self):
        from unittest.mock import Mock
        from serve.server import StrataEngine

        observer = Mock()
        observer.observe.side_effect = RuntimeError("private diagnostic")
        child = Mock(pid=None, **{"poll.return_value": None}, stdout=io.StringIO("READY 8192 stop\n"))
        with patch("threading.Thread.start"), patch("subprocess.Popen", return_value=child) as launch, \
                contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()) as err:
            engine = StrataEngine("./unused", [], env={}, memory=observer)
        self.assertTrue(engine.ready())
        self.assertEqual(launch.call_args.args[0], ["./unused", "--serve"])
        self.assertNotIn("private diagnostic", out.getvalue() + err.getvalue())
        observer.observe.assert_called_once()
