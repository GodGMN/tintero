import os
import stat
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from serve.prefix_scope import DOMAIN, SCOPE, WorkerEnvironment, configure_prefix_scope
from serve.server import key_list, worker_env


class PrefixScopeTest(unittest.TestCase):
    def setUp(self):
        self.tok = SimpleNamespace(tokens=["a", "b", "ab"], pre="test", token_types=[1, 1, 1],
                                   special_ids={"eos": 2}, ranks={("a", "b"): 0})
        self.tpl = SimpleNamespace(source="{{ messages }}")

    def test_existing_workers_unchanged(self):
        env = {"TINTERO_PREFIX_PERSIST_DIR": "legacy", "TINTERO_API_KEY": "fixture"}
        orig = env.copy()
        configure_prefix_scope(env, [], None, None, "native")
        self.assertEqual(env, orig)

    @patch.dict(os.environ, {}, clear=True)
    def test_a_native_compatibility_label_is_not_an_http_domain(self):
        for label in ("", "user", "a" * 64):
            env = worker_env({"env": {SCOPE: label}}, ["first", "second"], None, None)
            self.assertEqual(env[SCOPE], label)
            self.assertIsNone(WorkerEnvironment.bound(env, None))
            with self.assertRaises(ValueError):
                worker_env({"env": {SCOPE: label, DOMAIN: "worker"}}, "one", None, None)

    @patch.dict(os.environ, {}, clear=True)
    def test_conflicting_inputs_stop_a_dedicated_launch(self):
        for name in ("MAYA_API_KEY", "TINTERO_API_KEY", "STRATA_API_KEY", DOMAIN):
            with patch.dict(os.environ, {name: "other"}), self.assertRaises(ValueError):
                worker_env({"env": {DOMAIN: "worker"}}, "one", None, None)
        for name in ("MAYA_API_KEY", "TINTERO_API_KEY", "STRATA_API_KEY"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                worker_env({"env": {DOMAIN: "worker", name: ""}}, "one", None, None)

    @patch.dict(os.environ, {}, clear=True)
    def test_incomplete_or_conflicting_server_config_stops_before_loading(self):
        import io
        import json
        from contextlib import redirect_stderr
        from serve.server import main

        with tempfile.TemporaryDirectory() as root:
            config = Path(root) / "worker.json"
            for args, key in ((["--engine", "mock"], "one"), (["--engine", "tintero"], None),
                              (["--engine", "tintero", "--api-key", "second"], "one")):
                config.write_text(json.dumps({"api_key": key, "env": {DOMAIN: "domain-a"}}))
                err = io.StringIO()
                with self.subTest(args=args), redirect_stderr(err), self.assertRaises(SystemExit) as failure:
                    main(["--config", str(config), *args])
                self.assertEqual(failure.exception.code, 2)
                self.assertIn(DOMAIN + " requires", err.getvalue())
                self.assertNotIn("second", err.getvalue())

    def test_refuse_ambiguous_workers(self):
        for label, credential in (("", "one"), (" ", "one"), ("chat", ""), ("chat", "one,two"),
                                  ("chat", ["one", "two"])):
            with self.subTest(label=label, keys=credential), self.assertRaises(ValueError):
                configure_prefix_scope({DOMAIN: label}, key_list(credential),
                                       self.tok, self.tpl, "hip")

    def test_batch_prefix_needs_explicit_scope_and_single_credential(self):
        for mode in ("copy", "share"):
            env = {"IK2_BATCH_PREFIX": mode}
            with self.assertRaises(ValueError):
                configure_prefix_scope(env, ["one"], self.tok, self.tpl, "hip")
            env[DOMAIN] = "case"
            for keys in ([], ["one", "two"]):
                with self.assertRaises(ValueError):
                    configure_prefix_scope(env, keys, self.tok, self.tpl, "hip")
            configure_prefix_scope(env, ["one"], self.tok, self.tpl, "hip")
            self.assertRegex(env["TINTERO_PREFIX_SCOPE"], r"^[0-9a-f]{64}$")
        for mode in ("off", ""):
            configure_prefix_scope({"IK2_BATCH_PREFIX": mode}, [], None, None, "hip")

    def test_batch_prefix_never_uses_an_unsupported_worker(self):
        for mode, backend, directory in (("flat", "hip", ""), ("copy", "cuda", ""),
                                         ("share", "hip", "not-a-disk-worker")):
            env = {"IK2_BATCH_PREFIX": mode, DOMAIN: "case",
                   "TINTERO_PREFIX_PERSIST_DIR": directory}
            before = env.copy()
            with self.subTest(mode=mode, backend=backend), self.assertRaises(ValueError):
                configure_prefix_scope(env, ["one"], self.tok, self.tpl, backend)
            self.assertEqual(env, before)

    def worker(self, root, key="fixture-first", label="../../not-a-path", backend="hip"):
        env = {"TINTERO_PREFIX_PERSIST_DIR": str(root), DOMAIN: label}
        configure_prefix_scope(env, [key], self.tok, self.tpl, backend)
        self.assertFalse(any(k.endswith("API_KEY") for k in env))
        self.assertNotIn(key, repr(env))
        return Path(env["TINTERO_PREFIX_PERSIST_DIR"]), env[SCOPE]

    @unittest.skipUnless(os.name == "posix", "private POSIX directory")
    def test_identity_and_restart(self):
        with tempfile.TemporaryDirectory() as root:
            path, identity = self.worker(root)
            self.assertEqual(path.parent, Path(root))
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o700)
            self.assertRegex(path.name, r"^scope-[0-9a-f]{64}$")
            for other in (self.worker(root, key="fixture-next"), self.worker(root, label="other")):
                self.assertNotEqual(path, other[0])
                self.assertNotEqual(identity, other[1])
            self.assertEqual((path, identity), self.worker(root))
            changed = [self.worker(root, backend="cuda")]
            self.tpl.source += "!"
            changed.append(self.worker(root))
            self.tpl.source = self.tpl.source[:-1]
            self.tok.ranks.clear()
            changed.append(self.worker(root))
            self.tok.ranks[("a", "b")] = 0
            self.tok.tokens.reverse()
            changed.append(self.worker(root))
            for directory, new in changed:
                self.assertEqual(path, directory)
                self.assertNotEqual(identity, new)

    @unittest.skipUnless(os.name == "posix", "private POSIX directory")
    def test_no_fallback_to_shared_root(self):
        with tempfile.TemporaryDirectory() as root, tempfile.TemporaryDirectory() as other:
            path, _ = self.worker(root)
            path.rmdir()
            path.symlink_to(other, target_is_directory=True)
            for bad in (root, path, path / "absent", "relative"):
                with self.subTest(path=bad), self.assertRaises(ValueError):
                    self.worker(bad)
            self.assertEqual(list(Path(other).iterdir()), [])
            path.unlink()
            Path(root).chmod(0o755)
            with self.assertRaises(ValueError):
                self.worker(root)

    def test_ram_worker_does_not_need_a_disk_directory(self):
        env = {DOMAIN: "session"}
        configure_prefix_scope(env, ["unit-test"], None, None, "glimmer")
        self.assertEqual(env[DOMAIN], "bound")
        self.assertRegex(env[SCOPE], "^[0-9a-f]{64}$")

    def test_bad_input_leaves_launch_unchanged(self):
        for label, keys, root in ((None, ["one"], ""), ("case", [None], ""),
                                  ("case", "x", ""), ("case", ["one"], 1),
                                  ("case", ["one"], "relative")):
            env = {DOMAIN: label, "TINTERO_PREFIX_PERSIST_DIR": root}
            before = env.copy()
            with self.subTest(label=label, root=root), self.assertRaises(ValueError):
                configure_prefix_scope(env, keys, self.tok, self.tpl, "hip")
            self.assertEqual(env, before)

    @unittest.skipUnless(os.name == "posix", "private POSIX directory")
    def test_rejection_does_not_rebind_a_retry(self):
        with tempfile.TemporaryDirectory() as root:
            env = {DOMAIN: "case", "TINTERO_PREFIX_PERSIST_DIR": root}
            before = env.copy()
            Path(root).chmod(0o755)
            with self.assertRaises(ValueError):
                configure_prefix_scope(env, ["one"], self.tok, self.tpl, "hip")
            self.assertEqual(env, before)
            self.assertEqual(list(Path(root).iterdir()), [])
            Path(root).chmod(0o700)
            configure_prefix_scope(env, ["one"], self.tok, self.tpl, "hip")
            self.assertEqual((Path(env["TINTERO_PREFIX_PERSIST_DIR"]), env[SCOPE]),
                             self.worker(root, key="one", label="case"))

    @patch.dict(os.environ, {}, clear=True)
    def test_scoped_launcher_preserves_credential_types(self):
        setting = DOMAIN
        cfg = {"env": {setting: "fixture"}}
        for invalid in (None, True, 1, {}, [None], [False], [1], [{}], ["", "key"], ["one", "two"],
                        " key", "key ", "\tkey", "x\ny", [" key"], "é"):
            with self.subTest(key=invalid), self.assertRaises(ValueError):
                worker_env(cfg, invalid, self.tok, self.tpl)
        for field in (setting, "TINTERO_PREFIX_PERSIST_DIR"):
            for value in (None, False, 2, ["label"]):
                with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                    worker_env({"env": {setting: "fixture", field: value}}, "key", self.tok, self.tpl)
        for key in ("key", ["key"], ["literal,comma"]):
            result = worker_env(cfg, key, self.tok, self.tpl)
            self.assertRegex(result[SCOPE], r"^[0-9a-f]{64}$")
        self.assertNotIn(setting, worker_env({}, ["one", "two"], self.tok, self.tpl))

    @patch.dict(os.environ, {}, clear=True)
    def test_scoped_config_has_one_spelling_on_windows(self):
        for env in ({"tintero_worker_domain": "fixture"},
                    {DOMAIN: "fixture", "Tintero_prefix_persist_dir": "folder"}):
            with patch.object(os, "name", "nt"), self.assertRaisesRegex(ValueError, "uppercase"):
                worker_env({"env": env}, "key", self.tok, self.tpl)

    @unittest.skipUnless(os.name == "posix", "private POSIX directory")
    def test_scoped_startup_error_does_not_report_paths(self):
        import traceback

        with tempfile.TemporaryDirectory() as root:
            with self.assertRaises(ValueError) as failure:
                self.worker(str(Path(root) / "missing"))
            self.assertNotIn(root, "".join(traceback.format_exception(failure.exception)))
            self.assertTrue(failure.exception.__suppress_context__)

    def test_scoped_worker_never_falls_back_to_unrestricted_batch_or_slot_disk(self):
        for other in ({"IK2_SLOT_DISK_MIB": "256"},
                      {"IK2_BATCH": "4", "IK2_SLOT_PARK_MIB": "128"},
                      {"IK2_BATCH": "2", "TINTERO_PREFIX_PERSIST_DIR": "/unused"}):
            env = {DOMAIN: "fixture", **other}
            with self.subTest(settings=other), self.assertRaises(ValueError):
                configure_prefix_scope(env, ["key"], self.tok, self.tpl, "hip")
            self.assertEqual(env[DOMAIN], "fixture")
            legacy = other.copy()
            configure_prefix_scope(legacy, [], self.tok, self.tpl, "hip")
            self.assertEqual(legacy, other)

    @unittest.skipUnless(os.name == "posix", "private POSIX directory")
    def test_vision_quotas_follow_bound_workers(self):
        from serve.server import Vision

        with tempfile.TemporaryDirectory() as root:
            a = {"directory": root, "max_bytes": 2048}
            cfg = dict(exe="unused", model="unused", mmproj="unused", cache=a)

            def open_cache(key, name):
                from copy import copy
                env = copy(worker_env({"env": {DOMAIN: name}}, key, self.tok, self.tpl))
                vision = Vision(cfg, env=env, start=False)
                try:
                    return vision.projections.directory
                finally:
                    vision.close()

            one = open_cache("one", "same")
            self.assertEqual(one, open_cache("one", "same"))
            two = open_cache("two", "same")
            three = open_cache("one", "other")
            self.assertEqual(len({one, two, three}), 3)
            for path in (one, two, three):
                self.assertEqual(path.parent, Path(root))
                self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o700)
            self.assertEqual(cfg["cache"]["directory"], root)
            one.chmod(0o750)
            with self.assertRaisesRegex(ValueError, "private"):
                open_cache("one", "same")
            self.assertEqual(two, open_cache("two", "same"))
            with self.assertRaises(ValueError):
                Vision(cfg, env={DOMAIN: "raw-label"}, start=False)

    @unittest.skipUnless(os.name == "posix", "private POSIX directory")
    def test_cannot_use_an_inaccessible_root_or_namespace(self):
        with tempfile.TemporaryDirectory() as root:
            path, _ = self.worker(root)
            for portion in (path, Path(root)):
                for mode in (0o600, 0o500, 0o300):
                    with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, "private"):
                        try:
                            portion.chmod(mode)
                            self.worker(root)
                        finally:
                            portion.chmod(0o700)

    @patch.dict(os.environ, {}, clear=True)
    def test_scoped_listener_keeps_its_identity(self):
        from http.client import HTTPMessage
        from unittest.mock import Mock
        from serve.server import StrataEngine, make_handler

        env = worker_env({"env": {DOMAIN: "sample"}}, "one", self.tok, self.tpl)
        engine = StrataEngine("./unused", [], env=env, start=False)
        svc = SimpleNamespace(engine=engine, api_key="one")
        cls = make_handler(svc)
        handler = cls.__new__(cls)
        handler._json = Mock()
        bearer = ("Authorization", "Bearer one")
        key = ("x-api-key", "one")
        for headers in ([bearer], [key], [], [key, key], [bearer, bearer], [key, bearer],
                        [bearer, ("x-api-key", "two")], [("Authorization", "Bearer two")]):
            handler.headers = HTTPMessage()
            for name, value in headers:
                handler.headers[name] = value
            handler._json.reset_mock()
            self.assertEqual(handler._authorized(), headers in ([key], [bearer]))
            if headers not in ([key], [bearer]):
                self.assertEqual(handler._json.call_args.args[0], 401)
        handler.headers = HTTPMessage()
        handler.headers["x-api-key"] = "one"
        for changed in ("", "two", ["one", "two"]):
            svc.api_key = changed
            with self.assertRaises(ValueError):
                make_handler(svc)
            self.assertFalse(handler._authorized())

    @patch.dict(os.environ, {}, clear=True)
    def test_no_rebinding_or_scope_loss_during_deferred_start(self):
        from serve.server import StrataEngine

        cfg = {"env": {DOMAIN: "fixture"}}
        for malformed in (",one", "one,", ",one,,"):
            with self.assertRaises(ValueError):
                worker_env(cfg, malformed, None, None)
        for replacement in ({}, worker_env(cfg, "two", None, None), None):
            env = worker_env(cfg, "one", None, None)
            engine = StrataEngine("./unused", [], env=env, start=False)
            with self.assertRaises(ValueError):
                StrataEngine("./unused", [], env=dict(env), start=False)
            if replacement is None:
                env.pop("TINTERO_PREFIX_SCOPE")
            else:
                engine.spawn = (*engine.spawn[:-1], replacement)
            with patch("subprocess.Popen") as launch, self.assertRaises(ValueError):
                engine.restart()
            launch.assert_not_called()
            self.assertFalse(engine.alive())
            self.assertFalse(engine.ready())

    @patch.dict(os.environ, {}, clear=True)
    def test_scoped_restart_cannot_change_storage_or_add_credentials(self):
        from serve.server import StrataEngine

        for name, value in (("TINTERO_PREFIX_PERSIST_DIR", "other"), ("IK2_SLOT_DISK_MIB", "64"),
                            ("IK2_BATCH", "2"), ("IK2_SLOT_PARK_MIB", "32"), ("TINTERO_API_KEY", "fixture")):
            env = worker_env({"env": {DOMAIN: "fixture"}}, "one", None, None)
            worker = StrataEngine("./unused", [], env=env, start=False)
            env[name] = value
            with self.subTest(setting=name), patch("subprocess.Popen") as launch, self.assertRaises(ValueError):
                worker.restart()
            launch.assert_not_called()
            self.assertFalse(worker.ready())
