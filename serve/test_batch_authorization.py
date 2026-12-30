"""HTTP admission must not downgrade an approved batch worker to ordinary replay."""
import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from serve.prefix_scope import batch_catalog_directory
from serve.server import ByteTokenizer, ChatTemplate, Service, StrataEngine, worker_env


def child(protocol):
    return Mock(pid=None, stdin=io.StringIO(), stdout=io.StringIO(protocol), **{"poll.return_value": None})


INFO = ("INFO engine=ik2 engine_kind=ik2 kv=fp8 ctx=8192 gpus=1 cache_slots=2 slot_park_mib=128 "
        "batch_prefix=share prefix_policy=lru prefix_ttl=64 prefix_device_mib=0\n")
READY = "READY 8192 stop multi=2\n"


class OrdinaryStartupTest(unittest.TestCase):
    @patch.dict(os.environ, {}, clear=True)
    def test_explicit_mode_required_for_catalog_or_limits(self):
        for name in ("FILE", "POLICY", "TTL", "DEVICE_MIB"):
            for mode in ("", "off"):
                with self.subTest(name=name, mode=mode), self.assertRaises(ValueError):
                    worker_env({"env": {"IK2_BATCH_PREFIX": mode, "IK2_BATCH_PREFIX_" + name: "1"}},
                               "", None, None)

    def test_unrequested_native_policy_never_grants_access(self):
        for report in (INFO, "INFO batch_prefix=off\n" + INFO):
            proc = child(report + READY)
            with patch("subprocess.Popen", return_value=proc), self.assertRaisesRegex(RuntimeError, "confirm"):
                StrataEngine("./unused", [], env={})
            proc.kill.assert_called_once()
            proc.wait.assert_called_once()

    def test_ordinary_startup_accepts_older_engine(self):
        with patch("subprocess.Popen", return_value=child(READY)), patch("threading.Thread.start"):
            engine = StrataEngine("./unused", [], env={})
            self.assertTrue(engine.ready())
            self.assertIsNone(engine._batch_grant)


@unittest.skipUnless(os.name == "posix", "private POSIX catalog")
class BatchStartupTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.catalog = batch_catalog_directory(Path(tmp.name), "test", "one") / "catalog"
        self.catalog.write_text(",".join(["1"] * 1024) + "\n")
        self.catalog.chmod(0o600)
        self.env = self.worker()
        threads = patch("threading.Thread.start")
        threads.start()
        self.addCleanup(threads.stop)

    @patch.dict(os.environ, {}, clear=True)
    def worker(self, key="one", **items):
        env = dict(IK2_BATCH_PREFIX="share", IK2_BATCH_PREFIX_FILE=str(self.catalog), IK2_BATCH="2",
                   IK2_SLOT_PARK_MIB="128", TINTERO_WORKER_DOMAIN="test")
        return worker_env({"backend": "hip", "env": env | items}, key, None, None)

    @patch("subprocess.Popen")
    def test_plain_native_scope_cannot_authorize_a_catalog(self, launch):
        env = dict(self.env)
        env.pop("TINTERO_WORKER_DOMAIN")
        with self.assertRaisesRegex(ValueError, "authenticated domain"):
            StrataEngine("./unused", [], env=env)
        launch.assert_not_called()

    def test_valid_copy_and_share_require_fresh_confirmation(self):
        for mode in ("copy", "share"):
            initial = INFO.replace("share", mode) + READY
            legacy = INFO.split("batch_prefix")[0] + "\n" + READY
            last = child(legacy)
            with self.subTest(mode=mode), patch("subprocess.Popen", side_effect=[child(initial), child(initial), last]):
                engine = StrataEngine("./unused", [], env=self.worker(IK2_BATCH_PREFIX=mode))
                engine.restart()
                self.assertTrue(engine.ready())
                with self.assertRaisesRegex(RuntimeError, "confirm"):
                    engine.restart()
                self.assertFalse(engine.alive())
                self.assertFalse(engine.ready())
                last.kill.assert_called_once()
                last.wait.assert_called_once()
                self.assertTrue(last.stdin.closed and last.stdout.closed)

    def test_policy_mismatch_reaps_child(self):
        for before, after in (("engine_kind=ik2", ""), ("=fp8", "=fp4"), ("gpus=1", "gpus=2"),
                              ("ctx=8192", "ctx=4096"), ("cache_slots=2", "cache_slots=3"),
                              ("=share", "=copy"), ("=lru", "=other"), ("=128", "=16"),
                              ("ttl=64", "ttl=1"), ("device_mib=0", "device_mib=128"),
                              ("INFO ", "INFO kv=fp8 "), ("INFO ", "INFO mtp=1 "),
                              (" stop ", " "), ("multi=2", "multi=2 multi=4"), ("multi=2", ""),
                              ("READY 8192", "READY unknown"), (READY, "")):
            proc = child((INFO + READY).replace(before, after))
            with self.subTest(field=before), patch("subprocess.Popen", return_value=proc):
                with self.assertRaisesRegex(RuntimeError, "confirm"):
                    StrataEngine("./unused", [], env=self.env)
                proc.kill.assert_called_once()
                proc.wait.assert_called_once()

    def test_on_demand_pages_require_an_omitted_device_limit(self):
        on_demand = StrataEngine("./unused", [], env=self.env, start=False)
        self.assertEqual(on_demand._batch_grant.device, 0)
        fixed = self.worker(IK2_BATCH_PREFIX_DEVICE_MIB="128")
        self.assertEqual(StrataEngine("./unused", [], env=fixed, start=False)._batch_grant.device, 128)
        for zero in ("0", "000"):
            env = self.worker(IK2_BATCH_PREFIX_DEVICE_MIB=zero)
            with self.subTest(zero=zero), self.assertRaisesRegex(ValueError, "IK2_BATCH_PREFIX_DEVICE_MIB"):
                StrataEngine("./unused", [], env=env, start=False)

    @patch("subprocess.Popen")
    def test_invalid_budget_or_file_stops_before_launch(self, launch):
        for invalid in (dict(IK2_BATCH="1"), dict(IK2_BATCH="9"), dict(IK2_SLOT_PARK_MIB="0"),
                        dict(IK2_BATCH_PREFIX_TTL="0"), dict(IK2_BATCH_PREFIX_POLICY="unknown"),
                        dict(IK2_BATCH_PREFIX_TTL=str(2**64)), dict(IK2_BATCH_PREFIX_DEVICE_MIB="-1"),
                        dict(IK2_BATCH_PREFIX_FILE="other"), dict(IK2_BATCH_PREFIX_FILE="")):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                StrataEngine("./unused", [], env=self.worker(**invalid))
        for mode in (0o000, 0o200, 0o644, 0o660, 0o700):
            self.catalog.chmod(mode)
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                StrataEngine("./unused", [], env=self.env)
        self.catalog.chmod(0o400)
        link = self.catalog.with_suffix(".original")
        self.catalog.rename(link)
        for create in (lambda: self.catalog.symlink_to(link), lambda: os.link(link, self.catalog),
                       lambda: self.catalog.touch(mode=0o600), lambda: os.mkfifo(self.catalog, 0o600)):
            create()
            with self.assertRaises(ValueError) as err:
                StrataEngine("./unused", [], env=self.env)
            self.assertNotIn(str(link.parent), str(err.exception))
            self.catalog.unlink()
        launch.assert_not_called()

    def test_catalog_pinned_before_deferred_load_and_replaced_only_by_full_restart(self):
        engine = StrataEngine("./unused", [], env=self.env, start=False)
        self.catalog.write_text(self.catalog.read_text().replace("1", "2"))
        with patch("subprocess.Popen") as launch, self.assertRaises(ValueError):
            engine.restart()
        launch.assert_not_called()
        self.assertFalse(engine.ready())
        with patch("subprocess.Popen", return_value=child(INFO + READY)):
            new = StrataEngine("./unused", [], env=self.worker())
        self.assertTrue(new.ready())
        self.assertNotEqual(engine._batch_grant, new._batch_grant)

    def test_child_cannot_replace_the_catalog_during_startup(self):
        proc = child(INFO + READY)

        def replace(*args, **kwargs):
            new = self.catalog.with_suffix(".new")
            new.write_bytes(self.catalog.read_bytes())
            new.chmod(0o600)
            new.replace(self.catalog)
            return proc

        with patch("subprocess.Popen", side_effect=replace), self.assertRaisesRegex(RuntimeError, "confirm"):
            StrataEngine("./unused", [], env=self.env)
        proc.kill.assert_called_once()
        proc.wait.assert_called_once()

    @patch("subprocess.Popen")
    def test_catalog_is_bound_to_both_credential_and_label(self, launch):
        envs = (self.worker(key="two"), self.worker(TINTERO_WORKER_DOMAIN="other"))
        for env in envs:
            with self.assertRaisesRegex(ValueError, "does not belong"):
                StrataEngine("./unused", [], env=env)
        self.catalog.chmod(0o400)
        original = StrataEngine("./unused", [], env=self.env, start=False)
        directory = batch_catalog_directory(self.catalog.parent.parent, "test", "two")
        alternate = directory / "catalog"
        alternate.write_bytes(self.catalog.read_bytes())
        alternate.chmod(0o600)
        other = self.worker(key="two", IK2_BATCH_PREFIX_FILE=str(alternate))
        distinct = StrataEngine("./unused", [], env=other, start=False)
        self.assertNotEqual(original._batch_grant, distinct._batch_grant)
        directory.chmod(0o750)
        with self.assertRaises(ValueError):
            distinct.restart()
        moved = directory.rename(directory.with_name("old"))
        directory.symlink_to(moved, target_is_directory=True)
        with self.assertRaises(ValueError):
            distinct.restart()
        launch.assert_not_called()

    def test_reload_cannot_disable_or_expand_grants(self):
        for change in (dict(IK2_BATCH_PREFIX="off"), dict(IK2_SLOT_DISK_MIB="1"),
                       dict(IK2_BATCH_PREFIX_TTL="1024"), dict(IK2_BATCH_PREFIX="copy"),
                       dict(TINTERO_PREFIX_PERSIST_DIR=str(self.catalog.parent))):
            env = self.worker()
            eng = StrataEngine("./unused", [], env=env, start=False)
            env.update(change)
            with self.subTest(change=change), patch("subprocess.Popen") as launch, self.assertRaises(ValueError):
                eng.restart()
            launch.assert_not_called()
            self.assertFalse(eng.ready())

    @patch.dict(os.environ, {"MAYA_PROMPT_MEMO": "1"})
    def test_no_automatic_private_tail_reuse(self):
        template = ChatTemplate(Path(__file__).with_name("chat_template.jinja"))
        messages = [{"role": "user", "content": "question"}, {"role": "assistant", "content": "answer"}]
        samples = []
        for env in ({}, self.env):
            engine = StrataEngine("./unused", [], env=env, start=False)
            worker = Service(engine, ByteTokenizer(), template)
            samples.append(worker.render_ids(messages, None, {}))
            self.assertEqual(hasattr(worker, "_prompt_memo"), not env)
            worker._remember_reasoning(samples[-1], "answer", [], "prior")
            self.assertEqual(bool(worker.recent_reasoning), not env)
            if env:
                self.assertIs(worker._restore_reasoning(messages), messages)
        self.assertEqual(*samples)
