"""Check the launch boundary with a private fake child and no native module."""
import contextlib
import subprocess
import sys
import threading
import unittest
from unittest.mock import Mock, call, patch

from serve.memory import lease
from serve.memory.calibration import Unavailable
from serve.memory.launch import Attempt, Cancelled, Controller, DrainFailed


class AttemptTest(unittest.TestCase):
    def setUp(self):
        self.release = Mock()
        self.cancel = threading.Event()
        self.child = Mock(pid=81)
        self.child.poll.return_value = None
        self.attempt = Attempt(self.cancel, None, self.release)

    def launch(self, env, *, pass_fds, started):
        self.assertEqual(pass_fds, (7,))
        self.assertEqual(env, {"test": "yes"})
        started(self.child)
        return "ready"

    def run_attempt(self, confirm):
        return self.attempt.run(self.launch, {"test": "yes"}, (7,), confirm)

    def test_confirmed_worker_stays_alive(self):
        confirm = Mock()
        self.assertEqual(self.run_attempt(confirm), "ready")
        confirm.assert_called_once_with(81, "ready")
        self.child.kill.assert_not_called()
        self.release.assert_not_called()

    def test_rejection_drains_and_releases(self):
        order = Mock()
        order.attach_mock(self.child, "child")
        order.attach_mock(self.release, "release")
        with self.assertRaisesRegex(ValueError, "declined"):
            self.run_attempt(Mock(side_effect=ValueError("declined")))
        order.assert_has_calls([call.child.poll(), call.child.kill(), call.child.wait(timeout=20),
                                call.child.stdin.close(), call.child.stdout.close(), call.release(81)])

    def test_unconfirmed_release_overrides_candidate_failure(self):
        for operation, error in (("poll", OSError("poll")), ("kill", OSError("kill")),
                                 ("wait", OSError("wait")), ("wait", subprocess.TimeoutExpired("worker", 20))):
            with self.subTest(operation=operation, error=type(error).__name__):
                self.child.reset_mock(side_effect=True)
                getattr(self.child, operation).side_effect = error
                with self.assertRaises(DrainFailed) as failure:
                    self.run_attempt(Mock(side_effect=ValueError("declined")))
                self.assertIs(failure.exception.__cause__, error)
                self.child.stdin.close.assert_called_once_with()
                self.child.stdout.close.assert_called_once_with()
                self.release.assert_not_called()

    def test_cancel_before_or_during_start(self):
        self.cancel.set()
        with self.assertRaises(Cancelled):
            self.run_attempt(None)
        self.assertIsNone(self.attempt.process)
        self.cancel.clear()
        with self.assertRaises(Cancelled):
            self.run_attempt(lambda *_: self.cancel.set())
        self.release.assert_called_once_with(81)

    def test_exit_racing_kill_still_waits_and_releases(self):
        self.child.kill.side_effect = ProcessLookupError()
        with self.assertRaisesRegex(ValueError, "declined"):
            self.run_attempt(Mock(side_effect=ValueError("declined")))
        self.child.wait.assert_called_once_with(timeout=20)
        self.release.assert_called_once_with(81)

    def test_each_cleanup_runs_even_if_one_close_fails(self):
        self.child.stdin.close.side_effect = OSError("pipe")
        with self.assertRaises(DrainFailed):
            self.run_attempt(Mock(side_effect=ValueError("declined")))
        self.child.stdout.close.assert_called_once_with()
        self.release.assert_called_once_with(81)

    def test_deadline_covers_receipt_validation(self):
        killed = threading.Event()
        self.child.kill.side_effect = killed.set
        self.attempt.timeout = 0.1
        with self.assertRaisesRegex(Unavailable, "ready_timeout"):
            self.run_attempt(lambda *_: self.assertTrue(killed.wait(5)))
        self.release.assert_called_once_with(81)


@unittest.skipUnless(sys.platform == "linux", "managed Mini launch")
class TransactionTest(unittest.TestCase):
    def setUp(self):
        self.scope = "a" * 64
        self.cfg = {"model_name": "inkling-2-mini", "backend": "hip", "env": {"TINTERO_PREFIX_SCOPE": self.scope}}
        self.spawn = ("./worker", [], None, None, {"TINTERO_PREFIX_SCOPE": self.scope})
        self.child = Mock(pid=81)
        self.child.poll.return_value = None
        self.ctrl = self.controller(self.cfg)

    def controller(self, cfg):
        ctrl = Controller(cfg, authenticated=True, worker_scope=self.scope)
        ctrl.publish = Mock()
        return ctrl

    def launch(self, env, *, pass_fds, started):
        self.assertEqual(env, self.spawn[4])
        started(self.child)
        return "ready"

    def test_unbound_input_rejected_before_profile_load(self):
        for env in (None, [], {}, {"TINTERO_PREFIX_SCOPE": "b" * 64}):
            with self.assertRaisesRegex(Unavailable, "worker_scope"):
                self.controller(self.cfg | {"env": env})

    def test_wrong_scope_refused_even_on_decline(self):
        with self.assertRaisesRegex(Unavailable, "worker_scope"):
            self.ctrl.start((*self.spawn[:4], {"TINTERO_PREFIX_SCOPE": "b" * 64}), self.launch, Mock())
        self.assertFalse(self.ctrl.last["claimed"])

    def test_unmanaged_backend_cannot_prepare_a_candidate(self):
        ctrl = self.controller(self.cfg | {"backend": "metal"})
        ctrl.disabled = None
        ctrl.evaluate = Mock(side_effect=AssertionError)
        with patch.object(lease, "claim", side_effect=AssertionError):
            self.assertEqual(ctrl.start(self.spawn, self.launch, Mock()), "ready")
        ctrl.evaluate.assert_not_called()
        self.assertEqual(ctrl.last["applied"], "original")

    def test_parallel_start_and_live_child_rejected(self):
        def starting(*args, **kwargs):
            with self.assertRaises(lease.Busy):
                self.ctrl.start(self.spawn, self.launch, Mock())
            return self.launch(*args, **kwargs)

        with patch.object(lease, "claim", return_value=contextlib.nullcontext(9)):
            self.ctrl.start(self.spawn, starting, Mock())
            with self.assertRaises(lease.Busy):
                self.ctrl.start(self.spawn, self.launch, Mock())
        self.assertIs(self.ctrl.active, self.child)
        self.child.kill.assert_not_called()

    def test_loss_reason_is_recorded_on_the_first_recovery(self):
        old = Mock()
        old.poll.return_value = 7
        self.ctrl.active = old
        self.ctrl.disabled = None
        with patch.object(lease, "claim", return_value=contextlib.nullcontext(9)):
            self.ctrl.start(self.spawn, self.launch, Mock())
        self.assertEqual(self.ctrl.last["applied"], "original")
        self.assertEqual(self.ctrl.last["reason"], "worker_lost")
        self.assertIs(self.ctrl.active, self.child)

    def test_preexisting_cancellation_replaces_the_prior_record(self):
        self.ctrl.last = {"reason": "confirmed"}
        self.ctrl.cancel.set()
        with self.assertRaises(Cancelled):
            self.ctrl.start(self.spawn, self.launch, Mock())
        self.ctrl.publish.assert_called_once_with()
        self.assertEqual(self.ctrl.last["reason"], "cancelled")
        self.assertEqual(self.ctrl.last["attempts"], 0)
        self.assertIsNone(self.ctrl.last["applied"])

    def test_publication_is_inside_transaction(self):
        def publish(ready):
            self.assertEqual(ready, "ready")
            with self.assertRaises(lease.Busy):
                self.ctrl.start(self.spawn, self.launch, Mock())
            raise RuntimeError("reader failed")
        release = Mock()
        with patch.object(lease, "claim", return_value=contextlib.nullcontext(9)):
            with self.assertRaisesRegex(RuntimeError, "reader failed"):
                self.ctrl.start(self.spawn, self.launch, release, publish)
        self.child.kill.assert_called_once_with()
        self.child.wait.assert_called_once_with(timeout=20)
        release.assert_called_once_with(self.child.pid)
        self.assertIsNone(self.ctrl.active)
        self.assertEqual(self.ctrl.last["reason"], "publication_failed")
        self.assertIsNone(self.ctrl.last["applied"])

    def test_uncertain_release_latches_failure(self):
        def failed(*args, **kwargs):
            self.launch(*args, **kwargs)
            raise RuntimeError("no handshake")

        with patch.object(lease, "claim", return_value=contextlib.nullcontext(9)):
            with self.assertRaises(DrainFailed):
                self.ctrl.start(self.spawn, failed, Mock(side_effect=OSError()))
            with self.assertRaises(DrainFailed):
                self.ctrl.start(self.spawn, self.launch, Mock())
        self.assertEqual(self.ctrl.last["attempts"], 0)
