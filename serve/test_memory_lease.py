from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from serve.memory import lease
from serve.memory.calibration import Unavailable


class UnsupportedHostTest(unittest.TestCase):
    def test_unsupported_host_cannot_admit_or_lend_a_catalog(self):
        with patch.object(sys, "platform", "unsupported"):
            with self.assertRaises(lease.Unusable), lease.claim():
                self.fail("unexpected admission")
            with self.assertRaises(Unavailable), lease.sealed_catalog(b"1,2,3\n"):
                self.fail("unexpected handoff")


@unittest.skipUnless(sys.platform == "linux", "Linux descriptor handoff")
class LeaseTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        mock = patch.object(lease, "runtime_directory", return_value=self.directory)
        mock.start()
        self.addCleanup(mock.stop)

        # Other server threads can reuse an fd number immediately after close.
        # Observe this module's real close calls without patching process-wide I/O.
        ops = SimpleNamespace(**vars(os))
        self.closed = ops.close = Mock(wraps=os.close)
        io = patch.object(lease, "os", ops)
        io.start()
        self.addCleanup(io.stop)

    def test_exclusion_until_last_process_dies(self):
        with lease.claim() as fd:
            self.assertFalse(os.get_inheritable(fd))
            with self.assertRaises(lease.Busy), lease.claim():
                self.fail("duplicate reservation")
            child = subprocess.Popen([sys.executable, "-c", "input()"], pass_fds=(fd,), stdin=subprocess.PIPE)
        try:
            # The Python launcher closed its descriptor, the worker remains.
            with self.assertRaises(lease.Busy), lease.claim():
                self.fail("lost worker reservation")
        finally:
            child.kill()
            child.communicate(timeout=10)
        with lease.claim():
            pass

    def test_close_without_explicit_pass_fds(self):
        with lease.claim():
            child = subprocess.Popen([sys.executable, "-c", "input()"], stdin=subprocess.PIPE)
        try:
            with lease.claim():
                pass
        finally:
            child.communicate(b"\n", timeout=10)

    def test_cannot_follow_or_adopt_other_locks(self):
        with lease.claim():
            path, = self.directory.iterdir()
        target = path.rename(self.directory / "another")
        path.symlink_to(target)
        with self.assertRaises(lease.Unusable), lease.claim():
            pass
        path.unlink()
        os.link(target, path)
        with self.assertRaises(lease.Unusable), lease.claim():
            pass
        target.unlink()
        path.chmod(0o644)
        with self.assertRaises(lease.Unusable), lease.claim():
            pass
        path.chmod(0o600)
        self.directory.chmod(0o755)
        with self.assertRaises(lease.Unusable), lease.claim():
            pass

    @unittest.skipUnless(all(hasattr(os, name) for name in (
        "memfd_create", "MFD_CLOEXEC", "MFD_ALLOW_SEALING")), "sealed prefix catalog requires Linux memfd")
    def test_sealed_grants(self):
        data = b"23,4,0\n"
        with lease.sealed_catalog(data) as fd:
            self.assertFalse(os.get_inheritable(fd))
            with self.assertRaises(OSError):
                os.write(fd, b",12")
            with self.assertRaises(OSError):
                os.ftruncate(fd, 0)
            output = subprocess.check_output([sys.executable, "-c",
                f"import sys; sys.stdout.buffer.write(open('/proc/self/fd/{fd}', 'rb').read())"],
                pass_fds=(fd,))
            self.assertEqual(output, data)
        self.closed.assert_any_call(fd)

    def test_release_on_exception_preserves_the_error(self):
        with self.assertRaisesRegex(OSError, "caller"):
            with lease.claim() as fd:
                raise OSError("caller failed")
        self.closed.assert_any_call(fd)
        with lease.claim():
            pass

    def test_exclusion_failure_closes_the_descriptor(self):
        import fcntl

        with patch.object(fcntl, "flock", side_effect=PermissionError) as lock:
            with self.assertRaises(lease.Unusable), lease.claim():
                self.fail("admitted without a lock")
        self.closed.assert_any_call(lock.call_args.args[0])
        with lease.claim():
            pass

    def test_replaced_runtime_directory_is_rejected(self):
        moved = self.directory / "previous"
        directory = self.directory / "run"
        directory.mkdir(mode=0o700)
        real_open = os.open

        def relocate(name, flags, *args, **kwargs):
            if kwargs.get("dir_fd") is not None:
                directory.rename(moved)
                directory.mkdir(mode=0o700)
            return real_open(name, flags, *args, **kwargs)

        with (patch.object(lease, "runtime_directory", return_value=directory),
              patch.object(lease.os, "open", side_effect=relocate),
              self.assertRaises(lease.Unusable), lease.claim()):
            self.fail("the runtime directory changed during admission")
        self.assertEqual(list(directory.iterdir()), [])
        self.assertEqual(len(list(moved.iterdir())), 1)

    @unittest.skipUnless(all(hasattr(os, name) for name in (
        "memfd_create", "MFD_CLOEXEC", "MFD_ALLOW_SEALING")), "sealed prefix catalog requires Linux memfd")
    def test_incomplete_catalog_cannot_be_passed(self):
        import fcntl

        for obj, name, value in ((lease.os, "write", 1), (fcntl, "fcntl", 0)):
            self.closed.reset_mock()
            with self.subTest(operation=name), patch.object(obj, name, return_value=value) as op:
                with self.assertRaises(Unavailable), lease.sealed_catalog(b"1,2,3\n"):
                    self.fail("incomplete or unsealed catalog escaped")
                self.closed.assert_any_call(op.call_args.args[0])

    @unittest.skipUnless(all(hasattr(os, name) for name in (
        "memfd_create", "MFD_CLOEXEC", "MFD_ALLOW_SEALING")), "sealed prefix catalog requires Linux memfd")
    def test_sealing_unavailable_at_runtime(self):
        import fcntl

        for obj, name in ((lease.os, "memfd_create"), (fcntl, "fcntl")):
            with patch.object(obj, name, side_effect=PermissionError) as op:
                with self.assertRaisesRegex(Unavailable, "catalog_unsupported"), lease.sealed_catalog(b"1\n"):
                    self.fail("the catalog must be sealed before handoff")
                if obj is fcntl:
                    self.closed.assert_any_call(op.call_args.args[0])
        with self.assertRaisesRegex(OSError, "caller"), lease.sealed_catalog(b"1\n"):
            raise OSError("caller failed")
