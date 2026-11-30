"""Exercise Metal's command dispatch with a fake engine and real stdin pipes."""

import queue
import subprocess
import sys
import threading
import unittest


TIMEOUT = 5


class MetalDispatchTest(unittest.TestCase):
    def setUp(self):
        self.engine = subprocess.Popen(
            [self.fixture], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
        )
        self.addCleanup(self.close_engine)
        self.lines = queue.Queue()
        self.reader = threading.Thread(target=self.read_output)
        self.reader.start()
        self.expect("READY 16 stop")

    def read_output(self):
        for line in self.engine.stdout:
            self.lines.put(line.rstrip("\n"))
        self.lines.put(None)

    def close_engine(self):
        if self.engine.poll() is None:
            self.engine.kill()
        self.engine.wait(timeout=TIMEOUT)
        self.reader.join(timeout=TIMEOUT)
        self.engine.stdin.close()
        self.engine.stdout.close()

    def send(self, commands):
        self.engine.stdin.write(commands + "\n")
        self.engine.stdin.flush()

    def expect(self, line):
        try:
            actual = self.lines.get(timeout=TIMEOUT)
        except queue.Empty:
            self.fail(f"Timed out waiting for {line!r}")
        self.assertEqual(actual, line)

    def start_blocked_generation(self):
        self.send("GEN 8 1")
        self.expect("START GEN 8 1")

    def expect_exit(self):
        try:
            status = self.engine.wait(timeout=TIMEOUT)
        except subprocess.TimeoutExpired:
            self.fail("Dispatch did not exit after shutdown")
        self.assertEqual(status, 0)
        self.expect(None)

    def test_quit_cancels_active_and_discards_queue(self):
        self.start_blocked_generation()
        self.send("GEN 1 2\nGEN 1 3\nQUIT\nGEN 1 4")
        self.expect_exit_after_cancellation()

    def test_eof_cancels_active_and_discards_queue(self):
        self.start_blocked_generation()
        self.send("GEN 1 2\nGEN 1 3")
        self.engine.stdin.close()
        self.expect_exit_after_cancellation()

    def expect_exit_after_cancellation(self):
        self.expect("DONE 0 1 0 0 cancel 0 0 0")
        self.expect_exit()

    def test_stop_cancels_request_and_leaves_dispatch_running(self):
        self.start_blocked_generation()
        self.send("WRAP\nSTOP\nGEN 1 2")
        self.expect("DONE 0 1 0 0 cancel 0 0 0")
        self.expect("START GEN 1 2")
        self.expect("T 3")
        self.expect("DONE 1 1 0 0 length 0 0 0")
        self.send("QUIT")
        self.expect_exit()


if __name__ == "__main__":
    MetalDispatchTest.fixture = sys.argv.pop(1)
    unittest.main()
