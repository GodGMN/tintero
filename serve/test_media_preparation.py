"""Loopback HTTP tests with a subprocess that can stall on a partial encoder reply."""
from __future__ import annotations

import base64
import contextlib
import http.client
import json
import os
import shutil
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from serve.server import ByteTokenizer, ChatTemplate, MockEngine, Service, Vision, serve

ENCODER = """
import pathlib
import struct
import subprocess
import sys
import time

print("READY 1", flush=True)
for command in sys.stdin:
    if command.strip() == "QUIT":
        break
    _, paths = command.strip().split(" ", 1)
    source, target = paths.rsplit(" ", 1)
    source, target = pathlib.Path(source), pathlib.Path(target)
    mode = source.read_bytes()[8:].decode()
    target.write_bytes(b"partial")
    if mode.startswith(("slow", "error")):
        print("O" if mode.startswith("slow") else "E", end="", flush=True)
        while not (source.parent / mode).exists():
            time.sleep(0.01)
        if mode.startswith("error"):
            print("RR could not decode fixture", flush=True)
            continue
        reply = "K"
    elif mode == "video-stall":
        subprocess.Popen([sys.executable, "-c",
                          "import pathlib, sys, time; time.sleep(1.5); pathlib.Path(sys.argv[1]).touch()",
                          str(source.parent / "late-video-write")])
        (source.parent / "decoder-started").touch()
        print("O", end="", flush=True)
        time.sleep(30)
    else:
        reply = "OK"
    target.write_bytes(struct.pack("<5i", 0x31455653, 2, 1, 1, 1) + b"\\0" * 8)
    print(f"{reply} 2 1 1 0", flush=True)
"""

ENDPOINTS = ("/v1/chat/completions", "/v1/messages")


class FixtureVision(Vision):
    def _start(self, cancel=None):
        self.args = [sys.executable, "-u", "-c", ENCODER]
        super()._start(cancel)


class RecordingEngine(MockEngine):
    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.received.append(Path(embeddings).read_bytes() if embeddings else None)
        yield from super().generate(ids, max_new, sampling, cancel, embeddings)


def image(endpoint, mode):
    data = base64.b64encode(b"\x89PNG\r\n\x1a\n" + mode.encode()).decode()
    if endpoint == "/v1/messages":
        return [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": data}}]
    return [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + data}}]


class MediaPreparation(unittest.TestCase):
    def setUp(self):
        env = patch.dict("os.environ", {"MAYA_QUEUE_PING_S": "0.05"})
        env.start()
        self.addCleanup(env.stop)
        self.vision = FixtureVision(dict(exe="", mmproj="", model=""))
        self.addCleanup(shutil.rmtree, self.vision.dir)
        self.addCleanup(self.vision.close)
        tok = ByteTokenizer()
        template = ChatTemplate(Path(__file__).with_name("chat_template.jinja"))
        self.engine = RecordingEngine(tok, "OK", max_context=4096)
        self.engine.received = []
        self.svc = Service(self.engine, tok, template, vision=self.vision)
        self.httpd = serve(self.svc, port=0)
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)

    def connect(self):
        conn = http.client.HTTPConnection("127.0.0.1", self.httpd.server_address[1], timeout=3)
        self.addCleanup(conn.close)
        return conn

    def post(self, endpoint, content, stream=True, **fields):
        conn = self.connect()
        conn.request("POST", endpoint, json.dumps({"messages": [{"role": "user", "content": content}],
                                                  "stream": stream, "max_tokens": 8, **fields}),
                     {"Content-Type": "application/json"})
        return conn

    def metrics(self):
        with contextlib.closing(self.connect()) as conn:
            conn.request("GET", "/metrics")
            with conn.getresponse() as response:
                return json.load(response)["live"]

    def wait_for(self, condition):
        until = time.monotonic() + 3
        while time.monotonic() < until:
            if condition():
                return
            time.sleep(0.01)
        self.fail("condition did not become true")

    def ping(self, response):
        self.assertEqual(response.readline(), b": keep-alive\n")
        self.assertEqual(response.readline(), b"\n")

    def test_keepalives_during_one_image_and_protocol_terminators(self):
        for i, endpoint in enumerate(ENDPOINTS):
            with self.subTest(endpoint=endpoint):
                mode = f"slow{i}"
                conn = self.post(endpoint, image(endpoint, mode))
                with conn.getresponse() as response:
                    self.assertEqual(response.status, 200)
                    self.assertEqual(response.headers.get_content_type(), "text/event-stream")
                    self.ping(response)
                    self.ping(response)
                    rows = self.metrics()["media_preparation"]
                    self.assertEqual([(r["stage"], r["completed"], r["images"], r["total"]) for r in rows],
                                     [("encoding", 0, 1, 1)])
                    self.assertEqual(len(self.engine.received), i)
                    (self.vision.dir / mode).touch()
                    body = response.read()
                if endpoint == "/v1/messages":
                    self.assertIn(b"event: message_start\n", body)
                    self.assertIn(b"event: message_stop\n", body)
                    self.assertNotIn(b"[DONE]", body)
                else:
                    self.assertTrue(body.endswith(b"data: [DONE]\n\n"))
                self.assertEqual(len(self.engine.received[-1]), 28)
                self.assertEqual(self.metrics()["media_preparation"], [])
                self.assertFalse(list(self.vision.dir.glob("req-*.sve")))

    def test_disconnect_reaps_partial_reply_and_text_and_new_image_finish(self):
        for i, endpoint in enumerate(ENDPOINTS):
            for stream in (False, True):
                with self.subTest(endpoint=endpoint, stream=stream):
                    cached = set(self.vision.dir.glob("*.sve"))
                    offset = len(self.engine.received)
                    conn = self.post(endpoint, image(endpoint, f"slow{i}{stream}"), stream=stream)
                    self.wait_for(lambda: any(p.stat().st_size == 7 for p in set(self.vision.dir.glob("*.sve")) - cached))
                    original = self.vision.proc
                    if stream:
                        with conn.getresponse() as response:
                            self.ping(response)
                    conn.close()
                    with self.post(endpoint, "text", stream=False).getresponse() as response:
                        self.assertEqual(response.status, 200)
                        response.read()
                    self.assertIsNotNone(original.poll())
                    self.assertEqual(self.engine.received[offset:], [None])
                    self.assertFalse(list(self.vision.dir.glob("*.img")))
                    self.wait_for(lambda: set(self.vision.dir.glob("*.sve")) == cached)
                    with self.post(endpoint, image(endpoint, f"fast{i}{stream}"), stream=False).getresponse() as response:
                        self.assertEqual(response.status, 200)
                        response.read()
                    self.assertNotEqual(self.vision.proc.pid, original.pid)
                    self.assertEqual(len(self.engine.received[-1]), 28)

    def test_disconnected_image_leaves_fifo_before_its_turn(self):
        for endpoint in ENDPOINTS:
            for stream in (False, True):
                with self.subTest(endpoint=endpoint, stream=stream), self.svc.fifo:
                    conn = self.post(endpoint, image(endpoint, "slow-queued"), stream=stream)
                    self.wait_for(lambda: self.svc.fifo.waiting() == 1)
                    if stream:
                        with conn.getresponse() as response:
                            self.ping(response)
                            self.ping(response)
                    conn.close()
                    self.wait_for(lambda: self.metrics()["media_preparation"] == [])
                    self.assertEqual(self.svc.fifo.waiting(), 0)
                    self.assertFalse(list(self.vision.dir.iterdir()))
        with self.post(ENDPOINTS[0], "text", stream=False).getresponse() as response:
            self.assertEqual(response.status, 200)
            response.read()
        self.assertEqual(self.engine.received, [None])

    def test_video_disconnect_prevents_a_decoder_child_from_writing_after_recovery(self):
        data = base64.b64encode(b"\0\0\0\x18ftypvideo-stall").decode()
        video = [{"type": "video_url", "video_url": {"url": "data:video/mp4;base64," + data}}]
        with patch("shutil.which", return_value="ffprobe"), patch.object(self.vision, "video_seconds", return_value=None):
            with self.post(ENDPOINTS[0], video).getresponse() as response:
                self.ping(response)
                self.wait_for(lambda: (self.vision.dir / "decoder-started").exists())
                original = self.vision.proc
        with self.post(ENDPOINTS[0], "text", stream=False).getresponse() as response:
            self.assertEqual(response.status, 200)
            response.read()
        self.assertIsNotNone(original.poll())
        self.assertEqual(self.engine.received, [None])
        # A child which escaped cancellation would write after the next request.
        time.sleep(1.5)
        self.assertEqual([path.name for path in self.vision.dir.iterdir()], ["decoder-started"])

    def test_validation_is_json_even_while_media_fifo_is_held(self):
        for endpoint in ENDPOINTS:
            with self.subTest(endpoint=endpoint), self.svc.fifo:
                for content, fields in ((image(endpoint, "slow"), {"max_tokens": 4096}),
                                        (image(endpoint, "slow"), {"top_p": "invalid"}),
                                        ([{"type": "image_url", "image_url": {"url": "data:png;base64,"}}], {}),
                                        ([{"type": "image_url", "image_url": {"url": "data:png;base64,a"}}], {})):
                    with self.post(endpoint, content, **fields).getresponse() as response:
                        self.assertEqual(response.status, 400)
                        self.assertEqual(response.headers.get_content_type(), "application/json")
                        self.assertIn("error", json.load(response))

    def test_errors_after_heartbeat_use_protocol_error_frames(self):
        for i, endpoint in enumerate(ENDPOINTS):
            with self.subTest(endpoint=endpoint):
                mode = f"error{i}"
                with self.post(endpoint, image(endpoint, mode)).getresponse() as response:
                    self.ping(response)
                    (self.vision.dir / mode).touch()
                    body = response.read()
                self.assertIn(b"could not decode fixture", body)
                if endpoint == "/v1/messages":
                    self.assertIn(b"event: error\n", body)
                    self.assertNotIn(b"message_stop", body)
                else:
                    self.assertTrue(body.endswith(b"data: [DONE]\n\n"))
                self.assertFalse(list(self.vision.dir.glob("*.sve")))
        self.assertEqual(self.engine.received, [])


class EncoderPaths(unittest.TestCase):
    def test_work_directory_with_spaces_and_relative_config_paths(self):
        root = Path(tempfile.mkdtemp(prefix="tintero vision é "))
        self.addCleanup(shutil.rmtree, root)
        (root / "models").mkdir()
        (root / "models/mmproj.gguf").write_bytes(b"projector")
        here = os.getcwd()
        os.chdir(root)
        try:
            with patch.object(tempfile, "tempdir", str(root)):
                vision = FixtureVision(dict(exe="", mmproj="models/mmproj.gguf", model="models/model.gguf"),
                                       start=False)
        finally:
            os.chdir(here)
        self.addCleanup(vision.close)
        self.assertEqual(vision.args[2], str(root / "models/mmproj.gguf"))
        self.assertEqual(vision.args[4], str(root / "models/model.gguf"))
        self.assertIn(" ", str(vision.dir))
        out, tokens = vision.encode("data:image/png;base64," + base64.b64encode(b"\x89PNG\r\n\x1a\nok").decode())
        self.assertEqual((out.parent, tokens), (vision.dir, 2))
        self.assertTrue(out.read_bytes().startswith(b"SVE1"))
