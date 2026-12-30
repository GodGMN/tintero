"""Exercise the persistent projection cache through the HTTP media path."""
from __future__ import annotations

import contextlib
import http.client
import json
import os
import shutil
import struct
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from serve.server import ByteTokenizer, ChatTemplate, Service, Vision, serve
from serve.test_media_preparation import RecordingEngine, image
from serve.test_multi import script_exe


ENCODER = """
import pathlib
import struct
import sys

_, _, projector, _, model, *options = sys.argv
root = pathlib.Path(projector).parent
projector_version = pathlib.Path(projector).read_bytes()[-1]
model_version = pathlib.Path(model).read_bytes()[-1]
print("READY 1", flush=True)
for line in sys.stdin:
    if line.strip() == "QUIT":
        break
    _, paths = line.strip().split(" ", 1)
    source, target = map(pathlib.Path, paths.rsplit(" ", 1))
    data = source.read_bytes()
    with (root / "encodes.log").open("a", encoding="utf-8") as log:
        log.write(data[8:].decode() + "\\n")
    a = data[8] + 256 * projector_version
    b = model_version + 256 * len(options)
    target.write_bytes(struct.pack("<5i2f", 0x31455653, 2, 2, 1, 1, a, b))
    print("OK 2 2 1 0", flush=True)
"""

ENDPOINT = "/v1/chat/completions"
ENTRY_BYTES = 60  # 20-byte SVE1 header, 8 bytes of projection, 32-byte checksum


class ReloadableEngine(RecordingEngine):
    loaded = True

    def alive(self):
        return self.loaded

    def close(self):
        self.loaded = False

    def restart(self):
        self.loaded = True


class PersistentVision(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.disk = self.root / "projections"
        self.projector = self.root / "mmproj.gguf"
        self.projector.write_bytes(b"projector A")
        self.model = self.root / "model.gguf"
        self.model.write_bytes(b"model A")
        executable = self.root / f"encoder-{self.root.name}.py"
        executable.write_text(f"#!{sys.executable}\n{ENCODER}", encoding="utf-8")
        executable.chmod(0o700)
        self.exe = script_exe(executable)

    def test_first_image_without_disk_cache(self):
        vision = Vision({"exe": self.exe, "mmproj": str(self.projector), "model": str(self.model)}, start=False)
        self.addCleanup(vision.close)
        source = image(ENDPOINT, "A")[0]["image_url"]["url"]
        self.assertFalse(vision.loaded)
        first = vision.encode(source)
        self.assertEqual(first[1], 2)
        self.assertEqual(vision.encode(source), first)
        self.assertEqual(self.encodes(), ["A"])

    @contextlib.contextmanager
    def server(self, limit=1024, env=None, **options):
        cfg = {"exe": self.exe, "mmproj": str(self.projector), "model": str(self.model),
               "cache": {"directory": str(self.disk), "max_bytes": limit}, **options}
        vision = Vision(cfg, env=env)
        try:
            tok = ByteTokenizer()
            template = ChatTemplate(Path(__file__).with_name("chat_template.jinja"))
            engine = ReloadableEngine(tok, "OK", max_context=4096)
            engine.received = []
            service = Service(engine, tok, template, vision=vision)
            with serve(service, port=0) as httpd:
                try:
                    yield httpd.server_address[1], service
                finally:
                    httpd.shutdown()
        finally:
            vision.close()
            shutil.rmtree(vision.dir)

    def request(self, instance, name, source=None):
        port, service = instance
        if source is None:
            content = image(ENDPOINT, name)
        else:
            source.write_bytes(b"\x89PNG\r\n\x1a\n" + name.encode())
            content = [{"type": "image_url", "image_url": {"url": str(source)}}]
        data = {"messages": [{"role": "user", "content": content}], "max_tokens": 8}
        with contextlib.closing(http.client.HTTPConnection("127.0.0.1", port, timeout=5)) as conn:
            conn.request("POST", ENDPOINT, json.dumps(data), {"Content-Type": "application/json"})
            with conn.getresponse() as response:
                body = response.read()
                self.assertEqual(response.status, 200, body)
        rows = service.engine.received[-1]
        self.assertEqual(struct.unpack_from("<5i", rows), (0x31455653, 2, 2, 1, 1))
        self.assertEqual(len(rows), 28)
        return rows

    def encodes(self):
        return (self.root / "encodes.log").read_text(encoding="utf-8").splitlines()

    def entries(self):
        return list(self.disk.glob("*.projection"))

    @unittest.skipUnless(os.name == "posix", "private POSIX directory")
    def test_persistent_projections_are_scoped_to_the_worker(self):
        from serve.server import worker_env

        self.disk.mkdir(mode=0o700)
        for key, name in (("one", "same"), ("two", "same"), ("two", "other"), ("one", "same")):
            env = worker_env({"env": {"TINTERO_WORKER_DOMAIN": "same-domain"}}, key, None, None)
            with self.server(limit=ENTRY_BYTES, env=env) as instance:
                self.request(instance, name)
        self.assertEqual(self.encodes(), ["same", "same", "other"])
        self.assertEqual(self.entries(), [])
        entries = list(self.disk.glob("vision-*/*.projection"))
        self.assertEqual(len(entries), 2)
        self.assertNotEqual(entries[0].parent, entries[1].parent)

    def test_projection_survives_engine_unload_and_server_restart(self):
        with self.server() as first:
            rows = self.request(first, "original")
            self.assertEqual(first[1].unload(), "unloaded")
            self.assertEqual(self.request(first, "original"), rows)
            self.assertTrue(first[1].engine.alive())
        with self.server() as restarted:
            self.assertEqual(self.request(restarted, "original"), rows)
        self.assertEqual(self.encodes(), ["original"])
        entry, = self.entries()
        self.assertEqual(entry.stat().st_size, ENTRY_BYTES)
        self.assertEqual(entry.read_bytes()[:len(rows)], rows)
        self.assertNotIn(b"\x89PNG\r\n\x1a\noriginal", entry.read_bytes())
        if os.name == "posix":
            self.assertEqual(self.disk.stat().st_mode & 0o077, 0)
            self.assertEqual(entry.stat().st_mode & 0o077, 0)

    def test_changed_image_projector_model_and_projection_options_miss(self):
        source = self.root / "image.png"
        with self.server() as first:
            original = self.request(first, "first", source)
            self.assertNotEqual(self.request(first, "other", source), original)
        stamp = self.projector.stat()
        self.projector.write_bytes(b"projector B")
        os.utime(self.projector, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
        with self.server() as second:
            new_projector = self.request(second, "first")
            self.assertNotEqual(new_projector, original)
        self.model.write_bytes(b"model B")
        with self.server() as third:
            new_model = self.request(third, "first")
            self.assertNotEqual(new_model, new_projector)
        with self.server(max_tokens=32, no_flash_attn=True) as fourth:
            changed_options = self.request(fourth, "first")
            self.assertNotEqual(changed_options, new_model)
        with self.server(max_tokens=32, no_flash_attn=True) as restarted:
            self.assertEqual(self.request(restarted, "first"), changed_options)
        self.assertEqual(self.encodes(), ["first", "other", "first", "first", "first"])

    def test_eviction_counts_disk_bytes_and_persists_across_restart(self):
        with self.server(limit=ENTRY_BYTES) as first:
            older = self.request(first, "older")
            newest = self.request(first, "newest")
        self.assertEqual([entry.stat().st_size for entry in self.entries()], [ENTRY_BYTES])
        with self.server(limit=ENTRY_BYTES) as restarted:
            self.assertEqual(self.request(restarted, "newest"), newest)
            self.assertEqual(self.request(restarted, "older"), older)
        self.assertEqual([entry.stat().st_size for entry in self.entries()], [ENTRY_BYTES])
        self.assertEqual(self.encodes(), ["older", "newest", "older"])

    def test_disabled_cache_and_projection_larger_than_budget(self):
        with self.server(limit=0) as disabled:
            rows = self.request(disabled, "uncached")
        self.assertFalse(self.disk.exists())
        with self.server(limit=ENTRY_BYTES - 1) as too_small:
            self.assertEqual(self.request(too_small, "uncached"), rows)
        self.assertEqual(self.entries(), [])
        self.assertEqual(self.encodes(), ["uncached", "uncached"])

    def test_corruption_and_interrupted_write_are_recovered(self):
        with self.server() as first:
            rows = self.request(first, "repair")
        entry, = self.entries()
        broken = bytearray(entry.read_bytes())
        broken[23] ^= 1
        entry.write_bytes(broken)
        pending = self.disk / ".projection.tmp"
        pending.write_bytes(b"partial write")
        with self.server() as restarted:
            self.assertEqual(self.request(restarted, "repair"), rows)
        self.assertFalse(pending.exists())
        self.assertNotEqual(entry.read_bytes(), broken)
        self.assertEqual(self.encodes(), ["repair", "repair"])
        with self.server() as restarted:
            self.assertEqual(self.request(restarted, "repair"), rows)
        self.assertEqual(self.encodes(), ["repair", "repair"])

    def test_independent_servers_share_the_budget(self):
        with self.server(limit=ENTRY_BYTES) as one, self.server(limit=ENTRY_BYTES) as two:
            with ThreadPoolExecutor(2) as pool:
                futures = {name: pool.submit(self.request, server, name)
                           for name, server in (("one", one), ("two", two))}
                rows = {name: future.result() for name, future in futures.items()}
        self.assertCountEqual(self.encodes(), ["one", "two"])
        entry, = self.entries()
        self.assertEqual(entry.stat().st_size, ENTRY_BYTES)
        survivor, = [name for name, value in rows.items() if entry.read_bytes().startswith(value)]
        with self.server(limit=ENTRY_BYTES) as restarted:
            self.assertEqual(self.request(restarted, survivor), rows[survivor])
        self.assertCountEqual(self.encodes(), ["one", "two"])
