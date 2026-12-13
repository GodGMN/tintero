"""The web app's files: served at / and /web/, public, with a strict CSP, and nothing outside serve/web."""
from __future__ import annotations

import re
import sys
import tempfile
import unittest
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import WEB_DIR, ByteTokenizer, MockEngine, Service, serve  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


class WebApp(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tok = ByteTokenizer()
        cls.svc = Service(MockEngine(tok, "</think>\n\nhello"), tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        cls.httpd = serve(cls.svc, port=0)
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def get(self, path):
        try:
            with urllib.request.urlopen(self.base + path, timeout=10) as r:
                return r.status, r.headers, r.read()
        except urllib.error.HTTPError as e:
            with e:
                return e.code, e.headers, e.read()

    def test_index(self):
        status, headers, body = self.get("/")
        self.assertEqual(status, 200)
        self.assertTrue(headers["Content-Type"].startswith("text/html"))
        csp = headers["Content-Security-Policy"]
        self.assertIn("script-src 'self'", csp)
        self.assertIn("frame-ancestors 'none'", csp)
        self.assertNotIn("unsafe-inline", csp)
        self.assertEqual(headers["X-Frame-Options"], "DENY")
        self.assertIn(b'src="web/app.js"', body)

    def test_index_needs_no_key(self):
        """Like /health: the page loads, then asks for the key; every API call it makes sends it."""
        self.svc.api_key = "secret"
        try:
            self.assertEqual(self.get("/")[0], 200)
            self.assertEqual(self.get("/web/app.js")[0], 200)
            self.assertEqual(self.get("/metrics")[0], 401)
        finally:
            self.svc.api_key = ""

    def test_files_and_types(self):
        for name, kind in (("app.js", "text/javascript"), ("app.css", "text/css"), ("icon-192.png", "image/png")):
            with self.subTest(name=name):
                status, headers, _ = self.get(f"/web/{name}")
                self.assertEqual(status, 200)
                self.assertTrue(headers["Content-Type"].startswith(kind))
                self.assertEqual(headers["X-Content-Type-Options"], "nosniff")

    def test_nothing_else(self):
        for path in ("/web/../server.py", "/web/%2e%2e/server.py", "/web/..%2fserver.py", "/web/missing.js",
                     "/web/.hidden.js", "/web/fonts/x.css", "/web/test_web.py", "/web", "/web/",
                     "/web/index.html", "/web/Index.html", "/web/INDEX.HTML", "/web/C:app.js", "/web/x:app.js",
                     "/web/..%5capp.js", "/web/a%5capp.js"):   # (// and /// are /: http.server folds them)
            with self.subTest(path=path):
                self.assertEqual(self.get(path)[0], 404)

    def test_security_headers_on_every_file(self):
        for path in ("/", "/web/app.js", "/web/app.css", "/web/icon-32.png"):
            with self.subTest(path=path):
                _, headers, _ = self.get(path)
                self.assertIn("frame-ancestors 'none'", headers["Content-Security-Policy"])
                self.assertEqual(headers["X-Frame-Options"], "DENY")
                self.assertEqual(headers["Referrer-Policy"], "no-referrer")
                self.assertEqual(headers["Cache-Control"], "no-cache")

    def test_no_links_out_of_the_folder(self):
        """A link inside serve/web to a file elsewhere is not served, whatever its name."""
        outside = Path(tempfile.mkdtemp()) / "secret.js"
        outside.write_text("secret")
        link = WEB_DIR / "zz-link-test.js"
        try:
            link.symlink_to(outside)
        except (OSError, NotImplementedError):
            self.skipTest("no symlinks here")
        try:
            status, _, body = self.get("/web/zz-link-test.js")
            self.assertEqual(status, 404)
            self.assertNotIn(b"secret", body)
        finally:
            link.unlink()
            outside.unlink()
            outside.parent.rmdir()

    def test_every_reference_resolves(self):
        """Each file index.html links and each module imports is there, so a rename cannot leave a blank page."""
        refs = set(re.findall(r'(?:src|href)="web/([^"]+)"', (WEB_DIR / "index.html").read_text()))
        for js in WEB_DIR.glob("*.js"):
            refs |= set(re.findall(r'from\s+"\./([^"]+)"', js.read_text()))
        self.assertTrue(refs)
        for name in sorted(refs):
            with self.subTest(name=name):
                self.assertTrue((WEB_DIR / name).is_file(), name)
                self.assertEqual(self.get(f"/web/{name}")[0], 200)

    def test_no_markup_from_strings(self):
        """The pages build DOM nodes: no innerHTML, so a model's answer cannot inject markup."""
        for js in WEB_DIR.glob("*.js"):
            with self.subTest(file=js.name):
                self.assertNotRegex(js.read_text(), r"\.(innerHTML|outerHTML)\s*=|insertAdjacentHTML|document\.write")


if __name__ == "__main__":
    unittest.main()
