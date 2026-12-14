"""serve/test_update.py - About > Updates: the version compare, the release summary, the repository asked and the
instructions by hand for each kind of install - nothing from the network.

    python -m unittest serve.test_update -v
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import update as U  # noqa: E402

HAVE_GIT = shutil.which("git") is not None


def sh(cwd, *args):
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "init.defaultBranch=main", *args],
                   cwd=cwd, check=True, capture_output=True)


class Pieces(unittest.TestCase):
    def test_versions(self):
        self.assertEqual(U.vtuple("v1.0.18"), (1, 0, 18))
        self.assertEqual(U.vtuple("1.0.9"), (1, 0, 9))
        self.assertGreater(U.vtuple("v1.0.10"), U.vtuple("1.0.9"))     # numbers, not text
        self.assertIsNone(U.vtuple("--upload-pack=x"))                  # never handed to git
        self.assertIsNone(U.vtuple(None))

    def test_summary_is_the_first_sentence(self):
        notes = "**Maya-L is out: the closest to FP8.**\nUpdate: `git pull`\n\n## What's new\n- a"
        self.assertEqual(U.summary(notes), "Maya-L is out: the closest to FP8.")
        self.assertEqual(U.summary("## What's new\n- only a list"), "- only a list")

    def test_newer(self):
        u = U.Updater("1.0.17")
        u.latest = {"version": "1.0.18", "tag": "v1.0.18"}
        self.assertTrue(u.newer())
        u.latest = {"version": "1.0.17", "tag": "v1.0.17"}
        self.assertFalse(u.newer())

    def test_github_unreachable_is_said_and_retried_later(self):
        u = U.Updater("1.0.17")
        with mock.patch.object(U.urllib.request, "urlopen", side_effect=OSError("offline")):
            info = u.check()
        self.assertIn("GitHub could not be reached", info["error"])
        self.assertFalse(info["newer"])
        with mock.patch.object(U.urllib.request, "urlopen") as again:
            u.check()                                   # within the retry pause: not asked again
            again.assert_not_called()

    def test_check_off(self):
        with mock.patch.dict(os.environ, {"MAYA_UPDATE_CHECK": "0"}), \
                mock.patch.object(U.urllib.request, "urlopen") as net:
            self.assertFalse(U.Updater("1.0.17").check(force=True)["enabled"])
            net.assert_not_called()


REPO_ROOT = Path(__file__).resolve().parents[1]


def fake_release(tag):
    """What urlopen returns for the releases/latest request: a context manager whose read() is the API's JSON."""
    body = json.dumps({"tag_name": tag, "html_url": f"https://github.com/GodGMN/tintero/releases/tag/{tag}",
                       "body": "**Notes.**", "published_at": "2026-11-27T04:26:45Z"}).encode()
    resp = mock.MagicMock()
    resp.__enter__.return_value.read.return_value = body
    return resp


class ReleaseIdentity(unittest.TestCase):
    """An installed distribution (a Docker image or a release tarball) has no .git: its identity is this repository's
    VERSION file and the Tintero releases, never another project's."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.pkg = self.tmp / "opt" / "tintero"           # the layout of docker/Dockerfile.*: VERSION and serve/ side by side
        (self.pkg / "serve").mkdir(parents=True)
        shutil.copy(REPO_ROOT / "VERSION", self.pkg / "VERSION")
        shutil.copy(REPO_ROOT / "serve" / "update.py", self.pkg / "serve" / "update.py")
        env = {k: v for k, v in os.environ.items() if k not in U.UPDATE_CHECK_ENV}
        patcher = mock.patch.dict(os.environ, env, clear=True)
        patcher.start()
        self.addCleanup(patcher.stop)

    def version(self, root=None):
        return (Path(root or self.pkg) / "VERSION").read_text(encoding="utf-8").strip()

    def check(self, tag, root=None, current=None):
        u = U.Updater(current or self.version(root), root=root or self.pkg)
        with mock.patch.object(U.urllib.request, "urlopen", return_value=fake_release(tag)) as net:
            info = u.check(force=True)
        return info, net.call_args.args[0]

    def test_version_file_is_the_latest_released_version(self):
        version = self.version(REPO_ROOT)
        self.assertRegex(version, r"^\d+\.\d+\.\d+$", "VERSION must be MAJOR.MINOR.PATCH")
        self.assertIsNotNone(U.vtuple(version))
        headings = re.findall(r"^## v(\d+\.\d+\.\d+) - ", (REPO_ROOT / "CHANGELOG.md").read_text(encoding="utf-8"), re.M)
        self.assertTrue(headings, "CHANGELOG.md lists no release")
        self.assertEqual(version, headings[0], "VERSION is the newest release in CHANGELOG.md (Unreleased is not one)")
        self.assertFalse(any(U.vtuple(h) > U.vtuple(version) for h in headings))

    def test_the_fallback_repository_is_tintero(self):
        self.assertEqual(U.REPO, "GodGMN/tintero")

    def test_packaged_install_asks_tintero_releases(self):
        self.assertFalse((self.pkg / ".git").exists())
        info, req = self.check("v" + self.version())
        self.assertEqual(req.full_url, "https://api.github.com/repos/GodGMN/tintero/releases/latest")
        self.assertEqual(req.get_header("User-agent"), f"tintero/{self.version()}")
        self.assertEqual(info["latest"]["repo"], "GodGMN/tintero")
        self.assertIsNone(info["error"])

    def test_packaged_install_at_the_latest_release_is_up_to_date(self):
        info, _ = self.check("v" + self.version())
        self.assertFalse(info["newer"])
        self.assertEqual(info["current"], self.version())

    def test_packaged_install_sees_a_newer_release_and_says_how_to_get_it(self):
        major, minor, patch = U.vtuple(self.version())
        with mock.patch.object(U, "DOCKERENV", self.tmp / "no-dockerenv"):
            info, _ = self.check(f"v{major}.{minor}.{patch + 1}")
        self.assertTrue(info["newer"])
        self.assertIn("download", info["by_hand"])
        for gone in ("can_update", "blocker", "state"):
            self.assertNotIn(gone, info)

    def test_the_release_check_can_be_turned_off_under_either_name(self):
        for key in ("TINTERO_UPDATE_CHECK", "MAYA_UPDATE_CHECK"):
            with self.subTest(key=key), mock.patch.dict(os.environ, {key: "0"}), \
                    mock.patch.object(U.urllib.request, "urlopen") as net:
                self.assertFalse(U.Updater(self.version(), root=self.pkg).check(force=True)["enabled"])
                net.assert_not_called()

    def test_tintero_name_wins_over_the_maya_name(self):
        with mock.patch.dict(os.environ, {"TINTERO_UPDATE_CHECK": "1", "MAYA_UPDATE_CHECK": "0"}):
            self.assertTrue(U.Updater("0.1.0").enabled())
        with mock.patch.dict(os.environ, {"TINTERO_UPDATE_CHECK": "0", "MAYA_UPDATE_CHECK": "1"}):
            self.assertFalse(U.Updater("0.1.0").enabled())

    @unittest.skipUnless(HAVE_GIT, "git is not installed")
    def test_a_checkout_keeps_asking_its_own_origin(self):
        for url, repo in (("git@github.com:SomeFork/tintero.git", "SomeFork/tintero"),
                          ("https://github.com/GodGMN/tintero", "GodGMN/tintero"),
                          ("https://example.org/mirror/tintero.git", U.REPO)):          # not GitHub: the fallback
            with self.subTest(origin=url):
                co = self.tmp / "co" / hex(abs(hash(url)))
                co.mkdir(parents=True, exist_ok=True)
                sh(co, "init")
                sh(co, "remote", "add", "origin", url)
                (co / "VERSION").write_text(self.version() + "\n")
                info, req = self.check("v" + self.version(), root=co)
                self.assertEqual(req.full_url, f"https://api.github.com/repos/{repo}/releases/latest")
                self.assertEqual(info["latest"]["repo"], repo)

    def test_a_tag_that_is_not_a_version_is_refused(self):
        info, _ = self.check("nightly")
        self.assertIn("could not be reached", info["error"])
        self.assertFalse(info["newer"])


class ByHand(unittest.TestCase):
    """The steps by hand follow how this copy was installed."""

    def updater(self, git=False, docker=False):
        root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, root, ignore_errors=True)
        if git:
            (root / ".git").mkdir()
        u = U.Updater("1.0.0", root=root)
        u.latest = {"version": "1.0.1", "tag": "v1.0.1"}
        marker = root / "dockerenv"
        if docker:
            marker.touch()
        patch = mock.patch.object(U, "DOCKERENV", marker)
        patch.start()
        self.addCleanup(patch.stop)
        return u

    def test_a_checkout_pulls_and_rebuilds(self):
        u = self.updater(git=True, docker=True)          # (a checkout mounted into a container is still a checkout)
        self.assertEqual(u.install_kind(), "git")
        self.assertIn("git pull", u.info()["by_hand"])
        self.assertIn("rebuild", u.info()["by_hand"])

    def test_a_container_pulls_the_new_image(self):
        u = self.updater(docker=True)
        self.assertEqual(u.install_kind(), "docker")
        self.assertIn("docker pull ghcr.io/godgmn/tintero:v1.0.1-cuda", u.info()["by_hand"])
        u.latest = None
        self.assertIn("docker pull the new release's image", u.info()["by_hand"])

    def test_an_archive_downloads_the_release(self):
        u = self.updater()
        self.assertEqual(u.install_kind(), "archive")
        self.assertIn("download the new release", u.info()["by_hand"])

    def test_the_answer_keeps_the_fields_the_web_app_reads(self):
        info = self.updater().info()
        self.assertEqual(set(info), {"current", "enabled", "latest", "newer", "checked", "error", "by_hand"})


if __name__ == "__main__":
    unittest.main()
