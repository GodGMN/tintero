"""The web app's About > Updates: is a newer Tintero release out, and how to install it by hand.

The check asks GitHub for the latest release of the repository this folder was cloned from (git's origin; else
GodGMN/tintero, which is what a Docker image or a release archive has: no .git) - only when the web app asks, at
most every six hours (TINTERO_UPDATE_CHECK=0 or MAYA_UPDATE_CHECK=0 turns it off).  The server never updates itself:
`by_hand` says how, for a git checkout, a Docker container or a release archive."""
import json
import os
import re
import subprocess
import threading
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = "GodGMN/tintero"           # the releases of installs that are not a git checkout
UPDATE_CHECK_ENV = ("TINTERO_UPDATE_CHECK", "MAYA_UPDATE_CHECK")   # the first one set decides; "0" turns the check off
DOCKERENV = Path("/.dockerenv")      # Docker writes it at the root of every container
CHECK_EVERY = 6 * 3600
RETRY_AFTER = 10 * 60               # GitHub not reached: ask again after this
TAG = re.compile(r"^v?(\d+)\.(\d+)\.(\d+)$")


def vtuple(v):
    m = TAG.match(str(v or "").strip())
    return tuple(int(x) for x in m.groups()) if m else None


def git(root, *args, timeout=60):
    return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, timeout=timeout,
                          stdin=subprocess.DEVNULL)


def origin_repo(root=ROOT) -> str:
    """owner/name of the GitHub repository this folder was cloned from (a fork checks its own releases)."""
    try:
        r = git(root, "remote", "get-url", "origin", timeout=10)
    except (OSError, subprocess.SubprocessError):
        return REPO
    m = re.search(r"github\.com[:/]([\w.-]+/[\w.-]+?)(?:\.git)?/?$", r.stdout.strip())
    return m.group(1) if r.returncode == 0 and m else REPO


def summary(notes: str) -> str:
    """A release's first sentence (the notes open with one bold summary sentence)."""
    for ln in (notes or "").splitlines():
        ln = ln.strip()
        if ln and not ln.startswith("#"):
            return re.sub(r"[*_`]", "", ln)[:300]
    return ""


class Updater:
    def __init__(self, current: str | None, root: Path = ROOT):
        self.current = current
        self.root = Path(root)
        self.lock = threading.Lock()       # one check at a time
        self.latest = None                 # {"version", "url", "summary", "published"}
        self.checked = 0.0
        self.next_check = 0.0
        self.error = None

    # ---------------------------------------------------------------- is there a newer release
    def enabled(self) -> bool:
        value = next((os.environ[k] for k in UPDATE_CHECK_ENV if k in os.environ), "1")
        return value.strip() != "0"

    def check(self, force: bool = False) -> dict:
        if self.enabled() and (force or time.time() >= self.next_check):
            with self.lock:
                if force or time.time() >= self.next_check:
                    self._fetch_latest()
        return self.info()

    def _fetch_latest(self):
        repo = origin_repo(self.root) if (self.root / ".git").exists() else REPO
        req = urllib.request.Request(f"https://api.github.com/repos/{repo}/releases/latest",
                                     headers={"Accept": "application/vnd.github+json",
                                              "User-Agent": f"tintero/{self.current or '?'}"})
        try:
            with urllib.request.urlopen(req, timeout=8) as r:
                rel = json.loads(r.read().decode("utf-8"))
            tag = str(rel.get("tag_name") or "")
            if not vtuple(tag):
                raise ValueError(f"the latest release's tag is not a version ({tag[:40]!r})")
            self.latest = {"version": tag.lstrip("v"), "tag": tag, "url": rel.get("html_url"),
                           "summary": summary(rel.get("body") or ""), "published": rel.get("published_at"),
                           "repo": repo}
            self.error = None
            self.checked = time.time()
            self.next_check = self.checked + CHECK_EVERY
        except (OSError, ValueError) as e:              # offline, GitHub's rate limit, a proxy: say so, ask later
            self.error = f"GitHub could not be reached ({getattr(e, 'reason', None) or e})"
            self.next_check = time.time() + RETRY_AFTER

    def newer(self) -> bool:
        cur, new = vtuple(self.current), vtuple(self.latest and self.latest["version"])
        return bool(cur and new and new > cur)

    def install_kind(self) -> str:
        """How this copy was installed: "git" (a checkout), "docker" (a container) or "archive" (anything else)."""
        if (self.root / ".git").exists():
            return "git"
        if DOCKERENV.exists():
            return "docker"
        return "archive"

    def by_hand(self) -> str:
        kind = self.install_kind()
        if kind == "git":
            return "git pull, rebuild the engine (cmake --build, as in the README), then start Tintero again"
        if kind == "docker":
            tag = (self.latest or {}).get("tag")
            image = f"ghcr.io/godgmn/tintero:{tag}-cuda (or -hip)" if tag else "the new release's image"
            return f"docker pull {image}, then recreate the container with it"
        return "download the new release from GitHub into a new folder"

    def info(self) -> dict:
        return {"current": self.current, "enabled": self.enabled(), "latest": self.latest, "newer": self.newer(),
                "checked": self.checked or None, "error": self.error, "by_hand": self.by_hand()}
