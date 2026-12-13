#!/usr/bin/env python3
"""Packaging checks for tools/ik2_ablate/: which of its files ship and which stay in the repository.

Nothing here opens the lab's scripts or data: the checks read file names, the manifest and the packaging scripts, and
the staging runs on throwaway fixture trees.
"""
from __future__ import annotations

import json
import pathlib
import re
import subprocess
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
LAB = ROOT / "tools" / "ik2_ablate"
STAGE = ROOT / "docker" / "stage-ik2-tools.sh"
MANIFEST = json.loads((LAB / "MANIFEST.json").read_text())


def manifest_names():
    runtime = set(MANIFEST["runtime_assets"])
    development = {name for names in MANIFEST["development_only"].values() for name in names}
    return runtime, development


def lab_files():
    paths = subprocess.check_output(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard", "--", "."],
        cwd=LAB, text=True,
    )
    return {name for name in paths.split("\0") if name != "MANIFEST.json" and (LAB / name).is_file()}


def docker_ignored(rel_path: str, patterns: list[str]) -> bool:
    """The .dockerignore rules this repository uses: `*` stays inside one path segment, a matched directory takes
    its files with it, `!` re-includes, the last rule that matches wins."""
    parts = rel_path.split("/")
    parents = ["/".join(parts[:i]) for i in range(1, len(parts) + 1)]
    ignored = False
    for pattern in patterns:
        negate = pattern.startswith("!")
        body = pattern[1:] if negate else pattern
        regex = re.compile("".join("[^/]*" if c == "*" else re.escape(c) for c in body.rstrip("/")) + r"\Z")
        if any(regex.match(p) for p in parents):
            ignored = not negate
    return ignored


def dockerignore_patterns() -> list[str]:
    lines = (ROOT / ".dockerignore").read_text().splitlines()
    return [line.strip() for line in lines if line.strip() and not line.startswith("#")]


def run_stage(root: pathlib.Path, context: pathlib.Path) -> None:
    subprocess.run(["sh", str(STAGE), str(root), str(context)], check=True, capture_output=True)


def tree(path: pathlib.Path) -> set[str]:
    return {p.relative_to(path).as_posix() for p in path.rglob("*") if p.is_file()}


class ManifestTests(unittest.TestCase):
    def test_every_lab_file_is_listed_once(self):
        runtime, development = manifest_names()
        self.assertFalse(runtime & development, "a file is both runtime and development-only")
        listed = runtime | development
        present = lab_files()
        self.assertEqual(sorted(present - listed), [], "files in tools/ik2_ablate/ that MANIFEST.json does not list")
        self.assertEqual(sorted(listed - present), [], "MANIFEST.json lists files that are not there")

    def test_runtime_assets_are_the_directions(self):
        runtime, _ = manifest_names()
        self.assertTrue(runtime)
        for name in runtime:
            self.assertTrue(name.startswith("directions/"), name)
        self.assertIn("directions/v21-pc4.f32", runtime)

    def test_service_image_reads_the_runtime_asset(self):
        # docker/start-ik2-gfx1100.sh opens /opt/tintero/ablate/v21-pc4.f32; package-ik2-gfx1100.sh fills ablate/ from directions/
        start = (ROOT / "docker" / "start-ik2-gfx1100.sh").read_text()
        package = (ROOT / "docker" / "package-ik2-gfx1100.sh").read_text()
        self.assertIn("/opt/tintero/ablate/v21-pc4.f32", start)
        self.assertIn('"$root/tools/ik2_ablate/directions/."', package)
        self.assertIn('"$context/ablate/"', package)

    def test_qwen4_direction_and_release_workflows(self):
        import hashlib

        qdir = ROOT / "tools" / "qwen4_ablate" / "directions"
        vec = qdir / "r2_perlayer_mean2k_pc3.f32"
        meta = json.loads((qdir / "r2_perlayer_mean2k_pc3.json").read_text())
        self.assertTrue(vec.is_file())
        self.assertEqual(vec.stat().st_size, 40 * 2 * 2048 * 4)
        self.assertEqual(hashlib.sha256(vec.read_bytes()).hexdigest(), meta["sha256"])
        self.assertEqual(meta["file"], vec.name)
        self.assertEqual(meta["shape"], [40, 2, 2048])

        patterns = dockerignore_patterns()
        self.assertFalse(docker_ignored("tools/qwen4_ablate/directions/r2_perlayer_mean2k_pc3.f32", patterns))
        self.assertFalse(docker_ignored("tools/qwen4_ablate/directions/r2_perlayer_mean2k_pc3.json", patterns))

        for wf in ("windows-package.yml", "metal-package.yml"):
            text = (ROOT / ".github" / "workflows" / wf).read_text()
            self.assertIn("tools/ik2_ablate/directions", text, wf)
            self.assertIn("tools/qwen4_ablate/directions", text, wf)

    def test_start_ik2_gfx1100_ablate_mode_parity(self):
        import os

        start = ROOT / "docker" / "start-ik2-gfx1100.sh"
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            stub = tmp_path / "python3"
            stub.write_text(
                "#!/bin/sh\n"
                "printf 'IK2_ABLATE=%s\\nIK2_ABLATE_SCALE=%s\\nIK2_ABLATE_VISITS=%s\\n"
                "IK2_ABLATE_KEEP_NORM=%s\\nIK2_ABLATE_MODE=%s\\n' "
                "\"${IK2_ABLATE-UNSET}\" \"${IK2_ABLATE_SCALE-UNSET}\" \"${IK2_ABLATE_VISITS-UNSET}\" "
                "\"${IK2_ABLATE_KEEP_NORM-UNSET}\" \"${IK2_ABLATE_MODE-UNSET}\"\n"
            )
            stub.chmod(0o755)
            base_env = {k: v for k, v in os.environ.items() if not k.startswith("IK2_ABLATE")}
            base_env["PATH"] = f"{tmp_path}:{base_env.get('PATH', '')}"

            def run_start(extra_env):
                return subprocess.run(
                    ["sh", str(start)], cwd=tmp_path, env={**base_env, **extra_env},
                    capture_output=True, text=True,
                )

            def parse(res):
                self.assertEqual(res.returncode, 0, res.stderr)
                return dict(line.split("=", 1) for line in res.stdout.strip().splitlines())

            # off clears IK2_ABLATE and exports IK2_ABLATE_MODE=off.
            off = parse(run_start({"IK2_ABLATE_MODE": "off", "IK2_ABLATE": "/tmp/custom.f32"}))
            self.assertEqual(off["IK2_ABLATE"], "UNSET")
            self.assertEqual(off["IK2_ABLATE_MODE"], "off")

            # on exports default direction and parameters and keeps IK2_ABLATE_MODE.
            on = parse(run_start({"IK2_ABLATE_MODE": "cyber"}))
            self.assertEqual(on["IK2_ABLATE"], "/opt/tintero/ablate/v21-pc4.f32")
            self.assertEqual(on["IK2_ABLATE_SCALE"], "1.6")
            self.assertEqual(on["IK2_ABLATE_VISITS"], "22:48")
            self.assertEqual(on["IK2_ABLATE_KEEP_NORM"], "1")
            self.assertEqual(on["IK2_ABLATE_MODE"], "cyber")

            # explicit empty IK2_ABLATE under default/auto keeps it empty.
            empty = parse(run_start({"IK2_ABLATE": ""}))
            self.assertEqual(empty["IK2_ABLATE"], "")

            # invalid mode exits non-zero.
            bad = run_start({"IK2_ABLATE_MODE": "bogus"})
            self.assertNotEqual(bad.returncode, 0)
            self.assertIn("Unknown IK2_ABLATE_MODE", bad.stderr)


class StageTests(unittest.TestCase):
    def test_fixture_tree_leaves_the_lab_out(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, context = pathlib.Path(tmp, "repo"), pathlib.Path(tmp, "context")
            for rel in ["tools/ik2_ablate/directions/dir.f32", "tools/ik2_ablate/lab.sh", "tools/ik2_ablate/job.py",
                        "tools/ik2/template.txt", "tools/ik2_bench.py", "tools/ik2_nv_bench.hip",
                        "tools/strata_tokenizer.py", "tools/gguf_reader.py", "tools/gguf_writer.py",
                        "tools/maya_names.py", "tools/ablate_fit.py",
                        "tools/needle_bench.py", "tools/inkling2_gguf.py", "tools/test_unrelated.py"]:
                path = root / rel
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("fixture\n")
            run_stage(root, context)
            staged = tree(context)
            self.assertEqual({p for p in staged if p.startswith("tools/ik2_ablate")}, set())
            self.assertEqual(staged, {
                "tools/ik2/template.txt", "tools/ik2_bench.py", "tools/ik2_nv_bench.hip", "tools/strata_tokenizer.py",
                "tools/gguf_reader.py", "tools/gguf_writer.py", "tools/maya_names.py",
                "tools/ablate_fit.py", "tools/needle_bench.py", "tools/inkling2_gguf.py"})

    def test_repository_tools_stage_without_the_lab(self):
        with tempfile.TemporaryDirectory() as tmp:
            context = pathlib.Path(tmp)
            run_stage(ROOT, context)
            staged = tree(context)
            self.assertEqual(sorted(p for p in staged if "ik2_ablate" in p), [])
            for needed in ["tools/ik2_bench.py", "tools/ik2_compare_decode.py", "tools/ablate_fit.py",
                           "tools/gguf_reader.py", "tools/inkling2_gguf.py"]:
                self.assertIn(needed, staged)

    def test_package_script_uses_the_stage_helper(self):
        package = (ROOT / "docker" / "package-ik2-gfx1100.sh").read_text()
        self.assertIn('docker/stage-ik2-tools.sh', package)
        self.assertNotIn('"$root/tools"/ik2*', package)


class DockerignoreTests(unittest.TestCase):
    def test_release_builds_drop_the_lab_and_keep_the_runtime_assets(self):
        patterns = dockerignore_patterns()
        runtime, development = manifest_names()
        for name in sorted(development):
            self.assertTrue(docker_ignored(f"tools/ik2_ablate/{name}", patterns), name)
        for name in sorted(runtime):
            self.assertFalse(docker_ignored(f"tools/ik2_ablate/{name}", patterns), name)

    def test_other_tools_still_ship(self):
        patterns = dockerignore_patterns()
        for rel in ["tools/ik2_bench.py", "tools/ablate_fit.py", "tools/test_ablate_fit.py", "tools/gguf_reader.py",
                    "serve/server.py", "tintero.py", "maya.py"]:
            self.assertFalse(docker_ignored(rel, patterns), rel)

    def test_tests_of_unshipped_code_stay_out(self):
        patterns = dockerignore_patterns()
        for rel in ["tools/test_ik2_grade.py", "tools/test_apply_lora_gguf.py", "tools/test_ik2_ablate_packaging.py"]:
            self.assertTrue(docker_ignored(rel, patterns), rel)

    def test_matcher_follows_docker_rules(self):
        rules = ["a/*", "!a/keep", "b.py"]
        self.assertTrue(docker_ignored("a/x.py", rules))
        self.assertFalse(docker_ignored("a/keep/f.bin", rules))
        self.assertTrue(docker_ignored("b.py", rules))
        self.assertFalse(docker_ignored("c/b.py", rules))


if __name__ == "__main__":
    unittest.main()
