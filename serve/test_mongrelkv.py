"""Comprehensive unit + live HTTP integration tests for Tintero MongrelKV support (`serve/mongrelkv.py` + `serve/server.py`)."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from serve import mongrelkv as mk_srv
from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, MockEngine, Service, _mongrel_kv_supported_formats, serve


def _resolve_conformance_dir() -> Path:
    env = os.environ.get("MONGRELKV_CONFORMANCE_DIR", "").strip()
    if env and (Path(env) / "vectors.json").is_file():
        return Path(env)
    here = Path(__file__).resolve()
    for parent in here.parents:
        cand = parent / "mongrelkv" / "conformance"
        if (cand / "vectors.json").is_file():
            return cand
    raise unittest.SkipTest("MONGRELKV_CONFORMANCE_DIR not found")


def _http_req(port: int, method: str, path: str, body: bytes | dict | None = None, headers: dict[str, str] | None = None):
    hdrs = dict(headers or {})
    data: bytes | None = None
    if isinstance(body, dict):
        data = json.dumps(body).encode("utf-8")
        hdrs.setdefault("Content-Type", "application/json")
    elif isinstance(body, (bytes, bytearray)):
        data = bytes(body)
    req = Request(f"http://127.0.0.1:{port}{path}", data=data, headers=hdrs, method=method)
    try:
        with urlopen(req, timeout=10) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except HTTPError as err:
        raw = err.read().decode("utf-8")
        try:
            parsed = json.loads(raw)
        except ValueError:
            parsed = {"raw": raw}
        return err.code, parsed


class _CapturingMockEngine(MockEngine):
    def __init__(self, tok, script):
        super().__init__(tok, script)
        self.seen_samplings: list[dict] = []
        self.seen_max_news: list[int] = []

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.seen_samplings.append(dict(sampling or {}))
        self.seen_max_news.append(int(max_new))
        yield from super().generate(ids, max_new, sampling, cancel, embeddings=embeddings)


def _start_test_server(policy: mk_srv.MongrelKVPolicy | None = None):
    tok = ByteTokenizer()
    tpl = ChatTemplate(Path(__file__).resolve().parent / "chat_template.jinja")
    eng = _CapturingMockEngine(tok, ["Hello from Tintero MongrelKV test."])
    svc = Service(eng, tok, tpl, model_name="qwen4-test", mongrel_kv_policy=policy)
    httpd = serve(svc, host="127.0.0.1", port=0)
    return httpd, httpd.server_port, svc, eng


class TestTinteroMongrelKV(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.conf = _resolve_conformance_dir()
        cls.vectors = json.loads((cls.conf / "vectors.json").read_text(encoding="utf-8"))

    def test_disabled_by_default_zero_overhead_and_fail_closed(self) -> None:
        httpd, port, svc, eng = _start_test_server(policy=None)
        try:
            st, body = _http_req(port, "GET", "/v1/status")
            self.assertEqual(st, 200)
            self.assertNotIn("supports_mongrel_kv_v2", body)

            st, props = _http_req(port, "GET", "/props")
            self.assertEqual(st, 200)
            self.assertNotIn("supports_mongrel_kv_v2", props)

            # Standard request runs with zero overhead and escapes forged mongrelkv: cache_salt
            st, resp = _http_req(
                port,
                "POST",
                "/v1/chat/completions",
                {
                    "model": "qwen4-test",
                    "messages": [{"role": "user", "content": "hi"}],
                    "max_tokens": 16,
                    "cache_salt": "mongrelkv:forged",
                },
            )
            self.assertEqual(st, 200)
            self.assertEqual(eng.seen_samplings[-1].get("cache_salt"), "standard:mongrelkv:forged")

            # Any MongrelKV request fails closed HTTP 400 when disabled
            st, err = _http_req(
                port,
                "POST",
                "/v1/chat/completions",
                {
                    "model": "qwen4-test",
                    "messages": [{"role": "user", "content": "hi"}],
                    "max_tokens": 16,
                    "mongrel_kv_page_path": "mhsp_v1.mhsp",
                },
            )
            self.assertEqual(st, 400)
            self.assertEqual(err["error"]["code"], "security_violation")

            # Page store endpoints also fail closed when disabled
            st, _ = _http_req(port, "PUT", "/v1/mongrelkv/pages/doc1", b"MHSP1234")
            self.assertEqual(st, 400)
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_normative_security_salt_golden_and_manifest_hardening(self) -> None:
        # Exact normative spec/SECURITY.md §5 golden vector
        golden = self.vectors["security"]["cache_salt_golden"]
        got = mk_srv.compute_cache_salt(
            golden["tenant_id"],
            golden["pos_offset"],
            golden["system_prompt_sha256"],
            golden["base_fingerprint"],
            golden["page_sha256s"],
        )
        self.assertEqual(got, golden["expected_salt"])
        # Order sensitivity + embedded NUL rejection
        rev = mk_srv.compute_cache_salt(
            golden["tenant_id"],
            golden["pos_offset"],
            golden["system_prompt_sha256"],
            golden["base_fingerprint"],
            list(reversed(golden["page_sha256s"])),
        )
        self.assertNotEqual(rev, golden["expected_salt"])
        with self.assertRaises(mk_srv.MongrelKVRequestError):
            mk_srv.compute_cache_salt("bad\x00tenant", 0, "", "", [])

        # Duplicate JSON key, unknown/unsigned top-level field, string base_fingerprint, unbound HMAC,
        # missing .raw when content_hash/checksum declared, and model-dir mindfall_base_fingerprint.json!
        with tempfile.TemporaryDirectory() as td:
            pages = Path(td) / "pages"
            model_dir = Path(td) / "model"
            pages.mkdir()
            model_dir.mkdir()
            mhsp_src = self.conf / "positive" / "mhsp_v1.mhsp"
            shutil.copy2(mhsp_src, pages / "q.mhsp")

            pol = mk_srv.MongrelKVPolicy(allowed_dirs=[str(pages)])

            # Duplicate JSON key (including \uXXXX escape) rejected
            (pages / "q.manifest.json").write_text('{"family":"qwen4","fam\\u0069ly":"qwen4"}', encoding="utf-8")
            with self.assertRaises(mk_srv.MongrelKVRequestError) as cm:
                mk_srv.validate_and_prepare_request({"mongrel_kv_page_path": "q.mhsp"}, policy=pol, store=None)
            self.assertEqual(cm.exception.code, "security_violation")

            # Unknown/unsigned top-level alias rejected
            (pages / "q.manifest.json").write_text('{"vo_basis_sha256":"' + "a" * 64 + '"}', encoding="utf-8")
            with self.assertRaises(mk_srv.MongrelKVRequestError) as cm:
                mk_srv.validate_and_prepare_request({"mongrel_kv_page_path": "q.mhsp"}, policy=pol, store=None)
            self.assertEqual(cm.exception.code, "security_violation")

            # String base_fingerprint rejected
            (pages / "q.manifest.json").write_text('{"base_fingerprint":"' + "a" * 64 + '"}', encoding="utf-8")
            with self.assertRaises(mk_srv.MongrelKVRequestError) as cm:
                mk_srv.validate_and_prepare_request({"mongrel_kv_page_path": "q.mhsp"}, policy=pol, store=None)
            self.assertEqual(cm.exception.code, "security_violation")

            # Non-empty content_hash without .raw MUST fail closed even WITHOUT HMAC
            (pages / "q.manifest.json").write_text(json.dumps({"content_hash": "b" * 64}), encoding="utf-8")
            with self.assertRaises(mk_srv.MongrelKVRequestError) as cm:
                mk_srv.validate_and_prepare_request({"mongrel_kv_page_path": "q.mhsp"}, policy=pol, store=None)
            self.assertEqual(cm.exception.code, "security_violation")

            # valid_to_ts == 0 is unbounded (must NOT expire!)
            (pages / "q.manifest.json").write_text(json.dumps({"valid_to_ts": 0}), encoding="utf-8")
            prep = mk_srv.validate_and_prepare_request({"mongrel_kv_page_path": "q.mhsp"}, policy=pol, store=None)
            self.assertIsNotNone(prep)

            # Hybrid captured_token_origin != 0 rejected
            (pages / "q.manifest.json").write_text(json.dumps({"captured_token_origin": 4}), encoding="utf-8")
            with self.assertRaises(mk_srv.MongrelKVRequestError) as cm:
                mk_srv.validate_and_prepare_request({"mongrel_kv_page_path": "q.mhsp"}, policy=pol, store=None)
            self.assertEqual(cm.exception.code, "security_violation")

            # Unbound HMAC fixture rejected
            sec_dir = self.conf / "security"
            unbound = sec_dir / "unbound_hmac_manifest.json"
            if unbound.is_file():
                shutil.copy2(unbound, pages / "q.manifest.json")
                hmac_pol = mk_srv.MongrelKVPolicy(
                    allowed_dirs=[str(pages)],
                    hmac_key=b"test-mongrelkv-hmac-key-2026",
                    require_hmac=True,
                )
                with self.assertRaises(mk_srv.MongrelKVRequestError) as cm:
                    mk_srv.validate_and_prepare_request({"mongrel_kv_page_path": "q.mhsp"}, policy=hmac_pol, store=None)
                self.assertEqual(cm.exception.code, "security_violation")

            # Trusted model-dir mindfall_base_fingerprint.json applied cleanly; symlink rejected
            vo_hex = "c" * 64
            (model_dir / "mindfall_base_fingerprint.json").write_text(
                json.dumps({
                    "schema": "mindfall.base_vo_fingerprint.v1",
                    "vo_basis_sha256": vo_hex,
                    "is_oscar_rv_folded": True,
                }),
                encoding="utf-8",
            )
            mpol = mk_srv.MongrelKVPolicy(allowed_dirs=[str(pages)])
            self.assertTrue(mk_srv.apply_model_dir_base_fingerprint(model_dir, mpol))
            self.assertEqual(mpol.expected_base_fingerprint, vo_hex)
            self.assertTrue(mpol.check_is_oscar_rv_folded and mpol.expected_is_oscar_rv_folded)

            # Conflict with CLI flag fails closed
            cpol = mk_srv.MongrelKVPolicy(allowed_dirs=[str(pages)], expected_base_fingerprint="d" * 64)
            with self.assertRaises(mk_srv.MongrelKVRequestError) as cm:
                mk_srv.apply_model_dir_base_fingerprint(model_dir, cpol)
            self.assertEqual(cm.exception.code, "security_violation")

            # Symlinked model-dir base_fingerprint rejected
            ext = Path(td) / "ext.json"
            ext.write_text((model_dir / "mindfall_base_fingerprint.json").read_text(encoding="utf-8"), encoding="utf-8")
            (model_dir / "mindfall_base_fingerprint.json").unlink()
            os.symlink(ext, model_dir / "mindfall_base_fingerprint.json")
            with self.assertRaises(mk_srv.MongrelKVRequestError) as cm:
                mk_srv.apply_model_dir_base_fingerprint(model_dir, mk_srv.MongrelKVPolicy(allowed_dirs=[str(pages)]))
            self.assertEqual(cm.exception.code, "security_violation")

            # GEN whitespace/control-char injection in relative path rejected
            for bad_path in ("a b.mhsp", "a\tb.mhsp", "a\nb.mhsp", "a\x7fb.mhsp"):
                with self.assertRaises(mk_srv.MongrelKVRequestError) as cm:
                    mk_srv.validate_and_prepare_request({"mongrel_kv_page_path": bad_path}, policy=pol, store=None)
                self.assertEqual(cm.exception.code, "security_violation")

            # Complete thinking/reasoning/budget/multimodal bypass matrix rejected
            (pages / "q.manifest.json").unlink()
            for bypass in (
                {"enable_thinking": True},
                {"enable_thinking": "true"},
                {"enable_thinking": 1},
                {"chat_template_kwargs": {"enable_thinking": True}},
                {"chat_template_kwargs": {"reasoning_effort": "high"}},
                {"chat_template_kwargs": {"thinking_mode": "high"}},
                {"chat_template_kwargs": {"preserve_thinking": True}},
                {"chat_template_kwargs": {"thinking": {"type": "enabled"}}},
                {"chat_template_kwargs": {"thinking_budget": 1024}},
                {"thinking": {"type": "enabled"}},
                {"thinking": {"type": "adaptive"}},
                {"thinking": {"type": "disabled", "budget_tokens": 128}},
                {"thinking": {}},
                {"thinking": True},
                {"reasoning": {"effort": "medium"}},
                {"reasoning": {"max_tokens": 256}},
                {"reasoning": {"budget_tokens": 256}},
                {"reasoning": {"summary": "auto"}},
                {"reasoning_effort": "low"},
                {"effort": "high"},
                {"effort_name": "high"},
                {"chat_template_kwargs": {"effort_name": "high"}},
                {"chat_template_kwargs": {"max_thinking_tokens": 512}},
                {"output_config": {"effort": "high"}},
                {"output_config": "high"},
                {"reasoning_budget_tokens": 2048},
                {"reasoning_budget": 1024},
                {"thinking_token_budget": 1024},
                {"thinking_budget": 512},
                {"thinking_budget_tokens": 256},
                {"reasoning_max_tokens": 128},
                {"max_thinking_tokens": 512},
                {"preserve_thinking": True},
            ):
                with self.assertRaises(mk_srv.MongrelKVRequestError, msg=f"not blocked: {bypass}") as cm:
                    mk_srv.validate_and_prepare_request({"mongrel_kv_page_path": "q.mhsp", **bypass}, policy=pol, store=None)
                self.assertEqual(cm.exception.code, "security_violation", f"wrong code for {bypass}")

            # Multimodal part without "type" key also rejected
            with self.assertRaises(mk_srv.MongrelKVRequestError) as cm:
                mk_srv.validate_and_prepare_request(
                    {
                        "mongrel_kv_page_path": "q.mhsp",
                        "messages": [{"role": "user", "content": [{"image_url": {"url": "https://example.test/a.png"}}]}],
                    },
                    policy=pol,
                    store=None,
                )
            self.assertEqual(cm.exception.code, "invalid_request")

    def test_live_http_endpoints_bound_bundle_posix_confinement_and_architecture_gating(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            pages = Path(td) / "pages"
            outside = Path(td) / "outside"
            pages.mkdir()
            outside.mkdir()

            mhsp_bytes = (self.conf / "positive" / "mhsp_v1.mhsp").read_bytes()
            mkkv_bytes = (self.conf / "positive" / "mkkv_v1_bf16.mkkv").read_bytes()
            chsp_bytes = (self.conf / "positive" / "chsp_v1.chsp").read_bytes()

            (pages / "q4.mhsp").write_bytes(mhsp_bytes)
            (pages / "g4.mkkv").write_bytes(mkkv_bytes)
            (pages / "c3.chsp").write_bytes(chsp_bytes)

            # Bound HMAC + .raw + system_prompt_sha256 + base_fingerprint bundle
            sys_prompt = "You are Tintero."
            sys_sha = hashlib.sha256(sys_prompt.encode("utf-8")).hexdigest()
            vo_sha = "1" * 64
            raw_bytes = b"verified source text"
            hmac_key = b"tintero-secret-hmac-key"
            key_file = Path(td) / "hmac.key"
            key_file.write_bytes(hmac_key + b"\n")
            os.chmod(key_file, 0o600)
            self.assertEqual(mk_srv.load_hmac_key_file(str(key_file)), hmac_key)

            # World-readable HMAC key file MUST fail closed
            bad_key_file = Path(td) / "bad.key"
            bad_key_file.write_bytes(hmac_key)
            os.chmod(bad_key_file, 0o644)
            with self.assertRaises(mk_srv.MongrelKVRequestError) as cm:
                mk_srv.load_hmac_key_file(str(bad_key_file))
            self.assertEqual(cm.exception.code, "security_violation")

            (pages / "bound.mhsp").write_bytes(mhsp_bytes)
            (pages / "bound.raw").write_bytes(raw_bytes)
            from mongrelkv import parse_mhsp, sign_manifest_hmac
            mhsp_parsed = parse_mhsp(mhsp_bytes)
            m_obj = {
                "memory_id": 1,
                "revision_id": 1,
                "parent_id": None,
                "lineage_id": 1,
                "principal_scope": [1, 1],
                "policy_generation": 1,
                "transaction_generation": 1,
                "valid_from_ts": 1700000000,
                "valid_to_ts": 0,
                "content_hash": hashlib.sha256(raw_bytes).hexdigest(),
                "source_byte_ranges": [],
                "tokenizer_fingerprint": bytes(mhsp_parsed.envelope.tokenizer_fingerprint).hex(),
                "token_ids": [int(t) for t in mhsp_parsed.tok_hist],
                "byte_token_map": [],
                "embedder_fingerprint": "none",
                "representation_kind": "hybrid_state_page",
                "model_fingerprint": bytes(mhsp_parsed.envelope.model_fingerprint).hex(),
                "adapter_fingerprint": bytes(mhsp_parsed.envelope.adapter_fingerprint).hex(),
                "layer_set": [0],
                "shape": [int(mhsp_parsed.envelope.n_pos)],
                "dtype": "f16",
                "quantization": "f16",
                "position_contract": "full_prefix",
                "payload_reference": "bound.mhsp",
                "checksum": hashlib.sha256(raw_bytes + b"\x01" + mhsp_bytes).hexdigest(),
                "family": "qwen4",
                "system_prompt_sha256": sys_sha,
                "enable_thinking": False,
                "base_fingerprint": {
                    "schema": "mindfall.base_vo_fingerprint.v1",
                    "vo_basis_sha256": vo_sha,
                    "is_oscar_rv_folded": False,
                },
            }
            m_obj["manifest_hmac_hex"] = sign_manifest_hmac(m_obj, hmac_key)
            (pages / "bound.manifest.json").write_text(json.dumps(m_obj, indent=2), encoding="utf-8")

            # POSIX symlink + FIFO confinement fixtures
            (outside / "secret.mhsp").write_bytes(mhsp_bytes)
            os.symlink(outside / "secret.mhsp", pages / "escape_link.mhsp")
            os.symlink(pages / "q4.mhsp", pages / "intra_link.mhsp")
            os.symlink(outside, pages / "sub_link")
            os.mkfifo(pages / "fifo.mhsp")

            # Start live server with bound HMAC policy (test /v1/chat/completions, /v1/responses, /v1/messages)
            bound_pol = mk_srv.MongrelKVPolicy(
                allowed_dirs=[str(pages)],
                hmac_key=hmac_key,
                hmac_key_file=str(key_file),
                require_hmac=True,
                require_system_prompt_sha256=True,
                expected_system_prompt_sha256=sys_sha,
                require_base_fingerprint=True,
                expected_base_fingerprint=vo_sha,
                check_is_oscar_rv_folded=True,
                expected_is_oscar_rv_folded=False,
            )
            cli_args = bound_pol.to_engine_args()
            self.assertIn("--enable-mongrel-kv-dir", cli_args)
            self.assertIn("--mongrel-kv-hmac-key-file", cli_args)
            self.assertIn("--mongrel-kv-system-prompt-sha256", cli_args)
            self.assertIn("--mongrel-kv-base-fingerprint", cli_args)

            httpd, port, svc, eng = _start_test_server(policy=bound_pol)
            try:
                st, status = _http_req(port, "GET", "/v1/status")
                self.assertEqual(st, 200)
                self.assertTrue(status.get("supports_mongrel_kv_v2"))

                # Valid /v1/chat/completions with matching system prompt
                st, body = _http_req(
                    port,
                    "POST",
                    "/v1/chat/completions",
                    {
                        "model": "qwen4-test",
                        "messages": [
                            {"role": "system", "content": sys_prompt},
                            {"role": "user", "content": "summarize"},
                        ],
                        "max_tokens": 16,
                        "mongrel_kv_page_path": "bound.mhsp",
                    },
                )
                self.assertEqual(st, 200, body)
                prep = eng.seen_samplings[-1].get("_mongrel_kv")
                self.assertIsNotNone(prep)
                gen_keys = prep.engine_gen_keys()
                self.assertTrue(any(k == "mongrel_kv_path=bound.mhsp" for k in gen_keys))

                # Valid /v1/responses with matching instructions
                st, body = _http_req(
                    port,
                    "POST",
                    "/v1/responses",
                    {
                        "model": "qwen4-test",
                        "instructions": sys_prompt,
                        "input": "summarize",
                        "max_output_tokens": 16,
                        "mongrel_kv_page_path": "bound.mhsp",
                    },
                )
                self.assertEqual(st, 200, body)

                # Valid /v1/messages (Anthropic) with matching system
                st, body = _http_req(
                    port,
                    "POST",
                    "/v1/messages",
                    {
                        "model": "qwen4-test",
                        "system": sys_prompt,
                        "messages": [{"role": "user", "content": "summarize"}],
                        "max_tokens": 16,
                        "mongrel_kv_page_path": "bound.mhsp",
                    },
                )
                self.assertEqual(st, 200, body)

                # Mismatched system prompt on all 3 endpoints -> HTTP 400 security_violation
                for path, payload in (
                    ("/v1/chat/completions", {"model": "qwen4-test", "messages": [{"role": "system", "content": "wrong"}, {"role": "user", "content": "x"}], "max_tokens": 16, "mongrel_kv_page_path": "bound.mhsp"}),
                    ("/v1/responses", {"model": "qwen4-test", "instructions": "wrong", "input": "x", "max_output_tokens": 16, "mongrel_kv_page_path": "bound.mhsp"}),
                    ("/v1/messages", {"model": "qwen4-test", "system": "wrong", "messages": [{"role": "user", "content": "x"}], "max_tokens": 16, "mongrel_kv_page_path": "bound.mhsp"}),
                ):
                    st, err = _http_req(port, "POST", path, payload)
                    self.assertEqual(st, 400, f"{path} should reject mismatched system prompt")
                    self.assertEqual(err["error"]["code"], "security_violation")

                # /v1/completions fails closed when system_prompt_sha256 is required/present
                with self.assertRaises(mk_srv.MongrelKVRequestError) as cm:
                    mk_srv.validate_and_prepare_request(
                        {"mongrel_kv_page_path": "bound.mhsp", "prompt": "hi"},
                        policy=bound_pol,
                        store=None,
                        endpoint="completions",
                    )
                self.assertEqual(cm.exception.code, "security_violation")

                # Symlinks, traversal, intermediate dir symlink, FIFO -> ALL 400 security_violation
                for bad in ("../outside/secret.mhsp", "escape_link.mhsp", "intra_link.mhsp", "sub_link/secret.mhsp", "fifo.mhsp"):
                    st, err = _http_req(
                        port,
                        "POST",
                        "/v1/chat/completions",
                        {
                            "model": "qwen4-test",
                            "messages": [{"role": "system", "content": sys_prompt}, {"role": "user", "content": "x"}],
                            "max_tokens": 16,
                            "mongrel_kv_page_path": bad,
                        },
                    )
                    self.assertEqual(st, 400, f"should reject {bad}")
                    self.assertEqual(err["error"]["code"], "security_violation")
            finally:
                httpd.shutdown()
                httpd.server_close()

            # Test inline page store (PUT/GET/DELETE /v1/mongrelkv/pages) + tenant isolation + architecture gating
            inline_pol = mk_srv.MongrelKVPolicy(allowed_dirs=[str(pages)], allow_inline=True)
            httpd2, port2, svc2, eng2 = _start_test_server(policy=inline_pol)
            try:
                st, meta = _http_req(
                    port2,
                    "PUT",
                    "/v1/mongrelkv/pages/doc1",
                    mhsp_bytes,
                    headers={"X-MongrelKV-Tenant": "alice"},
                )
                self.assertEqual(st, 200, meta)
                self.assertEqual(meta["page_id"], "doc1")

                st, lst = _http_req(port2, "GET", "/v1/mongrelkv/pages", headers={"X-MongrelKV-Tenant": "alice"})
                self.assertEqual(st, 200)
                self.assertEqual(len(lst["data"]), 1)

                # Tenant bob CANNOT see or consume alice's page!
                st, err = _http_req(
                    port2,
                    "POST",
                    "/v1/chat/completions",
                    {
                        "model": "qwen4-test",
                        "messages": [{"role": "user", "content": "hi"}],
                        "max_tokens": 16,
                        "mongrel_kv_page_id": "doc1",
                        "mongrel_kv_tenant_id": "bob",
                    },
                )
                self.assertEqual(st, 400)
                self.assertEqual(err["error"]["code"], "invalid_request")

                # Tenant alice consumes doc1 cleanly
                st, body = _http_req(
                    port2,
                    "POST",
                    "/v1/chat/completions",
                    {
                        "model": "qwen4-test",
                        "messages": [{"role": "user", "content": "hi"}],
                        "max_tokens": 16,
                        "mongrel_kv_page_id": "doc1",
                        "mongrel_kv_tenant_id": "alice",
                    },
                )
                self.assertEqual(st, 200, body)

                # CHSP fails closed with HTTP 400 unsupported_architecture
                st, err = _http_req(
                    port2,
                    "POST",
                    "/v1/chat/completions",
                    {
                        "model": "qwen4-test",
                        "messages": [{"role": "user", "content": "hi"}],
                        "max_tokens": 16,
                        "mongrel_kv_page_path": "c3.chsp",
                    },
                )
                self.assertEqual(st, 400)
                self.assertEqual(err["error"]["code"], "unsupported_architecture")

                # Architecture gating for real engine families:
                # Qwen4 accepts MHSP, rejects MKKV; Qwen3.5 rejects MHSP; Glimmer rejects MHSP, pos_offset>0,
                # and Bolt hd=512 MKKV; IK2 & NemoChonk reject both!
                for arch, path_s, extra_req, want_code in (
                    ("qwen4", "g4.mkkv", {}, "unsupported_architecture"),
                    ("qwen35", "q4.mhsp", {}, "unsupported_architecture"),
                    ("glimmer", "q4.mhsp", {}, "unsupported_architecture"),
                    ("glimmer", "g4.mkkv", {"mongrel_kv_pos_offset": 4}, "invalid_request"),
                    ("glimmer", "g4.mkkv", {}, "unsupported_architecture"),  # Bolt hd=512 != Glimmer hd=128
                    ("nemochonk", "q4.mhsp", {}, "unsupported_architecture"),
                    ("nemochonk", "g4.mkkv", {}, "unsupported_architecture"),
                    ("ik2", "q4.mhsp", {}, "unsupported_architecture"),
                    ("ik2", "g4.mkkv", {}, "unsupported_architecture"),
                ):
                    with self.assertRaises(mk_srv.MongrelKVRequestError, msg=f"{arch} + {path_s}") as cm:
                        mk_srv.validate_and_prepare_request(
                            {"mongrel_kv_page_path": path_s, **extra_req},
                            policy=inline_pol,
                            store=None,
                            model_arch=arch,
                            is_mock=False,
                        )
                    self.assertEqual(cm.exception.code, want_code)

                # Glimmer pos_offset > 0 fails closed even in mock mode
                with self.assertRaises(mk_srv.MongrelKVRequestError) as cm:
                    mk_srv.validate_and_prepare_request(
                        {"mongrel_kv_page_path": "g4.mkkv", "mongrel_kv_pos_offset": 8},
                        policy=inline_pol,
                        store=None,
                        model_arch="glimmer",
                        is_mock=True,
                    )
                self.assertEqual(cm.exception.code, "invalid_request")

                # DELETE /v1/mongrelkv/pages/doc1
                st, dbody = _http_req(port2, "DELETE", "/v1/mongrelkv/pages/doc1", headers={"X-MongrelKV-Tenant": "alice"})
                self.assertEqual(st, 200)
                self.assertTrue(dbody["deleted"])
            finally:
                httpd2.shutdown()
                httpd2.server_close()

    def test_round2_hardening_budget_lora_previous_response_id_cache_salt_and_qwen35(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            pages = Path(td) / "pages"
            pages.mkdir()
            mhsp_bytes = (self.conf / "positive" / "mhsp_v1.mhsp").read_bytes()
            (pages / "q4.mhsp").write_bytes(mhsp_bytes)
            pol = mk_srv.MongrelKVPolicy(allowed_dirs=[str(pages)], allow_inline=True)

            # PreparedMongrelKVRequest records hydrated token span (n_tokens == n_pos for MHSP)
            prep = mk_srv.validate_and_prepare_request(
                {"mongrel_kv_page_path": "q4.mhsp"}, policy=pol, store=None, model_arch="qwen4", is_mock=False
            )
            self.assertIsNotNone(prep)
            assert prep is not None
            self.assertGreater(prep.n_tokens, 0)

            httpd, port, svc, eng = _start_test_server(policy=pol)
            try:
                # 1. previous_response_id + MongrelKV fails closed HTTP 400 BEFORE splicing stored response
                st, first = _http_req(
                    port,
                    "POST",
                    "/v1/responses",
                    {"model": "qwen4-test", "input": "hello", "store": True, "max_output_tokens": 8},
                )
                self.assertEqual(st, 200, first)
                st, err = _http_req(
                    port,
                    "POST",
                    "/v1/responses",
                    {
                        "model": "qwen4-test",
                        "previous_response_id": first["id"],
                        "input": "continue",
                        "max_output_tokens": 8,
                        "mongrel_kv_page_path": "q4.mhsp",
                    },
                )
                self.assertEqual(st, 400, err)
                self.assertEqual(err["error"]["code"], "invalid_request")

                # 2. Top-level effort & max_thinking_tokens fail closed HTTP 400 across all 3 endpoints
                for ep, base_req in (
                    ("/v1/chat/completions", {"model": "qwen4-test", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8}),
                    ("/v1/responses", {"model": "qwen4-test", "input": "hi", "max_output_tokens": 8}),
                    ("/v1/messages", {"model": "qwen4-test", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8}),
                ):
                    for extra in ({"effort": "high"}, {"max_thinking_tokens": 256}):
                        st, err = _http_req(
                            port, "POST", ep, {**base_req, "mongrel_kv_page_path": "q4.mhsp", **extra}
                        )
                        self.assertEqual(st, 400, f"{ep} should reject {extra}")
                        self.assertEqual(err["error"]["code"], "security_violation")

                # 3. _completion_budget accounts for hydrated MongrelKV span (mk_span + len(ids) + max_tokens > max_context)
                # Compute rendered suffix length via normal request first
                st, ok_body = _http_req(
                    port,
                    "POST",
                    "/v1/chat/completions",
                    {
                        "model": "qwen4-test",
                        "messages": [{"role": "user", "content": "hi"}],
                        "max_tokens": 8,
                        "mongrel_kv_page_path": "q4.mhsp",
                    },
                )
                self.assertEqual(st, 200, ok_body)
                suffix_len = int(ok_body["usage"]["prompt_tokens"])
                orig_ctx = eng.max_context
                try:
                    slack = svc.context_slack()
                    # Set max_context so suffix_len + 6 + slack fits, while prep.n_tokens + suffix_len + 6 + slack overflows!
                    eng.max_context = suffix_len + prep.n_tokens + slack + 4
                    st, err = _http_req(
                        port,
                        "POST",
                        "/v1/chat/completions",
                        {
                            "model": "qwen4-test",
                            "messages": [{"role": "user", "content": "hi"}],
                            "max_tokens": 6,
                            "mongrel_kv_page_path": "q4.mhsp",
                        },
                    )
                    self.assertEqual(st, 400, f"expected ContextOverflow when mk_span+suffix+max_tokens > ctx: {err}")

                    # Under --fit-max-tokens, max_new clamps cleanly to exact remaining room (4)
                    svc.fit_max_tokens = True
                    st, fit_body = _http_req(
                        port,
                        "POST",
                        "/v1/chat/completions",
                        {
                            "model": "qwen4-test",
                            "messages": [{"role": "user", "content": "hi"}],
                            "max_tokens": 6,
                            "mongrel_kv_page_path": "q4.mhsp",
                        },
                    )
                    self.assertEqual(st, 200, fit_body)
                    self.assertEqual(eng.seen_max_news[-1], 4)
                finally:
                    eng.max_context = orig_ctx
                    svc.fit_max_tokens = False

                # 4. Live LoRA + MongrelKV fails closed HTTP 400 uniformly on ALL 3 endpoints (even on base model!)
                class _DummyLoraRegistry:
                    def resolve(self, model):
                        return None

                svc.live_lora = _DummyLoraRegistry()
                try:
                    self.assertEqual(_mongrel_kv_supported_formats(svc), [])
                    st, st_body = _http_req(port, "GET", "/v1/status")
                    self.assertEqual(st, 200)
                    self.assertNotIn("supports_mongrel_kv_v2", st_body)
                    st, pr_body = _http_req(port, "GET", "/props")
                    self.assertEqual(st, 200)
                    self.assertNotIn("supports_mongrel_kv_v2", pr_body)
                    for ep, base_req in (
                        ("/v1/chat/completions", {"model": "qwen4-test", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8}),
                        ("/v1/responses", {"model": "qwen4-test", "input": "hi", "max_output_tokens": 8}),
                        ("/v1/messages", {"model": "qwen4-test", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8}),
                    ):
                        st, err = _http_req(port, "POST", ep, {**base_req, "mongrel_kv_page_path": "q4.mhsp"})
                        self.assertEqual(st, 400, f"{ep} should reject live_lora + MongrelKV")
                        self.assertEqual(err["error"]["code"], "unsupported_architecture")
                finally:
                    svc.live_lora = None

                # 4b. Sidecar manifest fallback `<page>.manifest.json` matches C++ loader
                fallback_page = Path(td) / "fallback.mhsp"
                fallback_page.write_bytes(mhsp_bytes)
                fallback_raw = b"fallback raw doc"
                fallback_sys = mk_srv.compute_sha256_hex(b"sys-fb")
                (Path(td) / "fallback.raw").write_bytes(fallback_raw)
                (Path(td) / "fallback.mhsp.manifest.json").write_text(
                    json.dumps(
                        {
                            "memory_id": 1,
                            "revision_id": 1,
                            "lineage_id": 1,
                            "content_hash": mk_srv.compute_sha256_hex(fallback_raw),
                            "checksum": mk_srv.compute_combined_page_checksum(fallback_raw, mhsp_bytes),
                            "system_prompt_sha256": fallback_sys,
                        }
                    ),
                    encoding="utf-8",
                )
                fallback_pol = mk_srv.MongrelKVPolicy(
                    allowed_dirs=[str(td)],
                    require_system_prompt_sha256=True,
                    expected_system_prompt_sha256=fallback_sys,
                )
                res_fb = mk_srv.validate_and_prepare_request(
                    {
                        "messages": [
                            {"role": "system", "content": "sys-fb"},
                            {"role": "user", "content": "hi"},
                        ],
                        "mongrel_kv_page_path": "fallback.mhsp",
                    },
                    policy=fallback_pol,
                    store=None,
                    model_arch="qwen4",
                )
                self.assertIsNotNone(res_fb)
                self.assertEqual(res_fb.page_path, "fallback.mhsp")

                # 5. cache_salt validation: rejects non-string, whitespace/control chars, multi-slot, and unsupported engines
                for bad_salt in (123, "has space", "line\nbreak"):
                    st, err = _http_req(
                        port,
                        "POST",
                        "/v1/chat/completions",
                        {
                            "model": "qwen4-test",
                            "messages": [{"role": "user", "content": "hi"}],
                            "max_tokens": 8,
                            "cache_salt": bad_salt,
                        },
                    )
                    self.assertEqual(st, 400, f"should reject bad cache_salt {bad_salt!r}")
                    self.assertEqual(err["error"]["code"], "invalid_request")

                eng.multi = 2
                try:
                    st, err = _http_req(
                        port,
                        "POST",
                        "/v1/chat/completions",
                        {
                            "model": "qwen4-test",
                            "messages": [{"role": "user", "content": "hi"}],
                            "max_tokens": 8,
                            "cache_salt": "tenant-a",
                        },
                    )
                    self.assertEqual(st, 400)
                    self.assertEqual(err["error"]["code"], "unsupported_architecture")
                finally:
                    eng.multi = 0

                # 6. Service.mongrel_kv_model_arch keeps qwen35 distinct from qwen4, and rejects cache_salt on ik2/nemochonk
                class _FakeNativeEngine:
                    multi = 0
                    exe = "/bin/tintero"

                    def __init__(self, kind):
                        self.info = {"engine_kind": kind}

                orig_engine = svc.engine
                try:
                    svc.engine = _FakeNativeEngine("qwen35")
                    self.assertEqual(svc.mongrel_kv_model_arch(), "qwen35")
                    with self.assertRaises(mk_srv.MongrelKVRequestError) as cm:
                        svc.validate_mongrelkv_request({"mongrel_kv_page_path": "q4.mhsp"})
                    self.assertEqual(cm.exception.code, "unsupported_architecture")

                    for unsup in ("ik2", "nemochonk"):
                        svc.engine = _FakeNativeEngine(unsup)
                        self.assertEqual(_mongrel_kv_supported_formats(svc), [])
                        with self.assertRaises(mk_srv.MongrelKVRequestError) as cm:
                            svc.validate_mongrelkv_request({"cache_salt": "tenant-a"})
                        self.assertEqual(cm.exception.code, "unsupported_architecture")

                    svc.engine = _FakeNativeEngine("qwen35")
                    self.assertEqual(_mongrel_kv_supported_formats(svc), [])
                    svc.engine = _FakeNativeEngine("qwen4")
                    self.assertEqual(_mongrel_kv_supported_formats(svc), ["mhsp"])
                    svc.engine.can_mongrel_kv = False
                    self.assertEqual(_mongrel_kv_supported_formats(svc), [])
                    svc.engine.can_mongrel_kv = True
                    self.assertEqual(_mongrel_kv_supported_formats(svc), ["mhsp"])
                    svc.engine = _FakeNativeEngine("glimmer")
                    self.assertEqual(_mongrel_kv_supported_formats(svc), ["mkkv"])
                    svc.engine.can_mongrel_kv = False
                    self.assertEqual(_mongrel_kv_supported_formats(svc), [])
                finally:
                    svc.engine = orig_engine

                # 7. Pass 2 hardening: symlink allowed_dir, hybrid manifest<->envelope cross-check, thinking bypasses
                sym_dir = Path(td) / "sym_pages"
                os.symlink(pages, sym_dir)
                sym_pol = mk_srv.MongrelKVPolicy(allowed_dirs=[str(sym_dir)])
                with self.assertRaises(mk_srv.MongrelKVRequestError) as cm:
                    mk_srv.validate_and_prepare_request(
                        {"mongrel_kv_page_path": "q4.mhsp"}, policy=sym_pol, store=None, model_arch="qwen4"
                    )
                self.assertEqual(cm.exception.code, "security_violation")

                # Hybrid manifest declaring wrong n_pos / family / model_fingerprint fails closed
                for bad_key, bad_val in (
                    ("n_pos", 999999),
                    ("family", "cascade"),
                    ("model_fingerprint", "0" * 64),
                ):
                    bad_dir = Path(td) / f"bad_hyb_{bad_key}"
                    bad_dir.mkdir()
                    (bad_dir / "h.mhsp").write_bytes(mhsp_bytes)
                    (bad_dir / "h.manifest.json").write_text(
                        json.dumps({"memory_id": 1, "revision_id": 1, "lineage_id": 1, bad_key: bad_val}),
                        encoding="utf-8",
                    )
                    with self.assertRaises(mk_srv.MongrelKVRequestError, msg=f"mismatch {bad_key}") as cm:
                        mk_srv.validate_and_prepare_request(
                            {"mongrel_kv_page_path": "h.mhsp"},
                            policy=mk_srv.MongrelKVPolicy(allowed_dirs=[str(bad_dir)]),
                            store=None,
                            model_arch="qwen4",
                        )
                    self.assertEqual(cm.exception.code, "security_violation")

                # Empty reasoning: {}, clear_thinking: False, and nested chat_template_kwargs.{reasoning,output_config}
                for bad_extra in (
                    {"reasoning": {}},
                    {"clear_thinking": False},
                    {"chat_template_kwargs": {"clear_thinking": False}},
                    {"chat_template_kwargs": {"reasoning": {"effort": "high"}}},
                    {"chat_template_kwargs": {"reasoning": {}}},
                    {"chat_template_kwargs": {"output_config": {"effort": "medium"}}},
                ):
                    with self.assertRaises(mk_srv.MongrelKVRequestError, msg=f"must reject {bad_extra}") as cm:
                        mk_srv.validate_and_prepare_request(
                            {"mongrel_kv_page_path": "q4.mhsp", **bad_extra},
                            policy=pol,
                            store=None,
                            model_arch="qwen4",
                        )
                    self.assertEqual(cm.exception.code, "security_violation")
            finally:
                httpd.shutdown()
                httpd.server_close()

    def test_multi_api_key_page_ownership_isolation(self) -> None:
        """Two distinct API keys using the same tenant_id and page_id cannot list, overwrite, delete, or hydrate each other's pages."""
        bytes_a = (self.conf / "positive" / "mhsp_v1.mhsp").read_bytes()
        bytes_b = (self.conf / "positive" / "mhsp_v2_int8_g32.mhsp").read_bytes()
        sha_a = hashlib.sha256(bytes_a).hexdigest()
        sha_b = hashlib.sha256(bytes_b).hexdigest()
        self.assertNotEqual(sha_a, sha_b)

        with tempfile.TemporaryDirectory() as td:
            pages = Path(td) / "pages"
            pages.mkdir()
            (pages / "shared.mhsp").write_bytes(bytes_a)
            pol = mk_srv.MongrelKVPolicy(allowed_dirs=[str(pages)], allow_inline=True)
            httpd, port, svc, eng = _start_test_server(policy=pol)
            svc.api_key = ["key-alpha", "key-beta"]
            hdr_a = {"Authorization": "Bearer key-alpha"}
            hdr_a_xapi = {"x-api-key": "key-alpha"}
            hdr_b = {"Authorization": "Bearer key-beta"}
            try:
                # 1. Key A uploads page1 under tenant "shared"
                st, meta_a = _http_req(port, "PUT", "/v1/mongrelkv/pages/page1?tenant_id=shared", bytes_a, headers=hdr_a)
                self.assertEqual(st, 200)
                self.assertEqual(meta_a["sha256"], sha_a)

                # Same key via x-api-key sees the exact same page store
                st, list_a = _http_req(port, "GET", "/v1/mongrelkv/pages?tenant_id=shared", headers=hdr_a_xapi)
                self.assertEqual(st, 200)
                self.assertEqual([m["sha256"] for m in list_a["data"]], [sha_a])

                # 2. Key B cannot list Key A's page metadata
                st, list_b = _http_req(port, "GET", "/v1/mongrelkv/pages?tenant_id=shared", headers=hdr_b)
                self.assertEqual(st, 200)
                self.assertEqual(list_b["data"], [])

                # 3. Key B cannot hydrate Key A's page across Chat, Responses, or Anthropic Messages
                for path, payload in (
                    (
                        "/v1/chat/completions",
                        {
                            "model": "qwen4-test",
                            "messages": [{"role": "user", "content": "hi"}],
                            "max_tokens": 8,
                            "mongrel_kv_tenant_id": "shared",
                            "mongrel_kv_page_id": "page1",
                        },
                    ),
                    (
                        "/v1/responses",
                        {
                            "model": "qwen4-test",
                            "input": "hi",
                            "max_output_tokens": 8,
                            "mongrel_kv_tenant_id": "shared",
                            "mongrel_kv_page_id": "page1",
                        },
                    ),
                    (
                        "/v1/messages",
                        {
                            "model": "qwen4-test",
                            "messages": [{"role": "user", "content": "hi"}],
                            "max_tokens": 8,
                            "mongrel_kv_tenant_id": "shared",
                            "mongrel_kv_page_id": "page1",
                        },
                    ),
                ):
                    st, err = _http_req(port, "POST", path, payload, headers=hdr_b)
                    self.assertEqual(st, 400, f"Key B must not hydrate Key A page on {path}: {err}")

                # 4. Key B cannot delete Key A's page
                st, _ = _http_req(port, "DELETE", "/v1/mongrelkv/pages/page1?tenant_id=shared", headers=hdr_b)
                self.assertEqual(st, 404)

                # 5. Key B uploading identical (tenant_id, page_id) writes to Key B's own namespace and never overwrites Key A
                st, meta_b = _http_req(port, "PUT", "/v1/mongrelkv/pages/page1?tenant_id=shared", bytes_b, headers=hdr_b)
                self.assertEqual(st, 200)
                self.assertEqual(meta_b["sha256"], sha_b)

                st, list_a2 = _http_req(port, "GET", "/v1/mongrelkv/pages?tenant_id=shared", headers=hdr_a)
                self.assertEqual(st, 200)
                self.assertEqual([m["sha256"] for m in list_a2["data"]], [sha_a])

                st, list_b2 = _http_req(port, "GET", "/v1/mongrelkv/pages?tenant_id=shared", headers=hdr_b)
                self.assertEqual(st, 200)
                self.assertEqual([m["sha256"] for m in list_b2["data"]], [sha_b])

                # Both keys hydrate their own respective page1 payloads with distinct isolation salts
                st, _ = _http_req(
                    port,
                    "POST",
                    "/v1/chat/completions",
                    {
                        "model": "qwen4-test",
                        "messages": [{"role": "user", "content": "hi"}],
                        "max_tokens": 8,
                        "mongrel_kv_tenant_id": "shared",
                        "mongrel_kv_page_id": "page1",
                    },
                    headers=hdr_a,
                )
                self.assertEqual(st, 200)
                mk_a = eng.seen_samplings[-1]["_mongrel_kv"]
                self.assertEqual(mk_a.sha256_hex, sha_a)

                st, _ = _http_req(
                    port,
                    "POST",
                    "/v1/chat/completions",
                    {
                        "model": "qwen4-test",
                        "messages": [{"role": "user", "content": "hi"}],
                        "max_tokens": 8,
                        "mongrel_kv_tenant_id": "shared",
                        "mongrel_kv_page_id": "page1",
                    },
                    headers=hdr_b,
                )
                self.assertEqual(st, 200)
                mk_b = eng.seen_samplings[-1]["_mongrel_kv"]
                self.assertEqual(mk_b.sha256_hex, sha_b)
                self.assertNotEqual(mk_a.isolation_salt, mk_b.isolation_salt)

                # Even when both keys reference the exact same allowlisted disk page + tenant_id, isolation salts stay distinct
                for hdr in (hdr_a, hdr_b):
                    st, _ = _http_req(
                        port,
                        "POST",
                        "/v1/chat/completions",
                        {
                            "model": "qwen4-test",
                            "messages": [{"role": "user", "content": "hi"}],
                            "max_tokens": 8,
                            "mongrel_kv_tenant_id": "shared",
                            "mongrel_kv_page_path": "shared.mhsp",
                        },
                        headers=hdr,
                    )
                    self.assertEqual(st, 200)
                salt_disk_a = eng.seen_samplings[-2]["_mongrel_kv"].isolation_salt
                salt_disk_b = eng.seen_samplings[-1]["_mongrel_kv"].isolation_salt
                self.assertNotEqual(salt_disk_a, salt_disk_b)

                # Deleting Key B's page leaves Key A's page intact
                st, _ = _http_req(port, "DELETE", "/v1/mongrelkv/pages/page1?tenant_id=shared", headers=hdr_b)
                self.assertEqual(st, 200)
                st, list_a3 = _http_req(port, "GET", "/v1/mongrelkv/pages?tenant_id=shared", headers=hdr_a)
                self.assertEqual([m["sha256"] for m in list_a3["data"]], [sha_a])
            finally:
                httpd.shutdown()
                httpd.server_close()

    def test_inline_store_aggregate_byte_limit(self) -> None:
        """Aggregate max_store_bytes caps total retained payloads across tenants/keys and accounts for overwrite/delete."""
        bytes_a = (self.conf / "positive" / "mhsp_v1.mhsp").read_bytes()
        cap = len(bytes_a) + len(bytes_a) // 2
        pol = mk_srv.MongrelKVPolicy(allow_inline=True, max_store_pages=64, max_store_bytes=cap)
        httpd, port, svc, _ = _start_test_server(policy=pol)
        svc.api_key = ["key-1", "key-2"]
        try:
            st, _ = _http_req(
                port, "PUT", "/v1/mongrelkv/pages/p1?tenant_id=t1", bytes_a, headers={"Authorization": "Bearer key-1"}
            )
            self.assertEqual(st, 200)
            self.assertEqual(svc.mongrel_kv_store.total_bytes, len(bytes_a))

            # Second upload (even under a different key and tenant) exceeds aggregate store cap
            st, err = _http_req(
                port, "PUT", "/v1/mongrelkv/pages/p2?tenant_id=t2", bytes_a, headers={"Authorization": "Bearer key-2"}
            )
            self.assertEqual(st, 400)
            self.assertEqual(err["error"]["code"], "capacity_exceeded")
            self.assertEqual(svc.mongrel_kv_store.total_bytes, len(bytes_a))

            # Overwriting p1 in-place replaces old bytes instead of double-counting
            st, _ = _http_req(
                port, "PUT", "/v1/mongrelkv/pages/p1?tenant_id=t1", bytes_a, headers={"Authorization": "Bearer key-1"}
            )
            self.assertEqual(st, 200)
            self.assertEqual(svc.mongrel_kv_store.total_bytes, len(bytes_a))

            # Deleting p1 reclaims aggregate bytes so key-2's upload succeeds
            st, _ = _http_req(
                port, "DELETE", "/v1/mongrelkv/pages/p1?tenant_id=t1", headers={"Authorization": "Bearer key-1"}
            )
            self.assertEqual(st, 200)
            self.assertEqual(svc.mongrel_kv_store.total_bytes, 0)

            st, _ = _http_req(
                port, "PUT", "/v1/mongrelkv/pages/p2?tenant_id=t2", bytes_a, headers={"Authorization": "Bearer key-2"}
            )
            self.assertEqual(st, 200)
            self.assertEqual(svc.mongrel_kv_store.total_bytes, len(bytes_a))
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_glimmer_cli_public_entrypoint_accepts_mongrelkv_flags(self) -> None:
        """Public `tintero.py glimmer ... --serve --enable-mongrel-kv-dir ...` registers and forwards all MongrelKV flags."""
        import contextlib
        import importlib.util
        import io
        import types
        import tintero as tintero_cli

        repo_root = Path(__file__).resolve().parents[1]
        if importlib.util.find_spec("regex") is not None:
            help_res = subprocess.run(
                [sys.executable, str(repo_root / "tintero.py"), "glimmer", "--help"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(help_res.returncode, 0, help_res.stderr)
            self.assertIn("--enable-mongrel-kv-dir", help_res.stdout)
            self.assertIn("--mongrel-kv-max-store-bytes", help_res.stdout)

        stub_mods: dict[str, object] = {}
        if importlib.util.find_spec("regex") is None and "tools.strata_tokenizer" not in sys.modules:
            fake_tok_mod = types.ModuleType("tools.strata_tokenizer")
            fake_tok_mod.Tokenizer = type("Tokenizer", (), {"from_metadata": staticmethod(lambda m: ByteTokenizer())})
            stub_mods["tools.strata_tokenizer"] = fake_tok_mod

        with tempfile.TemporaryDirectory() as td, patch.dict(sys.modules, stub_mods):
            help_buf = io.StringIO()
            with contextlib.redirect_stdout(help_buf), self.assertRaises(SystemExit) as help_cm:
                tintero_cli._main(["glimmer", "--help"])
            self.assertEqual(help_cm.exception.code, 0)
            self.assertIn("--enable-mongrel-kv-dir", help_buf.getvalue())
            self.assertIn("--mongrel-kv-max-store-bytes", help_buf.getvalue())

            captured: dict[str, object] = {}

            def fake_run_server(args, tokenizer, template):
                captured["args"] = args
                captured["policy"] = mk_srv.policy_from_args(args)

            class FakeGGUF:
                def __init__(self, path):
                    self.metadata = {
                        "general.architecture": "muse-glimmer",
                        "tokenizer.chat_template": "{{ bos_token }}{{ messages[-1].content }}",
                        "tokenizer.ggml.bos_token_id": 0,
                    }

            with (
                patch("tools.glimmer.GGUFFile", FakeGGUF),
                patch("tools.glimmer.Tokenizer.from_metadata", return_value=ByteTokenizer()),
                patch("tools.glimmer.GlimmerTemplate", return_value=object()),
                patch("tools.glimmer.run_server", side_effect=fake_run_server),
            ):
                rc = tintero_cli._main(
                    [
                        "glimmer",
                        "dummy.gguf",
                        "--serve",
                        "--enable-mongrel-kv-dir",
                        td,
                        "--mongrel-kv-allow-inline",
                        "--mongrel-kv-max-store-bytes",
                        "1048576",
                        "--mongrel-kv-max-store-pages",
                        "8",
                    ]
                )
            self.assertEqual(rc, 0)
            pol = captured["policy"]
            self.assertIsInstance(pol, mk_srv.MongrelKVPolicy)
            self.assertEqual(pol.allowed_dirs, [td])
            self.assertTrue(pol.allow_inline)
            self.assertEqual(pol.max_store_bytes, 1048576)
            self.assertEqual(pol.max_store_pages, 8)

            # Passing MongrelKV flags without --serve is rejected before model loading
            err_buf = io.StringIO()
            with contextlib.redirect_stderr(err_buf), self.assertRaises(SystemExit) as cm:
                tintero_cli._main(["glimmer", "dummy.gguf", "--prompt", "hi", "--enable-mongrel-kv-dir", td])
            self.assertEqual(cm.exception.code, 2)
            self.assertIn("--serve", err_buf.getvalue())

    def test_multi_one_parked_slot_cache_salt_reasoning_isolation_fd_close_and_segment_budget(self):
        """Regression tests for multi==1 cache_salt/mongrel_kv rejection, recent_reasoning isolation,
        single-close confined dirfd error handling, and continuation segment room clamping."""
        import itertools
        import types
        import serve.server as srv

        tok = ByteTokenizer()
        tmpl = ChatTemplate(Path(__file__).resolve().parent / "chat_template.jinja")

        # 1. multi == 1 (Qwen4 parked-slot mode) rejects cache_salt and mongrel_kv + reports no formats
        eng_m1 = MockEngine(tok, ["ok"])
        eng_m1.max_context = 4096
        eng_m1.multi = 1
        eng_m1.info = {"engine_kind": "qwen4"}
        svc_m1 = Service(eng_m1, tok, tmpl, model_name="qwen4-test")
        self.assertEqual(srv._mongrel_kv_supported_formats(svc_m1), [])
        with self.assertRaises(mk_srv.MongrelKVRequestError) as cm_cs:
            svc_m1.validate_mongrelkv_request({"cache_salt": "tenant-a", "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(cm_cs.exception.code, "unsupported_architecture")
        with self.assertRaises(mk_srv.MongrelKVRequestError) as cm_mk:
            svc_m1.validate_mongrelkv_request({"mongrel_kv_page_path": "a.mhsp", "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(cm_mk.exception.code, "unsupported_architecture")

        # _generate_multi rejects cache_salt and _mongrel_kv BEFORE inserting into _routes
        fake_strata = srv.StrataEngine.__new__(srv.StrataEngine)
        fake_strata._routes = {}
        fake_strata._routes_lock = threading.Lock()
        fake_strata._rids = itertools.count(1)
        for bad_sampling in ({"cache_salt": "tenant-a"}, {"_mongrel_kv": object()}):
            with self.assertRaises(mk_srv.MongrelKVRequestError):
                list(fake_strata._generate_multi([1, 2], 8, bad_sampling, threading.Event()))
            self.assertEqual(fake_strata._routes, {})

        # 2. recent_reasoning is never restored or remembered across cache_salt or api_key tenants
        eng_s = MockEngine(tok, ["ok"])
        eng_s.max_context = 4096
        eng_s.info = {"engine_kind": "qwen4"}
        svc_s = Service(eng_s, tok, tmpl, model_name="qwen4-test")
        svc_s._remember_reasoning([1, 2, 3], "Yes, done.", [], "SECRET_THOUGHT")
        msgs_t = [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "Yes, done."},
            {"role": "user", "content": "next"},
        ]
        # Verify by capturing messages passed into render_ids
        seen_msgs: list[list[dict]] = []
        orig_render = svc_s.render_ids
        def _capture_render(messages, *a, **kw):
            seen_msgs.append(messages)
            return orig_render(messages, *a, **kw)
        with patch.object(svc_s, "render_ids", side_effect=_capture_render):
            svc_s.prepare(
                [dict(m) for m in msgs_t],
                None,
                {"cache_salt": "tenant-b"},
                max_new=16,
                cancel=threading.Event(),
            )
            self.assertNotIn("reasoning_content", seen_msgs[-1][1])
            svc_s.api_key = "secret-key"
            svc_s.prepare(
                [dict(m) for m in msgs_t],
                None,
                {},
                max_new=16,
                cancel=threading.Event(),
            )
            self.assertNotIn("reasoning_content", seen_msgs[-1][1])

        # 3. _open_confined_parent_dirfd closes cur_fd at most once on missing intermediate dir
        with tempfile.TemporaryDirectory() as td:
            closed_fds: list[int] = []
            real_close = os.close
            def _track_close(fd: int):
                closed_fds.append(fd)
                return real_close(fd)
            with patch("serve.mongrelkv.os.close", side_effect=_track_close):
                with self.assertRaises(mk_srv.MongrelKVRequestError):
                    mk_srv._open_confined_parent_dirfd(td, "no_such_dir/page.mkkv", missing_ok=False)
            self.assertEqual(len(closed_fds), len(set(closed_fds)), f"double close detected: {closed_fds}")

        # 4. segments() accounts for mk_span when clamping continuation room
        eng_ctx = MockEngine(tok, ["ok"])
        eng_ctx.max_context = 256
        eng_ctx.info = {"engine_kind": "qwen4"}
        svc_ctx = Service(eng_ctx, tok, tmpl, model_name="qwen4-test")
        seen_limits: list[int] = []
        def _fake_sliced(prompt, left, *a, **kw):
            seen_limits.append(left)
            if False:
                yield None
            return
        mk_dummy = types.SimpleNamespace(pos_offset=100, n_tokens=100)  # mk_span = 200
        with patch.object(svc_ctx, "_sliced", side_effect=_fake_sliced):
            list(
                svc_ctx._run_events(
                    [1] * 20,  # prompt = 20 => mk_span + prompt = 220, context_room(220) = 256 - 220 - CTX_SLACK
                    False,
                    None,
                    128,
                    {"_mongrel_kv": mk_dummy},
                    threading.Event(),
                )
            )
        expected_room = svc_ctx.context_room(220)
        self.assertEqual(seen_limits, [expected_room])
        self.assertLessEqual(200 + 20 + seen_limits[0], 256)

    def test_fast_path_forwarding_avoids_eager_fp32_decode_and_preserves_security_checks(self) -> None:
        """Forwarding validation must validate MKKV/MHSP headers, descriptors, bounds, bomb caps,
        and checksums WITHOUT unpacking layer tensors to FP32, while keeping full decode intact."""
        import struct
        from mongrelkv import dequantize_mkkv_tensor

        mkkv_v1 = (self.conf / "positive" / "mkkv_v1_bf16.mkkv").read_bytes()
        mkkv_v2 = (self.conf / "positive" / "mkkv_v2_mixed_l23q8_restq4.mkkv").read_bytes()
        mhsp_v2 = (self.conf / "positive" / "mhsp_v2_int8_g32.mhsp").read_bytes()

        with tempfile.TemporaryDirectory() as td:
            pages = Path(td) / "pages"
            pages.mkdir()
            (pages / "v1.mkkv").write_bytes(mkkv_v1)
            (pages / "v2.mkkv").write_bytes(mkkv_v2)
            (pages / "q4.mhsp").write_bytes(mhsp_v2)
            pol = mk_srv.MongrelKVPolicy(allowed_dirs=[str(pages)])

            # 1. Forwarding validation MUST NOT invoke eager FP32 parse_mkkv / parse_mhsp / dequantize_mkkv_tensor
            with (
                patch.object(mk_srv, "parse_mkkv", side_effect=AssertionError("eager parse_mkkv called")),
                patch.object(mk_srv, "parse_mhsp", side_effect=AssertionError("eager parse_mhsp called")),
                patch("mongrelkv.mkkv.dequantize_mkkv_tensor", side_effect=AssertionError("eager FP32 dequant called")),
            ):
                p1 = mk_srv.validate_and_prepare_request(
                    {"mongrel_kv_page_path": "v1.mkkv"}, policy=pol, store=None, model_arch="gemma4", is_mock=False
                )
                p2 = mk_srv.validate_and_prepare_request(
                    {"mongrel_kv_page_path": "v2.mkkv"}, policy=pol, store=None, model_arch="gemma4", is_mock=False
                )
                p3 = mk_srv.validate_and_prepare_request(
                    {"mongrel_kv_page_path": "q4.mhsp"}, policy=pol, store=None, model_arch="qwen4", is_mock=False
                )
            assert p1 is not None and p2 is not None and p3 is not None
            self.assertGreater(p1.n_tokens, 0)
            self.assertGreater(p2.n_tokens, 0)
            self.assertGreater(p3.n_tokens, 0)
            self.assertEqual(p1.sha256_hex, hashlib.sha256(mkkv_v1).hexdigest())
            self.assertEqual(p2.sha256_hex, hashlib.sha256(mkkv_v2).hexdigest())
            self.assertEqual(p3.sha256_hex, hashlib.sha256(mhsp_v2).hexdigest())

            # 2. Full tensor decode remains completely intact for callers that genuinely need FP32 tensors
            full_mkkv = mk_srv.parse_mkkv(mkkv_v2)
            self.assertEqual(full_mkkv.n_tokens, p2.n_tokens)
            self.assertEqual(len(full_mkkv.layers), 4)
            self.assertEqual(full_mkkv.layers[0].k.dtype.name, "float32")
            full_mhsp = mk_srv.parse_mhsp(mhsp_v2)
            self.assertEqual(int(full_mhsp.envelope.n_pos), p3.n_tokens)

            # 3. Structural negative MKKV conformance vectors MUST all fail closed on the fast path
            neg_mkkv_files = [
                "negative/mkkv_bad_version.mkkv",
                "negative/mkkv_truncated_header.mkkv",
                "negative/mkkv_truncated_payload.mkkv",
                "negative/mkkv_trailing_bytes.mkkv",
                "negative/mkkv_nonzero_flags.mkkv",
                "negative/mkkv_v2_quant_id_zero.mkkv",
                "negative/mkkv_out_of_range_layer.mkkv",
                "negative/mkkv_spoofed_is_global.mkkv",
            ]
            for idx, rel in enumerate(neg_mkkv_files):
                dst = pages / f"neg_{idx}.mkkv"
                dst.write_bytes((self.conf / rel).read_bytes())
                with self.assertRaises(mk_srv.MongrelKVRequestError, msg=rel) as cm:
                    mk_srv.validate_and_prepare_request(
                        {"mongrel_kv_page_path": dst.name}, policy=pol, store=None, model_arch="gemma4", is_mock=False
                    )
                self.assertEqual(cm.exception.code, "invalid_request", rel)

            # 4. Structural & digest negative MHSP conformance vectors fail closed on the fast path
            for idx, (rel, exp_code) in enumerate((
                ("negative/mhsp_bad_version.mhsp", "invalid_request"),
                ("negative/mhsp_truncated.mhsp", "invalid_request"),
                ("negative/mhsp_enable_thinking_set.mhsp", "invalid_request"),
                ("negative/mhsp_prefix_sha_mismatch.mhsp", "security_violation"),
            )):
                dst = pages / f"neg_{idx}.mhsp"
                dst.write_bytes((self.conf / rel).read_bytes())
                with self.assertRaises(mk_srv.MongrelKVRequestError, msg=rel) as cm:
                    mk_srv.validate_and_prepare_request(
                        {"mongrel_kv_page_path": dst.name}, policy=pol, store=None, model_arch="qwen4", is_mock=False
                    )
                self.assertEqual(cm.exception.code, exp_code, rel)

            # 5. MKKV decompression-bomb header (>256 MiB expanded FP32) fails closed immediately
            #    scope_id=3 (donor_23_only, 1 layer), int4_g32 (quant=2, gs=32), n_kv_heads=2, n_tokens=65536, hd=512
            #    -> expanded FP32 = 65536 * 2 * 512 * 2 * 4 = 512 MiB > 256 MiB!
            bomb_n_el = 65536 * 2 * 512
            bomb_dlen = bomb_n_el // 2
            bomb_slen = (bomb_n_el // 32) * 2
            bomb_hdr = struct.pack("<4sHBBHHIHH", b"MKKV", 1, 3, 2, 32, 2, 65536, 1, 0)
            bomb_desc = struct.pack("<HHBBIIII", 23, 512, 1, 0, bomb_dlen, bomb_dlen, bomb_slen, bomb_slen)
            with self.assertRaises(mk_srv.MongrelKVRequestError) as cm:
                mk_srv.validate_mkkv_headers(bomb_hdr + bomb_desc)
            self.assertEqual(cm.exception.code, "invalid_request")

            # Non-bytes inputs fail closed cleanly
            with self.assertRaises(mk_srv.MongrelKVRequestError):
                mk_srv.validate_mkkv_headers("not-bytes")  # type: ignore[arg-type]
            with self.assertRaises(mk_srv.MongrelKVRequestError):
                mk_srv.validate_mhsp_headers("not-bytes")  # type: ignore[arg-type]

    def test_glimmer_52l_generic_global_mkkv_non_mock_and_rejections(self) -> None:
        """Muse Glimmer 1.5 (52L, 13 global NoPE layers i % 4 == 3) validates end-to-end with
        generic_global (scope_id=8) in non-mock mode on the zero-copy fast path, and fails closed
        on incomplete layers, wrong geometry, pos_offset > 0, strict Bolt mode, or malformed order."""
        import numpy as np
        from mongrelkv import KvQuantKind, encode_mkkv_v1, encode_mkkv_v2

        glimmer_globals = tuple(i for i in range(52) if (i % 4) == 3)
        self.assertEqual(len(glimmer_globals), 13)
        n_tokens, n_kv_heads, head_dim = 8, 2, 128
        rng = np.random.default_rng(7)
        quants = (KvQuantKind.INT8_G32, KvQuantKind.INT4_G32, KvQuantKind.BF16)
        layers_kv = {
            lid: (
                rng.standard_normal((n_tokens, n_kv_heads, head_dim)).astype(np.float32) * 0.1,
                rng.standard_normal((n_tokens, n_kv_heads, head_dim)).astype(np.float32) * 0.1,
            )
            for lid in glimmer_globals
        }
        layer_quants = {lid: quants[idx % 3] for idx, lid in enumerate(glimmer_globals)}

        v2_blob = encode_mkkv_v2(
            scope="generic_global",
            n_tokens=n_tokens,
            layers_kv=layers_kv,
            layer_quants=layer_quants,
            n_kv_heads=n_kv_heads,
            strict_bolt_geometry=False,
        )
        v1_blob = encode_mkkv_v1(
            scope="generic_global",
            quant=KvQuantKind.BF16,
            n_tokens=n_tokens,
            layers_kv=layers_kv,
            n_kv_heads=n_kv_heads,
            strict_bolt_geometry=False,
        )
        partial_blob = encode_mkkv_v2(
            scope="generic_global",
            n_tokens=n_tokens,
            layers_kv={lid: layers_kv[lid] for lid in glimmer_globals[:-1]},
            layer_quants={lid: layer_quants[lid] for lid in glimmer_globals[:-1]},
            n_kv_heads=n_kv_heads,
            strict_bolt_geometry=False,
        )
        bad_lid_kv = dict(layers_kv)
        bad_lid_q = dict(layer_quants)
        bad_lid_kv[5] = bad_lid_kv.pop(3)
        bad_lid_q[5] = bad_lid_q.pop(3)
        bad_lid_blob = encode_mkkv_v2(
            scope="generic_global",
            n_tokens=n_tokens,
            layers_kv=bad_lid_kv,
            layer_quants=bad_lid_q,
            n_kv_heads=n_kv_heads,
            strict_bolt_geometry=False,
        )
        wrong_hd_blob = encode_mkkv_v2(
            scope="generic_global",
            n_tokens=n_tokens,
            layers_kv={
                lid: (
                    np.zeros((n_tokens, n_kv_heads, 256), dtype=np.float32),
                    np.zeros((n_tokens, n_kv_heads, 256), dtype=np.float32),
                )
                for lid in glimmer_globals
            },
            layer_quants=layer_quants,
            n_kv_heads=n_kv_heads,
            strict_bolt_geometry=False,
        )

        with tempfile.TemporaryDirectory() as td:
            pages = Path(td) / "pages"
            pages.mkdir()
            (pages / "glimmer_v2.mkkv").write_bytes(v2_blob)
            (pages / "glimmer_v1.mkkv").write_bytes(v1_blob)
            (pages / "partial.mkkv").write_bytes(partial_blob)
            (pages / "bad_lid.mkkv").write_bytes(bad_lid_blob)
            (pages / "wrong_hd.mkkv").write_bytes(wrong_hd_blob)
            pol = mk_srv.MongrelKVPolicy(allowed_dirs=[str(pages)])

            # 1. Valid 52L Glimmer generic_global v1 & v2 succeed in non-mock mode WITHOUT eager FP32 decode
            with (
                patch.object(mk_srv, "parse_mkkv", side_effect=AssertionError("eager parse_mkkv called")),
                patch("mongrelkv.mkkv.dequantize_mkkv_tensor", side_effect=AssertionError("eager FP32 dequant called")),
            ):
                p_v2 = mk_srv.validate_and_prepare_request(
                    {"mongrel_kv_page_path": "glimmer_v2.mkkv"},
                    policy=pol,
                    store=None,
                    model_arch="glimmer",
                    is_mock=False,
                )
                p_v1 = mk_srv.validate_and_prepare_request(
                    {"mongrel_kv_page_path": "glimmer_v1.mkkv"},
                    policy=pol,
                    store=None,
                    model_arch="glimmer",
                    is_mock=False,
                )
            assert p_v2 is not None and p_v1 is not None
            self.assertEqual(p_v2.fmt, "mkkv")
            self.assertEqual(p_v2.n_tokens, n_tokens)
            self.assertEqual(p_v1.fmt, "mkkv")
            self.assertEqual(p_v1.n_tokens, n_tokens)

            # 2. Fail-closed rejections in non-mock Glimmer mode
            for fname, exp_code in (
                ("partial.mkkv", "unsupported_architecture"),
                ("bad_lid.mkkv", "unsupported_architecture"),
                ("wrong_hd.mkkv", "unsupported_architecture"),
            ):
                with self.assertRaises(mk_srv.MongrelKVRequestError, msg=fname) as cm:
                    mk_srv.validate_and_prepare_request(
                        {"mongrel_kv_page_path": fname},
                        policy=pol,
                        store=None,
                        model_arch="glimmer",
                        is_mock=False,
                    )
                self.assertEqual(cm.exception.code, exp_code, fname)

            with self.assertRaises(mk_srv.MongrelKVRequestError) as cm:
                mk_srv.validate_and_prepare_request(
                    {"mongrel_kv_page_path": "glimmer_v2.mkkv", "mongrel_kv_pos_offset": 4},
                    policy=pol,
                    store=None,
                    model_arch="glimmer",
                    is_mock=False,
                )
            self.assertEqual(cm.exception.code, "invalid_request")

            # 3. strict_bolt_geometry rejects generic_global; v1 is_global=0 and non-ascending layer_ids fail closed
            with self.assertRaises(mk_srv.MongrelKVRequestError) as cm:
                mk_srv.validate_mkkv_headers(v2_blob, strict_bolt_geometry=True)
            self.assertEqual(cm.exception.code, "invalid_request")

            # Flip v1 first layer is_global byte (header=20 bytes, desc offset 4 = is_global) from 1 -> 0
            bad_v1_glob = bytearray(v1_blob)
            bad_v1_glob[20 + 4] = 0
            with self.assertRaises(mk_srv.MongrelKVRequestError) as cm:
                mk_srv.validate_mkkv_headers(bytes(bad_v1_glob))
            self.assertEqual(cm.exception.code, "invalid_request")

            # Corrupt first layer_id in v2 to 7 (equal to second layer_id=7 -> not strictly ascending)
            bad_order = bytearray(v2_blob)
            bad_order[20] = 7
            bad_order[21] = 0
            with self.assertRaises(mk_srv.MongrelKVRequestError) as cm:
                mk_srv.validate_mkkv_headers(bytes(bad_order))
            self.assertEqual(cm.exception.code, "invalid_request")


    def test_generic_global_scope8_gemma4_30l_60l_e2b_and_glimmer(self) -> None:
        """scope_id=8 (generic_global) works end-to-end on the fast header-validation path for
        Gemma 4 30L, Gemma 4 60L, Gemma 4 E2B, pure-GQA, and Glimmer 52L, and fails closed on
        uncovered global layers and malformed scope_id=8 wire frames."""
        import struct
        import numpy as np
        from mongrelkv import KvQuantKind, encode_mkkv_v1, encode_mkkv_v2

        def _make_kv(layer_ids, n_tokens, n_kv_heads, head_dim):
            rng = np.random.default_rng(12345 + len(layer_ids))
            return {
                lid: (
                    rng.standard_normal((n_tokens, n_kv_heads, head_dim), dtype=np.float32) * 0.1,
                    rng.standard_normal((n_tokens, n_kv_heads, head_dim), dtype=np.float32) * 0.1,
                )
                for lid in layer_ids
            }

        g30 = (5, 11, 17, 23, 29)
        g60 = (5, 11, 17, 23, 29, 35, 41, 47, 53, 59)
        ge2b = (4, 9, 14)
        g_glim = tuple(range(3, 52, 4))
        g_gqa32 = tuple(range(32))

        b30_v1 = encode_mkkv_v1(
            scope="generic_global",
            quant=KvQuantKind.INT4_G32,
            n_tokens=4,
            layers_kv=_make_kv(g30, 4, 2, 512),
            n_kv_heads=2,
            strict_bolt_geometry=False,
        )
        b30_v2 = encode_mkkv_v2(
            scope="generic_global",
            n_tokens=4,
            layers_kv=_make_kv(g30, 4, 2, 512),
            layer_quants={lid: (KvQuantKind.INT8_G32 if lid == 29 else KvQuantKind.INT4_G32) for lid in g30},
            n_kv_heads=2,
            strict_bolt_geometry=False,
        )
        b60_v2 = encode_mkkv_v2(
            scope="generic_global",
            n_tokens=4,
            layers_kv=_make_kv(g60, 4, 4, 512),
            layer_quants={lid: (KvQuantKind.INT8_G32 if lid == 59 else KvQuantKind.INT4_G32) for lid in g60},
            n_kv_heads=4,
            strict_bolt_geometry=False,
        )
        be2b_v2 = encode_mkkv_v2(
            scope="generic_global",
            n_tokens=4,
            layers_kv=_make_kv(ge2b, 4, 1, 512),
            layer_quants={4: KvQuantKind.BF16, 9: KvQuantKind.INT8_G32, 14: KvQuantKind.INT4_G32},
            n_kv_heads=1,
            strict_bolt_geometry=False,
        )
        bglim_v2 = encode_mkkv_v2(
            scope="generic_global",
            n_tokens=4,
            layers_kv=_make_kv(g_glim, 4, 2, 128),
            layer_quants={lid: KvQuantKind.INT4_G32 for lid in g_glim},
            n_kv_heads=2,
            strict_bolt_geometry=False,
        )
        bgqa_v1 = encode_mkkv_v1(
            scope="generic_global",
            quant=KvQuantKind.INT4_G32,
            n_tokens=2,
            layers_kv=_make_kv(g_gqa32, 2, 8, 128),
            n_kv_heads=8,
            strict_bolt_geometry=False,
        )
        b24_legacy = (self.conf / "positive" / "mkkv_v2_mixed_l23q8_restq4.mkkv").read_bytes()

        with tempfile.TemporaryDirectory() as td:
            pages = Path(td) / "pages"
            pages.mkdir()
            for name, raw in (
                ("g30_v1.mkkv", b30_v1),
                ("g30_v2.mkkv", b30_v2),
                ("g60_v2.mkkv", b60_v2),
                ("ge2b_v2.mkkv", be2b_v2),
                ("glim52.mkkv", bglim_v2),
                ("gqa32.mkkv", bgqa_v1),
                ("bolt24.mkkv", b24_legacy),
            ):
                (pages / name).write_bytes(raw)
            pol = mk_srv.MongrelKVPolicy(allowed_dirs=[str(pages)])

            # 1. All scope_id=8 pages pass fast-path validation WITHOUT eager FP32 decode,
            #    and allow non-zero pos_offset (global-only: has_local == False)!
            with (
                patch.object(mk_srv, "parse_mkkv", side_effect=AssertionError("eager parse_mkkv called")),
                patch("mongrelkv.mkkv.dequantize_mkkv_tensor", side_effect=AssertionError("eager FP32 dequant called")),
            ):
                for fname, arch, poff in (
                    ("g30_v1.mkkv", "gemma-4-26b-a4b", 16),
                    ("g30_v2.mkkv", "gemma4", 32),
                    ("g60_v2.mkkv", "gemma-4-31b", 24),
                    ("ge2b_v2.mkkv", "gemma-4-e2b", 12),
                    ("gqa32.mkkv", "gemma4", 8),
                    ("glim52.mkkv", "glimmer", 0),
                ):
                    prep = mk_srv.validate_and_prepare_request(
                        {"mongrel_kv_page_path": fname, "mongrel_kv_pos_offset": poff},
                        policy=pol,
                        store=None,
                        model_arch=arch,
                        is_mock=False,
                    )
                    self.assertIsNotNone(prep, f"{fname} on {arch}")
                    assert prep is not None
                    self.assertEqual(prep.fmt, "mkkv")
                    self.assertEqual(prep.pos_offset, poff)

            # 2. Fail-closed 100% global-layer coverage: 24L fa_5_11_17_23 rejected on 30L, 60L, E2B;
            #    30L rejected on 60L!
            for fname, arch in (
                ("bolt24.mkkv", "gemma-4-26b-a4b"),
                ("bolt24.mkkv", "gemma-4-31b"),
                ("bolt24.mkkv", "gemma-4-e2b"),
                ("g30_v2.mkkv", "gemma-4-31b"),
                ("g30_v2.mkkv", "gemma-4-e4b"),
            ):
                with self.assertRaises(mk_srv.MongrelKVRequestError, msg=f"{fname} on {arch}") as cm:
                    mk_srv.validate_and_prepare_request(
                        {"mongrel_kv_page_path": fname}, policy=pol, store=None, model_arch=arch, is_mock=False
                    )
                self.assertEqual(cm.exception.code, "unsupported_architecture")

            # 3. strict_bolt_geometry=True rejects scope_id=8; malformed wire fields fail closed.
            with self.assertRaises(mk_srv.MongrelKVRequestError) as cm:
                mk_srv.validate_mkkv_headers(b30_v2, strict_bolt_geometry=True)
            self.assertEqual(cm.exception.code, "invalid_request")

            # n_layers = 0 and n_layers = 65
            for bad_nl in (0, 65):
                bad = bytearray(b30_v1)
                struct.pack_into("<H", bad, 16, bad_nl)
                with self.assertRaises(mk_srv.MongrelKVRequestError) as cm:
                    mk_srv.validate_mkkv_headers(bytes(bad))
                self.assertEqual(cm.exception.code, "invalid_request")

            # v1 is_global = 0 on scope_id=8
            bad_g0 = bytearray(b30_v1)
            bad_g0[20 + 4] = 0
            with self.assertRaises(mk_srv.MongrelKVRequestError) as cm:
                mk_srv.validate_mkkv_headers(bytes(bad_g0))
            self.assertEqual(cm.exception.code, "invalid_request")

            # v2 layer_quant_id = 0 and reserved0/reserved1 != 0 on scope_id=8
            for off, val in ((20 + 4, 0), (20 + 6, 1), (20 + 7, 1)):
                bad_v2 = bytearray(b30_v2)
                bad_v2[off] = val
                with self.assertRaises(mk_srv.MongrelKVRequestError) as cm:
                    mk_srv.validate_mkkv_headers(bytes(bad_v2))
                self.assertEqual(cm.exception.code, "invalid_request")

            # duplicate and unsorted layer_id on scope_id=8
            n_el = 4 * 2 * 512
            v1_layer_stride = 22 + 2 * (n_el // 2) + 2 * ((n_el // 32) * 2)
            for bad_lid in (5, 3):  # layer[0] is 5; setting layer[1] to 5 (dup) or 3 (unsorted)
                bad_ord = bytearray(b30_v1)
                struct.pack_into("<H", bad_ord, 20 + v1_layer_stride, bad_lid)
                with self.assertRaises(mk_srv.MongrelKVRequestError) as cm:
                    mk_srv.validate_mkkv_headers(bytes(bad_ord))
                self.assertEqual(cm.exception.code, "invalid_request")

    def test_zero_dequant_chsp_digest_cache_and_opt_in_immutable_path_cache(self) -> None:
        """Zero-dequant CHSP metadata validation, TOCTOU-safe digest cache, and opt-in immutable
        path cache (disabled by default, invalidated on write/delete, pins enforced on hits)."""
        conf = _resolve_conformance_dir()
        assert conf is not None
        chsp_path = conf / "positive" / "chsp_v2_int8_g32.chsp"
        chsp_nan_path = conf / "negative" / "chsp_nan_last_hidden.chsp"
        mhsp_path = conf / "positive" / "mhsp_v2_int8_g32.mhsp"
        self.assertTrue(chsp_path.is_file() and chsp_nan_path.is_file() and mhsp_path.is_file())

        mk_srv.clear_mongrelkv_caches()

        # 1. Zero-dequant CHSP validation succeeds on valid CHSP without expanding SSM tensors,
        #    and still rejects NaN last_hidden fail-closed.
        chsp_bytes = chsp_path.read_bytes()
        chsp_sum = mk_srv.validate_chsp_headers(chsp_bytes, validate_numeric=True)
        self.assertGreater(chsp_sum.n_tokens, 0)
        self.assertEqual(chsp_sum.envelope.magic, b"CHSP")

        with self.assertRaises(mk_srv.MongrelKVRequestError) as cm:
            mk_srv.validate_chsp_headers(chsp_nan_path.read_bytes(), validate_numeric=True)
        self.assertEqual(cm.exception.code, "invalid_request")

        # 2. Policy defaults: immutable_page_cache MUST be False by default (TOCTOU-safe).
        import argparse
        ap = argparse.ArgumentParser()
        mk_srv.add_cli_arguments(ap)
        pol_default = mk_srv.policy_from_args(ap.parse_args(["--enable-mongrel-kv-dir", "/tmp"]))
        self.assertFalse(pol_default.immutable_page_cache)
        self.assertNotIn("--mongrel-kv-immutable-page-cache", pol_default.to_engine_args())
        pol_optin = mk_srv.policy_from_args(
            ap.parse_args(["--enable-mongrel-kv-dir", "/tmp", "--mongrel-kv-immutable-page-cache"])
        )
        self.assertTrue(pol_optin.immutable_page_cache)
        self.assertIn("--mongrel-kv-immutable-page-cache", pol_optin.to_engine_args())

        # 3. TOCTOU-safe default (immutable_page_cache=False): digest cache accelerates repeat reads
        #    of identical bytes while immediately detecting any on-disk file replacement.
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            p_mhsp = td_p / "page.mhsp"
            mhsp_bytes_a = mhsp_path.read_bytes()
            p_mhsp.write_bytes(mhsp_bytes_a)

            pol_toctou = mk_srv.MongrelKVPolicy(allowed_dirs=[td], immutable_page_cache=False)
            r1 = mk_srv.validate_and_prepare_request(
                {"mongrel_kv_page_path": "page.mhsp"},
                policy=pol_toctou,
                store=None,
                model_arch="qwen4",
                is_mock=False,
            )
            r2 = mk_srv.validate_and_prepare_request(
                {"mongrel_kv_page_path": "page.mhsp"},
                policy=pol_toctou,
                store=None,
                model_arch="qwen4",
                is_mock=False,
            )
            assert r1 is not None and r2 is not None
            self.assertEqual(r1.sha256_hex, r2.sha256_hex)
            st1 = mk_srv.get_mongrelkv_cache_stats()
            self.assertGreaterEqual(st1["digest_summary_hits"], 1)
            self.assertEqual(st1["path_cache_hits"], 0)

            # Mutate the file on disk: default mode MUST immediately observe the mutation (fail-closed)!
            p_mhsp.write_bytes(b"CORRUPT_MUTATED_BYTES")
            with self.assertRaises(mk_srv.MongrelKVRequestError) as cm:
                mk_srv.validate_and_prepare_request(
                    {"mongrel_kv_page_path": "page.mhsp"},
                    policy=pol_toctou,
                    store=None,
                    model_arch="qwen4",
                    is_mock=False,
                )
            self.assertEqual(cm.exception.code, "invalid_request")

            # 4. Opt-in immutable_page_cache=True: serves repeat requests from RAM cache, enforces
            #    request CRC32/SHA-256 pins fail-closed on cache hits, and invalidates on write/delete.
            mk_srv.clear_mongrelkv_caches()
            p_mhsp.write_bytes(mhsp_bytes_a)
            pol_cached = mk_srv.MongrelKVPolicy(
                allowed_dirs=[td], allow_inline=True, immutable_page_cache=True
            )
            store = mk_srv.MongrelKVPageStore(pol_cached)
            c1 = mk_srv.validate_and_prepare_request(
                {"mongrel_kv_page_path": "page.mhsp"},
                policy=pol_cached,
                store=store,
                model_arch="qwen4",
                is_mock=False,
            )
            assert c1 is not None
            # Remove underlying file to prove hit serves from immutable path cache with zero disk read.
            p_mhsp.unlink()
            c2 = mk_srv.validate_and_prepare_request(
                {
                    "mongrel_kv_page_path": "page.mhsp",
                    "mongrel_kv_crc32": f"{c1.crc32:08x}",
                    "mongrel_kv_sha256": c1.sha256_hex,
                },
                policy=pol_cached,
                store=store,
                model_arch="qwen4",
                is_mock=False,
            )
            assert c2 is not None
            self.assertEqual(c2.sha256_hex, c1.sha256_hex)
            self.assertGreaterEqual(mk_srv.get_mongrelkv_cache_stats()["path_cache_hits"], 1)

            # Wrong CRC32 / SHA-256 pin MUST fail closed even on an immutable path cache hit!
            with self.assertRaises(mk_srv.MongrelKVRequestError) as cm:
                mk_srv.validate_and_prepare_request(
                    {"mongrel_kv_page_path": "page.mhsp", "mongrel_kv_crc32": c1.crc32 ^ 1},
                    policy=pol_cached,
                    store=store,
                    model_arch="qwen4",
                    is_mock=False,
                )
            self.assertEqual(cm.exception.code, "security_violation")
            with self.assertRaises(mk_srv.MongrelKVRequestError) as cm:
                mk_srv.validate_and_prepare_request(
                    {"mongrel_kv_page_path": "page.mhsp", "mongrel_kv_sha256": "0" * 64},
                    policy=pol_cached,
                    store=store,
                    model_arch="qwen4",
                    is_mock=False,
                )
            self.assertEqual(cm.exception.code, "security_violation")

            # Store PUT / DELETE automatically invalidates the immutable path cache.
            store.put("tenantA", "inline_p1", mhsp_bytes_a)
            self.assertEqual(mk_srv.get_mongrelkv_cache_stats()["path_cache_entries"], 0)
            with self.assertRaises(mk_srv.MongrelKVRequestError) as cm:
                mk_srv.validate_and_prepare_request(
                    {"mongrel_kv_page_path": "page.mhsp"},
                    policy=pol_cached,
                    store=store,
                    model_arch="qwen4",
                    is_mock=False,
                )
            self.assertEqual(cm.exception.code, "io_error")

            # Re-populate path cache and verify explicit invalidate_immutable_page_cache(page_path) works.
            p_mhsp.write_bytes(mhsp_bytes_a)
            mk_srv.validate_and_prepare_request(
                {"mongrel_kv_page_path": "page.mhsp"},
                policy=pol_cached,
                store=store,
                model_arch="qwen4",
                is_mock=False,
            )
            self.assertEqual(mk_srv.get_mongrelkv_cache_stats()["path_cache_entries"], 1)
            removed = mk_srv.invalidate_immutable_page_cache("page.mhsp")
            self.assertEqual(removed, 1)
            self.assertEqual(mk_srv.get_mongrelkv_cache_stats()["path_cache_entries"], 0)
            store.delete("tenantA", "inline_p1")


if __name__ == "__main__":
    unittest.main()
