"""Reproducible unit, integration, context-limit, and privacy tests for `tintero doctor`."""
from __future__ import annotations

import http.server
import json
import os
import re
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

from serve import doctor as D  # noqa: E402
from serve import server as S  # noqa: E402
from serve import telemetry as T  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from strata_tokenizer import bytes_to_unicode  # noqa: E402


# ------------------------------------------------------------------------------------------------ GGUF fixture helper
def _write_gguf_str(buf: bytearray, text: str) -> None:
    data = text.encode("utf-8")
    buf.extend(struct.pack("<Q", len(data)))
    buf.extend(data)


def write_synthetic_qwen4_gguf(path: Path, *, general_name: str = "Qwen4-35B-A3B",
                               ctx: int = 262144, nextn_layers: int = 0) -> None:
    """Create a tiny valid GGUF v3 header with mixed routed-expert quant types, MTP, and PLE."""
    tokens = [*bytes_to_unicode().values(), "ab"]
    kv_entries: list[tuple[str, int, object]] = [
        ("general.architecture", 8, "qwen4exp"),
        ("general.name", 8, general_name),
        ("general.file_type", 4, 18),
        ("general.quantization_version", 4, 2),
        ("split.no", 4, 0),
        ("split.count", 4, 2),
        ("qwen4exp.block_count", 4, 40),
        ("qwen4exp.context_length", 4, ctx),
        ("qwen4exp.embedding_length", 4, 2048),
        ("qwen4exp.expert_count", 4, 256),
        ("qwen4exp.expert_used_count", 4, 8),
        *([] if not nextn_layers else [("qwen4exp.nextn_predict_layers", 4, nextn_layers)]),
        ("tokenizer.ggml.model", 8, "gpt2"),
        ("tokenizer.ggml.pre", 8, "qwen4"),
        ("tokenizer.ggml.tokens", 9, ("string", tokens)),
        ("tokenizer.ggml.token_type", 9, ("i32", [1] * len(tokens))),
        ("tokenizer.ggml.merges", 9, ("string", ["a b"])),
        ("tokenizer.chat_template", 8, "{{ messages[0].content }}"),
    ]
    # Tensor entries: (name, shape, type_id, offset)
    # type_id: 21=IQ3_S, 18=IQ3_XXS, 12=Q4_K, 8=Q8_0
    tensors = [
        ("token_embd.weight", [2048, len(tokens)], 8, 0),
        ("blk.0.ffn_gate_exps.weight", [2048, 256], 21, 0),
        ("blk.0.ffn_up_exps.weight", [2048, 256], 21, 0),
        ("blk.0.ffn_down_exps.weight", [2048, 256], 18, 0),
        ("blk.1.ffn_gate_exps.weight", [2048, 256], 12, 0),
        *([] if nextn_layers else [("mtp.0.norm.weight", [2048], 0, 0)]),
        ("per_layer_token_embd.weight", [256, len(tokens)], 8, 0),
    ]
    buf = bytearray()
    buf.extend(struct.pack("<IIQQ", 0x46554747, 3, len(tensors), len(kv_entries)))
    for key, t_id, val in kv_entries:
        _write_gguf_str(buf, key)
        buf.extend(struct.pack("<I", t_id))
        if t_id == 8:
            _write_gguf_str(buf, str(val))
        elif t_id == 4:
            buf.extend(struct.pack("<I", int(val)))
        elif t_id == 9:
            kind, items = val  # type: ignore[misc]
            if kind == "string":
                buf.extend(struct.pack("<IQ", 8, len(items)))
                for s in items:
                    _write_gguf_str(buf, s)
            else:
                buf.extend(struct.pack("<IQ", 5, len(items)))
                for x in items:
                    buf.extend(struct.pack("<i", int(x)))
    for name, shape, tid, off in tensors:
        _write_gguf_str(buf, name)
        buf.extend(struct.pack("<I", len(shape)))
        for dim in shape:
            buf.extend(struct.pack("<Q", dim))
        buf.extend(struct.pack("<IQ", tid, off))
    # Pad alignment
    pad = (32 - (len(buf) % 32)) % 32
    buf.extend(b"\x00" * pad)
    path.write_bytes(bytes(buf))


# ------------------------------------------------------------------------------------------------ fake Tintero HTTP server
class _FakeTinteroState:
    def __init__(self, *, max_context: int = 8192, model: str = "qwen4",
                 api_key: str = "", drafts_mode: str = "measured",
                 hit_rate: float | None = None,
                 overflow_first_call: bool = False,
                 model_path_prop: str | None = None,
                 secret_reply: str = "TOP_SECRET_MODEL_REPLY_XYZ",
                 secret_template: str = "SECRET_CHAT_TEMPLATE_CONTENT",
                 decode_tok_s_override=None,
                 prefill_tok_s_override=None):
        self.max_context = max_context
        self.model = model
        self.api_key = api_key
        self.drafts_mode = drafts_mode  # "measured" | "zero_offered" | "zero_accepted" | "unavailable"
        self.hit_rate = hit_rate
        self.overflow_first_call = overflow_first_call
        self.model_path_prop = model_path_prop
        self.secret_reply = secret_reply
        self.secret_template = secret_template
        self.decode_tok_s_override = decode_tok_s_override
        self.prefill_tok_s_override = prefill_tok_s_override
        self.last_prompt_text = ""
        self.requests: list[dict] = [
            # Pre-existing user session history (must NOT be leaked or merged into benchmark)
            {
                "time": 1700000000.0,
                "duration_s": 5.0,
                "finish": "stop",
                "api": "openai",
                "prompt_tokens": 999,
                "reused": 0,
                "output_tokens": 55,
                "engine_generated": 55,
                "prompt_ms": 500.0,
                "decode_ms": 500.0,
                "prefill_tok_s": 1998.0,
                "decode_tok_s": 110.0,
                "hit_rate": 0.99,
                "drafts_offered": 100,
                "drafts_accepted": 99,
                "secret_note": "SECRET_PRIOR_SESSION_DATA",
            }
        ]
        self.seen_chat_bodies: list[dict] = []
        self.overflow_triggered = False

    def _estimate_tokens(self, text: str) -> int:
        # 4 chars per token + 20 template overhead
        return max(1, len(text) // 4 + 20)

    def _common_prefix_tokens(self, a: str, b: str) -> int:
        n = 0
        for ca, cb in zip(a, b):
            if ca != cb:
                break
            n += 1
        if n < 100:
            return 0
        return n // 4


def start_fake_server(state: _FakeTinteroState):
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def _auth_ok(self) -> bool:
            if not state.api_key:
                return True
            auth = self.headers.get("Authorization", "")
            return auth == f"Bearer {state.api_key}"

        def _send_json(self, code: int, body: dict):
            raw = json.dumps(body).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            path = self.path.split("?")[0]
            if path == "/health":
                self._send_json(200, {
                    "status": "ok",
                    "ready": True,
                    "max_context": state.max_context,
                    "model": state.model,
                    "images": False,
                    "api_key": bool(state.api_key),
                    "defaults": {
                        "temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0,
                        "reasoning_effort": "high",
                    },
                    "version": "0.4.0",
                    "cache_slots": 1,
                    "active_slots": 1,
                    "slot_park_mib": 0,
                })
                return
            if not self._auth_ok():
                self._send_json(401, {"error": {"message": "unauthorized"}})
                return
            if path == "/v1/models":
                self._send_json(200, {
                    "object": "list",
                    "data": [{"id": state.model, "context_length": state.max_context, "meta": {"n_ctx": state.max_context}}],
                })
                return
            if path == "/v1/status":
                self._send_json(200, {
                    "service": "tintero",
                    "model": state.model,
                    "engine": "qwen4-native",
                    "context": {"native": state.max_context, "max_positions": state.max_context},
                })
                return
            if path == "/props":
                props = {
                    "default_generation_settings": {
                        "n_ctx": state.max_context,
                        "params": {"temperature": 1.0, "top_p": 0.95, "top_k": 20},
                    },
                    "total_slots": 1,
                    "model_alias": state.model,
                    "chat_template": state.secret_template,
                    "build_info": "Tintero qwen4-native",
                }
                if state.model_path_prop:
                    props["model_path"] = state.model_path_prop
                self._send_json(200, props)
                return
            if path == "/metrics":
                self._send_json(200, {
                    "engine": {
                        "model": state.model,
                            "max_context": state.max_context,
                        "trained_context": 262144,
                        "maya_version": "0.4.0",
                        "version": "qwen4-native",
                        "engine": "qwen4-native",
                        "engine_kind": "qwen4",
                        "mtp": 1,
                        "dflash": 0,
                        "speculation": ["MTP"],
                        "cache_slots": 1,
                        "active_slots": 1,
                        "slot_park_mib": 0,
                        "suffix_limit": 7,
                        "system_prefix": 0,
                        "images": False,
                        "live_lora": 0,
                    },
                    "runtime_config": {
                        "backend": "cuda",
                        "preset_name": "native-iq3-xxs.json",
                        "reasoning_effort": "high",
                        "thinking_budget": 0,
                        "fit_max_tokens": False,
                        "loop_guard": True,
                        "env": {
                            "TINTERO_QWEN4_KV_Q8": "1",
                            "TINTERO_QWEN4_PREFIX": "1",
                            "TINTERO_QWEN4_MTP_STEPS": "5",
                        },
                    },
                    "requests": list(reversed(state.requests)),
                    "totals": {"requests": len(state.requests)},
                    "hardware": {
                        "gpu_util": 84.0,
                        "gpu_mem_used": 14800 * (1 << 20),
                        "gpu_mem_total": 16303 * (1 << 20),
                        "gpu_temp": 63.0,
                        "gpu_power": 152.5,
                        "gpu_power_limit": 180.0,
                        "gpu_pcie_gen": 4,
                        "gpu_pcie_gen_max": 5,
                        "gpu_pcie_width": 8,
                        "gpu_pcie_width_max": 8,
                        "gpu_pcie_rx_mb": 6420.5,
                        "gpu_pcie_tx_mb": 180.2,
                        "ram_used": 28 * (1 << 30),
                        "ram_total": 96 * (1 << 30),
                    },
                    "hardware_static": {
                        "gpu_name": "NVIDIA GeForce RTX 5060 Ti",
                        "gpu_count": 1,
                        "cpu_name": "AMD Ryzen 9 5900X 12-Core Processor",
                        "cores": 12,
                        "threads": 24,
                        "psutil": True,
                    },
                })
                return
            self._send_json(404, {"error": {"message": "not found"}})

        def do_POST(self):
            if not self._auth_ok():
                self._send_json(401, {"error": {"message": "unauthorized"}})
                return
            if self.path != "/v1/chat/completions":
                self._send_json(404, {"error": {"message": "not found"}})
                return
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            state.seen_chat_bodies.append(body)
            content = body["messages"][0]["content"]
            max_tokens = int(body.get("max_tokens", 32))
            prompt_tokens = state._estimate_tokens(content)

            if state.overflow_first_call and not state.overflow_triggered and "cold-" in content:
                state.overflow_triggered = True
                fake_over = state.max_context - max_tokens + 60
                self._send_json(400, {
                    "error": {
                        "message": f"maximum context length is {state.max_context} tokens; prompt ({fake_over} tokens) + max tokens ({max_tokens}) exceeds the context; requests are never truncated"
                    }
                })
                return

            if prompt_tokens + max_tokens > state.max_context:
                self._send_json(400, {
                    "error": {
                        "message": f"maximum context length is {state.max_context} tokens; prompt ({prompt_tokens} tokens) + max tokens ({max_tokens}) exceeds the context; requests are never truncated"
                    }
                })
                return

            reused = min(prompt_tokens - 16, state._common_prefix_tokens(state.last_prompt_text, content))
            reused = max(0, reused)
            state.last_prompt_text = content
            new_tokens = max(1, prompt_tokens - reused)
            prefill_rate = (
                state.prefill_tok_s_override(content, reused)
                if callable(state.prefill_tok_s_override)
                else None
            )
            if prefill_rate is None:
                prefill_rate = 1200.0
            prompt_ms = round(new_tokens / float(prefill_rate) * 1000.0, 2)
            decode_tok_s = (
                state.decode_tok_s_override(content, reused)
                if callable(state.decode_tok_s_override)
                else None
            )
            if decode_tok_s is None:
                decode_tok_s = 82.5 if reused == 0 else 94.0
            decode_ms = round(max_tokens / decode_tok_s * 1000.0, 2)

            if state.drafts_mode == "measured":
                d_off, d_acc = 40, 28
            elif state.drafts_mode == "zero_offered":
                d_off, d_acc = 0, 0
            elif state.drafts_mode == "zero_accepted":
                d_off, d_acc = 20, 0
            else:
                d_off, d_acc = None, None

            row = {
                "time": time.time(),
                "duration_s": round((prompt_ms + decode_ms) / 1000.0, 3),
                "finish": "length",
                "api": "openai",
                "prefill_tok_s": round(new_tokens / (prompt_ms / 1000.0), 1),
                "prompt_tokens": prompt_tokens,
                "reused": reused,
                "output_tokens": max_tokens,
                "engine_generated": max_tokens,
                "prompt_ms": prompt_ms,
                "decode_ms": decode_ms,
                "decode_tok_s": decode_tok_s,
                "hit_rate": state.hit_rate,
                "drafts_offered": d_off,
                "drafts_accepted": d_acc,
            }
            state.requests.append(row)

            timings = {
                "cache_n": reused,
                "prompt_n": new_tokens,
                "prompt_ms": prompt_ms,
                "prompt_per_second": round(new_tokens / (prompt_ms / 1000.0), 1),
                "predicted_n": max_tokens,
                "predicted_ms": decode_ms,
                "predicted_per_second": decode_tok_s,
                **({"draft_n": d_off, "draft_n_accepted": d_acc} if d_off is not None else {}),
            }

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            chunks = [
                {"choices": [{"index": 0, "delta": {"content": state.secret_reply}, "finish_reason": None}]},
                {
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "length"}],
                    "usage": {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": max_tokens,
                        "total_tokens": prompt_tokens + max_tokens,
                        "prompt_tokens_details": {"cached_tokens": reused},
                    },
                    "timings": timings,
                },
            ]
            for ch in chunks:
                self.wfile.write(f"data: {json.dumps(ch)}\n\n".encode("utf-8"))
                self.wfile.flush()
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    return httpd, f"http://127.0.0.1:{httpd.server_port}"


class _AbsentAmdCard:
    def ok(self):
        return False


class _AbsentNvmlReader:
    """Stand-in NVML reader that reports no local NVIDIA driver cleanly."""
    quiet = True
    off = True
    skip: set[str] = set()

    def call(self, req):
        return None

    def _stop(self):
        return None


# ------------------------------------------------------------------------------------------------ tests
class DoctorMemoryLimitsTests(unittest.TestCase):
    def setUp(self):
        self.files = {
            "/proc/self/cgroup": "7:cpu:/old\n0::/shared/leaf\n",
            "/proc/self/mountinfo": r"40 2 0:30 / /cg\040two rw - cgroup2 none rw" + "\n",
            "/cg two/cgroup.controllers": "cpu memory io\n",
        }
        self.counters("/cg two/shared", 900, 1000, "max")
        self.counters("/cg two/shared/leaf", 30, 600, 25)

    def counters(self, path, current, maximum, high):
        for key, value in (("current", current), ("max", maximum), ("high", high)):
            self.files[f"{path}/memory.{key}"] = f"{value}\n"

    def read(self, name):
        if name not in self.files:
            raise FileNotFoundError(name)
        value = self.files[name]
        if isinstance(value, Exception):
            raise value
        return value

    def limits(self, host=800):
        with mock.patch.object(sys, "platform", "linux"):
            return D._cgroup_limits(host, read=self.read)

    def test_siblings_consume_parent_budget_and_high_is_separate(self):
        self.assertEqual(self.limits(), dict(status="limited", host_available_bytes=800,
                                             max_headroom_bytes=100, high_headroom_bytes=0,
                                             available_bytes=100))
        self.assertEqual(self.limits(80)["available_bytes"], 80)
        self.assertIsNone(self.limits(None)["available_bytes"])
        self.counters("/cg two/shared", 1001, 1000, "max")
        self.assertEqual(self.limits()["available_bytes"], 0)

    def test_unlimited_is_distinct_from_unknown_and_zero(self):
        self.counters("/cg two/shared", 0, "max", 25)
        self.counters("/cg two/shared/leaf", 0, "max", "max")
        self.assertEqual(self.limits(), dict(status="no_visible_limit", host_available_bytes=800,
                                             max_headroom_bytes=None, high_headroom_bytes=25,
                                             available_bytes=800))
        self.files["/proc/self/cgroup"] = "0::/\n"
        self.assertEqual(self.limits()["status"], "no_visible_limit")
        self.counters("/cg two", 0, 0, "max")  # namespace root still exposes counters
        self.assertEqual(self.limits()["status"], "partial")
        self.assertEqual(self.limits()["available_bytes"], 0)

    def test_subtree_mount_and_wider_mount(self):
        whole = self.files["/proc/self/mountinfo"]
        self.files["/proc/self/mountinfo"] = ("31 2 0:30 /share /wrong rw - cgroup2 none rw\n"
                                              "30 2 0:30 /shared /sub rw - cgroup2 none rw\n")
        self.counters("/sub/leaf", 30, 600, 25)
        self.counters("/sub", 900, 1000, "max")
        self.assertEqual(self.limits()["status"], "partial")
        self.assertEqual(self.limits()["available_bytes"], 100)
        self.files["/proc/self/mountinfo"] += whole
        self.assertEqual(self.limits()["status"], "limited")

    def test_unreadable_parent_never_reuses_leaf_usage(self):
        for bad in (PermissionError("private"), "-1", "3.5", "max", str(1 << 64)):
            with self.subTest(bad=bad):
                self.files["/cg two/shared/memory.current"] = bad
                result = self.limits()
                self.assertEqual(result["status"], "partial")
                self.assertEqual(result["available_bytes"], 570)
                self.assertNotIn("private", json.dumps(result))
        self.files["/cg two/shared/leaf/memory.max"] = "max"
        self.assertIsNone(self.limits()["available_bytes"])

    def test_missing_v1_and_unresolved_paths(self):
        for name in ("7:memory:/shared/leaf", "0::/../private", "0::relative", "", OSError("private")):
            self.files["/proc/self/cgroup"] = name
            self.assertEqual(self.limits()["status"], "unavailable")
            self.assertIsNone(self.limits()["available_bytes"])
        self.files["/proc/self/cgroup"] = "0::/shared/leaf"
        del self.files["/proc/self/mountinfo"]
        self.assertEqual(self.limits()["status"], "unavailable")
        with mock.patch.object(sys, "platform", "win32"):
            never = mock.Mock()
            self.assertEqual(D._cgroup_limits(123, read=never)["status"], "unsupported")
            never.assert_not_called()

    def test_opt_in_uses_one_unrounded_system_sample(self):
        psutil = mock.Mock()
        psutil.virtual_memory.return_value = mock.Mock(total=4096, available=123)
        psutil.swap_memory.side_effect = OSError()
        with mock.patch.dict(sys.modules, psutil=psutil), mock.patch.object(D, "_cgroup_limits") as probe:
            self.assertNotIn("cgroup_v2", D.probe_memory())
            probe.assert_not_called()
            psutil.reset_mock()
            D.probe_memory(memory_limits=True)
            probe.assert_called_once_with(123)
            psutil.virtual_memory.assert_called_once_with()
        with mock.patch.dict(sys.modules, psutil=None), mock.patch.object(D, "os") as system, \
                mock.patch.object(T._CpuRamFallback, "ram", return_value=(100, 145)), \
                mock.patch.object(D, "_cgroup_limits") as probe:
            system.name = "posix"
            D.probe_memory(memory_limits=True)
            probe.assert_called_once_with(45)

    def test_local_probe_only_and_explicit_schema(self):
        for args in ({"no_bench": True, "url": "http://localhost"}, {"config_path": "unused"}):
            with self.assertRaisesRegex(ValueError, "--memory-limits"):
                D.run_doctor(memory_limits=True, **args)
        self.assertTrue(D.build_parser().parse_args(["--no-bench", "--memory-limits"]).memory_limits)
        options = dict(no_bench=True, nvml_reader=_AbsentNvmlReader(), allow_nvidia_smi=False)
        with mock.patch.object(D, "_cgroup_limits", return_value=self.limits()) as probe:
            plain = D.run_doctor(**options)
            probe.assert_not_called()
            self.assertNotIn("cgroup_v2", plain["hardware"]["memory"])
            self.assertNotIn("cgroup v2", D.render_markdown(plain))
            report = D.run_doctor(memory_limits=True, **options)
            probe.assert_called_once()
        D.validate_report_schema(report)
        md = D.render_markdown(report)
        self.assertIn("available estimate `100`", md)
        self.assertNotIn("/shared/leaf", md + json.dumps(report))
        for bad in ({"path": "private"}, {"status": "private"}, {"available_bytes": True},
                    {"max_headroom_bytes": -1}, {"high_headroom_bytes": "/private"}):
            report["hardware"]["memory"]["cgroup_v2"] = {**self.limits(), **bad}
            with self.assertRaisesRegex(ValueError, "cgroup_v2"):
                D.validate_report_schema(report)


class DoctorContextAndPromptTests(unittest.TestCase):
    def test_parse_depths(self):
        self.assertEqual(D.parse_depths("1k,8k,32k,64k,128k,256k"),
                         [1024, 8192, 32768, 65536, 131072, 262144])
        self.assertEqual(D.parse_depths("512, 1024, 1k"), [512, 1024])
        with self.assertRaises(ValueError):
            D.parse_depths("16")
        with self.assertRaises(ValueError):
            D.parse_depths("abc")

    def test_plan_depths_respects_256k_context_and_output_reserve(self):
        plans = D.plan_depths(list(D.DEFAULT_DEPTHS), max_context=262144, gen_tokens=128,
                              run_prefix_reuse=True, exact_tokenizer=True)
        self.assertEqual(len(plans), 6)
        for p in plans[:-1]:
            self.assertEqual(p["status"], "planned")
            self.assertFalse(p["clamped_for_output_reserve"])
            self.assertEqual(p["target_cold_prompt_tokens"], p["nominal_depth"])
        last = plans[-1]
        self.assertEqual(last["nominal_depth"], 262144)
        self.assertEqual(last["status"], "planned")
        self.assertTrue(last["clamped_for_output_reserve"])
        # Both cold and reuse targets strictly reserve gen_tokens inside 262144.
        self.assertLessEqual(last["target_cold_prompt_tokens"] + 128, 262144)
        self.assertLessEqual(last["target_reuse_prompt_tokens"] + 128, 262144)
        self.assertGreater(last["target_reuse_prompt_tokens"], last["target_cold_prompt_tokens"])

    def test_plan_depths_skips_above_capacity_and_tiny_context(self):
        plans = D.plan_depths(list(D.DEFAULT_DEPTHS), max_context=32768, gen_tokens=128,
                              run_prefix_reuse=True, exact_tokenizer=False)
        by_depth = {p["nominal_depth"]: p for p in plans}
        self.assertEqual(by_depth[1024]["status"], "planned")
        self.assertEqual(by_depth[8192]["status"], "planned")
        self.assertEqual(by_depth[32768]["status"], "planned")
        self.assertTrue(by_depth[32768]["clamped_for_output_reserve"])
        self.assertLessEqual(by_depth[32768]["target_reuse_prompt_tokens"] + 128, 32768)
        for d in (65536, 131072, 262144):
            self.assertEqual(by_depth[d]["status"], "skipped")
            self.assertEqual(by_depth[d]["skip_reason"], "depth_exceeds_max_context")

        tiny = D.plan_depths([128], max_context=180, gen_tokens=150, run_prefix_reuse=True, exact_tokenizer=True)
        self.assertEqual(tiny[0]["status"], "skipped")
        self.assertEqual(tiny[0]["skip_reason"], "insufficient_context_for_output_reserve")

    def test_deterministic_prompts_and_exact_tokenizer_cap(self):
        g1 = D.DoctorPromptGenerator()
        g2 = D.DoctorPromptGenerator()
        p1 = g1.build_prompt(1024, tag="cold-d1024-r1", block_offset=100)
        p2 = g2.build_prompt(1024, tag="cold-d1024-r1", block_offset=100)
        self.assertEqual(p1, p2)

        p_other = g1.build_prompt(1024, tag="cold-d1024-r2", block_offset=200)
        self.assertNotEqual(p1[:80], p_other[:80])

        followup = g1.build_prefix_followup(p1, suffix_tokens=64, tag="reuse-d1024-r1")
        self.assertTrue(followup.startswith(p1))
        self.assertGreater(len(followup), len(p1))

        with tempfile.TemporaryDirectory() as tmp:
            gguf_path = Path(tmp) / "tiny.gguf"
            write_synthetic_qwen4_gguf(gguf_path)
            tok, tmpl = S.gguf_frontend(gguf_path)
            g_exact = D.DoctorPromptGenerator(tokenizer=tok, template=tmpl)
            p_exact = g_exact.build_prompt(512, tag="cold-exact", max_tokens_cap=512)
            actual = len(tok.encode(tmpl.render([{"role": "user", "content": p_exact}]), parse_special=True))
            self.assertLessEqual(actual, 512)
            self.assertGreater(actual, 300)


class DoctorSafeRuntimeEnvTests(unittest.TestCase):
    def test_ik2_performance_knobs_are_reported_and_secrets_are_not(self):
        # Every key below is a real engine knob (docs/SETTINGS.md, presets); doctor
        # reports must carry them or two runs with different kernels look identical.
        env = {
            "IK2_BLACKWELL_NVFP4": "1",
            "IK2_GROUP_MMA": "3",
            "IK2_DRAFT_WIDTH": "8",
            "IK2_DRAFT_ADAPT": "0",
            "IK2_DFLASH2_QUANT": "q8",
            "IK2_DFLASH2_SAMPLE": "prob",
            "IK2_BATCH_GROUP_MOE": "2",
            "IK2_ATTN_MMA": "3",
            "IK2_BLOCK": "1",
            "IK2_FAST_LOAD": "1",
            # Not allowlisted: must never reach a shared report.
            "IK2_MODEL_PATH": "/home/someone/models/secret.gguf",
            "OPENAI_API_KEY": "sk-not-a-real-key",
            "IK2_KV": "",  # empty values are dropped, not reported as set
        }
        out = D.safe_runtime_env(env)
        self.assertEqual(out, {k: v for k, v in env.items()
                               if k.startswith("IK2_") and k != "IK2_MODEL_PATH" and v})
        self.assertTrue(set(out) <= D.SAFE_RUNTIME_ENV_KEYS)
        self.assertEqual(D.safe_runtime_env(None), {})
        self.assertEqual(D.safe_runtime_env("not-a-dict"), {})

    def test_qwen4_graph_and_preset_knobs_are_reported(self):
        # Graph toggles move decode by several percent and three shipped-preset
        # keys were silently dropped, so stock-vs-coding and DGX reports hid
        # real differences.
        env = {
            "TINTERO_QWEN4_NO_GRAPH": "1",
            "TINTERO_QWEN4_CACHE_GRAPH": "0",
            "TINTERO_QWEN4_CACHE_GRAPH_AFTER": "4",
            "TINTERO_QWEN4_MTP_GRAPH": "0",
            "TINTERO_QWEN4_VERIFY_GRAPH": "0",
            "TINTERO_QWEN4_MTP_COND_GRAPH": "0",
            "TINTERO_QWEN4_DOORBELL": "0",
            "TINTERO_QWEN4_ZERO_COPY": "1",
            "TINTERO_QWEN4_PREFIX_BRANCH": "1",
            "TINTERO_QWEN4_DRAFT_PROXY": "0",
            "TINTERO_QWEN4_DRAFT_PROXY_K": "2048",
            "TINTERO_QWEN4_HEAD_PROXY": "1",
            "TINTERO_QWEN4_HEAD_PROXY_BITS": "4",
            "TINTERO_QWEN4_HEAD_PROXY_K": "64",
            "TINTERO_QWEN4_DRAFT_N_SAMPLED": "4",
            "TINTERO_QWEN4_EXPERT_CACHE_MIB": "8192",
            "TINTERO_QWEN4_HOST_CACHE_MIB": "16384",
        }
        self.assertEqual(D.safe_runtime_env(env), env)

    def test_nano_worker_path_is_redacted(self):
        for path in ("/home/alice/models/head.gguf", r"C:\Users\Alice\head.gguf"):
            env = {"NEMO_MTP_HIP": path, "NEMO_MTP_FUSED": "1"}
            self.assertEqual(D.safe_runtime_env(env), {
                "NEMO_MTP_HIP_NAME": "head.gguf", "NEMO_MTP_FUSED": "1",
            })

    def test_shipped_preset_env_keys_are_allowlisted(self):
        # Guard: a preset knob doctor drops makes two different runs look
        # identical in a shared report (PREFIX_BRANCH/HEAD_PROXY regressed so).
        redacted_or_excluded = set(D.RUNTIME_ENV_PATH_KEYS)
        missing = {}
        for preset in sorted((ROOT / "docs").glob("*/*.json")):
            data = json.loads(preset.read_text(encoding="utf-8"))
            if not isinstance(data, dict) or not isinstance(data.get("env"), dict):
                continue
            env = data["env"]
            dropped = sorted(set(env) - D.SAFE_RUNTIME_ENV_KEYS - redacted_or_excluded)
            if dropped:
                missing[preset.name] = dropped
        self.assertEqual(
            missing,
            {},
            "Preset env keys missing from doctor: add scalar flags/numbers to "
            "SAFE_RUNTIME_ENV_KEYS, or redact path/secret keys (like "
            "TINTERO_QWEN4_DRAFT_VOCAB_FILE) instead of allowlisting raw values.",
        )


class DoctorBuildVersionTests(unittest.TestCase):
    def test_version_from_metrics_prefers_the_new_key_and_reads_the_old(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(D, "MAYA_VERSION", None):
            root = Path(tmp)                              # (no VERSION file: the server's /metrics says)
            for engine, want in (({"tintero_version": "0.5.0", "maya_version": "0.4.0"}, "0.5.0"),
                                 ({"maya_version": "0.4.0"}, "0.4.0")):
                with self.subTest(engine=engine):
                    self.assertEqual(D.probe_build(root, server_metrics={"engine": engine})["tintero_version"], want)


class DoctorGgufAndLogTests(unittest.TestCase):
    def test_probe_gguf_extracts_mixed_quant_metadata_without_path_leak(self):
        with tempfile.TemporaryDirectory() as tmp:
            secret_dir = Path(tmp) / "Users" / "SecretAlice" / "PrivateModels"
            secret_dir.mkdir(parents=True)
            model = secret_dir / "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
            write_synthetic_qwen4_gguf(model)
            # Create a dummy second shard to verify shard aggregation.
            shard2 = secret_dir / "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf"
            shard2.write_bytes(b"0" * 4096)

            info = D.probe_gguf(model)
            self.assertTrue(info["available"])
            self.assertEqual(info["file_name"], "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf")
            self.assertEqual(info["architecture"], "qwen4exp")
            self.assertEqual(info["general_name"], "Qwen4-35B-A3B")
            self.assertEqual(info["context_length"], 262144)
            self.assertEqual(info["expert_count"], 256)
            self.assertEqual(info["expert_used_count"], 8)
            self.assertEqual(info["shards_found"], 2)
            self.assertEqual(info["split_count"], 2)
            self.assertEqual(info["routed_expert_tensor_types"], {"IQ3_S": 2, "IQ3_XXS": 1, "Q4_K": 1})
            self.assertTrue(info["has_mtp_tensors"])
            self.assertTrue(info["has_ple_tensors"])
            self.assertIsNotNone(info["header_sha256_prefix"])
            serialized = json.dumps(info)
            self.assertNotIn("SecretAlice", serialized)
            self.assertNotIn("PrivateModels", serialized)

            # Embedded Qwen4 MTP indicated via qwen4exp.nextn_predict_layers (no mtp.* tensor prefix)
            model_nextn = secret_dir / "qwen4-nextn.gguf"
            write_synthetic_qwen4_gguf(model_nextn, nextn_layers=1)
            self.assertTrue(D.probe_gguf(model_nextn)["has_mtp_tensors"])

    def test_gpu1_profile_log_and_markdown(self):
        lines = [
            "Qwen4 GPU 1: 7500 MiB free after scratch (tile 512, cc 7.x), 640 MiB reserved, pinned host copies",
            "Qwen4 GPU 1: layer 2, 256 resident experts (2097152 bytes)",
            "Qwen4 GPU 1: layer 7, 256 resident experts (1048576 bytes)",
            "Qwen4 GPU 1: 8192 prompt and 128 decode expert-layer rows, 832000 bytes transferred",
            "Qwen4 GPU 1: prefill rows=8192 tiles=16 bytes=819200",
            "Qwen4 GPU 1: prefill input_ms=0.123456 output_ms=1.500000 compute_ms=2.750000 wait_ms=0.000000",
            "Qwen4 GPU 1: decode rows=128 tiles=128 bytes=12800",
            "Qwen4 GPU 1: decode input_ms=0.100000 output_ms=0.200000 compute_ms=1.000000 wait_ms=0.300000",
            "Qwen4 GPU 1: layer 4, 256 resident experts (1048576 bytes) /private/secret",
            "Qwen4 GPU 1: exception: /private/secret",
        ]
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "engine.log"
            log.write_text("\n".join(lines), encoding="utf-8")
            report = D.run_doctor(log_path=log, no_bench=True, nvml_reader=_AbsentNvmlReader(), allow_nvidia_smi=False)
        D.validate_report_schema(report)
        gpu = report["engine_diagnostics"]["gpu1"]
        self.assertEqual(gpu["tile"], 512)
        self.assertEqual(gpu["copy_path"], "pinned host")
        self.assertEqual([layer["index"] for layer in gpu["layers"]], [2, 7])
        self.assertEqual(gpu["bytes"], gpu["prefill"]["bytes"] + gpu["decode"]["bytes"])
        self.assertEqual(gpu["prefill"]["wait_ms"], 0)
        self.assertEqual(gpu["decode"]["compute_ms"], 1)
        md = D.render_markdown(report)
        self.assertIn("512 resident experts (3.0 MiB)", md)
        self.assertIn("| prefill | 8192 | 16 | 819200 | 0.123456 | 1.5 | 2.75 | 0.0 |", md)
        self.assertNotIn("/private/secret", json.dumps(report) + md)
        gpu["decode"]["raw"] = "private"
        with self.assertRaises(ValueError):
            D.validate_report_schema(report)

    def test_gpu1_old_log_restart_and_disabled_timing(self):
        startup = "Qwen4 GPU 1: 12000 MiB free after scratch (tile 64, cc 8.x), 640 MiB reserved, cudaMemcpyPeerAsync copies"
        legacy = startup.replace(" (tile 64, cc 8.x)", "")
        lines = [legacy, "Qwen4 GPU 1: 10 prompt and 0 decode expert-layer rows, 128 bytes transferred"]
        gpu = D.parse_engine_log(lines)["gpu1"]
        self.assertEqual(gpu["copy_path"], "cudaMemcpyPeerAsync")
        self.assertEqual(gpu["decode_rows"], 0)
        self.assertNotIn("tile", gpu)
        self.assertNotIn("prefill", gpu)
        gpu = D.parse_engine_log(lines + [startup, "Qwen4 GPU 1: prefill rows=64 tiles=1 bytes=1024"])["gpu1"]
        self.assertNotIn("bytes", gpu)
        self.assertNotIn("input_ms", gpu["prefill"])
        self.assertIn("| prefill | 64 | 1 | 1024 | N/A | N/A | N/A | N/A |", D._render_gpu1(gpu))
        self.assertNotIn("gpu1", D.parse_engine_log(["Qwen4 GPU 1: unrelated"]))
        knobs = {"TINTERO_QWEN4_GPU1_" + k: v for k, v in
                 (("PROFILE", "1"), ("HOST", "0"), ("MIB", "4096"), ("TILE", "256"))}
        self.assertEqual(D.safe_runtime_env(knobs), knobs)
        self.assertEqual(D.safe_runtime_env({"TINTERO_QWEN4_GPU1_HOST": "/private/secret"}), {})

    def test_mtp_confidence_and_observed_chain_lengths(self):
        diag = D.parse_engine_log([
            "tintero: Qwen4 MTP confidence: source=full steps=5 min_p=0.55 gate=on",
            "qwen4 MTP chains: requested=10 shortened=7",
            "qwen4 MTP chains: requested=3 shortened=0",
        ])
        self.assertEqual(diag["mtp_confidence"], {"source": "full", "steps": 5, "min_p": 0.55, "enabled": True})
        self.assertEqual((diag["mtp_shortened"], diag["mtp_chains"]), (7, 13))
        diag = D.parse_engine_log(["tintero: Qwen4 MTP confidence: source=proxy steps=1 min_p=0.75 gate=off"])
        self.assertFalse(diag["mtp_confidence"]["enabled"])
        self.assertNotIn("mtp_chains", diag)

    def test_parse_engine_log_extracts_allowlisted_counters_only(self):
        log_lines = [
            "SECRET_RAW_LOG_LINE C:\\Users\\Alice\\secret.gguf Bearer sk-1234567890",
            "tintero: Qwen4 GPU weights loaded: 8.42 GiB on GPU (12/40 MoE expert layers GPU-resident, embd on GPU, PLE on host)",
            "tintero: Qwen4 KV cache: q8_0 (0.31 GiB mapped for 4096/262144 ctx, elastic=vmm)",
            "tintero: Qwen4 expert cache: 4309 of 10240 experts, 6.36 GiB (4 size buckets, overlap=copy_stream)",
            "tintero: Qwen4 pinned host expert pool: 5931 of 10240 experts, 11.28 GiB (direct=0, threads=8, tier=ram)",
            "tintero: Qwen4 MTP draft vocabulary: 40960 fixed, 8192 FIFO, 49152 total rows",
            "qwen4 expert cache: 9000 hits, 1000 misses (90.0% hit), 3600 decode hits, 400 decode misses (90.0% decode hit, 12 bypass)",
            "qwen4 expert traffic, decode: 128 tokens, 14.250 misses/token, 21.500 MiB/token uploaded, 0.000 MiB/token disk",
            "qwen4 host store: 1200 ram hits, 0 disk reads (0.00 GiB from disk, 100.0% ram hit, 0 demotes)",
            "qwen4 PLE prefill: 8192 rows, 4096 cache hits, 24 grouped file reads",
            "qwen4 cache trace: tokens=64 misses=120 uploaded_mib=180.5 disk_mib=0.0 rows=4309",
            'SPEC_METRICS {"version":1,"engine":"qwen4","path":"serve","emitted":10,"modes":{"mtp":{"rounds":4,"zero_proposal_rounds":0,"full_accept_rounds":1,"censored_rounds":0,"emitted_accepted":6,"emitted_target":4,"proposed":[4,4,2],"accepted":[3,2,1],"first_reject":[1,1,1],"draft_ms":4.0,"verify_ms":16.0}}}',
        ]
        diag = D.parse_engine_log(log_lines)
        self.assertTrue(diag["available"])
        self.assertEqual(diag["kv_cache_mode"], "q8_0")
        self.assertEqual(diag["kv_elastic_mode"], "vmm")
        self.assertEqual(diag["kv_max_ctx"], 262144)
        self.assertEqual(diag["expert_cache_gpu_experts"], 4309)
        self.assertEqual(diag["host_pool_experts"], 5931)
        self.assertEqual(diag["expert_cache_summary"]["decode_hit_rate"], 0.9)
        self.assertEqual(diag["expert_traffic"][0]["uploaded_mib_per_token"], 21.5)
        self.assertEqual(diag["host_store_summary"]["ram_hit_rate"], 1.0)
        self.assertEqual(diag["ple_stats"]["prefill"]["grouped_file_reads"], 24)
        self.assertEqual(diag["cache_trace_summary"]["uploaded_mib_total"], 180.5)
        self.assertIn("qwen4/serve", diag["spec_metrics"])
        raw = json.dumps(diag)
        self.assertNotIn("SECRET_RAW_LOG_LINE", raw)
        self.assertNotIn("Alice", raw)
        self.assertNotIn("sk-1234567890", raw)

    def test_parse_engine_log_extracts_elastic_kv_estimated_ctx(self):
        diag = D.parse_engine_log([
            "tintero: Qwen4 KV cache: q4_0 (0.09 GiB mapped for 4096/262144 ctx, elastic=vmm, ~81920 est. populated ctx)",
            "tintero: Qwen4 elastic KV note: --max-context 262144 exceeds current VRAM headroom (~81920 populated ctx estimated with q4_0 KV)",
        ])
        self.assertTrue(diag["available"])
        self.assertEqual(diag["kv_cache_mode"], "q4_0")
        self.assertEqual(diag["kv_mapped_ctx"], 4096)
        self.assertEqual(diag["kv_max_ctx"], 262144)
        self.assertEqual(diag["kv_elastic_mode"], "vmm")
        self.assertEqual(diag["kv_estimated_ctx"], 81920)
        report = {
            "schema_version": D.SCHEMA_VERSION,
            "tool": {"name": "tintero doctor", "version": "0.4.1"},
            "generated_at_utc": "2026-12-24T00:00:00Z",
            "mode": "attach",
            "environment": {},
            "hardware": {"cpu": {}, "memory": {}, "drivers": {}, "gpus": []},
            "build": {},
            "gguf": {"available": False},
            "engine_config": {},
            "benchmark": {"enabled": False},
            "engine_diagnostics": diag,
            "availability": {},
            "comparability_notes": [],
        }
        D.validate_report_schema(report)
        md = D.render_markdown(report)
        self.assertIn("est. populated ~`81920` ctx", md)

    def test_parse_engine_log_surfaces_pinned_host_store_fallback_and_backoff(self):
        # 1. Windows WDDM bad allocation fallback to mmap staging
        diag = D.parse_engine_log([
            "tintero: Qwen4 GPU weights loaded: 2.24 GiB on GPU (1/41 MoE expert layers GPU-resident, embd on host, PLE on host-mmap)",
            "tintero: Qwen4 expert cache: 9839 of 10240 experts, 11.02 GiB (4 size buckets, overlap=on)",
            "tintero: host pinned expert store unavailable (bad allocation), falling back to mmap staging",
        ])
        self.assertTrue(diag["available"])
        self.assertEqual(diag["host_pool_fallback_reason"], "bad_alloc")
        self.assertEqual(diag["host_pool_tier"], "mmap-staging")
        report = {
            "schema_version": D.SCHEMA_VERSION,
            "tool": {"name": "tintero doctor", "version": "0.4.1"},
            "generated_at_utc": "2026-12-14T00:00:00Z",
            "mode": "attach",
            "environment": {},
            "hardware": {"cpu": {}, "memory": {}, "drivers": {}, "gpus": []},
            "build": {},
            "gguf": {"available": False},
            "engine_config": {},
            "benchmark": {"enabled": False},
            "engine_diagnostics": diag,
            "availability": {},
            "comparability_notes": [],
        }
        D.validate_report_schema(report)
        md = D.render_markdown(report)
        self.assertIn("pinned host pool `unavailable` (reason `bad_alloc`, fallback `mmap-staging`)", md)

        # 2. Privacy: DirectFile path in error message must never leak into diagnostics
        diag_path = D.parse_engine_log([
            r"tintero: host pinned expert store unavailable (DirectFile: cannot open C:\Users\SecretAlice\model.gguf), falling back to mmap staging",
        ])
        self.assertEqual(diag_path["host_pool_fallback_reason"], "direct_file_open_failed")
        self.assertNotIn("SecretAlice", json.dumps(diag_path))
        self.assertNotIn("C:\\Users", json.dumps(diag_path))

        # 3. Graceful pinned budget backoff
        diag_backoff = D.parse_engine_log([
            "tintero: Qwen4 pinned host store backed off from 11.47 GiB to 7.20 GiB after pinned allocation limit",
            "tintero: Qwen4 pinned host expert pool: 6400 of 10240 experts, 7.20 GiB (direct=on, threads=8, tier=cooperative)",
        ])
        self.assertEqual(diag_backoff["host_pool_requested_gib"], 11.47)
        self.assertEqual(diag_backoff["host_pool_backed_off_gib"], 7.2)
        report["engine_diagnostics"] = diag_backoff
        D.validate_report_schema(report)
        md_backoff = D.render_markdown(report)
        self.assertIn("Pinned host pool backoff: requested `11.47 GiB` -> allocated `7.20 GiB`", md_backoff)


class DoctorEndToEndAndPrivacyTests(unittest.TestCase):
    def test_attach_full_report_separates_phases_and_enforces_privacy(self):
        with tempfile.TemporaryDirectory() as tmp:
            priv_dir = Path(tmp) / "Users" / "SecretAlice" / "MySecretProject"
            priv_dir.mkdir(parents=True)
            model = priv_dir / "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
            write_synthetic_qwen4_gguf(model)
            cfg = priv_dir / "my-qwen4-preset.json"
            cfg.write_text(json.dumps({
                "backend": "cuda",
                "args": ["--model", str(model), "--max-context", "4096"],
                "reasoning_effort": "high",
                "api_key": "sk-secret-api-key-99999999",
                "env": {
                    "TINTERO_QWEN4_KV_Q8": "1",
                    "TINTERO_QWEN4_PREFIX": "1",
                    "TINTERO_QWEN4_DRAFT_VOCAB_FILE": r"C:\Users\SecretAlice\table\qwen4-code-es-40960.u32",
                    "UNRELATED_PRIVATE_SECRET": "DONT_LEAK_THIS_ENV_VALUE",
                },
            }), encoding="utf-8")
            log_file = priv_dir / "server.log"
            log_file.write_text(
                "SECRET_LOG_CONTENT_NEVER_EXPORT\n"
                "tintero: Qwen4 KV cache: q8_0 (0.45 GiB mapped for 4096/4096 ctx, elastic=vmm)\n",
                encoding="utf-8",
            )

            state = _FakeTinteroState(
                max_context=4096,
                api_key="sk-secret-api-key-99999999",
                drafts_mode="measured",
                hit_rate=None,
                model_path_prop=str(model),
                secret_reply="TOP_SECRET_MODEL_REPLY_XYZ",
                secret_template="SECRET_CHAT_TEMPLATE_CONTENT",
            )
            httpd, url = start_fake_server(state)
            self.addCleanup(httpd.shutdown)
            self.addCleanup(httpd.server_close)

            with mock.patch.object(T, "amd_card", return_value=_AbsentAmdCard()):
                report = D.run_doctor(
                    url=url,
                    config_path=cfg,
                    log_path=log_file,
                    api_key="sk-secret-api-key-99999999",
                    depths=[1024, 4096, 8192],
                    gen_tokens=64,
                    repeats=1,
                    warmup_runs=1,
                    run_prefix_reuse=True,
                    nvml_reader=_AbsentNvmlReader(),  # forces fallback to server_metrics GPU readings
                    allow_nvidia_smi=False,
                    sample_interval_s=0.05,
                )
            D.validate_report_schema(report)
            md = D.render_markdown(report)

            # Warmup separated from measured depths
            self.assertEqual(len(report["benchmark"]["warmup"]), 1)
            self.assertEqual(report["benchmark"]["warmup"][0]["phase"], "warmup")

            by_d = {d["nominal_depth"]: d for d in report["benchmark"]["depths"]}
            self.assertEqual(by_d[1024]["status"], "ok")
            self.assertEqual(by_d[4096]["status"], "ok")
            self.assertTrue(by_d[4096]["clamped_for_output_reserve"])
            self.assertEqual(by_d[8192]["status"], "skipped")
            self.assertEqual(by_d[8192]["skip_reason"], "depth_exceeds_max_context")

            # Cold prefill vs prefix reuse separation
            d1k = by_d[1024]
            self.assertEqual(d1k["cold_runs"][0]["reused_tokens"], 0)
            self.assertGreater(d1k["reuse_runs"][0]["reused_tokens"], 0)
            self.assertGreater(d1k["summary"]["reuse_ratio_median"], 0.5)
            self.assertAlmostEqual(d1k["summary"]["cold_decode_tok_s_median"], 82.5, places=1)
            self.assertAlmostEqual(d1k["summary"]["reuse_decode_tok_s_median"], 94.0, places=1)
            self.assertAlmostEqual(d1k["summary"]["draft_acceptance_rate"], 0.7, places=3)

            # Server telemetry fallback populated GPU & PCIe
            self.assertEqual(report["hardware"]["gpu_count"], 1)
            self.assertEqual(report["hardware"]["gpus"][0]["name"], "NVIDIA GeForce RTX 5060 Ti")
            self.assertEqual(report["hardware"]["gpus"][0]["pcie_width_current"], 8)
            self.assertEqual(report["engine_config"]["kv_cache_mode"], "q8_0")
            self.assertTrue(report["engine_config"]["kv_elastic_vmm"])
            self.assertTrue(report["engine_config"]["api_key_configured"])
            self.assertEqual(report["engine_config"]["server_target"], "loopback_http")
            self.assertEqual(
                report["engine_config"]["effective_env_knobs"]["TINTERO_QWEN4_DRAFT_VOCAB_FILE_NAME"],
                "qwen4-code-es-40960.u32",
            )
            # Expert cache per-request is None (N/A), NOT coerced to 0!
            self.assertIsNone(d1k["summary"]["expert_cache_hit_rate_median"])
            self.assertFalse(report["availability"]["expert_cache_per_request"]["available"])

            # Strict privacy audit on BOTH JSON and Markdown!
            json_text = json.dumps(report)
            sentinels = [
                "SecretAlice",
                "MySecretProject",
                "sk-secret-api-key-99999999",
                "DONT_LEAK_THIS_ENV_VALUE",
                "TOP_SECRET_MODEL_REPLY_XYZ",
                "SECRET_CHAT_TEMPLATE_CONTENT",
                "SECRET_LOG_CONTENT_NEVER_EXPORT",
                "SECRET_PRIOR_SESSION_DATA",
                "127.0.0.1",
                str(httpd.server_port),
                "Technical system trace follows",
                "Continue with a numbered technical checklist",
            ]
            for s in sentinels:
                self.assertNotIn(s, json_text, f"Sentinel {s!r} leaked into JSON report")
                self.assertNotIn(s, md, f"Sentinel {s!r} leaked into Markdown report")

    def test_distinguishes_unavailable_vs_real_zeros(self):
        for mode, exp_rate, exp_status, md_expect in (
            ("unavailable", None, "unavailable", "| N/A |"),
            ("zero_offered", None, "zero_offered", "| 0 offered |"),
            ("zero_accepted", 0.0, "measured", "| 0.0% (0/20) |"),
        ):
            state = _FakeTinteroState(max_context=2048, drafts_mode=mode, hit_rate=0.0 if mode == "zero_accepted" else None)
            httpd, url = start_fake_server(state)
            try:
                with mock.patch.object(T, "amd_card", return_value=_AbsentAmdCard()):
                    report = D.run_doctor(
                        url=url, depths=[1024], gen_tokens=32, repeats=1, warmup_runs=1,
                        run_prefix_reuse=False, nvml_reader=_AbsentNvmlReader(), allow_nvidia_smi=False,
                        sample_interval_s=0.05,
                    )
                run = report["benchmark"]["depths"][0]["cold_runs"][0]
                self.assertEqual(run["draft_acceptance_rate"], exp_rate)
                self.assertEqual(run["draft_acceptance_status"], exp_status)
                if mode == "zero_accepted":
                    self.assertEqual(run["expert_cache_hit_rate"], 0.0)
                    self.assertTrue(report["availability"]["expert_cache_per_request"]["available"])
                else:
                    self.assertIsNone(run["expert_cache_hit_rate"])
                    self.assertFalse(report["availability"]["expert_cache_per_request"]["available"])
                md = D.render_markdown(report)
                self.assertIn(md_expect, md)
            finally:
                httpd.shutdown()
                httpd.server_close()

    def test_stream_engine_error_marks_depth_error_skips_reuse_and_keeps_vram(self):
        res = D._extract_request_result(
            "prefill_cold", 1, 130848,
            {"wall_s": 32.0, "ttft_ms": None, "usage": {}, "timings": {}, "finish_reason": "error", "stream_error": False},
            {"prompt_tokens": 130838, "reused": None, "output_tokens": 0, "prompt_ms": None, "decode_ms": None, "finish": "error"},
            D.PhaseTelemetrySampler.summarize_window([{"gpu_util": 97.0, "vram_used_mib": 12163.0, "pcie_rx_mb_s": 8900.0}]),
            D.PhaseTelemetrySampler.summarize_window([]),
            D.PhaseTelemetrySampler.summarize_window([{"gpu_util": 97.0, "vram_used_mib": 12163.0, "pcie_rx_mb_s": 8900.0}]),
        )
        self.assertEqual(res["status"], "error")
        self.assertEqual(res["error_code"], "engine_error")
        agg = D._aggregate_depth([res], [])
        self.assertEqual(agg["peak_vram_used_mib"], 12163.0)
        self.assertEqual(agg["cold_prompt_tokens_median"], 130838.0)

    def test_empty_output_even_with_timings_and_stream_without_counts(self):
        for usage, chunks, expected in [
            ({"completion_tokens": 0}, 0, "empty_output"),
            ({}, 0, "empty_output"),
            ({}, 2, None),
        ]:
            with self.subTest(usage=usage, chunks=chunks):
                res = D._extract_request_result(
                    "prefill_cold", 1, 1024,
                    {"usage": usage, "delta_chunks": chunks, "timings": {"prompt_ms": 10, "decode_ms": 3}},
                    None, {}, {}, {},
                )
                self.assertEqual(res["error_code"], expected)
                self.assertEqual(res["status"], "error" if expected else "ok")

    def test_partial_depth_reports_cold_and_reuse_failures(self):
        state = _FakeTinteroState(max_context=4096)
        httpd, url = start_fake_server(state)
        self.addCleanup(httpd.shutdown)
        self.addCleanup(httpd.server_close)
        execute = D._execute_measured_request

        def measured(*args, **kwargs):
            phase, rep = kwargs["phase"], kwargs["repeat"]
            if (phase == "prefill_cold" and rep > 1) or phase == "prefix_reuse":
                return D._error_request_result(phase, rep, kwargs["target_prompt_tokens"], "engine_error"), None
            return execute(*args, **kwargs)

        for repeats in (1, 3):
            with self.subTest(repeats=repeats), mock.patch.object(D, "_execute_measured_request", measured):
                report = D.run_doctor(
                    url=url, depths=[1024], gen_tokens=64, repeats=repeats, warmup_runs=0,
                    run_prefix_reuse=True, nvml_reader=_AbsentNvmlReader(), allow_nvidia_smi=False,
                )
                depth = report["benchmark"]["depths"][0]
                self.assertEqual(depth["status"], "partial")
                self.assertEqual(len(depth["reuse_runs"]), 1)
                self.assertIsNotNone(depth["summary"]["cold_prefill_tok_s_median"])
                self.assertEqual(report["benchmark"]["decode_summary"], [])
                self.assertIn(f"**PARTIAL** (cold 1/{repeats}, reuse 0/1 passed, engine_error)", D.render_markdown(report))

    def test_overflow_auto_recalibration_recovers_cleanly(self):
        state = _FakeTinteroState(max_context=2048, overflow_first_call=True)
        httpd, url = start_fake_server(state)
        self.addCleanup(httpd.shutdown)
        self.addCleanup(httpd.server_close)

        report = D.run_doctor(
            url=url, depths=[2048], gen_tokens=64, repeats=1, warmup_runs=0,
            run_prefix_reuse=False, nvml_reader=_AbsentNvmlReader(), allow_nvidia_smi=False,
            sample_interval_s=0.05,
        )
        self.assertTrue(state.overflow_triggered)
        self.assertEqual(report["benchmark"]["depths"][0]["status"], "ok")
        self.assertEqual(report["benchmark"]["depths"][0]["cold_runs"][0]["status"], "ok")

    def test_real_server_mock_engine_marked_as_simulated(self):
        tok = S.ByteTokenizer()
        tmpl = ChatTemplate(ROOT / "serve" / "chat_template.jinja")
        engine = S.MockEngine(tok, ["Item 1: steady allocation check. Item 2: cache verification complete."])
        svc = S.Service(engine, tok, tmpl, model_name="mock")
        svc.runtime_config = {
            "backend": "mock", "preset_name": None, "reasoning_effort": None,
            "thinking_budget": 0, "fit_max_tokens": False, "loop_guard": True, "env": {},
        }
        httpd = S.serve(svc, host="127.0.0.1", port=0)
        self.addCleanup(httpd.shutdown)
        self.addCleanup(httpd.server_close)
        url = f"http://127.0.0.1:{httpd.server_port}"

        report = D.run_doctor(
            url=url, depths=[256], gen_tokens=16, repeats=1, warmup_runs=1,
            run_prefix_reuse=True, nvml_reader=_AbsentNvmlReader(), allow_nvidia_smi=False,
            sample_interval_s=0.05,
        )
        D.validate_report_schema(report)
        self.assertTrue(report["benchmark"]["simulated_engine"])
        self.assertEqual(report["benchmark"]["depths"][0]["status"], "ok")
        md = D.render_markdown(report)
        self.assertIn("SIMULATED / MOCK ENGINE", md)

    def test_nvml_probe_captures_driver_cuda_and_pcie_limits(self):
        class FakeNvmlReader:
            quiet = True
            off = False
            skip = {"nvmlDeviceGetPowerUsage"}

            def call(self, req):
                if req.get("op") == "probe":
                    return {
                        "ok": True,
                        "driver_version": "576.28",
                        "cuda_driver_version": "12.8",
                        "gpus": [{
                            "index": 0,
                            "ok": True,
                            "name": "NVIDIA GeForce RTX 5060 Ti",
                            "pci": "0000:01:00",
                            "values": {
                                "util": 0,
                                "mem_used": 1024 * (1 << 20),
                                "mem_total": 16303 * (1 << 20),
                                "temp": 38,
                                "power": None,
                                "power_limit": 180.0,
                                "pcie_gen": 1,
                                "pcie_gen_max": 5,
                                "pcie_width": 8,
                                "pcie_width_max": 16,
                                "pcie_rx_mb": 0.0,
                                "pcie_tx_mb": 0.0,
                            },
                        }],
                    }
                return None

            def _stop(self):
                return None

        hw = D.probe_hardware(nvml_reader=FakeNvmlReader(), allow_nvidia_smi=False)
        self.assertEqual(hw["drivers"]["nvidia_driver_version"], "576.28")
        self.assertEqual(hw["drivers"]["cuda_driver_version"], "12.8")
        self.assertEqual(hw["drivers"]["nvml_skipped_calls"], ["nvmlDeviceGetPowerUsage"])
        gpu = hw["gpus"][0]
        # Real zeros (util=0, pcie_rx=0.0) preserved distinct from unavailable (power=None).
        self.assertEqual(gpu["util_pct"], 0.0)
        self.assertEqual(gpu["pcie_rx_mb_s"], 0.0)
        self.assertIsNone(gpu["power_w"])
        self.assertEqual(gpu["pcie_width_current"], 8)
        self.assertEqual(gpu["pcie_width_max"], 16)
        self.assertTrue(any("x8 (card max x16)" in w for w in hw["pcie_warnings"]))

    def test_nvidia_smi_probe_reports_compute_cap_as_arch(self):
        # SM 8.9 (L4) vs 8.6 (RTX 3090) is not derivable from the GPU name or
        # VRAM alone; a malformed cap must stay N/A, never be guessed.
        out = ("0, NVIDIA L4, 580.82.07, 23034, 100, 22934, 0, 40, 30, 72, "
               "4, 4, 16, 16, 8.9\n"
               "1, NVIDIA GeForce RTX 3090, 580.82.07, 24576, 100, 24476, 0, 40, "
               "30, 350, 4, 4, 16, 16, [N/A]\n")
        fake = subprocess.CompletedProcess([], 0, stdout=out, stderr="")
        with mock.patch.object(D.subprocess, "run", return_value=fake) as run_mock:
            driver, gpus = D._nvidia_smi_probe()
        self.assertIn("compute_cap", run_mock.call_args[0][0][1])
        self.assertEqual(driver, "580.82.07")
        self.assertEqual([g["arch"] for g in gpus], ["8.9", None])

    def test_nvidia_smi_probe_retries_without_an_unsupported_compute_cap(self):
        rejected = subprocess.CompletedProcess([], 2, stdout="", stderr="Field 'compute_cap' is not a valid field to query.")
        legacy = subprocess.CompletedProcess([], 0, stdout=(
            "0, NVIDIA L4, 580.82.07, 23034, 100, 22934, 0, 40, 30, 72, 4, 4, 16, 16\n"), stderr="")
        with mock.patch.object(D.subprocess, "run", side_effect=[rejected, legacy]) as run_mock:
            driver, gpus = D._nvidia_smi_probe()
        self.assertEqual(run_mock.call_count, 2)
        first, second = [call.args[0][1] for call in run_mock.call_args_list]
        self.assertEqual(first, second + ",compute_cap")
        self.assertEqual(driver, "580.82.07")
        self.assertEqual([(g["name"], g["arch"], g["vram_total_mib"]) for g in gpus],
                         [("NVIDIA L4", None, 23034)])

    def test_nvidia_smi_probe_keeps_normal_failure_when_both_queries_fail(self):
        fail = subprocess.CompletedProcess([], 1, stdout="", stderr="Driver unavailable")
        with mock.patch.object(D.subprocess, "run", return_value=fail) as run_mock:
            self.assertEqual(D._nvidia_smi_probe(), (None, []))
        self.assertEqual(run_mock.call_count, 2)

    def test_nvidia_smi_probe_handles_quoted_gpu_name_with_comma(self):
        out = ('0, "NVIDIA A100, PCIe", 580.82.07, 40960, 100, 40860, 0, 40, '
               '30, 250, 4, 4, 16, 16, 8.0\n')
        fake = subprocess.CompletedProcess([], 0, stdout=out, stderr="")
        with mock.patch.object(D.subprocess, "run", return_value=fake):
            driver, gpus = D._nvidia_smi_probe()
        self.assertEqual(driver, "580.82.07")
        self.assertEqual([(g["name"], g["arch"], g["vram_total_mib"]) for g in gpus],
                         [("NVIDIA A100, PCIe", "8.0", 40960)])

    def test_probe_hardware_uses_nvml_arch_and_falls_back_to_nvidia_smi_by_index(self):
        class FakeNvmlReader:
            quiet = True
            off = False
            skip = set()

            def __init__(self, arch):
                self._arch = arch

            def call(self, req):
                if req.get("op") == "probe":
                    return {
                        "ok": True,
                        "driver_version": "580.82.07",
                        "cuda_driver_version": "13.0",
                        "gpus": [{
                            "index": 0,
                            "ok": True,
                            "name": "NVIDIA L4",
                            "pci": "0000:00:04",
                            "arch": self._arch,
                            "values": {"util": 0, "mem_used": 100 << 20, "mem_total": 23034 << 20},
                        }],
                    }
                return None

            def _stop(self):
                return None

        with mock.patch.object(D, "_nvidia_smi_probe") as smi_mock:
            hw = D.probe_hardware(nvml_reader=FakeNvmlReader("8.9"), allow_nvidia_smi=True)
        smi_mock.assert_not_called()
        self.assertEqual(hw["gpus"][0]["arch"], "8.9")

        smi_gpus = [{"index": 0, "arch": "8.9"}]
        with mock.patch.object(D, "_nvidia_smi_probe", return_value=("580.82.07", smi_gpus)) as smi_mock:
            hw_fallback = D.probe_hardware(nvml_reader=FakeNvmlReader(None), allow_nvidia_smi=True)
        smi_mock.assert_called_once()
        self.assertEqual(hw_fallback["gpus"][0]["arch"], "8.9")
        report = D.run_doctor(no_bench=True, nvml_reader=FakeNvmlReader("8.9"), allow_nvidia_smi=False)
        D.validate_report_schema(report)
        md = D.render_markdown(report)
        self.assertIn("| GPU | Vendor | Arch |", md)
        self.assertIn("| #0 NVIDIA L4 | nvidia | 8.9 |", md)

    def test_schema_validator_rejects_extra_keys(self):
        report = D.run_doctor(no_bench=True, nvml_reader=_AbsentNvmlReader(), allow_nvidia_smi=False)
        D.validate_report_schema(report)
        bad = dict(report, unexpected_secret_dump="oops")
        with self.assertRaises(ValueError):
            D.validate_report_schema(bad)

    def test_managed_config_mode_runs_and_captures_engine_log(self):
        fixture_engine = """#!/usr/bin/env python3
import sys
print("tintero: Qwen4 KV cache: q8_0 (0.12 GiB mapped for 512/1024 ctx, elastic=vmm)", file=sys.stderr, flush=True)
print("tintero: Qwen4 expert cache: 100 of 200 experts, 1.50 GiB (2 size buckets, overlap=copy_stream)", file=sys.stderr, flush=True)
print("INFO engine=qwen4-native engine_kind=qwen4 model=Qwen4 gpus=1 cache_slots=1 active_slots=1 slot_park_mib=0 image_input=off dflash=0 mtp=1 ablate=0 ablate_per_request=0 live_lora=0 ctx=1024 system_prefix=0 suffix_limit=7", flush=True)
print("READY 1024 stop", flush=True)
last_ids = []
for line in sys.stdin:
    line = line.strip()
    if line == "QUIT":
        print("qwen4 expert cache: 400 hits, 100 misses (80.0% hit), 180 decode hits, 20 decode misses (90.0% decode hit, 0 bypass)", file=sys.stderr, flush=True)
        break
    if line.startswith("GEN "):
        parts = line.split()
        limit = int(parts[1])
        ids = [int(x) for x in parts[-1].split(",")]
        reused = 0
        for a, b in zip(last_ids, ids):
            if a == b:
                reused += 1
            else:
                break
        last_ids = ids
        for i in range(min(limit, 8)):
            print(f"T {65 + (i % 26)}", flush=True)
        n = min(limit, 8)
        print(f"DONE {n} {len(ids)} 12.500 80.000 length 4 6 {reused}", flush=True)
"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = root / "qwen4-fixture.gguf"
            write_synthetic_qwen4_gguf(model, ctx=1024)
            exe = root / "fake-tintero.py"
            exe.write_text(fixture_engine, encoding="utf-8")
            exe.chmod(0o755)
            cfg = root / "preset.json"
            cfg.write_text(json.dumps({
                "backend": "cuda",
                "exe": str(exe),
                "args": ["--model", str(model), "--max-context", "1024"],
                "tokenizer_from_model": True,
                "model_name": "qwen4",
                "env": {"TINTERO_QWEN4_KV_Q8": "1", "TINTERO_QWEN4_PREFIX": "1"},
            }), encoding="utf-8")

            report = D.run_doctor(
                config_path=cfg,
                depths=[256, 2048],
                gen_tokens=8,
                repeats=1,
                warmup_runs=1,
                run_prefix_reuse=True,
                nvml_reader=_AbsentNvmlReader(),
                allow_nvidia_smi=False,
                sample_interval_s=0.05,
                startup_timeout=30.0,
            )
            D.validate_report_schema(report)
            self.assertEqual(report["mode"], "managed")
            self.assertEqual(report["engine_config"]["kv_cache_mode"], "q8_0")
            self.assertTrue(report["engine_config"]["kv_elastic_vmm"])
            self.assertTrue(report["engine_diagnostics"]["available"])
            self.assertEqual(report["engine_diagnostics"]["expert_cache_gpu_experts"], 100)
            self.assertEqual(report["engine_diagnostics"]["expert_cache_summary"]["decode_hit_rate"], 0.9)
            by_d = {d["nominal_depth"]: d for d in report["benchmark"]["depths"]}
            self.assertEqual(by_d[256]["status"], "ok")
            self.assertGreater(by_d[256]["reuse_runs"][0]["reused_tokens"], 0)
            self.assertEqual(by_d[2048]["status"], "skipped")
            self.assertEqual(by_d[2048]["skip_reason"], "depth_exceeds_max_context")

    def test_cleanup_temp_dir_retries_and_never_raises_on_file_lock(self):
        class FlakyTempDir:
            def __init__(self, fail_times):
                self.fail_times = fail_times
                self.calls = 0

            def cleanup(self):
                self.calls += 1
                if self.calls <= self.fail_times:
                    raise PermissionError(32, "The process cannot access the file because it is being used by another process")

        logs = []
        flaky = FlakyTempDir(fail_times=2)
        D._cleanup_temp_dir(flaky, log=logs.append, retries=3, delay_s=0.0)
        self.assertEqual(flaky.calls, 3)
        self.assertEqual(logs, [])

        locked = FlakyTempDir(fail_times=10)
        D._cleanup_temp_dir(locked, log=logs.append, retries=3, delay_s=0.0)
        self.assertEqual(locked.calls, 3)
        self.assertEqual(len(logs), 1)
        self.assertIn("continuing to save report", logs[0])

    def test_stop_managed_server_closes_parent_pipe_before_signaling(self):
        events = []

        class FakeStdin:
            def close(self):
                events.append("stdin.close")

        class FakeProc:
            def __init__(self, *, exit_on_pipe_close=True):
                self.stdin = FakeStdin()
                self.exit_on_pipe_close = exit_on_pipe_close
                self.alive = True

            def poll(self):
                return None if self.alive else 0

            def wait(self, timeout=None):
                events.append(f"wait:{timeout}")
                if self.exit_on_pipe_close and "stdin.close" in events:
                    self.alive = False
                    return 0
                if not self.alive:
                    return 0
                raise subprocess.TimeoutExpired(cmd="fake", timeout=timeout)

            def send_signal(self, sig):
                events.append(f"signal:{sig}")

            def terminate(self):
                events.append("terminate")
                self.alive = False

            def kill(self):
                events.append("kill")
                self.alive = False

        D._stop_managed_server(FakeProc(exit_on_pipe_close=True))
        self.assertEqual(events, ["stdin.close", "wait:30"])

        events.clear()
        D._stop_managed_server(FakeProc(exit_on_pipe_close=False))
        self.assertEqual(events[0], "stdin.close")
        self.assertIn("terminate", events)
        self.assertNotIn("kill", events)


class DoctorCliAndPackagingTests(unittest.TestCase):
    def test_cli_launchers_preserve_server_help_and_dispatch_doctor(self):
        srv = subprocess.run([sys.executable, str(ROOT / "tintero.py"), "--help"],
                             capture_output=True, text=True, timeout=15)
        self.assertEqual(srv.returncode, 0)
        self.assertRegex(srv.stdout, r"(?m)^usage: tintero\.py")

        maya = subprocess.run([sys.executable, str(ROOT / "maya.py"), "--help"],
                              capture_output=True, text=True, timeout=15)
        self.assertEqual(maya.returncode, 0)
        self.assertRegex(maya.stdout, r"(?m)^usage: tintero\.py")

        doc = subprocess.run([sys.executable, str(ROOT / "tintero.py"), "doctor", "--help"],
                             capture_output=True, text=True, timeout=15)
        self.assertEqual(doc.returncode, 0)
        self.assertRegex(doc.stdout, r"(?m)^usage: tintero\.py doctor")

        with tempfile.TemporaryDirectory() as tmp:
            out_stem = Path(tmp) / "probe"
            run = subprocess.run(
                [sys.executable, str(ROOT / "tintero.py"), "doctor", "--no-bench",
                 "--config", str(ROOT / "docs/qwen4/native-iq3-xxs.json"),
                 "--out", str(out_stem), "--quiet"],
                capture_output=True, text=True, timeout=30,
            )
            self.assertEqual(run.returncode, 0, run.stderr)
            j_path = out_stem.with_suffix(".json")
            m_path = out_stem.with_suffix(".md")
            self.assertTrue(j_path.is_file())
            self.assertTrue(m_path.is_file())
            data = json.loads(j_path.read_text(encoding="utf-8"))
            D.validate_report_schema(data)
            self.assertEqual(data["engine_config"]["preset_name"], "native-iq3-xxs.json")
            self.assertEqual(data["engine_config"]["max_context"], 131072)
            self.assertEqual(data["engine_config"]["kv_cache_mode"], "q8_0")

    def test_release_workflows_and_dockerfiles_include_doctor(self):
        win_wf = (ROOT / ".github/workflows/windows-package.yml").read_text(encoding="utf-8")
        self.assertIn("docs/DOCTOR.md", win_wf)
        self.assertIn("tools/spec_metrics.py", win_wf)
        self.assertIn("START-TINTERO.bat doctor --help", win_wf)
        self.assertIn("serve `", win_wf)

        metal_wf = (ROOT / ".github/workflows/metal-package.yml").read_text(encoding="utf-8")
        self.assertIn("docs/DOCTOR.md", metal_wf)
        self.assertIn("./tintero.sh doctor --help", metal_wf)

        for df in ("docker/Dockerfile.cuda", "docker/Dockerfile.hip"):
            text = (ROOT / df).read_text(encoding="utf-8")
            self.assertIn("COPY serve/ /serve/", text)
            self.assertIn("docs/DOCTOR.md", text)

        entrypoint = (ROOT / "docker/entrypoint.sh").read_text(encoding="utf-8")
        self.assertIn('if [ "${1:-}" = "doctor" ]; then', entrypoint)

    def test_shell_launchers_and_entrypoint_dispatch_doctor(self):
        env = {**os.environ, "PATH": str(Path(sys.executable).parent) + os.pathsep + os.environ.get("PATH", "")}
        for script in (ROOT / "tintero.sh", ROOT / "docker/entrypoint.sh"):
            res = subprocess.run([str(script), "doctor", "--help"],
                                 cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=15)
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertRegex(res.stdout, r"(?m)^usage: tintero\.py doctor")

    def test_nvml_child_probe_exposes_driver_cuda_and_max_pcie_width(self):
        script = (
            f"import sys; sys.path.insert(0, {str(ROOT)!r})\n"
            "from serve import telemetry as T\n"
            "class Fake:\n"
            "    def nvmlInit_v2(self): return 0\n"
            "    def nvmlSystemGetDriverVersion(self, buf, n): buf.value = b'576.28'; return 0\n"
            "    def nvmlSystemGetCudaDriverVersion_v2(self, v): v._obj.value = 12080; return 0\n"
            "    def nvmlDeviceGetCount_v2(self, n): n._obj.value = 1; return 0\n"
            "    def nvmlDeviceGetHandleByIndex_v2(self, i, h): h._obj.value = 100; return 0\n"
            "    def nvmlDeviceGetName(self, d, buf, n): buf.value = b'Fake RTX 5060 Ti'; return 0\n"
            "    def nvmlDeviceGetCudaComputeCapability(self, d, maj, mn): maj._obj.value = 12; mn._obj.value = 0; return 0\n"
            "    def nvmlDeviceGetCurrPcieLinkGeneration(self, d, v): v._obj.value = 4; return 0\n"
            "    def nvmlDeviceGetMaxPcieLinkGeneration(self, d, v): v._obj.value = 5; return 0\n"
            "    def nvmlDeviceGetCurrPcieLinkWidth(self, d, v): v._obj.value = 8; return 0\n"
            "    def nvmlDeviceGetMaxPcieLinkWidth(self, d, v): v._obj.value = 8; return 0\n"
            "T._child_main([], lib=Fake())\n"
        )
        r = T._Reader([sys.executable, "-I", "-u", "-c", script], quiet=True)
        self.addCleanup(r._stop)
        rep = r.call({"op": "probe"})
        self.assertIsNotNone(rep)
        self.assertEqual(rep["driver_version"], "576.28")
        self.assertEqual(rep["cuda_driver_version"], "12.8")
        self.assertEqual(rep["gpus"][0]["values"]["pcie_width_max"], 8)
        self.assertEqual(rep["gpus"][0]["values"]["pcie_gen_max"], 5)
        self.assertEqual(rep["gpus"][0]["arch"], "12.0")

    def test_phase_telemetry_sampler_records_per_gpu_metrics_on_multi_gpu_host(self):
        class FakeNvmlReader:
            off = False

            def __init__(self):
                self.calls = []

            def call(self, req):
                self.calls.append(req)
                return {
                    "ok": True,
                    "gpus": [
                        {
                            "util": 22.0,
                            "mem_used": 7600 * (1 << 20),
                            "pcie_rx_mb": 740.0,
                            "pcie_tx_mb": 180.0,
                            "pcie_gen": 3,
                            "pcie_width": 8,
                            "power": 110.0,
                            "temp": 60.0,
                        },
                        {
                            "util": 96.0,
                            "mem_used": 7550 * (1 << 20),
                            "pcie_rx_mb": 190.0,
                            "pcie_tx_mb": 750.0,
                            "pcie_gen": 3,
                            "pcie_width": 8,
                            "power": 165.0,
                            "temp": 71.0,
                        },
                    ],
                }

        reader = FakeNvmlReader()
        sampler = D.PhaseTelemetrySampler(nvml_reader=reader, gpu_index=0, gpu_indices=[0, 1])
        s1 = sampler._read_once()
        s2 = sampler._read_once()
        self.assertEqual(reader.calls[0], {"op": "read", "idx": [0, 1]})
        self.assertEqual(s1["gpu_util"], 22.0)
        self.assertIn("gpus", s1)
        self.assertEqual(set(s1["gpus"].keys()), {0, 1})

        win = D.PhaseTelemetrySampler.summarize_window([s1, s2])
        self.assertEqual(win["gpu_util_pct_mean"], 22.0)
        self.assertIn("per_gpu", win)
        self.assertEqual([g["index"] for g in win["per_gpu"]], [0, 1])
        self.assertEqual(win["per_gpu"][0]["gpu_util_pct_mean"], 22.0)
        self.assertEqual(win["per_gpu"][1]["gpu_util_pct_mean"], 96.0)
        self.assertEqual(win["per_gpu"][1]["vram_used_mib_max"], 7550.0)
        self.assertEqual(win["per_gpu"][1]["pcie_tx_mb_s_mean"], 750.0)

        # Single-GPU runs omit per_gpu to preserve compact v1 output.
        single_sampler = D.PhaseTelemetrySampler(nvml_reader=reader, gpu_index=0)
        single_win = D.PhaseTelemetrySampler.summarize_window([single_sampler._read_once()])
        self.assertNotIn("per_gpu", single_win)

        # Depth aggregation and markdown rendering include per-GPU rows and pass schema validation.
        res = D._extract_request_result(
            "prefill_cold", 1, 8192,
            {"wall_s": 5.0, "ttft_ms": 2000.0, "usage": {"prompt_tokens": 8192, "completion_tokens": 128},
             "timings": {"prompt_ms": 2000.0, "decode_ms": 2500.0, "prompt_per_second": 4096.0, "predicted_per_second": 51.2},
             "finish_reason": "length", "stream_error": False},
            None, win, win, win,
        )
        agg = D._aggregate_depth([res], [])
        self.assertIn("per_gpu", agg)
        self.assertEqual([g["index"] for g in agg["per_gpu"]], [0, 1])
        self.assertEqual(agg["per_gpu"][1]["prefill_gpu_util_pct_mean"], 96.0)
        self.assertEqual(agg["per_gpu"][1]["peak_vram_used_mib"], 7550.0)

        report = {
            "schema_version": D.SCHEMA_VERSION,
            "tool": "tintero-doctor",
            "generated_at_utc": "2026-12-21T00:00:00Z",
            "mode": "attach",
            "environment": {"os_system": "Linux", "os_release": "6.8", "os_version": "6.8", "architecture": "x86_64", "python_version": "3.12"},
            "hardware": {
                "cpu": {"name": "Test CPU", "physical_cores": 8, "logical_threads": 16},
                "memory": {"ram_total_gib": 32.0, "ram_used_gib": 12.0, "ram_available_gib": 20.0, "pagefile_or_swap_total_gib": 0.0, "pagefile_or_swap_used_gib": 0.0, "psutil_available": False},
                "drivers": {"nvidia_driver_version": "580.0", "cuda_driver_version": "13.0", "amdgpu_driver_version": None, "probe_source": "nvml", "nvml_skipped_calls": []},
                "gpus": [],
                "gpu_count": 2,
                "pcie_warnings": [],
            },
            "build": {"tintero_version": "0.4.1", "package_type": "git_checkout", "git_commit": "abc123", "git_dirty": False,
                      "engine_binary_present": True, "engine_binary_name": "tintero", "engine_binary_size_bytes": 100,
                      "engine_binary_sha256_prefix": "deadbeef", "build_json_version": None, "bundled_cuda_dlls": [],
                      "server_engine_version": "qwen4-native", "server_build_info": "Tintero"},
            "gguf": {"available": False, "unavailable_reason": "none"},
            "engine_config": {"server_target": "loopback_http", "api_key_configured": False, "sources": []},
            "benchmark": {
                "enabled": True, "skipped_reason": None, "simulated_engine": False,
                "corpus_id": D.CORPUS_ID, "corpus_seed": D.CORPUS_SEED, "sizing_method": "calibrated_chars",
                "calibrated_chars_per_token": 4.0, "calibrated_template_overhead": 20,
                "requested_depths": [8192], "gen_tokens": 128, "repeats": 1, "warmup_runs_requested": 0,
                "prefix_reuse_enabled": False, "temperature": 0.0, "reasoning_effort_sent": "server-default",
                "max_context": 32768, "warmup": [],
                "depths": [{
                    "nominal_depth": 8192, "status": "ok", "skip_reason": None,
                    "target_cold_prompt_tokens": 8192, "target_reuse_prompt_tokens": None,
                    "output_reserve_tokens": 128, "clamped_for_output_reserve": False,
                    "cold_runs": [res], "reuse_runs": [], "summary": agg,
                }],
                "decode_summary": [],
            },
            "engine_diagnostics": {"source": "none", "available": False, "unavailable_reason": "none"},
            "availability": {},
            "comparability_notes": [],
        }
        D.validate_report_schema(report)
        md = D.render_markdown(report)
        self.assertIn("### Per-GPU Telemetry by Depth", md)
        self.assertIn("| 8K | #0 | 22% / 22% |", md)
        self.assertIn("| 8K | #1 | 96% / 96% |", md)

    def test_wmma_probe_binary_parsing_and_doctor_no_bench(self):
        parsed = D.parse_wmma_probe_line(
            "WMMA_PROBE status=pass backend=hip arch=gfx1201 f16=6/6 iu8=6/6 elapsed_ms=0.184"
        )
        self.assertIsNotNone(parsed)
        self.assertEqual(parsed["status"], "pass")
        self.assertEqual(parsed["arch"], "gfx1201")
        self.assertEqual(parsed["f16_passed"], 6)
        self.assertEqual(parsed["iu8_passed"], 6)

        with tempfile.TemporaryDirectory() as tmp:
            fake_bin = Path(tmp) / "tintero"
            fake_bin.write_text(
                "#!/bin/sh\n"
                "if [ \"$1\" = \"--wmma-probe\" ]; then\n"
                "  echo 'WMMA_PROBE status=pass backend=hip arch=gfx1201 f16=6/6 iu8=6/6 elapsed_ms=0.210'\n"
                "  exit 0\n"
                "fi\n"
                "exit 1\n",
                encoding="utf-8",
            )
            fake_bin.chmod(0o755)
            probe = D.probe_wmma(fake_bin)
            self.assertEqual(probe["status"], "pass")
            self.assertEqual(probe["arch"], "gfx1201")

            legacy_bin = Path(tmp) / "tintero-old"
            legacy_bin.write_text("#!/bin/sh\necho 'tintero: unknown argument --wmma-probe' >&2\nexit 1\n",
                                  encoding="utf-8")
            legacy_bin.chmod(0o755)
            old_probe = D.probe_wmma(legacy_bin)
            self.assertEqual(old_probe["status"], "unavailable")
            self.assertEqual(old_probe["reason"], "unsupported_by_binary")

            # Verify --no-bench doctor report includes build.wmma_probe and passes schema validation.
            cfg = Path(tmp) / "preset.json"
            cfg.write_text(json.dumps({"exe": str(fake_bin), "backend": "hip", "args": []}), encoding="utf-8")
            report = D.run_doctor(config_path=cfg, no_bench=True, allow_nvidia_smi=False)
            D.validate_report_schema(report)
            self.assertEqual(report["build"]["wmma_probe"]["status"], "pass")
            self.assertEqual(report["build"]["wmma_probe"]["arch"], "gfx1201")
            md = D.render_markdown(report)
            self.assertIn("WMMA probe: `pass` (`gfx1201`, f16 `6/6`, iu8 `6/6`", md)

    def test_parse_engine_log_captures_wmma_probe_lines(self):
        diag_pass = D.parse_engine_log([
            "tintero: RDNA 4 WMMA probe PASS (gfx1201, f16=6/6, iu8=6/6, 0.24 ms)",
        ])
        self.assertTrue(diag_pass["available"])
        self.assertEqual(diag_pass["wmma_probe"]["status"], "pass")
        self.assertEqual(diag_pass["wmma_probe"]["f16_passed"], 6)
        self.assertEqual(diag_pass["wmma_probe"]["iu8_passed"], 6)

        diag_fail = D.parse_engine_log([
            "tintero: RDNA 4 WMMA probe FAIL (gfx1201, reason=layout_mismatch)",
            "  f16 basis[2] A[1][0]*B[0][0]: expected (lane=0,comp=1)=1, observed (lane=16,comp=0)=1",
        ])
        self.assertTrue(diag_fail["available"])
        self.assertEqual(diag_fail["wmma_probe"]["status"], "fail")
        self.assertEqual(diag_fail["wmma_probe"]["reason"], "layout_mismatch")
        self.assertNotIn("basis[2]", json.dumps(diag_fail))


class DoctorDriftDispersionAndCodingTests(unittest.TestCase):
    def test_compute_drift_check_threshold_and_direction(self):
        base = {"cold_prefill_tok_s_median": 1000.0, "cold_decode_tok_s_median": 100.0}
        # Exact 0% drift
        dc_zero = D.compute_drift_check(1024, base, {"status": "ok", "prefill_tok_s": 1000.0, "decode_tok_s": 100.0})
        self.assertEqual(dc_zero["status"], "ok")
        self.assertEqual(dc_zero["drift_pct"], 0.0)
        self.assertEqual(dc_zero["decode_drift_pct"], 0.0)
        self.assertEqual(dc_zero["prefill_drift_pct"], 0.0)
        self.assertFalse(dc_zero["warning"])
        self.assertIsNone(dc_zero["warning_message"])

        # Exact 10.0% boundary must NOT warn (warning triggers strictly above 10%)
        dc_edge = D.compute_drift_check(1024, base, {"status": "ok", "prefill_tok_s": 950.0, "decode_tok_s": 90.0})
        self.assertEqual(dc_edge["decode_drift_pct"], -10.0)
        self.assertEqual(dc_edge["drift_pct"], 10.0)
        self.assertFalse(dc_edge["warning"])

        # Slowdown exceeding 10% (-11%) warns
        dc_slow = D.compute_drift_check(1024, base, {"status": "ok", "prefill_tok_s": 990.0, "decode_tok_s": 89.0})
        self.assertEqual(dc_slow["decode_drift_pct"], -11.0)
        self.assertEqual(dc_slow["drift_pct"], 11.0)
        self.assertTrue(dc_slow["warning"])
        self.assertIn("thermal throttling or external contention", dc_slow["warning_message"])

        # Speedup exceeding 10% (+15%) also warns (variation > 10%)
        dc_fast = D.compute_drift_check(1024, base, {"status": "ok", "prefill_tok_s": 1000.0, "decode_tok_s": 115.0})
        self.assertEqual(dc_fast["decode_drift_pct"], 15.0)
        self.assertEqual(dc_fast["drift_pct"], 15.0)
        self.assertTrue(dc_fast["warning"])

        # Prefill-only drift > 10% triggers warning even when decode is steady
        dc_pp = D.compute_drift_check(1024, base, {"status": "ok", "prefill_tok_s": 850.0, "decode_tok_s": 99.0})
        self.assertEqual(dc_pp["prefill_drift_pct"], -15.0)
        self.assertEqual(dc_pp["drift_pct"], 15.0)
        self.assertTrue(dc_pp["warning"])
        self.assertIn("prefill -15.0%", dc_pp["warning_message"])

        # Error run yields error status without crashing or fabricating drift_pct
        dc_err = D.compute_drift_check(1024, base, D._error_request_result("drift_check", 1, 1024, "engine_error"))
        self.assertEqual(dc_err["status"], "error")
        self.assertIsNone(dc_err["drift_pct"])
        self.assertFalse(dc_err["warning"])

    def test_check_dispersion_same_mode_threshold(self):
        def _depth(nominal, cold_vals, reuse_vals=()):
            return {
                "nominal_depth": nominal,
                "status": "ok",
                "cold_runs": [
                    {"status": "ok", "prefill_tok_s": pp, "decode_tok_s": tg}
                    for pp, tg in cold_vals
                ],
                "reuse_runs": [
                    {"status": "ok", "decode_tok_s": tg}
                    for tg in reuse_vals
                ],
            }

        # Single run per mode -> no dispersion alert
        self.assertEqual(D.check_dispersion([_depth(1024, [(1000.0, 80.0)], [90.0])]), [])

        # Exact 60% boundary (including IEEE-754 sensitive 1.74/2.9 == 0.6) -> no alert
        self.assertEqual(
            D.check_dispersion([_depth(1024, [(1000.0, 100.0), (600.0, 60.0)], [2.9, 1.74])]),
            [],
        )

        # Different depths or cold vs reuse modes must NOT be mixed
        self.assertEqual(
            D.check_dispersion([
                _depth(1024, [(1200.0, 100.0)], [40.0]),
                _depth(32768, [(400.0, 35.0)], [35.0]),
            ]),
            [],
        )

        # Below 60% within the same depth & phase -> alerts emitted per affected metric
        alerts = D.check_dispersion([
            _depth(8192, [(1000.0, 100.0), (550.0, 59.9)], [90.0, 50.0]),
        ])
        self.assertEqual(len(alerts), 3)
        by_key = {(a["phase"], a["metric"]): a for a in alerts}
        self.assertIn(("prefill_cold", "prefill_tok_s"), by_key)
        self.assertIn(("prefill_cold", "decode_tok_s"), by_key)
        self.assertIn(("prefix_reuse", "decode_tok_s"), by_key)
        a_tg = by_key[("prefill_cold", "decode_tok_s")]
        self.assertEqual(a_tg["nominal_depth"], 8192)
        self.assertAlmostEqual(a_tg["min_to_max_ratio"], 0.599, places=4)
        self.assertIn("PLE or tier-3", a_tg["message"])
        self.assertIn("CPU/GPU contention", a_tg["message"])

    def test_end_to_end_drift_recheck_repeats_first_measured_depth_and_warns(self):
        def _decode_override(content: str, reused: int):
            if "tag=drift-d1024" in content:
                return 65.0  # -21.21% drop vs 82.5 baseline
            return None

        state = _FakeTinteroState(max_context=4096, decode_tok_s_override=_decode_override)
        httpd, url = start_fake_server(state)
        self.addCleanup(httpd.shutdown)
        self.addCleanup(httpd.server_close)

        with mock.patch.object(T, "amd_card", return_value=_AbsentAmdCard()):
            report = D.run_doctor(
                url=url, depths=[1024, 2048], gen_tokens=32, repeats=1, warmup_runs=1,
                run_prefix_reuse=False, nvml_reader=_AbsentNvmlReader(), allow_nvidia_smi=False,
                sample_interval_s=0.05,
            )
        D.validate_report_schema(report)
        dc = report["benchmark"]["drift_check"]
        self.assertEqual(dc["nominal_depth"], 1024)
        self.assertEqual(dc["status"], "ok")
        self.assertAlmostEqual(dc["baseline_decode_tok_s"], 82.5, places=1)
        self.assertAlmostEqual(dc["recheck_decode_tok_s"], 65.0, places=1)
        self.assertAlmostEqual(dc["decode_drift_pct"], -21.21, places=1)
        self.assertAlmostEqual(dc["drift_pct"], 21.21, places=1)
        self.assertTrue(dc["warning"])
        self.assertEqual(dc["run"]["phase"], "drift_check")
        self.assertEqual(dc["run"]["reused_tokens"], 0)
        self.assertTrue(any("Drift check at 1K varied by" in n for n in report["comparability_notes"]))

        md = D.render_markdown(report)
        self.assertIn("### Reliability Checks (Drift & Dispersion)", md)
        self.assertIn("End-of-sweep drift (1K cold re-check): **WARNING**", md)

        # Schema validator rejects disallowed keys in drift_check
        bad_dc = json.loads(json.dumps(report))
        bad_dc["benchmark"]["drift_check"]["raw_prompt"] = "leak"
        with self.assertRaisesRegex(ValueError, "drift_check"):
            D.validate_report_schema(bad_dc)

    def test_end_to_end_dispersion_alert_on_repeated_requests(self):
        def _decode_override(content: str, reused: int):
            if "tag=cold-d1024-r2" in content:
                return 40.0  # 40.0 / 82.5 = 48.5% < 60%
            return None

        state = _FakeTinteroState(max_context=4096, decode_tok_s_override=_decode_override)
        httpd, url = start_fake_server(state)
        self.addCleanup(httpd.shutdown)
        self.addCleanup(httpd.server_close)

        with mock.patch.object(T, "amd_card", return_value=_AbsentAmdCard()):
            report = D.run_doctor(
                url=url, depths=[1024], gen_tokens=32, repeats=2, warmup_runs=0,
                run_prefix_reuse=False, nvml_reader=_AbsentNvmlReader(), allow_nvidia_smi=False,
                sample_interval_s=0.05,
            )
        D.validate_report_schema(report)
        alerts = report["benchmark"]["dispersion_alerts"]
        self.assertEqual(len(alerts), 1)
        self.assertEqual(alerts[0]["nominal_depth"], 1024)
        self.assertEqual(alerts[0]["phase"], "prefill_cold")
        self.assertEqual(alerts[0]["metric"], "decode_tok_s")
        self.assertLess(alerts[0]["min_to_max_ratio"], 0.60)
        self.assertTrue(any("High dispersion at 1K" in n for n in report["comparability_notes"]))
        md = D.render_markdown(report)
        self.assertIn("**WARNING** (dispersion): High dispersion at 1K", md)

        # Schema validator rejects disallowed keys in dispersion_alerts
        bad_disp = json.loads(json.dumps(report))
        bad_disp["benchmark"]["dispersion_alerts"][0]["raw_log"] = "leak"
        with self.assertRaisesRegex(ValueError, "dispersion_alerts"):
            D.validate_report_schema(bad_disp)

    def test_coding_prompt_generator_deterministic_prefix_and_context_planning(self):
        g1 = D.DoctorPromptGenerator(seed=D.CODING_CORPUS_SEED, profile="coding")
        g2 = D.DoctorPromptGenerator(seed=D.CODING_CORPUS_SEED, profile="coding")
        p1 = g1.build_prompt(1024, tag="cold-d1024-r1", block_offset=100)
        p2 = g2.build_prompt(1024, tag="cold-d1024-r1", block_offset=100)
        self.assertEqual(p1, p2)
        self.assertIn("# File: src/", p1)
        self.assertIn("class ", p1)
        self.assertIn("def ", p1)

        edit1 = g1.build_prefix_followup(p1, suffix_tokens=64, tag="reuse-d1024-r1-e1", edit_turn=1)
        edit2 = g1.build_prefix_followup(edit1, suffix_tokens=64, tag="reuse-d1024-r1-e2", edit_turn=2)
        self.assertTrue(edit1.startswith(p1))
        self.assertTrue(edit2.startswith(edit1))
        self.assertGreater(len(edit2), len(edit1))

        # Exact tokenizer cap holds for coding profile
        with tempfile.TemporaryDirectory() as tmp:
            gguf_path = Path(tmp) / "tiny.gguf"
            write_synthetic_qwen4_gguf(gguf_path)
            tok, tmpl = S.gguf_frontend(gguf_path)
            g_exact = D.DoctorPromptGenerator(seed=D.CODING_CORPUS_SEED, tokenizer=tok, template=tmpl, profile="coding")
            p_exact = g_exact.build_prompt(512, tag="cold-code", max_tokens_cap=512)
            actual = len(tok.encode(tmpl.render([{"role": "user", "content": p_exact}]), parse_special=True))
            self.assertLessEqual(actual, 512)
            self.assertGreater(actual, 300)

        # plan_depths reserves room for all coding repeated-edit turns inside max_context
        plans = D.plan_depths([4096], max_context=4096, gen_tokens=128,
                              run_prefix_reuse=True, exact_tokenizer=True,
                              reuse_turns=D.CODING_EDIT_TURNS)
        self.assertEqual(plans[0]["status"], "planned")
        self.assertTrue(plans[0]["clamped_for_output_reserve"])
        self.assertLessEqual(
            plans[0]["target_cold_prompt_tokens"] + D.CODING_EDIT_TURNS * D.DEFAULT_PREFIX_SUFFIX_TOKENS + 128,
            4096,
        )

    def test_coding_mode_simulated_engine_and_privacy_allowlist(self):
        # 1. Real serve.server.Service + MockEngine (simulated engine)
        tok = S.ByteTokenizer()
        tmpl = ChatTemplate(ROOT / "serve" / "chat_template.jinja")
        engine = S.MockEngine(tok, ["--- a/src/mod.py\n+++ b/src/mod.py\n@@ -1 +1 @@\n+SECRET_CODING_REPLY_TOKEN\n"])
        svc = S.Service(engine, tok, tmpl, model_name="mock")
        svc.runtime_config = {
            "backend": "mock", "preset_name": None, "reasoning_effort": None,
            "thinking_budget": 0, "fit_max_tokens": False, "loop_guard": True, "env": {},
        }
        httpd_mock = S.serve(svc, host="127.0.0.1", port=0)
        self.addCleanup(httpd_mock.shutdown)
        self.addCleanup(httpd_mock.server_close)
        mock_url = f"http://127.0.0.1:{httpd_mock.server_port}"

        report_mock = D.run_doctor(
            url=mock_url, depths=[256, 512], gen_tokens=16, repeats=1, warmup_runs=1,
            run_prefix_reuse=True, coding=True, nvml_reader=_AbsentNvmlReader(), allow_nvidia_smi=False,
            sample_interval_s=0.05,
        )
        D.validate_report_schema(report_mock)
        self.assertTrue(report_mock["benchmark"]["simulated_engine"])
        self.assertEqual(report_mock["benchmark"]["workload_profile"], "coding")
        self.assertEqual(report_mock["benchmark"]["corpus_id"], D.CODING_CORPUS_ID)
        self.assertEqual(report_mock["benchmark"]["drift_check"]["nominal_depth"], 256)
        self.assertEqual(report_mock["benchmark"]["drift_check"]["status"], "ok")
        d0 = report_mock["benchmark"]["depths"][0]
        self.assertEqual(d0["status"], "ok")
        self.assertEqual(len(d0["reuse_runs"]), D.CODING_EDIT_TURNS)

        # 2. Fake server with prefix reuse + draft acceptance counters + privacy audit
        state = _FakeTinteroState(
            max_context=4096, drafts_mode="measured",
            secret_reply="SECRET_CODING_REPLY_TOKEN",
        )
        httpd, url = start_fake_server(state)
        self.addCleanup(httpd.shutdown)
        self.addCleanup(httpd.server_close)

        with mock.patch.object(T, "amd_card", return_value=_AbsentAmdCard()):
            report = D.run_doctor(
                url=url, depths=[1024], gen_tokens=32, repeats=1, warmup_runs=1,
                run_prefix_reuse=True, coding=True, nvml_reader=_AbsentNvmlReader(), allow_nvidia_smi=False,
                sample_interval_s=0.05,
            )
        D.validate_report_schema(report)
        md = D.render_markdown(report)
        depth = report["benchmark"]["depths"][0]
        self.assertEqual(depth["status"], "ok")
        self.assertEqual(len(depth["reuse_runs"]), D.CODING_EDIT_TURNS)
        # Edit pass 2 builds on edit pass 1, increasing prompt tokens and reusing prefix
        self.assertGreater(depth["reuse_runs"][0]["reused_tokens"], 0)
        self.assertGreater(depth["reuse_runs"][1]["reused_tokens"], depth["reuse_runs"][0]["reused_tokens"])
        self.assertAlmostEqual(depth["summary"]["draft_acceptance_rate"], 0.7, places=3)
        self.assertIn("`profile=coding`", md)

        # Strict privacy: no coding prompts, code snippets, edit instructions, or model replies in JSON/MD
        blob = json.dumps(report) + md
        for sentinel in (
            "SECRET_CODING_REPLY_TOKEN",
            "# File: src/",
            "Synthetic repository snapshot follows",
            "Apply the next incremental edit",
            "Edit Pass 1",
            "Edit Pass 2",
            "Edit constraint",
        ):
            self.assertNotIn(sentinel, blob, f"Coding sentinel {sentinel!r} leaked into report")

    def test_cli_coding_flag_parsed_and_preserves_default(self):
        ap = D.build_parser()
        self.assertFalse(ap.parse_args(["--no-bench"]).coding)
        self.assertTrue(ap.parse_args(["--no-bench", "--coding"]).coding)

        with tempfile.TemporaryDirectory() as tmp:
            out_stem = Path(tmp) / "coding-probe"
            res = subprocess.run(
                [sys.executable, str(ROOT / "tintero.py"), "doctor", "--no-bench", "--coding",
                 "--out", str(out_stem), "--quiet"],
                capture_output=True, text=True, timeout=30,
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            data = json.loads(out_stem.with_suffix(".json").read_text(encoding="utf-8"))
            D.validate_report_schema(data)
            self.assertEqual(data["benchmark"]["workload_profile"], "coding")
            self.assertEqual(data["benchmark"]["corpus_id"], D.CODING_CORPUS_ID)


class DoctorWddmSpillTests(unittest.TestCase):
    class _SequenceNvmlReader:
        """Fake NVML reader returning scripted VRAM readings across probe and live sampling."""

        quiet = True
        off = False
        skip: set[str] = set()

        def __init__(self, vram_total_mib: int, used_mib_seq: list[int], *, name: str = "NVIDIA GeForce RTX 4070"):
            self.vram_total_b = vram_total_mib * (1 << 20)
            self.used_seq = list(used_mib_seq)
            self.name = name
            self.idx = 0

        def _next_used_b(self) -> int:
            val = self.used_seq[min(self.idx, len(self.used_seq) - 1)]
            self.idx += 1
            return val * (1 << 20)

        def call(self, req):
            op = req.get("op")
            if op == "probe":
                return {
                    "ok": True,
                    "driver_version": "576.28",
                    "cuda_driver_version": "12.8",
                    "gpus": [{
                        "index": 0,
                        "ok": True,
                        "name": self.name,
                        "pci": "0000:01:00",
                        "arch": "8.9",
                        "values": {
                            "util": 5,
                            "mem_used": self.used_seq[0] * (1 << 20),
                            "mem_total": self.vram_total_b,
                            "temp": 45,
                            "power": 30.0,
                            "power_limit": 200.0,
                            "pcie_gen": 4,
                            "pcie_gen_max": 4,
                            "pcie_width": 16,
                            "pcie_width_max": 16,
                            "pcie_rx_mb": 100.0,
                            "pcie_tx_mb": 50.0,
                        },
                    }],
                }
            if op == "info":
                return {"ok": True, "gpus": [{"index": 0, "ok": True, "pci": "0000:01:00", "name": self.name}]}
            if op == "read":
                return {
                    "ok": True,
                    "gpus": [{
                        "util": 88,
                        "mem_used": self._next_used_b(),
                        "mem_total": self.vram_total_b,
                        "temp": 68,
                        "power": 180.0,
                        "pcie_gen": 4,
                        "pcie_width": 16,
                        "pcie_rx_mb": 4200.0,
                        "pcie_tx_mb": 200.0,
                    }],
                }
            return None

        def _stop(self):
            return None

    class _SequenceWinShared:
        """Fake Windows PDH shared-memory reader returning scripted MiB values."""

        def __init__(self, shared_mib_seq: list[int]):
            self.seq = list(shared_mib_seq)
            self.pos = 0
            self.luids = {0: "luid_0x00000000_0x0000dead"}

        def ok(self):
            return True

        def read_all(self):
            val = self.seq[min(self.pos, len(self.seq) - 1)]
            self.pos += 1
            return {0: val * (1 << 20)}

        def close(self):
            return None

    def test_healthy_pinned_host_memory_above_1gib_free_vram_has_no_false_positive(self):
        # 12 GB RTX 4070 with ~2.2 GiB VRAM free (> 1 GiB threshold) while CUDA HostExpertStore /
        # zero-copy pins 4 GiB -> 9 GiB of Windows shared GPU memory: must NOT trigger wddm_spill.
        state = _FakeTinteroState(max_context=4096)
        httpd, url = start_fake_server(state)
        self.addCleanup(httpd.shutdown)
        self.addCleanup(httpd.server_close)

        nvml = self._SequenceNvmlReader(12288, [9600, 9900, 10000, 10100, 10150])
        shared = self._SequenceWinShared([4096, 5200, 6800, 8400, 9216])

        with mock.patch.object(T, "amd_card", return_value=_AbsentAmdCard()):
            report = D.run_doctor(
                url=url,
                depths=[1024],
                gen_tokens=32,
                repeats=1,
                warmup_runs=0,
                run_prefix_reuse=False,
                nvml_reader=nvml,
                win_shared_reader=shared,
                allow_nvidia_smi=False,
                sample_interval_s=0.01,
            )
        D.validate_report_schema(report)
        md = D.render_markdown(report)

        self.assertEqual(report["hardware"]["gpus"][0]["shared_used_mib"], 4096.0)
        self.assertTrue(report["availability"]["wddm_shared_memory"]["available"])
        ws = report["benchmark"]["wddm_spill"]
        self.assertTrue(ws["available"])
        self.assertFalse(ws["detected"])
        self.assertEqual(ws["reason"], "vram_headroom_above_threshold")
        self.assertEqual(ws["affected_depths"], [])
        self.assertEqual(ws["warnings"], [])
        self.assertGreaterEqual(ws["min_vram_free_mib"], D.WDDM_SPILL_FREE_VRAM_MIB)
        self.assertGreaterEqual(ws["peak_shared_used_mib"], 5200.0)

        d1k = report["benchmark"]["depths"][0]
        self.assertFalse(d1k["summary"]["wddm_spill"])
        self.assertIsNotNone(d1k["summary"]["peak_shared_used_mib"])
        self.assertIsNotNone(d1k["cold_runs"][0]["telemetry_overall"]["shared_used_mib_max"])

        self.assertNotIn("wddm_spill", md)
        self.assertNotIn("luid_0x", json.dumps(report) + md)

    def test_wddm_spill_under_1gib_free_vram_with_sustained_shared_growth_triggers_warning(self):
        # 12 GB RTX 4070 with VRAM reserve forced to 0: free VRAM drops to ~380 MiB (< 1 GiB)
        # while Windows shared GPU memory climbs steadily from 512 MiB to 2100 MiB.
        state = _FakeTinteroState(max_context=4096)
        httpd, url = start_fake_server(state)
        self.addCleanup(httpd.shutdown)
        self.addCleanup(httpd.server_close)

        nvml = self._SequenceNvmlReader(12288, [11600, 11800, 11900, 11950, 11980])
        shared = self._SequenceWinShared([512, 950, 1450, 1850, 2100])

        with mock.patch.object(T, "amd_card", return_value=_AbsentAmdCard()):
            report = D.run_doctor(
                url=url,
                depths=[1024],
                gen_tokens=32,
                repeats=1,
                warmup_runs=0,
                run_prefix_reuse=False,
                nvml_reader=nvml,
                win_shared_reader=shared,
                allow_nvidia_smi=False,
                sample_interval_s=0.01,
            )
        D.validate_report_schema(report)
        md = D.render_markdown(report)

        ws = report["benchmark"]["wddm_spill"]
        self.assertTrue(ws["available"])
        self.assertTrue(ws["detected"])
        self.assertEqual(ws["reason"], "sustained_shared_growth_under_vram_pressure")
        self.assertEqual(ws["affected_depths"], [1024])
        self.assertLess(ws["min_vram_free_mib"], D.WDDM_SPILL_FREE_VRAM_MIB)
        self.assertGreaterEqual(ws["max_shared_growth_mib"], D.WDDM_SPILL_GROWTH_MIB)
        self.assertTrue(any("wddm_spill" in w for w in ws["warnings"]))
        self.assertTrue(any("wddm_spill" in n for n in report["comparability_notes"]))

        d1k = report["benchmark"]["depths"][0]
        self.assertTrue(d1k["summary"]["wddm_spill"])
        self.assertIn("WDDM shared memory spill (`wddm_spill`)", md)
        self.assertIn("(wddm_spill)", md)
        self.assertNotIn("luid_0x", json.dumps(report) + md)

    def test_linux_without_pdh_keeps_shared_memory_null_and_na(self):
        state = _FakeTinteroState(max_context=4096)
        httpd, url = start_fake_server(state)
        self.addCleanup(httpd.shutdown)
        self.addCleanup(httpd.server_close)

        nvml = self._SequenceNvmlReader(12288, [11900, 11950, 11980])
        with mock.patch.object(T, "WINDOWS", False), mock.patch.object(T, "amd_card", return_value=_AbsentAmdCard()):
            report = D.run_doctor(
                url=url,
                depths=[1024],
                gen_tokens=32,
                repeats=1,
                warmup_runs=0,
                run_prefix_reuse=False,
                nvml_reader=nvml,
                allow_nvidia_smi=False,
                sample_interval_s=0.01,
            )
        D.validate_report_schema(report)
        md = D.render_markdown(report)

        self.assertIsNone(report["hardware"]["gpus"][0]["shared_used_mib"])
        self.assertFalse(report["availability"]["wddm_shared_memory"]["available"])
        self.assertEqual(report["availability"]["wddm_shared_memory"]["reason"], "windows_wddm_only")

        ws = report["benchmark"]["wddm_spill"]
        self.assertFalse(ws["available"])
        self.assertFalse(ws["detected"])
        self.assertEqual(ws["reason"], "shared_memory_telemetry_unavailable")
        self.assertIsNone(ws["peak_shared_used_mib"])

        d1k = report["benchmark"]["depths"][0]
        self.assertIsNone(d1k["summary"]["peak_shared_used_mib"])
        self.assertIsNone(d1k["summary"]["wddm_spill"])
        ov = d1k["cold_runs"][0]["telemetry_overall"]
        self.assertIsNone(ov["shared_used_mib_mean"])
        self.assertIsNone(ov["shared_used_mib_max"])
        self.assertIsNone(ov["shared_used_mib_delta"])
        self.assertNotIn("wddm_spill", md)
        self.assertIn("| Peak Shared (MiB) |", md)

    def test_analyze_wddm_spill_edge_cases_and_schema_validation(self):
        def _depth(nominal, *, decode_tok_s, vram_used, vram_free, shared_rows):
            win = D.PhaseTelemetrySampler.summarize_window([
                {"vram_used_mib": vram_used, "vram_free_mib": vram_free, "shared_used_mib": s}
                for s in shared_rows
            ])
            run = {
                "status": "ok",
                "telemetry_prefill": win,
                "telemetry_decode": win,
                "telemetry_overall": win,
            }
            return {
                "nominal_depth": nominal,
                "status": "ok",
                "cold_runs": [run],
                "reuse_runs": [],
                "summary": {
                    "cold_decode_tok_s_median": decode_tok_s,
                    "peak_vram_used_mib": win["vram_used_mib_max"],
                    "min_vram_free_mib": win["vram_free_mib_min"],
                    "peak_shared_used_mib": win["shared_used_mib_max"],
                    "wddm_spill": None,
                },
            }

        hw = {"gpus": [{"index": 0, "vram_total_mib": 12288.0, "vram_free_mib": 2400.0, "shared_used_mib": 500.0}]}

        # 1. Pinned host memory grows at 1K while VRAM free > 1 GiB, then stays flat at 32K under tight VRAM:
        #    must NOT false-positive at 32K because the growth happened while VRAM had > 1 GiB free.
        bench_pinned_then_tight = {
            "enabled": True,
            "warmup": [],
            "depths": [
                _depth(1024, decode_tok_s=80.0, vram_used=9500.0, vram_free=2788.0, shared_rows=[500.0, 2000.0, 4000.0]),
                _depth(32768, decode_tok_s=62.0, vram_used=11600.0, vram_free=688.0, shared_rows=[4000.0, 4020.0, 4010.0]),
            ],
        }
        res1 = D.analyze_wddm_spill(hw, bench_pinned_then_tight)
        self.assertFalse(res1["detected"])
        self.assertEqual(res1["reason"], "no_sustained_spill_detected")
        self.assertFalse(bench_pinned_then_tight["depths"][1]["summary"]["wddm_spill"])

        # 2. Single-sample transient spike under tight VRAM that immediately reverts: must NOT trigger.
        bench_transient = {
            "enabled": True,
            "warmup": [],
            "depths": [
                _depth(8192, decode_tok_s=75.0, vram_used=11700.0, vram_free=588.0,
                       shared_rows=[500.0, 950.0, 505.0, 500.0]),
            ],
        }
        res2 = D.analyze_wddm_spill(hw, bench_transient)
        self.assertFalse(res2["detected"])

        # 3. Cross-depth abrupt KV spill at 32K (shared jumps to flat 1800 MiB under < 1 GiB free VRAM).
        bench_cross_depth = {
            "enabled": True,
            "warmup": [],
            "depths": [
                _depth(1024, decode_tok_s=80.0, vram_used=9800.0, vram_free=2488.0, shared_rows=[500.0, 510.0]),
                _depth(32768, decode_tok_s=45.0, vram_used=12050.0, vram_free=238.0, shared_rows=[1800.0, 1810.0, 1820.0]),
            ],
        }
        res3 = D.analyze_wddm_spill(hw, bench_cross_depth)
        self.assertTrue(res3["detected"])
        self.assertEqual(res3["affected_depths"], [32768])
        self.assertFalse(bench_cross_depth["depths"][0]["summary"]["wddm_spill"])
        self.assertTrue(bench_cross_depth["depths"][1]["summary"]["wddm_spill"])

        # 4. Moderate shared growth (+180 MiB) + sharp decode collapse (80 -> 30 tok/s) under VRAM pressure.
        bench_decode_drop = {
            "enabled": True,
            "warmup": [],
            "depths": [
                _depth(1024, decode_tok_s=80.0, vram_used=9800.0, vram_free=2488.0, shared_rows=[500.0, 500.0]),
                _depth(32768, decode_tok_s=30.0, vram_used=11850.0, vram_free=438.0, shared_rows=[680.0, 685.0]),
            ],
        }
        res4 = D.analyze_wddm_spill(hw, bench_decode_drop)
        self.assertTrue(res4["detected"])
        self.assertEqual(res4["reason"], "shared_growth_and_decode_drop_under_vram_pressure")
        self.assertEqual(res4["affected_depths"], [32768])

        # 5. Schema validator rejects unknown keys in benchmark.wddm_spill.
        report = D.run_doctor(no_bench=True, nvml_reader=_AbsentNvmlReader(), allow_nvidia_smi=False)
        D.validate_report_schema(report)
        report["benchmark"]["wddm_spill"]["luid"] = "luid_0x00000000_0x00001234"
        with self.assertRaisesRegex(ValueError, "wddm_spill"):
            D.validate_report_schema(report)


if __name__ == "__main__":
    unittest.main(verbosity=2)
