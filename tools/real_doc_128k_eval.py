"""Evaluate real-document retrieval and comprehension near 128K tokens across Tintero servers.

Builds a deterministic, non-repeating corpus from real repository documentation files and queries
an OpenAI-compatible `/v1/chat/completions` endpoint with verifiable factual, comprehension,
numeric, negative-constraint, and cross-document synthesis questions.

Examples:
    # Verify exact token counts across GGUF files before launching servers
    python3 tools/real_doc_128k_eval.py check-tokens models/glimmer.gguf models/nano.gguf models/qwen4.gguf

    # Run against a local Tintero server (Glimmer, Nano, or Qwen4)
    python3 tools/real_doc_128k_eval.py run --url http://127.0.0.1:8085 --model glimmer \
        --label "Muse Glimmer 1.5 30B (Q4_K + DFlash-15)" --max-tokens 2048 --out results/glimmer.json

    # Compare saved result JSON files side by side
    python3 tools/real_doc_128k_eval.py compare results/glimmer.json results/nano.json results/qwen4.json
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import statistics
import sys
import time
from typing import Callable
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parent.parent

# Deterministic ordered sequence of real repository documentation (~418 KB: ~113.6K tokens on
# Glimmer, ~115.6K on Nano, ~124.7K on Qwen4, leaving >=6K tokens headroom inside 131,072).
# Zero files are repeated. Queried documents sit at early (~1.6-6.5%), middle (~34.3-44.3%),
# mid-late (~77.4%), and late (~91.9-98.7%) positions.
DEFAULT_CORPUS_FILES: tuple[str, ...] = (
    "docs/ADAPTIVE-MEMORY.md",
    "docs/MONGRELKV.md",
    "docs/BATCH-PREFIX.md",
    "docs/PREFIX-REPLAY.md",
    "docs/INSTALLER.md",
    "docs/SPEC-METRICS.md",
    "docs/RESPONSES.md",
    "docs/API.md",
    "docs/DOCTOR.md",
    "docs/INKLING2.md",
    "docs/INKLING2-MINI.md",
    "docs/METAL.md",
    "docs/RDNA4.md",
    "docs/SETTINGS.md",
    "docs/systemone/ARCHITECTURE.md",
    "docs/systemone/DESIGN.md",
    "docs/systemone/CONTRACT.md",
    "docs/systemone/BENCHMARKS.md",
    "docs/qwen4/SELECTIVE_KV.md",
    "docs/qwen4/CODING.md",
    "docs/loyal/README.md",
    "CHANGELOG.md",
)

# Optional extra real background docs (inserted in the middle filler block if --extra is used).
EXTRA_BACKGROUND_FILES: tuple[str, ...] = (
    "docs/PRESETS.md",
    "docs/systemone/USER_GUIDE.md",
    "docs/systemone/SCORE.md",
    "docs/systemone/M04.md",
    "docs/systemone/M06_PROFILING.md",
)

SYSTEM_INSTRUCTIONS = (
    "Answer the following question using only the documentation provided above. "
    "Be concise, exact, and follow any requested output format."
)


def _norm_nums(text: str) -> str:
    """Remove thousands-separator commas (plain or LaTeX `{,}`) inside numbers."""
    prev = None
    cur = re.sub(r"(?<=\d)\{,\}(?=\d{3}\b)", "", text)
    while cur != prev:
        prev = cur
        cur = re.sub(r"(?<=\d),(?=\d{3}\b)", "", cur)
    return cur


def _has_number(text: str, value: str) -> bool:
    norm = _norm_nums(text)
    return re.search(rf"(?<!\d)(?<!\d\.){re.escape(value)}(?!\d)(?!\.\d)", norm) is not None


def _has_any(text: str, patterns: tuple[str, ...]) -> bool:
    return any(re.search(pat, text, flags=re.IGNORECASE) for pat in patterns)


def _grade_q01(answer: str) -> tuple[bool, list[str]]:
    norm = _norm_nums(answer)
    nums = [int(m) for m in re.findall(r"\b\d+\b", norm)]
    fails: list[str] = []
    # Check exact ordered sequence [32768, 4096, 4096] appears in the extracted integers.
    found_seq = any(nums[i : i + 3] == [32768, 4096, 4096] for i in range(max(0, len(nums) - 2)))
    if not found_seq:
        fails.append(f"expected integer sequence 32768, 4096, 4096 (got ints {nums[:10]})")
    return not fails, fails


def _grade_q02(answer: str) -> tuple[bool, list[str]]:
    fails: list[str] = []
    if not re.search(r"\bMKKV\b", answer):
        fails.append("missing format name MKKV")
    if not _has_number(answer, "8"):
        fails.append("missing scope_id 8")
    if not _has_number(answer, "13"):
        fails.append("missing 13 global NoPE layers")
    if not _has_any(
        answer,
        (
            r"fail[- ]closed",
            r"reject",
            r"unsupported",
            r"refus",
            r"error",
            r"disallowed",
            r"cannot",
            r"violat",
            r"must be `?0`?",
            r"must not be loaded",
        ),
    ):
        fails.append("missing fail-closed/rejection behavior for nonzero offset or draft model")
    return not fails, fails


def _grade_q03(answer: str) -> tuple[bool, list[str]]:
    fails: list[str] = []
    if not _has_number(answer, "1024"):
        fails.append("missing 1024-token multiple")
    if not re.search(r"\b0?600\b", answer):
        fails.append("missing file mode 0600")
    if not re.search(r"\b0?400\b", answer):
        fails.append("missing file mode 0400")
    if not _has_any(answer, (r"fail\w* at startup", r"startup\s+fail", r"refus\w*.*start", r"fail\w*.*start", r"reject\w*.*start")):
        fails.append("missing startup failure behavior for duplicates/unaligned lengths")
    return not fails, fails


def _grade_q04(answer: str) -> tuple[bool, list[str]]:
    fails: list[str] = []
    if not _has_number(answer, "594"):
        fails.append("missing 594B total parameters")
    if not _has_number(answer, "17"):
        fails.append("missing ~17B active parameters")
    if not _has_number(answer, "40"):
        fails.append("missing 40 sliding layers")
    if not _has_number(answer, "8"):
        fails.append("missing 8 full layers")
    if not _has_any(answer, (r"\.scale", r"scale\s+tensor", r"per[- ]expert\s+scale", r"no\s+scale")):
        fails.append("missing explanation of omitted .scale tensors")
    if not _has_any(answer, (r"fold", r"amax", r"120", r"3\s*[x×*]\s*40", r"non[- ]?nvfp4", r"requant")):
        fails.append("missing explanation of amax folding / 3x40 non-NVFP4 scales")
    return not fails, fails


def _grade_q05(answer: str) -> tuple[bool, list[str]]:
    fails: list[str] = []
    if not _has_number(answer, "2709.69"):
        fails.append("missing peak swap 2709.69 MiB")
    if not _has_number(answer, "12666"):
        fails.append("missing peak wired memory 12666 MiB")
    if not _has_number(answer, "21.87"):
        fails.append("missing prefill difference 21.87 tok/s (165.73 - 143.86)")
    return not fails, fails


def _grade_q06(answer: str) -> tuple[bool, list[str]]:
    # Strip markdown formatting and extract standalone choice letters A-E.
    cleaned = re.sub(r"[`*_\[\]()]", " ", answer)
    letters = set(re.findall(r"\b([A-E])\b", cleaned))
    fails: list[str] = []
    if letters != {"B", "E"}:
        fails.append(f"expected exact supported set {{B, E}}, got {sorted(letters)}")
    return not fails, fails


def _grade_q07(answer: str) -> tuple[bool, list[str]]:
    fails: list[str] = []
    if not _has_any(answer, (r"\bfalse\b", r"does not support snapshot", r"no snapshot", r"without snapshot")):
        fails.append("missing supports_snapshot() == false")
    if not _has_any(answer, (r"reset", r"recomput")):
        fails.append("missing per-row reset/recompute behavior")
    if not _has_any(answer, (r"prefill_ms\s*[:=]\s*0\b", r"prefill_ms\b.{0,30}\b0\b", r"\b0\s*(ms)?\s+for\s+prefill_ms", r"reports?\s+0\b")):
        fails.append("missing SDONE prefill_ms=0")
    return not fails, fails


def _grade_q08(answer: str) -> tuple[bool, list[str]]:
    fails: list[str] = []
    if not _has_any(answer, (r"unroll", r"spill", r"register")):
        fails.append("missing unroll / register spill cause")
    if not _has_number(answer, "309"):
        fails.append("missing 309 spilled registers (dense)")
    if not _has_number(answer, "300"):
        fails.append("missing 300 spilled registers (selected)")
    if not _has_number(answer, "82"):
        fails.append("missing 82 VGPRs (dense)")
    if not _has_number(answer, "87"):
        fails.append("missing 87 VGPRs (selected)")
    return not fails, fails


def _grade_q09(answer: str) -> tuple[bool, list[str]]:
    fails: list[str] = []
    if not _has_number(answer, "6163839520"):
        fails.append("missing exact byte size 6163839520")
    if not _has_number(answer, "262144"):
        fails.append("missing trained context 262144")
    if not _has_number(answer, "48"):
        fails.append("missing 48 GatedDeltaNet layers")
    if not _has_number(answer, "16"):
        fails.append("missing 16 full attention layers")
    if not _has_number(answer, "34"):
        fails.append("missing ~34 KiB/token Q8 KV cost")
    return not fails, fails


def _grade_q10(answer: str) -> tuple[bool, list[str]]:
    fails: list[str] = []
    if "TINTERO_NANO_PREFIX_MIB" not in answer:
        fails.append("missing TINTERO_NANO_PREFIX_MIB")
    if not _has_number(answer, "0"):
        fails.append("missing value 0")
    if not _has_any(answer, (r"chang\w*\s+answer", r"greedy", r"differ", r"non[- ]?determin", r"identical runs")):
        fails.append("missing reason (can change greedy answers / make identical runs differ)")
    return not fails, fails


def _grade_q11(answer: str) -> tuple[bool, list[str]]:
    fails: list[str] = []
    raw = answer.strip()
    m = re.search(r"\{[\s\S]*\}", raw)
    if not m:
        return False, ["no JSON object found in answer"]
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError as exc:
        return False, [f"invalid JSON: {exc}"]
    if not isinstance(obj, dict):
        return False, ["JSON root is not an object"]
    expected = {
        "mongrel_default_store_pages": 64,
        "inkling2_head_softcap": 30,
        "loyal_tool_presence_penalty": 1.5,
    }
    for k, want in expected.items():
        got = obj.get(k)
        if k == "loyal_tool_presence_penalty":
            if not isinstance(got, (int, float)) or abs(float(got) - want) > 1e-6:
                fails.append(f"{k}: expected {want}, got {got!r}")
        else:
            if type(got) is not int or got != want:
                fails.append(f"{k}: expected {want}, got {got!r}")
    extra = set(obj.keys()) - set(expected.keys())
    if extra:
        fails.append(f"unexpected extra JSON keys: {sorted(extra)}")
    return not fails, fails


def _grade_q12(answer: str) -> tuple[bool, list[str]]:
    fails: list[str] = []
    for num, label in (
        ("40960", "four-reader max-context 40960"),
        ("22528", "FP16 KV byte cost 22528"),
        ("7168", "LLAMA_ARG_MOE_CACHE_MIB 7168"),
        ("25600", "final sum 25600"),
    ):
        if not _has_number(answer, num):
            fails.append(f"missing {label}")
    return not fails, fails


@dataclass(frozen=True)
class EvalQuestion:
    id: str
    category: str
    source_docs: tuple[str, ...]
    prompt: str
    grade: Callable[[str], tuple[bool, list[str]]]


QUESTIONS: tuple[EvalQuestion, ...] = (
    EvalQuestion(
        id="q01_early_fact",
        category="retrieval_early",
        source_docs=("docs/ADAPTIVE-MEMORY.md",),
        prompt=(
            "According to `docs/ADAPTIVE-MEMORY.md`, for the single-editor reference host profile, "
            "what are the maximum context, chunk size, and interior checkpoint interval (in tokens) "
            "used by the `points` alternative? Reply with three integers in order: "
            "max_context, chunk_size, checkpoint_interval."
        ),
        grade=_grade_q01,
    ),
    EvalQuestion(
        id="q02_early_comprehension",
        category="comprehension_early",
        source_docs=("docs/MONGRELKV.md",),
        prompt=(
            "According to `docs/MONGRELKV.md`, what binary page format name and scope_id does "
            "Muse Glimmer 1.5 require for MongrelKV hydration, how many global NoPE layers must "
            "be covered, and what happens if `mongrel_kv_pos_offset` is nonzero or a draft model "
            "is loaded?"
        ),
        grade=_grade_q02,
    ),
    EvalQuestion(
        id="q03_early_rule",
        category="comprehension_early",
        source_docs=("docs/BATCH-PREFIX.md",),
        prompt=(
            "In `docs/BATCH-PREFIX.md`, when creating an approved public prefix catalog, what token "
            "multiple must each cut be rounded down to, what POSIX file modes are accepted for the "
            "catalog file, and what happens if the catalog file has duplicate entries or unaligned "
            "lengths?"
        ),
        grade=_grade_q03,
    ),
    EvalQuestion(
        id="q04_mid_fact",
        category="comprehension_mid",
        source_docs=("docs/INKLING2.md",),
        prompt=(
            "According to `docs/INKLING2.md`, in `Inkling-2-Small`, how many total parameters and "
            "active parameters per token does the model have, how many layers are sliding vs full, "
            "and why does `peasantsmith/Inkling-2-Small-GGUF` have 1,140 tensors instead of "
            "unsloth's 1,260?"
        ),
        grade=_grade_q04,
    ),
    EvalQuestion(
        id="q05_mid_numeric",
        category="numeric_mid",
        source_docs=("docs/METAL.md",),
        prompt=(
            "Using the M1 IQ2 results section in `docs/METAL.md`, what were the exact peak system "
            "swap (in MiB), peak wired memory (in MiB), and the difference (in tok/s, rounded to "
            "2 decimal places) between prose prefill and code prefill at 512 input tokens?"
        ),
        grade=_grade_q05,
    ),
    EvalQuestion(
        id="q06_mid_negative",
        category="negative_mid",
        source_docs=("docs/METAL.md",),
        prompt=(
            "According to `docs/METAL.md`, which of the following are supported on the Metal "
            "backend: (A) quantized KV cache, (B) live prefix cache reuse when extending cached "
            "tokens, (C) continuous batching, (D) runtime abliteration, (E) FP16 KV cache? "
            "Reply with ONLY the letters of the supported items."
        ),
        grade=_grade_q06,
    ),
    EvalQuestion(
        id="q07_mid_late_comprehension",
        category="comprehension_mid_late",
        source_docs=("docs/systemone/ARCHITECTURE.md",),
        prompt=(
            "According to `docs/systemone/ARCHITECTURE.md`, how does `SyclScoreEngine` (B50) "
            "differ from `GpuScoreEngine` (HIP/CUDA) regarding `supports_snapshot()` and prefix "
            "evaluation, and what value does `SDONE` report for `prefill_ms` on SYCL?"
        ),
        grade=_grade_q07,
    ),
    EvalQuestion(
        id="q08_late_comprehension",
        category="comprehension_late",
        source_docs=("docs/qwen4/SELECTIVE_KV.md",),
        prompt=(
            "In `docs/qwen4/SELECTIVE_KV.md`, why was the initial prototype of `q8-recent` slow "
            "on ROCm 10.0, how many spilled vector registers did dense and selected mixed attention "
            "have before the fix, and what were their VGPR counts after keeping one iteration live?"
        ),
        grade=_grade_q08,
    ),
    EvalQuestion(
        id="q09_late_fact",
        category="retrieval_late",
        source_docs=("docs/loyal/README.md",),
        prompt=(
            "According to `docs/loyal/README.md`, what is the exact file size in bytes, trained "
            "context length, layer breakdown (GatedDeltaNet vs full attention), and Q8 KV memory "
            "cost per token (in KiB) of `loyal-6gb.gguf`?"
        ),
        grade=_grade_q09,
    ),
    EvalQuestion(
        id="q10_late_changelog",
        category="retrieval_late",
        source_docs=("CHANGELOG.md",),
        prompt=(
            "According to `CHANGELOG.md` (Unreleased section), what environment variable restores "
            "the single checkpoint for NemoChonk Nano and to what value, and why was NemoChonk "
            "suffix speculation turned off by default?"
        ),
        grade=_grade_q10,
    ),
    EvalQuestion(
        id="q11_cross_doc_json",
        category="cross_doc_json",
        source_docs=("docs/MONGRELKV.md", "docs/INKLING2.md", "docs/loyal/README.md"),
        prompt=(
            "Return ONLY a valid JSON object (no markdown fences, no commentary) with these exact "
            "three keys pulled from three different documents in the text above:\n"
            "- `mongrel_default_store_pages` (integer, default `--mongrel-kv-max-store-pages` from `docs/MONGRELKV.md`)\n"
            "- `inkling2_head_softcap` (integer, logits softcap for Inkling-2-Small from `docs/INKLING2.md`)\n"
            "- `loyal_tool_presence_penalty` (number, `presence_penalty` applied by `tool_sampling` in `docs/loyal/README.md`)"
        ),
        grade=_grade_q11,
    ),
    EvalQuestion(
        id="q12_cross_doc_math",
        category="cross_doc_math",
        source_docs=("docs/ADAPTIVE-MEMORY.md", "docs/qwen4/SELECTIVE_KV.md", "docs/qwen4/CODING.md"),
        prompt=(
            "Combine facts from three documents in the text above and show the final integer:\n"
            "(1) From `docs/ADAPTIVE-MEMORY.md`, take the four-reader `--max-context` value.\n"
            "(2) From `docs/qwen4/SELECTIVE_KV.md`, take the byte cost per token of FP16 KV across the 11 attention layers.\n"
            "(3) From `docs/qwen4/CODING.md`, take the `LLAMA_ARG_MOE_CACHE_MIB` value in the 12 GB PowerShell recipe.\n"
            "Compute `(1) - (2) + (3)` and clearly state all three extracted numbers and the final integer result."
        ),
        grade=_grade_q12,
    ),
)

QUERIED_DOCS = frozenset(doc for q in QUESTIONS for doc in q.source_docs)


def build_corpus(
    root: Path = ROOT,
    drop: tuple[str, ...] = (),
    extra: int = 0,
) -> tuple[str, dict[str, dict[str, float | int]], str]:
    """Assemble the real-document corpus and return (text, doc_spans, sha256)."""
    drop_set = set(drop)
    forbidden = drop_set & QUERIED_DOCS
    if forbidden:
        raise ValueError(f"cannot drop queried documents: {sorted(forbidden)}")
    files = [f for f in DEFAULT_CORPUS_FILES if f not in drop_set]
    if extra > 0:
        # Insert extra real background docs right before docs/systemone/ARCHITECTURE.md
        anchor = files.index("docs/systemone/ARCHITECTURE.md")
        extras = [f for f in EXTRA_BACKGROUND_FILES[:extra] if f not in files and f not in drop_set]
        files[anchor:anchor] = extras

    parts: list[str] = []
    spans: dict[str, dict[str, float | int]] = {}
    offset = 0
    for rel in files:
        path = root / rel
        body = path.read_text(encoding="utf-8")
        chunk = f"\n\n===== FILE: {rel} =====\n{body}"
        start = offset
        end = offset + len(chunk)
        spans[rel] = {"start_char": start, "end_char": end, "chars": len(chunk)}
        parts.append(chunk)
        offset = end

    corpus = "".join(parts).lstrip("\n")
    shift = offset - len(corpus)
    total = len(corpus)
    for info in spans.values():
        info["start_char"] = max(0, int(info["start_char"]) - shift)
        info["end_char"] = max(0, int(info["end_char"]) - shift)
        mid = (int(info["start_char"]) + int(info["end_char"])) / 2
        info["depth_pct"] = round(100.0 * mid / total, 1) if total else 0.0
    sha = hashlib.sha256(corpus.encode("utf-8")).hexdigest()
    return corpus, spans, sha


def build_user_prompt(corpus: str, question: EvalQuestion) -> str:
    return f"{corpus}\n\n---\n{SYSTEM_INSTRUCTIONS}\n\nQuestion:\n{question.prompt}"


def post_chat(
    url: str,
    model: str,
    prompt: str,
    max_tokens: int,
    reasoning_effort: str | None,
    enable_thinking: bool | None,
    timeout: float,
    api_key: str = "",
) -> tuple[dict, float]:
    payload: dict = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": max_tokens,
    }
    if reasoning_effort and reasoning_effort != "default":
        payload["reasoning_effort"] = reasoning_effort
    if enable_thinking is not None:
        payload["chat_template_kwargs"] = {"enable_thinking": enable_thinking}
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(
        url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data, time.monotonic() - t0


def cmd_check_tokens(args: argparse.Namespace) -> int:
    sys.path.insert(0, str(ROOT))
    from tools.gguf_reader import GGUFFile
    from tools.strata_tokenizer import Tokenizer

    corpus, spans, sha = build_corpus(ROOT, drop=tuple(args.drop), extra=args.extra)
    longest_q = max(QUESTIONS, key=lambda q: len(q.prompt))
    sample = build_user_prompt(corpus, longest_q)
    print(f"Corpus: {len(spans)} files, {len(corpus):,} chars, sha256={sha[:16]}")
    for gguf_path in args.models:
        meta = GGUFFile(gguf_path).metadata
        tok = Tokenizer.from_metadata(meta)
        arch = meta.get("general.architecture", "unknown")
        n_corpus = len(tok.encode(corpus))
        n_prompt = len(tok.encode(sample))
        room = 131072 - n_prompt
        print(
            f"  {Path(gguf_path).name} ({arch}): "
            f"corpus={n_corpus:,} tok, longest_user_prompt={n_prompt:,} tok, "
            f"headroom_in_128K={room:,} tok"
        )
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    corpus, spans, sha = build_corpus(ROOT, drop=tuple(args.drop), extra=args.extra)
    selected = [q for q in QUESTIONS if not args.only or q.id in args.only]
    if not selected:
        raise SystemExit("no matching question IDs")

    enable_thinking: bool | None = None
    if args.no_thinking:
        enable_thinking = False
    elif args.thinking:
        enable_thinking = True

    print(
        f"Running {len(selected)} real-doc questions against {args.url} "
        f"(model={args.model}, label={args.label}, corpus={len(corpus):,} chars, sha256={sha[:12]})",
        flush=True,
    )
    rows: list[dict] = []
    for q in selected:
        prompt = build_user_prompt(corpus, q)
        depths = [spans[d]["depth_pct"] for d in q.source_docs]
        row: dict = {
            "id": q.id,
            "category": q.category,
            "source_docs": list(q.source_docs),
            "source_depths_pct": depths,
        }
        try:
            resp, wall_s = post_chat(
                url=args.url,
                model=args.model,
                prompt=prompt,
                max_tokens=args.max_tokens,
                reasoning_effort=args.reasoning_effort,
                enable_thinking=enable_thinking,
                timeout=args.timeout,
                api_key=args.api_key,
            )
            choice = resp["choices"][0]
            msg = choice["message"]
            content = msg.get("content") or ""
            reasoning = msg.get("reasoning_content") or ""
            finish_reason = choice.get("finish_reason")
            usage = resp.get("usage") or {}
            timings = resp.get("timings") or {}
            passed, failed_checks = q.grade(content)
            truncated = finish_reason == "length" or (not content.strip())
            row.update(
                passed=passed,
                failed_checks=failed_checks,
                truncated=truncated,
                finish_reason=finish_reason,
                wall_s=round(wall_s, 3),
                prompt_tokens=usage.get("prompt_tokens"),
                cached_tokens=(usage.get("prompt_tokens_details") or {}).get("cached_tokens", timings.get("cache_n")),
                completion_tokens=usage.get("completion_tokens"),
                timings=timings,
                reasoning_chars=len(reasoning),
                content=content,
                reasoning_content=reasoning,
            )
            status = "PASS" if passed else ("TRUNC" if truncated else "FAIL")
            p_tok = row["prompt_tokens"] or 0
            c_tok = row["cached_tokens"] or 0
            p_ms = timings.get("prompt_ms")
            d_tps = timings.get("predicted_per_second")
            print(
                f"  [{status:5s}] {q.id:26s} depths={depths} "
                f"prompt={p_tok:,} (cached={c_tok:,}) comp={row['completion_tokens']} "
                f"finish={finish_reason} prompt_ms={p_ms} dec_tps={d_tps} wall={wall_s:.2f}s"
                + (f"  fails={failed_checks}" if failed_checks else ""),
                flush=True,
            )
        except (OSError, urllib.error.HTTPError, KeyError, ValueError) as exc:
            err = str(exc)
            if isinstance(exc, urllib.error.HTTPError):
                try:
                    err = f"HTTP {exc.code}: {exc.read().decode('utf-8', errors='replace')[:300]}"
                except OSError:
                    pass
            row.update(passed=False, failed_checks=[err], truncated=False, error=err)
            print(f"  [ERROR] {q.id:26s} {err}", flush=True)
        rows.append(row)
        if args.out:
            _write_report(Path(args.out), args, spans, corpus, sha, enable_thinking, rows)

    summary = _build_summary(args, spans, corpus, sha, enable_thinking, rows)
    if args.out:
        _write_report(Path(args.out), args, spans, corpus, sha, enable_thinking, rows)
    print(f"Summary [{args.label}]: {summary['passed']}/{summary['total']} passed, {summary['truncated']} truncated, "
          f"cold_prefill_tps={summary['cold_prefill_tps']}, decode_median_tps={summary['decode_median_tps']}", flush=True)
    return 0


def _build_summary(args, spans, corpus, sha, enable_thinking, rows):
    passed_n = sum(1 for r in rows if r["passed"])
    trunc_n = sum(1 for r in rows if r.get("truncated"))
    cold_rows = [r for r in rows if not r.get("error") and (r.get("cached_tokens") or 0) == 0]
    cached_rows = [r for r in rows if not r.get("error") and (r.get("cached_tokens") or 0) > 0]
    dec_rates = [
        float(r["timings"]["predicted_per_second"])
        for r in rows
        if isinstance(r.get("timings"), dict) and r["timings"].get("predicted_per_second")
    ]
    return {
        "label": args.label,
        "model": args.model,
        "gguf": args.gguf,
        "preset": args.preset,
        "context": args.context,
        "max_tokens": args.max_tokens,
        "reasoning_effort": args.reasoning_effort,
        "enable_thinking": enable_thinking,
        "corpus_files": list(spans.keys()),
        "corpus_chars": len(corpus),
        "corpus_sha256": sha,
        "passed": passed_n,
        "total": len(rows),
        "truncated": trunc_n,
        "prompt_tokens_min": min((r["prompt_tokens"] for r in rows if r.get("prompt_tokens")), default=None),
        "prompt_tokens_max": max((r["prompt_tokens"] for r in rows if r.get("prompt_tokens")), default=None),
        "cold_prefill_ms": cold_rows[0]["timings"].get("prompt_ms") if cold_rows else None,
        "cold_prefill_tps": cold_rows[0]["timings"].get("prompt_per_second") if cold_rows else None,
        "cached_prefill_median_ms": (
            round(statistics.median(r["timings"]["prompt_ms"] for r in cached_rows if r.get("timings", {}).get("prompt_ms") is not None), 1)
            if cached_rows else None
        ),
        "decode_median_tps": round(statistics.median(dec_rates), 1) if dec_rates else None,
    }


def _write_report(out_path: Path, args, spans, corpus, sha, enable_thinking, rows) -> None:
    report = {
        "summary": _build_summary(args, spans, corpus, sha, enable_thinking, rows),
        "corpus_spans": spans,
        "results": rows,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    tmp.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(out_path)


def format_comparison_markdown(reports: list[dict]) -> str:
    shas = {r["summary"]["corpus_sha256"] for r in reports}
    lines: list[str] = []
    lines.append("## Real-document 128K evaluation summary")
    lines.append("")
    if len(shas) == 1:
        s0 = reports[0]["summary"]
        lines.append(
            f"Shared corpus: {len(s0['corpus_files'])} real docs, "
            f"{s0['corpus_chars']:,} chars, SHA-256 `{s0['corpus_sha256'][:16]}`."
        )
    else:
        lines.append("WARNING: runs used different corpus SHA-256 digests.")
    lines.append("")
    lines.append("| Model | Prompt tokens | Score | Truncated | Cold prefill (s) | Cold prefill (tok/s) | Cached prefill med (ms) | Decode med (tok/s) |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in reports:
        s = r["summary"]
        p_range = f"{s['prompt_tokens_min']:,}–{s['prompt_tokens_max']:,}" if s["prompt_tokens_min"] else "n/a"
        cold_s = f"{s['cold_prefill_ms'] / 1000:.2f}" if s.get("cold_prefill_ms") else "n/a"
        cold_tps = f"{s['cold_prefill_tps']:.1f}" if s.get("cold_prefill_tps") else "n/a"
        cached_ms = f"{s['cached_prefill_median_ms']:.1f}" if s.get("cached_prefill_median_ms") is not None else "n/a"
        dec_tps = f"{s['decode_median_tps']:.1f}" if s.get("decode_median_tps") else "n/a"
        lines.append(
            f"| {s['label']} | {p_range} | {s['passed']}/{s['total']} | {s['truncated']} | "
            f"{cold_s} | {cold_tps} | {cached_ms} | {dec_tps} |"
        )
    lines.append("")
    lines.append("## Per-question results")
    lines.append("")
    headers = ["Question", "Category", "Depth (%)"] + [r["summary"]["label"] for r in reports]
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
    by_model = [{row["id"]: row for row in r["results"]} for r in reports]
    for q in QUESTIONS:
        first_row = next((m[q.id] for m in by_model if q.id in m), None)
        if not first_row:
            continue
        depth_str = "/".join(str(d) for d in first_row["source_depths_pct"])
        cells = [f"`{q.id}`", q.category, depth_str]
        for m in by_model:
            row = m.get(q.id)
            if not row:
                cells.append("—")
            elif row["passed"]:
                cells.append(f"PASS ({row.get('completion_tokens', '?')} tok)")
            elif row.get("error"):
                cells.append("ERROR")
            elif row.get("truncated"):
                cells.append(f"TRUNC ({row.get('completion_tokens', '?')} tok)")
            else:
                reason = "; ".join(row.get("failed_checks") or [])[:60]
                cells.append(f"FAIL ({reason})")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def cmd_compare(args: argparse.Namespace) -> int:
    reports = [json.loads(Path(p).read_text(encoding="utf-8")) for p in args.files]
    md = format_comparison_markdown(reports)
    print(md)
    if args.out:
        Path(args.out).write_text(md + "\n", encoding="utf-8")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_tok = sub.add_parser("check-tokens", help="measure exact token counts on local GGUF files")
    p_tok.add_argument("models", nargs="+")
    p_tok.add_argument("--drop", nargs="*", default=[])
    p_tok.add_argument("--extra", type=int, default=0)
    p_tok.set_defaults(func=cmd_check_tokens)

    p_run = sub.add_parser("run", help="run the 12-question real-doc 128K eval against a server")
    p_run.add_argument("--url", default="http://127.0.0.1:8085")
    p_run.add_argument("--model", required=True)
    p_run.add_argument("--label", required=True)
    p_run.add_argument("--gguf", default="")
    p_run.add_argument("--preset", default="")
    p_run.add_argument("--context", type=int, default=131072)
    p_run.add_argument("--max-tokens", type=int, default=2048)
    p_run.add_argument("--reasoning-effort", default="low")
    think = p_run.add_mutually_exclusive_group()
    think.add_argument("--no-thinking", action="store_true")
    think.add_argument("--thinking", action="store_true")
    p_run.add_argument("--timeout", type=float, default=1800.0)
    p_run.add_argument("--api-key", default="")
    p_run.add_argument("--drop", nargs="*", default=[])
    p_run.add_argument("--extra", type=int, default=0)
    p_run.add_argument("--only", nargs="*", default=[])
    p_run.add_argument("--out", help="write JSON report to this path")
    p_run.set_defaults(func=cmd_run)

    p_cmp = sub.add_parser("compare", help="print Markdown comparison table from JSON reports")
    p_cmp.add_argument("files", nargs="+")
    p_cmp.add_argument("--out", help="optional path to save Markdown report")
    p_cmp.set_defaults(func=cmd_compare)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
