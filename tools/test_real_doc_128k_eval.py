"""Unit tests for tools/real_doc_128k_eval.py."""
import unittest

from tools.real_doc_128k_eval import (
    DEFAULT_CORPUS_FILES,
    QUESTIONS,
    ROOT,
    build_corpus,
    format_comparison_markdown,
)


class RealDoc128KEvalTests(unittest.TestCase):
    def test_corpus_has_no_duplicates_and_covers_all_queried_docs(self):
        self.assertEqual(len(DEFAULT_CORPUS_FILES), len(set(DEFAULT_CORPUS_FILES)))
        corpus, spans, sha = build_corpus(ROOT)
        self.assertGreater(len(corpus), 400_000)
        self.assertEqual(len(sha), 64)
        for q in QUESTIONS:
            for doc in q.source_docs:
                self.assertIn(doc, spans, f"{doc} missing from corpus")
        # Verify early, middle, and late depths span the full document.
        self.assertLess(spans["docs/ADAPTIVE-MEMORY.md"]["depth_pct"], 5.0)
        self.assertGreater(spans["docs/METAL.md"]["depth_pct"], 35.0)
        self.assertLess(spans["docs/METAL.md"]["depth_pct"], 60.0)
        self.assertGreater(spans["CHANGELOG.md"]["depth_pct"], 95.0)

    def test_drop_rejects_queried_docs_and_allows_background_docs(self):
        with self.assertRaises(ValueError):
            build_corpus(ROOT, drop=("docs/METAL.md",))
        corpus, spans, _ = build_corpus(ROOT, drop=("docs/systemone/CONTRACT.md",))
        self.assertNotIn("docs/systemone/CONTRACT.md", spans)
        self.assertGreater(len(corpus), 390_000)

    def test_all_graders_accept_correct_answers_and_reject_wrong_ones(self):
        good = {
            "q01_early_fact": "32,768, 4,096, 4,096",
            "q02_early_comprehension": "MKKV with scope_id=8 covering 13 global NoPE layers; nonzero offset or draft is rejected fail-closed.",
            "q03_early_rule": "Rounded down to 1,024 tokens, file mode 0600 or 0400, duplicates or unaligned lengths fail at startup.",
            "q04_mid_fact": "594 B total, ~17 B active, 40 sliding and 8 full layers; 120 fewer .scale tensors (3x40) because non-NVFP4 quants fold amax into blocks.",
            "q05_mid_numeric": "Peak swap: 2709.69 MiB, peak wired: 12,666 MiB, difference: 165.73 - 143.86 = 21.87 tok/s.",
            "q06_mid_negative": "B, E",
            "q07_mid_late_comprehension": "SyclScoreEngine has supports_snapshot() = false, calls Model::reset() to recompute prefix+suffix per row, and SDONE reports prefill_ms=0.",
            "q08_late_comprehension": "Original Flash scan unrolled 8 K groups causing 309 (dense) and 300 (selected) spilled vector registers; keeping one iteration live reduced VGPRs to 82 and 87.",
            "q09_late_fact": "6,163,839,520 bytes, 262,144 trained context, 48 GatedDeltaNet and 16 full attention layers, ~34 KiB/token Q8 KV.",
            "q10_late_changelog": "TINTERO_NANO_PREFIX_MIB=0 restores the single checkpoint; suffix speculation was disabled because it can change greedy answers and make identical runs differ.",
            "q11_cross_doc_json": '{"mongrel_default_store_pages": 64, "inkling2_head_softcap": 30, "loyal_tool_presence_penalty": 1.5}',
            "q12_cross_doc_math": "(1) 40960, (2) 22528, (3) 7168 -> 40960 - 22528 + 7168 = 25600.",
        }
        bad = {
            "q01_early_fact": "4096, 32768, 4096",
            "q02_early_comprehension": "MHSP with scope_id=4 covering 10 layers.",
            "q03_early_rule": "512 tokens, mode 0644, silently ignored.",
            "q04_mid_fact": "594 B total, 17 B active, 40 sliding, 8 full.",
            "q05_mid_numeric": "Peak swap 2709.69 MiB, wired 12666 MiB, difference 20.00 tok/s.",
            "q06_mid_negative": "A, B, E",
            "q07_mid_late_comprehension": "SyclScoreEngine supports snapshots and reports prefill_ms=12.",
            "q08_late_comprehension": "Spilled 309 and 300 registers, reduced to 80 and 85 VGPRs.",
            "q09_late_fact": "6163839520 bytes, 131072 context, 48 GDN, 16 full, 34 KiB.",
            "q10_late_changelog": "TINTERO_NANO_PREFIX_MIB=1, disabled for speed.",
            "q11_cross_doc_json": '{"mongrel_default_store_pages": 64, "inkling2_head_softcap": 30, "loyal_tool_presence_penalty": 2.0}',
            "q12_cross_doc_math": "40960 - 22528 + 7168 = 25000",
        }
        for q in QUESTIONS:
            ok, fails = q.grade(good[q.id])
            self.assertTrue(ok, f"{q.id} rejected good answer: {fails}")
            ok_bad, _ = q.grade(bad[q.id])
            self.assertFalse(ok_bad, f"{q.id} accepted bad answer")

    def test_graders_handle_latex_commas_and_backticks(self):
        q02 = next(q for q in QUESTIONS if q.id == "q02_early_comprehension")
        ok, fails = q02.grade(
            "MKKV v1/v2, scope_id=8, all 13 global NoPE layers. "
            "`mongrel_kv_pos_offset` must be `0` and a draft model must not be loaded — both violate the requirements."
        )
        self.assertTrue(ok, fails)
        q12 = next(q for q in QUESTIONS if q.id == "q12_cross_doc_math")
        ok, fails = q12.grade(r"40{,}960 - 22{,}528 + 7{,}168 = \boxed{25{,}600}")
        self.assertTrue(ok, fails)

    def test_compare_markdown_renders(self):
        fake = {
            "summary": {
                "label": "ModelA",
                "corpus_files": ["a.md"],
                "corpus_chars": 460000,
                "corpus_sha256": "a" * 64,
                "passed": 1,
                "total": 1,
                "truncated": 0,
                "prompt_tokens_min": 122000,
                "prompt_tokens_max": 122100,
                "cold_prefill_ms": 45000.0,
                "cold_prefill_tps": 2700.0,
                "cached_prefill_median_ms": 300.0,
                "decode_median_tps": 95.0,
            },
            "results": [
                {
                    "id": "q01_early_fact",
                    "source_depths_pct": [1.5],
                    "passed": True,
                    "completion_tokens": 24,
                    "failed_checks": [],
                }
            ],
        }
        md = format_comparison_markdown([fake])
        self.assertIn("ModelA", md)
        self.assertIn("q01_early_fact", md)
        self.assertIn("PASS (24 tok)", md)


if __name__ == "__main__":
    unittest.main()
