from __future__ import annotations

import unittest
from dataclasses import replace

from serve.memory.mini import MIB, STATE, Bandwidth, Workload, editing, readers
from serve.memory.policy import Admission, decide

LINK = Bandwidth(23510, 27880)
EDIT = Workload(1, 15845, 32, 11888, 100, 1024)
TEAM = Workload(4, 8344, 75, 8192, 100, 1024, True)


def choose(offers, ram=8192, gpu=24576):
    request = Admission("mini", {"ram": ram * MIB, "gpu": gpu * MIB}, offers, 0, "evaluated")
    return decide(request)


class MiniTest(unittest.TestCase):
    def test_scoped_gpu_does_not_replace_host_budget(self):
        for bad in ("ram", "", "gpu/", 42):
            with self.subTest(pool=bad), self.assertRaises(ValueError):
                editing(EDIT, bad, LINK)
        a = editing(EDIT, "gpu/0000:01:00.0", LINK)
        self.assertEqual(set(a[0].steady), {"ram", "gpu/0000:01:00.0"})
        self.assertEqual(choose(a).selected, "original")

    def test_existing_snaps_not_counted_twice(self):
        base, option = editing(EDIT, "gpu", LINK)
        self.assertEqual(base.steady, option.steady)
        self.assertEqual(option.counters["kv_bytes"], 912 * MIB)
        self.assertEqual(option.counters["cut"], 8192)
        self.assertEqual(option.counters["transfer_bytes"], 5 * 80 * MIB)
        # Three captures on the first request and one after the edit.
        self.assertEqual(option.expected_us, base.expected_us - 8192 * 283
                         + 4 * 52_000 + LINK.transfer_us(80 * MIB, 320 * MIB))
        self.assertEqual(choose((base, option)).selected, "points")
        for changed in ({"shared_tokens": 4095}, {"shared_tokens": 4096},
                        {"reuse_percent": 0}, {"reuse_percent": 10}, {"cache_mib": 646}):
            self.assertEqual(choose(editing(replace(EDIT, **changed), "gpu", LINK)).selected, "original")
        for n in (8192, 12288):
            self.assertEqual(editing(replace(EDIT, shared_tokens=n), "gpu", LINK)[1].counters["cut"], n)

    def test_private_contexts_and_half_page_copy(self):
        base, copy, share = readers(TEAM, "gpu", LINK, (8192,))
        self.assertEqual(STATE, 87719936)
        self.assertEqual(base.steady["gpu"], share.steady["gpu"])
        self.assertEqual(copy.counters["cache_bytes"], 212 * MIB)
        self.assertEqual(share.counters["kv_bytes"], 1280 * MIB)
        self.assertEqual(share.counters["lent_bytes_if_hit"], 384 * MIB)
        self.assertEqual(copy.counters["transfer_bytes"] - share.counters["transfer_bytes"], 384 * MIB)
        self.assertEqual(choose((base, copy, share)).selected, "share")
        # Without a live producer, all three followers restore from RAM.
        offline = readers(replace(TEAM, share_pages=False), "gpu", LINK, (8192,))
        self.assertEqual(choose(offline).selected, "copy")
        self.assertEqual(offline[1].counters["upload_if_hit"], 3 * (STATE + 128 * MIB))
        self.assertEqual(offline[1].counters["transfer_us"],
                         LINK.transfer_us(3 * (STATE + 128 * MIB), STATE + 128 * MIB))
        _, private, common = readers(replace(TEAM, shared_tokens=7168), "gpu", LINK, (7168,))
        self.assertEqual(common.counters["lent_bytes_if_hit"], 288 * MIB)
        self.assertEqual(private.counters["transfer_bytes"] - common.counters["transfer_bytes"], 336 * MIB)
        self.assertEqual(common.counters["cow_if_hit"], 48 * MIB)
        self.assertEqual(common.counters["upload_if_hit"], 3 * STATE)
        self.assertEqual(private.counters["cow_if_hit"], 0)

    def test_multiple_publications_even_if_only_one_cut_is_reused(self):
        work = replace(TEAM, shared_tokens=4096, prompt_tokens=9000)
        _, copy, share = readers(work, "gpu", LINK, (8192, 4096, 9216))
        for choice in (copy, share):
            self.assertEqual(choice.counters["publication_budget"], 2 * STATE + 192 * MIB)
            self.assertEqual(choice.counters["cache_bytes"], 587 * MIB)
        self.assertEqual(share.counters["transfer_bytes"], 5 * STATE + 192 * MIB)

    def test_application_requires_evidence_and_grants(self):
        for changed, cuts, expected in (
                ({}, (), "original"), ({}, (7168,), "original"),
                ({"reuse_percent": 0}, (8192,), "original"),
                ({"cache_mib": 211}, (8192,), "original"),
                ({"share_pages": False}, (8192,), "copy"),
                ({}, (4096, 8192), "share")):
            offers = readers(replace(TEAM, **changed), "gpu", LINK, cuts)
            self.assertEqual(choose(offers).selected, expected)
        offers = readers(TEAM, "gpu", LINK, (8192,))
        self.assertEqual(choose(offers, ram=3072).selected, "original")
        self.assertFalse(choose(offers, gpu=18000).admitted)
        self.assertEqual(choose(readers(TEAM, "gpu", Bandwidth(50, 50), (8192,))).selected, "original")

    def test_no_extrapolation_outside_profile(self):
        for changed in ({"sessions": 8}, {"prompt_tokens": 9500}, {"output_tokens": 150}):
            with self.assertRaises(ValueError):
                readers(replace(TEAM, **changed), "gpu", LINK, (8192,))
        for changed in ({"sessions": 2}, {"share_pages": True}, {"prompt_tokens": 17000}):
            with self.assertRaises(ValueError):
                editing(replace(EDIT, **changed), "gpu", LINK)
        for cuts in ((0,), (1025,), (10240,)):
            with self.assertRaises(ValueError):
                readers(TEAM, "gpu", LINK, cuts)
        for changed in ({"shared_tokens": 8344}, {"reuse_percent": -1}, {"sessions": True}):
            with self.assertRaises(ValueError):
                replace(TEAM, **changed)
