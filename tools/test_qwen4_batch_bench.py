import unittest

try:
    from . import qwen4_batch_bench as bench
except ImportError:
    import qwen4_batch_bench as bench


class VerifyCoverageTest(unittest.TestCase):
    def test_exact_is_concurrent_but_not_grouped(self):
        trace = 'qwen4 verify: scheduled_width=4 mode=exact-per-slot\nqwen4 decode: gpu_batch_width=2\n'
        widths = bench.batch_widths(trace)
        self.assertEqual(widths, (2, 0, 4))
        self.assertTrue(bench.has_coverage(4, True, [7, 4, 6, 3], 'exact', *widths))
        self.assertFalse(bench.has_coverage(4, True, [7, 0, 6, 3], 'exact', *widths))
        self.assertFalse(bench.has_coverage(4, True, [7, 4, 6, 3], 'fast', *widths))
        self.assertFalse(bench.has_coverage(4, False, [7, 4, 6, 3], 'exact', *widths))

    def test_grouped_and_target_only(self):
        grouped = bench.batch_widths('qwen4 verify: gpu_batch_width=2 total_tokens=6')
        self.assertEqual(grouped, (2, 2, 0))
        self.assertTrue(bench.has_coverage(2, True, [2, 4], 'fast', *grouped))
        self.assertFalse(bench.has_coverage(2, True, [2, 4], 'exact', *grouped))
        plain = bench.batch_widths('qwen4 decode: gpu_batch_width=4')
        self.assertTrue(bench.has_coverage(4, True, [0]*4, None, *plain))
        self.assertFalse(bench.has_coverage(4, True, [0]*4, 'exact', *plain))

    def test_reports_tokens_and_finish(self):
        serial = {'ids': [1, 198], 'finish': 'length'}
        batch = {'ids': [1, 593], 'finish': 'length'}
        with self.assertRaisesRegex(RuntimeError, r'client 1.*token 2.*198.*593'):
            bench.parity(batch, serial, 'client 1')
        with self.assertRaisesRegex(RuntimeError, 'finish differs'):
            bench.parity(dict(serial, finish='stop'), serial)
        bench.parity(serial, serial)

    def test_reports_changed_draft_counts(self):
        alone = {'accepted': 121, 'offered': 199}
        bench.draft_parity(dict(alone), alone)
        with self.assertRaisesRegex(RuntimeError, r'client 2.*90/199 vs 121/199'):
            bench.draft_parity(dict(alone, accepted=90), alone, 'client 2')
        with self.assertRaisesRegex(RuntimeError, 'drafts differ'):
            bench.draft_parity(dict(alone, offered=210), alone)


if __name__ == '__main__':
    unittest.main()
