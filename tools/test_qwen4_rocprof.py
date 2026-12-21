import unittest

from tools.qwen4_rocprof import compare_gaps, decode_transitions, flash_times, q6_head_times, qsa_times, split_trace, summarize


class KernelTrace(unittest.TestCase):
    def test_flash_separates_modes_and_resources(self):
        rows = [dict(Kernel_Name=f"void qwen4::attn_flash_rdna4_kernel<{mode}>()", VGPR_Count="80",
                     LDS_Block_Size=str(lds), Scratch_Size="0", Start_Timestamp="10", End_Timestamp="15")
                for mode, lds in [("true", 7168), ("false", 7168), ("false", 6144), ("false", 6144)]]
        rows.append({"Kernel_Name": "qsa_topk_select_kernel"})
        self.assertEqual(flash_times(rows), {("dense", 80, 7168, 0): [5], ("selected", 80, 7168, 0): [5],
                                             ("selected", 80, 6144, 0): [5, 5]})

    def test_qsa_tracks_pool_gemm_on_its_own_stream(self):
        names = ["setup", "embed_broadcast", "moe_tile_gate_up_iq_q8_kernel", "Cijk_pool",
                 "Cijk_unrelated", "qwen4::(anonymous namespace)::qsa_relu_sum_heads_kernel()",
                 "gather_top20", "copyBuffer", "void qwen4::gemv_quant_qsa_cond_kernel<(qwen4::Quant)30>()",
                 "qsa_score_pools_kernel", "attn_splitkv_decode_fp16_kernel<true>"]
        rows = [{"Start_Timestamp": i * 100, "End_Timestamp": i * 100 + i, "Kernel_Name": k,
                 "Agent_Id": 1, "Queue_Id": 1, "Stream_Id": int(i == 4)} for i, k in enumerate(names)]
        (prompt, _), (decode, gaps) = qsa_times(reversed(rows))
        self.assertEqual(gaps, [])
        self.assertEqual(prompt, {"pool dot GEMM": [3], "qsa_relu_sum_heads_kernel": [5]})
        self.assertEqual(decode, {"gemv_quant_qsa_cond_kernel": [8], "qsa_score_pools_kernel": [9]})
        del rows[3]
        with self.assertRaisesRegex(ValueError, "GEMM"):
            list(qsa_times(rows))

    def test_qsa_gaps_require_complete_chain(self):
        names = ["embed_broadcast", "moe_tile_gate_up_iq_q8_kernel", "gather_top20", "copyBuffer",
                 "qsa_score_pools_chunk_hist_kernel", "qsa_topk_find_pivot_multi_kernel",
                 "other", "qsa_topk_filter_multi_kernel", "qsa_topk_finalize_multi_kernel"]
        rows = [{"Start_Timestamp": i * 10, "End_Timestamp": i * 10 + 3, "Kernel_Name": k,
                 "Agent_Id": 1, "Queue_Id": 1, "Stream_Id": int(i == 6)} for i, k in enumerate(names)]
        self.assertEqual(list(qsa_times(rows))[1][1], [7, 17, 7])
        rows[6]["Stream_Id"] = 0
        self.assertEqual(list(qsa_times(rows))[1][1], [])

    def test_q6_head_separates_shapes_and_excludes_prompt(self):
        single = "void qwen4::gemv_quant_kernel<(qwen4::Quant)14, 2048>()"
        multi = "void qwen4::gemv_q6k_q8_1_multi_rows_kernel<4, 2048>()"
        names = ["embed_broadcast", "moe_tile_gate_up_iq_q8_kernel", single, "gather_top20",
                 "copyBuffer", single, single.replace("14,", "13,"), multi, multi, multi]
        rows = [{"Start_Timestamp": i * 100, "End_Timestamp": i * 100 + i, "Kernel_Name": name,
                 "Grid_Size_X": (2048 if i == 7 else 248320) * 32 // waves, "Workgroup_Size_Y": waves}
                for i, (name, waves) in enumerate(zip(names, [8] * 7 + [4, 4, 2]))]
        self.assertEqual(q6_head_times(reversed(rows)), {(1, 8): [5], (4, 4): [8], (4, 2): [9]})

    def test_prompt_copy_belongs_to_prefill(self):
        names = ["setup", "embed_broadcast_kernel", "moe_tile_gate_up_iq_q8_kernel",
                 "gather_top20", "__amd_rocclr_copyBuffer", "decode"]
        rows = [{"Start_Timestamp": str(10 * i), "End_Timestamp": str(10 * i + 5), "Kernel_Name": k}
                for i, k in enumerate(names)]
        prompt, decode = split_trace(reversed(rows))
        self.assertEqual([k for _, _, k in prompt], names[1:-1])
        self.assertEqual(decode, [(50, 55, "decode")])
        with self.assertRaises(ValueError):
            split_trace(rows[:4] + rows[5:])
        with self.assertRaises(ValueError):
            split_trace(rows[3:])

    def test_wave32_prompt_ends_after_final_merge(self):
        names = ["embed_broadcast", "moe_tile_gate_up_iq_q8_kernel", "top20_tiles_wave<8>",
                 "gather_top20_wave<false>", "gather_top20_wave<true>", "copyBuffer", "decode"]
        rows = [{"Start_Timestamp": i, "End_Timestamp": i + 1, "Kernel_Name": name}
                for i, name in enumerate(names)]
        prompt, decode = split_trace(rows)
        self.assertEqual(len(prompt), 6)
        self.assertEqual(decode, [(6, 7, "decode")])

    def test_nested_dispatches_do_not_create_gaps(self):
        times, gaps = summarize([(1, 10, "void qwen4::gemv<1>()"), (2, 4, "gemv<2>()"),
                                 (8, 11, "other"), (15, 20, "Cijk_example")])
        self.assertEqual(gaps, [4])
        self.assertEqual(times, {"gemv": 11, "other": 3, "Tensile": 5})

    def test_matched_gaps_keep_positions_and_correlation_boundaries(self):
        def trace(offset):
            names = ["embed_broadcast", "moe_tile_gate_up_iq_q8_kernel", "gather_top20", "copyBuffer",
                     "a", "b", "c", "d", "e", "f", "g", "h"]
            rows = []
            for i, name in enumerate(names):
                start = i * (1000 + offset) + (10000 if i >= 8 else 0)
                rows.append({"Start_Timestamp": start, "End_Timestamp": start + 500, "Kernel_Name": name,
                             "Grid_Size_X": 128 + (offset if i == 6 else 0),
                             "Grid_Size_Y": 1, "Grid_Size_Z": 1, "Workgroup_Size_X": 32,
                             "Workgroup_Size_Y": 1, "Workgroup_Size_Z": 1, "Agent_Id": 1,
                             "Queue_Id": 1, "Stream_Id": int(i >= 9),
                             "Correlation_Id": offset + int(i >= 10)})
            return decode_transitions(rows)

        a, b = trace(0), trace(200)
        self.assertEqual(compare_gaps(a, b), {True: [200, 200], False: [200]})
        with self.assertRaisesRegex(ValueError, "counts differ"):
            compare_gaps(a, b[:-1])
