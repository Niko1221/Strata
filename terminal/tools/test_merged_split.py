"""tests for tools/merged_split.py - the halves of llama.cpp's merged Qwen4 weights."""
from __future__ import annotations

import unittest

import merged_split as M


class Children(unittest.TestCase):
    def test_hc_down_inject_is_the_low_rank_projection_then_four_rows(self):
        # hc_attn_down [2048, 256] | hc_attn_inject [2048, 4]
        self.assertEqual(M.children("hc_attn_down_inject.weight", 260),
                         [("hc_attn_down.weight", 0, 256), ("hc_attn_inject.weight", 256, 260)])
        self.assertEqual(M.children("hc_ffn_down_inject.weight", 260),
                         [("hc_ffn_down.weight", 0, 256), ("hc_ffn_inject.weight", 256, 260)])

    def test_beta_alpha_is_two_equal_halves(self):
        self.assertEqual(M.children("ssm_beta_alpha_cat.weight", 64),
                         [("ssm_beta.weight", 0, 32), ("ssm_alpha.weight", 32, 64)])

    def test_qkv_gate_splits_at_the_pinned_gdn_width(self):
        # attn_qkv [2048, 8192] | attn_gate [2048, 4096]: 8192 = 2*128*16 + 4096
        self.assertEqual(M.children("attn_qkv_gate.weight", 12288),
                         [("attn_qkv.weight", 0, 8192), ("attn_gate.weight", 8192, 12288)])

    def test_other_tensors_are_not_split(self):
        self.assertIsNone(M.children("attn_qkv.weight", 8192))
        self.assertIsNone(M.children("ffn_gate_exps.weight", 256))
        self.assertIsNone(M.children("hc_attn_down.weight", 256))

    def test_a_shape_that_cannot_be_the_merge_is_refused(self):
        with self.assertRaises(ValueError):
            M.children("ssm_beta_alpha_cat.weight", 65)
        with self.assertRaises(ValueError):
            M.children("hc_attn_down_inject.weight", 4)
        with self.assertRaises(ValueError):
            M.children("attn_qkv_gate.weight", 4096)     # no room for a value part
        with self.assertRaises(ValueError):
            M.children("attn_qkv_gate.weight", 12289)    # odd remainder

    def test_base_name(self):
        self.assertEqual(M.base_name("blk.12.hc_attn_down_inject.weight"), "hc_attn_down_inject.weight")
        self.assertEqual(M.base_name("output_hc_down.weight"), "output_hc_down.weight")


class Slice(unittest.TestCase):
    def test_rows_are_contiguous_byte_ranges(self):
        parent = bytes(range(4 * 8))            # 4 rows of 8 bytes
        self.assertEqual(bytes(M.slice_raw(parent, 4, 0, 1)), bytes(range(8)))
        self.assertEqual(bytes(M.slice_raw(parent, 4, 1, 3)), bytes(range(8, 24)))
        self.assertEqual(bytes(M.slice_raw(parent, 4, 3, 4)), bytes(range(24, 32)))

    def test_a_merged_buffer_round_trips(self):
        # what llama.cpp writes: [a | b] along ne1
        a = bytes([0x11] * (2048 * 256 * 2))
        b = bytes([0x22] * (2048 * 4 * 2))
        merged = a + b
        kids = M.children("hc_attn_down_inject.weight", 260)
        (_, a0, a1), (_, b0, b1) = kids
        self.assertEqual(bytes(M.slice_raw(merged, 260, a0, a1)), a)
        self.assertEqual(bytes(M.slice_raw(merged, 260, b0, b1)), b)

    def test_a_size_that_does_not_divide_is_refused(self):
        with self.assertRaises(ValueError):
            M.slice_raw(bytes(100), 3, 0, 1)


if __name__ == "__main__":
    unittest.main()
