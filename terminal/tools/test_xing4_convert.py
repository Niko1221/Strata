"""xing4_convert.py: the metadata and tensor plan, on a synthetic Xing4.0-29B-A4B config (no weights, no GPU)."""

import json
import tempfile
import unittest
from pathlib import Path

import xing4_convert as X


def config() -> dict:
    return {
        "architectures": ["Xing4_0ForCausalLM"], "model_type": "xing4_0",
        "hidden_size": 3584, "intermediate_size": 9216, "num_hidden_layers": 40,
        "num_attention_heads": 32, "q_lora_rank": 768, "kv_lora_rank": 512,
        "qk_nope_head_dim": 128, "qk_rope_head_dim": 64, "v_head_dim": 128,
        "n_routed_experts": 64, "num_experts_per_tok": 4, "moe_intermediate_size": 1024,
        "n_shared_experts": 1, "n_group": 1, "topk_group": 1, "first_k_dense_replace": 2,
        "num_nextn_predict_layers": 1, "max_position_embeddings": 262144,
        "rms_norm_eps": 1e-6, "rope_theta": 10000,
        "rope_scaling": {"type": "yarn", "factor": 64, "beta_fast": 32, "beta_slow": 1,
                         "mscale": 1.0, "mscale_all_dim": 1.0, "original_max_position_embeddings": 4096},
        "hc_mult": 4, "hc_sinkhorn_iters": 20, "hc_eps": 1e-6,
        "routed_scaling_factor": 2.0, "scoring_func": "sigmoid", "norm_topk_prob": True,
        "vocab_size": 131072,
    }


def source_shapes(cfg: dict) -> dict[str, tuple[int, ...]]:
    """Every HF tensor the plan reads, with its shape."""
    H, V, L = cfg["hidden_size"], cfg["vocab_size"], cfg["num_hidden_layers"]
    heads, nope, rope, vd = cfg["num_attention_heads"], cfg["qk_nope_head_dim"], cfg["qk_rope_head_dim"], cfg["v_head_dim"]
    ql, kvl = cfg["q_lora_rank"], cfg["kv_lora_rank"]
    ff, mff, ne = cfg["intermediate_size"], cfg["moe_intermediate_size"], cfg["n_routed_experts"]
    hc, hcv = cfg["hc_mult"], (2 + cfg["hc_mult"]) * cfg["hc_mult"]
    s: dict[str, tuple[int, ...]] = {
        "model.embed_tokens.weight": (V, H), "lm_head.weight": (V, H), "model.norm.weight": (H,),
    }
    def layer(i, hc_tensors=True):
        b = f"model.layers.{i}."
        s.update({
            b + "input_layernorm.weight": (H,), b + "post_attention_layernorm.weight": (H,),
            b + "self_attn.q_a_proj.weight": (ql, H), b + "self_attn.q_a_layernorm.weight": (ql,),
            b + "self_attn.q_b_proj.weight": (heads * (nope + rope), ql),
            b + "self_attn.kv_a_proj_with_mqa.weight": (kvl + rope, H),
            b + "self_attn.kv_a_layernorm.weight": (kvl,),
            b + "self_attn.kv_b_proj.weight": (heads * (nope + vd), kvl),
            b + "self_attn.o_proj.weight": (H, heads * vd),
        })
        if hc_tensors:
            for k in ("attn", "ffn"):
                s.update({b + f"{k}_hc.hc_fn": (hcv, H * hc), b + f"{k}_hc.hc_base": (hcv,),
                          b + f"{k}_hc.hc_scale": (3,)})
    for i in range(L):
        layer(i)
        b = f"model.layers.{i}."
        if i < cfg["first_k_dense_replace"]:
            s.update({b + "mlp.gate_proj.weight": (ff, H), b + "mlp.up_proj.weight": (ff, H),
                      b + "mlp.down_proj.weight": (H, ff)})
        else:
            s.update({b + "mlp.gate.weight": (ne, H), b + "mlp.gate.e_score_correction_bias": (ne,)})
            for r in ("gate", "up", "down"):
                s[b + f"mlp.shared_experts.{r}_proj.weight"] = (mff, H) if r != "down" else (H, mff)
                for j in range(ne):
                    s[b + f"mlp.experts.{j}.{r}_proj.weight"] = (mff, H) if r != "down" else (H, mff)
    b = f"model.layers.{L}."
    layer(L)
    s.update({
        b + "mlp.gate.weight": (ne, H), b + "mlp.gate.e_score_correction_bias": (ne,),
        b + "eh_proj.weight": (H, 2 * H), b + "enorm.weight": (H,), b + "hnorm.weight": (H,),
        b + "shared_head.head.weight": (V, H), b + "shared_head.norm.weight": (H,),
        b + "embed_tokens.weight": (V, H),
    })
    for r in ("gate", "up", "down"):
        s[b + f"mlp.shared_experts.{r}_proj.weight"] = (mff, H) if r != "down" else (H, mff)
        for j in range(ne):
            s[b + f"mlp.experts.{j}.{r}_proj.weight"] = (mff, H) if r != "down" else (H, mff)
    # the checkpoint ships no hyper-connections on the MTP block
    for k in ("attn", "ffn"):
        for n in ("hc_fn", "hc_base", "hc_scale"):
            s.pop(b + f"{k}_{n}", None)
    return s


class PlanTests(unittest.TestCase):
    def setUp(self):
        self.cfg = config()
        self.shapes = source_shapes(self.cfg)
        self.targets = X.tensor_targets(self.cfg)
        self.plan = {t.name: X.target_shape(t, self.shapes, self.cfg) for t in self.targets}

    def test_the_full_plan_is_the_official_977(self):
        self.assertEqual(len(self.targets), 977)
        self.assertEqual(len(self.plan), 977)

    def test_the_key_shapes_match_the_official_file(self):
        self.assertEqual(self.plan["token_embd.weight"], (3584, 131072))
        self.assertEqual(self.plan["output.weight"], (3584, 131072))
        self.assertEqual(self.plan["output_norm.weight"], (3584,))
        self.assertEqual(self.plan["blk.0.attn_q_a.weight"], (3584, 768))
        self.assertEqual(self.plan["blk.0.attn_kv_a_mqa.weight"], (3584, 576))
        self.assertEqual(self.plan["blk.0.attn_k_b.weight"], (128, 512, 32))
        self.assertEqual(self.plan["blk.0.attn_v_b.weight"], (512, 128, 32))
        self.assertEqual(self.plan["blk.0.attn_output.weight"], (4096, 3584))
        self.assertEqual(self.plan["blk.0.ffn_down.weight"], (9216, 3584))
        self.assertEqual(self.plan["blk.0.hc_attn_fn.weight"], (14336, 24))
        self.assertEqual(self.plan["blk.0.hc_attn_base.weight"], (24,))
        self.assertEqual(self.plan["blk.0.hc_attn_scale.weight"], (3,))
        self.assertEqual(self.plan["blk.2.ffn_gate_exps.weight"], (3584, 1024, 64))
        self.assertEqual(self.plan["blk.2.ffn_down_exps.weight"], (1024, 3584, 64))
        self.assertEqual(self.plan["blk.2.ffn_gate_inp.weight"], (3584, 64))
        self.assertEqual(self.plan["blk.40.nextn.eh_proj.weight"], (7168, 3584))
        self.assertEqual(self.plan["blk.40.nextn.embed_tokens.weight"], (3584, 131072))
        self.assertNotIn("blk.40.hc_attn_fn.weight", self.plan)

    def test_a_partial_plan_keeps_the_head_and_the_first_blocks(self):
        part = X.tensor_targets(self.cfg, layers=2)
        names = {t.name for t in part}
        self.assertIn("token_embd.weight", names)
        self.assertIn("blk.1.ffn_down.weight", names)
        self.assertNotIn("blk.2.ffn_gate_exps.weight", names)
        self.assertNotIn("blk.40.nextn.eh_proj.weight", names)

    def test_the_type_policy_names_the_official_types(self):
        from _paths import add_gguf_py
        add_gguf_py()
        import gguf
        T = gguf.GGMLQuantizationType
        by = {t.name: t for t in self.targets}
        self.assertEqual(X.gguf_type_for(by["blk.0.attn_norm.weight"], "q6_k", gguf), T.F32)
        self.assertEqual(X.gguf_type_for(by["blk.0.hc_attn_fn.weight"], "q6_k", gguf), T.F16)
        self.assertEqual(X.gguf_type_for(by["blk.0.attn_k_b.weight"], "q6_k", gguf), T.Q8_0)
        self.assertEqual(X.gguf_type_for(by["blk.0.attn_q_a.weight"], "q6_k", gguf), T.Q6_K)
        self.assertEqual(X.gguf_type_for(by["blk.0.attn_q_a.weight"], "q4_k", gguf), T.Q4_K)
        self.assertEqual(X.gguf_type_for(by["blk.0.attn_q_a.weight"], "iq4_xs", gguf), T.IQ4_XS)
        self.assertEqual(X.gguf_type_for(by["blk.0.attn_norm.weight"], "bf16", gguf), T.F32)

    def test_iq4_xs_is_an_offered_outtype_with_the_matching_file_type(self):
        from _paths import add_gguf_py
        add_gguf_py()
        import gguf
        self.assertIn("iq4_xs", X.OUTTYPES)
        entries = X.metadata_entries(self.cfg, {}, "iq4_xs", "Xing4.0 29B A4B IQ4_XS", "Xing4.0", "29B-A4B", "",
                                     gguf)
        kv = {k: v for k, v, _, _ in entries}
        self.assertEqual(kv["general.file_type"], int(gguf.LlamaFileType.MOSTLY_IQ4_XS))

    def test_the_metadata_is_the_official_set(self):
        from _paths import add_gguf_py
        add_gguf_py()
        import gguf
        entries = X.metadata_entries(self.cfg, {"temperature": 1.0, "top_p": 0.95, "repetition_penalty": 1.05},
                                     "q6_k", "Xing4.0 29B A4B 1013", "Xing4.0", "29B-A4B", "1013", gguf)
        kv = {k: v for k, v, _, _ in entries}
        self.assertEqual(kv["general.architecture"], "xing4_0")
        self.assertEqual(kv["general.file_type"], 18)
        self.assertEqual(kv["xing4_0.attention.key_length"], 576)
        self.assertEqual(kv["xing4_0.attention.key_length_mla"], 192)
        self.assertEqual(kv["xing4_0.attention.value_length"], 512)
        self.assertEqual(kv["xing4_0.attention.value_length_mla"], 128)
        self.assertEqual(kv["xing4_0.attention.head_count_kv"], 1)
        self.assertEqual(kv["xing4_0.block_count"], 41)
        self.assertEqual(kv["xing4_0.expert_gating_func"], 2)
        self.assertEqual(kv["xing4_0.leading_dense_block_count"], 2)
        self.assertEqual(kv["xing4_0.rope.scaling.original_context_length"], 4096)
        self.assertAlmostEqual(kv["xing4_0.rope.scaling.yarn_log_multiplier"], 0.1, places=7)
        self.assertAlmostEqual(kv["xing4_0.attention.layer_norm_rms_epsilon"], 1e-6, places=12)

    def test_read_config_refuses_another_family(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            (p / "config.json").write_text(json.dumps({**self.cfg, "model_type": "qwen3"}), encoding="utf-8")
            with self.assertRaises(SystemExit):
                X.read_config(p)


if __name__ == "__main__":
    unittest.main()
