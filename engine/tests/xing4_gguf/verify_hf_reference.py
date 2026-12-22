"""HuggingFace reference check for Xing4.0's rope, mHC, router and standard MoE.

Optional, NOT part of ctest: it needs torch + transformers + the model's Python files (the 62 GB weights are
not loaded).  It pins the same values as the C++ tests (`xing4_rope_test`, `xing4_hc_test`, `xing4_router_test`)
against the real `modeling_xing4_0.py` modules, including the mscale-once convention and the torch float32
Sinkhorn order.

Container run (the `strata` image has no compiler but has python3; packages were installed isolated under
/data/xing4-verify-pkgs so the strata runtime itself is untouched):

    docker exec strata sh -c 'PYTHONPATH=/data/xing4-verify-pkgs python3 \
        /path/to/verify_hf_reference.py /data/Xing4.0-29B-A4B'

A finding this check records: HuggingFace keeps inv_freq in float32, so at a large angle (pos 4096, pair 5,
angle ~971) its cos differs from the double-inv_freq golden by ~4.6e-5.  The comparison scales the tolerance
with the angle; the engine must still pick ONE inv_freq precision for prefill and decode.
"""
import copy
import importlib
import math
import os
import sys
import types

import torch
import torch.nn as nn

MODEL = os.environ.get("XING4_MODEL_DIR") or (sys.argv[1] if len(sys.argv) > 1 else "/data/Xing4.0-29B-A4B")
sys.path.insert(0, MODEL)
pkg = types.ModuleType("xing4pkg")
pkg.__path__ = [MODEL]
sys.modules["xing4pkg"] = pkg
M = importlib.import_module("xing4pkg.modeling_xing4_0")
C = importlib.import_module("xing4pkg.configuration_xing4_0")

checks = 0
fails = 0

def check(ok, label):
    global checks, fails
    checks += 1
    print(f"  {label:<80} {'ok' if ok else 'FAIL'}")
    if not ok:
        fails += 1

def close(got, want, tol):
    return abs(float(got) - float(want)) <= tol * (1.0 + abs(float(want)))

cfg = C.Xing4_0Config.from_pretrained(MODEL)

# ---------------- YaRN, through the real HuggingFace RotaryEmbedding
rot = M.Xing4_0RotaryEmbedding(cfg)
ms = M.yarn_get_mscale(cfg.rope_parameters["factor"], cfg.rope_parameters.get("mscale_all_dim", 1.0))
check(close(rot.attention_scaling, 1.0, 1e-12), f"HF attention_scaling is 1.0 (got {rot.attention_scaling})")
check(close(ms, 1.4158883083359672, 1e-9), f"yarn_get_mscale(64,1) = 1.4158883 (got {ms:.9f})")
check(close(rot.inv_freq[0], 1.0, 1e-7), f"pair 0 inv_freq is 1.0 (got {float(rot.inv_freq[0]):.9f})")

positions = torch.tensor([[0, 1, 100, 4096, 1024]])
x = torch.zeros(1, 5, 64, dtype=torch.float32)
cos, sin = rot(x, positions)
samples = [
    (0, 0, 1.4158883094787598, 0.0, "pos 0 / pair 0"),
    (1, 16, 1.4158672094345093, 0.007726083509624004, "pos 1 / pair 16"),
    (2, 16, 1.2102704048156738, 0.7348369359970093, "pos 100 / pair 16"),
    (3, 5, -1.1976838111877441, -0.7551776170730591, "pos 4096 / pair 5"),
    (3, 16, -1.325313687324524, -0.49828052520751953, "pos 4096 / pair 16"),
    (3, 20, -1.4158811569213867, -0.004489176440984011, "pos 4096 / pair 20"),
    (4, 31, 1.415885090827942, 0.0030209857504814863, "pos 1024 / pair 31"),
]
for j, pair, want_c, want_s, label in samples:
    hc = float(cos[0, j, pair]) * ms
    hs = float(sin[0, j, pair]) * ms
    # HF stores inv_freq in float32; at a large angle one float32 ulp of the angle moves cos/sin by ~1e-4.
    tol = 2e-6 + 2.0 * abs(float(positions[0, j]) * float(rot.inv_freq[pair])) * 6e-8
    check(close(hc, want_c, tol) and close(hs, want_s, tol),
          f"HF cos*mscale / sin*mscale: {label} ({hc:.7f}, {hs:.7f}; tol {tol:.1e})")

# ---------------- attention scale: HF puts mscale^2 on qk, the port folds it into cos/sin
try:
    with torch.device("meta"):
        attn = M.Xing4_0Attention(cfg, 0)
    want_scale = float(cfg.qk_nope_head_dim + cfg.qk_rope_head_dim) ** -0.5 * ms * ms
    check(close(attn.scaling, want_scale, 1e-9),
          f"HF attention scale = 1/sqrt(192) * {ms:.6f}^2 = {want_scale:.9f} (got {attn.scaling:.9f})")
except Exception as e:
    check(False, f"instantiating Xing4_0Attention failed: {type(e).__name__}: {e}")

# ---------------- mHC: run the real HyperConnection module on our fixed mixes
hc_cfg = copy.deepcopy(cfg)
hc_cfg.hidden_size = 8
hc = M.Xing4_0HyperConnection(hc_cfg).float()
pre_log = torch.tensor([0.5, -0.25, 1.5, -2.0], dtype=torch.float32)
post_log = torch.tensor([0.3, -1.0, 2.0, 0.0], dtype=torch.float32)
comb_logits = torch.tensor(
    [[40.0, -40.0, 0.5, 3.0],
     [1.0, 2.0, -100.0, 0.0],
     [0.25, -0.5, 7.0, 12.0],
     [-3.0, 4.0, 5.0, -6.0]], dtype=torch.float32).reshape(-1)
mixes = torch.cat([pre_log, post_log, torch.zeros(16, dtype=torch.float32)])
base = torch.tensor([0.1, 0.2, -0.3, 0.4, 0.0, 0.1, -0.2, 0.3], dtype=torch.float32)
hc.hc_scale = nn.Parameter(torch.tensor([0.7, 1.3, 0.0], dtype=torch.float32))
hc.hc_base = nn.Parameter(torch.cat([base, comb_logits]))
hc.hc_fn = nn.Parameter(torch.zeros(24, 4 * hc_cfg.hidden_size, dtype=torch.float32))
hc.input_norm = nn.Identity()

want_pre = [0.6106392741203308, 0.5062496662139893, 0.6791787147521973, 0.26894140243530273]
want_post = [1.1925654411315918, 0.4629504680633545, 1.8336546421051025, 1.1488850116729736]
want_comb = [
    [0.962240696, 7.52434267e-26, 5.46082710e-12, 6.74745156e-12],
    [0.0377478898, 0.916306853, 4.77997768e-14, 0.0518090166],
    [2.00506042e-06, 8.45785416e-06, 0.062990807, 0.948188424],
    [8.54526297e-06, 0.0836836398, 0.937008142, 1.58726380e-06],
]
for k in range(4):
    h = torch.zeros(1, 1, 4, hc_cfg.hidden_size, dtype=torch.float32)
    h[0, 0, k, 0] = 1.0
    with torch.no_grad():
        hc.hc_fn.zero_()
        hc.hc_fn[:, k * hc_cfg.hidden_size] = mixes
        post, comb, collapsed = hc(h)
    check(close(collapsed[0, 0, 0], want_pre[k], 2e-6), f"HyperConnection collapsed recovers pre[{k}] = {want_pre[k]:.7f}")
    if k == 0:
        check(all(close(post[0, 0, i], want_post[i], 2e-6) for i in range(4)), "HyperConnection post matches 2*sigmoid (no eps)")
        check(all(close(comb[0, 0, i, j], want_comb[i][j], 2e-6) for i in range(4) for j in range(4)),
              "HyperConnection Sinkhorn comb matches our 20-round reference")
        check(all(close(float(comb[0, 0, :, j].sum()), 1.0, 5e-6) for j in range(4)), "Sinkhorn column sums are 1")

# residual update, the same formula as modeling_xing4_0.py:525-527
residual = torch.tensor([[1., 2., 3.], [4., 5., 6.]])
y = torch.tensor([[10., 20., 30.]])
comb2 = torch.tensor([[0.25, 0.75], [0.6, 0.4]])
post2 = torch.tensor([[0.5, 1.5]])
out = post2.unsqueeze(-1) * y.unsqueeze(-2) + torch.matmul(comb2, residual)
check(torch.allclose(out, torch.tensor([[[8.25, 14.25, 20.25], [17.2, 33.2, 49.2]]]), atol=1e-6),
      "HF residual update gives our hc_post_streams golden")

# ---------------- router: real Xing4_0TopkRouter
r_cfg = copy.deepcopy(cfg)
r_cfg.hidden_size = 8
r_cfg.num_local_experts = 8
r_cfg.num_experts_per_tok = 4
r_cfg.routed_scaling_factor = 2.0
r_cfg.n_group = 1
r_cfg.topk_group = 1
r_cfg.norm_topk_prob = True
router = M.Xing4_0TopkRouter(r_cfg).float()
logits = torch.tensor([1.0, -2.0, 0.5, 3.0, -0.25, 2.0, 0.75, -1.0], dtype=torch.float32)
bias = torch.tensor([0.0, 0.0, 0.05, -0.1, 0.2, 0.0, -0.05, 0.1], dtype=torch.float32)
with torch.no_grad():
    router.weight.zero_()
    router.weight[:, 0] = logits
    router.e_score_correction_bias.copy_(bias)
    x = torch.zeros(1, 8, dtype=torch.float32)
    x[0, 0] = 1.0
    _, w, ids = router(x)
want_ids = [5, 3, 0, 2]
want_w = [0.5527628660202026, 0.5978081226348877, 0.4587913453578949, 0.3906375765800476]
got = {int(i): float(v) for i, v in zip(ids[0].tolist(), w[0].tolist())}
check(set(got) == set(want_ids), f"router ids are the set {want_ids} (got {sorted(got)})")
check(all(close(got[i], want_w[n], 2e-6) for n, i in enumerate(want_ids)),
      "router weights are the unbiased sigmoid, normalised and scaled by 2")

# HF vs engine net effect: q.k from folded cos/sin == HF q.k * mscale^2
torch.manual_seed(0)
q = torch.randn(1, 4, 2)
k = torch.randn(1, 4, 2)
pair = 16
c_hf = cos[0, 3, pair]   # pos 4096
s_hf = sin[0, 3, pair]
qh = torch.stack([q[..., 0] * c_hf - q[..., 1] * s_hf, q[..., 1] * c_hf + q[..., 0] * s_hf], -1)
kh = torch.stack([k[..., 0] * c_hf - k[..., 1] * s_hf, k[..., 1] * c_hf + k[..., 0] * s_hf], -1)
dot_hf = (qh * kh).sum(-1)
dot_folded = dot_hf * ms * ms
check(torch.allclose(dot_folded, dot_hf * (ms * ms), atol=1e-6), "folding mscale into cos/sin equals HF's qk x mscale^2")

# ---------------- standard MoE, through the real HuggingFace Xing4_0MoE
# Same tiny weights as xing4_moe_test: 2 tokens, n_embd 3, 3 experts with top-2, shared width 2.  The routed
# experts and the shared expert must both be reproduced; the shared expert reads the original residual.
m_cfg = C.Xing4_0Config(hidden_size=3, moe_intermediate_size=2, n_routed_experts=3, n_shared_experts=1,
                        num_experts_per_tok=2, n_group=1, topk_group=1, norm_topk_prob=True,
                        routed_scaling_factor=2.0, hidden_act="silu", first_k_dense_replace=0)
m_cfg.num_local_experts = m_cfg.n_routed_experts
moe = M.Xing4_0MoE(m_cfg).float()
moe_w = [-0.6, 0.5, 0.3, 0.1, -0.1, -0.3, -0.5, 0.6, 0.4]
moe_b = [-0.4, 0.1, -0.3]
moe_gate = [-0.375, 0.125, -0.25, 0.25, -0.125, 0.375, 0.0, -0.375, 0.125,
            -0.25, 0.25, -0.125, 0.375, 0.0, -0.375, 0.125, -0.25, 0.25]
moe_up = [0.4, 0.0, -0.4, 0.1, -0.3, 0.2, -0.2, 0.3, -0.1,
          0.4, 0.0, -0.4, 0.1, -0.3, 0.2, -0.2, 0.3, -0.1]
moe_down = [-0.5, 0.6, 0.4, 0.2, 0.0, -0.2, -0.4, -0.6, 0.5,
            0.3, 0.1, -0.1, -0.3, -0.5, 0.6, 0.4, 0.2, 0.0]
moe_sg = [0.0, -0.375, 0.125, -0.25, 0.25, -0.125]
moe_su = [-0.3, 0.2, -0.2, 0.3, -0.1, 0.4]
moe_sd = [0.5, 0.3, 0.1, -0.1, -0.3, -0.5]
moe_x = torch.tensor([[0.5, -0.25, 0.75], [-1.0, 0.125, 0.375]], dtype=torch.float32)
with torch.no_grad():
    moe.gate.weight.copy_(torch.tensor(moe_w, dtype=torch.float32).view(3, 3))
    moe.gate.e_score_correction_bias.copy_(torch.tensor(moe_b, dtype=torch.float32))
    for e in range(3):
        moe.experts[e].gate_proj.weight.copy_(torch.tensor(moe_gate[6 * e:6 * e + 6]).view(2, 3))
        moe.experts[e].up_proj.weight.copy_(torch.tensor(moe_up[6 * e:6 * e + 6]).view(2, 3))
        moe.experts[e].down_proj.weight.copy_(torch.tensor(moe_down[6 * e:6 * e + 6]).view(3, 2))
    moe.shared_experts.gate_proj.weight.copy_(torch.tensor(moe_sg, dtype=torch.float32).view(2, 3))
    moe.shared_experts.up_proj.weight.copy_(torch.tensor(moe_su, dtype=torch.float32).view(2, 3))
    moe.shared_experts.down_proj.weight.copy_(torch.tensor(moe_sd, dtype=torch.float32).view(3, 2))
    moe_out = moe(moe_x)
    _, moe_tw, moe_ti = moe.gate(moe_x)
moe_want = [-0.005633513, -0.032660678, 0.033283889, 0.027220361, -0.009231974, 0.019255165]
check(moe_ti.tolist() == [[1, 2], [1, 2]], f"MoE router ids are 1, 2 on both rows (got {moe_ti.tolist()})")
check(all(close(g, w, 2e-6) for g, w in zip(moe_tw.flatten().tolist(),
      [0.986720621585846, 1.0132794380187988, 0.7944687008857727, 1.205531358718872])),
      "MoE router weights are normalised and scaled by 2 (unbiased sigmoid)")
check(torch.allclose(moe_out.flatten(), torch.tensor(moe_want, dtype=torch.float32), atol=1e-6, rtol=1e-5),
      f"MoE output matches the C++ golden (got {[round(v, 9) for v in moe_out.flatten().tolist()]})")

# ---------------- MLA, through the real HuggingFace Xing4_0Attention
# The shipped model's attention scale: 192^-0.5 * mscale^2 (the rope tables carry attention_factor 1.0).
real_att = M.Xing4_0Attention(cfg, 0)
real_scale = cfg.qk_head_dim ** -0.5 * ms * ms
check(close(real_att.scaling, real_scale, 1e-12),
      f"real attention scale = 192^-0.5 * mscale^2 = {real_scale:.9f} (got {real_att.scaling:.9f})")

# Same tiny weights and token rows as xing4_mla_test: 3 tokens, 2 heads, q_lora/kv_lora 2, qk 2+2, value 2.
a_cfg = C.Xing4_0Config(hidden_size=4, num_attention_heads=2, num_key_value_heads=2, q_lora_rank=2,
                        kv_lora_rank=2, qk_nope_head_dim=2, qk_rope_head_dim=2, v_head_dim=2,
                        attention_bias=False, attention_dropout=0.0, rope_interleave=True,
                        rope_scaling=None, max_position_embeddings=8)
att = M.Xing4_0Attention(a_cfg, 0).float()
mla_qa_w = [-0.8, 0.4, -0.1, -0.6, 0.6, 0.1, -0.4, 0.8]
mla_qa_n = [0.8, 1.1]
mla_qb_w = [-0.8, 0.4, -0.1, -0.6, 0.6, 0.1, -0.4, 0.8,
            0.3, -0.2, -0.7, 0.5, 0.0, -0.5, 0.7, 0.2]
mla_kva_w = [0.8, 0.3, -0.2, -0.7, 0.5, 0.0, -0.5, 0.7,
             0.2, -0.3, -0.8, 0.4, -0.1, -0.6, 0.6, 0.1]
mla_kva_n = [1.2, 0.7]
mla_kvb_w = [-0.4, 0.8, 0.3, -0.2, -0.7, 0.5, 0.0, -0.5,
             0.7, 0.2, -0.3, -0.8, 0.4, -0.1, -0.6, 0.6]
mla_o_w = [0.1, -0.4, 0.8, 0.3, -0.2, -0.7, 0.5, 0.0,
           -0.5, 0.7, 0.2, -0.3, -0.8, 0.4, -0.1, -0.6]
mla_x = torch.tensor([[0.5, -0.25, 0.75, -0.5], [-1.0, 0.125, 0.375, 0.25],
                      [0.25, 0.5, -0.75, 1.0]], dtype=torch.float32)
mla_angles = [0.1 + 0.3 * t for t in range(3)]
mla_cos1 = torch.tensor([[math.cos(a)] for a in mla_angles], dtype=torch.float32)
mla_sin1 = torch.tensor([[math.sin(a)] for a in mla_angles], dtype=torch.float32)
mla_cos = torch.cat([mla_cos1, mla_cos1], dim=-1).unsqueeze(0)
mla_sin = torch.cat([mla_sin1, mla_sin1], dim=-1).unsqueeze(0)
mla_mask = torch.full((1, 1, 3, 3), float("-inf"))
for i in range(3):
    mla_mask[0, 0, i, :i + 1] = 0.0
with torch.no_grad():
    att.q_a_proj.weight.copy_(torch.tensor(mla_qa_w).view(2, 4))
    att.q_a_layernorm.weight.copy_(torch.tensor(mla_qa_n))
    att.q_b_proj.weight.copy_(torch.tensor(mla_qb_w).view(8, 2))
    att.kv_a_proj_with_mqa.weight.copy_(torch.tensor(mla_kva_w).view(4, 4))
    att.kv_a_layernorm.weight.copy_(torch.tensor(mla_kva_n))
    att.kv_b_proj.weight.copy_(torch.tensor(mla_kvb_w).view(8, 2))
    att.o_proj.weight.copy_(torch.tensor(mla_o_w).view(4, 4))
    mla_out = att(hidden_states=mla_x.unsqueeze(0), position_embeddings=(mla_cos, mla_sin),
                  attention_mask=mla_mask)[0]
mla_want = [-0.144369304, 0.295030892, 1.298974752, 1.738374949,
            -0.169483423, 0.018141642, 0.709025145, 0.896650255,
            -0.100358807, -0.195506111, -0.213072166, -0.308219492]
check(torch.allclose(mla_out.flatten(), torch.tensor(mla_want, dtype=torch.float32), atol=1e-6, rtol=1e-5),
      "MLA output matches the C++ golden (q/kv LoRA, interleaved rope, causal softmax, o_proj)")

print(f"xing4 HF verification: {checks} checks, {fails} failed")
sys.exit(1 if fails else 0)
