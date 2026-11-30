#!/usr/bin/env python3
"""dfly_pack_check.py FILE.strata DUMPDIR PACK_DIR [first] [count] - the hand-off pack's OWN drafter (python_golden_ref/ling32_squant_dfly_drafter.py, LingDFlyDrafter, torch, the
S4_K weights dequantised) fed with the real target taps of a dump (strata-ling32 --spec dfly --dump-taps), teacher forced on the dumped token sequence: per-slot top-1 accuracy of the
pack's drafter over the FULL vocabulary (its own lm_head logits), and over the engine's candidate set (screen head top-64 rescored); plus the maximum difference between the pack's
backbone output and this repo's float64 reference (ling32_dflyref.py), which the C++ engine matches to 1e-7.
Usage: python -I -B dfly_pack_check.py FILE.strata DIR PACK_DIR [first_pos] [n_pos]"""
import importlib.util
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ling32_dflyref as R
import ling32_pyref as P


def main():
    path, d, pack = sys.argv[1:4]
    first = int(sys.argv[4]) if len(sys.argv) > 4 else 35
    count = int(sys.argv[5]) if len(sys.argv) > 5 else 20
    spec = importlib.util.spec_from_file_location("pack_dfly", os.path.join(pack, "ling32_squant_dfly_drafter.py"))
    D = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(D)
    ref = R.DflyRef(path)
    f = ref.f
    T = lambda n, sec=1: torch.from_numpy(f.tensor(n, sec).astype(np.float32))
    m = D.LingDFlyDrafter()
    p = "model.dfly."
    with torch.no_grad():
        m.fc_proj.weight.copy_(T(p + "fc_proj.weight")); m.fc_proj.bias.copy_(T(p + "fc_proj.bias")); m.w_fuse.copy_(T(p + "w_fuse"))
        for i in range(5):
            m.cond_norms[i].copy_(T(p + f"cond_norms.{i}.weight"))
        m.enorm.copy_(T(p + "enorm.weight")); m.hnorm.copy_(T(p + "hnorm.weight")); m.eh_proj.weight.copy_(T(p + "eh_proj.weight")); m.slot_pos_emb.copy_(T(p + "slot_pos_emb"))
        for i, blk in enumerate(m.layers):
            q = p + f"layers.{i}."
            blk.input_layernorm.copy_(T(q + "input_layernorm.weight")); blk.cond_proj.weight.copy_(T(q + "cond_proj.weight")); blk.q_proj.weight.copy_(T(q + "q_proj.weight"))
            blk.kv_a_proj_with_mqa.weight.copy_(T(q + "kv_a_proj_with_mqa.weight")); blk.kv_a_layernorm.copy_(T(q + "kv_a_layernorm.weight")); blk.kv_b_proj.weight.copy_(T(q + "kv_b_proj.weight"))
            blk.g_proj.weight.copy_(T(q + "g_proj.weight")); blk.dense.weight.copy_(T(q + "dense.weight")); blk.post_attention_layernorm.copy_(T(q + "post_attention_layernorm.weight"))
            blk.gate_proj.weight.copy_(T(q + "gate_proj.weight")); blk.up_proj.weight.copy_(T(q + "up_proj.weight")); blk.down_proj.weight.copy_(T(q + "down_proj.weight"))
        m.hc_z_norm.copy_(T(p + "hc_z_norm.weight")); m.hc_e_norm.copy_(T(p + "hc_e_norm.weight")); m.hc_gate_proj.weight.copy_(T(p + "hc_gate_proj.weight"))
        m.hc_up_proj.weight.copy_(T(p + "hc_up_proj.weight")); m.hc_down_proj.weight.copy_(T(p + "hc_down_proj.weight")); m.final_norm.copy_(T(p + "final_norm.weight"))
        m.conf_proj.weight.copy_(T(p + "conf_proj.weight")); m.conf_proj.bias.copy_(T(p + "conf_proj.bias"))
    m.eval()
    ids = np.fromfile(f"{d}/ids.i32", np.int32)
    Tn = len(ids)
    nt, Dm = ref.nt, ref.D
    taps = np.fromfile(f"{d}/taps.f32", np.float32).reshape(Tn, nt, Dm)
    hfin = np.fromfile(f"{d}/hfin.f32", np.float32).reshape(Tn, Dm)
    print("decoding the embedding table and lm_head (S8_K) ...", flush=True)
    emb = torch.from_numpy(f.tensor("model.word_embeddings.weight").astype(np.float32))
    head = torch.from_numpy(f.tensor("lm_head.weight").astype(np.float32))
    B = ref.B
    positions = list(range(first, min(Tn - B - 3, first + count)))
    hit_full = np.zeros(B); hit_cand = np.zeros(B); maxdiff = 0.0
    for pos in positions:
        lo = max(0, pos + 1 - 64)
        tp = torch.from_numpy(taps[lo:pos + 1])[None]
        with torch.no_grad():
            z = m.forward_parallel_backbone(tp, torch.from_numpy(hfin[pos])[None], emb[ids[pos + 1]][None])      # [1, B, D]
            pred = torch.stack([emb[int(ids[pos + 1 + k])] for k in range(B)])[None]
            h, conf = m.apply_hidden_correction(z, pred)
            logits = h[0] @ head.T                                                                              # [B, V]
        zr = ref.backbone(taps[lo:pos + 1].astype(np.float64), hfin[pos].astype(np.float64), emb[ids[pos + 1]].numpy().astype(np.float64))
        maxdiff = max(maxdiff, float(np.abs(z[0].numpy() - zr).max() / np.abs(zr).max()))
        scr = ref.screen_logits(h[0].numpy().astype(np.float64))
        for k in range(B):
            want = int(ids[pos + 2 + k])
            hit_full[k] += int(logits[k].argmax()) == want
            cand = np.argsort(-scr[k], kind="stable")[:64]
            gid = ref.screen_ids[cand]
            ex = logits[k][torch.from_numpy(gid.astype(np.int64))]
            hit_cand[k] += int(gid[int(ex.argmax())]) == want
    n = len(positions)
    print(f"{n} positions; pack backbone vs repo float64 reference: max relative difference {maxdiff:.2e}")
    print("pack drafter, full-vocab argmax, per-slot top-1 vs the true continuation: " + " ".join(f"{x/n:.2f}" for x in hit_full))
    print("pack drafter, screen top-64 rescored (engine's rule):                    " + " ".join(f"{x/n:.2f}" for x in hit_cand))


main()
