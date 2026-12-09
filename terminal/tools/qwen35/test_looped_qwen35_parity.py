#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
from dataclasses import dataclass
import json
import math
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np


GGUF_TYPE_UINT32 = 4
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9

GGML_TYPE_F32 = 0
GGML_TYPE_Q8_0 = 8
K_GEMM_T = 8
PROMPT_IDS = [5, 21, 67, 104, 155, 230, 14, 311, 77, 409, 58, 199]


@dataclass(frozen=True)
class MechanismCase:
    name: str
    mutate: Callable[..., None]
    tol: float
    seed_gdn_state: bool = False


def _gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _gguf_kv(key: str, vtype: int, payload: bytes) -> bytes:
    return _gguf_str(key) + struct.pack("<I", vtype) + payload


def quantize_exact_q8_0(rows: int, cols: int, rng: np.random.Generator, scale_pow2: int = -9) -> Tuple[np.ndarray, bytes]:
    assert cols % 32 == 0
    d_f16 = np.float16(2.0 ** scale_pow2)
    d_f32 = np.float32(d_f16)
    qs = rng.integers(-36, 37, size=(rows, cols // 32, 32), dtype=np.int8)
    f32 = (qs.astype(np.float32) * d_f32).reshape(rows, cols)
    scales = np.full((rows, cols // 32, 1), d_f16, dtype="<f2").view(np.uint8)
    packed = np.concatenate([scales, qs.view(np.uint8)], axis=-1).tobytes()
    assert len(packed) == rows * (cols // 32) * 34
    return f32, packed


def pack_existing_exact_q8_0(f32: np.ndarray, scale_pow2: int = -9) -> bytes:
    rows, cols = f32.shape
    assert cols % 32 == 0
    d_f16 = np.float16(2.0 ** scale_pow2)
    d_f32 = float(np.float32(d_f16))
    q_arr = np.rint(f32 / d_f32).astype(np.int64)
    assert np.max(np.abs(q_arr)) <= 127, f"overflow in exact Q8_0 pack: max={np.max(np.abs(q_arr))}"
    recon = q_arr.astype(np.float32) * np.float32(d_f32)
    assert np.array_equal(recon, f32), "non-exact dyadic Q8_0 value"
    qs = q_arr.astype(np.int8).reshape(rows, cols // 32, 32)
    scales = np.full((rows, cols // 32, 1), d_f16, dtype="<f2").view(np.uint8)
    return np.concatenate([scales, qs.view(np.uint8)], axis=-1).tobytes()


def write_gguf(path: Path, kvs: List[bytes], tensors: List[Tuple[str, List[int], int, bytes]]) -> None:
    align = 32
    header = bytearray()
    header += b"GGUF"
    header += struct.pack("<IQQ", 3, len(tensors), len(kvs))
    for kv in kvs:
        header += kv

    cur_off = 0
    entries: List[Tuple[str, List[int], int, int, bytes]] = []
    for name, dims, ggml_type, raw in tensors:
        cur_off = (cur_off + align - 1) // align * align
        entries.append((name, dims, ggml_type, cur_off, raw))
        cur_off += len(raw)

    for name, dims, ggml_type, off, _ in entries:
        header += _gguf_str(name)
        header += struct.pack("<I", len(dims))
        for d in dims:
            header += struct.pack("<Q", d)
        header += struct.pack("<IQ", ggml_type, off)

    header += b"\x00" * ((-len(header)) % align)
    with path.open("wb") as f:
        f.write(header)
        pos = 0
        for _, _, _, off, raw in entries:
            if off > pos:
                f.write(b"\x00" * (off - pos))
                pos = off
            f.write(raw)
            pos += len(raw)


def write_safetensors(path: Path, tensors: Dict[str, Tuple[str, List[int], bytes]]) -> None:
    meta: Dict[str, object] = {}
    body = bytearray()
    for name, (dtype, shape, raw) in tensors.items():
        if len(body) % 8 != 0:
            body += b"\x00" * (8 - (len(body) % 8))
        start = len(body)
        body += raw
        end = len(body)
        meta[name] = {"dtype": dtype, "shape": shape, "data_offsets": [start, end]}
    hdr = json.dumps(meta, separators=(",", ":")).encode("utf-8")
    if len(hdr) % 8 != 0:
        hdr += b" " * (8 - (len(hdr) % 8))
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(hdr)))
        f.write(hdr)
        f.write(body)


def f32_to_bf16_bytes(arr: np.ndarray) -> Tuple[np.ndarray, bytes]:
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32)
    rounding_bias = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    bf16_u16 = ((u32 + rounding_bias) >> np.uint32(16)).astype("<u2")
    exact_u32 = bf16_u16.astype(np.uint32) << np.uint32(16)
    f32_exact = exact_u32.view(np.float32).reshape(f32.shape)
    return f32_exact, bf16_u16.tobytes()


def permute_v_blocks_hf_to_gguf(x: np.ndarray, hk: int, hv: int, block: int, axis: int = 0) -> np.ndarray:
    rep = hv // hk
    out = x.copy()
    for kh in range(hk):
        for r in range(rep):
            hf_vh = kh * rep + r
            gg_vh = r * hk + kh
            s_hf = slice(hf_vh * block, (hf_vh + 1) * block)
            s_gg = slice(gg_vh * block, (gg_vh + 1) * block)
            if axis == 0:
                out[s_gg] = x[s_hf]
            elif axis == 1:
                out[:, s_gg] = x[:, s_hf]
            else:
                raise ValueError(axis)
    return out


def sim_q8_1(x: np.ndarray) -> np.ndarray:
    orig_shape = x.shape
    blks = x.astype(np.float32, copy=False).reshape(-1, 32)
    amax = np.max(np.abs(blks), axis=-1, keepdims=True)
    d = np.where(amax > 0.0, amax / np.float32(127.0), np.float32(0.0)).astype(np.float32)
    u = np.where(amax > 0.0, blks / np.where(amax > 0.0, d, np.float32(1.0)), np.float32(0.0)).astype(np.float32)
    qf = np.sign(u) * np.floor(np.abs(u) + np.float32(0.5))
    qs = np.clip(qf, -127.0, 127.0).astype(np.int8)
    d_f16 = d.astype(np.float16).astype(np.float32)
    return (qs.astype(np.float32) * d_f16).reshape(orig_shape)


def sim_f16(x: np.ndarray) -> np.ndarray:
    return x.astype(np.float16).astype(np.float32)


def prep_act(x: np.ndarray, quant_act: bool) -> np.ndarray:
    if not quant_act:
        return x.astype(np.float32, copy=False)
    return sim_f16(x) if x.shape[0] > K_GEMM_T else sim_q8_1(x)


def silu(x: np.ndarray) -> np.ndarray:
    x32 = x.astype(np.float32, copy=False)
    return x32 / (np.float32(1.0) + np.exp(-x32))


def sigmoid(x: np.ndarray) -> np.ndarray:
    x32 = x.astype(np.float32, copy=False)
    return np.float32(1.0) / (np.float32(1.0) + np.exp(-x32))


def softplus(x: np.ndarray) -> np.ndarray:
    x32 = x.astype(np.float32, copy=False)
    return np.where(x32 > 20.0, x32, np.log1p(np.exp(np.minimum(x32, 20.0)))).astype(np.float32)


def rms_norm(x: np.ndarray, w: np.ndarray, eps: float) -> np.ndarray:
    x32 = x.astype(np.float32, copy=False)
    ms = np.mean(x32 * x32, axis=-1, keepdims=True)
    return (x32 / np.sqrt(ms + np.float32(eps))) * w.astype(np.float32, copy=False)


def rms_match_fp32(src: np.ndarray, ref: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    sf = src.astype(np.float32, copy=False)
    rf = ref.astype(np.float32, copy=False)
    src_rms = np.sqrt(np.mean(sf * sf, axis=-1, keepdims=True) + np.float32(eps))
    ref_rms = np.sqrt(np.mean(rf * rf, axis=-1, keepdims=True) + np.float32(eps))
    return sf * (ref_rms / src_rms)


def apply_neox_rope(x: np.ndarray, positions: np.ndarray, n_rot: int, freq_base: float) -> np.ndarray:
    half = n_rot // 2
    p = np.arange(half, dtype=np.float32)
    inv_freq = np.float32(freq_base) ** (-2.0 * p / np.float32(n_rot))
    theta = positions.astype(np.float32)[:, None] * inv_freq[None, :]
    cs = np.cos(theta)[:, None, :]
    sn = np.sin(theta)[:, None, :]
    x0 = x[..., :half]
    x1 = x[..., half:n_rot]
    return np.concatenate([x0 * cs - x1 * sn, x0 * sn + x1 * cs, x[..., n_rot:]], axis=-1).astype(np.float32)


def clamp_slot(idx: int, n_slots: int, max_slot: Optional[int]) -> int:
    cap = n_slots - 1
    if max_slot is not None:
        cap = min(cap, max(0, int(max_slot)))
    return max(0, min(int(idx), cap))


def outlier_guarded_loopcd_hidden_ref(
    m_prev: np.ndarray,
    m_ref: np.ndarray,
    omega: float,
    rms_match_enabled: bool,
    outlier_thresh: float,
    eps: float = 1e-6,
) -> np.ndarray:
    if omega == 0.0:
        return m_prev.copy()
    mf = m_prev.astype(np.float32, copy=False)
    rf = m_ref.astype(np.float32, copy=False)
    rms = np.sqrt(np.mean(mf * mf, axis=-1, keepdims=True) + np.float32(eps))
    w = np.float32(omega)
    if outlier_thresh <= 0.0:
        h_cd = mf + w * (mf - rf)
        return rms_match_fp32(h_cd, mf, eps=eps) if rms_match_enabled else h_cd
    keep = np.abs(mf) <= (np.float32(outlier_thresh) * rms)
    delta = np.where(keep, mf - rf, np.float32(0.0))
    h_cd = mf + w * delta
    if rms_match_enabled:
        km = keep.astype(np.float32)
        cnt = np.sum(km, axis=-1, keepdims=True)
        cnt_safe = np.maximum(cnt, np.float32(1.0))
        src_ms = np.sum((h_cd * km) ** 2, axis=-1, keepdims=True) / cnt_safe
        ref_ms = np.sum((mf * km) ** 2, axis=-1, keepdims=True) / cnt_safe
        scale = np.sqrt(ref_ms + np.float32(eps)) / np.sqrt(src_ms + np.float32(eps))
        h_scaled = np.where(cnt > 0.0, h_cd * scale, h_cd)
        h_cd = np.where(keep, h_scaled, mf)
    return h_cd.astype(np.float32)


class RefModelHF:
    def __init__(self, geom: dict, base_hf: dict, ckpt_hf: dict, loop_meta: dict):
        self.g = geom
        self.b = base_hf
        self.ckpt = ckpt_hf
        self.meta = loop_meta

    def _lora_delta(
        self,
        x: np.ndarray,
        pfx: str,
        lora_alpha: float,
        p_idx: Optional[int],
        rem_idx: Optional[int],
        per_pass: bool,
        max_slot: Optional[int],
    ) -> np.ndarray | float:
        ka = f"{pfx}.lora_a"
        kb = f"{pfx}.lora_b"
        if ka not in self.ckpt:
            return 0.0
        a = self.ckpt[ka].astype(np.float32, copy=False)
        b = self.ckpt[kb].astype(np.float32, copy=False)
        rank = a.shape[0]
        scale = np.float32(lora_alpha / float(rank))
        gate = np.ones((rank,), dtype=np.float32)
        if per_pass and p_idx is not None and rem_idx is not None and f"{pfx}.pass_delta" in self.ckpt:
            pd = self.ckpt[f"{pfx}.pass_delta"].astype(np.float32, copy=False)
            rd = self.ckpt[f"{pfx}.rem_delta"].astype(np.float32, copy=False)
            pi = clamp_slot(p_idx, pd.shape[0], max_slot)
            ri = clamp_slot(rem_idx, rd.shape[0], max_slot)
            gate = gate + pd[pi] + rd[ri]
        b_eff = b * (gate * scale)[None, :]
        return (x @ a.T) @ b_eff.T

    def _run_layer_step(
        self,
        lid: int,
        slot_state: dict,
        x: np.ndarray,
        positions: np.ndarray,
        lora_pfx: Optional[str],
        lora_alpha: float,
        p_idx: Optional[int],
        rem_idx: Optional[int],
        per_pass: bool,
        max_slot: Optional[int],
        quant_act: bool,
    ) -> np.ndarray:
        g = self.g
        eps = g["eps"]
        L = self.b["layers"][lid]
        T = x.shape[0]
        h = rms_norm(x, L["attn_norm"], eps)
        h_mm = prep_act(h, quant_act)

        if not L["attn"]:
            HK, HV, D = g["ssm_k_heads"], g["ssm_v_heads"], g["ssm_state_size"]
            rep = HV // HK
            C = 2 * HK * D + HV * D
            qkv = h_mm @ L["in_proj_qkv"].T
            if lora_pfx:
                qkv = qkv + self._lora_delta(h, f"{lora_pfx}.linear_attn.in_proj_qkv", lora_alpha, p_idx, rem_idx, per_pass, max_slot)
            z = h_mm @ L["in_proj_z"].T
            a_raw = h @ L["in_proj_a"].T
            b_raw = h @ L["in_proj_b"].T
            if lora_pfx:
                a_raw = a_raw + self._lora_delta(h, f"{lora_pfx}.linear_attn.in_proj_a", lora_alpha, p_idx, rem_idx, per_pass, max_slot)
                b_raw = b_raw + self._lora_delta(h, f"{lora_pfx}.linear_attn.in_proj_b", lora_alpha, p_idx, rem_idx, per_pass, max_slot)
            gate = softplus(a_raw + L["dt_bias"]) * L["ssm_a"]
            beta = sigmoid(b_raw)

            conv_hist = slot_state["conv"]
            pad_qkv = np.concatenate([conv_hist, qkv], axis=0)
            slot_state["conv"] = pad_qkv[-3:].copy()
            conv_w = L["conv1d"]
            hc = (
                pad_qkv[0:T] * conv_w[:, 0]
                + pad_qkv[1 : T + 1] * conv_w[:, 1]
                + pad_qkv[2 : T + 2] * conv_w[:, 2]
                + pad_qkv[3 : T + 3] * conv_w[:, 3]
            )
            hc = silu(hc)
            qk_part = hc[:, : 2 * HK * D].reshape(T, 2 * HK, D)
            qk_part = qk_part / np.sqrt(np.sum(qk_part * qk_part, axis=-1, keepdims=True) + np.float32(eps))
            v_part = hc[:, 2 * HK * D :].reshape(T, HV, D)
            q_heads = qk_part[:, :HK]
            k_heads = qk_part[:, HK:]

            S = slot_state["S"]
            gdn_y = np.empty((T, HV * D), dtype=np.float32)
            inv_sqrt_d = np.float32(1.0 / math.sqrt(float(D)))
            for t in range(T):
                for vh in range(HV):
                    qh = vh // rep
                    qt = q_heads[t, qh]
                    kt = k_heads[t, qh]
                    vt = v_part[t, vh]
                    gt = np.exp(gate[t, vh])
                    bt = beta[t, vh]
                    kv_col = kt @ S[vh]
                    delta = (vt - gt * kv_col) * bt
                    S[vh] = gt * S[vh] + np.outer(kt, delta)
                    oc = (qt @ S[vh]) * inv_sqrt_d
                    scale = np.float32(1.0) / np.sqrt(np.mean(oc * oc) + np.float32(eps))
                    gdn_y[t, vh * D : (vh + 1) * D] = oc * scale * L["ssm_norm"] * silu(z[t, vh * D : (vh + 1) * D])
            y = prep_act(gdn_y, quant_act) @ L["out_proj"].T
            if lora_pfx:
                y = y + self._lora_delta(gdn_y, f"{lora_pfx}.linear_attn.out_proj", lora_alpha, p_idx, rem_idx, per_pass, max_slot)
        else:
            H, HKV, HD = g["n_head"], g["n_head_kv"], g["head_dim"]
            G = H // HKV
            qg = h_mm @ L["q_proj"].T
            kx = h_mm @ L["k_proj"].T
            vx = h_mm @ L["v_proj"].T
            if lora_pfx:
                qg = qg + self._lora_delta(h, f"{lora_pfx}.self_attn.q_proj", lora_alpha, p_idx, rem_idx, per_pass, max_slot)
                kx = kx + self._lora_delta(h, f"{lora_pfx}.self_attn.k_proj", lora_alpha, p_idx, rem_idx, per_pass, max_slot)
                vx = vx + self._lora_delta(h, f"{lora_pfx}.self_attn.v_proj", lora_alpha, p_idx, rem_idx, per_pass, max_slot)
            qg_3d = qg.reshape(T, H, 2 * HD)
            q_raw = rms_norm(qg_3d[:, :, :HD], L["q_norm"], eps)
            gate_a = qg_3d[:, :, HD:]
            k_raw = rms_norm(kx.reshape(T, HKV, HD), L["k_norm"], eps)
            q = apply_neox_rope(q_raw, positions, g["n_rot"], g["rope_base"])
            k_new = apply_neox_rope(k_raw, positions, g["n_rot"], g["rope_base"])
            v_new = vx.reshape(T, HKV, HD)

            k_all = np.concatenate([slot_state["k"], k_new], axis=0)
            v_all = np.concatenate([slot_state["v"], v_new], axis=0)
            slot_state["k"] = k_all
            slot_state["v"] = v_all
            P_len = k_all.shape[0]
            p0 = P_len - T

            if quant_act and T > K_GEMM_T:
                q_use = sim_f16(q)
                k_exp = np.repeat(sim_f16(k_all), G, axis=1)
                v_exp = np.repeat(sim_f16(v_all), G, axis=1)
            else:
                q_use = q
                k_exp = np.repeat(k_all, G, axis=1)
                v_exp = np.repeat(v_all, G, axis=1)

            scores = np.einsum("thd,shd->hts", q_use, k_exp) * np.float32(1.0 / math.sqrt(float(HD)))
            q_pos = (p0 + np.arange(T))[:, None]
            k_pos = np.arange(P_len)[None, :]
            causal = k_pos > q_pos
            scores = np.where(causal[None, :, :], np.float32(-1e30), scores)
            scores_max = np.max(scores, axis=-1, keepdims=True)
            exp_s = np.exp(scores - scores_max)
            probs = exp_s / np.sum(exp_s, axis=-1, keepdims=True)
            if quant_act and T > K_GEMM_T:
                probs = sim_f16(probs)
            att = np.einsum("hts,shd->thd", probs, v_exp) * sigmoid(gate_a)
            att_flat = att.reshape(T, H * HD)
            y = prep_act(att_flat, quant_act) @ L["o_proj"].T
            if lora_pfx:
                y = y + self._lora_delta(att_flat, f"{lora_pfx}.self_attn.o_proj", lora_alpha, p_idx, rem_idx, per_pass, max_slot)

        x = x + y
        h_post = rms_norm(x, L["post_norm"], eps)
        h_post_mm = prep_act(h_post, quant_act)
        sg = h_post_mm @ L["gate_proj"].T
        su = h_post_mm @ L["up_proj"].T
        if lora_pfx:
            sg = sg + self._lora_delta(h_post, f"{lora_pfx}.mlp.gate_proj", lora_alpha, p_idx, rem_idx, per_pass, max_slot)
            su = su + self._lora_delta(h_post, f"{lora_pfx}.mlp.up_proj", lora_alpha, p_idx, rem_idx, per_pass, max_slot)
        shh = silu(sg) * su
        sy = prep_act(shh, quant_act) @ L["down_proj"].T
        if lora_pfx:
            sy = sy + self._lora_delta(shh, f"{lora_pfx}.mlp.down_proj", lora_alpha, p_idx, rem_idx, per_pass, max_slot)
        return (x + sy).astype(np.float32)

    def forward_chunks(
        self,
        chunks: List[List[int]],
        num_passes: int = 1,
        cd_omega: float = 0.0,
        cd_ref: str = "prev",
        cd_rms_match: bool = True,
        outlier_thresh: float = 0.0,
        quant_act: bool = True,
    ) -> np.ndarray:
        g = self.g
        nl = g["n_layers"]
        eps = g["eps"]
        lc = self.meta["loop_config"]
        cs, ce = int(lc["core_start"]), int(lc["core_end"])
        core_len = ce - cs
        HK, HV, D = g["ssm_k_heads"], g["ssm_v_heads"], g["ssm_state_size"]
        C = 2 * HK * D + HV * D
        HKV, HD = g["n_head_kv"], g["head_dim"]

        state_phys = list(range(nl))
        if num_passes > 1:
            for _ in range(1, num_passes):
                state_phys.extend(range(cs, ce))
        states = []
        for phys in state_phys:
            if not self.b["layers"][phys]["attn"]:
                states.append({"conv": np.zeros((3, C), dtype=np.float32), "S": np.zeros((HV, D, D), dtype=np.float32)})
            else:
                states.append({"k": np.zeros((0, HKV, HD), dtype=np.float32), "v": np.zeros((0, HKV, HD), dtype=np.float32)})

        lora_alpha = float(lc["lora_alpha"])
        per_pass = bool(lc.get("per_pass_conditioning", True))
        t_max = self.meta.get("T_max", lc.get("T_max"))
        max_slot = max(0, int(t_max) - 2) if t_max is not None and int(t_max) >= 2 else None
        coda_layers = min(int(lc["coda_lora_layers"]), nl - ce)

        pos_cur = 0
        out_logits = []
        for chunk in chunks:
            ids = np.asarray(chunk, dtype=np.int64)
            T = len(chunk)
            positions = np.arange(pos_cur, pos_cur + T, dtype=np.int64)
            pos_cur += T
            x = self.b["token_embd"][ids].copy()

            if num_passes <= 1:
                for l in range(nl):
                    x = self._run_layer_step(l, states[l], x, positions, None, 0.0, None, None, False, None, quant_act)
            else:
                for l in range(0, cs):
                    x = self._run_layer_step(l, states[l], x, positions, None, 0.0, None, None, False, None, quant_act)
                anchor = x.copy()
                for l in range(cs, ce):
                    x = self._run_layer_step(l, states[l], x, positions, None, 0.0, None, None, False, None, quant_act)
                m0 = x.copy()
                m_prev = m0.copy()
                m_penult = m0.copy()

                for p in range(1, num_passes):
                    m_penult = m_prev.copy()
                    p_idx = p - 1
                    rem_idx = num_passes - 1 - p

                    gs = self.ckpt["workspace_entry.g_state_base"].astype(np.float32).copy()
                    gm = self.ckpt["workspace_entry.g_mix_base"].astype(np.float32).copy()
                    if per_pass and "workspace_entry.g_state_pass" in self.ckpt:
                        ns_slots = self.ckpt["workspace_entry.g_state_pass"].shape[0]
                        pi = clamp_slot(p_idx, ns_slots, max_slot)
                        ri = clamp_slot(rem_idx, ns_slots, max_slot)
                        gs = gs + self.ckpt["workspace_entry.g_state_pass"][pi] + self.ckpt["workspace_entry.g_state_rem"][ri]
                        gm = gm + self.ckpt["workspace_entry.g_mix_pass"][pi] + self.ckpt["workspace_entry.g_mix_rem"][ri]
                    ns_v = rms_norm(m_prev, self.ckpt["workspace_entry.norm_s.weight"], 1e-5)
                    na_v = rms_norm(anchor, self.ckpt["workspace_entry.norm_a.weight"], 1e-5)
                    s_hat = rms_match_fp32(ns_v, anchor, eps=1e-6)
                    cat = np.concatenate([ns_v, na_v], axis=-1)
                    delta_we = (cat @ self.ckpt["workspace_entry.entry_a"].T) @ self.ckpt["workspace_entry.entry_b"].T
                    x = anchor + np.tanh(gs) * (s_hat - anchor) + gm * delta_we

                    for i in range(core_len):
                        slot_idx = nl + (p - 1) * core_len + i
                        mpfx = f"core_steps.{i}.mixer."
                        g_m = self.ckpt[f"{mpfx}gamma"].astype(np.float32).copy()
                        dk_m = self.ckpt[f"{mpfx}delta_kappa"].astype(np.float32).copy()
                        if per_pass and f"{mpfx}gamma_pass" in self.ckpt:
                            ns_slots = self.ckpt[f"{mpfx}gamma_pass"].shape[0]
                            pi = clamp_slot(p_idx, ns_slots, max_slot)
                            ri = clamp_slot(rem_idx, ns_slots, max_slot)
                            g_m = g_m + self.ckpt[f"{mpfx}gamma_pass"][pi] + self.ckpt[f"{mpfx}gamma_rem"][ri]
                            dk_m = dk_m + self.ckpt[f"{mpfx}dkappa_pass"][pi] + self.ckpt[f"{mpfx}dkappa_rem"][ri]
                        u = rms_norm(m_prev, self.ckpt[f"{mpfx}norm.weight"], 1e-5)
                        delta_mx = (u @ self.ckpt[f"{mpfx}mix_a"].T) @ self.ckpt[f"{mpfx}mix_b"].T
                        x = x + dk_m * x + g_m * delta_mx
                        x = self._run_layer_step(
                            cs + i,
                            states[slot_idx],
                            x,
                            positions,
                            f"core_steps.{i}.layer",
                            lora_alpha,
                            p_idx,
                            rem_idx,
                            per_pass,
                            max_slot,
                            quant_act,
                        )
                    m_prev = x.copy()

                m_ref = m0 if cd_ref == "first" else m_penult
                x = outlier_guarded_loopcd_hidden_ref(m_prev, m_ref, cd_omega, cd_rms_match, outlier_thresh, eps=1e-6)

                for l in range(ce, nl):
                    cj = l - ce
                    lpfx = f"coda.{cj}" if cj < coda_layers else None
                    x = self._run_layer_step(l, states[l], x, positions, lpfx, lora_alpha, None, None, False, max_slot, quant_act)

            hn_last = rms_norm(x[-1:], self.b["output_norm"], eps)
            hn_mm = sim_q8_1(hn_last) if quant_act else hn_last
            out_logits.append((hn_mm @ self.b["output"].T)[0])
        return np.stack(out_logits, axis=0)

    def greedy_rollout(
        self,
        prompt_ids: List[int],
        steps: int,
        num_passes: int = 1,
        cd_omega: float = 0.0,
        cd_ref: str = "prev",
        cd_rms_match: bool = True,
        outlier_thresh: float = 0.0,
        quant_act: bool = True,
    ) -> List[int]:
        chunks: List[List[int]] = [list(prompt_ids)]
        out: List[int] = []
        for _ in range(steps):
            lg = self.forward_chunks(
                chunks,
                num_passes=num_passes,
                cd_omega=cd_omega,
                cd_ref=cd_ref,
                cd_rms_match=cd_rms_match,
                outlier_thresh=outlier_thresh,
                quant_act=quant_act,
            )
            nxt = int(np.argmax(lg[-1]))
            out.append(nxt)
            chunks.append([nxt])
        return out


def build_test_artifacts(tmp_dir: Path) -> Tuple[Path, Path, RefModelHF]:
    rng = np.random.default_rng(20261201)
    adapter_rng = np.random.default_rng(20261239)
    geom = {
        "n_layers": 8,
        "qsa_interval": 4,
        "n_embd": 256,
        "n_ff": 512,
        "n_head": 4,
        "n_head_kv": 2,
        "head_dim": 256,
        "n_rot": 64,
        "rope_base": 10000000.0,
        "eps": 1e-6,
        "ssm_k_heads": 2,
        "ssm_v_heads": 6,
        "ssm_state_size": 128,
        "ssm_d_conv": 4,
        "n_vocab": 512,
    }
    N = geom["n_embd"]
    FF = geom["n_ff"]
    H, HKV, HD = geom["n_head"], geom["n_head_kv"], geom["head_dim"]
    HK, HV, D = geom["ssm_k_heads"], geom["ssm_v_heads"], geom["ssm_state_size"]
    C = 2 * HK * D + HV * D
    V = geom["n_vocab"]

    loop_meta = {
        "T_max": 4,
        "loop_config": {
            "mode": "gated_workspace",
            "core_start": 2,
            "core_end": 6,
            "num_passes": 4,
            "entry_rank": 16,
            "mixer_rank": 16,
            "lora_rank": 4,
            "lora_alpha": 8.0,
            "coda_lora_rank": 4,
            "coda_lora_layers": 2,
            "per_pass_conditioning": True,
            "loop_cd_omega": 0.15,
            "loop_cd_ref": "prev",
            "loop_cd_rms_match": True,
            "loop_cd_outlier_thresh": 0.0,
        },
    }
    R_e, R_m, r_l = 16, 16, 4
    n_slots = 4
    st_raw: Dict[str, Tuple[str, List[int], bytes]] = {}
    ckpt_hf: Dict[str, np.ndarray] = {}

    def add_st(name: str, arr_np: np.ndarray, as_bf16: bool = True) -> None:
        arr = np.ascontiguousarray(arr_np, dtype=np.float32)
        if as_bf16:
            t_ex, raw = f32_to_bf16_bytes(arr)
            st_raw[name] = ("BF16", list(arr.shape), raw)
            ckpt_hf[name] = t_ex
        else:
            st_raw[name] = ("F32", list(arr.shape), arr.astype("<f4").tobytes())
            ckpt_hf[name] = arr

    add_st("workspace_entry.norm_s.weight", adapter_rng.uniform(0.9, 1.1, size=(N,)))
    add_st("workspace_entry.norm_a.weight", adapter_rng.uniform(0.9, 1.1, size=(N,)))
    add_st("workspace_entry.entry_a", adapter_rng.normal(0.0, 0.12, size=(R_e, 2 * N)))
    add_st("workspace_entry.entry_b", adapter_rng.normal(0.0, 0.12, size=(N, R_e)))
    add_st("workspace_entry.g_state_base", adapter_rng.uniform(-0.4, 0.6, size=(N,)), as_bf16=False)
    add_st("workspace_entry.g_state_pass", adapter_rng.normal(0.0, 0.15, size=(n_slots, N)), as_bf16=False)
    add_st("workspace_entry.g_state_rem", adapter_rng.normal(0.0, 0.15, size=(n_slots, N)), as_bf16=False)
    add_st("workspace_entry.g_mix_base", adapter_rng.uniform(0.15, 0.45, size=(N,)), as_bf16=False)
    add_st("workspace_entry.g_mix_pass", adapter_rng.normal(0.0, 0.10, size=(n_slots, N)), as_bf16=False)
    add_st("workspace_entry.g_mix_rem", adapter_rng.normal(0.0, 0.10, size=(n_slots, N)), as_bf16=False)

    def add_lora_hook(pfx: str, n_in: int, n_out: int, dynamic: bool) -> None:
        add_st(f"{pfx}.lora_a", adapter_rng.normal(0.0, 0.14, size=(r_l, n_in)))
        add_st(f"{pfx}.lora_b", adapter_rng.normal(0.0, 0.14, size=(n_out, r_l)))
        if dynamic:
            add_st(f"{pfx}.pass_delta", adapter_rng.normal(0.0, 0.25, size=(n_slots, r_l)), as_bf16=False)
            add_st(f"{pfx}.rem_delta", adapter_rng.normal(0.0, 0.25, size=(n_slots, r_l)), as_bf16=False)

    for i in range(4):
        phys = 2 + i
        is_attn = (phys + 1) % geom["qsa_interval"] == 0
        mpfx = f"core_steps.{i}.mixer."
        add_st(f"{mpfx}norm.weight", adapter_rng.uniform(0.9, 1.1, size=(N,)))
        add_st(f"{mpfx}mix_a", adapter_rng.normal(0.0, 0.12, size=(R_m, N)))
        add_st(f"{mpfx}mix_b", adapter_rng.normal(0.0, 0.12, size=(N, R_m)))
        add_st(f"{mpfx}gamma", adapter_rng.uniform(0.15, 0.40, size=(N,)), as_bf16=False)
        add_st(f"{mpfx}gamma_pass", adapter_rng.normal(0.0, 0.10, size=(n_slots, N)), as_bf16=False)
        add_st(f"{mpfx}gamma_rem", adapter_rng.normal(0.0, 0.10, size=(n_slots, N)), as_bf16=False)
        add_st(f"{mpfx}delta_kappa", adapter_rng.uniform(-0.08, 0.08, size=(N,)), as_bf16=False)
        add_st(f"{mpfx}dkappa_pass", adapter_rng.normal(0.0, 0.04, size=(n_slots, N)), as_bf16=False)
        add_st(f"{mpfx}dkappa_rem", adapter_rng.normal(0.0, 0.04, size=(n_slots, N)), as_bf16=False)

        lpfx = f"core_steps.{i}.layer"
        if not is_attn:
            add_lora_hook(f"{lpfx}.linear_attn.in_proj_qkv", N, C, True)
            add_lora_hook(f"{lpfx}.linear_attn.in_proj_a", N, HV, True)
            add_lora_hook(f"{lpfx}.linear_attn.in_proj_b", N, HV, True)
            add_lora_hook(f"{lpfx}.linear_attn.out_proj", HV * D, N, True)
        else:
            add_lora_hook(f"{lpfx}.self_attn.q_proj", N, 2 * H * HD, True)
            add_lora_hook(f"{lpfx}.self_attn.k_proj", N, HKV * HD, True)
            add_lora_hook(f"{lpfx}.self_attn.v_proj", N, HKV * HD, True)
            add_lora_hook(f"{lpfx}.self_attn.o_proj", H * HD, N, True)
        add_lora_hook(f"{lpfx}.mlp.up_proj", N, FF, True)
        add_lora_hook(f"{lpfx}.mlp.down_proj", FF, N, True)

    for j in range(2):
        phys = 6 + j
        is_attn = (phys + 1) % geom["qsa_interval"] == 0
        cpfx = f"coda.{j}"
        if not is_attn:
            add_lora_hook(f"{cpfx}.linear_attn.in_proj_qkv", N, C, False)
            add_lora_hook(f"{cpfx}.linear_attn.in_proj_a", N, HV, False)
            add_lora_hook(f"{cpfx}.linear_attn.in_proj_b", N, HV, False)
            add_lora_hook(f"{cpfx}.linear_attn.out_proj", HV * D, N, False)
        else:
            add_lora_hook(f"{cpfx}.self_attn.q_proj", N, 2 * H * HD, False)
            add_lora_hook(f"{cpfx}.self_attn.k_proj", N, HKV * HD, False)
            add_lora_hook(f"{cpfx}.self_attn.v_proj", N, HKV * HD, False)
            add_lora_hook(f"{cpfx}.self_attn.o_proj", H * HD, N, False)
        add_lora_hook(f"{cpfx}.mlp.up_proj", N, FF, False)
        add_lora_hook(f"{cpfx}.mlp.down_proj", FF, N, False)

    ckpt_path = tmp_dir / "ckpt_test.safetensors"
    write_safetensors(ckpt_path, st_raw)
    (tmp_dir / "ckpt_test.json").write_text(json.dumps(loop_meta, indent=2), encoding="utf-8")

    kvs: List[bytes] = [
        _gguf_kv("general.architecture", GGUF_TYPE_STRING, _gguf_str("qwen35")),
        _gguf_kv("general.name", GGUF_TYPE_STRING, _gguf_str("tiny-looped-qwen35-test")),
        _gguf_kv("qwen35.block_count", GGUF_TYPE_UINT32, struct.pack("<I", geom["n_layers"] + 1)),
        _gguf_kv("qwen35.nextn_predict_layers", GGUF_TYPE_UINT32, struct.pack("<I", 1)),
        _gguf_kv("qwen35.context_length", GGUF_TYPE_UINT32, struct.pack("<I", 2048)),
        _gguf_kv("qwen35.embedding_length", GGUF_TYPE_UINT32, struct.pack("<I", N)),
        _gguf_kv("qwen35.feed_forward_length", GGUF_TYPE_UINT32, struct.pack("<I", FF)),
        _gguf_kv("qwen35.full_attention_interval", GGUF_TYPE_UINT32, struct.pack("<I", geom["qsa_interval"])),
        _gguf_kv("qwen35.attention.head_count", GGUF_TYPE_UINT32, struct.pack("<I", H)),
        _gguf_kv("qwen35.attention.head_count_kv", GGUF_TYPE_UINT32, struct.pack("<I", HKV)),
        _gguf_kv("qwen35.attention.key_length", GGUF_TYPE_UINT32, struct.pack("<I", HD)),
        _gguf_kv("qwen35.attention.value_length", GGUF_TYPE_UINT32, struct.pack("<I", HD)),
        _gguf_kv("qwen35.attention.layer_norm_rms_epsilon", GGUF_TYPE_FLOAT32, struct.pack("<f", geom["eps"])),
        _gguf_kv("qwen35.rope.dimension_count", GGUF_TYPE_UINT32, struct.pack("<I", geom["n_rot"])),
        _gguf_kv("qwen35.rope.freq_base", GGUF_TYPE_FLOAT32, struct.pack("<f", geom["rope_base"])),
        _gguf_kv("qwen35.ssm.conv_kernel", GGUF_TYPE_UINT32, struct.pack("<I", geom["ssm_d_conv"])),
        _gguf_kv("qwen35.ssm.state_size", GGUF_TYPE_UINT32, struct.pack("<I", D)),
        _gguf_kv("qwen35.ssm.group_count", GGUF_TYPE_UINT32, struct.pack("<I", HK)),
        _gguf_kv("qwen35.ssm.time_step_rank", GGUF_TYPE_UINT32, struct.pack("<I", HV)),
        _gguf_kv("qwen35.ssm.inner_size", GGUF_TYPE_UINT32, struct.pack("<I", HV * D)),
    ]
    tok_payload = bytearray(struct.pack("<IQ", GGUF_TYPE_STRING, V))
    for v_id in range(V):
        tok_payload += _gguf_str(f"tok_{v_id}")
    kvs.append(_gguf_kv("tokenizer.ggml.tokens", GGUF_TYPE_ARRAY, bytes(tok_payload)))

    gguf_tensors: List[Tuple[str, List[int], int, bytes]] = []
    base_hf: Dict[str, object] = {"layers": []}

    def rand_f32_1d(n: int, lo: float = 0.85, hi: float = 1.15) -> Tuple[np.ndarray, bytes]:
        arr = rng.uniform(lo, hi, size=(n,)).astype(np.float32)
        return arr, arr.tobytes()

    embd_f32, embd_q8 = quantize_exact_q8_0(V, N, rng, scale_pow2=-6)
    out_f32, _ = quantize_exact_q8_0(V, N, rng, scale_pow2=-8)
    d_out = np.float32(np.float16(2.0 ** -8))
    out_f32[:8, :32] = np.clip(np.rint(embd_f32[1:9, :32] / d_out), -100, 100).astype(np.float32) * d_out
    out_q8 = pack_existing_exact_q8_0(out_f32, scale_pow2=-8)
    out_norm_f32, out_norm_b = rand_f32_1d(N)

    gguf_tensors.append(("token_embd.weight", [N, V], GGML_TYPE_Q8_0, embd_q8))
    gguf_tensors.append(("output_norm.weight", [N], GGML_TYPE_F32, out_norm_b))
    gguf_tensors.append(("output.weight", [N, V], GGML_TYPE_Q8_0, out_q8))
    base_hf["token_embd"] = embd_f32
    base_hf["output_norm"] = out_norm_f32
    base_hf["output"] = out_f32
    ref = RefModelHF(geom, base_hf, ckpt_hf, loop_meta)

    for l in range(geom["n_layers"] + 1):
        is_mtp = l == geom["n_layers"]
        is_attn = is_mtp or ((l + 1) % geom["qsa_interval"] == 0)
        pfx = f"blk.{l}."
        an_f32, an_b = rand_f32_1d(N)
        pn_f32, pn_b = rand_f32_1d(N)
        gguf_tensors.append((pfx + "attn_norm.weight", [N], GGML_TYPE_F32, an_b))
        gguf_tensors.append((pfx + "post_attention_norm.weight", [N], GGML_TYPE_F32, pn_b))

        ldict: Dict[str, object] = {"attn": is_attn, "attn_norm": an_f32, "post_norm": pn_f32}
        w_scale = -10 if is_mtp else -9

        if not is_attn:
            qkv_hf, _ = quantize_exact_q8_0(C, N, rng, scale_pow2=w_scale)
            qkv_gg = qkv_hf.copy()
            qkv_gg[2 * HK * D :] = permute_v_blocks_hf_to_gguf(qkv_hf[2 * HK * D :], HK, HV, D, axis=0)
            qkv_q8 = pack_existing_exact_q8_0(qkv_gg, scale_pow2=w_scale)

            zg_hf, _ = quantize_exact_q8_0(HV * D, N, rng, scale_pow2=w_scale)
            zg_gg = permute_v_blocks_hf_to_gguf(zg_hf, HK, HV, D, axis=0)
            zg_q8 = pack_existing_exact_q8_0(zg_gg, scale_pow2=w_scale)

            so_hf, _ = quantize_exact_q8_0(N, HV * D, rng, scale_pow2=w_scale)
            so_gg = permute_v_blocks_hf_to_gguf(so_hf, HK, HV, D, axis=1)
            so_q8 = pack_existing_exact_q8_0(so_gg, scale_pow2=w_scale)

            al_hf = rng.uniform(-0.15, 0.15, size=(HV, N)).astype(np.float32)
            be_hf = rng.uniform(-0.15, 0.15, size=(HV, N)).astype(np.float32)
            dt_hf = rng.uniform(-0.5, 0.5, size=(HV,)).astype(np.float32)
            sa_hf = (-np.exp(rng.uniform(-1.5, 0.2, size=(HV,)))).astype(np.float32)
            conv_hf = rng.uniform(-0.75, 0.75, size=(C, 4)).astype(np.float32)
            sn_f32, sn_b = rand_f32_1d(D)

            al_gg = permute_v_blocks_hf_to_gguf(al_hf, HK, HV, 1, axis=0)
            be_gg = permute_v_blocks_hf_to_gguf(be_hf, HK, HV, 1, axis=0)
            dt_gg = permute_v_blocks_hf_to_gguf(dt_hf, HK, HV, 1, axis=0)
            sa_gg = permute_v_blocks_hf_to_gguf(sa_hf, HK, HV, 1, axis=0)
            conv_gg = conv_hf.copy()
            conv_gg[2 * HK * D :] = permute_v_blocks_hf_to_gguf(conv_hf[2 * HK * D :], HK, HV, D, axis=0)

            gguf_tensors.append((pfx + "attn_qkv.weight", [N, C], GGML_TYPE_Q8_0, qkv_q8))
            gguf_tensors.append((pfx + "attn_gate.weight", [N, HV * D], GGML_TYPE_Q8_0, zg_q8))
            gguf_tensors.append((pfx + "ssm_out.weight", [HV * D, N], GGML_TYPE_Q8_0, so_q8))
            gguf_tensors.append((pfx + "ssm_alpha.weight", [N, HV], GGML_TYPE_F32, al_gg.tobytes()))
            gguf_tensors.append((pfx + "ssm_beta.weight", [N, HV], GGML_TYPE_F32, be_gg.tobytes()))
            gguf_tensors.append((pfx + "ssm_dt.bias", [HV], GGML_TYPE_F32, dt_gg.tobytes()))
            gguf_tensors.append((pfx + "ssm_a", [HV], GGML_TYPE_F32, sa_gg.tobytes()))
            gguf_tensors.append((pfx + "ssm_conv1d.weight", [4, C], GGML_TYPE_F32, conv_gg.tobytes()))
            gguf_tensors.append((pfx + "ssm_norm.weight", [D], GGML_TYPE_F32, sn_b))

            ldict.update(
                {
                    "in_proj_qkv": qkv_hf,
                    "in_proj_z": zg_hf,
                    "out_proj": so_hf,
                    "in_proj_a": al_hf,
                    "in_proj_b": be_hf,
                    "dt_bias": dt_hf,
                    "ssm_a": sa_hf,
                    "conv1d": conv_hf,
                    "ssm_norm": sn_f32,
                }
            )
        else:
            wq_f32, wq_q8 = quantize_exact_q8_0(2 * H * HD, N, rng, scale_pow2=w_scale)
            wk_f32, wk_q8 = quantize_exact_q8_0(HKV * HD, N, rng, scale_pow2=w_scale)
            wv_f32, wv_q8 = quantize_exact_q8_0(HKV * HD, N, rng, scale_pow2=w_scale)
            if is_mtp:
                wo_f32 = np.zeros((N, H * HD), dtype=np.float32)
                wo_q8 = pack_existing_exact_q8_0(wo_f32, scale_pow2=w_scale)
            else:
                wo_f32, wo_q8 = quantize_exact_q8_0(N, H * HD, rng, scale_pow2=w_scale)
            qn_f32, qn_b = rand_f32_1d(HD)
            kn_f32, kn_b = rand_f32_1d(HD)

            gguf_tensors.append((pfx + "attn_q.weight", [N, 2 * H * HD], GGML_TYPE_Q8_0, wq_q8))
            gguf_tensors.append((pfx + "attn_k.weight", [N, HKV * HD], GGML_TYPE_Q8_0, wk_q8))
            gguf_tensors.append((pfx + "attn_v.weight", [N, HKV * HD], GGML_TYPE_Q8_0, wv_q8))
            gguf_tensors.append((pfx + "attn_output.weight", [H * HD, N], GGML_TYPE_Q8_0, wo_q8))
            gguf_tensors.append((pfx + "attn_q_norm.weight", [HD], GGML_TYPE_F32, qn_b))
            gguf_tensors.append((pfx + "attn_k_norm.weight", [HD], GGML_TYPE_F32, kn_b))

            ldict.update(
                {
                    "q_proj": wq_f32,
                    "k_proj": wk_f32,
                    "v_proj": wv_f32,
                    "o_proj": wo_f32,
                    "q_norm": qn_f32,
                    "k_norm": kn_f32,
                }
            )

        fg_f32, fg_q8 = quantize_exact_q8_0(FF, N, rng, scale_pow2=w_scale)
        fu_f32, fu_q8 = quantize_exact_q8_0(FF, N, rng, scale_pow2=w_scale)
        if is_mtp:
            fd_f32 = np.zeros((N, FF), dtype=np.float32)
            fd_q8 = pack_existing_exact_q8_0(fd_f32, scale_pow2=w_scale)
        else:
            fd_f32, fd_q8 = quantize_exact_q8_0(N, FF, rng, scale_pow2=w_scale)
        gguf_tensors.append((pfx + "ffn_gate.weight", [N, FF], GGML_TYPE_Q8_0, fg_q8))
        gguf_tensors.append((pfx + "ffn_up.weight", [N, FF], GGML_TYPE_Q8_0, fu_q8))
        gguf_tensors.append((pfx + "ffn_down.weight", [FF, N], GGML_TYPE_Q8_0, fd_q8))
        ldict.update({"gate_proj": fg_f32, "up_proj": fu_f32, "down_proj": fd_f32})

        if is_mtp:
            en_f32 = np.ones((N,), dtype=np.float32)
            hn_f32 = np.zeros((N,), dtype=np.float32)
            shn_f32 = np.ones((N,), dtype=np.float32)

            traj = ref.greedy_rollout(PROMPT_IDS, steps=8, num_passes=3, cd_omega=0.15, outlier_thresh=2.2)
            blocked_src = {traj[2], traj[3]}
            pairs: List[Tuple[int, int]] = []
            for src, dst in [
                (traj[0], traj[1]),
                (traj[1], traj[2]),
                (traj[4], traj[5]),
                (traj[5], traj[6]),
                (traj[6], traj[7]),
            ]:
                if src not in blocked_src:
                    blocked_src.add(src)
                    pairs.append((src, dst))

            E_in = np.stack([rms_norm(embd_f32[src], en_f32, geom["eps"]) for src, _ in pairs], axis=0)
            Y_tg = np.stack([out_f32[dst] for _, dst in pairs], axis=0)
            W_e = (Y_tg.T @ np.linalg.pinv(E_in.T)).astype(np.float32)
            max_w = float(np.max(np.abs(W_e)))
            scale_pow2 = int(math.ceil(math.log2(max(max_w, 1e-6) / 120.0)))
            d_eh = np.float32(np.float16(2.0 ** scale_pow2))
            eh_struct = np.zeros((N, 2 * N), dtype=np.float32)
            eh_struct[:, :N] = np.clip(np.rint(W_e / d_eh), -120, 120).astype(np.float32) * d_eh
            eh_q8 = pack_existing_exact_q8_0(eh_struct, scale_pow2=scale_pow2)
            gguf_tensors.append((pfx + "nextn.enorm.weight", [N], GGML_TYPE_F32, en_f32.tobytes()))
            gguf_tensors.append((pfx + "nextn.hnorm.weight", [N], GGML_TYPE_F32, hn_f32.tobytes()))
            gguf_tensors.append((pfx + "nextn.eh_proj.weight", [2 * N, N], GGML_TYPE_Q8_0, eh_q8))
            gguf_tensors.append((pfx + "nextn.shared_head_norm.weight", [N], GGML_TYPE_F32, shn_f32.tobytes()))
        else:
            base_hf["layers"].append(ldict)

    gguf_path = tmp_dir / "tiny_qwen35.gguf"
    write_gguf(gguf_path, kvs, gguf_tensors)

    return gguf_path, ckpt_path, ref


def run_strata(
    exe: Path,
    gguf: Path,
    prompt_ids: List[int],
    forced_ids: Optional[List[int]],
    extra_args: List[str],
    dump_path: Optional[Path] = None,
    n_gen: int = 1,
) -> Tuple[List[int], Optional[np.ndarray], str]:
    cmd = [
        str(exe),
        "--model",
        str(gguf),
        "--max-context",
        "512",
        "--tokens",
        ",".join(str(x) for x in prompt_ids),
    ]
    if forced_ids is not None:
        cmd += ["--force", ",".join(str(x) for x in forced_ids)]
    else:
        cmd += ["--n", str(n_gen)]
    if dump_path is not None:
        cmd += ["--dump-full-logits", str(dump_path)]
    cmd += extra_args

    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed ({proc.returncode}): {chr(32).join(cmd)}\nSTDERR:\n{proc.stderr}\nSTDOUT:\n{proc.stdout}")

    gen_ids: List[int] = []
    for line in proc.stdout.splitlines():
        if line.startswith("gen:"):
            gen_ids = [int(tok) for tok in line[len("gen:") :].strip().split()]

    logits: Optional[np.ndarray] = None
    if dump_path is not None:
        logits = np.fromfile(dump_path, dtype=np.float32).reshape(-1, 512)
    return gen_ids, logits, proc.stderr


def compare_logits(a: np.ndarray, b: np.ndarray) -> Tuple[float, float, float, int, int]:
    diff = np.abs(a - b)
    max_diff = float(np.max(diff))
    mean_diff = float(np.mean(diff))
    na = np.linalg.norm(a, axis=-1)
    nb = np.linalg.norm(b, axis=-1)
    min_cos = float(np.min(np.sum(a * b, axis=-1) / np.maximum(na * nb, 1e-12)))
    top1_a = np.argmax(a, axis=-1)
    top1_b = np.argmax(b, axis=-1)
    agree = int(np.sum(top1_a == top1_b))
    return max_diff, mean_diff, min_cos, agree, int(a.shape[0])


def run_isolated_mechanism_checks(exe: Path, gguf: Path, ref_orig: RefModelHF, work_dir: Path) -> None:
    r_base_1 = ref_orig.forward_chunks([[5]], num_passes=1, quant_act=True)
    r_base_2 = ref_orig.forward_chunks([[5], [21]], num_passes=1, quant_act=True)

    def copy_matching(pred: Callable[[str], bool]) -> Callable[[Dict[str, np.ndarray], Dict[str, object]], None]:
        def _apply(ckpt: Dict[str, np.ndarray], _lc: Dict[str, object]) -> None:
            for k, v in ref_orig.ckpt.items():
                if pred(k):
                    ckpt[k] = v.copy()

        return _apply

    def enable_loopcd(ckpt: Dict[str, np.ndarray], lc: Dict[str, object]) -> None:
        for k, v in ref_orig.ckpt.items():
            if k.startswith("workspace_entry."):
                ckpt[k] = v.copy()
        lc["loop_cd_omega"] = 0.25

    cases: List[MechanismCase] = [
        MechanismCase("workspace_entry", copy_matching(lambda k: k.startswith("workspace_entry.")), 5e-6),
        MechanismCase("cross_pass_mixer", copy_matching(lambda k: ".mixer." in k), 5e-6),
        MechanismCase("gdn_in_proj_qkv", copy_matching(lambda k: k.startswith("core_steps.0.layer.linear_attn.in_proj_qkv.")), 5e-6),
        MechanismCase("gdn_in_proj_a", copy_matching(lambda k: k.startswith("core_steps.0.layer.linear_attn.in_proj_a.")), 5e-6, seed_gdn_state=True),
        MechanismCase("gdn_in_proj_b", copy_matching(lambda k: k.startswith("core_steps.2.layer.linear_attn.in_proj_b.")), 5e-6),
        MechanismCase("gdn_out_proj", copy_matching(lambda k: k.startswith("core_steps.0.layer.linear_attn.out_proj.")), 5e-6),
        MechanismCase("self_attn_qkv_o", copy_matching(lambda k: k.startswith("core_steps.") and ".self_attn." in k), 5e-6),
        MechanismCase("dense_mlp_lora", copy_matching(lambda k: k.startswith("core_steps.1.layer.mlp.")), 5e-6),
        MechanismCase("coda_static_lora", copy_matching(lambda k: k.startswith("coda.")), 5e-6),
        MechanismCase("loopcd_outlier", enable_loopcd, 5e-6),
    ]
    for case in cases:
        ckpt_sub: Dict[str, np.ndarray] = {
            k: (v.copy() if ("norm" in k and ("workspace_entry" in k or "mixer" in k)) else np.zeros_like(v))
            for k, v in ref_orig.ckpt.items()
        }
        meta_sub = copy.deepcopy(ref_orig.meta)
        lc_sub = meta_sub["loop_config"]
        lc_sub["loop_cd_omega"] = 0.0
        lc_sub["loop_cd_outlier_thresh"] = 2.2
        case.mutate(ckpt_sub, lc_sub)
        st_sub = {k: ("F32", list(arr.shape), arr.astype("<f4").tobytes()) for k, arr in ckpt_sub.items()}
        cp = work_dir / f"ckpt_iso_{case.name}.safetensors"
        write_safetensors(cp, st_sub)
        (work_dir / f"ckpt_iso_{case.name}.json").write_text(json.dumps(meta_sub), encoding="utf-8")
        ref_c = RefModelHF(ref_orig.g, ref_orig.b, ckpt_sub, meta_sub)
        seq_chunks = [[5], [21]] if case.seed_gdn_state else [[5]]
        r_base = r_base_2 if case.seed_gdn_state else r_base_1
        omega = float(lc_sub["loop_cd_omega"])
        thresh = float(lc_sub["loop_cd_outlier_thresh"])
        r_lg = ref_c.forward_chunks(seq_chunks, num_passes=3, cd_omega=omega, outlier_thresh=thresh, quant_act=True)
        _, s_lg, _ = run_strata(
            exe,
            gguf,
            [5],
            [21] if case.seed_gdn_state else None,
            ["--loop-adapter", str(cp), "--loop-passes", "3", "--loop-cd-omega", str(omega), "--loop-outlier-thresh", str(thresh)],
            work_dir / f"lg_iso_{case.name}.bin",
        )
        assert s_lg is not None
        max_d, _, _, ag, n_s = compare_logits(s_lg, r_lg)
        moved = float(np.max(np.abs(s_lg - r_base)))
        print(f"[Mech | {case.name:16s}] max_abs_diff={max_d:.3e} moved_vs_t1={moved:.3e} top1={ag}/{n_s}")
        assert moved > 5e-2, f"Isolated check {case.name} did not move logits enough ({moved})"
        assert max_d < case.tol and ag == n_s, f"Isolated check {case.name} exceeded {case.tol:.1e} tolerance: {max_d}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--strata-exe", type=Path, required=True, help="Path to built `strata` or `strata-q36` binary")
    ap.add_argument("--keep-dir", type=Path, default=None, help="Optional directory to retain test artifacts")
    args = ap.parse_args()

    if not args.strata_exe.is_file():
        raise FileNotFoundError(f"Missing binary: {args.strata_exe}")

    _z = np.zeros((2, 512), dtype=np.float32)
    _z_bad = _z.copy()
    _z_bad[1, 7] = 0.25
    assert compare_logits(_z, _z_bad)[0] == 0.25

    work_dir = args.keep_dir or Path(tempfile.mkdtemp(prefix="looped_qwen35_parity_"))
    work_dir.mkdir(parents=True, exist_ok=True)
    try:
        gguf_path, ckpt_path, ref = build_test_artifacts(work_dir)
        gguf_mib = gguf_path.stat().st_size / 1048576.0
        ckpt_mib = ckpt_path.stat().st_size / 1048576.0
        print(f"[build] tiny_qwen35.gguf={gguf_mib:.2f} MiB, ckpt_test.safetensors={ckpt_mib:.2f} MiB")

        run_isolated_mechanism_checks(args.strata_exe, gguf_path, ref, work_dir)

        # Note: Across 16 recurrent layer steps x ~1000 Q8_1 elements, 1-ULP GPU vs CPU transcendental differences
        # (`__expf`/`rsqrtf`/`sincosf`) occasionally flip an int8 half-integer tie (`(k + 0.5) * d`), contributing
        # ~0.01..0.05 mean Q8_1 step jitter while preserving >0.999 cosine similarity and 100% top-1 agreement.
        prompt_ids = list(PROMPT_IDS)
        forced_ids = [19, 84, 302, 415]
        chunks = [prompt_ids] + [[fid] for fid in forced_ids]

        ref_t1 = ref.forward_chunks(chunks, num_passes=1, quant_act=True)
        ref_t1_fp32 = ref.forward_chunks(chunks, num_passes=1, quant_act=False)
        ref_t3_nocd = ref.forward_chunks(chunks, num_passes=3, cd_omega=0.0, quant_act=True)
        ref_t3_cd = ref.forward_chunks(
            chunks, num_passes=3, cd_omega=0.15, cd_ref="prev", cd_rms_match=True, outlier_thresh=2.2, quant_act=True
        )
        ref_t3_cd_nothresh = ref.forward_chunks(
            chunks, num_passes=3, cd_omega=0.15, cd_ref="prev", cd_rms_match=True, outlier_thresh=0.0, quant_act=True
        )
        ref_t5_clamp = ref.forward_chunks(
            chunks, num_passes=5, cd_omega=0.15, cd_ref="first", cd_rms_match=True, outlier_thresh=2.2, quant_act=True
        )

        p6 = prompt_ids[:6]
        _, lg_b6, _ = run_strata(
            args.strata_exe,
            gguf_path,
            p6,
            [],
            ["--loop-adapter", str(ckpt_path), "--loop-passes", "3", "--loop-cd-omega", "0.15", "--loop-outlier-thresh", "2.2"],
            work_dir / "lg_b6.bin",
        )
        _, lg_1x6, _ = run_strata(
            args.strata_exe,
            gguf_path,
            [p6[0]],
            p6[1:],
            ["--loop-adapter", str(ckpt_path), "--loop-passes", "3", "--loop-cd-omega", "0.15", "--loop-outlier-thresh", "2.2"],
            work_dir / "lg_1x6.bin",
        )
        assert lg_b6 is not None and lg_1x6 is not None
        d_batch_seq = float(np.max(np.abs(lg_b6[0] - lg_1x6[-1])))
        print(f"[Batch | T=6 vs T=1x6 at T=3+LoopCD] max_abs_diff={d_batch_seq:.3e}")
        assert d_batch_seq == 0.0, f"Batch T=6 vs sequential T=1x6 diverged: {d_batch_seq}"

        _, lg_plain, _ = run_strata(args.strata_exe, gguf_path, prompt_ids, forced_ids, [], work_dir / "lg_plain.bin")
        _, lg_t1, _ = run_strata(
            args.strata_exe,
            gguf_path,
            prompt_ids,
            forced_ids,
            ["--loop-adapter", str(ckpt_path), "--loop-passes", "1"],
            work_dir / "lg_t1.bin",
        )
        assert lg_plain is not None and lg_t1 is not None
        d_plain_t1, _, _, ag_plain_t1, n_steps = compare_logits(lg_plain, lg_t1)
        d_t1_ref, m_t1_ref, cos_t1_ref, ag_t1_ref, _ = compare_logits(lg_t1, ref_t1)
        _, _, cos_t1_fp32, ag_t1_fp32, _ = compare_logits(lg_t1, ref_t1_fp32)
        print(
            f"[Case A] plain vs T=1: max_abs_diff={d_plain_t1:.3e} top1={ag_plain_t1}/{n_steps} | "
            f"Strata T=1 vs Ref: max_abs_diff={d_t1_ref:.3e} mean={m_t1_ref:.3e} cos={cos_t1_ref:.6f} "
            f"top1={ag_t1_ref}/{n_steps} (FP32 cos={cos_t1_fp32:.6f} top1={ag_t1_fp32}/{n_steps})"
        )
        assert d_plain_t1 == 0.0, f"Case A plain vs T=1 not bit-identical: {d_plain_t1}"
        assert cos_t1_ref > 0.9995 and ag_t1_ref == n_steps, f"Case A T=1 parity failed: cos={cos_t1_ref}"

        _, lg_t3_nocd, _ = run_strata(
            args.strata_exe,
            gguf_path,
            prompt_ids,
            forced_ids,
            ["--loop-adapter", str(ckpt_path), "--loop-passes", "3", "--loop-cd-omega", "0.0"],
            work_dir / "lg_t3_nocd.bin",
        )
        assert lg_t3_nocd is not None
        d_t3_ref, m_t3_ref, cos_t3_ref, ag_t3_ref, _ = compare_logits(lg_t3_nocd, ref_t3_nocd)
        neg_t3_vs_t1, _, _, _, _ = compare_logits(lg_t3_nocd, ref_t1)
        print(
            f"[Case B] Strata T=3 (omega=0) vs Ref: max_abs_diff={d_t3_ref:.3e} mean={m_t3_ref:.3e} "
            f"cos={cos_t3_ref:.6f} top1={ag_t3_ref}/{n_steps} | neg_ctrl(T=3 vs T=1)={neg_t3_vs_t1:.3e}"
        )
        assert neg_t3_vs_t1 > 0.5, f"Negative control failed: T=3 too close to T=1 ({neg_t3_vs_t1})"
        assert cos_t3_ref > 0.999 and ag_t3_ref == n_steps, f"Case B T=3 parity failed: cos={cos_t3_ref}"

        _, lg_t3_cd, _ = run_strata(
            args.strata_exe,
            gguf_path,
            prompt_ids,
            forced_ids,
            [
                "--loop-adapter",
                str(ckpt_path),
                "--loop-passes",
                "3",
                "--loop-cd-omega",
                "0.15",
                "--loop-outlier-thresh",
                "2.2",
            ],
            work_dir / "lg_t3_cd.bin",
        )
        _, lg_t5_clamp, _ = run_strata(
            args.strata_exe,
            gguf_path,
            prompt_ids,
            forced_ids,
            [
                "--loop-adapter",
                str(ckpt_path),
                "--loop-passes",
                "5",
                "--loop-cd-omega",
                "0.15",
                "--loop-cd-ref",
                "first",
                "--loop-outlier-thresh",
                "2.2",
            ],
            work_dir / "lg_t5_clamp.bin",
        )
        assert lg_t3_cd is not None and lg_t5_clamp is not None
        d_cd_ref, m_cd_ref, cos_cd_ref, ag_cd_ref, _ = compare_logits(lg_t3_cd, ref_t3_cd)
        neg_cd_vs_nocd, _, _, _, _ = compare_logits(lg_t3_cd, lg_t3_nocd)
        neg_outlier_mask, _, _, _, _ = compare_logits(ref_t3_cd, ref_t3_cd_nothresh)
        d_t5_ref, m_t5_ref, cos_t5_ref, ag_t5_ref, _ = compare_logits(lg_t5_clamp, ref_t5_clamp)
        print(
            f"[Case C] Strata T=3+LoopCD(prev,th=2.2) vs Ref: max_abs_diff={d_cd_ref:.3e} mean={m_cd_ref:.3e} "
            f"cos={cos_cd_ref:.6f} top1={ag_cd_ref}/{n_steps} | neg_ctrl(omega=0.15 vs 0)={neg_cd_vs_nocd:.3e} | "
            f"neg_ctrl(th=2.2 vs th=0)={neg_outlier_mask:.3e}"
        )
        print(
            f"[Case C+] Strata T=5(T_max=4 clamp,ref=first) vs Ref: max_abs_diff={d_t5_ref:.3e} "
            f"mean={m_t5_ref:.3e} cos={cos_t5_ref:.6f} top1={ag_t5_ref}/{n_steps}"
        )
        assert neg_cd_vs_nocd > 1e-2, f"Negative control failed: LoopCD omega=0.15 did not move logits ({neg_cd_vs_nocd})"
        assert neg_outlier_mask > 1e-3, f"Negative control failed: outlier_thresh=2.2 did not mask channels ({neg_outlier_mask})"
        assert cos_cd_ref > 0.999 and ag_cd_ref == n_steps, f"Case C LoopCD parity failed: cos={cos_cd_ref}"
        assert cos_t5_ref > 0.998 and ag_t5_ref == n_steps, f"Case C+ T=5 clamping parity failed: cos={cos_t5_ref}"

        loop_flags = [
            "--loop-adapter",
            str(ckpt_path),
            "--loop-passes",
            "3",
            "--loop-cd-omega",
            "0.15",
            "--loop-outlier-thresh",
            "2.2",
        ]
        gen_mtp0, _, _ = run_strata(args.strata_exe, gguf_path, prompt_ids, None, loop_flags + ["--mtp", "0"], n_gen=20)
        gen_mtp3, _, err_mtp3 = run_strata(
            args.strata_exe, gguf_path, prompt_ids, None, loop_flags + ["--mtp", "3"], n_gen=20
        )
        m_acc = re.search(r"MTP 3 drafts:\s*(\d+)\s*of\s*(\d+)\s*accepted", err_mtp3)
        assert m_acc is not None, f"Missing MTP stats line in stderr:\n{err_mtp3}"
        n_acc, n_off = int(m_acc.group(1)), int(m_acc.group(2))
        print(f"[Case D] Greedy 20 tokens (--mtp 0 vs --mtp 3, accepted={n_acc}/{n_off}): match={gen_mtp0 == gen_mtp3}")
        print(f"         ids={gen_mtp3}")
        assert 0 < n_acc < n_off, f"Expected both accepted and rejected MTP drafts, got {n_acc}/{n_off}"
        assert len(gen_mtp0) == 20 and gen_mtp0 == gen_mtp3, (
            f"Case D MTP greedy mismatch:\n  mtp=0: {gen_mtp0}\n  mtp=3: {gen_mtp3}"
        )

        print("ALL GPU PARITY CHECKS PASSED!")
        return 0
    finally:
        if args.keep_dir is None:
            shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
