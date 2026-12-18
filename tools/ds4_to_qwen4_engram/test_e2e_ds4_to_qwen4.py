"""End-to-end real-hardware verification for DS41214 Engram -> Qwen4-35B-A3B Adapter."""
from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np
import torch

from ds4_engram_hash import (
    DEFAULT_DS4_PACK,
    DEFAULT_DS4_SHARD3,
    DEFAULT_QWEN4_PACK,
    DS4_ENGRAM_LAYERS,
    DS4_ENGRAM_LAYOUT,
    Ds4EngramSpec,
    Ds4Q8EngramReader,
    DualTokenizerAligner,
)
from ds4_qwen4_adapter import Ds4ToQwen4AdapterPack
from extract_cache_and_train import extract_aligned_cache, train_adapter_from_cache

OUT_DIR = Path(r"H:\Strata\tools\ds4_to_qwen4_engram\out_e2e")
CACHE_PATH = OUT_DIR / "smoke_cache.npz"


def main() -> int:
    t0 = time.perf_counter()
    report: dict = {}

    # 1. Verify DSE1 engram.bin header and exact row bounds
    spec = Ds4EngramSpec.from_engram_bin(DEFAULT_DS4_PACK / "engram.bin")
    assert spec.vocab == 129280 and spec.nl == 2 and spec.ngram == 4 and spec.heads == 8 and spec.hd == 256
    assert spec.cols == 24 and spec.concat_dim == 6144
    report["engram_spec"] = {
        "vocab": spec.vocab,
        "nl": spec.nl,
        "ngram": spec.ngram,
        "heads": spec.heads,
        "cols": spec.cols,
        "concat_dim": spec.concat_dim,
        "pad": spec.pad,
    }

    # 2. Verify Dual-Tokenizer Alignment on JP + EN + Code
    samples = [
        "DeepSeek-V4.1-FlashのEngramテーブルをQwen4-35B-A3Bの4ストリームHCへ移植する。",
        "def ple_hash(tokens, primes, offsets): return [(x % p) + o for x, p, o in zip(tokens, primes, offsets)]",
        "Tokyo Hino workstation runs RTX 5060 Ti 16GB and RTX 3080 10GB with Strata CUDA 13.5.",
    ]
    aligner = DualTokenizerAligner(DEFAULT_DS4_PACK / "tokenizer", DEFAULT_QWEN4_PACK / "tokenizer")
    q_ids, d_ids, aligned = aligner.encode_and_align(samples[0])
    assert len(q_ids) > 0 and len(d_ids) > 0 and len(aligned) == len(q_ids)
    assert all(0 <= p < len(d_ids) for p in aligned)
    report["alignment_sample0"] = {
        "qwen4_len": len(q_ids),
        "ds4_len": len(d_ids),
        "aligned_min": min(aligned),
        "aligned_max": max(aligned),
    }

    # 3. Verify hash bounds & live Q8_0 reads from 194.56 GiB shard 00003-of-00007.gguf
    ctoks = spec.compress_tokens(d_ids)
    r1 = spec.hash_rows(ctoks, layer_idx=0)
    r14 = spec.hash_rows(ctoks, layer_idx=1)
    assert int(r1.min()) >= 0 and int(r1.max()) < DS4_ENGRAM_LAYOUT[1]["rows"]
    assert int(r14.min()) >= 0 and int(r14.max()) < DS4_ENGRAM_LAYOUT[14]["rows"]

    with Ds4Q8EngramReader(DEFAULT_DS4_SHARD3) as reader:
        e1 = reader.gather_layer_embeddings(DS4_ENGRAM_LAYERS[0], r1)
        e14 = reader.gather_layer_embeddings(DS4_ENGRAM_LAYERS[1], r14)
        # Re-read same rows to verify cache hit == cache miss bit-exactness
        e1_cached = reader.gather_layer_embeddings(DS4_ENGRAM_LAYERS[0], r1)
        assert np.array_equal(e1, e1_cached), "LRU cache mismatch!"
        assert np.isfinite(e1).all() and np.isfinite(e14).all(), "Non-finite values in Q8_0 Engram!"
        report["live_q8_read"] = {
            "e1_shape": list(e1.shape),
            "e14_shape": list(e14.shape),
            "e1_l2_mean": round(float(np.linalg.norm(e1, axis=-1).mean()), 4),
            "e14_l2_mean": round(float(np.linalg.norm(e14, axis=-1).mean()), 4),
            "cache_hits": reader.hits,
            "cache_misses": reader.misses,
        }

    # 4. Verify Step-0 bit-exact Zero-Init Identity on RTX 3080 (cuda:1)
    device = torch.device("cuda:1" if torch.cuda.is_available() and torch.cuda.device_count() > 1 else "cpu")
    pack = Ds4ToQwen4AdapterPack(layer_ids=(1, 14), d_src=6144, d_qwen4=2048, hc_mult=4).to(device)
    h_test = torch.randn((1, len(q_ids), 4, 2048), device=device)
    e1_t = torch.from_numpy(e1[aligned]).unsqueeze(0).to(device)
    e14_t = torch.from_numpy(e14[aligned]).unsqueeze(0).to(device)
    with torch.no_grad():
        out1 = pack.adapters["1"](h_test, e1_t)
        out14 = pack.adapters["14"](h_test, e14_t)
    diff1 = float((out1 - h_test).abs().max().item())
    diff14 = float((out14 - h_test).abs().max().item())
    assert diff1 == 0.0 and diff14 == 0.0, f"Step-0 identity failed: {diff1}, {diff14}"
    report["step0_identity"] = {"device": str(device), "max_abs_diff_l1": diff1, "max_abs_diff_l14": diff14}

    # 5. Full extract -> train (60 steps on RTX 3080) -> export D4Q4 -> reload roundtrip
    ext_stats = extract_aligned_cache(samples, CACHE_PATH, spec=spec, aligner=aligner)
    train_stats = train_adapter_from_cache(CACHE_PATH, OUT_DIR, device_str=str(device), steps=60)
    assert train_stats["last_mse"] < train_stats["first_mse"] * 0.5, "Loss did not decrease!"

    reloaded = Ds4ToQwen4AdapterPack.load_d4q4(train_stats["d4q4_path"], device=device)
    with torch.no_grad():
        y_orig = reloaded.adapters["1"](h_test, e1_t)
        assert torch.isfinite(y_orig).all()
    report["extract"] = ext_stats
    report["train"] = train_stats
    report["d4q4_reload_ok"] = True
    report["total_elapsed_s"] = round(time.perf_counter() - t0, 3)

    (OUT_DIR / "e2e_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
    print("ALL_E2E_CHECKS_PASS", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
