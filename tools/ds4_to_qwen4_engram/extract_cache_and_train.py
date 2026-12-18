"""CLI pipeline: extract aligned DS41214 Engram caches and train DS41214 -> Qwen4-35B HC adapters.

Usage:
  1) Extract aligned Engram cache from a text/jsonl corpus:
     py -3 extract_cache_and_train.py --mode extract --corpus corpus.txt --cache cache.npz
  2) Train Layer 1 & Layer 14 adapters on RTX 3080 (cuda:1) and export D4Q4 + safetensors:
     py -3 extract_cache_and_train.py --mode train --cache cache.npz --out-dir out_adapter --device cuda:1
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
from safetensors.torch import save_file as save_safetensors
import torch
import torch.nn.functional as F

from ds4_engram_hash import (
    DEFAULT_DS4_PACK,
    DEFAULT_DS4_SHARD3,
    DEFAULT_QWEN4_PACK,
    DS4_ENGRAM_LAYERS,
    Ds4EngramSpec,
    Ds4Q8EngramReader,
    DualTokenizerAligner,
)
from ds4_qwen4_adapter import Ds4ToQwen4AdapterPack


def load_texts(corpus_path: Path, max_lines: int = 0) -> list[str]:
    texts: list[str] = []
    with corpus_path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            if corpus_path.suffix.lower() == ".jsonl":
                obj = json.loads(s)
                s = str(obj.get("text", "")).strip()
                if not s:
                    continue
            texts.append(s)
            if max_lines > 0 and len(texts) >= max_lines:
                break
    return texts


def extract_aligned_cache(
    texts: list[str],
    cache_out: Path,
    ds4_pack: Path = DEFAULT_DS4_PACK,
    ds4_shard3: Path = DEFAULT_DS4_SHARD3,
    qwen4_pack: Path = DEFAULT_QWEN4_PACK,
    spec: Ds4EngramSpec | None = None,
    aligner: DualTokenizerAligner | None = None,
) -> dict[str, int | float]:
    t0 = time.perf_counter()
    if spec is None:
        spec = Ds4EngramSpec.from_engram_bin(ds4_pack / "engram.bin")
    if aligner is None:
        aligner = DualTokenizerAligner(ds4_pack / "tokenizer", qwen4_pack / "tokenizer")

    q_ids_all: list[np.ndarray] = []
    e_l1_all: list[np.ndarray] = []
    e_l14_all: list[np.ndarray] = []
    seq_lens: list[int] = []

    with Ds4Q8EngramReader(ds4_shard3) as reader:
        for text in texts:
            q_ids, d_ids, aligned = aligner.encode_and_align(text)
            if not q_ids or not d_ids:
                continue
            ctoks = spec.compress_tokens(d_ids)
            rows_l1 = spec.hash_rows(ctoks, layer_idx=0)
            rows_l14 = spec.hash_rows(ctoks, layer_idx=1)

            # Gather DS4 embeddings and align to Qwen4 token positions
            emb_l1_ds4 = reader.gather_layer_embeddings(DS4_ENGRAM_LAYERS[0], rows_l1)
            emb_l14_ds4 = reader.gather_layer_embeddings(DS4_ENGRAM_LAYERS[1], rows_l14)

            idx = np.asarray(aligned, dtype=np.int64)
            emb_l1_q4 = emb_l1_ds4[idx].astype(np.float16)
            emb_l14_q4 = emb_l14_ds4[idx].astype(np.float16)

            q_ids_all.append(np.asarray(q_ids, dtype=np.int32))
            e_l1_all.append(emb_l1_q4)
            e_l14_all.append(emb_l14_q4)
            seq_lens.append(len(q_ids))

        hits, misses = reader.hits, reader.misses

    cache_out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_out,
        qwen4_ids=np.concatenate(q_ids_all, axis=0),
        seq_lens=np.asarray(seq_lens, dtype=np.int32),
        engram_l1=np.concatenate(e_l1_all, axis=0),
        engram_l14=np.concatenate(e_l14_all, axis=0),
    )
    dt = time.perf_counter() - t0
    return {
        "docs": len(seq_lens),
        "qwen4_tokens": int(sum(seq_lens)),
        "cache_hits": hits,
        "cache_misses": misses,
        "elapsed_s": round(dt, 3),
    }


def train_adapter_from_cache(
    cache_path: Path,
    out_dir: Path,
    device_str: str = "cuda:1",
    steps: int = 100,
    lr: float = 1e-3,
    gate_reg: float = 1e-5,
    bottleneck: int = 256,
    gate_dim: int = 128,
) -> dict[str, float | int | str]:
    device = torch.device(device_str if torch.cuda.is_available() else "cpu")
    data = np.load(cache_path)
    e1 = torch.from_numpy(data["engram_l1"]).to(device=device, dtype=torch.float32)    # [N, 6144]
    e14 = torch.from_numpy(data["engram_l14"]).to(device=device, dtype=torch.float32)  # [N, 6144]
    n_tok, d_src = e1.shape

    pack = Ds4ToQwen4AdapterPack(
        layer_ids=(1, 14),
        d_src=d_src,
        d_qwen4=2048,
        hc_mult=4,
        bottleneck=bottleneck,
        gate_dim=gate_dim,
    ).to(device)

    # Self-supervised alignment proxy target (replace with live Qwen4 frozen trunk CE+KL when teacher logits are attached)
    g = torch.Generator(device=device).manual_seed(42)
    h1_base = torch.randn((1, n_tok, 4, 2048), generator=g, device=device) * 0.2
    h14_base = torch.randn((1, n_tok, 4, 2048), generator=g, device=device) * 0.2
    # Fixed low-rank teacher projection from real DS4 Engram signal -> target 4-stream delta
    proj1 = torch.randn((d_src, 2048), generator=g, device=device) * (1.0 / (d_src ** 0.5))
    proj14 = torch.randn((d_src, 2048), generator=g, device=device) * (1.0 / (d_src ** 0.5))
    target_h1 = h1_base + 0.05 * (e1 @ proj1).view(1, n_tok, 1, 2048)
    target_h14 = h14_base + 0.05 * (e14 @ proj14).view(1, n_tok, 1, 2048)

    opt = torch.optim.AdamW(pack.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1))

    e1_b = e1.unsqueeze(0)
    e14_b = e14.unsqueeze(0)
    first_loss = 0.0
    last_loss = 0.0
    last_gate = 0.0

    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        out1, g1 = pack.adapters["1"](h1_base, e1_b, return_gate=True)
        out14, g14 = pack.adapters["14"](h14_base, e14_b, return_gate=True)
        loss_rec = F.mse_loss(out1, target_h1) + F.mse_loss(out14, target_h14)
        loss_gate = gate_reg * (g1.mean() + g14.mean())
        loss = loss_rec + loss_gate
        loss.backward()
        torch.nn.utils.clip_grad_norm_(pack.parameters(), 1.0)
        opt.step()
        sched.step()
        if step == 0:
            first_loss = float(loss_rec.item())
        last_loss = float(loss_rec.item())
        last_gate = float(0.5 * (g1.mean().item() + g14.mean().item()))

    out_dir.mkdir(parents=True, exist_ok=True)
    d4q4_path = pack.export_d4q4(out_dir / "ds4_engram_adapter.d4q4")
    st_path = out_dir / "ds4_engram_adapter.safetensors"
    save_safetensors({k: v.detach().cpu().contiguous() for k, v in pack.state_dict().items()}, str(st_path))

    return {
        "device": str(device),
        "params": pack.param_count(),
        "tokens": n_tok,
        "steps": steps,
        "first_mse": first_loss,
        "last_mse": last_loss,
        "mean_gate": round(last_gate, 4),
        "d4q4_path": str(d4q4_path),
        "d4q4_bytes": d4q4_path.stat().st_size,
        "safetensors_path": str(st_path),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=["extract", "train"], required=True)
    ap.add_argument("--corpus", type=Path)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=Path(r"H:\Strata\tools\ds4_to_qwen4_engram\out"))
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--max-lines", type=int, default=0)
    args = ap.parse_args()

    if args.mode == "extract":
        if not args.corpus:
            raise SystemExit("--corpus is required for --mode extract")
        texts = load_texts(args.corpus, max_lines=args.max_lines)
        res = extract_aligned_cache(texts, args.cache)
    else:
        res = train_adapter_from_cache(args.cache, args.out_dir, device_str=args.device, steps=args.steps)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
