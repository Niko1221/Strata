# q36 flash-attention prompt kernel (`STRATA_Q36_FA=1`) on an RX 9070 XT

The runs behind the [QWEN36.md](../../QWEN36.md#long-prompts-on-rdna4-flash-attention-opt-in) section. One machine, one
binary per comparison, the switch the only difference.

## Machine and software

- AMD Radeon RX 9070 XT 16 GB (gfx1201), AMD Ryzen 9 9950X3D, 92 GB RAM, Pop!_OS 24.04 (Linux 7.2), ROCm 7.2.4.
- Strata built from source (`setup.sh`'s HIP flags, `-DCMAKE_HIP_ARCHITECTURES=gfx1201`), main at 68d642db5 plus this
  change. The q36 attention GEMMs are plain hipBLAS.
- Models: [unsloth/Qwen3.6-35B-A3B-MTP-GGUF](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF) revision
  5bc3e238d916f48a861bac2f8a1990a0e9b7e98d, `Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf`, sha256
  55983c5a75a1ab969824077b3bb3de4146e82a9234072b48ad4e8f92ad3fe9f1 (the LFS oid on the Hub, checked after download); Ornith-1.5-35B Q5_K_M (a Qwen3.6-35B-A3B
  fine-tune, `ornith-ai/Ornith-1.5-35B-A3B-GGUF`, `Ornith-1.5-35B-Q5_K_M.gguf`, sha256 91df97de5845100e850b4b5ec5ff35695382020b880fad6f7f51787b3a953bd0).
- Engine flags: `--kv fp8 --mtp 1 --prefill auto` (chunk 2048, hybrid experts). UD-Q4_K_XL `--expert-vram 1.6
  --max-context 196608` (the file keeps more weights on the GPU than Ornith; this leaves 2 GB free on the 16 GB card);
  Ornith `--expert-vram 2.6 --max-context 262144`.

## Speed (`ab/`)

```sh
python terminal/tools/ab_engine.py CONFIG.json GEMM:exe=STRATA FA:exe=STRATA,STRATA_Q36_FA=1 \
    --rounds 5 --max-new 300 --long-words W --log ab/ud-W.jsonl        # W = 14000, 42000, 84000, 120000
```

Each round starts the server once per arm (the order alternates), warms it with one short answer, then sends three
short chats and the long prompt. 5 rounds on UD-Q4_K_XL, 3 on Ornith. `ab/summary.txt` (from `python ab/summarize.py`)
is the long prompt's median (min-max) per arm; every request is in the `.jsonl` files. Every FA round's engine log
said `prompt attention on the flash-attention kernel (STRATA_Q36_FA, gfx1201)`.

## Exactness

- `parity-gate.txt`: `terminal/tools/qwen35/q36_solo_gate.py` (the 10 parity prompts x 128 greedy tokens, UD-Q4_K_XL,
  `--max-context 32768 --kv fp8 --expert-vram 2.6`) on untouched main and on this branch, compared with
  `q36_cmp_gate.py`. Unset: 10 of 10 identical. `STRATA_Q36_FA=1`: 3 of 10 identical, the others differ from token 7
  to 27 (the kernel adds the scores in another order).
- Unset, the forced logits of two 8K-token prompts (49 steps, full vocabulary) were byte-identical to main's (`cmp`).
- `check-kv-types.txt`: `STRATA_Q36_FA_HIP_CHECK` (kernel and GEMMs on the same inputs) on UD-Q4_K_XL with each
  `--kv` type: worst max_abs / max|ref| and worst per-head cosine over the sampled layer chunks.
- `quality-kl.txt`: teacher-forced, Ornith. Items are real text: Strata's `docs/*.md` and `engine/src/**/*.cu`
  concatenated and tokenized, a prompt of N tokens cut at 1/7 of the stream and the 48 tokens that really follow it
  (no engine wrote them). One CLI run per arm (`--tokens ... --force ... --dump-full-logits`): the GEMMs (`--prefill
  auto`), the kernel, and the GEMMs with `--prefill 1024` (the chunk-size difference QWEN36.md describes, as the noise
  reference). Per item: mean / max KL(GEMMs || arm) over the 49 steps, top-1 agreement, NLL of the true tokens. The 8K
  to 98K items ran with the kernel before its last speed-up and the 140K items with the final one; the two give
  bit-identical output on every shape compared (T 2048 at prefixes 0 to 97,752 and uneven shapes).

## Not covered here

Full-VRAM (non-hybrid) placement, `--batch`, other cards (gfx1200, the R9700), Windows. With `--batch 2`,
`q36_batch_gate.py --slots 2 --waves --long 2500` failed on this machine on untouched main as well, with the switch
unset (0 of 2 slots identical to solo); with the switch set it failed the same way (1 of 2).
