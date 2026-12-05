# Qwen4-35B-A3B on sm_86: the PR's workload board, parallel requests, and how to rerun them

The headline comparable number is Strata's own `strata bench run` standard-v1 (see the PR). This folder is the
**workload breakdown** behind it: single-request rows that each stress one part of the engine, and a parallel-request
run. Every prompt is rebuilt from text by `make_prompts.py`; nothing here is private or user data.

**The rename and refactor rows are lookup-heavy code-edit workloads**: the answer repeats most of the prompt, so prompt
lookup drafts long windows. Their gains (+69% / +44%) are not a general decode speedup. For ordinary generation read
the code, prose and plain rows (+8.3%, +4.0%, +2.6%) and the standard bench.

## Rows

All rows use Qwen4-35B-A3B UD-IQ4_XS (Unsloth), the model's chat template with thinking off, greedy decoding, one
fresh `strata generate` process per run. Speeds are the engine's own `decode` / `prefill` lines.

| Row | Prompt (tokens) | Output | What it measures |
|---|---|---|---|
| rename | `terminal/tools/monitor_soak.py` from this repo (3,942) + "rename the attribute `failures` to `failed_requests` everywhere, change nothing else, reply with the whole file" | up to 1,024 tokens: the model writes the whole file back with one identifier renamed | decode on an edit whose output is mostly a copy of the prompt (prompt-lookup drafting, wide verify windows) |
| refactor | `terminal/tools/test_setup_model_pins.py` from this repo (4,342) + "add one-line docstrings and type hints, change nothing else, reply with the whole file" | up to 1,024 tokens: the whole file back with small insertions | decode on an edit with shorter copied runs than rename |
| code | "Write a Python implementation of quicksort with comments explaining each step." (36) | 512 tokens | decode on new code: MTP drafting, little to look up |
| prose | "Write a detailed 800-word essay explaining transformer attention." (36) | 512 tokens | decode on prose: MTP drafting, the least predictable text |
| plain code / plain prose | the code / prose prompts | 512 tokens | decode with no drafts at all (`--spec 2 --lookup-max-t 0 --suffix-draft 0`: one verified token per round): the raw decode kernels |
| 8K prefill | the first 8,192 tokens of wikitext-2 test, raw text | 2 tokens | prompt processing speed at 8K (`--prefill auto`) |
| 64K prefill | the first 65,536 wikitext-2 tokens in the user turn, then the prose task (65,572) | 2 tokens | prompt processing speed at 64K |

Arms:
- **upstream**: upstream's binary on its own Qwen4 MTP command (`--spec 4 --spec-min-p 0.35`).
- **this PR**: this branch's binary on the same command without `--spec-min-p` (its sm_86 defaults apply).
- **+ DFlash2** (code-edit / code / prose rows only): this branch plus `--draft dflash2 --draft-model df2-q8.pack --draft-tap block-input`.
- plain and prefill rows: upstream vs this PR, both with the no-draft flags above.

Protocol: RTX 3090 at a 350 W power limit; one warm-up run per arm (the code row); then 3 rounds back to back with the
arm order rotated per round (upstream / PR / DFlash2, then DFlash2 / PR / upstream, then PR / DFlash2 / upstream); the
reported cell is the median of the 3 rounds. Each cell's output ids are also compared across rounds and arms.

## Setup

1. The model: Unsloth `Qwen4-35B-A3B-UD-IQ4_XS-0000{1,2}-of-00002.gguf` and its `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf`.
2. The pack, as in `docs/QWEN4_35B.md` (into one directory, `PACK_DIR`):

   ```sh
   python terminal/tools/qwen4_split_gguf.py --gguf Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --out PACK_DIR/trunk40.gguf
   python terminal/tools/iq_pack.py --gguf PACK_DIR/trunk40.gguf --out PACK_DIR/pack-trunk40 --compat-bf16
   python terminal/tools/qwen4_mtp_rt.py --gguf MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf --out PACK_DIR/rt-q4_0-dvocab --experts q4_0
   cp terminal/data/draft_vocab_en.bin PACK_DIR/rt-q4_0-dvocab/draft_vocab.bin
   python terminal/tools/make_profile.py --no-base --n-layer 40 --n-expert 256 --out PACK_DIR/expert-profile-40x256.bin
   ```

3. The DFlash2 drafter (for the DFlash2 column): `RadixArk/Qwen4-35B-A3B-Dflash2`, packed with
   `python terminal/tools/dflash2_pack.py model.safetensors config.json df2-q8.pack --source RadixArk/Qwen4-35B-A3B-Dflash2`.
4. The prompts: `python bench/qwen4-sm86-board/make_prompts.py Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf PROMPTS`
   (fetches wikitext-2 by name; needs `jinja2`, `huggingface_hub`, `pyarrow`).
5. Two builds, CUDA 13, `-DCMAKE_CUDA_ARCHITECTURES=86 -DSTRATA_GEOMETRY=q4_lite`: upstream/main and this branch.

## The board

```sh
UP=upstream/strata OURS=pr/strata GGUF_DIR=... PACK_DIR=... PROMPTS=... DF2_PACK=df2-q8.pack OUT=board \
  bench/qwen4-sm86-board/board.sh
```

Every run's command line is fixed in `board.sh`. The common flags:

```
--pack PACK_DIR/pack-trunk40 --native PACK_DIR/trunk40.gguf --ple-gguf Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf
--ple-io ram --kv int8 --max-context 262144 --vram-reserve-mib 64
--expert-profile PACK_DIR/expert-profile-40x256.bin --expert-cache 10240
```

`SAMPLED=1 board.sh` runs the recommended-sampling rows (rename, refactor, code, prose) with
`--temperature 1.0 --top-p 0.95 --top-k 20 --seed 1234` added (`--seed` turns sampling on; min_p 0 and no penalties are
the engine's defaults).

Every greedy run adds the row's `--prefill 512|auto --tokens-file PROMPTS/<row>.ids --max-new 512|1024|2` and the arm's drafting flags.
`board.txt` gets one line per run (decode tok/s, prefill tok/s, tokens per verify round, an md5 of the output ids, rc).

## Parallel requests

`serve.server --parallel 8` on the same model (`--expert-cache auto --vram-reserve-mib 256`, 32K context per stream,
`--max-context 32768`, the same MTP flags), then `conc_client.py URL chat C TEMP out.json` for C = 1, 2, 4, 8 at
temperature 0 and 1: C simultaneous 512-token chat streams (eight fixed "explain X in 800 words" topics), aggregate
tok/s = all generated tokens / wall time from the first request to the last token. Two rounds, arm order ABBA.
