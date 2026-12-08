# Community benchmark: one RTX 5060 Ti 16 GB, Windows 10, DDR4 — Qwen4-35B-A3B Uncensored Q4_K_M at 256K context

> Reported by @johnstamly in [issue #8826](https://github.com/Niko1221/Strata/issues/8826). Measured on 2026-12-08.

A single mid-range card on an older desktop (AM4, DDR4, PCIe 4.0 x8), with a third-party finetune that setup does not
offer, converted by hand. The **standard suite** (`strata bench run`, custom track) is in [standard-v1/](standard-v1/README.md).
The other sections are the author's own measurements: a 256K-context sweep with a needle test, the same model on llama.cpp,
and a drafter comparison. They are labelled as such.

## Hardware and software

- NVIDIA GeForce RTX 5060 Ti 16 GB (sm_120), PCIe 4.0 x8 (the card supports 5.0, the board 4.0), driver 621.24, CUDA 13.5
- AMD Ryzen 9 5900X (12 cores), 64 GB DDR4 (rated 3200, running at 2933), Windows 10 22H2 (10.0.19045)
- Model files on a Samsung 980 NVMe for the standard run (the earlier own-script runs read them from a 5,400 rpm SATA
  hard disk: same speed once loaded, ~6 min load instead of ~1 min)
- Strata terminal 0.2.29, `strata-q4-lite` 0.1.77 (`windows-x86_64-cuda13`, release build)

## Model and how it was converted

[OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF](https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF),
`Q4_K_M` (experts Q4_K/Q6_K, no in-file MTP block, `per_layer_token_embd` stored as Q5_0).

1. Trunk: `terminal/tools/qwen4_split_gguf.py --gguf <model>.gguf --out <model>-trunk40.gguf` (21.9 GB).
2. Pack: `terminal/tools/iq_pack.py --compat-bf16` (0.8 GB).
3. PLE: `--ple-gguf` points at the **stock Unsloth IQ4_NL table**, not the finetune's own Q5_0 table. The first serve stayed
   at "loading"; it worked after this change, but point 6 changed in the same step, so the cause was not isolated (the
   PLE reader does take Q5_0, #296). To avoid keeping the 31 GB stock file for one tensor, the table was written to its
   own 11.5 GB GGUF (`per_layer_token_embd.weight` plus the metadata, a byte-exact copy through the same `gguf_lib`
   reader and writer as `qwen4_split_gguf.py`); the engine accepts it as `--ple-gguf`.
4. MTP: `terminal/tools/qwen4_mtp_rt.py --experts native` on the stock file's `blk.40`, plus `data/draft_vocab.bin`.
5. Tokenizer: `terminal/tools/strata_tokenizer.py --gguf <model>.gguf` (round trip 16/16).
6. Profile: `model_name` must be a known build (`qwen4-35b-a3b-ud-q4_k_xl`) with the custom name in `aliases`, or MTP is
   silently dropped (as in #8110 and #8403).

Engine options (also in [standard-v1/config.json](standard-v1/config.json)): `--kv int8 --spec 3 --spec-min-p 0.5
--expert-cache auto --prefill 4096 --vram-reserve-mib 512 --ple-io ram --max-context 262144 --kv-resident 32768`,
neutral expert profile. VRAM in use: 15.6 GB.

## Standard suite (standard-v1, custom track)

| Case | Prompt tok/s | Decode tok/s | TTFT s |
|---|---|---|---|
| short | – | 136.8 (124.7–137.3) | 0.23 |
| prompt-4k | 2,617.9 (2,579.2–2,647.4) | 127.7 (124.0–147.3) | 1.58 |
| prompt-16k | 2,725.1 (2,674.8–2,749.9) | 129.7 (125.9–140.6) | 6.03 |

Median (min–max), n=3 each. 21 of 21 requests finished, none failed; 1 min 22 s after the model loaded.

**Sanity 8 of 12.** Tool calls 4/4, retrieval 3/4, instruction 1/4. All four failures are "not one strict JSON value", and
in all four the answer inside is correct but wrapped in a Markdown fence: I1 `{"ok": true, "count": 3}`, I2
`[-4, 1, 2, 9]`, I3 `{"project": "Orion", "build": 17}`, R4 `{"north": "N-124", "south": "S-875"}` (see
[standard-v1/outputs.jsonl](standard-v1/outputs.jsonl)). This finetune fences JSON by habit; the 3090 Ultra report (#8403)
saw the same failure class.

## Own measurements (not the standard protocol)

OpenAI-compatible requests to `strata serve`, thinking off, temperature 0, each prompt with a fresh prefix (no prompt-cache
hits). Speeds are the server's `timings`.

| Context | Prompt (tokens) | Prefill tok/s | Decode tok/s | Needles |
|---|---|---|---|---|
| 32K | short | – | 120–154 | – |
| 32K | 24,410 | 3,026–3,047 | 123–141 | – |
| 256K | short | – | 111–155 | – |
| 256K | ~19,500–24,400 | 2,628–2,747 | 121–136 | – |
| 256K | 152,007 | 2,454 (62 s) | 116 | 3/3 |
| 256K | 258,905 | 2,196 (118 s) | 91–96 | 3/3 |

- Needle test: three random codes at 2 %, 50 % and the end of a long document; the reply must return all three.
- MTP acceptance 62–83 %. Expert-cache hits 93–99 % on chat and code (0.1–0.3 % of routed experts over PCIe), 84 % on the
  259K prompt. A usage-ranked expert profile was therefore not built.
- The finetune's own MTP sidecar (`mtp-*.gguf`, converted the same way) gave the same speed as the stock `blk.40`
  drafter: 117–148 against 111–155 tok/s short decode, 68–82 % against 62–83 % acceptance.
- Same model on llama.cpp b13045 (CUDA, best `--n-cpu-moe` placement, 128K) on the same PC: 40–43 tok/s decode,
  1,000–1,670 tok/s prefill. Strata decodes about 3x faster here.
- Quality smoke test at temperature 0: 10 prompts a stock model would refuse, 0 refused; a code task (merge intervals,
  12 unit tests) 12/12; JSON-schema output 3/3 valid.

Each own-script configuration was measured once on a warm server: expect a few percent of run-to-run noise.

## Files

- [standard-v1/](standard-v1/README.md): the unedited `strata bench run` output (README.md, results.json, outputs.jsonl,
  config.json, provenance/).
