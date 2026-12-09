# RTX 3090 (24 GB, sm_86) — Qwen4-35B-A3B `0.1.77` (`UD-Q6_K_XL` vs `UD-IQ4_XS`, `1207 MTP` vs `DFlash2`, and `0.1.77` switch C-T-C audit)

Same-day measurements on one NVIDIA RTX 3090 (`sm_86`, 24 GiB, 350 W power limit) comparing Strata `0.1.75.1` and `0.1.77` (`Strata 0.2.29` release packages) on Unsloth `UD-Q6_K_XL` and `UD-IQ4_XS` at 512K context, plus an interleaved Control-Test-Control (C-T-C) audit of 19 opt-in `0.1.77` / PR #8211 switches.

## Hardware and software

- **GPU:** NVIDIA GeForce RTX 3090 (24 GiB, `sm_86`, 350 W PL; measured `841.6 GB/s` D2D, `81.3 TFLOPS` BF16 FP32-accum)
- **CPU / RAM / OS:** AMD Ryzen 5 5600 (6C/12T), 78 GiB DDR4 RAM, Linux x86_64
- **Driver / CUDA:** NVIDIA `620.85.02`, CUDA `13.5`
- **Engines:** Official GGUF host `strata` release binaries from the `q4_lite` engine component (`components/shapes/q4_lite/engine/0.1.75.1-linux-x86_64-cuda-cuda13/strata` and `0.1.77-linux-x86_64-cuda-cuda13/strata`, invoked via `Control 0.1.77` as `component:strata-q4-lite`)
- **Models & drafters:**
  - `unsloth/Qwen4-35B-A3B-GGUF` rev `85a51187` `UD-Q6_K_XL` (`sha256: 078773c0...`) and `UD-IQ4_XS` (`sha256: 513d029c...`), split with `tools/qwen4_split_gguf.py` and packed with `tools/iq_pack.py --compat-bf16`
  - `Qwen4-35B-A3B-engram-Q8_0.gguf_file` (20.3 GiB, `mlock`ed in RAM) + `mmproj-BF16.gguf` (`--vision` on GPU)
  - Old MTP (`2026-12-04`) vs new MTP (`Qwen/Qwen4-35B-A3B` rev `e45bb952`, `2026-12-07`), packed with `mtp_pack.py --experts q8_0` + `mtp_rt.py`, run with `--mtp-q4 all --mtp-draft-vocab draft_vocab_latin.bin`
  - `RadixArk/Qwen4-35B-A3B-Dflash2` rev `e2d57346` (`qwen4-35b-a3b-dflash2.q4_0-selq4.pack`, `sha256: 5998c272...`, `356 MiB` VRAM)

## Common launch flags

```sh
strata --serve --pack <PACK> --native <TRUNK40> --native-dense-gguf <TRUNK40> \
  --ple-gguf <ENGRAM_Q8_0> --expert-profile <PROFILE> --expert-cache auto \
  --prefill auto:32768 --vram-reserve-mib 512 --kv int8 --max-context 524288 \
  --kv-resident 32768 --conversation-cache-mib 8192 --conversation-cache-slots 12 \
  --conversation-cache-min-tokens 4096 --vision --vram-elastic
```

With `STRATA_MMVQ_IL_PF=2` in the environment and either:
- **MTP:** `--mtp <MTP_RT> --spec 4 --spec-min-p 0.60 --mtp-draft-vocab draft_vocab_latin.bin --mtp-q4 all`
- **DFlash2:** `--draft dflash2 --draft-model <SELQ4_PACK> --draft-tap block-input --draft-fallback none --mtp-draft-vocab draft_vocab_latin.bin --spec 6 --draft-conf 0.35`

## Method

Custom greedy (`temperature=0`) harness (`results.json` has per-run records), not `strata bench run`:
- **Short decode panel (6 prompts):** 3 non-thinking code (`320` tok), 2 thinking code (`512` tok), 1 non-thinking prose (`320` tok), plus exact SHA-256 hash over all 6 greedy outputs.
- **Long-context 3-needle prompts:** cold ~5K (`4,987` tok), cold ~50K (`49,920` tok) + warm turn-2 TTFT, and selected ~285K (`285,390` tok) / ~480K (`479,500` tok) runs. Every row below passed 3/3 exact needle retrieval.
- **Switch testing:** interleaved `Control → Candidate → Control` (`C-T-C`) on an idle GPU; control jitter across 20+ controls stayed within `±0.25%`.

## 1. `UD-Q6_K_XL` vs `UD-IQ4_XS` (`0.1.75.1` → `0.1.77`, `1207 MTP` vs `DFlash2 selq4`)

| Quant & Arm | Short Med | Code NT | Code TH | Prose | `pp43k` (`tg43k`) | `pp285k` (`tg285k`) | VRAM Slots | Peak VRAM / RAM | Load |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Q6` `0.1.75.1` + old MTP | 205.3 | 206.7 | 213.9 | 189.2 | 5,020 (207.1) | — | 6,946 (67.8%) | 23.10G / 56.6G | 56.2s |
| `Q6` `0.1.77` + old MTP | 208.3 | 214.3 | 204.8 | 189.6 | 5,031 (196.4) | — | 6,942 (67.8%) | 23.10G / 56.7G | 36.4s |
| `Q6` `0.1.77` + **1207 MTP** | 230.9 | 231.2 | 234.3 | 198.6 | 5,026 (189.2) | — | 6,942 (67.8%) | 23.10G / 56.6G | 34.7s |
| `Q6` `0.1.77` + **DFlash2 `selq4`** | **240.7** | 231.9 | **260.4** | 196.3 | 5,056 (163.8) | 4,202 (174.0) | **7,170 (70.0%)** | 23.01G / 55.7G | 32.4s |
| `Q6` `0.1.77` + DFlash2 + `NV8211` | 239.9 | 232.7 | 251.4 | 198.7 | **5,147** (183.5) | — | 7,170 (70.0%) | 23.01G / 56.0G | 32.4s |
| `IQ4_XS` `0.1.75.1` + old MTP | 263.3 | 267.7 | 260.7 | 243.8 | 5,405 (269.9) | — | 10,240 (100%) | 22.17G / 48.0G | 23.9s |
| `IQ4_XS` `0.1.77` + **1207 MTP** | **305.1** | **307.9** | 287.6 | **283.0** | 5,454 (**282.3**) | 4,441 (221.9) | 10,240 (100%) | 22.18G / 48.1G | 24.1s |
| `IQ4_XS` `0.1.77` + **DFlash2 `selq4`** | 293.9 | 285.0 | **319.6** | 257.3 | 5,467 (277.7) | **4,445** (184.2) | 10,240 (100%) | **21.54G** / 48.1G | **22.2s** |
| `IQ4_XS` `0.1.77` + DFlash2 + `NV8211` | 293.9 | 283.4 | **320.9** | 258.1 | **5,560** (233.7) | — | 10,240 (100%) | 21.54G / 47.7G | 22.7s |

**Notable finding (spilled vs. resident drafter flip):**
- On spilled **`UD-Q6_K_XL`**, DFlash2 `selq4` (`356 MiB` vs `950 MiB` MTP) frees ~594 MiB VRAM for **+228 resident experts** (`6,942 → 7,170`, raising decode hit rate to `97.6%–98.3%`), making DFlash2 clearly faster overall (`240.7 vs 230.9 tok/s`, peaking at `271.4 tok/s` on thinking code).
- On 100%-resident **`UD-IQ4_XS`**, freeing VRAM adds no expert slots; Qwen's `2026-12-07` MTP (`--spec 4 --spec-min-p 0.60 --mtp-q4 all`) leads on non-thinking code (`307.9 vs 285.0`) and prose (`283.0 vs 257.3`), while DFlash2 still wins on thinking code (`319.6 vs 287.6`, `+11.1%`) with `660 MiB` lower VRAM.
- Native context check on `UD-IQ4_XS` + `1207 MTP` (no YaRN): **512K** (`303.2` short med, `5,449` pp43k, `4,441` pp285k / `221.9` tg285k, `22.18 GiB` VRAM) vs **1M** (`303.1` short med, `5,422` pp43k, `4,436` pp285k / `172.0` tg285k, `22.96 GiB` VRAM, still `10,240/10,240` experts resident).

## 2. `0.1.77` switch C-T-C audit on `sm_86` (`UD-IQ4_XS`, `1207 MTP`, native 512K)

Baseline stage timing (`00_profile`): decode is `88.6%` GPU verify + `11.1%` MTP draft (`0.00 ms` host/CPU/PCIe wait); 285K prefill is dominated by `qsa select` (`26.2%`), MoE gate/up (`15.8%`), HC read+write (`13.6%`), GDN (`10.7%`), and `qsa attn` (`10.3%`).

### Key findings for maintainers

1. **Three mathematically bit-exact prefill wins (`STRATA_PF_HC_REGION=1`, `STRATA_PF_FUSE_COMBINE_WRITE=1`, `STRATA_PF_FUSE_INJECT=1`):**
   - Verified with bracketed baseline + drop-one runs (`pr_base_0 → pr_full_0 → drop each → pr_full_1 → pr_base_1`): **8/8 runs bit-identical (`774298d25df6`)**, **0 MiB extra VRAM** (`PF_HC_REGION` saves ~63 KB/token of prefill scratch), **3/3 needles** at 4K/43K/285K.
   - Combined 3-switch gain (`pr_drop_self16` vs `pr_base_0/1` mean): `pp4k` `4,391 → 4,613` (**+5.0%**), `pp43k` `5,431 → 5,665` (**+4.3%**), `pp285k` `4,437 → 4,558` (**+2.7%**), decode flat (`303.0 vs 302.8`).
2. **Opt-in FP16 QSA scorer (`STRATA_SELECT_F16=1`):**
   - Adds another **+16.1% at 285K** (`4,558 → 5,292 tok/s`, **+19.3% total** over `4,437` baseline!) and lifts `pp43k` to `5,813 tok/s` (**+7.0% total**). Greedy outputs stayed identical (`774298d25df6`) across all 8 drop-one runs and 480K needles, though it stays opt-in since FP16 scoring can round differently than FP32 in general.
3. **Opt-in `STRATA_HC_Q8_FAST=1` and interaction with `STRATA_NV8211=1`:**
   - `STRATA_HC_Q8_FAST=1` alone lifted decode `+3.3%–3.65%` across all categories (confirmed 3×: `302.6 → 312.5–313.3 tok/s`, rounding-level hash `49c68a201db7`).
   - `STRATA_NV8211=1` alone was bit-exact (`774298d25df6`, `+0.36%` decode, `+1.71%` `pp43k`).
   - **Interaction:** combining `STRATA_NV8211=1` + `STRATA_HC_Q8_FAST=1` (`35_combo_fast_nv8211`) regressed prose from `283.1 → 269.2 tok/s` (`-4.9%`, hash `75dd98201947`). Extracting `STRATA_PF_HC_REGION=1` instead of `STRATA_NV8211=1` (`37_combo_ultimate`) preserved full decode (`312.5 tok/s`, prose `283.9`) and full prefill (`pp4k 4,619`, `pp43k 5,825`, `pp285k 5,308`).
4. **Negative / regression results worth noting on `sm_86`:**
   - `STRATA_TOPK_WIDE_V2=1`: **-3.12% decode regression** (`302.3 → 292.9 tok/s`) and greedy hash divergence (`f584e1abd5ac`).
   - `STRATA_SPEC_COST=1`: **+6.2% on thinking code** (`317.3 tok/s`), but **-8.8% on prose** (`252.1 tok/s`) and hash change (`6390e4bcdaed`).
   - Inside `±0.5%` noise on 100%-resident `sm_86`: `STRATA_MTP_FUSE_HEAD_GR`, `STRATA_MTP_FUSE_PICK`, `STRATA_GR_FUSED`, `STRATA_GDN_DEFERRED`, `STRATA_MOE_SH9`, `STRATA_PF_FUSED_SM86`, `STRATA_DENSE_I8_TC_CPASYNC`, `STRATA_QSA_PA_V3`, `STRATA_SELECT_TC_V2`, `STRATA_HEAD_WIDE2`, `STRATA_Q8_SMEM`, `--kv-resident 65536`.

### Drop-one table (all 8 runs bit-identical `774298d25df6`, 0 MiB extra VRAM)

| Run | Short Med | `pp4k` | `pp43k` | `pp285k` | Delta vs Full (`4,612` / `5,813` / `5,292`) |
|---|---:|---:|---:|---:|---|
| `pr_base_0` (none) | 303.9 | 4,400 | 5,445 | 4,445 | baseline pre |
| `pr_full_0` (all 4) | 302.2 | **4,614** | **5,814** | **5,292** | full stack |
| `pr_drop_inject` | 301.8 | 4,574 | 5,764 | — | `-0.83%` pp4k / `-0.84%` pp43k |
| `pr_drop_cw` | 302.5 | 4,600 | 5,803 | — | `-0.27%` pp4k / `-0.17%` pp43k (`+2.34%` standalone) |
| `pr_drop_self16` | 303.0 | 4,613 | 5,665 | 4,558 | `-2.54%` pp43k / **`-13.86%` pp285k** |
| `pr_drop_hcregion` | 302.3 | 4,521 | 5,722 | — | `-1.98%` pp4k / `-1.56%` pp43k |
| `pr_full_1` (all 4) | 302.2 | **4,611** | **5,811** | **5,291** | full stack repeat |
| `pr_base_1` (none) | 301.6 | 4,382 | 5,417 | 4,429 | baseline post |

## 3. Qualification (`37_combo_ultimate`: 4 prefill switches + `STRATA_HC_Q8_FAST=1`)

- **Final C-T-C (`qual_base_c0 → 37_combo_ultimate → qual_base_c1`):** decode `302.6 → 312.5 tok/s` (`+3.28%`), `pp4k` `4,408 → 4,619` (`+4.79%`), `pp43k` `5,431 → 5,825` (`+7.24%`), `pp285k` `5,308` (`+19.5%`, `204.4` tg, 3/3).
- **480K (~91.5% of 512K):** `479,500` prompt tokens in `4,828.8 tok/s` cold, `195.12 tok/s` decode, **3/3 exact needles**, `48.99 GiB` RAM, zero swap.
- **Functional & GPU Vision:** greedy math (`28`), strict minified JSON, OpenAI `tool_calls` (`get_weather`), and live GPU Vision (`213.7 tok/s`, peak `23,887 MiB` VRAM) all passed.

## Limits / not tested

- Single-user (`--parallel 1`) only; `--batch` multi-user concurrency was not tested.
- Custom greedy 6-prompt + 3-needle harness, not `strata bench run` (`standard-v1`).
- Only one `sm_86` card (RTX 3090 24 GB) was measured; partial-VRAM 8–12 GB `sm_86` cards (RTX 3060 / 3070) and `.strata` tiers were not tested.
