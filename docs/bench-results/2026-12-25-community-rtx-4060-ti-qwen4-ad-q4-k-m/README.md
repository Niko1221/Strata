# Community benchmark on NVIDIA GeForce RTX 4060 Ti 16 GB — Qwen4-35B-A3B-Uncensored AD-Q4_K_M, DFlash2

Measured on 2026-12-25 by `@ThomasOffice` with `tools/strata_bench.py` (`--long`, 3 runs per test, medians with ranges).
Speeds are the engine's own timings (`prompt_per_second`, `predicted_per_second`); first-token times (TTFT) are measured by the client over HTTP.
In addition to the official speed suite, needle-in-a-haystack recall (`32k`/`128k` targets, 6 cases) and a synthetic image check were run against a separate fresh server start (`needles.json`).

## Hardware and software

- GPU and VRAM: NVIDIA GeForce RTX 4060 Ti 16 GB (AD106, `sm_89`); power limit 182.00 W.
- PCIe link: **PCIe 3.0 x8** (`pcie.link.gen.max` 3, `width.max` 8; `gen3 x8` observed both near idle and under load via `nvidia-smi`; engine PCIe probe measured **6.1 GB/s** host-to-device).
- CPU: Intel Xeon E5-2698B v3 @ 2.00 GHz (Haswell-EP, 16 physical cores / 32 threads, AVX2 only); installed RAM: 62.7 GiB DDR3 + 8 GiB zram/swap.
- Storage: NVMe SSD (`Colorful CN600 512GB`, DRAM-less NVMe; PLE table read with `--ple-io mmap`).
- OS: Fedora Linux 45 (`Linux 7.3.10-300.fc45.x86_64`, x86_64); GPU driver `620.85.02`; CUDA version supported by driver: `13.5`.
- Strata: CLI `0.2.41` (Control package `0.1.93`, release component install — not a git checkout); engine `strata-q4-lite` `0.1.93` (official release binary `0.1.93-linux-x86_64-cuda-cuda13`, stock defaults).
- Background workloads: normal desktop session (GNOME Wayland with idle browser and text editor; ~534 MiB of VRAM used by desktop before model start). No other GPU compute jobs ran during the benchmark. Model load inside the benchmark run took ~120 s.
- Engine defaults active (from log): 27 `sm_89` speed switches on by default in engine 0.1.93 (including `KQP_CUDA_FAST`, `PF_GEMM_W8A8`, `PA_I8_TR`, `NV8211`). Only config `env` set: `STRATA_RAM_KEEP_GIB=0`, `STRATA_NV_CHUNK=16`.

## Model and configuration

- Model weights: **[`AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF`](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF)**, `AD-Q4_K_M` quantization (third-party abliterated fine-tune, Apache-2.0 — **not** stock `Qwen/Qwen4-35B-A3B`). Native context window supports up to 1,048,576 tokens; this run uses **262,144** (`--max-context 262144`) with **no YaRN / rope scaling**.
- Trunk / pack (custom native-experts layout): 40 trunk layers sliced losslessly from shard 1 into `trunk40.gguf` (23,581,236,544 bytes; Q4_K_M) via Strata `tools/qwen4_split_gguf.py`; Strata native-experts pack built via `tools/strata_pack.py build --layers 40` (`pack/`); PLE / Engram table read from original GGUF shard 2 (`Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-00002-of-00002.gguf`, 14,080,315,584 bytes) via `--ple-gguf` and `--ple-io mmap`. Build steps and portable config template are published at <https://github.com/ThomasOffice/strata-qwen4-35b-4060ti> (`docs/model-preparation.md`).
- Expert routing profile: `expert-profile-40x256.bin` (81,944 bytes, 40 layers × 256 experts). GPU expert cache `--expert-cache auto` filled **4,832 slots (8.99 GiB)**; remaining ~5,408 experts stay in host RAM (`CpuMoeMissPool`, AVX-2 CPU pool) and are computed on CPU misses or streamed over PCIe (`pcie_frac` probe 0.17, self-calibrating pool).
- Drafter: **DFlash2** (`--draft dflash2 --draft-fallback none`), `qwen4-35b-a3b-dflash2.q4_0.pack` (Q4_0 matrices, **BF16 selector codebooks**; 405,419,008 bytes; sha256 `b7db0283da0ac68ee28a338876ca71216af285f958b65a2e5af6d4352d6d0476`, packed from `RadixArk/Qwen4-35B-A3B-Dflash2` with `tools/dflash2_pack.py --q4_0`). Draft head subset `draft_vocab.bin` = Strata's shipped CJK subset (106,299 uint32 ids, 425,196 bytes, sha256 `b1e1d3a7a9e4bf862dcd5923ce661fb59bbd07907e594df5cf86a62ac235cb91`).
- Context / KV: `int8` KV, elastic `--kv-grow` (`--max-context 262144`; initial 16,384 cells = 0.20 GiB in VRAM, borrowing expert slots as context grows; full 262,144-cell KV is 2.58 GiB). `--prompt-cache 3`, `--conversation-cache-min-tokens 2048`.
- Prefill: `--prefill auto:16384` + `STRATA_NV_CHUNK=16`. VRAM reserve: `--vram-reserve-mib 1024` (deliberately leaves **1,232 MiB** free after everything loads for the desktop; ~1,050+ MiB free under long prompts).
- Vision: on (`--vision`, `mmproj-Qwen4-35B-A3B-BF16.gguf`, `strata-vision` reader runs on **CPU** so it takes no expert-cache VRAM).
- Thinking / sampling in speed suite: thinking **off** for the suite (suite default), `temperature 0`. Outside the suite (`config`): `"effort": "high"`, `"thinking": "on"`. Calibration: `CpuMoeMissPool` self-calibration on (default); `--deterministic` not used.

### Effective launch command

Generated run profile (`args` + `user_args` merged; `user_args` overrides `--spec 2` from `args` to `--spec 8` and adds the DFlash2 drafter flags, which `strata_bench.py`'s one-line summary omits):

```text
<home>/.local/share/strata/components/shapes/q4_lite/engine/0.1.93-linux-x86_64-cuda-cuda13/strata --serve --draft dflash2 --draft-fallback none --pack <model_dir>/pack --native <model_dir>/trunk40.gguf --native-dense-gguf <model_dir>/trunk40.gguf --ple-gguf <model_dir>/Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-00002-of-00002.gguf --expert-profile <model_dir>/expert-profile-40x256.bin --expert-cache auto --ple-io mmap --gpu 0 --kv int8 --max-context 262144 --kv-grow --vram-reserve-mib 1024 --prefill auto:16384 --prompt-cache 3 --draft-cap 8 --vision --conversation-cache-min-tokens 2048 --spec 8 --draft-conf 0.4 --draft-model <draft_dir>/qwen4-35b-a3b-dflash2.q4_0.pack --draft-tap block-input --mtp-draft-vocab <draft_dir>/draft_vocab.bin
env: STRATA_RAM_KEEP_GIB=0, STRATA_NV_CHUNK=16
```

## Method

Run by:
`~/.local/share/strata/components/control/0.1.93/python/bin/python3.12 ~/.local/share/strata/components/control/0.1.93/tools/strata_bench.py --config strata-uncensored.linux.json --port 8080 --long --ready-timeout 300 --out <out_dir>`
(script sha256 `46f00acea2bf7e3963be05567f4254b3022a6935b5099757c12920b454fd2897`, byte-identical to `terminal/tools/strata_bench.py` in upstream `main` at `64056e7d70b1a39ab2a69bb5bb33896e881a7bfd`; run with bundled Control Python 3.12 because system `python3` lacks `jinja2`). The benchmark started the server from this configuration and stopped it when finished; model loading (~120 s) is not timed. Measured suite time: **83 s**. One warm-up chat and a 1K prompt are discarded first. Every fresh-prompt test starts with a unique tag (`0 reused` for all 4K/16K/32K runs). No `--clients` concurrency stage was run (single-slot server). Per-request metrics are in `results.json`; `0` failures.

## Results

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| short chat (3 prompts × 3 runs) | 57 (54–62) | 0 | 100 (100–100) | 9 | not measured | **104.8 (82.6–148.7)** | 0.25 (0.22–0.28) |
| 4K prompt, fresh | 4,020 (4,020–4,020) | 0 (0–0) | 24 cap | 3 | **2,751.0 (1,667.2–2,754.9)** | not measured | 1.49 (1.49–2.44) |
| 16K prompt, fresh | 16,058 (16,058–16,058) | 0 (0–0) | 24 cap | 3 | **3,608.5 (2,687.2–3,630.8)** | not measured | 4.49 (4.47–6.01) |
| 32K prompt, fresh | 32,049 (32,049–32,049) | 0 (0–0) | 24 cap | 3 | **3,918.0 (3,917.2–3,935.6)** | not measured | 8.22 (8.19–8.23) |
| agent session, follow-up turns | 9,024 (9,020–9,024) at last turn | see below | up to 64 | 3 sessions (15 turns) | see below | **227.0 (95.1–276.1)** | 0.94 (0.77–0.99) |

### Breakdown by chat question and agent turn (so pooled medians are not misread)

The 3 fixed short chat questions have different draft acceptability (chat draft acceptance overall: **60.0%**, 524/873 tokens):

| Chat prompt index | Runs | Decode tok/s median | Decode tok/s individual values | Prompt tokens |
|---|---:|---:|---|---:|
| q0 | 3 | 148.0 | 136.0, 148.7, 148.0 | 62 |
| q1 | 3 | 94.9 | 94.5, 104.8, 94.9 | 54 |
| q2 | 3 | 98.1 | 82.6, 107.9, 98.1 | 57 |

Agent follow-up turns produce repetitive tool/file formats where prompt-lookup suffix drafts and DFlash2 hit far more often (agent draft acceptance overall: **79.7%**, 744/934 tokens) — turns 2–5 are fast, turn 1 is normal prose speed. The pooled agent median (227.0) should therefore **not** be read as general free-text decode:

| Agent turn | Prompt tokens (run 1) | Reused (run 1) | Decode tok/s median (3 sessions) | Decode range (3 sessions) |
|---|---:|---:|---:|---|
| 0 (initial system+tools, cold) | 546 | 0 | 111.0 | 104.5–131.0 |
| 1 | 2,208 | 568 | 95.1 | 95.1–97.6 |
| 2 | 3,912 | 2,271 | 227.0 | 144.9–240.7 |
| 3 | 5,616 | 3,975 | 213.2 | 182.8–237.5 |
| 4 | 7,320 | 5,679 | 272.2 | 233.7–276.1 |
| 5 | 9,024 | 7,383 | 271.4 | 205.7–273.0 |

Agent cache summary: conversation cache hit over follow-up turns **70.8%**; earlier-turn tokens re-read per session **5 (5–5)**; first turn TTFT median **0.76 s** (0.73–1.10).

## Correctness and limitations

- **Needle-in-a-haystack recall** (`terminal/tools/needle_bench.py` from upstream `main` `64056e7d`, thinking off, greedy, run against a separate freshly started server on port 8080 with this same config). `needles.json` has every case: **6 of 6 found** (exact hidden code word returned verbatim). Note `needle_bench.py`'s labels (`32k`/`128k`) are character-based targets — **actual prompt token counts from the server** are given below:

  | Label | Depth | Actual prompt tokens | Found | Time (s) |
  |---|---:|---:|---|---:|
  | 32k | 10% | 27,784 | yes | 17.3 |
  | 32k | 50% | 27,784 | yes | 7.4 |
  | 32k | 90% | 27,785 | yes | 7.4 |
  | 128k | 10% | 106,819 | yes | 31.6 |
  | 128k | 50% | 106,817 | yes | 27.7 |
  | 128k | 90% | 106,817 | yes | 20.9 |

- **Vision check**: synthetic 384×384 PNG (red square at top-left, blue circle at bottom-right, white background). Expected: red square and blue circle. Observed answer: `"A red square (top-left) and a blue circle (bottom-right) on a white background."` (passed).
- **Limitations**:
  - Speed suite is greedy (`temperature=0`) with thinking disabled by the tool; chat decode varies strongly by prompt (`94.5–148.7` across our three short prompts, pooled median `104.8`). Informal non-suite thinking-on decode is typically ~115–135 tok/s (not measured by this suite).
  - First fresh 4K (`1,667.2`) and 16K (`2,687.2`) runs were slower than runs 2–3 (`2,751.0/2,754.9` and `3,608.5/3,630.8`) as OS page cache / expert cache warmed after startup. All runs are reported unfiltered in ranges and `results.json`; 32K runs were all measured after those warm-ups (cold prompts with `reused=0`).
  - PLE table is read via `mmap` (warm OS page cache after startup); `--ple-io direct` measured slower on this DRAM-less NVMe (~57 MB/s unbuffered 4K random reads). Results are specific to this PCIe 3.0 x8 + DDR3 AVX2 host.
  - Golden-36 KLD / perplexity vs BF16: `not measured` (no model math or quantization changed; third-party `AD-Q4_K_M` GGUF unpacked into Strata native-experts pack without requantization). Cross-request greedy outputs are not guaranteed bit-identical with adaptive expert caching.
