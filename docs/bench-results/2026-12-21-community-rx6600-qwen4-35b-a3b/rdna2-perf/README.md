# RDNA2 performance preset A/B on AMD Radeon RX 6600 8 GB (gfx1032), Windows 11

Measured on 2026-12-21 by **gdelaunay**. Related upstream issue: [Niko1221/Strata#9911](https://github.com/Niko1221/Strata/issues/9911).

On this setup, setting `STRATA_RDNA2_PERF=0` was associated with higher decode throughput: median **38.63 → 51.13 tok/s** (+32.35%), four runs per arm in two ABBA blocks. Median prefill was effectively unchanged: **526.63 → 526.90 tok/s** (+0.05%). The mean decode change was +28.70%; all runs and the full ranges are reported below.

This reproduces the **preset-level workaround** on one RX 6600 setup. It does not isolate `STRATA_SH_STREAM`, `STRATA_SIDE_MIXER`, or another individual preset setting, and it is not an output-parity result.

## Hardware and software

- **GPU:** AMD Radeon RX 6600 8 GB (gfx1032, RDNA2).
- **CPU / RAM:** Intel Core i7-10700K; 32 GB DDR4, configured at 2400 MT/s.
- **Storage:** NVMe for the model files.
- **OS:** Windows 11 IoT Enterprise LTSC 24H2, build 10.0.26100.
- **AMD driver:** `32.0.21045.35002`, read after the runs.
- **Terminal:** Strata Terminal 0.2.35 (build 0.1.85).
- **Engine:** Qwen4 q4_lite 0.1.85, windows-x86_64-hip-rdna2 release binary.
- **Engine binary SHA-256:** `ec684c78a106875400ddc27f182eb2171aaab4f1725af4fa513146c250899dd6`. Both arms used this same binary; no build or source commit changed.
- **Background workloads / power cap:** not controlled or recorded. Edge and Unsloth were closed before the clean sequence to leave enough RAM for pin-by-need.

## Model and configuration

- **Model:** Qwen4-35B-A3B, GSQ-RCO IQ3_XXS, with the BF16 PLE table; no LoRA.
- **Context / KV:** 32,768 tokens, `int8` KV.
- **Prefill / VRAM reserve:** 4096 tokens, 640 MiB.
- **Expert cache:** `auto`, pre-filled from the expert profile; slot count can vary with free VRAM at launch.
- **Expert memory:** pin-by-need in all eight accepted runs — 80 ranges, 8.25 GiB pinned, with PCIe share for non-resident experts.
- **Speculation:** native `mtp-rt-blk40`, `--spec 3 --spec-min-p 0.5`, with prompt lookup active.
- **Reasoning:** `effort=high`, `thinking=on` in the launch configuration read during the campaign; the payload did not override it.
- **Vision:** CPU reader configured, but no image was sent in this A/B.

The only intended difference between arms was the environment variable: controls left `STRATA_RDNA2_PERF` unset (preset ON); tests set `STRATA_RDNA2_PERF=0` (preset OFF). The preset-ON log line is present in every control log and absent from every test log. Engine arguments are identical across all eight logs after excluding the log timestamp; `analysis/validation.json` reports one normalized command.

Sanitized engine command (placeholders replace local paths):

```text
<user-profile>\AppData\Local\Strata\components\shapes\q4_lite\engine\0.1.85-windows-x86_64-hip-rdna2\strata.exe \
  --serve \
  --pack <packs>\qwen4-35b-a3b-gsq-rco-iq3_xxs \
  --native <models>\qwen4-35b-a3b\prepared\GSQ-RCO-IQ3_XXS\trunk40-GSQ-RCO-IQ3_XXS.gguf \
  --native-dense-gguf <models>\qwen4-35b-a3b\prepared\GSQ-RCO-IQ3_XXS\trunk40-GSQ-RCO-IQ3_XXS.gguf \
  --ple-gguf <models>\Qwen4-35B-A3B-GSQ-RCO-GGUF\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf \
  --expert-profile <models>\qwen4-35b-a3b\prepared\GSQ-RCO-IQ3_XXS\expert-profile-40x256.bin \
  --expert-cache auto \
  --prefill 4096 \
  --vram-reserve-mib 640 \
  --kv int8 \
  --vision \
  --max-context 32768 \
  --conversation-cache-min-free-mib 7168 \
  --mtp <models>\qwen4-35b-a3b\prepared\GSQ-RCO-IQ3_XXS\mtp-rt-blk40 \
  --spec 3 \
  --spec-min-p 0.5
```

## Method

- **Workload:** one custom public-domain long prompt embedded in [payload-template.json](payload-template.json), SHA-256 `90311da81b91b3beb58efa83e8c738c0b1575238e64c2a8b7d901544c3e1e595`; 12,998 prompt tokens.
- **Request:** [payload-template.json](payload-template.json), SHA-256 `418f54f7f93dcb0583e535011094774e7aed31a4f46e751137d588346acfc1a9`; temperature 0, seed 20261221, `max_tokens=512`, streaming with usage, and `preserve_thinking=true`. Every run used this byte-identical payload; its hash is recorded per run in `campaign.json`.
- **Sequence:** two ABBA blocks, `C-T-T-C / C-T-T-C`, where C is preset ON and T is `STRATA_RDNA2_PERF=0`. The engine was stopped and restarted before every run.
- **Cache state:** every accepted run reported 12,998 freshly read prompt tokens, zero reused prompt tokens, and zero cached prompt tokens. Every run generated exactly 512 tokens and finished at the cap (`finish_reason=length`).
- **Timing:** prefill and decode rates come from engine `prompt_ms` and `decode_ms`. TTFT is client monotonic time to the first non-empty delta; it was a reasoning delta in these runs. Client wall time covers the request only, not model loading.
- **Capture:** [capture.py](capture.py) records the exact payload, raw SSE, output text, full metrics, engine-log block, preflight, and HWiNFO trace for each run. [analyze.py](analyze.py) rechecks hashes, SSE/output agreement, metrics/log agreement, cache state, preset signature, memory mode, and trace windows.
- **Trace windows:** HWiNFO sampled at 2 Hz. Samples are aligned to the engine request timestamp; prefill and decode windows are analyzed separately. Decode validity requires at least five load samples, median memory clock at least 1700 MHz, at least 90% of samples at or above 1700 MHz, a final sample at or above 1700 MHz, and median TGP at least 65 W. Isolated brief dips are reported rather than hidden.

## Results

### Per-run measurements

Rates are engine measurements. Hits and MTP acceptance come from the same engine metrics record. Each run name indexes its records in `campaign.json` and the four evidence JSONL files.

| Run | Arm | Prefill tok/s | Decode tok/s | TTFT s | Wall s | Expert hits | MTP acceptance | Reasoning tokens |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| block1-control-1 | control, preset ON | 528.85 | **37.93** | 24.66 | 38.12 | 77.0% | 62.1% | 222 |
| block1-test-1 | test, preset OFF | 524.33 | **50.33** | 24.86 | 35.00 | 76.6% | 67.7% | 249 |
| block1-test-2 | test, preset OFF | 528.91 | **51.93** | 24.65 | 34.48 | 77.7% | 66.2% | 229 |
| block1-control-2 | control, preset ON | 526.77 | **40.06** | 24.76 | 37.51 | 77.8% | 62.7% | 242 |
| block2-control-1 | control, preset ON | 525.07 | **38.52** | 24.85 | 38.10 | 77.5% | 68.0% | 227 |
| block2-test-1 | test, preset OFF | 526.25 | **45.42** | 24.78 | 36.02 | 78.2% | 70.4% | 247 |
| block2-test-2 | test, preset OFF | 527.56 | **52.14** | 24.70 | 34.49 | 76.5% | 68.0% | 249 |
| block2-control-2 | control, preset ON | 526.49 | **38.74** | 24.77 | 37.95 | 76.9% | 60.7% | 187 |

### Arm summaries

Median (minimum–maximum), four runs per arm.

| Arm | Prefill tok/s | Decode tok/s | TTFT s | Wall s | Expert hits median | MTP acceptance median | Reasoning tokens median (range) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Control, preset ON | **526.63** (525.07–528.85) | **38.63** (37.93–40.06) | **24.77** (24.66–24.85) | **38.02** (37.51–38.12) | 77.2% | 62.4% | 224.5 (187–242) |
| Test, `STRATA_RDNA2_PERF=0` | **526.90** (524.33–528.91) | **51.13** (45.42–52.14) | **24.74** (24.65–24.86) | **34.75** (34.48–36.02) | 77.2% | 67.9% | 248.0 (229–249) |

Median decode changed by **+32.35%** and mean decode by **+28.70%**. Median prefill changed by +0.05% and mean prefill by -0.01%.

### ABBA blocks

| Block | Control prefill median | Test prefill median | Control decode median | Test decode median | Decode change |
|---|---:|---:|---:|---:|---:|
| 1 | 527.81 | 526.62 | 39.00 | 51.13 | +31.12% |
| 2 | 525.78 | 526.90 | 38.63 | 48.78 | +26.25% |

### Driver-regime validation

Clock and TGP values below are for the engine-aligned decode window. Raw 2 Hz traces are preserved in [traces.jsonl](traces.jsonl).

| Run | Load samples | Clock median MHz | Clock min MHz | Samples below 1700 MHz | TGP median W | Note |
|---|---:|---:|---:|---:|---:|---|
| block1-control-1 | 27 | 1740 | 1740 | 0 | 78.6 | — |
| block1-test-1 | 21 | 1740 | 1740 | 0 | 97.7 | — |
| block1-test-2 | 19 | 1740 | 1344 | 1 | 98.3 | brief isolated dip; raw trace retained |
| block1-control-2 | 26 | 1740 | 1740 | 0 | 82.5 | — |
| block2-control-1 | 27 | 1740 | 1416 | 1 | 79.1 | brief isolated dip; raw trace retained |
| block2-test-1 | 23 | 1740 | 1738 | 0 | 94.6 | — |
| block2-test-2 | 20 | 1740 | 1738 | 0 | 98.2 | — |
| block2-control-2 | 26 | 1740 | 1344 | 1 | 81.7 | brief isolated dip; raw trace retained |

All eight runs passed the stated decode-window checks. Three runs had one isolated below-1700 MHz decode sample; their medians and final samples were 1740 MHz and their TGP remained in the expected arm range. One additional brief dip occurred during prefill in `block1-test-1`; its decode window was clean. Full prefill and decode statistics are in [analysis/validation.json](analysis/validation.json).

## Correctness and limitations

- **Not a standard-protocol score:** this is a custom long-prompt A/B on one model, one RX 6600, and Windows 11. It is not a universal gain estimate for other GPUs, drivers, models, or operating systems.
- **Preset-level only:** the campaign does not answer the maintainer's request in #9911 to isolate `STRATA_SH_STREAM` and `STRATA_SIDE_MIXER` individually.
- **No output-parity claim:** 7 distinct content+reasoning hash pairs occurred across eight runs despite fixed seed and temperature. Only `block1-test-1` and `block2-test-2` shared a pair. Output text and reasoning-token counts varied within arms; exact outputs and hashes are included.
- **Speculative decoding is part of the comparison:** median MTP acceptance was 62.4% in controls and 67.9% in tests. Median expert-cache hit rate was nearly identical (77.2% vs 77.2%). The decode comparison therefore includes changes in drafting/acceptance behavior; it is not an isolated kernel-only measurement.
- **Adaptive cache:** `expert-cache auto` can choose different slot counts with free VRAM at launch. Every raw metrics record and sanitized engine log is included so this variation can be inspected.
- **Excluded pilot:** an earlier launch fell back to mmap because available RAM was 0.35 GiB short. It was stopped and excluded before the clean ABBA sequence; no mmap measurement is mixed into these statistics. See [NOTES.md](NOTES.md).
- **Not tested:** individual preset flags, other hardware, a long soak, and bitwise/greedy parity.

## Evidence

- Campaign metadata and exact environment: [campaign.json](campaign.json).
- Shared request containing the prompt: [payload-template.json](payload-template.json).
- Reproduction and validation scripts: [capture.py](capture.py), [analyze.py](analyze.py).
- Machine-readable checks and statistics: [analysis/validation.json](analysis/validation.json), [analysis/stats.json](analysis/stats.json).
- Raw streaming responses: [responses.jsonl](responses.jsonl), with `run`, `sha256`, `encoding`, and exact `raw` SSE text.
- Full raw metrics: [metrics.jsonl](metrics.jsonl), with `run`, `sha256`, `encoding`, and exact `raw` JSON text.
- Sanitized engine logs: [engine-logs.jsonl](engine-logs.jsonl), with original and sanitized hashes plus `sanitized_text`.
- Raw HWiNFO traces: [traces.jsonl](traces.jsonl), with `run`, `sha256`, `started_unix`, `encoding`, and exact `raw` CSV text.
- Redaction, compact schema, and original/sanitized log hashes: [NOTES.md](NOTES.md).
- For each JSONL evidence record, SHA-256 is computed on the UTF-8 encoding of `raw` or `sanitized_text`. `analyze.py` reconstructs every SSE, metrics record, log, and trace window and verifies those hashes and the output objects in `campaign.json`.
