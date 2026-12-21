# Community benchmark on AMD Radeon RX 6600 8 GB (gfx1032), Windows 11

## Qwen4-35B-A3B GSQ-RCO IQ3_XXS

Draft measured on 2026-12-20; vision smoke and RDNA2 A/B measured on 2026-12-21 by **gdelaunay**. The folder date follows the latest included measurement.

Protocol status: the frozen draft prompts and sampling were run unchanged on Qwen4-35B-A3B with `configuration.track="custom"` and `protocol.profile="qwen3.8-flash-next-thinking"`. The runner status is **complete**, but this is a **draft-protocol, custom-track result**, not an approved standard-manifest result. The parent folder is `community` because it also contains the custom vision and ABBA reports. The default RDNA2 performance preset was ON for this draft run.

## Hardware and software

- **GPU:** AMD Radeon RX 6600, 8 GB, gfx1032 / RDNA2. `strata-device --selftest` passed; the engine contains gfx1030/1031/1032 kernels and reports wave32.
- **PCIe:** not measured during the draft benchmark.
- **CPU:** Intel Core i7-10700K, 8 cores / 16 threads.
- **RAM:** 32 GB, 4×8 GB. The draft benchmark ran at DDR4-2133; RAM was changed to DDR4-2400 later on 2026-12-20, before the vision smoke and RDNA2 A/B on 2026-12-21.
- **Storage:** Kingston SNV2S1000G NVMe for the model files.
- **OS:** Windows 11 IoT Enterprise LTSC 24H2, build 10.0.26100.
- **Driver:** AMD `32.0.21045.29003` for the draft benchmark; `32.0.21045.35002` for the vision smoke (read during capture) and RDNA2 A/B (read after the runs).
- **Strata:** Terminal 0.2.35, commit `727df1e9a0167e2ef84816f7f5ddc4d66e0dac92`.
- **Engine:** Qwen4 `q4_lite` 0.1.85, `windows-x86_64-hip-rdna2`, release build with its bundled HIP/ROCm runtime. No local ROCm SDK or compiler was used.
- **Background workloads:** not measured.
- **GPU power limit:** not available from the local tools.

## Model and configuration

- **Weights:** [ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF), quantization **GSQ-RCO IQ3_XXS**. Hub `main` at report time: revision `38e9fe264223145a2c0b52e77d569da0a1161e9f`; the local download did not record a separate source revision.
- **Weight shard:** `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`, 15,537,914,144 bytes, SHA-256 `6c9edd5ee7913f23bb57160408b0f9c7acf9d92354b84dcaba7bdbc0a0e5b033`.
- **PLE table:** BF16, 40,960,917,696 bytes, SHA-256 `2cf77ce1e61964fd7f6ed9e2e8a478f2ee01ecb8a1ec0a589946b824c73cefc0`, passed to the engine with `--ple-gguf`.
- **Prepared files:** 40-block trunk view, SHA-256 `9d64929a3823271cf857eeae5e2e237c706dbbdb3fa5d976af8540be27d0a23b`; uniform, uncalibrated 40×256 expert profile, SHA-256 `2d2b771dcf90d3a9d56b0ebb4180717eade94adbf4392308dfe90782040a292c`.
- **Vision:** `mmproj-Qwen4-35B-A3B-BF16.gguf`, executed on CPU.
- **LoRA:** no adapter was used.
- **Context / KV:** 32,768 tokens, `int8` KV.
- **Prefill / VRAM reserve:** 4096 tokens, 640 MiB.
- **Expert cache:** `auto`, pre-filled from the expert profile; slot count varies with free VRAM at launch.
- **Expert memory:** pin-by-need — 80 ranges, 8.25 GiB pinned, with 100% of non-resident experts using a PCIe share, as recorded in the engine log.
- **Speculation:** native `mtp-rt-blk40` drafter, `--spec 3 --spec-min-p 0.5`, with prompt lookup also active.
- **PLE I/O:** direct unbuffered reads.

Sanitized engine command (placeholders replace local paths):

```text
strata.exe --serve --pack <packs>/qwen4-35b-a3b-gsq-rco-iq3_xxs \
  --native <prepared>/trunk40-GSQ-RCO-IQ3_XXS.gguf \
  --native-dense-gguf <prepared>/trunk40-GSQ-RCO-IQ3_XXS.gguf \
  --ple-gguf <ple-table> \
  --expert-profile <prepared>/expert-profile-40x256.bin \
  --expert-cache auto --prefill 4096 --vram-reserve-mib 640 --kv int8 --vision \
  --max-context 32768 --conversation-cache-min-free-mib 7168 \
  --mtp <prepared>/mtp-rt-blk40 --spec 3 --spec-min-p 0.5
```

## Method

### Draft protocol run

`strata bench run --profile rx6600-gsq-rco` used protocol `strata-qwen38-thinking-v1-draft.1` with a Qwen4 configuration label. The frozen prompts and sampling were not changed.

The runner used a fresh server, one excluded warm-up, three repetitions of short/4K/16K performance prompts, and twelve sanity checks. The output cap was 512 tokens including reasoning. Prompt and decode rates come from engine timings; TTFT is client monotonic time to the first non-empty reasoning, answer, or tool-call delta. No request was retried. Model loading (about 47 s) is excluded; the measured post-load run took 6 min 1 s.

The cache was not emptied between requests, and the expert cache stayed warm and evolved. All nine performance requests reported zero cached/reused prompt tokens. These are therefore not cold-model measurements. Sampling was temperature 1.0, top_p 0.95, top_k 20, reasoning effort `xhigh`, with thinking enabled and preserved.

### Smoke check

A separate CPU-vision request was captured on 2026-12-21 with its exact payload, raw streaming response, receipt, metrics, and sanitized engine log.

## Results

### Draft protocol run

Median (minimum–maximum), three runs per case. All performance requests generated 512 tokens and reported zero cached/reused prompt tokens.

| Case | Actual prompt tokens | Generated tokens | Prompt tok/s | Decode tok/s | TTFT s | Total s |
|---|---:|---:|---:|---:|---:|---:|
| short | 48 | 512 | not shown¹ | **36.77** (33.07–36.79) | 0.969 (0.890–1.015) | 14.89 (14.78–16.41) |
| prompt-4k | 4,064 | 512 | **554.80** (538.34–557.38) | **35.60** (35.37–36.27) | 7.375 (7.344–7.609) | 21.72 (21.69–21.77) |
| prompt-16k | 16,358 | 512 | **555.97** (554.85–556.38) | **35.18** (34.59–35.79) | 29.50 (29.50–29.56) | 44.00 (43.75–44.33) |

¹ The short-prompt rate is dominated by fixed request overhead and is omitted by the runner's report convention.

All nine performance requests reached the 512-token cap. Most were still reasoning, so first-answer time is unavailable for those requests. The warm-up was excluded. No HTTP request failed.

**Sanity: 9/12.** Tool calls passed 4/4 and R1–R3 passed 3/3. I1, I2, and R4 failed the runner's strict JSON check because each answer wrapped the expected JSON value in a Markdown ```` ```json ```` fence. The expected values themselves were present: `{"ok": true, "count": 3}`, `[-4, 1, 2, 9]`, and `{"north": "N-124", "south": "S-875"}`. This is reported as a strict-format failure, not hidden or reclassified as a pass.

### Smoke correctness check

The captured CPU-vision request returned the exact JSON value `{"color":"red"}` with `finish_reason: stop`. The package includes the image, full request, raw SSE response, receipt, metrics, and sanitized engine log. This is a single correctness smoke, not a throughput benchmark.

### Related RDNA2 preset A/B

A separate custom long-prompt campaign used two ABBA blocks (four runs per arm) on the same engine binary. Setting `STRATA_RDNA2_PERF=0` was associated with median decode **38.63 → 51.13 tok/s (+32.35%)**; median prefill was effectively unchanged at **526.63 → 526.90 tok/s (+0.05%)**. All eight runs used fresh prompts and pin-by-need expert memory. This is a preset-level result, not output parity: output text and MTP acceptance varied. Full method, ranges, raw evidence, and limitations: [rdna2-perf](rdna2-perf/README.md), related to [Niko1221/Strata#9911](https://github.com/Niko1221/Strata/issues/9911).

## Correctness and limitations

- This is a custom Qwen4 track outside the draft protocol's Flash-Next reference profile, not an official standard score.
- The draft benchmark used a warm, evolving expert cache and capped outputs. Failures and strict-format sanity failures are reported above.
- The vision smoke is one CPU-reader request on an 8 GB card, not a GPU-reader or general answer-quality test.

## Upstream test request

[Windows with an AMD card: the app or the Terminal, one model, one picture sent](https://github.com/Niko1221/Strata/blob/main/docs/TEST_REQUESTS.md) — **captured with the Terminal**: Qwen4-35B-A3B, one CPU-vision image, with raw request/response and engine evidence linked below.

## Evidence

Raw evidence for this report:

- Draft benchmark: [runner README](draft/README.md), [results.json](draft/results.json), [outputs.jsonl](draft/outputs.jsonl), [config.json](draft/config.json), [engine.log](draft/engine.log), [redaction notes](draft/NOTES.md), [chat template](draft/provenance/chat_template.jinja), [corpus build](draft/provenance/corpus-build.json), and [corpus manifest](draft/provenance/corpus-manifest.sha256).
- Vision smoke: [report](smoke/README.md), [image](smoke/smoke-circle.png), [request](smoke/vision-request.json), [raw SSE](smoke/vision-response.sse), [receipt](smoke/vision-receipt.json), [metrics](smoke/metrics.json), [engine log](smoke/engine.log), [capture script](smoke/capture_vision.py), and [launch command](smoke/launch-command.txt).
- RDNA2 preset A/B: [report](rdna2-perf/README.md), [campaign and outputs](rdna2-perf/campaign.json), [validation](rdna2-perf/analysis/validation.json), [statistics](rdna2-perf/analysis/stats.json), and [raw evidence](rdna2-perf/responses.jsonl).
