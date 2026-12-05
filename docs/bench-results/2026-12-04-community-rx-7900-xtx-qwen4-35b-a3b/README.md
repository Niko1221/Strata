# Community benchmark on AMD Radeon RX 7900 XTX

Measured on 2026-12-04 with `tools/strata_bench.py` (suite 1, 2 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: AMD Radeon RX 7900 XTX, 24 GiB VRAM
- CPU: AMD Ryzen 9 7900X 12-Core Processor (12 cores, 24 threads); installed RAM: 30.4 GiB; storage: sda     DataTraveler 3.0   usb; zram0; nvme1n1 KINGSTON SNVS2000G nvme; nvme0n1 XG7000-1TB 2280    nvme
- OS: Linux 7.2.15-4-omarchy; GPU driver: not read; CUDA (driver supports up to): not read
- Strata: project 0.1.73, commit not a git checkout; engine 0.1.73 (the server reports the engine's
  version; this install is Control 0.1.72 with the Terminal 0.1.59.1 bundle, the vision tower built from
  the 0.2.25 sources, and the engine built from the branch below)
- Background workloads: not recorded (GPU power limit/draw read above)

## Model and configuration

- Model and quantization: qwen4-35b-a3b (Unsloth `UD-IQ3_XXS`, q4_lite shape)
- Context: 131072 tokens; parallel slots: 1
- Settings: the server's configuration below; thinking off for the suite; temperature 0

## Method

Run by `python tools/strata_bench.py --clients 2 --long --runs 2` against the HTTP API of a Strata server (already running); model loading is not timed. One warm-up chat and a 1K prompt are discarded first. Every prompt starts with a unique tag, so the conversation cache cannot help the fresh-prompt tests.

- short chat: the three questions of `tools/ab_engine.py`, up to 100 new tokens, 2 runs
- 4K / 16K prompts: generated word lists sized by a calibration request, 24 new tokens, 2 fresh prompts each
- agent session: system prompt and four tools, then 5 turns that each add about 1500 words of a project file and continue from the model's own earlier answers (the way agent clients resend a conversation), 64 new tokens per turn, 2 sessions; the cache numbers come from the answer's usage (`cached_tokens`) and timings (`prompt_n`)
- concurrency (when run): N requests sent at the same moment, total tokens over the wall time of the burst, latency over all requests

## Results

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| short chat | 57 (54-62) | 0 | 100 (100-100) | 6 | not measured | 162.7 (143.4-189.3) | 0.21 (0.19-0.28) |
| 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 cap | 2 | 2574.6 (2417.9-2731.3) | not measured | 1.58 (1.49-1.68) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 2 | 3129.6 (3128.9-3130.3) | not measured | 5.15 (5.15-5.15) |
| 32K prompt, fresh | 32049 (32049-32049) | 0 (0-0) | 24 cap | 2 | 3202.2 (3201.5-3203.0) | not measured | 10.03 (10.03-10.04) |
| agent session, follow-up turns | 14910 (14907-14912) at the last turn | see below | up to 64 | 2 | see below | 161.4 (145.8-186.6) | 1.61 (1.15-2.92) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 70.7 % (70.6-70.7); earlier-turn tokens read again per session: 5 (5-5) (earlier turns that the cache did not hold; the 14130 (14130-14130) new tokens of the files are read once); first turn (nothing cached) first token: 0.97 s (0.95-1.00). Corpus: `repo_docs` (7b2fb029303d) [README.md, docs/HOW_IT_WORKS.md, docs/DETAILS.md, docs/INSTALL.md, docs/MODELS.md].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 546 | 0 | 546 | 581.5 | 0.95 | 133.0 |
| 1 | 4997 | 557 | 4440 | 1527.0 | 2.924 | 177.8 |
| 2 | 6521 | 5051 | 1470 | 1052.2 | 1.41 | 158.6 |
| 3 | 9804 | 6573 | 3231 | 1634.1 | 1.991 | 162.9 |
| 4 | 11925 | 9857 | 2068 | 1265.9 | 1.647 | 162.7 |
| 5 | 14907 | 11981 | 2926 | 1674.5 | 1.762 | 186.6 |

### Concurrency: 2 clients

Total 89.0 tok/s (83.9-94.0); first token p50 1.303 s, p95 2.134 s; request latency p50 2.182 s, p95 3.0 s; errors 0. Server parallel slots: 1 (requests beyond that wait their turn).

Per-request data: `results.json`. Engine log lines from the serving session's start (the suite ran against an
already-running server): `engine-log-excerpt.txt`.

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 72 s.

## Build, model and configuration (the notes the suite does not collect)

- Model: Unsloth `Qwen4-35B-A3B-UD-IQ3_XXS` (qwen4exp, q4_lite shape: 40 trunk layers + one in-file MTP
  block, 2048 hidden, 16:2 heads, 256 experts top-8, ff 512, HC rank 256, 10 QSA + 30 GDN layers).
  The published GGUF was converted with the engine-side bring-up branch: `tools/qwen4_split_gguf.py`
  (40-block trunk view, fused `attn_qkv_gate`/`ssm_beta_alpha`/`hc_*_down_inject` split, quantization
  preserved) → `tools/iq_pack.py --compat-bf16` → `tools/strata_tokenizer.py` (pre-tokenizer `qwen4`);
  the PLE/engram table stays in shard 2 (`--ple-gguf`). Expert profile: `tools/make_profile.py
  --no-base --n-layer 40 --n-expert 256`. MTP sidecar: `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` through
  `tools/mtp_qwen4_rt.py`.
- Engine: source of the Qwen4 bring-up branch (PR #7774 head `ac85058` at the time), built for
  `-DSTRATA_GEOMETRY=q4_lite`, HIP/gfx1100, plus one local `rdna_gr` change (see below):
  `cmake -S engine -B build-q4lite -G "Unix Makefiles" -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_HIP=ON
  -DSTRATA_ENABLE_CUDA=OFF -DCMAKE_HIP_ARCHITECTURES=gfx1100 -DSTRATA_GEOMETRY=q4_lite
  -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_BUILD_TESTS=OFF`.
- Host: Ryzen 9 7900X, 30.4 GiB RAM, Omarchy 4.5.0 / kernel 7.2.15-4-omarchy, ROCm 7.2.4; LACT
  320 W power limit, −160 mV voltage offset, 1300 MHz VRAM clock. Exact launch line:
  `launch-command.txt`.
- Vision: the 0.2.25 own-tower `strata-vision` (CPU, 16 threads) with `mmproj-BF16.gguf`; the install's
  own vision section. MTP: `--mtp mtp/rt --spec 4 --spec-min-p 0.5`.
- `rdna_gr` gfx1100 fix in the engine: the RDNA3 Wave32 hyper-connection read had Flash-Next's
  geometry hard-coded (N=2560, LR=320). On this q4_lite model it produced NaN in the draft layer's
  hyper-connection read, so MTP acceptance was 0 % (with `STRATA_HIP_FAST_DEC=0` as the workaround:
  acceptance 74 %). With N/HC/LR taken from `kCompiledGeometry`: acceptance **79.8 %** and
  **+4.6 %** decode over the workaround (see below). The same fix is already open upstream as
  [saatvik-viniak/Strata#1](https://github.com/saatvik-viniak/Strata/pull/1) (two files: the same
  constants plus a startup check of the RDNA read against the plain read), with base `qwen4-35b-a3b`.

## Additional measurements (beyond the standard suite, same machine and engine)

Single-request samples, temperature 0, `max_tokens` 256/300, thinking on unless stated; medians of
three runs where given.

All three decode rows use the same 128K-context configuration (only `--mtp`/`--spec` and the `rdna_gr` path
differ), so the ablation is like-for-like.

| Test | Result |
| --- | ---: |
| Decode, MTP off (`--spec 2`, lookup drafts only) | 119.0 tok/s (119.0 / 119.1 / 118.4), drafts 5/14 |
| Decode, MTP `--spec 4 --spec-min-p 0.5`, `STRATA_HIP_FAST_DEC=0` | 168.1 tok/s (166.9 / 168.2 / 168.1), drafts 74 % (136/183) |
| Decode, MTP + geometry-correct `rdna_gr` | **175.8 tok/s** (173.2 / 175.9 / 175.8), drafts 79.8 % (138/175, 139/173, 139/173) |
| 128K context (`--max-context 131072`, int8 KV, MTP) | needle at 110,452 prompt tokens (84.3 % of the window) recalled exactly (`7B-4419`); prefill 2,685 tok/s, TTFT 41.1 s, decode 148.7 tok/s |
| 8.8K prompt (32K-context profile) | 2,183 tok/s, TTFT 4.0 s |
| Vision (CPU tower, 0 VRAM), 640×240 four-quadrant image | all four colours correct, 1.66 s including the 200-token answer |
| Video via `video_url` (3 s test clip, red→yellow→blue, fps 2, 6 frames) | "Rot → Gelb → Blau", 414 prompt tokens, 1.75 s; a clip with an AAC track gives the same answer (408 vs 414 prompt tokens — the two clips are separate encodes; audio is not read) |
| VRAM / host RAM / power / hotspot while serving | 20.9 of 24 GiB VRAM (22.4 GB of the 24 GB card), 21.5 of 30.4 GiB RAM, 274 W average (306 W max), 69 °C |

Limits of these extras: they are single-request, temperature-0 samples from separate short sessions,
not the standard protocol; the video path is the server's frame sampling (frames as images), not the native
Qwen3-VL video layout (`video_pad`, temporal patches, time tokens) — see
[#1609](https://github.com/Niko1221/Strata/issues/1609). The model has no audio encoder; an audio track
is dropped by the decoder, and audio input parts are not supported by any model on this path.
