# Community benchmark on RTX 5060 Ti 16GB — Qwen4-35B-A3B UD-Q8_K_XL tuning A/B + depth ladder to 1M

Measured on 2026-12-05/06 by @Niko1221. Two parts: (1) single-variable A/B tuning of
Qwen4-35B-A3B UD-Q8_K_XL (`--spec`, `--pool-workers`, `--prefill`, `--conversation-cache-mib`,
`--prompt-cache-spread`); (2) a depth ladder to 1M context for the tuned config, compared against
Swift-Qwen3.8-Flash-Next-GSQ-RCO-abliterated IQ3_S (176.9B, SC117 packaging) as a same-engine
reference. Limitation: **1 run per configuration** (protocol suggests 3); cache-contamination is
controlled instead by a random nonce prefix per request (see Method). Correctness: one needle per
depth, 10/10 HIT total.

## Hardware and software
- GPU: NVIDIA GeForce RTX 5060 Ti 16311 MiB; CPU: Intel Core i5-14600KF (14C/20T); RAM: 96 GB; storage: model on SATA SSD, spill tier SATA SSD
- OS: Windows 11 (build 26300); driver 621.40; CUDA 13 builds
- Strata app 0.2.28, engine build 0.1.75 official release binaries (q4_lite shape engine 0.1.74 for Qwen4)
- Background load: qBittorrent seeding (constant across all runs, not a controlled variable)

## Model and configuration
- Qwen4-35B-A3B: official GGUF UD-Q8_K_XL trunk + UD-Q6_K_XL PLE shard + mmproj-BF16 + MTP `mtp-rt`; pack `qwen4-35b-a3b-ud-q8_k_xl`; expert profile `expert-profile-40x256.bin`
- Reference: Swift-Qwen3.8-Flash-Next-GSQ-RCO-abliterated IQ3_S (2 shards, SC117 packaging), custom pack, learned expert profile
- Context 1048576 (Qwen4) / 393216 (reference); KV int8, kv-resident 32768; expert-cache auto; prefill 4096; pool-workers 9; vision on (CPU)

```text
# Qwen4-35B-A3B final (tuned) launch args
--pack J:\Strata-data\models\packs\qwen4-35b-a3b-ud-q8_k_xl
--native  ...\qwen4-35b-a3b\trunk40-UD-Q8_K_XL.gguf
--ple-gguf ...\qwen4-35b-a3b\Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf
--expert-profile ...\qwen4-35b-a3b\expert-profile-40x256.bin
--expert-cache auto --prefill 4096 --kv int8 --kv-resident 32768
--spec 3 --pool-workers 9 --prompt-cache-spread
--max-context 1048576 --vision --vram-reserve-mib 1024
```

## Method
Same code-corpus ladder prompts as prior community reports (nominal 32k…1M; actual token counts
in the table). Every request carries a random hex nonce prepended to the system message so the
conversation cache never reuses KV — without this, a second run of the same corpus reports
prefill ~5 tok/s (fully reused) and non-comparable decode. Timing = API response `timings`
(prompt/decode tok/s), TTFT derived as actual_tokens / prompt_tok_s (upper bound; streamed).
1 run each; failed runs would be listed, none occurred; 10/10 needle HITs.

## Results

| Configuration | Actual prompt tokens | Runs | Prompt tok/s | Decode tok/s | TTFT s | Needle |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Qwen4 Q8 spec3+w9+spread — 32k | 32,225 | 1 | 1493 | 49.0 | 22 | HIT |
| Qwen4 Q8 spec3+w9+spread — 128k | 133,223 | 1 | 1474 | 56.3 | 90 | HIT |
| Qwen4 Q8 spec3+w9+spread — 256k | 276,142 | 1 | 1384 | **60.1** | 200 | HIT |
| Qwen4 Q8 spec3+w9+spread — 512k | 453,798 | 1 | 1279 | 52.8 | 355 | HIT |
| Qwen4 Q8 spec3+w9 (pre-spread) — 768k | 769,396 | 1 | 1132 | 43.7 | 680 | HIT |
| Qwen4 Q8 spec3+w9 (pre-spread) — 1M | 1,039,066 | 1 | 1022 | 42.1 | 1017 | HIT |
| IQ3_S reference — 32k | 32,223 | 1 | 1427 | 49.0 | 23 | HIT |
| IQ3_S reference — 128k | 133,228 | 1 | 1375 | 64.9 | 97 | HIT |
| IQ3_S reference — 256k | 276,141 | 1 | 1305 | 66.9 | 212 | HIT |
| IQ3_S reference — 340k | ~340k (not measured exactly) | 1 | 1262 | 50.6 | 270 | HIT |

### Tuning A/B (128k gate unless noted)

| Change | Verdict | 128k decode |
| --- | --- | --- |
| `--spec 2→3` | adopted | 55.5 → 59.3 (+7%) |
| `--spec 2→4` | rejected | 50.6 (−9%) |
| `--pool-workers 9` (on spec3) | adopted | 59.3 → 61.3 (+3%) |
| `--prefill 4096→8192` | rejected | 57.5; prefill unchanged |
| `--conversation-cache-mib 13824` | rejected | 47.2 (−22%), prefill −18% |
| `--prompt-cache-spread` (on spec3+w9) | adopted | 256k +9.7% (54.8→60.1); shallow −4~−7%; 512k flat |

## Correctness and limitations
- One needle-recall per depth (embedded code key), 10/10 HIT; three shallow quality probes
  (math reasoning / constrained writing / JSON instruction) answered correctly on both models.
- Decode at 768k–1M rows was measured before `--prompt-cache-spread` was adopted (from the 256k
  gate); spread was not re-measured at 768k/1M ("not measured").
- 768k+ rows spilled conversation cache to the SSD tier (expected grading behavior).
- 1M-context full read takes ~17 min TTFT at ~1022 tok/s prefill; decode stays flat (42–61 tok/s
  across the whole ladder) — no depth collapse observed up to 1,039,066 tokens.
- MTP acceptance at tuned spec3: ~60–73% depending on depth; spec4 acceptance did not pay for its
  wider verify window on this 16 GB card.
