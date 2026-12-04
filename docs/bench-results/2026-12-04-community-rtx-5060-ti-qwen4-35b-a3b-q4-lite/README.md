# Qwen4-35B-A3B Q3_K_XL on one RTX 5060 Ti 16 GB: 1M context, q4_0 KV, BF16 MTP

Community report for Qwen4-35B-A3B (`qwen4exp`, `q4_lite`) on a single
16 GB RTX 5060 Ti. The trunk is the official Unsloth `UD-Q3_K_XL` GGUF; the
MTP drafter is the BF16 `mtp.*` block from Qwen's checkpoint. The report
covers the quick community suite, a 6K → 1M context ladder, MTP on/off, and
the tuning that got here.

This is a **speed** report. The engine is a local `q4_lite` port on
`781d7d55` equivalent to the open Qwen4 ports (#7774 / #7807); the MTP
runtime uses the BF16 route described in #7779 (a local packer with the
same layout). No engine code is part of this PR.

## Hardware and software

- GPU: NVIDIA GeForce RTX 5060 Ti, 16,311 MiB, driver 595.99.02,
  CUDA 13.2 (driver), PCIe gen4 x8, 180 W power limit.
- CPU: AMD Ryzen 7 5800X, 8 cores / 16 threads.
- RAM: 60.7 GiB. Storage: KIOXIA EXCERIA PLUS G3 NVMe + ST4000VN006 SATA.
- OS: Linux 7.0.0-38-generic (Ubuntu), GCC 13.
- Engine: Strata 0.1.73, `SHAPE=q4_lite VARIANT=cuda13 ARCHS=120
  BUILD_VISION=0`; built from `781d7d55` plus the local Qwen4 port
  (the same metadata/fused-tensor/tokenizer changes as #7774 and #7807).
- MTP: BF16 runtime built from the same tensors and layout as #7779
  (local packer; `mtp_fetch.py` source, Q8_0 experts).

## Model, pack and MTP

- Model: `unsloth/Qwen4-35B-A3B-GGUF`, `UD-Q3_K_XL`.
  - shard 1 (19.36 GB): `3ecae346a732f093669d01389afa4f2c3a2cf5cc0642a4fc58e4cc2733050967`
  - shard 2 (11.52 GB, Engram/PLE): `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4`
- Pack: `iq_pack.py --compat-bf16` + the Qwen4 split/unfuse step
  (`attn_qkv_gate`, `ssm_beta_alpha`, `hc_*_down_inject`), 40 trunk
  layers, `blk.40` excluded from the trunk. 2.2 GB.
- MTP source: `Qwen/Qwen4-35B-A3B` BF16, revision
  `849378c8db0d4537b7c6731738147378729d8920`; the 31 `mtp.*` tensors
  (1.72 GB) fetched with `mtp_fetch.py`.
- MTP runtime: 883 MB on disk; **1,023 MiB VRAM** (`experts 816 MiB
  Q8_0 + dense 66 MiB`), draft head over 106,299 tokens (170.3 MiB).
- The BF16 checkpoint's RMSNorm weights need the Gemma `+1`
  (`mtp_rt.py` applies it). `pre_fc_norm_hidden` runs **pooled**;
  `--mtp-hnorm stream` gave less acceptance on this card.

## Configuration

```text
--max-context 1048576  --kv q4_0  --kv-grow
--vram-reserve-mib 1400  --expert-cache auto  --prefill auto
--spec 3  --spec-min-p 0.5
--expert-profile <pack>/expert-profile.bin
--expert-profile-save <pack>/expert-profile-learned.bin --expert-profile-save-every 10
--mtp <mtp-rt>  --mtp-draft-vocab <mtp-rt>/draft_vocab.bin
env: STRATA_HC_Q8=1
```

- Expert cache: **5,211 of 10,240 slots** (50.9%), 7.65 GiB VRAM.
- ~1.44 GB free at idle; **~73 MB free at 1M context**.
- `STRATA_HC_Q8=1` works on Qwen4 once `hc_*_down_inject` is split:
  0.34 GiB of Q8_0 down/up; the `_inject` rows stay BF16.
- The profile used for these runs is the uniform (synthetic) one; the
  save path is enabled to learn real traffic. A learned profile from a
  mixed workload gave +2% hit rate but no throughput change in a cold
  A/B, so the uniform profile is the default here.

## Community suite (`tools/strata_bench.py --long`)

3 runs per test, medians with ranges, `thinking off`, temperature 0,
90 s after loading. This is the quick community suite, not the
Flash-Next-specific standard protocol; #7809/#7814 use the same tool.

| Test | Prompt tokens | Prefill tok/s | Decode tok/s | TTFT s |
| --- | ---: | ---: | ---: | ---: |
| short chat | 57 (54-62) | — | 114.6 (106.5-127.5) | 0.28 (0.27-0.32) |
| 4K fresh | 4,020 | 2,749.7 (2,748.3-2,761.2) | — | 1.48 (1.48-1.49) |
| 16K fresh | 16,058 | 3,242.9 (3,232.5-3,253.9) | — | 4.98 (4.96-5.00) |
| 32K fresh | 32,049 | 3,248.1 (3,234.3-3,266.8) | 106.6-126.3* | 9.90 (9.85-9.95) |
| agent session, follow-ups | 14,923 at the last turn | — | 136.6 (124.8-157.5) | 1.23 (0.82-1.71) |

\* the 32K prompt test caps at 24 new tokens; decode is from the three
runs, not a sustained measurement. Agent cache hit: **70.7%**;
earlier-turn tokens read again: 5 per session.

## MTP on/off (custom, greedy, single runs)

| Workload | No MTP | MTP BF16 | Drafts accepted |
| --- | ---: | ---: | ---: |
| code (`is_prime`) | 86.3 | **124-149** | 70-75% |
| tool call (`get_weather`) | 92.1 | **127.7** | 93% (28/30) |
| prose, 600 tokens | 92.7 | **121-131** | 53-58% |
| needle 6K | 95.4 | **106.9** | 75% (24/32) |
| needle 120K | 100.6 | **126.6** | 87% (26/30) |
| needle 1M | 53.4 | **83.9** | 84% (26/31) |

Ranges are run-to-run variation on this machine (cache state and
conversation parking); the no-MTP rows are the same prompts with
`--mtp` removed. The verify window decides every emitted token, so MTP
does not change the greedy text.

## Context ladder

| Prompt tokens | Prefill tok/s | Decode tok/s | KV | Notes |
| ---: | ---: | ---: | --- | --- |
| 5,910 | 2,918.7 | 106.9 | q4_0 | 24/32 drafts |
| 32,049 | 3,248.1 | 106.6-126.3 | q4_0 | community suite |
| 119,039 | 3,030.1 | 126.6 | q4_0 | 26/30 drafts |
| 1,014,918 | 1,680.1 | 83.9 | q4_0 | 103,168 reused; 26/31 |
| 1,014,918 (no MTP) | 1,531-1,771 | 53.4-70.9 | q4_0 | 12/14 lookup drafts |
| 785,418 (no MTP) | 1,773 | 51.1 | int8 | int8 ceiling |

`q4_0` + `--kv-grow` is what makes 1M fit on 16 GB. `int8` tops out at
768K (785,418 tokens tested); `int8` at 1M does not fit.

## Tuning measured (and rejected)

| Change | Result | Decision |
| --- | --- | --- |
| `--spec 2` | 84% acc, 110-127 t/s | lower throughput |
| `--spec 3` | 76% acc, 118-149 t/s | **chosen** |
| `--spec 4` | 65% acc, 114-120 t/s | lower |
| `--spec-min-p 0.4` | 130.6 t/s (prose 600) | tie with 0.5 |
| `--spec-min-p 0.6` | 123.4 t/s | worse |
| `--mtp-window 65536` at 120K | 110.3 t/s, 87% acc | worse than 32K |
| `--mtp-q4 all` at 120K | 106.3 t/s | worse |
| `--prefill auto:16384` | prefill +5%, decode -24% | worse |
| `--prefill auto` (8,192) | +16-21% prefill | chosen |
| reserve 1,400 vs 1,800 MiB | +251 cache slots | chosen |
| `STRATA_HC_Q8=1` | 0.34 GiB Q8_0, no cost | chosen |
| CPU share up to 8,192 | 3,040 vs 3,030 t/s | neutral |
| learned profile vs uniform | +2% hit, no t/s change | uniform + learning |

## Limits

- One machine; custom MTP/context rows are single runs, not medians.
- The engine is a local port until #7774/#7807 lands; the MTP runtime is
  the #7779 route. Re-run on the merged code before treating these as
  release numbers.
- 1M + MTP leaves ~73 MB free. The desktop or another GPU process can
  make it fail; a no-MTP config leaves ~1.9 GB free.
- Not measured: vision, concurrency/batch, the standard protocol
  (Flash-Next-specific), a full quality suite. The needle prompts and
  the code/tool checks are correctness smoke tests, not a benchmark.
- Thinking is on by default; the community suite disables it. `max_tokens`
  can be consumed by reasoning on some prompts.

## Reproduce

1. Build the `q4_lite` engine (see #7774/#7807):
   `SHAPE=q4_lite VARIANT=cuda13 ARCHS=120 BUILD_VISION=0 sh tools/packaging/build_cuda_linux.sh`.
2. Pack the trunk with the Qwen4 split/unfuse step + `iq_pack.py --compat-bf16`.
3. Build the BF16 MTP runtime with the #7779 route (or an equivalent
   direct packer with the same files):
   `mtp_fetch.py fetch --repo https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/849378c8db0d4537b7c6731738147378729d8920/`;
   `mtp_pack.py --experts q8_0`; `mtp_rt.py`.
4. Start with the configuration above; run
   `python tools/strata_bench.py --url http://127.0.0.1:8090 --long`.

## Files

- `results.json` — the community suite, per-request data.
- `settings.json` — exact arguments, model/pack/MTP provenance.
- `mtp-on-off.json` — the custom MTP table.
- `ctx-ladder.jsonl` — the context-ladder rows.
- `engine-log-excerpt.txt` — load, cache, MTP and 1M log lines.
