# Qwen4-35B-A3B on three 32 GB Tesla cards (2x PG500-216 + 1x V100-PCIE-32GB)

Measured on 2026-12-04 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with
ranges, thinking off, temperature 0, 262,144-token context, int8 KV, one slot). Speeds are the
engine's own timings. Engine built from the `qwen4` bring-up in PR #7774 (branch commit
`22a9714`, engine 0.1.73) for sm_70: `-DSTRATA_GEOMETRY=q4_lite -DSTRATA_NATIVE_EXPERTS=ON`,
CUDA 12.4 toolkit, Windows 10 LTSC.

## Hardware and software

- GPUs: 2x Tesla PG500-216 32 GiB (PCI 02:00.0 / 03:00.0, both on NUMA node 0) + 1x Tesla
  V100-PCIE-32GB (82:00.0, node 1); all sm_70, TCC, PCIe gen3 x16
- CPU: 2x Xeon E5-2696 v3 (36C/72T); RAM: 128 GiB DDR3L-1600 ECC; storage: NVMe SSD (model files)
- OS: Windows 10 Enterprise LTSC (19044); driver 582.78; CUDA toolkit 12.4
- Model: [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B), Unsloth `UD-Q8_K_XL`
  converted with `terminal/tools/qwen4_split_gguf.py` + `terminal/tools/iq_pack.py --compat-bf16`
  (38.8 GiB trunk view); PLE table = shard 2 via `--ple-gguf`; MTP drafter via
  `terminal/tools/mtp_qwen4_rt.py` (`--mtp mtp/rt --spec 4`)

## Results

Standard suite medians (ranges in the per-form sub-reports):

| Form | chat decode | 4K prompt | 16K prompt | agent decode | agent cache hit |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2x PG500-216 (both on socket 0, V100 idle) | 104.5 (96.6-131.2) | 2 312.9 | 3 620.6 | 112.5 (100.5-120.6) | 70.6 % |
| 3 cards, even layer split 13/14/13 | 105.3 (93.2-132.7) | 2 182.2 | 4 161.3 | 110.5 (95.0-125.3) | 70.7 % |
| 3 cards, engine AUTO split (K=3,11) | 94.6* | 99.8* | ~2 400* | - | 95 % residency* |

\* the AUTO row comes from a separate probe harness (thinking **on**, temperature 0.3, short
prompts), not the suite, so treat it as directional only. Sub-folders `bench-dualpg500/`,
`bench-even3/` and `bench-1m-spec2minp/` hold the tool-generated reports and the full
`results.json` of the three suite runs.

## Follow-up: the MTP confidence gate is the make-or-break knob (suite 1, 2026-12-04 later)

After the runs above, the thread (thanks @zhujiammy) flagged that `--spec-min-p 0.5` is what makes
the MTP drafter pay. Confirmed on this machine - all suite 1, thinking off, 2x PG500 form:

| Config | chat decode | 16K prompt | agent decode | drafts accepted |
| --- | ---: | ---: | ---: | ---: |
| `--spec 4`, no min-p (the runs above) | 104.5 | 3 620.6 | 112.5 | 33-51 % |
| `--spec 2 --spec-min-p 0.5`, **1 048 576 ctx (native, final config)** | **121.5** (120.0-135.9) | 3 368.5 | **118.1** (109.3-122.3) | 72 % (clean-window suite) |

The naive bring-up config (`--spec 4` bare) leaves the drafter roughly break-even; the confidence
gate turns it clearly positive (+16 % chat, +5 % agent over the runs above). Depth 2 is the better
setting once the gate is on (probe medians, thinking on, temperature 0.3: 127.4 / 115.5 tok/s
short / long, against 127.0 / 110.7 for `--spec 4 --spec-min-p 0.5`). The native 1 048 576-token
context costs ~3 GiB of pinned-RAM KV. There is no clean suite run with the gate at 262144 on this
machine (the one attempt shared the server with live traffic: chat first token at a median of
74.6 s), so the two context sizes are not compared here. Sub-folder `bench-1m-spec2minp/` holds
that run.

Observations:

- **Two NUMA-local cards beat three (auto)**: with both PG500s on socket 0, the 20.3 GiB PLE
  table (`--ple-io ram`, chosen by the residency policy) and the expert RAM arena are node-local;
  the cross-socket V100 stage was the slow hop. With the V100 idle, two cards match the 16 GB x 3
  reference from the PR (103.4 tok/s chat decode) at **Q8** quantization.
- **AUTO vs even 13/14/13**: under the suite the two splits tie on decode; even 13/14/13 wins
  16 K prompt (+15 %) and 2x PG500 wins 4 K (+6 %). A thinking-on probe harness showed a larger
  even-split decode gap that did not replicate under the suite - treat small probe deltas with care.
- **One 32 GB card is viable** (probe, thinking on, temperature 0.3, n=3 medians): single PG500
  101.6 tok/s short / 88.8 long; single V100 85.2 / 94.8; expert residency ~64 % (6.6 k of 10 240
  pairs), dense overflow streams from RAM; MTP stays on (acceptance 46 %).
- **Three replicated instances** (one per card, `--ple-io direct` forced): three concurrent users
  get ~50-68 tok/s each, ~130-145 tok/s aggregate, with fully isolated sessions. Note: three
  instances cannot each lock the 20.3 GiB PLE table in RAM - Windows working-set quota refuses it
  (error 1453); `STRATA_PLE_AUTO_RAM=0` + `--ple-io direct` to NVMe is the workaround.
- **MTP**: the published sidecar converts with `mtp_qwen4_rt.py` and drafts on sm_70; observed
  acceptance 33-51 % across the probes and the suite runs (see the spec-min-p follow-up above for
  the gate that turns this into +16 % chat decode).
- **For scale**: llama.cpp b12973 (first mainstream build with `qwen4` support) on the same three
  cards runs the same Q8 GGUF at 51 tok/s decode / 1 123 tok/s 16 K prompt - its per-layer
  n-gram table stays RAM-resident - so this engine is more than 2x on this machine.

## Limitations

- Probe-harness rows are n=3 medians on one machine with thinking on; only the two suite rows use
  the standard tool protocol. No correctness/needle checks were run (speed only).
- The conversation cache was left at the engine default (27 GiB) for the suite forms and 4 GiB for
  the instance farm; cache hit rates therefore differ between sections.
- Driver 582.78 with the CUDA 12.4 toolkit build; the sm_70 default switch table was left enabled.
