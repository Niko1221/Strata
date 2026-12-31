# Community benchmark on an NVIDIA A16 (one board with four 16 GB chips)

Measured from 2026-12-16 to 2027-01-01 by d4u-b on one server. Tested: Qwen4-35B-A3B on four, three, two and one of the chips, and
Muse-Glimmer 1.5 30B on three.

**These are custom source builds, not stock `main` and not a release:** release tags of Strata plus opt-in patches that let all chips of a
layer split work on the same step. "Switches off" below is the patched build with those patches switched off. An unpatched release was not
measured.

- One request to Qwen4-35B-A3B on four chips: 45 to 61 tok/s with the switches off, 66 to 90 with them on (+45% to +47%), with the same
  text. A prompt of 81,279 tokens was read at about 2,430 tok/s either way.
- Main limitation: only this four-chip test (24 engine starts) has its records per request here. The later tables are medians of one to three
  tests each.

**AI assistance.** An AI coding agent (Claude Code) wrote the patches, the test scripts and this report. I ran the tests on my server. I have
not reviewed every changed line of the engine. This report asks for no code to be merged.

## Hardware and software

- NVIDIA A16. The driver sees each chip as a GPU of its own: 15,356 MiB, sm_86, 1,755 MHz, 62.5 W limit, PCIe 4.0 x4. The four sit behind
  one PCIe switch, and direct copies between them work (9.0 us for 8 KiB, 6.56 GB/s for 16 MiB).
- 2x Xeon Platinum 8380, 2 TB of RAM. Storage was not recorded; loading is not in any time below.
- RHEL 8, driver 530.30.02, CUDA 12.1 toolkit, the engine in a rootless podman container.
- Builds: v0.2.30 (`68d642db5`, engine 0.1.79) and v0.2.32 (`5b5df5c20`, engine 0.1.81) with patches 0001 and 0002; v0.2.37 (engine 0.1.89)
  with 0001 to 0007; v0.2.47 (engine 0.1.99) with 0001 to 0010; v0.2.48 (engine 0.1.100) with 0001 to 0011. Patches 0001 to 0007, the build
  scripts and the test scripts are public: [d4u-b/strata-a16-kit](https://github.com/d4u-b/strata-a16-kit) (`dea27e2` for the four-chip test,
  `4c8e757` for 0.2.37). 0008 to 0011, for Muse-Glimmer on several chips, are not published yet.

## Model and configuration

- `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`, revision `57c1c9fe6aeb`: `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` and
  `ngram/Qwen4-35B-A3B-ngram-BF16.gguf`. MTP drafting on.
- `ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF`, revision `910b6e20c976`: `Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf` with
  `dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf`.
- Four chips: 262,144 tokens of context, int8 KV, four slots, layers 11/11/11/7, every expert in VRAM.

```text
strata --serve --pack PACK --native trunk40.gguf --native-dense-gguf trunk40.gguf --ple-gguf Qwen4-35B-A3B-ngram-BF16.gguf
  --expert-profile uniform.bin --expert-cache auto --prefill 4096 --max-context 262144 --kv int8 --mtp mtp-rt-blk40 --spec 3
  --spec-min-p 0.5 --pcie-frac 0.05 --vram-reserve-mib 512 --vision --batch-mtp      (4 slots, layer split 11,22,33)
both settings:   STRATA_P2P_HANDOFF=1 STRATA_PIPED_LOOKUP=1 STRATA_PIPED_MTP=2 STRATA_QSA_SPLIT_ATTN=1 STRATA_TOPK_SPLIT=1
                 STRATA_VHEAD_BITPLANE=0 STRATA_GU_NT512=0 STRATA_NO_ARENA_THP=1 STRATA_DECODE_TIMING=1
switches on:     STRATA_HEAD_SPLIT=all STRATA_DENSE_SPLIT=all STRATA_MOE_SPLIT=1 STRATA_COMMIT_OVERLAP=1 (these are the patches')
```

## Method, four chips

`harness/a16_ab.py --stage update --rounds 3 --sample --long` of the kit, on 2026-12-16 from 06:10 to about 07:30, first all starts of 0.2.30,
then all of 0.2.32. Each setting was started three times, in an order that changed from round to round. The patched setting ran twice as a
control, and a fourth setting added `STRATA_NATIVE_DENSE_ARENA=1`. Nothing else used the chips.

After each start and two warm-up answers: three short questions one after another (code, prose, facts; 400 tokens each), four at once, then two
long conversations of 81,279 and 50,557 tokens, each read once without any reuse, with follow-ups of up to 400 tokens. Temperature 0.7,
top-p 0.9, repetition penalty 1.05, fixed seed, thinking off. Decode and prompt speeds are the engine's own timings.

## Results, four chips, Qwen4-35B-A3B

Tok/s, median and range. Three starts for each row; follow-ups are nine answers.

| Release | Switches | Code | Prose | Facts | Four requests, all tokens / wall time | Follow-ups at 81K | Reading 81,279 tokens | Most memory on a chip |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.2.30 | off | 60.9 (60.8-61.0) | 45.1 (45.1-45.1) | 52.1 (52.0-52.1) | 89.2 (86.5-91.2) | 56.4 (44.8-59.3) | 2,419 (2,416-2,433) | 11,667 MiB |
| 0.2.30 | on | 89.6 (89.3-89.7) | 65.6 (65.5-65.8) | 76.2 (76.1-76.3) | 115.2 (113.0-116.1) | 77.5 (69.3-81.7) | 2,427 (2,412-2,469) | 14,197 MiB |
| 0.2.32 | off | 61.2 (61.2-61.3) | 45.7 (45.7-45.8) | 50.6 (50.5-50.6) | 93.6 (93.0-95.9) | 55.5 (48.8-57.9) | 2,456 (2,446-2,478) | 11,623 MiB |
| 0.2.32 | on | 89.8 (85.5-90.4) | 66.8 (66.6-67.0) | 74.3 (74.2-74.3) | 122.1 (120.4-124.6) | 79.2 (68.6-82.8) | 2,435 (2,434-2,447) | 14,151 MiB |

- The control starts gave the same within 0.4% for one request and 2.5% for four. `STRATA_NATIVE_DENSE_ARENA=1` used 140 MiB less on the
  fullest chip in 0.2.32 and changed no speed.
- With one request each chip was busy 20 to 35% of the time with the switches off and 45 to 49% with them on.
- With four requests the chips reached their 62.5 W limit and lowered their clock, at the lowest to 1,395 MHz.
- No failed start or request. Every request is in `results.json`; start-up lines of one start are in `engine-log-excerpt.txt`.

## Later results, medians only

`./kit speed` of the kit: 262,144 tokens of context, temperature 0.7, 400-token answers. The records per request are not in this folder.

| Model, build, chips, slots | One request | Long conversation | Two requests together | Reading a new prompt |
| --- | ---: | ---: | ---: | ---: |
| Qwen4-35B-A3B, 0.2.37, three chips, 3 slots, switches on, before tuning (2026-12-22) | 72.1 | 71.4 | not measured | about 2,225 |
| the same, tuned (2026-12-27) | 90.8 | 94.8 | 103.0 | not noted |
| the same setting again (2026-12-31) | 91.1 | 92.7 | 96.3 | 2,228 |
| Qwen4-35B-A3B, 0.2.37, one chip, 3 slots, 131,072 tokens, 3,000 of 10,240 experts in VRAM (2026-12-27) | 55.0 | 54.8 | 61.2 | about 890 |
| Qwen4-35B-A3B, 0.2.48, two chips, 1 slot, 131,072 tokens, switches on, not tuned (2027-01-01) | 63.2 | 63.1 | one slot | 1,625 |
| Muse-Glimmer 1.5 30B, 0.2.47, three chips, 1 slot, three tests (2026-12-31) | 49.1 to 51.8 | 57.5 to 62.9 | one slot | 482, or 588 with 8-bit reading |
| Muse-Glimmer 1.5 30B, 0.2.48, three chips, 1 slot (2027-01-01) | 50.3 | not measured | one slot | not measured |
| the same with 2 slots (2027-01-01) | 49.7 | not measured | 76.1 | 280, while the other request wrote at 11.7 tok/s |

What helped one request on three chips, each against its own base of the same day: `STRATA_HC_SOA128=1` +8%, an English draft vocabulary
+3%, the patches' earlier start of the split experts +4%, experts of every layer on all chips (layers 14/14/12, `STRATA_SPLIT_OWN_BUFFERS=0`)
+5%, `--spec 4` with `STRATA_SPEC_COST=1` +4%. With `--lookup-max-t 8` a 167-line file was written again at 148 instead of 132 tok/s.

What did not: `--spec 4` without `STRATA_SPEC_COST`, `STRATA_SPEC_COUPLED`, `STRATA_SPEC_GUMBEL`, `STRATA_SH_Q8_REUSE`, `STRATA_MTP_DUAL_STREAM`,
`STRATA_GDN_PIPE_T8`. On one chip `--expert-cache auto` with a draft vocabulary ran out of memory while answering, in 4 of 4 tests (0.2.37, not
tried again since); a fixed number of experts held. Muse-Glimmer on three chips did not start with `--kv q8_0` (one try, 0.2.47): the start check
of the patches found scores that are not numbers. `fp16`, used in all rows above, passes it. Strata's two-GPU tensor split (`STRATA_TP=2`,
0.2.48) did not start on two chips (one try). The cause is not known; the build has patches, so it may be ours.

## Correctness and limitations

- **Short answers:** in each release all 12 starts wrote the same text for each of the three questions, switches on or off. At its start the
  engine compares every split with the unsplit result and uses it only where the bits are the same.
- **Long conversation:** the follow-ups were not repeatable with the switches on: nine starts gave 3 to 6 different texts for the same question.
  With them off, three starts gave one or two. I do not know why. So the switches are not shown to keep the text there, and the follow-up speeds
  compare different texts.
- With four requests the texts differed between starts in both settings. Between the two releases all texts differ, with the switches off too.
- No quality evaluation. Muse-Glimmer found 24 of 24 facts in a 69,577-token prompt with and without 8-bit reading (one run each).
- **Not tested:** an unpatched release, `strata bench run`, other quantizations, images.
