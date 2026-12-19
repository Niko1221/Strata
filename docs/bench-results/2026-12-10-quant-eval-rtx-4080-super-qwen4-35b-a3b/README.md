# 2026-12-10: NVIDIA RTX 4080 SUPER 16 GB, Ryzen 7 7800X3D, 64 GB RAM, Windows 10: Qwen4-35B-A3B quants compared

![Decode speed, task score and probe distance against IQ3_XXS, and long-context scores of nine configurations](overview.png)

Which Qwen4-35B-A3B build should you run on Strata? We ran eight Qwen4 configurations (five builds and two other
n-gram tables, plus one community build) and Qwen3.8-Flash-Next through the same tasks, long-context questions up to
~1M tokens, a first-token probe and `strata bench run`, on one PC, with paired items and 2-3 rounds each. Everything
here is **measured** unless marked as inferred.

## Short version

1. **Task scores do not separate the Qwen4 builds.** Paired against GSQ-RCO IQ3_XXS, every build is between -0.5
   and +2.7 percentage points. Only IQ2_S's +2.7 has an interval that excludes 0, and it is not significant across
   the 8 comparisons (Bonferroni p = 0.08); it comes from extraction and instruction formatting. Knowledge is 100%
   for all of them.
2. **A deterministic first-token probe does separate them.** With Strata's reproducible-output settings, a repeat
   gives exactly the same distribution, so differences are the builds'. Against UD-Q5_K_XL as the reference, IQ3_S is
   closer than IQ3_XXS; IQ2_S and the abliterated build are further away.
3. **Long context holds up to ~1M tokens for every Qwen4 build** (93-100% at every length on this PC, no build
   measurably different from IQ3_XXS). Qwen3.8-Flash-Next, at its 256K limit, is clearly worse (-9.1 points). On a
   [second machine](#second-machine-rtx-5090-laptop-added-2026-12-12), IQ3_XXS scored 86% at ~1M (19/22), not
   significantly below UD-Q8_K_XL there.
4. **Speed is where they differ:** IQ2_S 446, IQ3_XXS ~400, IQ3_S 371, UD-Q4_K_XL 235, UD-Q5_K_XL 202 tokens/s
   (decode, thinking off). The UD builds also leave the least RAM free (8.5 / 6.5 GB).
5. **The Q5_1 n-gram table is as good as Q8_0** and frees ~6 GB of RAM. IQ4_NL frees ~10 GB but moves the
   distribution measurably.

## Hardware and software

| | |
|---|---|
| GPU | NVIDIA GeForce RTX 4080 SUPER 16 GB (sm_89), driver 617.14 (WDDM, display attached) |
| CPU | AMD Ryzen 7 7800X3D (8 cores) |
| RAM | 64 GB DDR5 (63 GB visible) |
| OS | Windows 10 22H2 (19045) |
| Strata | 0.2.29, engine 0.1.77 (release); Qwen3.8-Flash-Next: engine 0.1.73 |

## Configurations

Every Qwen4 configuration used the same run config (1M context, `--kv q4_0`, DFlash2, `--resident-experts`,
`--vram-reserve-mib 768`, GPU picture reader at 1,024 tokens); only the model files changed. The PLE (n-gram) table is
the second file of an Unsloth download; its quantization is named below.

| Name in this report | Build | PLE table | Rounds |
|---|---|---|---|
| GSQ-RCO IQ3_XXS (base) | ISTA-DASLab GSQ-RCO IQ3_XXS (Strata's default) | Q8_0 | 3 |
| GSQ-RCO IQ3_S | ISTA-DASLab GSQ-RCO IQ3_S | Q8_0 | 3 |
| GSQ-RCO IQ2_S | ISTA-DASLab GSQ-RCO IQ2_S | Q8_0 | 3 |
| Unsloth UD-Q4_K_XL | Unsloth UD-Q4_K_XL | Q8_0 | 3 |
| Unsloth UD-Q5_K_XL (probe reference) | Unsloth UD-Q5_K_XL | Q8_0 | 2 |
| IQ3_XXS, Q5_1 table | GSQ-RCO IQ3_XXS | Q5_1 | 2 |
| IQ3_XXS, IQ4_NL table | GSQ-RCO IQ3_XXS | IQ4_NL | 2 |
| IQ3_XXS abliterated | SC117 abliterated GSQ-RCO IQ3_XXS (community build) | Q8_0 | 2 |
| Qwen3.8-Flash-Next | GSQ-RCO IQ3_XXS, Strata's own run config: 256K, MTP, `--ram-keep-gib 8`, reserve 1,280 MiB, no `--resident-experts` | its own | 3 |

Downloads came from pinned revisions and were checked against the SHA-256 in Strata's catalog. Qwen3.8-Flash-Next ran
with different settings and a different engine, so its speed is not a like-for-like comparison.

## Method

Each round sends the same seeded items to every configuration, one fresh server per configuration and round:

- **Tasks** (~275 per round): word problems, exact arithmetic, ordering puzzles (5 and 7 people), multi-constraint
  instructions, JSON extraction, tool calls (single, parallel, none), German-only free text, knowledge including rare
  facts, code checked by unit tests in a sandbox, hard math. Thinking off (greedy) and on (temperature 0.6, top_p
  0.95). Answers cut off at the token limit count as failures.
- **Long context:** one haystack per length (16K, 64K, 128K, 256K, 512K and ~1M tokens), 11 questions each: vault
  codes with near-duplicate decoys, two- and three-hop chains, the latest of two interleaved values, counting,
  summing, which came first, and an absent fact. Every configuration reads the byte-identical haystack.
- **First-token probe:** 300 fixed prompts, top-20 log-probabilities of the first reply token, compared with
  UD-Q5_K_XL. KL is a lower bound (top-20 only). Run with Strata's reproducible-output settings
  ([DETAILS.md](../../DETAILS.md), "Reproducible output": `--prompt-cache 0 --adapt-swaps 0 --adapt-every 1000000
  --pcie-frac 0`, a fixed `--expert-cache`, `STRATA_IQ_MT_MIN=1`, `STRATA_PREFILL_CPU_SHARE=0`,
  `STRATA_ROUTE_TAIL_SKIP=0`).
- **Pictures:** 2 seeded 1920x1080 pictures per round, 40 codes each.
- **`strata bench run`** once per configuration on a fresh server.

Statistics: paired differences with bootstrap 95% intervals, McNemar's test on items that only one side got right,
Wilson intervals for single percentages.

## Results

### Tasks: no measurable difference

| Build | Paired items | Difference to IQ3_XXS, points [95%] | McNemar p |
|---|---:|---|---:|
| GSQ-RCO IQ2_S | 825 | +2.7 [+0.7, +4.6] | 0.010 |
| GSQ-RCO IQ3_S | 825 | +0.2 [-1.6, +2.2] | 0.901 |
| Unsloth UD-Q4_K_XL | 825 | +1.2 [-0.7, +3.0] | 0.260 |
| Unsloth UD-Q5_K_XL | 550 | +0.7 [-1.3, +2.6] | 0.585 |
| IQ3_XXS, Q5_1 table | 550 | +0.9 [-1.1, +2.9] | 0.473 |
| IQ3_XXS, IQ4_NL table | 550 | +1.5 [-0.5, +3.5] | 0.243 |
| IQ3_XXS abliterated | 550 | -0.5 [-2.9, +1.8] | 0.761 |
| Qwen3.8-Flash-Next | 825 | +1.3 [-0.8, +3.3] | 0.260 |

- **Engine noise is large:** two normal runs of the same items flip 6.3% of them between pass and fail (39 of 623,
  see "Deterministic control"). Read the intervals, not single percentages.
- Knowledge (normal and rare facts) is 100% for every configuration; arithmetic is 97.5-100% for the Qwen4 builds
  (Qwen3.8-Flash-Next 92.5-95%). Several categories sit at the ceiling and cannot separate anything.
- **German:** with a strict check (any English word or foreign script fails), the Qwen4 builds pass 83-100% of 12
  free German texts each. The slips are English words mid-sentence ("thereby", "however") and once Chinese characters
  (abliterated build). This shows up in every Qwen4 build, so it is a model trait, not a quantization effect.
  Qwen3.8-Flash-Next passed all 12.

### First-token probe: IQ3_S is closest among the small builds

| Build | Top-1 agreement with UD-Q5_K_XL | KL to UD-Q5_K_XL, mean | Paired against IQ3_XXS [95%] |
|---|---:|---:|---|
| GSQ-RCO IQ3_XXS | 59.3% | 0.710 | base |
| GSQ-RCO IQ3_S | 60.7% | 0.583 | **-0.13 [-0.23, -0.03]** closer |
| GSQ-RCO IQ2_S | 53.3% | 0.859 | **+0.15 [+0.03, +0.27]** further |
| Unsloth UD-Q4_K_XL | 77.3% | 0.332 | **-0.38 [-0.49, -0.28]** closer |
| IQ3_XXS, Q5_1 table | 58.3% | 0.730 | +0.02 [-0.04, +0.08] |
| IQ3_XXS, IQ4_NL table | 56.0% | 0.810 | **+0.10 [+0.03, +0.18]** further |
| IQ3_XXS abliterated | 49.3% | 0.885 | **+0.18 [+0.07, +0.28]** further |
| Repeat of IQ3_XXS (floor) | 100% | 0.000 | |

UD-Q4_K_XL shares its maker's method and calibration data with the reference, so part of its closeness is family
resemblance (inferred; a BF16 reference would settle it and does not fit in 64 GB).

### Long context: every Qwen4 build holds up to ~1M

| Build | 16K | 64K | 128K | 256K | 512K | ~1M | Paired vs IQ3_XXS, points [95%] |
|---|---:|---:|---:|---:|---:|---:|---|
| GSQ-RCO IQ3_XXS | 100 | 100 | 100 | 100 | 99.0 | 97.0 | base |
| GSQ-RCO IQ3_S | 100 | 100 | 100 | 100 | 99.0 | 97.0 | +0.0 [-1.5, +1.5] |
| GSQ-RCO IQ2_S | 100 | 100 | 100 | 100 | 96.0 | 92.9 | -1.2 [-2.9, 0.0] |
| Unsloth UD-Q4_K_XL | 93.9 | 100 | 100 | 100 | 99.0 | 97.0 | -1.0 [-3.0, +1.0] |
| Unsloth UD-Q5_K_XL | 100 | 100 | 100 | 100 | 98.5 | 100 | +0.0 [+0.0, +0.0] |
| IQ3_XXS, Q5_1 table | 100 | 100 | 95.5 | 100 | 93.9 | 100 | -1.5 [-3.8, 0.0] |
| IQ3_XXS, IQ4_NL table | 100 | 100 | 100 | 100 | 93.9 | 95.5 | -1.5 [-3.8, 0.0] |
| IQ3_XXS abliterated | 100 | 100 | 100 | 100 | 98.5 | 95.5 | -0.8 [-2.3, 0.0] |
| Qwen3.8-Flash-Next | 90.9 | 90.9 | 90.9 | 90.9 | - | - | **-9.1 [-14.4, -4.5]** |

Mean score of 11 question types, 22-33 answers per cell. Qwen3.8-Flash-Next's misses are mostly the "latest value"
question (42% up to 256K). Prompt reading at ~1M tokens: 3,056-3,113 tokens/s for the GSQ-RCO builds, 2,800 / 2,716
for UD-Q4_K_XL / UD-Q5_K_XL.

### Second machine: RTX 5090 Laptop (added 2026-12-12)

The same eval on an RTX 5090 Laptop (24 GB), same release 0.2.29 / engine 0.1.77, 2 rounds per build: UD-Q8_K_XL as
the reference, GSQ-RCO IQ3_XXS as the anchor. Details in the
[PR comment](https://github.com/Niko1221/Strata/pull/9243#issuecomment-7655735163).

| | IQ3_XXS | UD-Q8_K_XL |
|---|---:|---:|
| Tasks (550 answers) | 92.1 | 91.9 (paired -0.2 [-2.4, +2.0]) |
| Long context 16K-512K | 100 / 100 / 100 / 100 / 98.5 | 100 / 100 / 100 / 100 / 98.5 |
| Long context ~1M | 86.4 (19/22) | 100 (paired +2.3 [0.0, +5.3], p = 0.25) |
| Deterministic probe vs UD-Q8_K_XL: top-1 / KL lower bound | 63.0% / 0.729 | reference |
| Decode, thinking off | 479 tokens/s | 160 tokens/s |

Tasks confirm the result above. IQ3_XXS is as far from UD-Q8_K_XL as from UD-Q5_K_XL on this PC (59.3% / 0.710), so
the Q5 reference stands in for Q8. The ~1M misses are 2 sum questions and 1 count question; the gap to Q8 is not
significant. Only these two builds ran there, and the export has no engine logs.

### Speed and memory

| Build | Decode, thinking off | `strata bench` decode short / 4K / 16K | Prompt 16K / ~1M | Expert slots on the card | RAM free after load | Sanity |
|---|---:|---|---|---:|---:|---:|
| GSQ-RCO IQ2_S | 446 | 334 / 281 / 261 | 5,020 / 3,067 | 8,152 | 20.0 GB | 9/12 |
| GSQ-RCO IQ3_XXS | 398-402 | 272 / 260 / 248 | 5,144 / 3,096 * | 6,673 | 18.0 GB | 11/12 |
| GSQ-RCO IQ3_S | 371 | 289 / 233 / 276 | 5,054 / 3,056 | 6,118 | 16.5 GB | 11/12 |
| Unsloth UD-Q4_K_XL | 235 | 203 / 172 / 172 | 4,402 / 2,800 | 3,516 | 8.5 GB | 10/12 |
| Unsloth UD-Q5_K_XL | 202 | 167 / 138 / 143 | 4,098 / 2,716 | 3,044 | 6.5 GB | 10/12 |
| IQ3_XXS, Q5_1 table | 402 | 269 / 280 / 277 | 5,281 / 3,109 | 6,677 | 23.6 GB | 9/12 |
| IQ3_XXS, IQ4_NL table | 398 | 285 / 290 / 271 | 5,217 / 3,113 | 6,673 | 27.4 GB | 9/12 |
| IQ3_XXS abliterated | 405 | 332 / 283 / 304 | 5,266 / 3,103 | 6,672 | 17.8 GB | 8/12 |
| Qwen3.8-Flash-Next | 123 | 93 / 81 / 78 | 2,557 / (256K max) | 4,604 of 24,576 | 9.4 GB | 11/12 |

- Tokens/s. "Decode, thinking off" is the median over this eval's own answers of at least 100 tokens, from rounds
  that did not overlap a download. IQ3_XXS's own rounds all overlapped downloads (398, and the prompt speeds marked
  *); the same build with the other two tables gave 398-402 in clean rounds.
- `strata bench` runs are all `complete`; its sampling is temperature 1.0 with thinking on, so its decode numbers are
  lower and noisier than the eval's. Most sanity misses are correct answers in a ```` ```json ```` fence, which the
  strict check rejects.
- With UD-Q4_K_XL Strata gave the PLE table's RAM lock back to leave room for the conversation cache.

### Deterministic control

To find out how much of the spread is the engine, IQ3_XXS and UD-Q4_K_XL ran twice with the reproducible-output
settings listed under Method:

| Pair | Items | Byte-identical answers | Pass/fail flips |
|---|---:|---:|---:|
| IQ3_XXS: deterministic vs its repeat | 546 | 95.2% | 0 |
| UD-Q4_K_XL: deterministic vs its repeat | 546 | 95.6% | 1 |
| IQ3_XXS: two normal runs | 623 | 30.2% | 39 (6.3%) |

The probe repeats were identical (100% top-1, KL 0) in both cases. The remaining ~5% of differing answers are almost
all sampled thinking-on items; the draft counters differ between repeats even where the answers are byte-identical,
so the DFlash2 drafter is the likely source (inferred, not proven).

## What we would pick

Our reading of the numbers above:

- **IQ3_XXS and IQ3_S are both good daily choices.** Neither loses anything measurable in tasks or long context.
  IQ3_S is closer to the reference distribution, at ~7% less decode speed in this eval and ~500 fewer expert slots
  on a 16 GB card.
- **IQ2_S for speed** (+12% decode, the most RAM left): no task or long-context loss we could measure, but a
  measurable distribution drift and more `strata bench` sanity misses.
- **The Q5_1 PLE table** on any build: no measurable loss against Q8_0 and ~6 GB more RAM, which helps parking.
- **UD-Q4_K_XL / UD-Q5_K_XL:** no quality gain we could see in tasks or long context, at 40-50% less speed and much
  less free RAM.

## Limits and not tested

- Task scores carry ~6% item-level engine noise between normal runs; 2-3 rounds per configuration.
- The probe looks at the first reply token only: Strata cannot continue a prefilled assistant turn.
- The graders were reviewed three times by a second reviewer, each finding checked on the raw answers; every result
  was regraded with the final graders. An earlier draft showed weaker three-hop and latest-value results for some
  builds: those were grader errors (non-breaking hyphens in codes, a footnote about the other pump), fixed before
  these numbers.
- Not tested: GSQ-RCO Q2_K_XL (not in Strata's catalog), a BF16 reference (does not fit in 64 GB; the second
  machine used UD-Q8_K_XL instead), the draft layer's quantization (Strata's default verification is exact, so it
  changes speed only).

## Files

- `overview.png` / `overview.svg`: the picture above.
- `full-tables.md`: every table of the analysis (per category, per question type, per round, probe noise, prompt
  speed by length, engine facts).
- `bench/<build>/`: the `strata bench run` output per configuration (`README.md`, `results.json`).
