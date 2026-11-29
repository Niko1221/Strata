# Quality evaluation: Hy4-Flash SQ-64 vs Qwen3.8-Flash-Next IQ3_S — 2x Tesla V100-SXM2-16GB

Measured 2026-11-27 .. 2026-11-29 on a home server ("Rumba"). Four quality tracks, plus one informal
human blind track. Speed for the same machine/model pair is in the companion reports
`2026-11-27-community-2x-tesla-v100-sxm2-16gb-hy4-flash-sq-64-q8` and
`2026-11-27-community-2x-tesla-v100-sxm2-16gb-qwen3-8-flash-next-iq3-s` (submitted separately).

**Verdict.** Both models pass the official sanity and the machine-scored agent suite perfectly.
On the reasoning ladder their ceilings are equal (20/23) but Hy4 reaches its plateau at a much
smaller thinking budget. On the document benchmark Hy4 is measurably better grounded
(75/76 verbatim quotes traceable to source vs 57/70; 1 vs 13 ungrounded quotes), at ~15x the
wall time and ~5x the completion tokens. For speed-sensitive agent work Qwen IQ3_S is the default;
for accuracy/grounding-critical document work Hy4 SQ-64 is preferred.

## Hardware and software

See `environment.txt`. Summary: Intel Xeon E5-2699 v4 (22c/44t), 125 GiB RAM, 2x Tesla
V100-SXM2-16GB (32 GiB total; NVLink present but inactive), driver 580.196.07, Fedora
Linux 7.3.x, Strata 0.1.69 (engine-cuda12, CUDA 12.8 toolkit), commit in `environment.txt`.

## Models and configuration

Model identity and hashes: `model-sha256.txt`.

Hy4-Flash SQ-64 (native packs, thinking ON unless stated):

```text
component:strata-hy4 --native Hy4-Flash-SQ-64.strata --engram Hy4-Flash-Engram-Q8.strata
  --vision Hy4-Flash-Vision.strata --max-context 160000 --layer-split auto
  --vram-experts-gb 16.18 --ram-experts-gb 39.86
```

Qwen3.8-Flash-Next IQ3_S (GGUF, thinking off unless the ladder enables it):

```text
strata --pack iq3_s --native Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf
  --ple-gguf ...-00002-of-00002.gguf --expert-profile expert-profile.bin --max-context 160000
  --kv int8 --ple-io ram --kv-resident 32768 --vision --spec 4 ...
```

Both servers exposed the OpenAI-compatible API on the same host; all harnesses used
`temperature=0`, `seed=1`, streaming SSE (first-token time measured client-side). For thinking
models the measured TTFT is the first *reasoning* token; the first answer token comes later.

## Track 1 — official `standard-v1` sanity (`official_sanity/`)

12/12 for both models (instruction 4/4, retrieval 4/4, tool_call 4/4), Hy4 measured with
thinking both ON and OFF. Scripts and raw server outputs included (`official_sanity.py`,
`official-*.txt`).

## Track 2 — agent work suite (`agent_suite/`)

19 self-written tasks (15 machine-scored, 4 rubric for human grading), Polish+English,
tool-call/retrieval/instruction/code categories.

| Run | Machine-scored | Wall sum | Completion tokens |
| --- | ---: | ---: | ---: |
| Qwen IQ3_S (thinking off) | **15/15** | 96.5 s | 5 547 |
| Hy4 SQ-64 (thinking off) | **15/15** | 417.8 s | 2 132 |

Honest pitfall, kept in the data: the first Hy4 run used thinking ON and scored 4/15
(`results-hy4-sq64.json`). With this server a thinking-ON call returns only reasoning content
and the answer stays in `reasoning_content`, so string scorers saw truncated answers — a harness
bug, not a model failure. Fix: request thinking off explicitly.

## Track 3 — reasoning ladder (`ladder/`)

23 hard items in three tiers (MMLU-Pro hard sample, GPQA Diamond items — CC BY 4.0, three
AIME 2025 problems; fixture `reasoning-data.json` included so the tier scores below are
reproducible). Thinking budget swept per model; deterministic sampling. Per-tier and totals
recomputed from the raw JSONL (`ladder-aggregates.json`):

| Budget | Qwen IQ3_S | Hy4 SQ-64 |
| --- | ---: | ---: |
| off | 12/23 | 13/23 |
| 2 048 | 16/23 | 13/23 |
| 4 096 | 17/23 | 16/23 |
| 8 192 | 19/23 | **20/23** |
| 12 288 | 19/23 | 19/23 |
| 16 384 | **20/23** | 19/23 |

Wall sums tell the cost story: at 16 384 Qwen needed 425.8 s total where Hy4 needed 3 537.1 s.
Hy4's optimum is 8 192; raising it to 16 384 slightly *hurts* (degenerate reasoning loops
appear at the cap). Qwen climbs monotonically and is essentially free to give the full budget.

## Track 4 — document benchmark (`docbench/`)

30 cases over 6 long documents (retrieval 10, multihop 8, report 5, table extraction 4,
contradiction 3), 241k chars of context per model call, gold anchors verified
mechanically before scoring (`gen_manifest.py --check`, 0 missing anchors).
Primary metric beyond pass/fail: **citation grounding** — every quoted fragment must appear
verbatim in the source document.

| Run | Pass | Grounded quotes | Ungrounded (halluc.) | TTFT med | Wall sum | Compl. tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen IQ3_S @16 384 | 29/30 | 57/70 (81 %) | 13 | 10.3 s | 543 s | 24 910 |
| Hy4 SQ-64 @8 192 | 29/30 (1 trunc) | 72/73 (99 %) | 1 | 256.2 s | 8 376 s | 127 371 |
| Hy4 SQ-64, best config* | **30/30** | **75/76 (99 %)** | 1 | 256.2 s | 8 597 s | 132 581 |

\* one case (`r02`) truncated at thinking budget 8 192 (empty answer at the cap — a budget-sizing
artifact, not a knowledge failure); re-run at 16 384 it passed in 782 s. Merged run shown in
`aggregates.json`.

Qwen's single failure was a keyword checklist on a safety report (content correct, three
required terms missing from the answer body); its 13 ungrounded quotes are mostly paraphrased
table cells counted against verbatim matching — still a real grounding gap vs Hy4.

**Corpus not redistributed.** The six documents are personal/vendor material (two chemical
safety datasheets, lecture transcripts, a medical article translation). `docbench/` ships the
harness, the full case manifest with gold anchors and per-case results, and `corpus-sha256.txt`
(file names, sizes, hashes); the corpus text itself stays private, so this track is
audit-ready but not byte-reproducible by third parties. Long answer bodies in the JSONL are
truncated to <=200-char snippets for the same reason.

## Track 5 — informal human blind review (not published raw)

A/B blind ranking of both models on 19 free-form Polish tasks by a single human rater
(shuffled anonymized outputs): Hy4 won 3, Qwen 1, remainder ties. n=1 and the prompts contain
personal content, so prompts/answers/keys are deliberately not included; reported only for
completeness and consistent with the grounding gap above.

## Limitations

- Ladder and docbench are small-n (23 and 30 items); treat tier totals as indicative.
- Docbench scoring went through an audit (inline-bullet counting, negation regex for
  contradiction items, superscript normalization, one answer-parser fallback for unescaped
  quotes) — all fixes are in the shipped `docbench.py` and were re-validated against gold.
- TTFT for thinking models includes the reasoning phase (see caveat above).
- Hy4 numbers are SQ-64+Engram-Q8 offload (16.18 GB VRAM experts / 39.86 GB RAM experts);
  different offload profiles change speed, not correctness.

## Reproducing

- Track 1/2: run `official_sanity.py` / `eval.py` from their folders against either server.
- Track 3: `reasoning_ladder.py <base_url> --budget N` with `reasoning-data.json`.
- Track 4: `docbench.py` + `benchmark-docbench.jsonl` need the private corpus (hashes in
  `corpus-sha256.txt`); without it the per-case results here can still be audited against
  the shipped gold manifest.

## Per-request data

`aggregates.json`, `ladder/ladder-aggregates.json`, all `*.jsonl`/`*.json` in the track folders.
