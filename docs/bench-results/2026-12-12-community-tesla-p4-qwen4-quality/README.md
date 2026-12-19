# Qwen4-35B-A3B quality on a Tesla P4 (ISTA-DASLab GSQ-RCO IQ3_S / IQ3_XXS) — sanity, reasoning ladder, thinking-effort curve

Date: 2026-12-12 (genuine-`xhigh` cells completed 2026-12-13). Rig: "Tango" — Intel Core i5-4670K (4c/4t, no AVX2), ~31 GiB RAM,
Tesla P4 8 GB (sm_61, 75 W cap, PCIe 3.0 x16), single GPU, Strata q4-lite path
(engine self-report `0.1.77`), 262,144-token context, `--kv int8`, `kv_resident
16384`, expert cache ~2.7 GiB in VRAM, conversation cache 5 GiB RAM, `gen: 1`.
Decode during the runs: ~28–36 tok/s (per-case `wall_s` in the JSONL; no `finish=length`
anywhere).

## Verdict

- **Thinking-effort saturation is task-dependent, not model-wide.** (Labels are
  corrected per the errata below: the client word `medium` is served as `high`,
  and a level-free `--mode think` run is the template default `high`.) On the
  reasoning ladder the whole gain is the off→low jump (13→**18/23**): `low` and
  `high` tie at 18, and a genuine temp-0 `xhigh` (added after the errata) scores
  **17/23** — one coin-flip case below the plateau (`gpqa-139-4`, 8/8 in the
  temp-0.7 repeats), i.e. tied under the noise rule, not a regression. On the
  official sanity track (format- and tool-sensitive) **`low` is not enough** —
  9/12, same as thinking off — and the curve saturates at **`high`** (11/12);
  genuine `xhigh` adds nothing (also 11/12). For agentic traffic (JSON outputs,
  tool calls) `high` — or the client alias `medium` — is the cheapest level that
  loses nothing; `low` only pays off for pure long-reasoning workloads.
- The plateau is not a greedy-decoding artifact: the vendor-recommended thinking
  sampling (temp 1.0, top_p 0.95, top_k 20) reproduces it — `low`, `medium`
  (served as `high`) and true `xhigh` score **18/17/18** on the ladder, and the
  genuine temp-0 `xhigh` (17/23) stays inside the noise band too. One GPQA case
  (`gpqa-151-6`) fails in **all nine** ladder configurations (both tiers, both
  temperatures, every genuinely served level) while staying short-reasoned — a
  stable knowledge prior of this model rather than sampling noise, though a
  single graduate-biology item (see Limitations).
- The **official sanity track** is where the quant tiers differ: IQ3_S **11/12** with
  thinking, IQ3_XXS **9/12**. Every sanity failure in both tiers was a *correct
  value wrapped in a ```json fence* (or one bolded token), matching the same fence
  pattern reported by the R9700 community run in this folder's list — this looks like
  a Qwen4 chat-format fragility, not a quant artifact. It is level-independent:
  the I2 fence failure persists at off, low, high *and* genuine xhigh.
- **IQ3_S vs IQ3_XXS ladder totals (18 vs 17) are within single-case noise**: the one
  separating case (AIME `gold=77`) failed at temp 0 on IQ3_XXS but passed **8/8** at
  temp 0.7; two GPQA flip cases between effort levels also proved coin flips
  (3/8, 4/8, 1/8 and 8/8). Do not headline a 1-point ladder gap between these tiers.
  An independent 825-item comparison on an RTX 4080 SUPER (#9243) put the two tiers
  within noise of each other (+0.2 pts, McNemar p 0.90), supporting this reading.

## Track 1 — official standard-v1 sanity (12 cases, temp 0, official scorer)

Runner: `official_sanity.py` (this folder) against the live server; fixtures and
`strata_cli.bench_standard.evaluate` from the repo; `seed`/`max_output_tokens` from
each fixture. One run per cell.

| Model | thinking ON | thinking OFF (`--no-think`) |
| --- | --- | --- |
| IQ3_S | **11/12** (I2 fence) | 9/12 (I2, R4 fence; T1 answered instead of tool call) |
| IQ3_XXS | 9/12 (I2, I3, R4 fence) | 8/12 (I2, I3, R4 fence; R2 bolded value) |

Effort scan on this track (IQ3_S, same fixtures/scorer, `--effort`):

| effort served | Σ | instruction | retrieval | tool_call |
| --- | --- | --- | --- | --- |
| off | 9/12 | 3/4 | 3/4 | 3/4 |
| low | 9/12 | 2/4 | 3/4 | 4/4 |
| high (sent as `--effort medium`) | **11/12** | 3/4 | 4/4 | 4/4 |
| high (`--mode think`, no level = template default) | **11/12** | 3/4 | 4/4 | 4/4 |
| xhigh (`--effort xhigh`, genuine) | **11/12** | 3/4 | 4/4 | 4/4 |

`low` keeps tool calling intact but reintroduces the fence failures that
`high` fixes — the sanity curve therefore saturates one level later than the
ladder curve. The last three rows are all 11/12: no level beyond `high` changes
anything, and the single residual failure (I2 — correct value inside a ```json
fence) survives every genuinely served level. The earlier version of this table
labeled the template-default row `xhigh (default)`; it was in fact served
`high` (errata under Track 2).

Raw transcripts: `official_sanity/official-q4-tango-*.txt`. Unlike the Hy4-Flash
trap (thinking ON + 2048-token cap → empty content), thinking ON **helps** Qwen4 here
(tool_call 4/4 with thinking; IQ3_S drops one tool call without it).

## Track 2 — reasoning ladder, temp 0 single-shot (MMLU-Pro 8 + GPQA Diamond 12 + AIME 2025 3; strict `{"answer": ...}` JSON; `finish_reason=length` = FAIL)

Runner: `reasoning_ladder.py` (this folder; supports `--effort`). Fixtures:
`mmlu-sample.json`, `reasoning-data.json` (rng seed 42 selection — reproducible).
All runs at `max_tokens 16384`. One run per cell (see Track 3 for noise).

| Model / effort served | MMLU | GPQA | AIME | Σ | wall s |
| --- | --- | --- | --- | --- | ---: |
| IQ3_S, off | 3/8 | 7/12 | 3/3 | 13/23 | 313 |
| IQ3_S, low | 5/8 | 10/12 | 3/3 | **18/23** | 997 |
| IQ3_S, high (sent as `--effort medium`) | 5/8 | 10/12 | 3/3 | **18/23** | 1381 |
| IQ3_S, high (`--mode think`, no level) | 5/8 | 10/12 | 3/3 | **18/23** | 1618 |
| IQ3_S, xhigh (`--effort xhigh`, genuine) | 5/8 | 9/12 | 3/3 | 17/23 | 1664 |
| IQ3_XXS, high (`--mode think`, no level) | 5/8 | 10/12 | 2/3 | 17/23 | 1416 |

Vendor-recommended thinking sampling on the same ladder (temp 1.0, top_p 0.95,
top_k 20, seed 1 — one run per cell):

| Model / effort served | MMLU | GPQA | AIME | Σ | wall s |
| --- | --- | --- | --- | --- | ---: |
| IQ3_S, low | 4/8 | 11/12 | 3/3 | **18/23** | 1155 |
| IQ3_S, high (sent as `--effort medium`) | 4/8 | 10/12 | 3/3 | 17/23 | 1940 |
| IQ3_S, xhigh (`--effort xhigh`, genuinely served) | 5/8 | 10/12 | 3/3 | **18/23** | 1321 |

No level gains under vendor sampling either; which single cases flip between
cells moves with temperature (`gpqa-8-8` recovers at t1/low, `mmlu-1890-7`
drops out) while totals stand still — consistent with Track 3 noise readings.
Wall times at temp 1.0 are **not** comparable across levels: an effort word
adds only an instruction header, not a thinking length, and per-run thinking
is stochastic at temp 1.0 — the decode rate is ~constant (~35 reasoning
tok/s) and the totals track generated thinking tokens (t1: low 40.0k tok /
1155 s, high 67.5k / 1940 s, xhigh 46.3k / 1321 s). The t1-high row is
dominated by one rambling case (`mmlu-1890-7`: 12 305 reasoning tokens vs 885
under t1-xhigh); the expected cost ordering appears only at temp 0, where
deterministic decoding puts xhigh (1664 s, 62.8k reasoning tokens) above high
(1381 s, 50.8k).
`gpqa-151-6` fails every one of the nine ladder runs shipped here (5 temp-0
configurations — two of which are duplicate `high` requests, see errata —,
3 temp-1, plus the IQ3_XXS run) with short reasoning, i.e. it is stable
across sampling but is one specialized item, not a capability measurement on
its own.

Cross-run verdict matrix (per case, P/F per level) is in `aggregates.json`
(`ladder_case_matrix`, 9 columns): 12 cases pass at every configuration, 3 fail
at every configuration (gpqa-151-6, mmlu-3532-5, mmlu-4084-4), 8 flip between
them — all noise-prone singletons, three tested in Track 3. `mmlu-2978-6` joins
the flip set only because the IQ3_XXS default-level run (served as `high`)
passed it once. The genuine temp-0 `xhigh` run adds no new verdict: its only
disagreement with the two `high` request routes is `gpqa-139-4`, already in the
flip set (8/8 at temp 0.7).

**Errata (added after merge review, re-verified on the live server): client
words vs template levels.** The Qwen4 template knows exactly `xhigh`, `high`,
`low`, `off` (default `high`) and raises on `medium`. The Terminal maps a
client's word before the template (`terminal/serve/qwen4_dialect.py`, `EFFORT`
map): `medium`→`high`, `max`/`maximum`→`xhigh`. An earlier version of this
report concluded from a tokenization probe that "`high` is not a distinct
level"; the probe was right but the reading was wrong — the observed
`medium`≡`high` identity *is* that alias map, and `high` is a real level.
A re-probe on the live server (fixed probe, `usage.prompt_tokens`) pins what
the tables actually served: no-level = 28, `high` = 28, `medium` = 28,
`xhigh` = 29 — the launch config did not override the template's `high`
default. Consequences: every run originally labeled `medium` was served as
`high`; the rows originally labeled `xhigh (server default)` were also `high`.
At review time no genuine-`xhigh` cell existed on either track; both were then
added as a follow-up (`reasoning-q4-tango-iq3s-xhigh0.jsonl`: temp-0 ladder,
17/23; `official-q4-tango-iq3s-think-xhigh.txt`: sanity, 11/12). Raw JSONL and
tags keep the original client words — the served level is recoverable from the
runner flags above. Effective effort ladder: off → low → high → xhigh.

## Track 3 — multi-seed noise probes (temp 0.7, seeds 1..8 — different protocol, kept separate)

Runners: `aime_repeat.py`, `repeat_case.py`; scoring imported from the ladder.
(Effort columns are client words again: `medium` was served as `high`.)

| Case (failed/passed only at one level in Track 2) | low | medium (=`high`) | xhigh |
| --- | --- | --- | --- |
| AIME `aime-7-0` (gold 77), IQ3_XXS — Track 2 temp-0 FAIL | 8/8 | 8/8 | 8/8 |
| GPQA `gpqa-8-8` (only IQ3_S/low passed at temp 0) | 3/8 | 4/8 | 1/8 |
| GPQA `gpqa-139-4` (only the two `high` request routes passed at temp 0; genuine xhigh fails it) | 8/8 | — | — |

Raw: `multi_seed/*.jsonl`. Reading: the temp-0 single-shot differences at the top of
the ladder are case-level luck; no effort level beats another on any probed case.

## Reproduction

```
python3 official_sanity/official_sanity.py http://<host>:8080            # thinking ON, no level = template default `high`
python3 official_sanity/official_sanity.py http://<host>:8080 --no-think
python3 official_sanity/official_sanity.py http://<host>:8080 --effort low
python3 official_sanity/official_sanity.py http://<host>:8080 --effort medium   # served as `high`
python3 official_sanity/official_sanity.py http://<host>:8080 --effort xhigh
cd ladder && python3 reasoning_ladder.py http://<host>:8080 --tag T --budget 16384 --mode off
python3 reasoning_ladder.py http://<host>:8080 --tag T --budget 16384 --effort low
python3 reasoning_ladder.py http://<host>:8080 --tag T --budget 16384 --effort medium   # served as `high`
python3 reasoning_ladder.py http://<host>:8080 --tag T --budget 16384 --mode think      # no level = template default `high`
python3 reasoning_ladder.py http://<host>:8080 --tag T --budget 16384 --mode think --effort xhigh   # genuine temp-0 xhigh
python3 reasoning_ladder.py http://<host>:8080 --tag T1 --budget 16384 --effort low --temperature 1.0 --top-p 0.95 --top-k 20
cd ../multi_seed && python3 repeat_case.py http://<host>:8080 gpqa 8 --effort low gpqa-8-8
```

All README numbers recompute from the shipped JSONL: `python3 recompute_aggregates.py`
→ `aggregates.json` (regenerated; labels now name the served template level with
client words kept in parentheses — the raw JSONL files and their tags are
unchanged).

## Correctness and limitations

- Headline Track 2 rows are **single runs at temp 0/seed 1** (×1 per cell); the
  vendor-sampling (t1) rows are single runs too and carry the same ±1 case-level
  noise. With n=23 and 1-case flips shown to be noise, totals of equal runs
  should be read as tied, not ranked. Track 3 quantifies that for 3 of the 8
  flip cases only. The genuine temp-0 `xhigh` total (17/23) sits one
  flip-proven case below the 18-plateau and is read as tied under this rule.
- Budget fixed at 16384 for every effort level; at smaller `max_tokens` the higher
  levels would start truncating (= FAIL) and the curve would favor `low` further.
- AIME is 3 cases only; GPQA/MMLU samples are fixed subsets (seed 42), not full sets.
- GGUF SHA-256 and full `uname`/driver/lsblk block: the tested machine exposes no
  remote shell (only the Strata HTTP API); the exact on-machine commands are shipped
  in `environment.txt` / `model-sha256.txt` for anyone with local access.
- Vision not exercised (`images: false` on this build/config); this is an
  answer-quality report, not a throughput report (decode figures quoted only to
  bound wall time).
- One rig, one server config, single session (`gen: 1`); no prompt-cache reuse
  between ladder cases (`reused=0` at case starts, conversation cache may park
  between runs).
