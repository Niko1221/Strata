# 2026-12-18 — Qwen4-35B-A3B math answers: engine 0.1.77 versus 0.1.83 on one RTX 5060 Ti 16 GB

Check of the claim in issue #10127 that CUDA engine 0.1.83 answers math less accurately than 0.1.77.
Two `Qwen4-35B-A3B` GSQ-RCO-IQ3_XXS models on one RTX 5060 Ti 16 GB, both installed engines
(`strata-q4-lite` 0.1.77 and 0.1.83), each in the default flags and with `STRATA_DETERMINISTIC=1`,
five prompts whose answers are exact integers. No 0.1.83-specific accuracy loss was found: in
deterministic mode the two engines gave identical answers (same token counts); the only wrong
answers seen (900, 002) came from single trajectory-dependent runs and happened on 0.1.77 or on both
engines, and one of them (002) was caused by a too-small request cap truncating the thinking.

## Hardware and software

- GPU: NVIDIA GeForce RTX 5060 Ti 16 GB (16,311 MiB), driver 595.112.07, PCIe Gen3 x8; Xeon E5-2699 v3
  (18 cores, 36 threads), 62.6 GiB RAM; Ubuntu 26.04.1, kernel 7.0.0-48.
- Strata 0.2.29 source tree (commit 671bff7c + local parser patches), control build 0.1.77; engines
  `strata-q4-lite` 0.1.77 and 0.1.83 (`linux-x86_64-cuda-cuda13`, signed release packages), switched
  with `strata components use <version> --family shape:q4_lite`.
- Models: both are `Qwen4-35B-A3B` GSQ-RCO-IQ3_XXS and both run a **Q8_0 PLE table**; the trunks
  differ (original in one, abliterated in the other) and the two PLE files are different Q8_0 tables:
  - **GSQ-RCO-IQ3_XXS (official, Strata setup)**: `qwen4-35b-a3b-gsq-rco-iq3_xxs`, installed and
    configured by `./setup.sh --setup`; `--ple-gguf Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf`,
    a **Q8_0** table (`per_layer_token_embd.weight` [128, 160003584] Q8_0; the "Q6" in the file name
    is the UD-Q6_K_XL build's trunk quant, shard 1, not the table's type).
  - **GSQ-RCO-IQ3_XXS abliterated**: `qwen4-35b-a3b-abliterated-iq3_xxs`, prepared by hand;
    `--ple-gguf Qwen4-35B-A3B-PLE-Q8_0.gguf`, also a **Q8_0** table ([128, 160003086] Q8_0),
    `"sampling": {"repetition_penalty": 1.00}`.
  - Both: `expert-profile-40x256.bin`, `--expert-cache auto --prefill 4096 --vram-reserve-mib 512
    --kv int8 --vision --max-context 131072 --kv-resident 32768`, server adds
    `--mtp mtp-rt-blk40 --spec 3 --spec-min-p 0.5`, thinking on, effort high.
- Server: `.venv/bin/python serve/server.py --engine strata --config <cfg> --port 8080`, a fresh
  process for every (engine, mode) session.
- Request: `POST /v1/chat/completions`, `temperature: 0`, `max_tokens: 49152` (Strata's answer-room
  rule gives the thinking a budget of 36,864; see "Thinking budget" below), thinking on, effort high.
- Modes: **default** — the run config as it is; **deterministic** — a copy of the config with
  `"env": {"STRATA_DETERMINISTIC": "1"}` (engine log: `deterministic mode ON ...`, docs/DETERMINISTIC.md).

## Prompts and expected answers

Full texts in `prompts.json`. P1 is the exact chip-counting prompt of #10127; P2–P5 end with
"print a line of the form: ANSWER: <integer>".

| id | question | expected | verified with |
|---|---|---:|---|
| P1_chips | 25 white + 25 black chips in a 5×5 grid, maximal placements with rows/columns one colour | 902 | issue #10127 |
| P2_modpow | 17^23 mod 100 | 13 | `pow(17, 23, 100)` |
| P3_count | 1 ≤ n ≤ 1000 divisible by 3 or 5, not by 7 | 401 | Python count |
| P4_digitsum | sum of the decimal digits of 2^100 | 115 | Python |
| P5_recip | ordered positive pairs (a, b) with 1/a + 1/b = 1/6 | 9 | (a−6)(b−6) = 36, 9 divisors |

Both models run a **Q8_0** PLE table (the official config's `Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf`
shard 2, 160,003,584 rows, and the abliterated config's `Qwen4-35B-A3B-PLE-Q8_0.gguf`, 160,003,086 rows),
so the PLE precision is the same in the two models; what differs between them is the trunk (abliterated
weights in one).

## Results — official model (GSQ-RCO-IQ3_XXS, PLE Q8_0)

Default flags (answer, correct; reasoning tokens in parentheses):

| Prompt | 0.1.77 | 0.1.83 |
|---|---|---|
| P1 rep1 | 902 OK (6,106) | 902 OK (16,625) |
| P1 rep2 | 902 OK (3,822) | 902 OK (12,932) |
| P1 rep3 | **900 FAIL** (5,294) | 902 OK (9,504) |
| P2 | 13 OK | 13 OK |
| P3 | 401 OK | 401 OK |
| P4 | 115 OK | 115 OK |
| P5 | 9 OK | 9 OK |
| **correct** | **6 / 7** | **7 / 7** |

Deterministic flags (`STRATA_DETERMINISTIC=1`):

| Prompt | 0.1.77 | 0.1.83 |
|---|---|---|
| P1 (twice) | 902 OK, 902 OK (3,762 both) | 902 OK, 902 OK (3,762 both) |
| P2 | 13 OK (406) | 13 OK (406) |
| P3 | 401 OK (209) | 401 OK (209) |
| P4 | 115 OK (8,094) | 115 OK (8,094) |
| P5 | 9 OK (115) | 9 OK (115) |
| **correct** | **6 / 6** | **6 / 6** |

Reasoning tokens are identical between the two engines for every prompt (same outputs). All
requests `finish_reason: stop`. `results-gsq-rco.json` holds every request.

## Results — abliterated model (GSQ-RCO-IQ3_XXS abliterated, PLE Q8_0)

Default flags: both engines **7 / 7** (P1 902 on all three repeats each; reasoning tokens 0.1.77
3,332 / 4,946 / 6,147 and 0.1.83 6,090 / 2,786 / 3,412; P2 13, P3 401, P4 115, P5 9).

Deterministic flags with the same 49,152 cap: both engines 902 on P1 and correct on P2–P5, with
**identical** token counts (17,420 completion / 16,662 reasoning on P1; see the rerun below).

### Thinking budget — the `max_tokens` trap

The first abliterated run used `max_tokens: 12288`. Strata's answer-room rule
(`serve/server.py`; `ANSWER_ROOM_MIN_CAP = 1024`, `ANSWER_RESERVE_MIN = 512` in
`serve/server_parts/base.py`) closes thinking at `max_tokens − min(max(512, max_tokens/4),
max_tokens/2)` = **9,216** tokens and keeps the rest for the answer. In deterministic mode the
model needed **9,233** reasoning tokens for P1 and was forced to answer at 9,216 → `002` (wrong),
on **both** engines. Re-run with room (same config, `STRATA_DETERMINISTIC=1`):

| engine | max_tokens | answer | completion | reasoning |
|---|---|---:|---:|---:|
| 0.1.77 | 49152 | 902 OK | 17,420 | 16,662 |
| 0.1.77 | unset (room 130,858) | 902 OK | 17,420 | 16,662 |
| 0.1.83 | 49152 | 902 OK | 17,420 | 16,662 |
| 0.1.83 | unset (room 130,858) | 902 OK | 17,420 | 16,662 |

(`results-abliterated-p1-budget-rerun.json`). A client cap well below the needed thinking length
turns a correct answer into a wrong one on any engine; a quality comparison should leave
`max_tokens` unset or large (here 49,152; the context room was 130,858).

## What it shows

1. No accuracy difference between 0.1.77 and 0.1.83 was reproduced: with deterministic flags the
   two engines produce identical outputs on every prompt (identical token counts), and with default
   flags the official model's only wrong answer was on 0.1.77 (one of three P1 runs).
2. The chip prompt is trajectory-sensitive: the same model gives 902, 900 or 002 depending on the
   run and the sampling path (default flags are not repeatable: P1 took 16,625 / 12,932 / 9,504
   reasoning tokens on 0.1.83 and 6,106 / 3,822 / 5,294 on 0.1.77). That matches #9547 (greedy T=0
   depends on history) and the follow-ups in #10127, where the engine that answered 902 changed
   between runs.
3. Low `max_tokens` cuts the thinking (see above); for accuracy work leave it unset or large.

## Limits

- One machine, one model file per variant (not the ISTA IQ3_XXS / RTX 4070 SUPER / 64K context of
  #10127), five prompts, one answer per prompt/engine/mode (P1: 3 runs default, 2 deterministic),
  one day; `--engines` order was 0.1.83 first, 0.1.77 second in default mode and the reverse in
  deterministic mode.
- The two models differ in the trunk (abliterated vs original weights) and in the PLE file — two
  different **Q8_0** tables (`Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf`, 160,003,584 rows, and
  `Qwen4-35B-A3B-PLE-Q8_0.gguf`, 160,003,086 rows) — and must not be compared with each other for
  speed or accuracy; only engine 0.1.77 versus 0.1.83 within one model.
- Deterministic mode changes the numerics (`--pcie-frac 1`, no CPU expert share, fixed verify
  windows); its answers are not the default's answers (docs/DETERMINISTIC.md).
- Grading reads the last 3-digit number (P1) or the last `ANSWER:` line (P2–P5); the JSON files
  keep the answer tail and token counts, not the full response text.

## Files and reproduction

- `prompts.json` — the five prompts, expected answers and answer kind
- `results-gsq-rco.json`, `results-abliterated.json`, `results-abliterated-p1-budget-rerun.json` —
  every request: answer, expected, correct, token counts, seconds, finish_reason, answer tail
- `harness.py` — the script that produced them (standard library only):

```sh
terminal/.venv/bin/python docs/bench-results/2026-12-18-qwen4-35b-a3b-math-quality-ab/harness.py \
    --config terminal/strata-qwen4-35b-a3b-gsq-rco-iq3_xxs.json \
    --engines 0.1.83 0.1.77 --out /tmp/quality-ab
```

It starts `serve/server.py` fresh per (engine, mode) session, sends the prompts with temperature 0
and `max_tokens` 49,152, grades the final integer and writes `results.json`.

Speed runs of the same day, same machine, same two models and engines:
[community 0.1.83 official](../2026-12-18-community-rtx-5060-ti-qwen4-35b-a3b-gsq-rco-iq3-xxs-engine-0.1.83/README.md),
[community 0.1.77 official](../2026-12-18-community-rtx-5060-ti-qwen4-35b-a3b-gsq-rco-iq3-xxs-engine-0.1.77/README.md),
[community 0.1.83 abliterated](../2026-12-18-community-rtx-5060-ti-qwen4-35b-a3b-abliterated-iq3-xxs-engine-0.1.83/README.md),
[community 0.1.77 abliterated](../2026-12-18-community-rtx-5060-ti-qwen4-35b-a3b-abliterated-iq3-xxs-engine-0.1.77/README.md),
standard-v1 [0.1.83 official](../2026-12-18-standard-rtx-5060-ti-d063a463/README.md) /
[0.1.77 official](../2026-12-18-standard-rtx-5060-ti-ec5cef86/README.md) /
[0.1.83 abliterated](../2026-12-18-standard-rtx-5060-ti-4ed60c89/README.md) /
[0.1.77 abliterated](../2026-12-18-standard-rtx-5060-ti-5547c3c7/README.md).

