# Matched MoE routing assessment

Compare `k8`, `k16` and `k16_alpha` on the same tasks. The evaluator runs offline and uses the Python standard library. The included synthetic example checks arithmetic and the failure rules. It provides no evidence of a hardware speedup or a quality gain.

## Reproduce the example

Use Python 3.12 from this directory. The tests generate their inputs and start only a local Python fixture. The remaining commands write four new files. Use fresh names on subsequent runs.

```sh
python -B -S -X utf8 -m unittest discover -v
python -B -S -X utf8 dummy.py example.spec.json
python -B -S -X utf8 moe_eval.py plan example.spec.json example.plan.json
python -B -S -X utf8 dummy.py example.runs.jsonl --simulate-plan example.plan.json
python -B -S -X utf8 moe_eval.py score example.plan.json example.runs.jsonl example.report.json
```

The fixture creates 12 tasks, 3 repeats and 3 arms for 108 records. Both `k8` and `k16_alpha` pass every task. In the synthetic primary comparison, wall time falls from 150 to 100 ns because the count drops from 10 to 5 at 10 ns each. The deliberately incorrect `k16` answer repeats the requested language and number. It fails full-answer grading. The report must return `official_pr_condition = not_met`.

## Freeze the design before collecting data

Start a new specification using the generated example as a schema. The generator only simulates its own synthetic plan. For actual measurements use a separate runner and the [single-request driver](driver/README.md).

- Set `synthetic` to `false` for genuine observations. Record the actual SHA-256 digest for each arm under `engine_sha256`, and the two shared digests under `gguf_sha256.trunk` and `gguf_sha256.ple`. Use lowercase hexadecimal. Save the source revisions, build flags and exact definition of `alpha`. Verify routing counters and activation of the additional mechanism independently.
- Record `hardware` and `shared_settings`. Fix prompt formatting, generation limits, decoding policy, placement, cache policy, warm-up, thermal conditions and timing boundaries across arms. Avoid competing workloads. Set `timeout_ns`, `seed` and `repeats` before running.
- Choose held-out tasks and a sample size in advance based on the smallest relevant effects and expected number of discordant pairs. Each task needs `id`, `cluster`, `prompt`, `language` and exactly one of `expected` or `rubric`. Language means the requested output language. Use one task per independent cluster. Duplicate identifiers, cluster names and prompts are rejected after Unicode NFKC, case and whitespace normalization. Audit translations, paraphrases and semantic overlap separately.
- Run `plan` and retain a timestamped copy of the plan, source and specification outside the runner. The embedded digest detects changes but cannot prove when the plan was fixed. Use the same Python version to regenerate assignments. The planner shuffles the six possible arm orders in blocks of six tasks. It rotates the assigned order each repeat and shuffles task order between repeats. The three arms share a decode seed per task and repeat. The greedy driver retains the seed as metadata only.
- Run the saved `trials` exactly once in sequence. Keep failures, negative results and interrupted experiments. Do not reroll assignments or replace failed attempts. A partial log is useful for diagnosis but cannot produce a score.

## Collect and grade

Write one UTF-8 JSON object per line. Copy `seq`, `task`, `rep`, `arm` and `decode_seed` from the assigned trial. Add the embedded `plan_sha256`, the selected binary's `engine_sha256` string and the two-key `gguf_sha256` object. The evaluator checks recorded values. The runner must verify the actual files.

Each completed row has `status = ok`, full visible `output` and the following integer measurements.

| Field | Meaning |
| --- | --- |
| `wall_ns` | Monotonic elapsed time from request submission through completion |
| `decode_ns` | Decode interval within wall time |
| `decode_steps` | Count used as the denominator for the decode interval |
| `generated_tokens` | Generated token count, including any internal tokens |
| `visible_tokens` | Visible token count, possibly zero |

Specify how the first token, EOS, hidden output and speculative decoding are counted. The stream driver uses emitted tokens including EOS as a proxy for steps. Its per-step result is time per emitted token. A hardware iteration claim requires separate counters and a controlled fixed-length comparison.

Use `error`, `timeout` or `truncated` for failed or capped trials. These rows still require the assignment and digests. Empty completions also fail. Any such failure blocks all time comparisons while retaining the quality outcomes. Invalid, missing, duplicated or reordered assignments prevent scoring.

Use `expected` only when reviewers have verified one exact full answer, including language, formatting and whitespace. For open responses, write a task-specific `rubric`. Give reviewers only the generated blind file, with no access to the assignment or timings.

```sh
python -B -S -X utf8 moe_eval.py blind plan.json runs.jsonl blind.json
python -B -S -X utf8 moe_eval.py score --grades grades.json plan.json runs.jsonl report.json
```

The reviewer supplies a JSON array with one entry per blind key. Each entry needs `key`, `reviewer`, `note` and three booleans named `content_ok`, `language_ok` and `format_ok`. All three must pass. Keys bind reviews to the exact responses. Reviewers who know the plan could reconstruct the keys, so keep the review process independent. Missing, duplicate and stale reviews are rejected.

## Interpret the report

- One independent task contributes one observation per contrast. A task passes an arm only if all repeats pass. Divide `passed_tasks` by `tasks` for the success rate. The quality test is two-sided exact McNemar.
- For wall and per-step times, take the median of the repeats for each arm and task. Compare task differences with a two-sided exact sign test. A contrast `B_vs_A` reports B minus A. The test uses directions, excluding ties, with p equal to 1 for all ties. Inference assumes independent task signs with equal probabilities under the null. Thermal drift or carryover can compromise that assumption.
- Holm correction at 0.05 covers three contrasts and three endpoints. Unavailable timing hypotheses count as p equal to 1. The report includes exact fractional `p` and `p_holm` values. `improvement` also requires more wins than losses. A nonsignificant result does not establish equivalence.
- For paired counts N and step costs s, the count contribution is `(N_B − N_A)(s_B + s_A)/2` and the step-cost contribution is `(s_B − s_A)(N_B + N_A)/2`. Their means plus the change in non-decode time sum to the mean wall difference, up to output rounding. These descriptive terms in `mean_wall_delta_ns` do not decompose the median or establish causation.
- The primary contrast is `k16_alpha_vs_k8`. Only genuine data with both corrected success and wall improvements and a negative median paired wall difference can yield `requires_review`. The incremental comparison against `k16` is reported separately in `alpha_vs_k16_both`. A gain against `k8` alone cannot isolate the added mechanism. Synthetic or unproven effects fail this experiment's prerequisite for proposing an upstream change. The field `official_pr_condition` records a local research decision and confers no upstream approval.
