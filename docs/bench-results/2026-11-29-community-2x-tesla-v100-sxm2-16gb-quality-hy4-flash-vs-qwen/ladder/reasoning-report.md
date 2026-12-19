# reasoning ladder — Hy4-Flash SQ-64 vs Qwen3.8-Flash IQ3_S

Protocol: 23 deterministic cases (seed 42), MMLU-Pro (8) → GPQA Diamond MC (12) → AIME 2025 (3). Strict JSON `{"answer": ...}` scoring, temperature 0, seed 1. Checkpointed per case in `reasoning-<tag>.jsonl`.

Servers used:
- Hy4-Flash SQ-64: `/srv/Strata/terminal/strata-hy4-flash-sq-64.json`
- Qwen3.8-Flash IQ3_S: `/srv/Strata/terminal/strata-iq3_s.json`
- Both server configs passed `official_sanity.py` before the final ladder runs: 12/12 on Qwen, 12/12 on Hy4.

## Results

| Model | Variant | MMLU-Pro | GPQA Diamond | AIME 2025 | Total | Truncated | Wall sum |
|---|---|---:|---:|---:|---:|---:|---:|
| Hy4-Flash SQ-64 | thinking OFF | 5/8 | 6/12 | 2/3 | 13/23 (56.5%) | 1/23 | 284.7 s |
| Hy4-Flash SQ-64 | thinking ON, 2048 tok | 5/8 | 6/12 | 2/3 | 13/23 (56.5%) | 8/23 | 1609.1 s |
| Hy4-Flash SQ-64 | thinking ON, 4096 tok | 6/8 | 7/12 | 3/3 | 16/23 (69.6%) | 4/23 | 6395.9 s |
| Hy4-Flash SQ-64 | thinking ON, 8192 tok | 6/8 | 11/12 | 3/3 | 20/23 (87.0%) | 1/23 | 2943.8 s |
| Hy4-Flash SQ-64 | thinking ON, 12288 tok | 5/8 | 11/12 | 3/3 | 19/23 (82.6%) | 1/23 | 3234.3 s |
| Hy4-Flash SQ-64 | thinking ON, 16384 tok | 5/8 | 11/12 | 3/3 | 19/23 (82.6%) | 1/23 | 3537.1 s |
| Qwen3.8-Flash IQ3_S | thinking OFF | 5/8 | 6/12 | 1/3 | 12/23 (52.2%) | 8/23 | 345.3 s |
| Qwen3.8-Flash IQ3_S | thinking ON, 2048 tok | 5/8 | 9/12 | 2/3 | 16/23 (69.6%) | 1/23 | 324.6 s |
| Qwen3.8-Flash IQ3_S | thinking ON, 4096 tok | 5/8 | 11/12 | 1/3 | 17/23 (73.9%) | 0/23 | 423.4 s |
| Qwen3.8-Flash IQ3_S | thinking ON, 8192 tok | 5/8 | 12/12 | 2/3 | 19/23 (82.6%) | 0/23 | 550.5 s |
| Qwen3.8-Flash IQ3_S | thinking ON, 12288 tok | 5/8 | 12/12 | 2/3 | 19/23 (82.6%) | 0/23 | 531.6 s |
| Qwen3.8-Flash IQ3_S | thinking ON, 16384 tok | 5/8 | 12/12 | 3/3 | 20/23 (87.0%) | 0/23 | 425.8 s |

## Break-point reading

- **Hy4 needs a large thinking budget, but saturates around 8192 tokens.** At 8192/12288/16384 Hy4 gets 19–20/23, but one GPQA case (`gpqa-8-8`) loops in all three runs and hits `finish_reason=length`. At 16384 its reasoning alone reaches 12306 tokens without emitting the final JSON, so this is not a normal budget limitation — it is a degenerate reasoning loop.
- **Qwen's reasoning ladder is clean above 4096 tokens.** Qwen gets 19/23 at both 8192 and 12288, and 20/23 at 16384, with zero truncations and 532–551 s wall. Qwen 16384 is the fastest clean 20/23 run: 425.8 s, GPQA 12/12, AIME 3/3.
- **AIME is too small for a stable ranking** with only 3 cases. Hy4 4096+ got 3/3; Qwen 2048 got 2/3; Qwen 4096 got 1/3. Treat that as noise until more AIME cases are run.
- **For agent work, Qwen IQ3_S is the practical choice:** 16384 thinking tokens gives the top score (20/23) with zero truncations and only ~7 min wall. Hy4 can also reach 20/23 at 8192 tokens, but it needs ~50 min for the same ladder and still has one degenerate loop case at 16384.
- **If Hy4 is used, do not give it a 2048-token output budget for hard reasoning work.** It needs at least 8192 tokens for the present 23-case ladder; even 16384 does not guarantee termination.

## Caveats

- 23 cases is a pilot, not a statistical benchmark.
- The GPQA/AIME samples are deterministic but small; differences of 1–2 cases are within sampling noise.
- Strict JSON scoring penalizes truncated reasoning: a truncated response counts as failure even if partway correct.

## Files

- `reasoning_ladder.py` — harness, resume by `tier/src_index`
- `reasoning-hy4-off-v2.jsonl`, `reasoning-hy4-2048-v2.jsonl`, `reasoning-hy4-4096-v2.jsonl`, `reasoning-hy4-8192-v2.jsonl`, `reasoning-hy4-12288-v2.jsonl`, `reasoning-hy4-16384-v2.jsonl`
- `reasoning-qwen-off-v2.jsonl`, `reasoning-qwen-2048-v2.jsonl`, `reasoning-qwen-4096-v2.jsonl`, `reasoning-qwen-8192-v2.jsonl`, `reasoning-qwen-12288-v2.jsonl`, `reasoning-qwen-16384-v2.jsonl`
- `reasoning-*[-v2]-summary.json`, logs `reasoning-*.log`
