# dsv41 comparison experiment: matching the official 2x RTX 3090 conditions

Follow-up to the initial report, run 2026-12-24 evening. Question: can 2x RTX 3080 20 GB
reach the official 2x RTX 3090 48 GB numbers (plain 23-48 tok/s, DSpark 31-59) by
matching their measurement conditions (single-session steady state, parallel=1)?

Three arms, same machine / same launch parameters as the main report
(IQ1_S 128K, DSpark on, engine 0.1.91):

| Arm | Conditions | Decode tok/s (1K/4K/16K prompt) |
|---|---|---|
| A cold (repeat of original) | fresh random prompt each round, parallel=2 (default) | 14 / 22 / 17 |
| B warm steady state | one session, 10 follow-up rounds (hot expert routing) | 15.2 - 18.4, last-5 median 17.5 |
| C parallel=1 | turbo's C1 constraint applied to a 2-GPU rig | 18 / 19 / 18 |
| C2 warm @ parallel=1 | B + C combined | 13.6 - 17.9, last-5 median 16.6 |

DSpark acceptance 58-75% throughout. Per-request data: `bench-cold.jsonl`,
`bench-warm.jsonl`, `bench-p1.jsonl`, `bench-p1-warm.jsonl`.

## Findings

1. **Neither lever moves the needle.** Steady-state routing adds ~+2.5 tok/s;
   parallel=1 adds ~+2-4. Both together do not stack (16.6 < 17.5).
2. **The gap to the official 2x 3090 numbers is VRAM capacity, not scheduling.**
   With 40 GB total, 73% of routed experts (11,462 of 15,744) live in system RAM
   (77.7 GB, 1.48 ms/expert CPU lane). The official 48 GB rig keeps most routed
   experts on-GPU. Our 4K-prompt decode (22) matches their plain low end (23),
   which is consistent: same GA102 generation, same per-token expert traffic —
   the missing 8 GB costs the upper half of their range, not the floor.
3. **The "1.25" column in the official hardware matrix corresponds to this same
   IQ1_S release** (1.50 bpw total; 1.25 is the effective routed-expert bits).
   There is no lighter published build to switch to: the catalog is
   IQ1_S (1.50) / IQ1_M (1.75) / IQ2_XXS (2.00) only.
4. Small-card matrix rows (3060 24-32, 5060 Ti 29-34) are single-chat turbo mode
   (strict C1, <= 17 GiB single GPU) best-case numbers; a community issue (#11112)
   measured 9.49 tok/s on a 5060 Ti under a neutral protocol.

Environment note: the service was restored to Qwen3.8-Flash-Next production after
the window; health verified, ~23 min downtime total.
