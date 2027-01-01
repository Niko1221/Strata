# Community benchmark on 2× NVIDIA GeForce RTX 4060 Ti 16 GB (Windows 11, WSL2)

Measured on 2026-12-31 by onkanat. Two identical 16 GB cards, engine 0.1.97,
`Qwen3.8-Flash-Next` GSQ-RCO IQ3_S at 262,144 tokens: the default G2
("experts-held") auto split chose K=15 (15 layers on CUDA0, 33 on CUDA1) and
measured **103.06 tok/s** decode, while the same engine, profile and machine
with `--layer-split 23` (23/25 layers) measured **123.55 tok/s** (+19.9 %) and
**1,575.1** vs **1,250.7 tok/s** at an 85K prompt. G2 ranked by experts held:
K=15 holds 11,144 pairs (~97.7 % of the routed mass) against 10,714 (~97.6 %)
for K=23, and predicted 44.8 ms against 45.0 ms per decode window. This is a
speed report of the split rule, not the standard `strata bench run` protocol.

## Hardware and software

- GPU and VRAM: 2 × NVIDIA GeForce RTX 4060 Ti, 16,380 MiB each; driver 610.88
- CPU: Intel Xeon W-2145 (8 cores, 16 threads); installed RAM: 128 GiB
- OS: Windows 11 Pro for Workstations, 10.0.26300 (26H2); the engine runs inside
  WSL2 on this host and sees both cards; its own PCIe probe read 6.2 GB/s
  host→device
- Strata: Terminal 0.1.57, engine 0.1.97 (`session is up (engine 0.1.97)`); the
  morning baseline row A ran engine 0.1.94 before the update
- Background workloads: not recorded; the server was idle between the runs and
  only the measurement requests were sent after each start

## Model and configuration

- Model and quantization: `Qwen3.8-Flash-Next` GSQ-RCO `IQ3_S` (262,144-token preset)
- Context: 262,144 tokens; parallel slots: 1
- Settings: the install's own profile, unchanged; `--draft-conf 0.7` (DFlash2
  drafter on), thinking off for every request, temperature 0
- Layer split under test: `--layer-split auto` (engine default, G2) against
  `--layer-split 23` (fixed, in the same launch profile)
- Engine-reported settings at run time (row G, the default): `CUDA0 runs layers
  0-14`, `CUDA1 runs layers 15-47, expert cache 3840 slots (7.59 GiB), 3840 of its
  16896 profiled pairs`; row H: `CUDA0 runs layers 0-22`, `CUDA1 runs layers 23-47,
  expert cache 4264 slots (8.52 GiB), 4264 of its 12800 profiled pairs`

## Method

Not the standard protocol: no `strata bench run`, no `results.json` contract, no
twelve sanity checks. Requests went to the server's HTTP API with the stream on;
model loading is not timed.

- decode: 3 × 330 tokens of the prompt "1'den 300'e kadar, virgülle sırayla say."
  (count from 1 to 300); `tok/s = completion_tokens / wall`, median of the 3 runs
  (run 1 is cold, `tok/s` without TTFT is in `results.json`)
- 85K decode: a 91,478-token fresh prompt (numbered filler, no reuse) followed by
  400 generated tokens; same `tok/s` formula, TTFT excluded from `tok/s_ttft_cik`
- prefill: fresh prompts of 4K / 16K / 85K tokens (`prompt_tokens / wall`, 1 token
  cap), a nonce at the middle of the 85K prompt and the answer read back
- quality: 10 short Turkish questions (arithmetic, capitals, plurals), 10/10 in
  every row; `scripts/measure_gate.py` holds the questions
- scripts: `scripts/measure_gate.py` (questions, prefill, needle) and
  `scripts/measure_decode.py` (decode suite); prompt strings are Turkish
- order: rows were measured minutes apart on the same day, not interleaved:
  A 17:06–17:08 (engine 0.1.94), G 20:35–20:37 (engine 0.1.97, auto → K=15),
  H 20:58–21:00 (engine 0.1.97, `--layer-split 23`), P 21:10–21:12 (engine 0.1.97,
  production, `--layer-split 23` pinned in the profile). G and H are the pair to
  compare: same engine, same profile, same machine, 21 minutes apart

## Results

| Row | Engine | Layer split | Decode tok/s (median) | 85K decode tok/s | Prefill 4K tok/s | Prefill 16K tok/s | Prefill 85K tok/s | 85K TTFT s | Quality |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 0.1.94 | auto → K=23 | 127.81 | 112.96 | 692.5 | 932.1 | 1581.4 | 59.05 | 10/10 |
| G | 0.1.97 | auto → G2 K=15 | 103.06 | 106.24 | 821.4 | 904.5 | 1250.7 | 73.38 | 10/10 |
| H | 0.1.97 | `--layer-split 23` | 123.55 | 112.93 | 674.4 | 918.2 | 1575.1 | 58.07 | 10/10 |
| P | 0.1.97 | `--layer-split 23` (serving) | 130.85 | 125.55 | not measured | not measured | 1557.5 (from TTFT) | 58.73 | not measured |

Per-run decode tok/s (`completion_tokens / wall`, 330 tokens each): A 71.68 /
127.81 / 132.80 · G 71.54 / 103.06 / 104.46 · H 71.82 / 123.55 / 128.91 ·
P 76.19 / 131.63 / 130.85. The 85K needle (the nonce at the middle of the prompt)
was answered correctly in A, G, H.

Engine's own plan lines for the same profile (`raw/engine-plan-lines.txt`):

- A (0.1.94): `K=23 - predicted 45.0 ms per decode window; the caches hold 10714 of
  24576 profiled pairs (~97.6% of the routed mass), best of 46 placements`
- G (0.1.97): `layer split auto (G2 experts-held): chose K=15 (held=11144,
  min_spare=-26474 MiB, bottleneck=27.8 ms) over legacy K=16 (held=11109; set
  STRATA_SPLIT_BY_HELD=0 for legacy)` and `K=15 - predicted 44.8 ms per decode
  window; the caches hold 11144 of 24576 profiled pairs (~97.7% of the routed
  mass), best of 46 placements`
- H (0.1.97, fixed): no `auto` plan lines are printed for a fixed split; the
  engine logged `layer split across 2 GPUs: CUDA0, then CUDA1 (split 23)` and the
  layer ranges above

G held 430 more pairs than A (11,144 against 10,714, +4.0 % of A's count). On
the same engine build, switching from G to H raised decode by 19.9 % and 85K
prefill by 25.9 %, while lowering 4K prefill by 17.9 %. H has no printed
held-pair count (a fixed split prints no auto plan lines), so its held pairs are
not compared here.

## Correctness and limitations

- 10/10 short questions and the 85K needle in A, G and H; the needle is a single
  recall check at one depth, not a quality proof. Row P has speed only.
- Not the standard protocol: custom prompts, 3 runs per point, single machine,
  and the rows are sequential, not ABBA-interleaved. A and G/H differ in engine
  version (0.1.94 vs 0.1.97) and the engine rewrote
  `learned-expert-profile.bin` at 17:09 during the update, so A also differs in
  the expert profile; G against H is the clean pair.
- The host is Windows 11 with WSL2: an earlier same-day row with legacy K=16
  (`STRATA_SPLIT_BY_HELD=0`, 19:18) measured 94.18 tok/s and was not comparable —
  the WSL2 VM was restarted before G. Host state is a confounder this report
  does not separate from the split; it is why both G and H were re-measured after
  the restart and P after the fix.
- 4K prefill went the other way (G 821.4 vs H 674.4 tok/s); the 16K point is flat.
  Not explained here.
- Both cards are the same model at the same link speed (6.2 GB/s), so the
  imbalance is not a faster second card. The plan line's `min_spare=-26474 MiB`
  for the chosen candidate is negative: G2's ranking prefers `held` first and
  only then headroom (`pick_by_experts_held` in
  `engine/include/strata/program/split_rules.hpp`, v0.2.45 source `233fe3b3d`).
  Main's routed-mass ranking (#12247) sits inside `#ifdef STRATA_Q4_LITE` there
  and was not compiled into this CUDA build.
- Reproduce: the pinned profile only differs by `--layer-split 23`; set it back
  to `auto` to see G.
