# Community benchmark: 3x RTX 2080 Ti (11 GB), layer split auto vs a tuned split

Measured on 2026-12-05. Prompt reading speed is the engine's prompt tokens divided by the time to the first token (client side, `max_tokens` 1); decode speed is 300 generated tokens over the request time. Speed only; answer quality was not judged.

## Hardware and software

- GPU: 3x NVIDIA GeForce RTX 2080 Ti 11 GB (driver 580.173.02); PCIe 3.0 x16, x16 and x8; power limit 160 W per card
- CPU: Intel Core i9-7900X; RAM 91.7 GiB; OS: Linux 7.0.0-44-generic
- Strata: Qwen4 q4-lite engine 0.1.74 (CUDA 13); Flash-Next engine 0.1.67
- Background workloads: none other than the benchmark

## Model and configuration

- Qwen4-35B-A3B, UD-Q4_K_XL (Unsloth), q4-lite pack; `--expert-cache auto --prefill 2048 --spec 4 --mtp --max-context 262144 --kv int8 --kv-resident 16384 --vram-reserve-mib 1024 --vision`, `--parallel 5`
- Qwen3.8-Flash-Next GSQ-RCO abliterated, IQ2_XS; `--kv-resident 32768 --prefill auto`
- Only `layer_split` differed between arms (`auto` vs the value shown). Every run started a fresh engine.

## Method

Random-word prompts (fixed seed per size), 12K / 30K / 100K tokens, temperature 0. First request after each start loads the model and is discarded. 5 pairs, order swapped on every pair. `tune_split.py` restarts the server with candidate splits, times two prompts each and keeps the faster; `ab_bench.py` ran the pairs.

## Results

Qwen4-35B-A3B, 3 cards, auto `15,29` vs `16,31`, median (range) of 5 runs per arm, tok/s:

| Prompt | auto | 16,31 | Change |
| --- | --- | --- | --- |
| 12K tokens | 2115 (2074-2137) | 2458 (2421-2464) | +16.2% |
| 30K tokens | 2318 (2295-2329) | 2647 (2613-2670) | +14.2% |
| 100K tokens | 2425 (2408-2435) | 2637 (2617-2643) | +8.7% |
| decode, 300 tokens | 62.4 (58.3-70.2) | 73.8 (68.9-75.7) | +18.3% (noisy) |

Repeat with one fixed prompt, 4 runs per arm: 12K 2094 vs 2425 (+15.8%), 30K 2312 vs 2649 (+14.6%).

Other splits timed at 30K (tuner): `16,30` 2556, `15,30` 2556, `17,32` 2452, `16,32` 2353, `16,31` 2651 (single runs).

Tuner results, single runs (best of 2 per split):

| Model and setup | auto | best split found | Change |
| --- | --- | --- | --- |
| Qwen4, 3 cards, 12K | 2128 (15,29) | 2442 (16,31) | +14.8% |
| Qwen4, 3 cards, 30K | 2268 (15,29) | 2651 (16,31) | +16.9% |
| Flash-Next IQ2_XS, 3 cards, 30K | 1590 (14,32) | 1888 (18,36) | +18.7% |
| Qwen4, 2 cards x16/x16, 12K | 1107 (21) | 1192 (23) | +7.7% |
| Qwen4, 2 cards x16/x8, 12K | 966 (21) | 1128 (24) | +16.8% |
| Qwen4, 1 card (`--prefill` / `--kv-resident` only) | 460 | 460 | none found |

Card order `2,0,1` (x8 card first): best 2373 tok/s, about 3% below `0,1,2` with `16,31`.
`--prefill 4096` vs 2048 at `16,31`, 1 run each: 12K -3%, 30K +10%, 100K +13% (2657 vs 3003).

Per-request data: `data/`. Engine log lines: `data/` (tuner outputs).

## Correctness and limitations

Output text differs between auto and `16,31` on some prompts (floating point order changes with the split); the same split repeated the same text at 12K and drifted slightly on longer outputs. Answer quality was not measured. One rig, one CPU, one power limit. Prompts are random words. Decode speed varies a lot between starts.
