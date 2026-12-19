# Additional measurements: methods and evidence

Supplementary to `README.md`; not part of the `strata_bench.py` suite. All measurements are the engine's own timing lines (`strata serve: prompt N tokens = X reused + Y read in T ms (P tok/s), G generated in D ms (R tok/s), drafts accepted A of B`), read from the install's engine log. The log itself stays on the measuring machine and is not shipped; every number below is quoted from it (representative lines shown).

## Deterministic 1000-token decode

Request (temperature 0, fixed seed, no sampling variance):

```json
{"model": "qwen4-35b-a3b-ud-iq4_xs",
 "messages": [{"role": "user", "content": "Write a short technical note, about 700 words, on how a modern CPU memory hierarchy works: caches, prefetching, TLB, and NUMA. Use headings and keep it factual."}],
 "max_tokens": 1000, "stream": false, "temperature": 0, "seed": 1234}
```

Four back-to-back runs per configuration, engine kept loaded. Parsed from lines such as:

```text
strata serve: prompt 63 tokens = 59 reused + 4 read in 47 ms (84.8 tok/s), 1000 generated in 13057 ms (76.6 tok/s), drafts accepted 404 of 481, 1 checkpoints
```

- Final config (`--prefill auto --prefill-pipe 1536`, MTP `--spec 2`), 4 runs: 75.7, 76.9, 77.1, 76.7 - mean 76.6.
- Earlier session, same MTP settings (`--prefill 4096`, different conversation-cache size): 77.2, 77.2, 78.1, 78.7 - mean 78.1. Decode does not depend on the prefill chunk size; the spread is session-to-session drift (~2-3%).
- `--spec 3` (verify window 5), 6 runs: 79.3, 70.2, 71.3, 70.4, 77.3, 73.4 - mean 73.7, acceptance 2730/3742 = 73.0%.

## Copy-heavy repeat-code request

About 4,900-character request body (four repetitions of a code block), `max_tokens` 1600. Parsed lines:

```text
strata serve: prompt 1438 tokens = 0 reused + 1438 read in 2437 ms (590.1 tok/s), 1480 generated in 11704 ms (126.5 tok/s), ...
strata serve: prompt 1438 tokens = 0 reused + 1438 read in 2419 ms (594.5 tok/s), 1480 generated in 12165 ms (121.7 tok/s), ...
```

- Baseline: 126.5 tok/s decode, suffix drafts 1007 of 1011 accepted.
- With `--lookup-chain 2`: 121.7 tok/s (-3.8%), suffix drafts 975 of 980; the chain was used in 27 of 393 windows (50 of 54 chained drafts accepted). Free-form 1000-token runs were unchanged (77.8 mean). Rejected.

## Prefill-pipe A/B

Same 8,756-token prompt (tail of a large code file with a fresh nonce), one run each arm:

```text
strata serve: prompt 8756 tokens = 0 reused + 8756 read in 9298 ms (941.7 tok/s), 64 generated in 844 ms (75.8 tok/s), ...
strata serve: prompt 8756 tokens = 0 reused + 8756 read in 11028 ms (794.0 tok/s), 64 generated in 925 ms (69.2 tok/s), ...
```

- `--prefill-pipe 1536`: 941.7 tok/s; without it: 794.0 tok/s (+18.6%, ~1.7 s less per turn-sized read). Decode unchanged within noise.
- Cold 77,674-token prompt with the pipe: `prompt 77674 tokens = 0 reused + 77674 read in 56664 ms (1370.8 tok/s), ...` (the ratio gain washes out at 8,192-token chunks, as expected).

## MTP spec 2 vs spec 3

Same deterministic request, 6 runs with `--spec 3` and 4 with `--spec 2`:

```text
--spec 3: 1000 generated in 14249 ms (70.2 tok/s), drafts accepted 434 of 625
--spec 2: 1000 generated in 12712 ms (78.7 tok/s), drafts accepted 399 of 479
```

spec 3 (window 5): mean 73.7, acceptance 73.0%. spec 2 (window 4): mean 78.1, acceptance 83.7%. The third draft token rarely survives, so window 5 wastes verify rounds; window 4 kept.

## Engine 0.1.76 + DFlash2

Engine 0.1.76 installed from the 0.2.28 release; Qwen4 DFlash2 pack built from the RadixArk checkpoint (`tools/dflash2_pack.py`, q4_0, 405 MB, 81 tensors). Eight runs each arm at confidence 0.35, window 6:

```text
DFlash2: 1000 generated in 12853 ms (77.8 tok/s), drafts accepted 410 of 472
MTP on 0.1.76: 100 generated in 1345 ms (74.3 tok/s), drafts accepted 38 of 51
```

DFlash2 mean 77.8 vs MTP-on-0.1.76 mean 74.25 (+4.8%), but 0.1.75.1's MTP measured 75.8-78.1 on the same machine: parity overall. Engine pinned back to 0.1.75.1.

## INT8 dense on sm_61 (dp4a)

Environment for the server process: `STRATA_Q8_PACKED=1 STRATA_Q8_SM60=1 STRATA_MTP_Q8_SM60=1`. Startup logged:

```text
strata q8 sm60: Q8_0 decode GEMVs on the Pascal kernel (STRATA_Q8_SM60=1)
native dense: STRATA_Q8_PACKED=1 packed 190 Q8_0 matrices for decode (+658.8 MiB)
native dense: STRATA_Q8_PACKED=1 packed 84 Q8_0 matrices for decode (+286.9 MiB)
native dense: STRATA_Q8_PACKED=1 packed 106 Q8_0 matrices for decode (+371.9 MiB)
```

Four runs: 75.7, 74.3, 77.8, 76.6 - mean 76.1 vs 76.6 for the same config without the env vars. The packed copies cost +1.3 GiB and shrank the expert cache from 4,864 to 4,608 slots; reverted.

## MTP flag probes

`--mtp-q4 proj` (10 projections as Q4_0, 21.5 MiB): four runs 77.2, 77.3, 75.5, 78.2 - mean 77.05 (+0.6%, within noise). `--mtp-q4 all` logs `has no effect` because no draft-vocabulary subset (`draft_vocab.bin`) is installed. `--mtp-hnorm stream`: four runs 75.5, 76.3, 77.8, 78.0 - mean 76.9 (+0.4%, noise). Neither kept.

## Real agent workload

Engine log lines since a timestamp marker placed before the session, counted with a small script (grouped by prompt size):
294 requests, 288,684 generated tokens, 3,871.2 s decode, 74.6 tok/s weighted, acceptance 84.3%, prompt reuse 95.6%, prefill 764 tok/s. By prompt size: 0-20k 79.1 (80 req), 20-60k 76.2 (90 req), 60-100k 76.7 (30 req), 100k+ 72.3 (94 req). Reproducible from the engine log with the same regex; no transcripts are needed.
