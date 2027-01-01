# RTX 2080 Ti 11 GB (sm_75, WSL2), engine 0.1.100 — Qwen4-35B-A3B Q4_K_M: serve decode −27 %, the #12532 q4 tier reset; `STRATA_Q4_TIER_RESET=0` restores it

Measured on 2027-01-01 by onkanat. One RTX 2080 Ti 11 GB (sm_75) serving
`Qwen4-35B-A3B` Q4_K_M: engine 0.1.100 measured **74–89 tok/s** warm decode and
**79.4 tok/s** on the 10-question gate where engine 0.1.99, same profile, same
argv, same machine minutes apart, measured **96–123 tok/s** and **85.7 tok/s**
(warm decode ×0.72). The difference is the new per-request `q4 tier reset`
(PR #12532, commit `b08e6074c`): at the start of every request the serve loop
puts the VRAM residency back to the first request's snapshot
(`strata serve: q4 tier reset: … slots refilled to the first request's
residency`), so the adaptive expert tier cannot keep what it learned across
requests and the decode expert-cache hit rate stays at the first-request level
(per-request median 43.4 % against 78.0 %). With `STRATA_Q4_TIER_RESET=0`, the
kill switch added in the same commit, the same 0.1.100 engine measures the
0.1.99 numbers (warm decode 116.7 / 126.8 tok/s, hit median 76.7 %, gate
91.97 tok/s). This is a serve-path report, not the standard `strata bench run`
protocol.

## Hardware and software

- GPU used by the engine: NVIDIA GeForce RTX 2080 Ti, 11,264 MiB, device 1
  (sm_75); a second card (RTX 3050, device 0) runs an unrelated service and is
  not used by the engine; driver 610.88
- CPU: Intel Xeon W-2145 (8 cores, 16 threads); installed RAM: 128 GiB, WSL2
  sees 62 GiB
- OS: Windows 11 Pro for Workstations; the engine runs inside WSL2 (Ubuntu
  24.04 LTS, kernel 6.18.58.1-microsoft-standard-WSL2)
- Strata: Terminal 0.2.48 with engine 0.1.100 (`…/engine/0.1.100-linux-x86_64-cuda-cuda13/strata`);
  row A is the previous engine 0.1.99 on the same profile and argv
- Background: the engine's own server was the only load on the 2080 Ti between
  runs; nothing else was started or stopped during a row

## Model and configuration

- Model: `Qwen4-35B-A3B` Q4_K_M (pack-trunk40, MTP `--mtp mtp-rt`, `--vision`)
- Context 131,072; parallel 1; `--kv int8`, `--kv-resident 16384` (auto),
  `--prefill 4096`, `--expert-cache auto` (2,434 slots of 10,240), `--spec 2`,
  `--lookup-max-t 4`, conversation cache 8192 MiB / 64 slots / 1024-token minimum
- Expert profile `expert-profile-40x256.bin`: **not rewritten** by the 0.1.100
  update (mtime 2026-12-04 09:24, 81,944 bytes)
- argv is byte-identical in all four rows (only the engine version directory
  differs), e.g. `--serve --pack …/pack-trunk40 --native …/trunk40.gguf
  --native-dense-gguf …/trunk40.gguf --ple-gguf …/Qwen4-35B-A3B-Q4_K_M.gguf
  --expert-profile …/expert-profile-40x256.bin --expert-cache auto --prefill
  4096 --max-context 131072 --kv int8 --spec 2 --mtp …/mtp-rt
  --conversation-cache-mib 8192 --conversation-cache-slots 64 --lookup-max-t 4
  --vision --conversation-cache-min-tokens 1024`
- Engine-reported residency, identical in A, B and C: `the prompt path borrows
  1208 CUDA0 cache slots (2.14 GiB)`, `#4870 mid-coverage expert cache (2434 of
  10240 slots, 23.8 %): adaptive defaults every 4 -> 2, swaps 96 -> 192, decay
  0.70 -> 0.92`, `verify: window up to 4 tokens, 48.5 MiB of device buffers`

## Method

Not the standard protocol: no `strata bench run`, no 20-run warm-up, one run of
each script per row. Each row is one engine start, then the same two scripts:

- `scripts/gate107.py` — 10 short questions (Turkish answers, CJK check), one
  tool call, one image question, two long generations; reports median tok/s and
  the correctness counts
- `scripts/q4-uzun.py` — per size (4096 and 16384 target tokens): a cold
  1-token request (prefill), the same prompt again with `max_tokens 200` (warm:
  prefix reuse + decode), and a new prompt with `max_tokens 200` (cold full
  answer + needle). The prompt carries its own nonce (`…-4096-1`), so the
  prompt text differs between rows by that tag only; temperature 0
- Three runs of `q4-uzun.py` per row; the medians below are over those three
- Row B2 is B repeated end-to-end (repeatability check); row C is engine 0.1.100
  with `STRATA_Q4_TIER_RESET=0` in a systemd drop-in
  (`scripts/tier0-test.sh`), everything else unchanged
- Engine logs: `/root/.local/state/strata/launch/qwen4-128k-int8.engine.log`
  (appended across restarts; one session per row); `raw/engine-lines.txt` quotes
  the plan lines, the tier reset lines and the first hit-rate lines of each row
- `raw/hit-series.tsv` is every request of every row with the engine's own
  `decode expert cache hit rate: X% (h hits / l lookups)` figure

## Results

Warm decode is `completion_tokens / (wall − ttft)` of the `B_sicak_200`
request; prefill is `prompt_tokens / wall` of the cold 1-token request; the hit
rate is per request from the engine log (`results.json` has all runs).

| Row | Engine | Setting | Gate median tok/s | 4K cold prefill | 16K cold prefill | 4K warm decode | 16K warm decode | Hit % median / weighted |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 0.1.99 | default | 85.73 | 1941.1 | 2611.2 | 121.7 | 122.9 | 78.0 / 77.5 |
| B | 0.1.100 | default | 79.37 | 1753.9 | 2446.2 | 87.6 | 89.0 | 43.4 / 64.7 |
| B2 | 0.1.100 | default, repeated | 79.40 | 1723.9 | 2448.2 | 93.8 | 86.2 | 40.2 / 64.0 |
| C | 0.1.100 | `STRATA_Q4_TIER_RESET=0` | 91.97 | 1970.6 | 2574.3 | 116.7 | 126.8 | 76.7 / 78.1 |

Against A: B is ×0.926 gate, ×0.904 4K prefill, ×0.937 16K prefill, ×0.720 4K
warm decode, ×0.724 16K warm decode; B2 is the same pattern (×0.926, ×0.888,
×0.938, ×0.771, ×0.701); C is ×1.073, ×1.015, ×0.986, ×0.959, ×1.032, and its
hit-rate column lands on A (76.7 / 78.1 against 78.0 / 77.5).

Quality is equal in all four rows: 10/10 answers, 0 CJK characters, tool call
1/1, image 1/1, needle 4/4. Seven of the ten gate answers are byte-identical in
A, B and C; the three that differ are the free-form long ones (question 10: 279 /
377 / 391 completion tokens in A / B / C) and all still pass. Decode on those
long answers is ×0.88 and ×0.97 of A (78.34 and 93.12 tok/s in A, 68.78 and
89.96 in B, 81.74 and 102.21 in C): a long generation warms the cache inside
its own request, which is why the gap is a per-request one.

The hit rate is not a prompt artefact: the first requests of a row are short
identical questions (38–42 prompt tokens) and the six-request series reads the
same in A and C while B stays at the floor:

| request | 1 | 2 | 3 | 4 | 5 | 6 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A (0.1.99) | 25.0 | 45.9 | 58.5 | 49.3 | 72.5 | 78.1 |
| B (0.1.100) | 25.0 | 23.7 | 23.3 | 31.1 | 23.2 | 73.3 |
| B2 (0.1.100) | 27.9 | 22.5 | 25.0 | 23.7 | 23.3 | 31.3 |
| C (`STRATA_Q4_TIER_RESET=0`) | 25.0 | 45.9 | 58.5 | 49.3 | 72.5 | 77.8 |

On the 16K warm requests A holds 77.9–80.0 %, C 76.3–77.8 %, B 50.0–50.5 %.
Misses are served from the host RAM expert arena over PCIe, which is where the
decode time goes.

## What happened in the engine

`q4 tier reset` is new in 0.1.100 (commit `b08e6074c`, PR #12532 — "qwen4
serve: repeatable requests with the adaptive tier on", follow-up `bb2204452`).
It snapshots the VRAM residency at the first request of a serve process and, at
the start of every later request, refills the slots and resets the tier usage
and rounds back to that snapshot, so that a repeated request walks the same
code path. The 0.1.100 log of row B has 25 such lines (`q4 tier reset: 192 … 1344
slots refilled to the first request's residency (0 failed)`), B2 has 27; the
0.1.99 log of row A and the log of row C have none.

With the reset on, the adaptive expert cache of a session never gets past the
first request's residency: every request starts cold again, the hit rate above
is what a cold request sees, and only a long decode inside one request warms
the cache (×0.88–0.97 on the two 100+-token gate answers above, ×0.72 on the 200-token
short ones). `STRATA_Q4_TIER_RESET=0` turns the reset off at startup and
gives back the warm adaptive residency — row C is row A.

## A separate observation: 4K requests lose their parked prefix in 0.1.100

Independent of the tier reset and **not** fixed by it: when the 16K prompt is
the live chat and a 4K prompt follows, 0.1.100 keeps the 16K chat in place and
reads the 4K prompt cold (`prompt 4418 tokens = 0 reused + 4418 read in 2452 ms`,
ttft 2.2–2.4 s), while 0.1.99 reused the parked checkpoint
(`4414 reused + 4 read in 49 ms`, ttft 0.05 s). The log names the mechanism in
both B and C: `conversation cache: holding 17539-token live chat in-place for
4418-token side request (saved 4480-token prefix …)`. 16K requests reuse
(`17496 reused + 4 read`) in every row. This costs the 4K "warm" rows their
ttft, not their decode; it is left here as a measurement for the conversation
cache change, not as part of the regression above. 0.1.100 carries
`conversation cache(q4_lite): dynamic side-request in-place hold cap (>4096
tokens) and --conversation-cache-side-prefix` (commit `63f65fe75`, closes
#12460); the `--conversation-cache-side-prefix` flag was not tested here.

## Reproduce

`scripts/q4-uzun.py` and `scripts/gate107.py` are the exact scripts used (paths
at the top of each); `scripts/tier0-test.sh` is row C: write
`Environment=STRATA_Q4_TIER_RESET=0` into a drop-in for the serve unit, restart,
run the two scripts. Row B is the same without the drop-in.

## Files

- `results.json` — every run, per size, with the engine plan lines and hit-rate series per row
- `raw/hit-series.tsv` — per request: prompt tokens, reused, generated, tok/s, hit %, hits, lookups
- `raw/engine-lines.txt` — verbatim engine log lines (start, residency, tier reset, reuse, hit rate)
- `scripts/q4-uzun.py`, `scripts/gate107.py`, `scripts/tier0-test.sh`
