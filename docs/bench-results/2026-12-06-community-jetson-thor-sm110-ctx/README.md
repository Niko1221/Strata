# Jetson AGX Thor, context sweep: 32768 / 131072 / 262144

Measured on one Jetson AGX Thor (one 122 GiB pool shared by the CPU and the GPU, driver 580.00,
CUDA 13.0, L4T R38, running in `MAXN`, the machine's high-power configuration), December 2026.

Every number comes from a run record. The arms measured here were read out of the `results.json` files
in this folder by `tools/thor/summarize_bench_folders.py` - the `--markdown` mode prints, for every row,
the folder holding the record it read, so a table can be checked cell by cell. The 32768 rows are
reprinted from the [0.2.27 campaign](../2026-12-05-community-jetson-thor-sm110-0227/README.md) and
named by run id; their records are in that folder, not here.

Two suites per arm, as in the [0.2.27 campaign](../2026-12-05-community-jetson-thor-sm110-0227/README.md):

* `standard-v1` - frozen corpus, short / 4K / 16K prompt cells, three repeats, twelve sanity checks.
  `prompt_tps` / `decode_tps` are the engine's own timings, `ttft_s` is the client's first token.
* `serving-smoke` - one serial round and one four-at-once round.

All arms run through the Terminal (`strata launch --context <size> --parallel <n>`), except the Hy4 arms,
which run outside it, and one server at a time, the machine otherwise idle.

![Thor models against context size](../../images/thor-context-sweep.png)

The picture is drawn from the run records by `tools/thor/make_thor_figures.py` (the same `rows()` helper
the tables use), so it cannot disagree with the files. Inkling-2-Mini and Hy4-Flash have no line: the
first returns its long-prompt cells cut, the second refuses the suite. Markers: **not run** = not attempted; **refused** = the engine would
not start that configuration, its own error quoted below; **cut** = the request came back `truncated`
with no token counts, so the suite has no rate to report; **not trustworthy** = a number the tool printed
that the run's own records contradict, quoted rather than deleted.

## Qwen4-35B-A3B - all three `.strata` tiers, all three contexts

| Model | Context | Prompt 4K | Decode 4K | TTFT 4K | Prompt 16K | Decode 16K | TTFT 16K | Sanity | Run |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Compact | 32768 | 903 | 41.5 | 4.51 | 853 | 42.3 | 19.20 | 9/12 | `20261205T161712Z-99eaff41` |
| Compact | 131072 | 921 | 42.1 | 4.43 | 871 | 42.8 | 18.81 | 9/12 | `20261205T230811Z-eef7d288` |
| Compact | 262144 | 922 | 42.0 | 4.42 | 873 | 42.9 | 18.76 | 9/12 | `20261205T231249Z-a2f006a8` |
| Compact (`0.1.75.2` release pkg) | 32768 | 921 | 42.0 | 4.43 | 872 | 43.0 | 18.80 | 9/12 | `q4-compact-32k-rel/` |
| Balanced | 32768 | 890 | 44.3 | 4.58 | 850 | 40.1 | 19.27 | 10/12 | `20261205T225331Z-acd267de` |
| Balanced | 131072 | 888 | 44.4 | 4.59 | 848 | 40.1 | 19.31 | 10/12 | see `q4-balanced-128k/` |
| Balanced | 262144 | 890 | 45.3 | 4.58 | 853 | 40.1 | 19.21 | 10/12 | see `q4-balanced-256k/` |
| Ultra | 32768 | 879 | 41.3 | 4.63 | 840 | 42.4 | 19.49 | 10/12 | `20261205T230323Z-64a0ec1e` |
| Ultra | 131072 | 898 | 42.2 | 4.54 | 858 | 43.5 | 19.09 | 10/12 | see `q4-ultra-128k/` |
| Ultra | 262144 | 900 | 42.4 | 4.53 | 860 | 43.6 | 19.05 | 10/12 | see `q4-ultra-256k/` |

The three 32768 rows' records are in the 0.2.27 folder (`qwen4-compact-32k-standard/`,
`qwen4-balanced-32k-standard/`, `qwen4-ultra-32k-standard/`); the six 131072 / 262144 rows are here.

**What the rows do.** Decode after a 16K prompt: medians of 40.1-43.6 tok/s across all nine cells;
prompt rate 840-922 tok/s; TTFT 18.8-19.5 s. For each tier the three windows overlap each other's
min-max range, which is the honest way to say that no window comes out faster or slower than another
on this data:

| Tier | Context | decode 16K, median (min-max) | TTFT 16K, median (min-max) |
| --- | ---: | ---: | ---: |
| Compact | 32768 | 42.25 (41.30-44.72) | 19.20 (19.15-19.20) |
| Compact | 131072 | 42.84 (42.03-45.16) | 18.81 (18.79-18.81) |
| Compact | 262144 | 42.90 (41.79-45.28) | 18.76 (18.75-18.79) |
| Balanced | 32768 | 40.06 (38.11-43.41) | 19.27 (19.27-19.27) |
| Balanced | 131072 | 40.13 (38.02-43.49) | 19.31 (19.30-19.31) |
| Balanced | 262144 | 40.06 (38.95-44.41) | 19.21 (18.86-19.25) |
| Ultra | 32768 | 42.42 (41.41-45.24) | 19.49 (19.49-19.50) |
| Ultra | 131072 | 43.54 (41.51-46.28) | 19.09 (19.08-19.09) |
| Ultra | 262144 | 43.59 (41.47-46.25) | 19.05 (19.04-19.05) |

Nothing here measures *why* the TTFT row is flat. A bigger window and a longer prompt are different
things - only the prompt decides how much has to be read before the first token - but no arm varied
one without the other, so the flatness of that row is the shape of these numbers, not a measurement of
the cause.

What the window does cost is memory for the mixers. The engine says so at load:

```
q4lite: mixers state arena 2121.6 MiB for 4 slot(s)     (max-context 32768)
q4lite: mixers state arena 6685.4 MiB for 4 slot(s)     (max-context 131072)
q4lite: mixers state arena 12770.4 MiB for 4 slot(s)    (max-context 262144)
```

12.5 GiB of this machine's 122 GiB pool for four slots at 262144 - a tenth of the pool, and nothing
here was measured on a card with a smaller pool, so nothing is claimed about one. Four requests at once
(`serving-smoke`, four-up) is 43.0 / 43.7 / 43.6 tok/s in total at 32768 / 131072 / 262144.

`standard-v1` marks every `.strata` run `nonconforming`: the protocol wants a model file to hash and
a `.strata` pack names none. The speed and sanity numbers are still the suite's own; see the
[0.2.27 report](../2026-12-05-community-jetson-thor-sm110-0227/README.md) for the same note.

## Inkling-2-Mini SQ-20 - four slots at a long window cut every prompt over the slot budget

At 131072 and 262144 with `--parallel 4` the server came up healthy and passed 12/12 sanity checks, but
every `standard-v1` request came back `truncated` with no token counts, so the suite had no rate to
report. What the engine logged in that arm:

```
[InkElastic] off: 4 parallel slots (a slot's K/V cannot grow alone inside one address range); the experts are placed as before
[InkCUDA] prefill chunk 1024 (auto: 87274 MiB free after the experts, 16632 MiB of K/V still to grow, 4 slot(s); --chunk N sets it)
[InkCUDA] Elastic global KV grown: 4096 -> 16384 tokens (max_ctx=262144)
```

Read straight off those lines: with four slots the engine declines to grow one slot's K/V on its own
inside the shared address range, and the global arena ends at 16384 tokens for the whole batch - about
4096 per slot. The suite's serial 4K and 16K cells do not fit in 4096 tokens per slot, and they are the
cells that came back `truncated`. The 32768 four-slot arm logs the same two lines
(`Elastic global KV grown: 4096 -> 16384 tokens (max_ctx=32768)`), and there only the 16K cell was cut.
How the engine sizes that arena is the engine's own business; what was measured is which configurations
answer and which return `truncated`.

The `serving-smoke` four-at-once round in these same arms does complete (31.5 / 31.6 tok/s in total) -
its prompts are short, which fits the slot-budget reading above. It is a different suite with different
prompts, so its numbers and the `truncated` cells above are not in contradiction.

**What the re-runs measured.** Two slots instead of four, at all three contexts: the cells are cut in
exactly the same way. The engine's own line explains why the slot count was never the switch:

```
[InkElastic] off: 2 parallel slots (a slot's K/V cannot grow alone inside one address range)
[InkElastic] off: 4 parallel slots (a slot's K/V cannot grow alone inside one address range)
[InkCUDA] Elastic global KV grown: 4096 -> 16384 tokens (max_ctx=32768 / 131072 / 262144)
```

Elastic K/V is off at two slots as well, and the arena stops at 16384 tokens in every arm, whatever
`--context` asks for. So the fixed budget - about 4096 tokens per slot at four slots - is what the
`truncated` cells are up against, and the `--parallel 2` reading offered above was wrong; it is kept
here because it is what the first pass believed before it was measured.

| Engine | Context | Slots | Prompt 4K | Decode 4K | TTFT 4K | Prompt 16K | Decode 16K | TTFT 16K | Sanity | Run record |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 0.1.75.1 | 32768 | 4 | 833 | 24.3 | 4.06 | cut | cut | 16.45 | 12/12 | `20261206T164846Z-3d82a6bd` (0.2.27 folder) |
| 0.1.75.2 | 32768 | 4 | cut | cut | cut | cut | cut | cut | 12/12 | `inkling-sq20-32k-p4-rel/` |
| 0.1.75.1 | 32768 | 4 | cut | cut | cut | cut | cut | cut | 12/12 | `inkling-sq20-32k-p4-0751/` |
| 0.1.75.2 | 131072 | 4 | cut | cut | cut | cut | cut | cut | 12/12 | `inkling-sq20-128k/` |
| 0.1.75.2 | 262144 | 4 | cut | cut | cut | cut | cut | cut | 12/12 | `inkling-sq20-256k/` |
| 0.1.75.2 | 32768 | 2 | cut | cut | cut | cut | cut | cut | 12/12 | `inkling-sq20-32k-p2/` |
| 0.1.75.2 | 131072 | 2 | cut | cut | cut | cut | cut | cut | 12/12 | `inkling-sq20-128k-p2/` |
| 0.1.75.2 | 262144 | 2 | cut | cut | cut | cut | cut | cut | 12/12 | `inkling-sq20-256k-p2/` |

**Open, and not smoothed over.** The 2026-12-06 afternoon arm (`0.1.75.1`, four slots, 32768, the row at
the top) measured the 4K cell - 833 tok/s prompt, 24.3 tok/s decode - and cut only the 16K cell. The
same build re-run on the same settings on the evening of 2026-12-06 (`inkling-sq20-32k-p4-0751/`) cut
both. Nothing measured so far explains the difference; the free memory the engine reported after the
load differs between the two runs (98 GiB then, 71 GiB now) and the auto-chosen prefill chunk differs
with it, but that is a correlation, not a cause. The long-context story for this shape engine needs an
upstream issue, not a number.

## Four requests at once (`serving-smoke`)

Serial is one request at a time; "4 at once" is four concurrent requests, the total of their token
rates and what each one of them gets. Rates are the phase's completion tokens over its duration, the
way the bench tool prints them (`tools/thor/summarize_bench_folders.py --serving` reads them out of the
run files).

| Model | Context | Serial tok/s | TTFT serial | 4 at once, total | 4 at once, each | TTFT at once | Run |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| Qwen4-35B-A3B Compact | 32768 | 28.4 | 0.40 | 43.0 | 10.7 | 1.26 | `2f2806deecef` |
| Qwen4-35B-A3B Compact | 131072 | 29.4 | 0.39 | 43.7 | 10.9 | 1.32 | `a2116e3805aa` |
| Qwen4-35B-A3B Compact | 262144 | 29.3 | 0.39 | 43.6 | 10.9 | 1.25 | `c7b11311e4b7` |
| Qwen4-35B-A3B Balanced | 131072 | 30.5 | 0.39 | 41.8 | 10.4 | 1.43 | `a693956aa35d` |
| Qwen4-35B-A3B Balanced | 262144 | 31.3 | 0.39 | 43.1 | 10.8 | 1.27 | `8bdff3c7aa68` |
| Qwen4-35B-A3B Ultra | 131072 | 31.5 | 0.39 | 42.5 | 10.6 | 1.30 | `7e2853822415` |
| Qwen4-35B-A3B Ultra | 262144 | 31.6 | 0.39 | 42.5 | 10.6 | 1.26 | `34a8e3748ea6` |
| Inkling-2-Mini SQ-20 | 131072 | 23.0 | 0.21 | 31.5 | 7.9 | 1.77 | `bdd0aba187ec` |
| Inkling-2-Mini SQ-20 | 262144 | 23.0 | 0.20 | 31.6 | 7.9 | 1.77 | `b43aa228e61d` |
| Hy4-Flash SQ-64 | 32768 | 17.7 | 0.66 | 16.5 | 4.1 | 2.56 | `40aa0dc0d4a8` |
| Hy4-Flash SQ-64 | 131072 | 17.8 | 0.63 | 15.7 | 3.9 | 2.54 | `c2007bb6fd9d` |
| Hy4-Flash SQ-64 | 262144 | 17.3 | 0.64 | 15.8 | 4.0 | 2.52 | `010028e466d1` |

The Inkling rows are the four-slot runs, so the concurrent round fits inside the fixed 4096-token slot
budget and completes; the long-prompt cells of `standard-v1` in the same arms do not, which is the
`truncated` finding above.

## Hy4-Flash SQ-64 - what the shape engine accepts, measured at the three contexts

**`standard-v1` cannot run against `strata-hy4`.** Every request it sends is refused, the first line
being the warmup:

```
[strata] 400 invalid request: reasoning_effort error : max, should be no_think/high
```

The suite fixes its sampling profile (`reasoning_effort: max`) and the bench tool offers no way to
change it, so there is no standard-v1 cell for Hy4 on any machine until either side moves. The refusal
is kept next to the run folders (`hy4-sq64-*-final/standard-v1-refusal.txt`).

What was measured instead, all against the `0.1.75.2` package and the flags that measured best in the
[0.2.27 campaign](../2026-12-05-community-jetson-thor-sm110-0227/hy4-sq64/README.md)
(`--chunk 1024 --draft dfly2 --vram-experts-gb 40 --ram-experts-gb 48 --no-engram`, official Tencent
tokenizer, `arch: hy4flash` in the config):

* `serving-smoke`, the suite Hy4 does answer - short prompts, one request then four at once (table in
  the four-at-once section above).
* `tools/thor/hy4_long_prompt_probe.py`, a probe written for this gap: a long prompt, a 128-token
  answer, `temperature 0`, `reasoning_effort: no_think`, streamed, three repeats, median reported with
  the min-max. **It is not standard-v1**: the corpus is generated by repeating one paragraph, so the
  prompt size is only what the engine reports back (3,349 tokens for the ~4K cell, 13,609 for the ~16K
  cell), and the answers are fixed at 128 tokens.

| Context | Prompt | Prompt tokens (engine's count) | TTFT | Prompt tok/s | Decode tok/s |
| ---: | --- | ---: | ---: | ---: | ---: |
| 32768 | ~4K | 3,349 | 10.51 (10.46-10.64) | 319 | 18.7 |
| 32768 | ~16K | 13,609 | 41.83 (41.81-41.90) | 325 | 19.2 |
| 131072 | ~4K | 3,349 | 10.54 (10.53-10.61) | 318 | 18.7 |
| 131072 | ~16K | 13,609 | 41.80 (41.80-41.83) | 326 | 19.0 |
| 262144 | ~4K | 3,349 | 10.43 (10.42-10.52) | 321 | 18.7 |
| 262144 | ~16K | 13,609 | 41.75 (41.73-41.78) | 326 | 19.0 |

Prefill on this shape engine is the slow part: ~320 tok/s against 850-920 for Qwen4-35B-A3B and
1,430-1,640 for Qwen3.6-35B-A3B in the same suite family, on the same machine. Decode (~19 tok/s) is in
line with the 0.2.27 campaign's `17.2` serial figure. Context costs nothing here either: the same
prompt costs the same time at 32768 and at 262144.

## Qwen3.6-35B-A3B UD-Q4_K_XL - the 131072 refusal, and the package that predates the unified-memory fix

The first pass at 131072 with four slots stopped in the loader:

```
strata-q36: not enough VRAM for 4 slots at a context of 131072 (5.56 GiB each, 6.84 GiB free): use fewer slots ("parallel" / --batch) or a shorter --max-context
strata-q36: context 131072 cells, prompt chunk 512, MTP block loaded, 1.29 GiB of VRAM free
```

with 71 GiB of the pool actually available (`MemAvailable`) and 63 GiB of it held by the kernel's page
cache. That is the shape of the problem the branch's fix exists for: on a Tegra part the driver counts
the page cache as used, so the engine sees a few GiB free on a machine that has tens free.

What distinguishes the two packages is checked, not assumed: `nm -C <component>/strata | grep -cE
'credit_reclaimable|q36_mem_info|mem_available_bytes'` answers **0** for the `0.1.74.2` package this arm
first ran on and **1** for the `0.1.75.2` package built for this campaign, so the refusing arm predates
the fix commit `d7918c408` (`q36: on one memory for the CPU and the GPU the page cache is credited back`,
2026-12-05 09:20) and the arms in the table below do not. Four slots at 131072 and at 262144 then load
and measure, which is the answer to the refusal.

| Engine | Context | Slots | Prompt 4K | Decode 4K | TTFT 4K | Prompt 16K | Decode 16K | TTFT 16K | Sanity | Run record |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 0.1.74.2 (before the credit) | 32768 | 4 | 1,508 | 38.2 | 2.71 | 1,354 | 20.8 | 12.13 | 11/12 | `qwen36-32k-standard` in the 0.2.27 folder |
| 0.1.75.2 (with the credit) | 32768 | 4 | 1,630 | 39.9 | 2.52 | 1,434 | 21.7 | 11.48 | 12/12 | `q36-ud32k-rel` |
| 0.1.75.2 | 131072 | 4 | 1,625 | 39.7 | 2.53 | 1,428 | 21.3 | 11.53 | 12/12 | `q36-ud128k-rel` |
| 0.1.75.2 | 262144 | 4 | 1,641 | 41.2 | 2.50 | 1,422 | 23.7 | 11.57 | 12/12 | `q36-ud256k-rel` |

**The same configuration, two builds.** The load-time accounting is what changed, in the engine's own
lines, for four slots at 131072:

```
0.1.74.2   4 sessions (--batch): 5.56 GiB of VRAM each at a context of 131072 (22.23 GiB in all), 6.84 GiB free before them
           hybrid experts: 0 of 256 per layer in VRAM (0.00 GiB), all 18.75 GiB in pinned host memory   -> refused, exit 1
0.1.75.2   4 sessions (--batch): 5.56 GiB of VRAM each at a context of 131072 (22.23 GiB in all), 82.41 GiB free before them
           every routed expert in VRAM (18.75 GiB) in 44.8 s                                            -> runs
```

At 262144 the same engine takes `11.06 GiB` of K/V per slot (`44.23 GiB in all`) and reports
`67.98 GiB free before them` - four 256K slots on one 122 GiB pool, which the old build could not have
counted at all.

## Commands

```sh
# Terminal-launched arms, one at a time (the sweep script kept at /tmp/ctx_fix2.sh on the machine):
STRATA_COMPONENTS_DIR=$HOME/rel-comp python terminal/strata.py launch \
  --family <family> --model <tier> --context <32k|128k|256k> --parallel <n> \
  --no-api-key --no-tui --tune skip --yes --port 8094
python terminal/strata.py bench run --url http://127.0.0.1:8094 --suite standard-v1 \
  --out docs/bench-results/2026-12-06-community-jetson-thor-sm110-ctx/<arm> --quiet --output json
python terminal/strata.py bench run --url http://127.0.0.1:8094 --suite serving-smoke \
  --request-timeout 900 --out docs/bench-results/2026-12-06-community-jetson-thor-sm110-ctx/<arm>-smoke \
  --quiet --output json
python terminal/strata.py launch --stop

# Hy4 runs outside the Terminal, through the serve runner with a hand-written engine config:
cd terminal && python -m serve.server --engine strata --config ../hy4-cfg-<arm>.json --host 127.0.0.1 --port 8095

# the tables:
python tools/thor/summarize_bench_folders.py --markdown \
  docs/bench-results/2026-12-06-community-jetson-thor-sm110-ctx
```

`--request-timeout` is refused by `standard-v1` (the protocol fixes the workload); passing it makes the
bench exit with `--request-timeout do not apply to the standard suite` and leaves no run folder, which
is how the first Hy4 arms were lost.

Which engine build a component carries (the check behind the Qwen3.6 section):

```sh
nm -C ~/rel-comp/engine/*/strata | grep -cE 'credit_reclaimable|q36_mem_info|mem_available_bytes'
```
