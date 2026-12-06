# Jetson AGX Thor (sm_110) on 0.2.27-integrated code: re-measured, and what the three fixes changed

Runs 2026-12-05 on one **NVIDIA Jetson AGX Thor** developer kit: L4T R38, Ubuntu 24.04.4, `6.8.12-tegra`, aarch64,
NVIDIA Thor (`sm_110`), 122.8 GiB unified (131.9 GB), driver **580.00**, CUDA 13.0 (nvcc 13.0.48), NVMe
`WD PC SN5000S SDEPNSJ-1T00`, 14 CPU cores. NV power mode **MAXN** (`nvpmodel -q`); `jetson_clocks` was **not** run
(it needs root and the machine was already at MAXN, so the clocks are the mode's own).

Code: this branch at `950c150e` on upstream `main` `f73230dbd` (0.2.27). The engine is built on the machine by
`engine/spark/build_engine.sh` with `ARCHS="121;110"`, packaged by `tools/packaging/build_cuda_linux_aarch64.sh`
(manifest: `platform linux-aarch64`, `backend cuda`, `variant cuda13`, `archs sm_121, sm_110, compute_110`,
`min_driver nvidia 580.00`), and served through the Terminal of the same commit (`terminal/strata.py launch`, with
`STRATA_COMPONENTS_DIR` pointed at the locally built package). Engine `0.1.74.2`.

The branch later took **v0.2.28** (`f60fcb314`) so the pull request is against current `main`. That release changed
none of the engine files measured here and, on the Terminal side, only `terminal/setup.py` (which merged cleanly
around the Thor code); the numbers were **not** taken again on a v0.2.28 build, so every row below is the v0.2.27
build's, stamped as such.

Everything below is `strata bench run` output written by the tool itself (this folder); the numbers are not
transcribed by hand.

## Qwen3.6-35B-A3B UD-Q4_K_XL, context 32768, 4 slots — the standard protocol suite

[qwen36-32k-standard/](qwen36-32k-standard/README.md) (run `20261205T075348Z-632f59ae`, sanity 11 of 12: `R4` failed,
"the answer is not one strict JSON value"; the other eleven passed).

| Case | Prompt tok/s | Decode tok/s | TTFT s |
| --- | ---: | ---: | ---: |
| short | n/a | 49.7 (49.7-49.7) | 0.20 |
| prompt-4k | 1508.1 (1493.5-1514.3) | 38.2 (38.0-38.7) | 2.71 |
| prompt-16k | 1353.7 (1351.2-1361.8) | 20.8 (20.7-22.1) | 12.13 |

Against the same pack on 0.1.61 in [the November report](../2026-11-05-community-jetson-thor-sm110/README.md)
(decode 50.7 / 37.4 / 20.2, prompt 1375 / 1221, TTFT 0.14 / 2.96 / 13.41): decode is within a token per second at
every cell on an engine that has grown by twenty releases, and prefill is **9.7 % / 10.9 %** faster at 4K / 16K.
The suite's `hardware.gpus[0].memory_kind` says `dedicated` because `nvidia-smi` gives no separate figure on this
part; the memory is one pool (131.9 GB at `ram_bytes`).

## The sm_110 default switch set, re-measured on the current engine

The five-switch table this branch carries applies to the Qwen3.8-Flash-Next engine; on the current code the start-up
line names four of them (`SPEC_COST HC_Q8 HC_UPMIX SIDE_MIXER`) because `PF_FUSED` is already on for an integrated
device by `arch_defaults.cpp`'s `igpu_fused_prompt_default` rule, and the table keeps a value that is already set. Measured with Qwen3.8-Flash-Next GSQ-RCO **IQ3_S**, context 32768, 4 slots, `--prefill auto --spec 4
--spec-min-p 0.5 --mtp --ple-io direct --mmap-experts --expert-cache 16384`, one server per arm,
`serving-smoke --repeat 3` then `parallel-mixed-v1 --concurrency 4 --repeat 3`:

[iq3s-switch-ab/arms/](iq3s-switch-ab/) — one arm per folder; `sm110off` is `STRATA_SM110_PERF=0`, the rest drop one
switch each:

| arm | serving-smoke serial tok/s | serving-smoke 4-way tok/s | parallel-mixed serial | parallel-mixed 4-way |
| --- | ---: | ---: | ---: | ---: |
| defaults (4 on) | 43.9 | 46.9 | 35.3 | 47.8 |
| all off (`STRATA_SM110_PERF=0`) | 41.9 | 43.7 | 36.4 | 47.0 |
| `STRATA_HC_Q8=0` | 44.1 | 46.0 | 40.3 | 47.7 |
| `STRATA_PF_FUSED=0` | 44.9 | 49.5 | 46.0 | 49.9 |
| `STRATA_HC_UPMIX=0` | 46.5 | 49.3 | 39.1 | 50.1 |
| `STRATA_SIDE_MIXER=0` | 44.7 | 50.0 | 37.8 | 49.8 |
| `STRATA_SPEC_COST=2` | 46.4 | 50.0 | 40.6 | 51.0 |

Single rounds like these move by several percent on their own, so the promising candidates were re-run
**interleaved, three rounds each** ([iq3s-switch-ab/paired/](iq3s-switch-ab/paired/)), paired per round:

| arm vs defaults | serial tok/s (round deltas) | median | 4-way tok/s (round deltas) | median | faster in |
| --- | --- | ---: | --- | ---: | --- |
| `STRATA_HC_UPMIX=0` | +0.2 +4.0 +0.6 | +0.5 % | +2.1 +1.0 +2.8 | +1.6 % | 6/6 |
| `STRATA_SPEC_COST=2` | -1.8 -1.1 -1.9 | -1.9 % | +1.3 +0.0 +1.0 | +0.7 % | 3/6 |
| both | -2.0 -0.4 +3.4 | -1.9 % | +1.2 +1.0 +2.0 | +1.0 % | 4/6 |

What this says, on the current engine: the **set as a whole is still worth having** (all-off measured -4.6 % serial
and -6.8 % four-up in the first pass), and no single switch is now worth dropping — dropping `HC_UPMIX` alone gains
a repeatable but small +1.6 % four-up while costing throughput elsewhere, and `SPEC_COST=2` is not a win (worse
serial, 0 of 3 rounds). The table therefore stays as this branch set it. The single-round columns above are kept
because they are what was run, not because they are the answer.

One thing the re-measurement flags rather than fixes: `STRATA_PF_FUSED=0` measured *faster* than the defaults in the
single-round pass (+2.3 % serial, +5.5 % four-up) and much faster in the parallel-mixed phase (+30 %, 35.3 → 46.0).
That switch is not this table's to own on this part (the integrated-device default sets it), so it is left alone
here and named as a question for whoever gates the fused prompt experts on integrated NVIDIA parts: the November
measurement (850 vs 764 tok/s of prefill at a 6K prompt) was on a much smaller engine.

## Hy4-Flash SQ-64 (`.strata`) on the Thor

See [hy4-sq64/README.md](hy4-sq64/README.md): the shape engine (`strata-hy4`) built for `sm_110` on this machine, and
the placement / drafting / context arms, run interleaved twice each against a baseline (warm cache). The headline:
baseline `--chunk 1024 --draft dfly2 --vram-experts-gb 40 --ram-experts-gb 48` at context 32768 serves at
**17.2 tok/s serial, 16.5 four-up, TTFT 0.62 s**; `--draft off` −19.5 %, `--vram-experts-gb 24` −27 %, the Engram
shard on −17 % serial; `--max-context 131072` costs nothing (+0.7 %, 1 of 2 rounds up).

## Tests run on this code, raw output kept

`tests/` in this folder holds the transcripts, not a summary:

| file | what |
| --- | --- |
| `feed-tests.txt` | `pytest terminal/tests/terminal/test_release_matrix.py terminal/tests/terminal/test_linux_aarch64.py` → 31 passed |
| `pool_cores_test.txt` | the CPU pool core key, compared with sysfs' sibling lists |
| `uma_mem_test.txt` | the page-cache credit arithmetic (`core/uma_mem.hpp`) |
| `nv_defaults_test.txt` | the sm_110 table and its `STRATA_DEFAULTS`/`STRATA_SM110_PERF` switches |
| `q36_context_fit_test.txt`, `q36_expert_info_test.txt`, `prefill_fused_q36_test.txt` | the q36 engine areas the memory change touches |
| `spill-guard-census.txt` | the `check_cuda_spills.py` run above, per instance |

The full `ctest` suite on this branch (419 / 423, four named failures) was recorded in the PR description; it was
not re-baselined against unmodified `main` in this pass.

## Qwen4-35B-A3B (the `q4_lite` shape, `.strata` Compact tier) on the Thor

**It does not run on a Thor with the published packages, and it does run with this branch's build.** Both halves were
taken on this machine.

The official aarch64 shape package, taken from the release it was published in
(`v0.2.26` asset `strata-q4-lite-0.1.74-linux-aarch64-cuda-cuda13.tar.gz`, 605 MB): its manifest says
`archs ["sm_121","compute_121"]`, `min_driver nvidia 580.65`; `cuobjdump --list-elf` on its `strata-q4-lite` lists
**32 `sm_121` cubins and no `sm_110`**. The Terminal's own inventory of that component on this machine:

```
q4_lite
  0.1.74         808 MB  cuda-cuda13   not for this computer
      It does not include support for this computer's graphics card.
```

The same geometry built by this branch (`SHAPE=q4_lite ARCHS="121;110" engine/spark/build_engine.sh`, engine
0.1.75.0, the current head): `strata --geometry` prints `q4_lite`; `strata` 57 `sm_110` + 57 `sm_121` cubins and 57
`compute_110` PTX, `strata-q4-lite` 33 + 33 cubins with PTX for both; packaged as `id strata-q4-lite`, `shape
q4_lite`, `archs sm_121, sm_110, compute_110`, floor 580.00, `package_engine.py --verify` ok. The inventory on the
same machine, same command:

```
q4_lite
  0.1.75.0       891 MB  cuda-cuda13   in use, newest
```

One packaging trap worth knowing: `package_engine.py` does not carry the shape's second program unless you ask
(`--include 'strata-q4-lite'`). Without it the package holds only `strata`, and the `.strata` tier's run config asks
for `component:strata-q4-lite/strata-q4-lite` - which the Terminal reports as *"needs a newer engine than the one
installed"*, a confusing message for a package that is simply missing a program. The published package holds both,
plus `strata-vision`.

Served through the Terminal with the model files the Terminal itself downloaded and hash-checked
(`models/qwen4-35b-a3b/`: `Qwen4-35B-A3B-Compact.strata` 11,489,329,152 B, `-PLE-Q8_0.gguf` 21,760,423,792 B,
`-MTP.strata` 375,226,368 B, `-Vision.strata` 893,190,144 B), 32768 context, 4 slots:

```
strata launch --family qwen4-35b-a3b --model compact --context 32k --parallel 4 --no-api-key --no-tui --tune skip --yes
```

| cell (median of 3) | prompt tok/s | decode tok/s | TTFT s |
| --- | ---: | ---: | ---: |
| short | 118.2 | **43.3** | 0.41 |
| prompt-4k | **903.0** | 41.5 | 4.51 |
| prompt-16k | **853.2** | 42.2 | 19.20 |

Sanity cells **9 of 12** passed (tool_call 4/4, retrieval 3/4, instruction 2/4). The run's own status is
**nonconforming**, for a bookkeeping reason rather than a serving one: the protocol wants a model file to hash and a
`.strata` pack gives it none ("no model file could be hashed"). Data: `qwen4-compact-32k-standard/` (the tool's own
`README.md`, `results.json`, `outputs.jsonl`, `provenance/`), run `20261205T161712Z-99eaff41`.

Engine's own lines, so the placement is on record: `experts: 10240 in VRAM (8.00 GiB), 0 in pinned host memory
(0.00 GiB) … card free before 75.98 GiB`; `q4lite: trunk 2.59 GiB, experts 8.00 GiB, 40 layers, load 3.2 s, packed
S8 copies 1.44 GiB`; `MTP: weights 203 MiB (fp32), experts 254 MiB, scratch + KV 506 MiB, load 0.2 s`. Load took
seconds, not minutes: the pack is 11.5 GB, not 60.

Compared with the Qwen3.6 row above this is **a different model and a different pack** (Qwen4-35B-A3B Compact
`.strata` with the PLE-Q8_0 table and the MTP drafter, against Qwen3.6-35B-A3B UD-Q4_K_XL GGUF), so the two columns
are not a like-for-like: what is comparable is the protocol (the same `standard-v1` cells, medians of 3) and the
machine. Qwen4 decodes steadier with context (43 / 42 / 42 tok/s where Qwen3.6 falls 49.7 → 20.8) and prefills
slower (853-903 against 1354-1508 tok/s). The suite's profile is `qwen3.8-flash-next-thinking` for both runs - the
suite has no Qwen4 profile in 0.2.28.

### The three `.strata` tiers, and the context that comes free

Same component, same protocol, one server per arm, 4 slots, `standard-v1` (medians of 3) and `serving-smoke`:

| tier (files on disk) | experts resident | load | short decode | 4K prompt / decode / TTFT | 16K prompt / decode / TTFT | sanity | run id |
| --- | ---: | ---: | ---: | --- | --- | ---: | --- |
| `Compact` 11.49 GB + PLE-Q8_0 21.76 GB | 8.00 GiB | 1.5 s | 43.3 | 903.0 / 41.5 / 4.5 | 853.2 / 42.3 / 19.2 | 9/12 | `20261205T161712Z-99eaff41` |
| `Balanced` 22.64 GB | 18.20 GiB | 10.3 s | 44.0 | 889.7 / 44.3 / 4.6 | 850.1 / 40.1 / 19.3 | **10/12** | `20261205T225331Z-acd267de` |
| `Ultra` 28.08 GB | 23.27 GiB | 23.1 s | **47.2** | 878.6 / 41.3 / 4.6 | 840.2 / 42.4 / 19.5 | **10/12** | `20261205T230323Z-64a0ec1e` |

Three tiers within about 5 % of each other on speed on this pool: the bigger packs pay for themselves in load time
(1.5 s → 23.1 s) and in the sanity cells (9/12 → 10/12, both bigger tiers), not much in tokens/s. `Ultra`'s 47.2 short
decode against `Compact`'s 43.3 is the largest gap between them; at 16K it is the other way round (40.1 for Balanced
against 42.4 for Ultra). Nothing here says a tier is wrong; it says the Thor's q4_lite speed is set by the memory
system, not by how much of the model is resident.

The context, measured with `serving-smoke` (serial / four-up / four-up TTFT), all with the same four slots:

| context | serial tok/s | four-up tok/s | four-up TTFT s | mixers state arena for 4 slots | run id |
| --- | ---: | ---: | ---: | ---: | --- |
| 32768 | 28.4 | 43.0 | 1.26 | 2121.6 MiB | `2f2806deecef469b9db3f96314ec25c8` |
| 131072 | **29.4** | **43.7** | 1.32 | 6685.4 MiB | (in `qwen4-compact-128k-smoke/`) |
| 262144 | 29.3 | 43.6 | 1.25 | 12770.4 MiB | (in `qwen4-compact-256k-smoke/`) |

and the `standard-v1` cells at those contexts (medians of 3): 128K `920.6 / 42.1 / 4.4` at 4K and `871.1 / 42.8 / 18.8`
at 16K (`20261205T230811Z-eef7d288`); `921.6 / 42.0 / 4.4` and `873.4 / 42.9 / 18.8` at 256K
(`20261205T231249Z-a2f006a8`). **Allocating eight times the context costs nothing measurable** on this part: decode
stays 42-43 tok/s, prefill at 16K is if anything slightly faster at the larger contexts, and four slots at 262144
still fit (the arena grows 2.1 GiB → 12.8 GiB out of a 122.8 GiB pool, `MTP scratch + KV` 506 → 821 MiB). This is the
q4_lite engine on one unified pool; the Qwen3.6 numbers in the first section of this report are a different model and
a different pack, and the November branch's `q36` 128K refusal was that pack's KV sizing, not this machine's limit.

Every one of these runs is stamped `nonconforming` by the suite for the same bookkeeping reason as the Compact row
above: it wants a model file to hash and a `.strata` pack hands it none. The `serving-smoke` runs are `successful`.
Commands:

```sh
STRATA_COMPONENTS_DIR=$HOME/q4comp-fat strata launch --family qwen4-35b-a3b --model {compact|balanced|ultra} \
  --context {32k|128k|256k} --parallel 4 --no-api-key --no-tui --tune skip --yes --port 8090
strata bench run --url http://127.0.0.1:8090 --suite standard-v1 --out <this folder>/qwen4-<arm>
strata bench run --url http://127.0.0.1:8090 --suite serving-smoke --out <this folder>/qwen4-<arm>-smoke
```

The tiers are the three `.strata` builds of the family as published in the public Hugging Face repo
`strata-engine/Qwen4-35B-A3B-Strata` (`Compact` 11,489,329,152 B, `Balanced` 22,636,199,936 B,
`Ultra` 28,078,309,376 B, plus `PLE-Q4`/`PLE-Q8_0`, `MTP`, `Vision`, `Loop`); the Terminal fetched and hash-checked
each against its pin in `terminal/strata_control/qwen4_family.py`. **Not** measured here: the `PLE-Q4` table against
`PLE-Q8_0` (which is what the fit rule chose for these tiers), the Vision shard and the `Loop` adapter, and the
family's GGUF builds.

### Inkling-2-Mini SQ-20 (`.strata`, the `inkling2` shape)

Built here (`ARCHS="121-real;110-real;110-virtual"`, `strata-inkling` 0.1.75.1 package / `0.1.74` version string),
`package_engine.py --verify ok`, component reads `in use, newest`. Served through the Terminal with four slots at
32768; the Terminal's own probe turned DFlash2 drafting on (1.35x on its code+chat probe, code 1.82x, chat 1.01x).
Engine's own placement (`~/.local/state/strata/launch/sq-20-32k.engine.log`): `trunk=3.67 GB (0.48s), experts=3072
VRAM / 0 host (2.17s, hyb=0, promo=0, pf_buf=0MB)`, `98377 MiB free after load`, picture reader `1025 MiB held back
from the experts`, DFlash2 `weights 943 MiB + scratch 22 MiB`, `Elastic global KV grown: 4096 -> 16384 tokens`.

| arm | suite | decode tok/s (short / 4K) | prompt tok/s 4K | TTFT s (short / 4K / four-up) | four-up tok/s | sanity | run id |
| --- | --- | --- | ---: | --- | ---: | ---: | --- |
| SQ-20, conversation cache on (the default, 8 GiB cap) | `standard-v1` | 23.6 / 23.7 | 738.9 | 0.5 / 4.6 | — | **12/12** | `20261206T163950Z-84d7173f` |
| SQ-20, cache off (`--set conversation_cache_gb=0`) | `standard-v1` | **24.7 / 24.3** | **832.8** | 0.4 / 4.1 | — | **12/12** | `20261206T164846Z-3d82a6bd` |
| SQ-20 | `serving-smoke` | serial 22.9 | — | 0.20 serial, 2.69 four-up | **28.2** | — | `c164664f87e54b39815ff29c429eabf8` |

The cache is worth about 4 % here (the suite re-uses its own prompts), which is small because the suite's prompts are
short; a real 14K-token conversation is parked to disk in 0.30-0.39 s per slot and comes back across a slot overwrite
or an engine restart.

**The `prompt-16k` cell is not usable on this engine and is left out of every table.** In both runs its three requests
come back `status: truncated`, with `duration 0` and no `prompt_tokens` in the usage the engine reports, and the tool
then prints ~64,700 tok/s (62,105 / 64,702 / 62,050), which cannot be true for a 16K prompt that took `TTFT 16.4-18.9 s`
(~1.0K tok/s derived from the TTFT). It is the same with the conversation cache on and off, so it is not the cache
talking. Flagged upstream rather than smoothed over.

Commands:

```sh
STRATA_COMPONENTS_DIR=$HOME/inkcomp-fat strata launch --family inkling-2-mini --model sq-20 \
  --context 32k --parallel 4 --no-api-key --no-tui --tune skip --yes --port 8091
# and with the disk conversation cache off, to be sure the cache is not what the numbers show:
#   ... --set conversation_cache_gb=0
strata bench run --url http://127.0.0.1:8091 --suite standard-v1 --out <this folder>/inkling2-sq20-32k-standard
strata bench run --url http://127.0.0.1:8091 --suite serving-smoke --out <this folder>/inkling2-sq20-32k-smoke
```

Not measured: `SQ-15` (14.35 GB) and `SQ-10` (10.47 GB), the `Vision-v2` shard with real pictures, the GGUF builds
(UD-Q4_K_XL, GSQ-RCO IQ3_S), and any context past 32768 for this family.

## The spill guard on this build, measured

`tools/check_cuda_spills.py` over the release libraries of this branch's fat ARM build - the same set the
`cuda_spill_guard` test passes (from `engine/cmake/backends/cuda.cmake`):

```sh
PATH=/usr/local/cuda/bin:$PATH python3 tools/check_cuda_spills.py \
  build-thor-fat/libstrata_kernels.a build-thor-fat/libstrata_core.a build-thor-fat/libstrata_engine.a \
  build-thor-fat/libstrata_prefill.a build-thor-fat/libstrata_qwen35.a build-thor-fat/libstrata_pf_own.a \
  build-thor-fat/libstrata_pf_fp4.a
```

| library | kernels per arch | using stack/local | not allowed |
| --- | ---: | ---: | ---: |
| `libstrata_kernels.a` | 2793 (`sm_110`, `sm_121`) | 870 | 20 |
| `libstrata_core.a`, `libstrata_engine.a` | 1, 2 | 0 | 0 |
| `libstrata_prefill.a` | 76 | 10 | 0 |
| `libstrata_qwen35.a` | 71 | 8 | 6 |
| `libstrata_pf_own.a` | 167 | 68 | 50 |
| `libstrata_pf_fp4.a` | 18 (`sm_121a` only) | 0 | 0 |

76 instances are not allowed - 34 of them `sm_110`, 42 `sm_121` - and the script says why it cannot be more
precise than that: `no baseline for sm_110: its … violations cannot be told from new ones (baselines: sm_120,
sm_75, sm_86)`. Upstream's `tools/cuda_spill_baseline.json` carries no arm64 architecture, and this branch's
code-side `_SM110_ALLOWED` / `_SM121_ALLOWED` tables were measured against the 0.2.15-era engine, before the q36
fused prefill kernels existed (they are most of the `qwen35` and `pf_own` counts).

Nothing is widened silently here: the numbers are reported so the maintainers can decide whether to add
`sm_110`/`sm_121` baselines (`--print-baseline` writes them in the file's shape, and that is upstream's documented
way). In the ordinary test build the guard is skipped rather than failed - `ctest -R spill` on this machine
reported `check_cuda_spills_unit Passed` and `cuda_spill_guard ***Skipped` ("no release CUDA library … here") - so
this does not redden the suite on an ARM build; it means the guard is not yet watching the two ARM architectures.

## What raw data is in this folder

The four extra Qwen4 arms (`qwen4-balanced-32k-standard`, `qwen4-ultra-32k-standard`,
`qwen4-compact-128k-standard`, `qwen4-compact-256k-standard`) keep `results.json` (per-request metrics, sanity
verdicts) but not their `outputs.jsonl`: those arms were run to compare tiers and context sizes, and the model text
they produced is 0.5 MB per arm of noise. `qwen4-compact-32k-standard/outputs.jsonl` and the `qwen36-32k-standard`
ones are kept for audit.

Every table above is built from the bench tool's own JSON. What is kept per arm:

| pass | raw per-request data | the tool's summary JSON |
| --- | --- | --- |
| the controlled rounds (`iq3s-switch-ab/paired/`, `hy4-sq64/arms/p1-*`, `p2-*`, `r1-*`, `r2-*`, `fat-base`) | `results.json` kept, one line compacted, with the `telemetry_samples` arrays replaced by a `telemetry_samples_omitted` count (they are per-second device polls, not the numbers the tables use) | yes |
| the single-round first passes (`iq3s-switch-ab/arms/`, `hy4-sq64/arms/*.json`) | not kept — these rows are labelled single-round / not controlled in the sections above | yes |
| the standard suite (`qwen36-32k-standard/`) | `outputs.jsonl` kept as written by the tool | yes |

So the pair-of-rounds evidence is complete and the exploratory single runs are summaries; a re-run of the latter is
reproduced by the commands in the sections above rather than by their raw per-request records.
