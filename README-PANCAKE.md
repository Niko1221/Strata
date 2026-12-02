# pancake-strata: the positives build (Strata v0.2.23 plus measured additions)

What this tree is, what it changes against upstream Strata v0.2.23, what is measured.
Every number carries a test id (`T-nnn`, rows of [TEST_LEDGER.md](TEST_LEDGER.md)); a number without an id is not in this file.
Rows `T-1925` and above are on branch `dev` until the next ledger sync (marked "dev ledger"). Hardware of all numbers unless stated:
RX 7900 XT 20 GB (gfx1100) + Ryzen 5950X, Linux, ROCm 10.0, Qwen3.8-Flash-Next `GSQ-RCO-IQ2_XS`, "box". "Single run" = one engine start per arm.

## 1. What this is

- A performance fork of [Niko1221/Strata](https://github.com/Niko1221/Strata) **v0.2.23** (base: snapshot commit `2ef633765`, the tree of upstream tag
  `v0.2.23` = `4560d0379`; engine and terminal were identical there) for single-user agent serving on an RX 7900 XT 20 GB, Linux/ROCm.
  CUDA stays buildable (compile-checked on the PC for sm_75; no CUDA speed work on this base). Upstream's `README.md` is unchanged except its credits.
- **Everything added is opt-in (default off) unless listed here.** With no switch set the engine takes upstream's code path
 . Defaults that differ from upstream v0.2.23, derived from `git diff 2ef633765 origin/positives`:

| default that differs | what changes | source |
|---|---|---|
| expert-arena THP request | `MADV_HUGEPAGE` only when free 2 MiB blocks hold the arena + 2 GiB (was half: engine killed by systemd-oomd while loading); `STRATA_ARENA_THP=1` still forces it | `4560b0437`, `arch_defaults.hpp` |
| `--lookup-max-t` with `--draft dflash2` | clamped to the drafter's 8 rows (longer ended the request, T-1200..T-1204) | `1f6bc9575`, `lookup_default.hpp` |
| sampler, `gdn_gate`, other engine fixes | greedy rule (NaN or tiny temperature = argmax); `gdn_gate` covers every token (T-576); `iq_embed_rows` past 65535 rows; KV-stream miss list bounded; `PleReader` re-open cannot hang; `ConversationCache::put` as one transaction (upstream PR #5530); KVA early exits (upstream PR #5273) | `18577cfc8`, `9e32aaa2b`, `c2ce3a439`, `d52eba0e4`, `e19a66624`, `2a0f2081f`, `7b4457abc` |
| server | stdin writes under the write lock, gone pipe = `EngineDied`; engine log over `STRATA_LOG_ROTATE_MIB` (512 MiB) set aside before a start; `/status`, `/pancake`, `/status.json` page; Linux AMD telemetry | `c3b08ee69`, `394f50563`, `05e7f1aa3` |
| build | `strata_kernels_cpu` linked into 4 test targets plain v0.2.23 cannot link on HIP; gfx11 DPP shuffles only with `-DSTRATA_HIP_DPP_SHFL=ON` (default OFF) | `e819c067d`, `5798fc147` |

No tuned-flags profile is shipped (`terminal/data/tuned-flags.json`: empty `profiles`), so plain `strata` start-up arguments are upstream's.
Loop guard, grammar, turn log, agent counters and server CPU pinning are off unless asked for.

## 2. What is in the build

Registry: `terminal/data/settings-register.json` (31 names added against the base, rows in `docs/SETTINGS.md`). **exact** = same tokens by construction or parity test; **lossy** = changes the output. "Not measured" = no row on this base (older-base rows do not transfer and are not quoted).
"Tested": box = RX 7900 XT, host = unit test without GPU.

### Speculative verify and the decode window

| switch | what it does | default | class | enable | evidence | tested |
|---|---|---|---|---|---|---|
| `STRATA_VERIFY_ECAP=n` | each draft row of a verify window (rows 1..T-1, never row 0) may add at most n CPU experts nobody read yet; the rest are skipped (no renormalisation); not in prompt reads, enforced grammar spans, batch or pipelined windows | off | lossy | `=0` | edit +45%, longdec32k +5.9%, short +8.3% T-1927 (dev ledger); token-forcing gate PASS T-1889 (9410 tokens); task gate 36/36 in every arm T-1896 | box |
| `STRATA_VERIFY_ECAP_MIN_ROWS=N` | the cap acts only in windows of N rows or more (code default 2) | 2 (only with ECAP) | lossy | `=5` | arm of the rows above (`plus-ecap0-from5`) | box |
| `STRATA_VERIFY_DEFER_CPU=1` | CPU rows of layer l join the residual one half-layer late (expert deferral) | off | lossy | `=1` | A-B-A-B fast rows: cold edit +12.7%, warm edit +8.4%, longdec32k +10.8% T-1874; gates T-1879, T-1880; nothing on top of ECAP T-1927 | box |
| `STRATA_VERIFY_DEFER_CPU_BELOW=w` | deferred layer waits for CPU rows of routing weight >= w (default 0.1 when deferral is on) | 0.1 | lossy | with `DEFER_CPU` | T-1865, T-1874 (default form); all-late loses 9% on longdec32k (MOD_PLAN.md section 'Update 2026-12-02') | box |
| `STRATA_VERIFY_DEFER_CPU_TOP=n`, `_FOLD=n` | rank guard (top-n entries stay on time); fold light jobs into one pool pass | off | lossy | with `DEFER_CPU` | TOP=2 alone passes the gate; TOP=2+FOLD=1 gate INCONCLUSIVE, best warm edit (+15%) T-1881..T-1883 | box |
| `STRATA_COMBINE_CPU=1` | CPU rows and GPU hit rows combined in one launch, shared gate in the router | off | exact (by construction) | `=1` | not measured on v0.2.23 | none |
| `STRATA_WAIT_FUSE=1` | host-plan wait + copy in one launch | off | exact | `=1` | not measured on v0.2.23 | none |
| `STRATA_ROUTE_PUBLISH=1` | router top-10 and doorbell publish in one launch | off | exact | `=1` | not measured on v0.2.23 | none |
| `STRATA_PCIE_OFF=1` | with `--pcie-frac 0` the window graph leaves the PCIe path out | off | exact | `=1` | not measured on v0.2.23 | none |
| `STRATA_LOOKAHEAD_GPU=1` | next-layer router for the prefetch runs on the GPU in the verify window | off | exact | `=1` | not measured on v0.2.23 | none |
| `STRATA_MMVF_EXACT78=1` | exact 7/8-row BF16 multi-row GEMV instances | off | exact | `=1` | not measured on v0.2.23; inert under `STRATA_MMVF_ROWS=1` | none |
| `STRATA_RDNA_MMVQ_WAVE=3` | wave32 one-wave-per-row MMVQ for decode GEMVs the packed layouts leave | off | exact (`rdna_wave_parity`) | `=3` | not measured on v0.2.23 | box ctest |
| `STRATA_GR_DOWN_PF=2` (or 3) | staged hyper-connection down projection keeps 2/3 weight tiles in flight | off | exact (bitwise, parity ctests `gr_parity_down_pf2/3`) | `=2` | longdec64k +3..+6% in screens T-1702; no difference above noise in the final comparison T-1746 (`=3` unconfirmed) | box |
| `STRATA_DQ_FAST=1` | Q6_K / IQ4_XS prompt dequant to FP16/BF16 with 16-byte stores | off | exact (parity `dequant_wide_parity --fast`) | `=1` | no speed result | box ctest |

### CPU adaptive tier, prompt and cache

| switch | what it does | default | class | enable | evidence | tested |
|---|---|---|---|---|---|---|
| `STRATA_PROMPT_TAIL=1` (+`_W`, `_MIN`, `_MAX`, `_RANKS`) | last prompt chunk's routing joins the tier's usage; one tier round before the first window; W 16, MIN 256, RANKS 2 | off | exact (placement) | `=1`, `_W=64` | edit +4.2 +-3.6% T-1746; decode at 32K +3..+5% in lead tests T-1688, T-1691; gate PASS (all-on arm, +0.069 pt) T-1748 | box |
| `STRATA_ADAPT_KMISS=k,W` | tier admits an expert after k misses in the last W rounds (W<=8), evicts the least recently routed | off | exact (text identical) | `=2,4` with `--adapt-every 1 --adapt-swaps 32` | two runs, same sign: edit +4.1%, longdec32k +2.3% (T-1951); first screen edit +7%/-2%, longdec32k +11.7% (T-1950); both dev ledger; the adapt arguments alone: edit +14%/+9.5% (T-1962) | box |
| `STRATA_ADAPT_SWAPS_AUTO=1` | swaps per round chosen online by a hill climb on window time, [8,192] | off | exact (placement) | `=1` | screens edit/longdec32k +4..+7%, short about -2% T-1666, T-1669; no difference above noise in the final comparison T-1746 | box |
| `STRATA_ADAPT_PERSIST=1` | the serve loop's adaptive round runs on one persistent worker | off | exact | `=1` | not measured | none |
| `STRATA_IDLE_ADAPT_DRAIN=1` | lands the in-flight tier round while idle after DONE | off | exact | `=1` | host tests T-1884; no speed row | host |
| `STRATA_MSG_CKPT_TAIL=N` | prompt read also checkpoints before its last message when it has <= N tokens and the prefix >= 8192 | off | exact by design; engine check not run (T-1751, T-1750) | `=4096` | replay: -37% prompt time on reusing requests T-1747 | box |
| `STRATA_CACHE_STATS=1` | park/restore log lines add bytes and GB/s | off | exact (log only) | `=1` | works, no cost T-1734 | box |
| `STRATA_SNAPSHOT_PIN=1` | page-locks host segments of a conversation snapshot | off | exact | `=1` | forced-arm replay INERT/MUDDY T-1954 (dev ledger) | box |
| `STRATA_HIPBLASLT_DESC_CACHE=1` | keeps hipBLASLt launch descriptors per prompt-GEMM shape | off | exact | `=1` | not measured | none |
| `STRATA_Q36_REQUANT_DOWN=1` | Qwen3.6 engine only: IQ4_XS down experts to IQ4_NL (lossy, tiny), Q4_K to Q5_K at load | off | lossy | `=1` | MUDDY, unproven T-1953 (dev ledger) | box |
| `--mtp-draft-vocab` + `terminal/data/draft_vocab_en_code.bin` | code/tool-call draft vocabulary for the MTP drafter; builder `terminal/tools/vocab_corpus.py` | off (MTP only) | exact | `--mtp-draft-vocab <file>` | beats an MTP control in two runs, not the DFlash2 preset T-1720, T-1722 | box |

### Server and harness

| switch | what it does | default | class | enable | evidence | tested |
|---|---|---|---|---|---|---|
| `--grammar on` | grammar-constrained tool-call/JSON replies (engine + three API routes) | off | exact to the grammar | `--grammar on` | host tests; ECAP is not applied inside enforced spans | host |
| `STRATA_LOOP_GUARD=1` | repeat-loop guard (Project Maya port); config `reasoning_budget_grace` (0) | off | changes replies when it fires | env or `"loop_guard": true` | host tests only | host |
| `STRATA_REQ_TIMELINE=1` | one engine timeline line per request (`tools/pancake/req_timeline.py` joins server and engine) | off | log only | `=1` | T-1832, T-1884 | box |
| `STRATA_TURN_LOG` (config `turn_log`), `STRATA_AGENT_COUNTERS=1` | per-request JSONL log with agent-loop counters | off | log only | config / env | host tests | host |
| `STRATA_SERVER_CPUS=off\|auto\|list` | moves the server's threads off the engine's host cores (Linux) | off | exact | `=auto` | T-1852 host tests; no speed row | host |

**Doubtful / in tree, not measured on this base:** `COMBINE_CPU`, `WAIT_FUSE`, `ROUTE_PUBLISH`, `PCIE_OFF`, `LOOKAHEAD_GPU`, `MMVF_EXACT78`, `RDNA_MMVQ_WAVE`,
`ADAPT_PERSIST`, `HIPBLASLT_DESC_CACHE`, `DQ_FAST`, `IDLE_ADAPT_DRAIN`, `STRATA_GEN_LINE_CACHE`, the loop guard and the grammar path. They stay default off and carry no claimed gain.
Registry notes that say "default on in the fork" describe the old line; in this tree they are off (checked in code).

## 3. Recommended daily settings (Qwen3.8-Flash-Next IQ2_XS, RX 7900 XT)

Base: preset `configs/pancake/flashnext-iq2_xs-v0223-stock-hip.json` (upstream's arguments: `--spec 4 --spec-min-p 0.5 --mtp`, int8 KV, `--kv-resident 32768`,
`STRATA_HIPBLASLT_TUNING` = upstream's gfx1100 table). Measured opt-ins, set as environment variables:

| opt-in | effect (fast-regime rows, box) | class | confidence |
|---|---|---|---|
| `STRATA_VERIFY_ECAP=0 STRATA_VERIFY_ECAP_MIN_ROWS=5` | edit cold about +100%, warm +33..+41%, longdec32k +19..+22%, short +10..+13% (T-1962, T-1963 stack arms; T-1927 alone: edit +45%, longdec32k +5.9%, short +8.3%). Long decode at 64K: no loss; the single -9% of T-1963 (dev ledger, n=1) was not reproduced (T-1975..T-1977, dev ledger): the base at 64K ranges 63.3..83.1 tok/s across sessions, the stack 71.1..78.5; same-session pairs give the stack about +6% (attrib64) and about +13% mean (attrib64b, n=2 pairs), so no loss at 64K, within +3..+24% of same-session base, n=2. | lossy; token-forcing and task gates PASS (T-1889, T-1896, earlier build) | single runs, reproducible edit gain; the gates were run on the consolidated build, not yet on `positives` |
| `STRATA_PROMPT_TAIL=1 STRATA_PROMPT_TAIL_W=64` | edit +4.2 +-3.6% (T-1746) | exact | one final comparison |
| `STRATA_GR_DOWN_PF=2` | no gain above noise in the final comparison (T-1746); +3..+6% longdec64k in screens (T-1702) | exact | low |
| `STRATA_ADAPT_KMISS=2,4 --adapt-every 1 --adapt-swaps 32` | +2..+5% edit/longdec32k over two runs (T-1950, T-1951); the adapt arguments alone were edit +14%/+9.5% (T-1962, control) | exact | exact members add +2..7% at most, single runs |

Exact members add little on top of ECAP (T-1962: edit +3% cold / -6% warm, longdec32k +2.7%) and are optional. Deferral is +8..+13% alone (T-1874) and adds nothing on top of ECAP (T-1927).
Start: `run-pancake-v0223.sh` renders the stock preset (`STRATA_DATA`, `MODELS` set the paths).

## 4. Measured findings (condensed)

**Worked:** ECAP lowered gate (the one large gain); deferral alone (+8..+13%); small exact members (PROMPT_TAIL, KMISS, SWAPS_AUTO); MSG_CKPT_TAIL for multi-turn reuse.
**Did not work (tested; the code of the `STRATA_*` names below is on `dev` only, not in this tree; default off, not promoted):**

| item | verdict | rows |
|---|---|---|
| `STRATA_PLE_EARLY` | no gain: short -2.6%, long32k -0.9%; replay prompt time worse | T-1928..T-1931 (dev ledger) |
| `STRATA_DF2_RING_F16` (lossy), `STRATA_SPEC_ADAPT`, hybrid MTP prefix 1 | no gain (ring f16 longdec32k -6.2%; SPEC_ADAPT edit -1.7%; prefix edit -3%) | T-1935, T-1936, T-1932, T-1938 |
| `STRATA_PREFILL_RESTORE=2` (restore-2) | MIXED (short +3.2%, long64k -3.9%), dropped | T-1939 |
| `STRATA_KTUNE_TOPK` / `_SCORES` | below the 3% lossy bar / no gain | T-1940, T-1947 |
| CPU kernel variants (iq2xs-sctab, iq2xs-gupair, silu-vexp) | flat inside noise | T-1948, T-1949 |
| `STRATA_CPU_REDUCE_MISS` (X16) | flat on HIP (earlier hung its host test) | T-1952, T-1744 |
| bandit (`STRATA_BANDIT`) | only a case-dependent gain >= +3% would justify it; screen queued, no result | T-1964 |
| MTP drafter on this setup (m974) and dual drafter on the plain base | MTP alone -13% warm edit, no long-decode gain; dual-learn = base (longdec64k +1.6%); dual size prior MUDDY; the dualwc replay is pending | T-1961 (dev ledger); earlier MTP +4..+8% long decode, -8% warm edit T-1878 |
| `strata-poly` | left out (CUDA-only, not built for gfx1100) | T-376, T-786, T-787, T-794, T-867 |
| llama.cpp MMQ kernels | left out (upstream removed MMQ in v0.2.16, `3e26b4e15`) | decision of 2026-12-02, T-1942 |

**Measurement rules (AGENTS.md):** paired A/B, never one run; judge **fast-regime rows only** (cold 32K prefill >= 1780 tok/s); harness verdict lines are untrusted when a base start was slow; text identity cannot judge exactness on this model (two starts of one build differ in 13..16 of 29 replies, T-1750), so exactness rests on parity ctests and the token-forcing / task gates; base drift up to 15% between sessions; every lossy arm needs a passing gate.

## 4b Compared with stock Strata v0.2.23

Source: bench specs 1010 / 1011, stages cmp1 and cmp2, box 2026-12-02 (raw in `bench/results/2026-12-02-box` after the dev-verify merge). The ledger rows for cmp1 / cmp2 do not exist yet (ledger row pending). The raw stdout of cmp1 / cmp2 is NOT in the repo (box only); the numbers below are copied from the box run.

Setup: stock = the v0.2.23 tree (tree hash `4fb29329`, `build-stock`, binary sha256 `414d633c...`; the stock binary prints `strata 0.1.70`, the upstream version string, not updated at the tag); pancake = the `positives` build. Same box (RX 7900 XT, Ryzen 9 5950X, PCIe 4.0), same preset, decode tok/s, fast-regime starts only (cold prefill about 990 tok/s on this short workload; slow-disk starts were retried by the harness), 1 run per arm plus a late repeat. Cases: short (2 turns), edit (cold / warm), long3k. Cells are cold / warm where two numbers are given.

**Table A, cmp1** (pancake with the lowered ECAP gate, PROMPT_TAIL etc.; lossy):

| arm | short | edit | long3k decode |
|---|---|---|---|
| stock | 90.9 / 97.5 | 72.6 / 122.7 | 47.5 |
| pancake | 104.8 / 106.0 | 141.2 / 163.4 | 62.3 |
| pancake-late | 110.0 / 103.3 | 138.3 / 166.3 | 55.9 |
| stock-late, start 1 | 96.4 / 99.4 | 67.1 / 110.0 | 45.5 (slow) |
| stock-late, start 2 | 80.2 / 99.1 | 72.3 / 82.3 | 46.7 |
| stock-late, start 3 | 96.5 / 99.2 | 73.7 / 121.0 | 46.6 |

Prefill 993 (stock) vs 994 (pancake) tok/s: unchanged.

**Table B, cmp2** (pancake exact members only, ECAP off):

| arm | short | edit | long3k decode |
|---|---|---|---|
| stock | 95.8 / 82.6 | 69.8 / 110.3 | 49.9 |
| stock-late (outlier start) | 60.9 / 96.5 | 62.4 / 117.5 | 52.8 |
| pancake-exact | 98.9 / 95.7 | 75.5 / 124.7 | 47.4 |
| pancake-exact-late | 97.9 / 99.8 | 77.6 / 127.2 | 48.5 |

Prefill 993 (stock) vs 992 (pancake-exact) tok/s.

Reading: with ECAP, edit +33..+95% and short +6..+21%; exact only, edit about +6..+24% and short about +3..+20%; long3k decode flat (-5%..-0%, within noise); prefill unchanged. Stock warm edit swings 82..123 between starts (the least settled number), and one stock-late start is an outlier. Single runs, not repeated paired sessions.

## 5. Validation status of this build

- Box (RX 7900 XT, ROCm 10.0): HIP gfx1100 build rc=0 and `ctest` 402 of 404 on `origin/positives` (`b22caf3a4`; dev ledger T-1973);
  the two failures are known: `native_grouped_parity` (T-1185) and `ple_parity` (environment). The earlier tree `30d3de431` gave 399 of 403 with four failures that also fail on plain v0.2.23 (T-1945, dev ledger).
- Never run on a GPU on this base: the "Doubtful" switches above; loop guard and grammar beyond host tests; the `positives` build against stock v0.2.23 (cmp1/cmp2 pending); the ECAP gates on `positives` itself (they ran on the consolidated build `1d6c0aeec`).

## 6. Build, run, test

```sh
cmake -S . -B build-hip -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF -DCMAKE_HIP_ARCHITECTURES=gfx1100
cmake --build build-hip --target strata -j2                       # add -DSTRATA_BUILD_TESTS=ON for the tests
cmake --build build-hip --target strata_tests
ctest --test-dir build-hip -L cpu --output-on-failure             # also -L gpu (card alone), -L model (fixtures)
ctest --test-dir build-hip --output-on-failure --timeout 60 -E '^(ple_parity|platform_memory_test)$'   # documented full suite
python -m pytest -q tools/pancake/test_<name>.py                  # python tests (also serve/test_<name>.py, tests/terminal)
```

CUDA: `-DSTRATA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86-real` (never HIP and CUDA in one build). Documents: [MOD_PLAN.md](MOD_PLAN.md) (status, decisions, queue),
[TEST_LEDGER.md](TEST_LEDGER.md) (every test, `T-nnn`), [LEADS.md](LEADS.md) (unported ideas), [docs/SETTINGS.md](docs/SETTINGS.md) (switch list), [AGENTS.md](AGENTS.md) (rules).

## 7. Branches

| branch | content |
|---|---|
| `main` = `positives` | the validated build described here: v0.2.23 plus the positives, every addition default off |
| `dev` | `positives` plus everything coded, untested or negative (dual drafter launcher, context-length gates, PLE_EARLY, SPEC_ADAPT, KTUNE, CPU kernels, ...), default off; a switch moves to `positives` only after a positive box verdict |
| `archive/*` (tags) | every retired branch as it was; `updated-strata` (v0.2.16 line), `NetworkPancake` and `port/v0223` are kept |

## 8. Credits

Licence: MIT, like upstream (`LICENSE`). Credits cover code or ideas in this build or measured here; author numbers per lead are in LEADS.md.

**Outside sources (this build)**

| who | what | licence / form |
|---|---|---|
| **Niko1221** and the Strata contributors | engine, terminal, app (base v0.2.23); upstream files credit their own contributors (e.g. `amd_community.hpp`: Keoian #4855, elightcap #3343, schmittcn #3924, Vop3p #3073) | MIT |
| llama.cpp / ggml | fetched at build as upstream pins it | MIT |
| **nicejunjie** (Junjie Li, Strata-rdna3) | design of `COMBINE_CPU` (`2745ea818`), `WAIT_FUSE` (`297243a5e`), `ROUTE_PUBLISH` (`50ec2ade3`), `PCIE_OFF` (`89da64b93`), `RDNA_MMVQ_WAVE`; re-applied by hand | MIT as a fork of MIT Strata; the fork's licence file not re-checked |
| **jmnargi** (Strata-V100; PR 3545) | expert cap behind `STRATA_VERIFY_ECAP` (`24894e676b`, `7c5041c358`, `376355453f`) | MIT; per-draft-row CPU-missed form and lowered gate are ours |
| **lask3802** (PR #2689), KTransformers; **sangharshadhyeta** (HotRod, `fd41f7174`) | ideas of `DEFER_CPU`; `PROMPT_TAIL` | ideas, written fresh |
| **Xananthium** (Strata-Concurrent, `f86b18302c`; via **havok2-htwo** `88f62d4cf5`) | `STRATA_MSG_CKPT_TAIL`; `STRATA_GR_DOWN_PF` | MIT |
| **liedwardtw** (`74fd8f4b00`, `8d05f651cc`); **ILG2021** (`3f2818332f`); **KhaledElzarw** (`b81206d6b9`) | ideas of `CACHE_STATS`, `SNAPSHOT_PIN`; `Q36_REQUANT_DOWN`; the draft vocabulary and builder | MIT (liedwardtw: no code copied) |
| **android-imdad** (`caa9b00115`) | `STRATA_DQ_FAST` dequant stores | licence not recorded in this tree |
| **Project Maya** (mw00, Peasant Smith and contributors; PR #613) | loop guard, thinking-budget grace (`notices/PROJECT-MAYA-MIT.txt`) | MIT |
| **jesdga95** (basalt, `edd09ff3f`, `011e13d72`) | grammar path of `serve/grammar.py`, `PleReader` re-open fix | MIT |
| **kllmagn** (`e3056ec81b`), **aktalascloud** (PR #5530, `d2fb1b9e4c`), upstream PR #5273 | KV-stream miss bound, `ConversationCache::put` transaction, KVA early-exit fix | as submitted to MIT Strata |
| **bramvanoploo** (strata-performance-setup) | the list of host settings read for `host_tune.sh` | MIT; no code copied |
| **miskahm** (upstream `7984688e3`) | the gfx1100 hipBLASLt table the preset uses | upstream |
| jdominick05/caminus | ideas read only, nothing copied or built | AGPL-3.0-or-later |

Left out: FastStrata / strata-poly, llama.cpp MMQ (section 4). Credits for code only on `dev` (HotRod, tka3220, QuinnData, TwoAnts, hipfire/warpfront Apache-2.0 and others) are in LEADS.md Part X.

**Original to this fork (pancake-strata, rocktboy1982; some commits under the owner's local identity `iancu`; Claude as co-author, trailer `Co-Authored-By: Claude`)**

- ECAP per-draft-row adaptation (CPU-missed experts only), the lowered gate and its method: token-forcing quality gate then task gate (`quality_gate.py` `c7c44f2d0` 2026-11-09, `task_gate.py` `ae3bafde4` 2026-11-10; rule in `verify_ecap.hpp`).
- Measurement harness and rules: `abtest.py` (`f21cc86a1` 2026-11-09), `spec_lint.py`, `replay_turns.py` (`cbc2b91f6`), fast-regime judging, shared engine start (`917cceb01`), `flag_diag` (`04f599bc5`), `host_tune.sh`, `pcie_link.py` (`6e94f536a`), `os_tune.sh` (`9ff4bdc4c`), `proof_check.py`.
- Adaptive tier: `ADAPT_SWAPS_AUTO`, `ADAPT_KMISS` (`73140ea3d` 2026-12-02), `PROMPT_TAIL` (`78651d16f` 2026-12-01), `ADAPT_PERSIST`, `IDLE_ADAPT_DRAIN`, `REQ_TIMELINE`.
- On `dev`, not in this build: dual drafter launcher and route rule, context-length gates (`ctx_gate.hpp`, `c048fb7a9`).
- Settings register and docs tooling, the three-document system and `plan.html`, test fixes (`b22caf3a4`), consolidation tooling (`positives_check.py` `c6b40fc3c`, `dev_merge.py` `4964b9f22`, `branch_cleanup.py` `30d3de431`, `drafter_probe.py`), status page (`00c464544`), tuned-flags loader (`bb2af853c`), per-turn log.

**Model and pack sources used for the tests:** ISTA-DASLab Qwen3.8-Flash-Next GSQ-RCO IQ2_XS GGUF packs (the provider upstream's README recommends first), with upstream's MTP drafter weights.
