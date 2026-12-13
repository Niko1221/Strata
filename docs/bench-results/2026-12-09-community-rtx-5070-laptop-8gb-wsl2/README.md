# [Benchmark] RTX 5070 Laptop 8 GB (sm_120, WSL2): Qwen4-35B-A3B UD-IQ4_XS at 32K–512K, 136 tok/s decode at 32K

> Reported by @StarryFirefly-Armillary. These are direct single-request timings from my own server
> config, not a `strata bench run` standard suite. Engine unmodified; every number below was measured
> on the machine described here.
>
> **Revised 2026-12-11.** The first version of this report measured a partial-resident pool (explicit
> `--resident-budget-gib` + `--kv-resident` + a fixed `--expert-cache`). That combination silently
> turns `--kv-grow` off, and it is not the configuration I run now. The tables below are the
> full-resident arena (`--expert-cache auto`, `--kv-grow`, no residency flags), plus a same-hour A/B
> between the two so the change is visible instead of implied. Two parameter conclusions from the
> first version did not survive re-testing and are marked as such.

### What did you measure

One 8 GB laptop card running the full 30.6 GiB `UD-IQ4_XS` of Qwen4-35B-A3B at five context tiers,
plus three A/Bs that may be useful to other users: engine 0.1.76 against 0.1.77, where the CPU expert
pool should sit on a hybrid CPU, and the full-resident arena against the partial pool it replaced.

Two prompt shapes, because they answer different questions and disagree about the 32K tier:

- **short**: five different 7.5K-token prompts, one per topic, 200 tokens out. This is what a chat
  turn looks like.
- **near-full**: one document with five needles, sized to about 72% of the tier, 120 tokens out.
  This is what "read this and answer" looks like.

Decode, one run per arm unless the table says otherwise:

| Context configured | short prompt (7.5K) | near-full prompt | near-full prompt tokens |
| ---: | ---: | ---: | ---: |
| 32,768 | **136** | 102 | 25,709 |
| 65,536 | 130 | 81–115 | 51,434 |
| 131,072 | 130 | 70–77 | 102,884 |
| 262,144 | 120 | 87.1 | 187,059 |
| 524,288 | 105 | **90.4** | 228,534 |

Quality check: 10 needles (5 codes, 5 six-digit numbers) recalled 10/10 at 32K and at 262K; every
near-full run returned 5/5 on the short 5-needle check.

Three observations worth a maintainer's time:

1. **Under WSL2 the engine reports this CPU as "not a hybrid one"**, although it is 8 P-cores plus
   16 E-cores. `--pool-affinity measure` (and `auto`, `p-cores`) therefore stay inert, the default
   22 workers land on logical CPUs 1–22, and a manual E-core list (`STRATA_POOL_CORES=8-23`) is
   **17% faster at 32K** than the default on this box.
2. **The full-resident arena is not a free win at every tier.** At 128K it beats the partial pool on
   both axes (+34% decode, +78% prefill, −45% TTFT). At 32K near-full it trades: prefill 2.5x faster
   and TTFT 2.6x shorter, but decode 12% lower, because the elastic K/V borrows 75 expert slots from
   a cache that has no unclaimed VRAM left to grow into.
3. **Draft/spec and KV-type choices do not reproduce at this card's noise level.** Three independent
   `--spec 4/6/8` measurements returned three different orderings; two `int8` vs `k8v4` rounds at
   128K returned opposite results. I keep 6 and `k8v4` because they are the default and the cheaper
   resource trade, not because they measured faster.

---

# Community benchmark on NVIDIA GeForce RTX 5070 Laptop

## Hardware and software

- GPU: NVIDIA GeForce RTX 5070 Laptop, 8,151 MiB VRAM, compute capability 12.0 (sm_120);
  PCIe 5.0 x8, host-to-device 26.4 GB/s (26–29 across runs; the engine adapts its share).
  The card also drives the internal display (WDDM).
- CPU: Intel Core Ultra 9 275HX, 8 P-cores + 16 E-cores, no SMT, 24 logical processors.
  AVX2 only (no AVX-512). The CPU also encodes pictures.
- RAM: 31.4 GiB installed; WSL2 VM capped at 26 GiB (`.wslconfig memory=26GB`), 8 GiB swap inside.
- Storage: NVMe; model and engine live on ext4 inside the WSL2 VM.
- OS: Windows 11 + WSL2, Ubuntu 24.04, kernel as shipped by WSL2.
- Driver 621.24, CUDA 13.0 (engine package is the CUDA 13 build).
- Strata: App `0.2.29` release assets, engine `strata-q4-lite` **0.1.77**
  (`strata-q4-lite-0.1.77-linux-x86_64-cuda-cuda13.tar.gz`, sha256 `d1581250…c7c41`), unmodified.
  The 0.1.76 package from App `0.2.28` was kept for the engine A/B.
- Server: the terminal server (`terminal/serve/server.py`) started with a config JSON, one slot,
  one request at a time. Nothing else of mine was running; Windows-side background load was not
  recorded.

## Model and configuration

- Model: `unsloth/Qwen4-35B-A3B-GGUF`, `UD-IQ4_XS`, 30.6 GiB in two shards, converted once into a
  native-expert pack (`pack-iq4-xs-40`, 40 layers) plus its dense trunk GGUF.
- Drafter: DFlash2 selector pack `dflash2-selector-q4.pack` (RadixArk), `--mtp-draft-vocab` from the
  engine package, `--draft-conf 0.55`, `--suffix-draft 3`, `--lookup-max-t 8`.
- Pictures: `--vision` with `mmproj-BF16.gguf` loaded, but no image was sent in these tests.
- The arena is fully resident in RAM (16.25 GiB) and read once at start; the per-tier difference is
  only what the elastic K/V holds and what is left for experts:

| Tier | `--max-context` | `--kv` | `--kv-grow` | `--expert-cache` | `--spec` | `--conversation-cache-mib` | slots | free VRAM after load |
| --- | ---: | --- | --- | --- | ---: | ---: | ---: | ---: |
| 32K | 32,768 | k8v4 | on | auto | 6 | 2048 | 1613 | 781 MiB |
| 64K | 65,536 | k8v4 | on | auto | 6 | 1024 | 1584 | 781 MiB |
| 128K | 131,072 | k8v4 | on | auto | 6 | 1024 | 1523 | 781 MiB |
| 262K | 262,144 | k8v4 | on | auto | 6 | 1024 | 1403 | 781 MiB |
| 512K | 524,288 | k8v4 | on | auto | 4 | 1024 | 1162 | 781 MiB |

`STRATA_POOL_CORES=8-23` is set on the four tiers below 512K; at 512K I measured no difference on
0.1.76 and did not re-test it on 0.1.77.

- Common arguments: `--prefill 2048`, `--vram-reserve-mib 512`, `--ram-keep-gib 2`,
  `--prompt-cache-tail`, `--adapt-every 12 --adapt-swaps 64 --adapt-decay 0.90`, `--vision`,
  and the 32K tier additionally `--lookup-chain 4`.
- Environment: `STRATA_POOL_CORES=8-23`, `STRATA_PREFILL_LM_TOKENS=6144`,
  `STRATA_PREFILL_LAYER_MAJOR=1`, `STRATA_PREFILL_LM_R=vram`, `STRATA_PREFILL_LM_MARGIN_MIB=112`,
  `STRATA_PF_FUSED=0`, `STRATA_DF2_HEAD=native`, `STRATA_POOL_STATIC=0`, `STRATA_L3_PF=0`,
  `STRATA_PREFILL_CPU_SHARE_NT=32`.
  `STRATA_POOL_STATIC=0` + `STRATA_L3_PF=0` was worth 31% of decode on this CPU in an earlier A/B
  (66.0/77.1 -> 86.4/102.6 tok/s at 26K); open #7154 describes the same cost. Those two are most of
  why this machine reaches three digits at 32K.
  `STRATA_PREFILL_LM_TOKENS=6144` is three times `--prefill 2048` on purpose; 16384 overshoots the
  chunk search and lands the layer-major prefill below the target.

## Method

- One server per configuration, model load not timed, then the prompts above. The near-full prompt is
  sent once per configuration per round; the short arm sends its five topics in one session.
- Decode and prompt rates are the engine's own `timings.predicted_per_second` /
  `prompt_per_second`; TTFT is the engine's `prompt_ms`.
- Every A/B alternates the arms round by round (A,B then B,A) and reports both rounds rather than a
  median of two — on this box the two rounds often differ more than the arms do.
- **This machine drifts.** Single runs swing ±10–25%, and a long series of arms degrades: the same
  32K configuration measured 122.3 tok/s on the first short-prompt arm of a session and 88.4 on the
  fourth, forty minutes later, with prefill unchanged. Cross-day drift is larger: 32K near-full was
  101.7 tok/s on 2026-12-10 and 68 on 2026-12-11, same config, same prompt size. Absolute numbers in
  this report are therefore only comparable within one session; the A/B tables below were run in
  alternating order inside one session, and I say so where a number spans days.
- The 262K tier occasionally lands in a low mode (decode near 60, and prefill drops 5–8% in the same
  run). Those runs are marked, not discarded: the whole machine is slower in them, so it is not a
  configuration effect.

## Results

### The five tiers, near-full prompt

| Tier | Prompt tokens | Prefill tok/s | TTFT | Decode tok/s | Rounds | Recall |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 32K | 25,709 | 2,304 | 11.2 s | 101.7 | 1 | 5/5 |
| 64K | 51,434 | 2,406–2,442 | 21.1–21.4 s | 81–115 | 2 | 5/5 |
| 128K | 102,884 | 2,410–2,416 | 42.6–42.7 s | 70–77 | 2 | 5/5 |
| 262K | 187,059 | 2,295 | 81.5 s | 87.1 | 1 | 5/5 |
| 512K | 228,534 | 1,971 | 116.0 s | 90.4 | 1 | 5/5 |

Every tier now holds the whole arena in RAM; there are no file reads during decode on any of the five.
The same five tiers on 0.1.79 with `STRATA_QSA_K8V4_TC=1` prefill at 2,242 / 2,363 / 2,381 / 2,268 /
1,983 tok/s - level with the column above (−3% to +0.6%), which is why that column is still quoted from
0.1.77. Decode was not re-measured for this table: the session that produced it had degraded to half
speed by the fifth arm, so those numbers would only be measuring the drift.
512K is the only tier whose K/V grows past its starting 16384 cells here (to 229,376 cells, 1.76 GiB),
which borrows 616 slots and leaves 546 for experts — that is why its prefill is the slowest of the
five while its decode is not.

### The 32K tier: short prompt against near-full

| Prompt | Tokens | Decode tok/s |
| --- | ---: | ---: |
| short (five topics), 200-token answer | 7,561 | 136 |
| short, 600-token answer | 7,561 | 109.5 |
| near-full, 120-token answer | 25,709 | 102 |

The drop is not a length effect in the model; it is the expert cache. A 7.5K prompt never leaves the
elastic K/V's 16384 starting cells, so all 1613 slots stay with experts. At 25.7K the K/V asks for
75 slots, and with `--expert-cache auto` there is no unclaimed VRAM left to grow into.

### Full-resident arena against the partial pool, same hour

Both arms on the same day, alternating, near-full prompt. The partial arm is the first version of this
report: explicit `--resident-budget-gib`, `--kv-resident 20480`, fixed `--expert-cache`
(1600 at 32K, 1000 at 128K with `--kv int8`), no `--kv-grow`.

| Tier | Arm | Prefill tok/s | TTFT | Decode tok/s | Decode hit rate |
| --- | --- | ---: | ---: | ---: | ---: |
| 32K | partial pool | 724 / 858 | 33–39 s | **76.9 / 77.1** | 35% |
| 32K | full arena | **2,030 / 2,153** | **12–13 s** | 67.7 / 68.3 | 76% |
| 128K | partial pool | 1,217 / 1,245 | 83–85 s | 33.5 / 36.6 | 28% |
| 128K | full arena | **2,180 / 2,244** | **46–47 s** | **44.9 / 49.2** | 75% |

- At **128K** the full arena wins both axes by a wide margin: decode +34%, prefill +78%, TTFT −45%.
  The partial pool is reading experts from the file at decode time, which is what the 28% hit rate
  means.
- At **32K** it is a trade, and decode goes the other way: −12% decode for 2.5x prefill and 2.6x
  shorter TTFT. The same-hour comparison is the only reason I trust this — on a different day the
  same two arms differ by more than the effect.
- The 32K decode loss is the K/V borrowing slots. The full arm logs
  `gave 75 slots for it, 75 hotter experts moved`, and the hit rate rises from 35% to 76%, yet decode
  falls. My reading is that the borrowed slots come from the layers the 32K prompt actually touches,
  so a hit is cheaper but the misses are further away; I have not separated that from plain slot
  pressure. If you run long 32K prompts rather than chat, this is the trade to know about.

### Engine 0.1.76 vs 0.1.77, same settings

Both builds list the same 1,081 `STRATA_*` names, so this A/B is about the engine, not new switches.
Alternating rounds, 2–3 per tier, measured on the partial-pool configuration of the first version:

| Tier | 0.1.76 | 0.1.77 | Change |
| --- | ---: | ---: | ---: |
| 32K | 85.0 | **91.7** | +8% |
| 64K | 83.6 | **96.5** | +15% |
| 128K | 85.8 | **93.0** | +8% |
| 262K | 83.4 | 82.3 | even |
| 512K | 53.1 | **59.3** | +12% |

The medians of 0.1.77 also spread much less: 32K went from 82.1–91.6 to 90.2–92.1, and 512K from
33.0–73.1 to 56.3–62.3. That is the part users feel.

### Engine 0.1.79: the default route is unchanged, `STRATA_QSA_K8V4_TC` is worth 6-8% prefill

App 0.2.30 brings q4-lite 0.1.79. Every `STRATA_*` name this configuration depends on survives (18
checked by byte count in the binary, counts identical), and the default route measures the same: short
arms 107.0 / 109.1 against 91.8 / 91.8 the round before, near-full 50.6 / 62.9 against 68.8 / 67.7,
prefill 2,125 / 2,124 against 2,128 / 2,132. The release notes claim ±1% on the default path, and
that is what this box sees inside its own noise.

The one addition worth keeping is `STRATA_QSA_K8V4_TC=1`, which routes the k8v4 prompt attention
through `mma.m16n8k32` INT8 tensor cores. Near-full prefill, alternating arms in one session:

| Tier | default | with TC | TTFT |
| --- | --- | --- | --- |
| 32K | 2,055 / 2,077 / 2,124 / 2,125 / 2,128 / 2,132 | **2,210 / 2,235 / 2,273 / 2,284 / 2,294 / 2,302** | 12.4–12.5 s → **11.5–11.6 s** |
| 128K | 2,178 / 2,214 | **2,309 / 2,379** | 47.2 / 46.5 s → **44.6 / 43.2 s** |

Eight default samples and eight TC samples with no overlap: +6.4–8% at 32K, +6.6% at 128K. Decode is
untouched — TC only changes the prompt-attention kernel. Ten needles x four arms (two each) return the
same content md5 `ddfddfb3db07`, 292 characters, 10/10.

Two limits worth stating. 512K was measured with TC only, with no same-day default arm, and came out
level with its own 0.1.77 history (1,983 against 1,971 tok/s prefill); that tier is dominated by K/V
growth and PCIe moves, so no gain is claimed there. And the engine ships
`STRATA_QSA_K8V4_TC_EXACT=1` to force the exact path back, which means TC is not bit-exact by
construction: the identical md5 is greedy output on this prompt set, not a proof.

### PLE table I/O: `--ple-io mmap` against `direct`

The PLE table is 11 GB (`UD-IQ4_XS-00002-of-00002.gguf`). `--ple-io direct` is the engine default:
unbuffered SSD reads, and the table never enters RAM or the file cache. `mmap` is documented in
SETTINGS.md as the "A/B arm"; this is that A/B. 32K, five 7.5K prompts, alternating:

| Arm | Decode tok/s | Median | Prefill tok/s |
| --- | --- | ---: | ---: |
| `--ple-io mmap` | 105.2 / **126.3** | **121.0** | 2,157 |
| `--ple-io direct` | 101.7 / 105.4 | 104.7 | 2,154 |

Prefill is identical to the last digit while decode is 12% lower on the default path, and both
position-matched pairs agree (105.2 against 101.7, 126.3 against 105.4). The lookup itself is the
reason: PLE is read once per token per layer, so `direct` puts an SSD round trip on the token path
where `mmap` reads the page cache. The price of `mmap` is memory - 11 GB of page cache that has to be
budgeted for, which is most of why this machine needs 26 GB in WSL2 and not 22.

### Where the CPU pool sits (`--pool-cores` / `STRATA_POOL_CORES`), 32K, 3 rounds

The start line reports 22 workers on logical processors 1–22 and the host on 0 — 7 workers on P-cores
and 15 on E-cores here, so every token's CPU share waits for the slowest E-core worker while the host
thread, the CUDA driver threads and the staging threads share CPU 0.

| Layout | Workers | Decode tok/s | vs default |
| --- | ---: | ---: | ---: |
| default (`all`) | 22 (1–22) | 93.7 | — |
| `STRATA_POOL_CORES=8-23` (E-cores only) | 16 | **109.7** | **+17%** |
| `STRATA_POOL_CORES=1-7` (P-cores only) | 7 | 86.1 | −8% |
| `--pool-affinity measure` | 22 (1–22) | 93.3 | ±0% |

At 262K the same comparison, 4 rounds, is *default* 82.1 (runs 72.1 / 79.3 / 84.8 / 94.1) against
*E-cores* 93.1 (91.9 / 92.8 / 93.4 / 93.6): +13.5%, and the spread collapses at the same time. That
tier is the noisy one on this machine, and pinning the pool removed most of the noise.

`--pool-affinity measure` is inert here because of the WSL2 detection below: the log says
`--pool-affinity measure: this CPU is not a hybrid one; the layout stays all`, so it measures nothing
and cannot reach the E-core layout, which is the fastest of the four.

Prefill is not hurt by the E-core pool in these runs (1,928 vs 1,897 tok/s at 32K).

### `--spec` on 0.1.77: three measurements, three orderings

| Measurement | 4 | 6 | 8 |
| --- | ---: | ---: | ---: |
| 2026-12-09, 32K, 3 rounds | 91.5 | **99.3 (best)** | 88.4 |
| 2026-12-10, near-full 32K, round 1 | — | **124.0 (best)** | — |
| 2026-12-10, near-full 32K, round 2 | — | — | **130.0 (best)** |
| 2026-12-11, near-full 32K, one run each | 56.7 | 56.7 | **63.0** |
| 2026-12-13, near-full 32K, 0.1.79 + TC, first pass | **134.2** | 126.3 | 82.5 |
| 2026-12-13, same configuration, second pass | 54.1 | 83.8 | 78.1 |

The first version of this report said "6 beats 4, both had been tuned on 0.1.76 and flipped". I no
longer stand behind that: on this card the three values sit inside the noise band and the ordering
flips between rounds. 6 is kept because it equals the drafter's `--draft-cap` default for "other
Blackwell", not because it is faster here. 512K keeps 4 from four pairs each way measured on the
partial pool (59.5 against 39.4); that tier has not been re-measured under the full arena.

The last two rows are the point of the table: 4 took the highest number of the entire series (134.2)
and the lowest (54.1) in the same session, two arms apart, with nothing changed but the arm order. On
this card these three values do not separate, and re-measuring here will not make them.

### KV type on 0.1.77

| Tier | int8 | k8v4 | q4_0 | Note |
| --- | ---: | ---: | ---: | --- |
| 32K, 3 rounds, partial pool | 88.4 | **103.7** | 103.3 | 10/10 needles for all three |
| 128K, 3 rounds, partial pool | **95.3** | 90.4 | — | contradicts the next row |
| 262K, 2 rounds, partial pool | 60.6 | **92.6** | 91.6 | 10/10 with k8v4 |
| 128K, 2 rounds, full arena | 127.4 / 122.4 | 131.9 / 111.2 | — | two rounds, opposite directions |
| 128K, 2 rounds, 0.1.79 + TC | 57.4 / 52.1 | **88.0 / 81.8** | — | prefill 2,479 / 2,487 against 2,399 / 2,401 |

`k8v4` keeps 8-bit keys. The first version claimed 128K was "the one tier where int8 still wins"; the
re-test under the full arena returned 127.4/122.4 for int8 against 131.9/111.2 for k8v4 — the two
rounds disagree with each other, and the earlier 95.3 came from a configuration that no longer exists.
Under 0.1.79 with `STRATA_QSA_K8V4_TC=1` the two types separate for the first time: k8v4 leads decode
by about 50% and gives back 3.5% of prefill. TC only touches the k8v4 kernel, which is the most
plausible reason the earlier round could not decide.
I keep `k8v4` on all five tiers for a reason that is not speed: it is 1.00 GiB of K/V at 128K against
1.29 GiB for int8, which is 23 more expert slots (1499 → 1523) for the same needles.

## What I could not explain

- **The engine does not see the P/E split under WSL2.** `/sys/devices/system/cpu/cpu*/cpu_capacity`
  reads 1024 for all 24 processors and `/sys/devices/cpu_core`, `/sys/devices/cpu_atom` do not exist,
  so there is nothing to detect. The start line prints `CPU pool: 22 workers by default (24 physical
  cores, 24 logical processors; bounded by physical cores, one kept free)` instead of the hybrid
  worker count the docs describe for "more efficiency than performance cores". Everything that keys
  off hybrid detection (`--pool-affinity auto|p-cores|measure`, `--host-core last`) is therefore
  unavailable to anyone who runs Strata inside WSL2, which is how this machine is set up (Windows 11 +
  Ubuntu 24.04). The Windows-native counterpart in #8289 reports a 15-worker pool on a 5070 Laptop,
  which is the hybrid count; inside WSL2 the same class of CPU gets 22.
- **Why the E-core pool wins here at all.** My reading is that freeing CPUs 0–7 buys more on the GPU
  submission side than the pool loses by running on 16 slow workers; the E-core pool also pre-fills
  at the same speed, which does not fit a "fewer, slower workers" story alone. I have not separated
  the two effects.
- **The 32K near-full decode loss under the full arena.** Prefill triples and the hit rate doubles,
  yet decode is 12% lower than the partial pool in the same hour. Slot borrowing explains the
  mechanism (75 slots) but not the size: 75 of 1613 slots costing 12% does not add up on hit rate
  alone, so where those 75 slots come from seems to matter more than how many.
- **The drift itself.** Same config, same prompt size: 101.7 tok/s on one day, 68 the next; within
  one session, arms degrade by 25% over forty minutes with prefill unchanged. Swapping the arms does
  not remove it, because the drift is monotonic in time. I could not tie it to temperature (the card
  sits at 51 °C idle after these runs) or to any log line.
- 262K is bimodal on this machine: the same configuration has produced 89.6 and 61.0 in one session,
  with prefill moving in the same direction. It looks like the host (Windows + WSL2 memory pressure)
  rather than the engine, but I did not prove that.

## Notes for maintainers

- On this box the E-core-only layout beats both the default and `--pool-affinity p-cores`, and the
  only way to reach it is an explicit `--pool-cores` list. If `measure` gained an E-core arm (or a
  "fewest workers" arm) it would find the 17% here on its own.
- The hybrid detection gap above is a docs matter too: [DETAILS.md](../../DETAILS.md) describes the
  hybrid worker count and `--pool-affinity` without saying that WSL2 hides the asymmetry, so a
  WSL2 user reads advice that silently does not apply.
- **`--resident-budget-gib` + `--kv-resident` silently disable `--kv-grow`.** The log then says
  `--kv-grow is off` and the K/V streams instead of staying elastic. All four upper tiers in the first
  version of this report were in that state; the 512K tier measured 37.7 tok/s because of it.
  A one-line warning would have saved me a week.
- `--ple-io` deserves one number in SETTINGS.md. Right now `direct` is the default and `mmap` is
  called the "A/B arm", with nothing saying which side wins: on this box `mmap` is +12% decode for
  11 GB of page cache. For a card that keeps the experts in RAM, that trade is the whole memory budget.
- Related: #7154 (static row slices on hybrid CPUs, which is why `STRATA_POOL_STATIC=0` matters
  here) and #8289 (CPU pool idle during decode on a Windows-native 5070 Laptop).

## Reproduce

```bash
# engine
curl -L -o q4lite.tar.gz https://github.com/Niko1221/Strata/releases/download/v0.2.29/strata-q4-lite-0.1.77-linux-x86_64-cuda-cuda13.tar.gz
mkdir -p ~/qwen4-engine/0.1.77 && tar xzf q4lite.tar.gz -C ~/qwen4-engine/0.1.77

# 32K tier, the configuration behind the first row of the table
~/qwen4-engine/0.1.77/strata --serve \
  --pack ~/qwen4-models/pack-iq4-xs-40 --native ~/qwen4-models/trunk-iq4-xs-40.gguf \
  --native-dense-gguf ~/qwen4-models/trunk-iq4-xs-40.gguf \
  --ple-gguf <UD-IQ4_XS shard 2>.gguf --ple-io mmap \
  --expert-profile ~/qwen4-models/expert-profile-iq4.bin --expert-cache auto \
  --prefill 2048 --max-context 32768 --kv k8v4 --kv-grow \
  --vram-reserve-mib 512 --spec 6 --suffix-draft 3 --lookup-max-t 8 --lookup-chain 4 \
  --draft-model ~/qwen4-models/dflash2-selector-q4.pack \
  --mtp-draft-vocab <strata checkout>/terminal/data/draft_vocab.bin --draft-conf 0.55 \
  --prompt-cache-tail --conversation-cache-mib 2048 --ram-keep-gib 2 \
  --adapt-every 12 --adapt-swaps 64 --adapt-decay 0.90 --vision
# with STRATA_POOL_CORES=8-23, STRATA_PREFILL_LM_TOKENS=6144, STRATA_POOL_STATIC=0, STRATA_L3_PF=0
```

Do not add `--resident-budget-gib` or `--kv-resident` to that command: either one turns `--kv-grow`
off and the 512K tier drops to about a third of the numbers above.

For the 0.1.79 sections, the same command from the newer package, plus one switch:

```bash
curl -L -o q4lite.tar.gz https://github.com/Niko1221/Strata/releases/download/v0.2.30/strata-q4-lite-0.1.79-linux-x86_64-cuda-cuda13.tar.gz
mkdir -p ~/qwen4-engine/0.1.79 && tar xzf q4lite.tar.gz -C ~/qwen4-engine/0.1.79
# then run the command above with STRATA_QSA_K8V4_TC=1 in the environment
```

My full five-tier config, the generator, and the older measurements are in
[Qwen4-35B-A3B-5070Laptop](https://github.com/StarryFirefly-Armillary/Qwen4-35B-A3B-5070Laptop).
