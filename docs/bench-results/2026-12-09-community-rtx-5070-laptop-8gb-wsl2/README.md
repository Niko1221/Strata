# [Benchmark] RTX 5070 Laptop 8 GB (sm_120, WSL2): Qwen4-35B-A3B UD-IQ4_XS at 32K–512K, 110 tok/s decode at 32K

> Reported by @StarryFirefly-Armillary. These are direct single-request timings from my own server
> config, not a `strata bench run` standard suite. Engine unmodified; every number below was measured
> on the machine described here.

### What did you measure

One 8 GB laptop card running the full 30.6 GiB `UD-IQ4_XS` of Qwen4-35B-A3B at five context tiers,
plus two A/Bs that may be useful to other users: engine 0.1.76 against 0.1.77, and where the CPU
expert pool should sit on a hybrid CPU.

Headline, decode after prefill of a fresh prompt (median of alternating rounds):

| Context configured | Prompt tokens | Prefill tok/s | TTFT | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: |
| 32,768 | 25,993 | 1,928 | 13.6 s | **109.7** |
| 65,536 | 52,033 | 1,787 | 29.2 s | 99.7 |
| 131,072 | 103,903 | 2,371 | 43.8 s | 95.3 |
| 262,144 | 188,533 | 2,038 | 93.6 s | 93.1 |
| 524,288 | 230,533 | 2,101 | 110.0 s | 58 |

Quality check: 10 needles (5 codes, 5 six-digit numbers) recalled 10/10 at 32K and at 262K; every
tier run above returned 5/5 on the short 5-needle check.

Two observations worth a maintainer's time:

1. **Under WSL2 the engine reports this CPU as "not a hybrid one"**, although it is 8 P-cores plus
   16 E-cores. `--pool-affinity measure` (and `auto`, `p-cores`) therefore stay inert, the default
   22 workers land on logical CPUs 1–22, and a manual E-core list (`STRATA_POOL_CORES=8-23`) is
   **17% faster at 32K** than the default on this box. Details and the other arms below.
2. **On 0.1.77 the fastest `--spec` is 6, not 4**, and 4-bit KV beat `int8` at both 32K and 262K
   with identical needle results. Both had been tuned on 0.1.76 and both flipped.

---

# Community benchmark on NVIDIA GeForce RTX 5070 Laptop

## Hardware and software

- GPU: NVIDIA GeForce RTX 5070 Laptop, 8,151 MiB VRAM, compute capability 12.0 (sm_120);
  PCIe 5.0 x8, host-to-device 28.6 GB/s. The card also drives the internal display (WDDM).
- CPU: Intel Core Ultra 9 275HX, 8 P-cores + 16 E-cores, no SMT, 24 logical processors.
  AVX2 only (no AVX-512). The CPU also encodes pictures.
- RAM: 31.4 GiB installed; WSL2 VM capped at 21 GiB (`.wslconfig memory=22GB`), 8 GiB swap inside.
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
- Drafter: DFlash2 selector pack `dflash2-selector-q4.pack` (RadixArk), `--draft-tap block-input`,
  `--mtp-draft-vocab` from the engine package, `--draft-conf 0.55`, `--suffix-draft 3`.
- Pictures: `--vision` with `mmproj-BF16.gguf` loaded, but no image was sent in these tests.
- Per tier (everything else identical):

| Tier | `--max-context` | `--kv` | `--kv-resident` | `--resident-budget-gib` | `--expert-cache` | `--spec` |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| 32K | 32,768 | k8v4 | — | 14.5 | 1600 | 6 |
| 64K | 65,536 | k8v4 | 20480 | 14 | 1600 | 6 |
| 128K | 131,072 | int8 | 20480 | 13 | 1000 | 6 |
| 262K | 262,144 | k8v4 | 20480 | 13 | 1400 | 6 |
| 512K | 524,288 | q4_0 | 32768 | 10.5 | 1000 | 4 |

`STRATA_POOL_CORES=8-23` is set on the four tiers below 512K; at 512K I measured no difference on
0.1.76 and did not re-test it on 0.1.77.

- Common arguments: `--prefill 2048`, `--vram-reserve-mib 512`, `--ram-keep-gib 2`,
  `--lookup-max-t 8`, `--prompt-cache-tail`, `--adapt-every 12 --adapt-swaps 64 --adapt-decay 0.90`,
  `--vision`.
- Environment: `STRATA_POOL_CORES=8-23`, `STRATA_PREFILL_LM_TOKENS=16384`,
  `STRATA_POOL_STATIC=0`, `STRATA_L3_PF=0`, `STRATA_PREFILL_LAYER_MAJOR=1`, `STRATA_DF2_HEAD=native`.
  `STRATA_POOL_STATIC=0` + `STRATA_L3_PF=0` was worth 31% of decode on this CPU in an earlier A/B
  (66.0/77.1 -> 86.4/102.6 tok/s at 26K); open #7154 describes the same cost. Those two are most of
  why this machine reaches three digits at 32K.

## Method

- One server per configuration, model load not timed, then one request per configuration per round.
- Prompt: a filler document with five needles (project codes like `青铜-7391`) spaced through it,
  sized to about 72% of the tier's context; the question asks for the five codes in order,
  `max_tokens 300`, `temperature 0`, greedy. Decode and prompt rates are the engine's own
  `timings.predicted_per_second` / `prompt_per_second`; TTFT is the engine's `prompt_ms`.
- Every A/B alternates the arms round by round (A,B then B,A) and reports the median of the rounds.
  Single runs on this machine swing ±10–25% (the 512K tier has been seen between 28 and 78), so a
  one-shot comparison here means nothing; the tables below say how many rounds each row is.
- The 262K tier occasionally lands in a low mode (decode near 60, and prefill drops 5–8% in the same
  run). Those runs are marked, not discarded: the whole machine is slower in them, so it is not a
  configuration effect.

## Results

### The five tiers

| Tier | Prompt tokens | Prefill tok/s | TTFT | Decode tok/s | Rounds | Recall |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 32K | 25,993 | 1,928 | 13.6 s | 109.7 | 3 | 5/5 |
| 64K | 52,033 | 1,787 | 29.2 s | 99.7 | 2 | 5/5 |
| 128K | 103,903 | 2,371 | 43.8 s | 95.3 | 3 | 5/5 |
| 262K | 188,533 | 2,038 | 93.6 s | 93.1 | 4 | 5/5 |
| 512K | 230,533 | 2,101 | 110.0 s | 58 | 4 | 5/5 |

32K is the tier I actually use (14.5 GiB of experts resident, zero file reads at decode). 512K spends
about 4 GiB of that budget on its KV and is the only tier where decode stays under 70 here
(35.0 / 57.5 / 59.0 / 69.7 across four runs — that tier is the widest spread of the five).

### Engine 0.1.76 vs 0.1.77, same settings

Both builds list the same 1,081 `STRATA_*` names, so this A/B is about the engine, not new switches.
Alternating rounds, 2–3 per tier:

| Tier | 0.1.76 | 0.1.77 | Change |
| --- | ---: | ---: | ---: |
| 32K | 85.0 | **91.7** | +8% |
| 64K | 83.6 | **96.5** | +15% |
| 128K | 85.8 | **93.0** | +8% |
| 262K | 83.4 | 82.3 | even |
| 512K | 53.1 | **59.3** | +12% |

The medians of 0.1.77 also spread much less: 32K went from 82.1–91.6 to 90.2–92.1, and 512K from
33.0–73.1 to 56.3–62.3. That is the part users feel.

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

### `--spec` on 0.1.77, 32K, 3 rounds

| `--spec` | Decode tok/s |
| ---: | ---: |
| 2 | 64.3 |
| 4 | 91.5 |
| **6** | **99.3** |
| 8 | 88.4 |

6 is the `--draft-cap` default for "other Blackwell", and it is the fastest here. 512K is the
exception: four pairs each way gave spec 4 a median of 59.5 against 39.4 for 6, so that tier keeps 4.

### KV type on 0.1.77, alternating rounds

| Tier | int8 | k8v4 | q4_0 |
| --- | ---: | ---: | ---: |
| 32K, 3 rounds | 88.4 | **103.7** | 103.3 |
| 128K, 3 rounds | **95.3** | 90.4 | — |
| 262K, 2 rounds | 60.6 | **92.6** | 91.6 |

10 needles: 10/10 at 32K for all three types, and 10/10 at 262K with k8v4. `k8v4` keeps 8-bit keys,
so where it ties with `q4_0` I take it. 128K is the one tier where `int8` still wins.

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
- Why the E-core pool wins here at all. My reading is that freeing CPUs 0–7 buys more on the GPU
  submission side than the pool loses by running on 16 slow workers; the E-core pool also pre-fills
  at the same speed, which does not fit a "fewer, slower workers" story alone. I have not separated
  the two effects.
- 262K is bimodal on this machine: the same configuration has produced 89.6 and 61.0 in one session,
  with prefill moving in the same direction. I could not tie it to any setting; it looks like the host
  (Windows + WSL2 memory pressure) rather than the engine, but I did not prove that.

## Notes for maintainers

- On this box the E-core-only layout beats both the default and `--pool-affinity p-cores`, and the
  only way to reach it is an explicit `--pool-cores` list. If `measure` gained an E-core arm (or a
  "fewest workers" arm) it would find the 17% here on its own.
- The hybrid detection gap above is a docs matter too: [DETAILS.md](../../DETAILS.md) describes the
  hybrid worker count and `--pool-affinity` without saying that WSL2 hides the asymmetry, so a
  WSL2 user reads advice that silently does not apply.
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
  --expert-profile ~/qwen4-models/expert-profile-iq4.bin --expert-cache 1600 \
  --prefill 2048 --max-context 32768 --kv k8v4 \
  --vram-reserve-mib 512 --spec 6 --suffix-draft 3 --lookup-max-t 8 \
  --draft-model ~/qwen4-models/dflash2-selector-q4.pack \
  --mtp-draft-vocab <strata checkout>/terminal/data/draft_vocab.bin --draft-conf 0.55 \
  --prompt-cache-tail --ram-keep-gib 2 --resident-budget-gib 14.5 \
  --adapt-every 12 --adapt-swaps 64 --adapt-decay 0.90 --vision
# with STRATA_POOL_CORES=8-23, STRATA_PREFILL_LM_TOKENS=16384, STRATA_POOL_STATIC=0, STRATA_L3_PF=0
```

My full five-tier config, the generator, and the older measurements are in
[Qwen4-35B-A3B-5070Laptop](https://github.com/StarryFirefly-Armillary/Qwen4-35B-A3B-5070Laptop).
