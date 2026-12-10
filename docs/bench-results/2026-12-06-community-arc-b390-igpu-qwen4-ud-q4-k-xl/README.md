# [Benchmark] LattePanda Sigma 2 (Arc B390 iGPU, Panther Lake, 61 GB shared LPDDR5, Linux) / Qwen4-35B-A3B UD-Q4_K_XL / Community — 262K context on an integrated GPU with no VRAM carve-out; MMQ int8 prefill SIGFPEs on this iGPU



Qwen4-35B-A3B **UD-Q4_K_XL** on a **LattePanda Sigma 2**: Intel Core Ultra X7 358H (Panther Lake, 16 logical cores) with the **Arc B390 integrated GPU** (`8086:b080`) and **61 GB of LPDDR5 in one shared pool** — no discrete GPU, no BIOS VRAM carve-out, so the iGPU's "VRAM" is the system pool. Ubuntu 26.04, kernel `7.0.0-44-generic`, Strata **Control 0.1.74.4** with engine component **q4_lite 0.1.74 (sycl)**. To our knowledge this is the first Qwen4-35B-A3B report on an *integrated* GPU at this context length; every other report we could find through #8330 runs a discrete AMD card. Two things worth sharing:

1. **262,144 tokens works on an iGPU, and stays usable at the far end of the ladder.** 252,440-token cold read in **292.4 s (863.3 tok/s)** with **30.1 tok/s** decode and 70% MTP draft acceptance; a 260,952-token verbatim-recall task passes **20/20 in two independent instances**. KV arithmetic: `--kv int8` costs 10,560 B/token = 2.77 GB at 262,144, because only 10 of the 40 layers carry KV (`full_attention_interval=4`). RAPL constraints 200 W / 95 W / 239 W were never approached and no throttling was seen; the package draw we measured directly on Strata runs is 32.2–33.0 W at the decode stage (box-wide range across all stacks we ran on it: 24–39 W, 65–91 °C).
2. **The MMQ int8 DPAS prefill path does not compile on this GPU.** With MMQ left on, the engine dies at the first long prompt:

   ```
   IGC: Internal Compiler Error: Floating point exception
   ```
   → `SIGFPE`. Reproduced on both Intel user-mode stacks we ran: NEO `26.27` / IGC `2.38.5` and NEO `26.40.40196.15` / IGC `2.42.14`. The upgrade did **not** fix it. `STRATA_PREFILL_MMQ=0` is therefore mandatory on the B390 iGPU, and every prefill number below is on the non-MMQ path.

## Hardware and software

- Machine: LattePanda Sigma 2 (DMI `product_name=LattePanda Sigma 2`), AC adapter, no battery
- CPU: Intel Core Ultra X7 358H (Panther Lake), 16 logical cores. **ISA note: `avx`, `avx2`, `avx_vnni` only — no AVX-512.** Anything that needs AVX-512 CPU kernels is off the table on this box; the SYCL/iGPU path is not affected
- GPU: Intel Arc B390 integrated (PCI `8086:b080` rev 04). No `mem_info_*` counters under `/sys/class/drm/card*/`, so iGPU memory occupancy cannot be read from sysfs
- Memory: 61 GB LPDDR5, single shared CPU/iGPU pool (UMA, not ECC). One inference process at a time is a hard rule on this box
- Storage: WD_BLACK SN7100 1 TB NVMe (system), 500 GB data volume
- Driver stack (all numbers below on this set): `intel-opencl-icd` / `libze-intel-gpu1` **26.40.40196.15**, `libigc2` / `libigdfcl2` **2.42.14**, `libigdgmm12` 22.10.2
- OS: Ubuntu 26.04 LTS, kernel `7.0.0-44-generic`
- Network: Wi-Fi only on this box (both RJ45 ports have no carrier) — irrelevant to throughput, relevant to reproducibility from a remote harness
- Model: `unsloth/Qwen4-35B-A3B-GGUF`, quant `UD-Q4_K_XL`, 33.74 GiB file, 26.97 GiB device-resident, obtained via the ModelScope mirror
- Vision: not part of this benchmark

## Configuration (daily-driver arm)

Run config (`~/.local/share/strata/install/strata-qwen4-35b-a3b-ud-q4_k_xl.json`), the parts that matter:

```
exe:       component:strata-q4-lite
arch:      qwen4exp_q4_lite
backend:   sycl
drafting:  mtp
thinking:  on
effort:    high
port:      8090
env:       STRATA_PREFILL_MMQ=0
```

Effective engine switches (assembled by Control from the run config and the pack; paths abbreviated):

```
strata serve --profile strata-qwen4-35b-a3b-ud-q4_k_xl.json --host 0.0.0.0 --port 8090
  --max-context 262144 --kv int8 --stream-experts --spec 4
  env: STRATA_PREFILL_MMQ=0
```

Instance env: `STRATA_PREFILL_MMQ=0` only. `STRATA_RESIDENT_HEADROOM_GIB` left at its default — on 61 GB of shared pool we never hit the lend-region starvation #8330 documents on 32 GB; a 252K run still leaves 21–30 GiB of `MemAvailable`. Worth knowing: the engine sizes its expert cache from `MemAvailable`, so we `sync && echo 3 > /proc/sys/vm/drop_caches` before every start and every measurement round. Without that, the plan silently shrinks.

## Method

- Small Python harness POSTing `/v1/chat/completions`: `temperature 0`, non-streaming, `max_tokens 128` for speed rows (600 for recall rows), thinking disabled per request via `chat_template_kwargs: {"enable_thinking": false}`. All speeds are the engine-reported timings from the response.
- Fixtures: synthetic document-style text with a random salt in every prompt, so the engine reports `reused=0` (no conversation-cache help) and no two prompts are equal. Depths: 41,630 / 78,921 / 127,103 / 252,440 / 260,952 tokens.
- The short-context arm is the project's own `strata_bench.py --long`, **3 runs per depth, medians, zero failures**, re-run in a second session (see the driver-sensitivity table).
- **n = 1 for the four depth-ladder rows.** The 260,952 recall row is two independent instances. We are flagging this rather than burying it: the ladder rows are single measurements, the 4K/16K/32K rows are medians over 3.
- Draft acceptance = `draft_n_accepted / draft_n` from the same timings.
- Environment control: no other inference process resident, page cache dropped, `MemAvailable`, RAPL package/DRAM energy deltas and `x86_pkg_temp` recorded per run.
- Single client except in the explicit concurrency table.

## Results — UD-Q4_K_XL, official suite (3 runs per depth, median)

| Prompt | PP tok/s (median) | wall |
|---|---|---|
| 4K | 993.5 | 4.09 s |
| 16K | 1,201.6 | 13.42 s |
| 32K | 1,193.4 | 26.92 s |

chat decode **30.80 tok/s** (27.20–42.90); agentic session: 70.77% cache hit, 5 tokens re-read per turn, 2.63 s TTFT per turn.

## Results — depth ladder (cold read, `reused=0`, n=1 per row)

| Prompt | TTFT | PP tok/s | Decode tok/s | Draft acceptance |
|---|---|---|---|---|
| 41,630 | 37.60 s | 1,107.0 | 37.5 | 214/317 = 67% |
| 78,921 | 72.89 s | 1,082.8 | 37.5 | 216/312 = 69% |
| 127,103 | 124.22 s | 1,023.2 | 36.8 | 219/300 = 73% |
| 252,440 | 292.42 s | 863.3 | 30.1 | 216/311 = 70% |
| 260,952 (recall instance 1 / 2) | 271.98 / 310.46 s | 959.4 / 840.5 | 38.1 / 38.8 | — |
| 31,884 (structured output) | 30.28 s | 1,052.9 | 40.9 | 282/354 = 80% |
| 127,289 (structured output) | 123.8 s | 1,027.8 | 31.9 with lookup-only / **39.7 with MTP** | 49% / 81% |

Prefill holds ~1,000–1,100 tok/s from 40K to 127K and gives up ~20% at 252K; decode falls 37.5 → 30.1 over the same range. KV at 262,144: **2.77 GB with `--kv int8`** (10,560 B/token) and **1.51 GB with `--kv q4_0`** (5,760 B/token).

## Speculative decoding is task-shaped, not free

| Workload | Draft acceptance | Decode change |
|---|---|---|
| structured recite @127K, MTP `--spec 4` | 81% | 31.9 → 39.7 (+24%) |
| structured recite, 40K–252K | 67–73% | see ladder |
| free-form 400-character generation @127K | 170/750 = 23% | 21.0 → 20.4 (≈0) |

MTP pays off on repetitive/structured targets and buys nothing on free prose at this depth. Same box, same weights, llama.cpp with `--spec-type draft-mtp --spec-draft-n-max 4`: 12.88 → 12.8 at small prompt, 12.52 → 13.6 at ~42K (+8.6%).

## Long-context correctness (the part a speed report usually skips)

**Verbatim recall.** Feed N numbered records (`case <n> … reading <v> mV`), ask for the last 20, grade against `(n*37) mod 9973`.

| Prompt | thinking | Result |
|---|---|---|
| 41,972 | on | **20/20** |
| 41,972 | off | **0/20** — returned the wrong window, all values +2000 |
| 42,000 (fresh numbering, new prompt) | off | **20/20** |
| 127,289 | off | 23/30 correct, 1 wrong value, ~6 not emitted |
| 260,952 | off | **20/20** and **20/20** (two independent instances) |

Repeated across 24 instances to separate signal from luck: at the ~42K tier, thinking-**off** passes **9/12** (Wilson 95% CI 46.8–91.1%), thinking-**on** passes **7/7** (CI 64.6–100%), Fisher exact p = 0.26. Not significant at this n, but the failure mode is real and reproducible: **with thinking off, the same prompt can silently answer from the wrong slice of the context and still be fluent.** The 41,972-token miss is worth staring at: llama.cpp (Vulkan, same GGUF) at 41,973 tokens with thinking off also scores 0/20 and emits a **byte-identical** wrong block. Two different engines, the same wrong text — so this one is a model/quant behaviour, not a Strata bug. We report it because an agent driving either engine will not notice.

**50-question gate** (same grader, thinking on): UD-Q4_K_XL on Strata SYCL **43 strict / 47 tolerant**; the same file on llama.cpp Vulkan 44 / 48; UD-IQ2_XXS on llama.cpp 45 / 49. One shared failure (both engines, both quantizations) and one divergence we did not expect: on the same question the Strata run answered "discrete GPU" where the llama.cpp run answered "integrated GPU" (correct) — same weights, different answer. Worth a look if anyone cares about engine-level numerics. Also: 2 of 50 Strata answers came back with empty content at a 400-token output budget vs 1 for llama.cpp and 0 for IQ2_XXS.

**Agentic workflow suite** (20 tasks across chain / single / recover / schema / long-context / parallel, graded on files actually written to a sandbox): **20/20 for all three combinations**, including UD-Q4_K_XL on Strata (2.7–13.6 s per task, decode 16.5–23.2 tok/s). Zero argument-parsing failures, zero text-only endings.

## Concurrency: this box does not scale, and that is the device

Cached 42K prefix, decode only, 1→4 simultaneous clients:

| Clients | Per-route decode | Aggregate | Wall | One core busy | Package |
|---|---|---|---|---|---|
| 1 | 38.3 | 37.6 | 8.5 s | 47% | 32.2 W |
| 2 | 38.2 / 40.6 | 38.6 | 17.0 s | 94% | 32.6 W |
| 3 | 38.1 / 40.5 / 39.4 | 38.2 | 26.4 s | 99.9% | 33.0 W |
| 4 | 38.0 / 40.4 / 39.2 / 42.6 | 39.3 | 35.0 s | 99.9% | 32.8 W |

Aggregate throughput moves +4.5% from 1 to 4 clients while wall time scales 4.1×. Requests are effectively serialized on the iGPU; a second engine slot buys latency, not capacity. If `--parallel` is supposed to do more than this on a single shared-memory device, this box is a clean place to test it.

## Driver / kernel sensitivity (unattributed, but reproducible)

Same pack, same fixtures, same engine version, two Intel user-mode stacks:

| Measurement | NEO 26.27 / IGC 2.38.5, kernel `7.0.0-30` | NEO 26.40 / IGC 2.42.14, kernel `7.0.0-44` |
|---|---|---|
| 4K PP | 974.8 | 993.5 |
| 16K PP | 1,199.1 | 1,201.6 |
| 32K PP | 1,221.3 | 1,193.4 |
| chat decode | **22.90** | **30.80** (27.20–42.90) |

Prefill is flat within noise; decode moved +34%. We did not isolate kernel from NEO from IGC, so treat it as "something in that update changed decode on this iGPU", not as a driver recommendation. If anyone has a theory about what in the 2.38.5 → 2.42.14 range would move decode and not prefill, that would be a useful answer.

## Cross-reference — the same GGUF through llama.cpp (Vulkan) on the same machine

`llama-bench -m <UD-Q4_K_XL shards> -ngl 99 -fa on -t 16 -r 1 -p 512 -n 128 -d 0,8192,32768,131072,262144`, KV f16, 84 of 84 tensor groups on `Vulkan0`, 0 on CPU:

| Depth | pp512 | tg128 |
|---|---|---|
| 0 | 719.70 ± 8.88 | 13.66 ± 0.01 |
| 8,192 | 544.37 ± 8.76 | 12.86 ± 0.01 |
| 32,768 | 316.37 ± 0.64 | 12.58 ± 0.02 |
| 131,072 | 131.65 ± 0.97 | 11.72 ± 0.01 |
| 262,144 | 72.88 | 10.85 |

Against Strata on this machine: **7.8× prefill at 128K and 11.8× at 252K**, decode **3.1× / 2.8×**. llama.cpp's f16 KV costs 20,480 B/token (5.37 GB at 262,144) where Strata's `--kv int8` costs 10,560 — most of the long-context gap on this hardware is the KV path, not the token path.

Against the AMD numbers in #8330 (RX 7900 XTX 24 GB, 32 GB system RAM, tuned arm): 3,393 / 3,766 PP and 116.3 / 112.2 decode vs our ~1,000 PP and 30–37 decode. Sigma 2 is roughly one third of that card's throughput — and does 262K context, recall-grade correctness at 261K, and 20/20 on an agentic suite at a 32–33 W package draw (the figure we measured on Strata runs; 24–39 W is the range across all stacks on this box). For scale, the one place we computed energy per token directly (a different stack on this same box, 39 W at 37 tok/s) is **≈1.05 J/token**.

## Findings for integrated-GPU / shared-pool machines

1. **No carve-out is needed to reach 262K.** One 61 GB pool, `--max-context 262144 --kv int8`, 2.77 GB of KV, and 21–30 GiB of `MemAvailable` still free at the deepest run. On this class of hardware the sizing question is system RAM, not VRAM.
2. **MMQ int8 DPAS prefill is broken on the B390 iGPU** (IGC `Floating point exception` → SIGFPE), on IGC 2.38.5 and 2.42.14 both. `STRATA_PREFILL_MMQ=0` is required; we have not measured what that costs, so every PP number here is a non-MMQ number. Happy to run that A/B if it is useful.
3. **The engine's `MemAvailable`-based planning is the failure mode on shared pools**, not the lend region: page cache state at start changes the plan. Drop the cache before the service starts; we put it in the unit as `ExecStartPre`.
4. **Panther Lake has no AVX-512.** If any fallback kernel assumes it, it will fail here in a way that looks like a GPU bug.
5. **Serial serving is the device, not the scheduler** (table above).
6. **`--kv q4_0` halves the KV budget** (1.51 GB at 262K) — untested for quality on this box; flagging it as the lever for smaller shared pools.
7. **API shape for agent clients:** with `thinking: on` and a small `max_tokens`, the response is `content: ""` with `finish_reason: length` — looks exactly like a dead endpoint. `chat_template_kwargs: {"enable_thinking": false}` works per request; a top-level `thinking: false` is silently ignored.

## Limitations

- The depth-ladder rows are **n=1** (single cold runs); the 4K/16K/32K arm is 3 runs per depth, the 260,952 recall row is 2 instances. We would rather publish the shape than wait, but the ladder medians are not yet in this issue.
- MMQ is off in every run, so prefill is not on the fastest available path.
- Correctness numbers come from our own suites (50 questions, 20 agent tasks, numbered-recall), not from standard benchmarks; the ~42K recall comparison has a wide CI (off 46.8–91.1%).
- Single machine, single user, Wi-Fi only, no vision, no `--kv q4_0` quality arm, no concurrency beyond 4 clients, `STRATA_RESIDENT_HEADROOM_GIB` and `--ple-io` variants untested here.
- The decode shift in the driver table is not attributed to kernel vs NEO vs IGC.
- Raw per-run JSONL, harness scripts and the engine log are available on request.

## Related

Same model / quantization elsewhere: #8330 (RX 7900 XTX 24 GB + 32 GB RAM — the headroom finding we built on), #8247, #8136, #8288, #8010 (as cross-referenced there), #8030 (R9700 32 GB).

Measurements were run on this machine by hand with the Python harness above; the write-up was drafted with an AI assistant from the saved engine logs and per-run JSON.

---

Reported by @r2d2-ricky in [issue #8448](https://github.com/Niko1221/Strata/issues/8448).
