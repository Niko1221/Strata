# Qwen4-35B-A3B UD-Q6_K_XL on RX 9070 16 GB (HIP / Windows): deployment and tuning notes

> Measured: 2026-12-13 to 2026-12-15  
> Single-machine community measurements, not an official result. Numbers come from the engine log and `/metrics`, not client wall-clock timing. Drivers, engine versions, CPU/RAM configurations can change the results.
>
> Scope: Qwen4-35B-A3B UD-Q6_K_XL + Strata 0.2.30 (Control package 0.1.79) / engine `strata-q4-lite` 0.1.79, HIP, Windows 11. Earlier Q5 / engine 0.1.76 tuning was superseded and is not included.
>
> Reproduction status: **Measured locally**.

## 1. Environment

| Item | Value |
|---|---|
| GPU | AMD Radeon RX 9070 16 GB (gfx1201), Radeon driver 32.0.32029.2010 |
| CPU / RAM | Ryzen 7 7700 (8C/16T) / 32 GB DDR5-6000 |
| OS / storage | Windows 11; NVMe |
| Engine | `strata-q4-lite` 0.1.79, HIP backend; Strata 0.2.30 / Control package 0.1.79 |
| Model | Qwen4-35B-A3B abliterated UD-Q6_K_XL ([SC117 GGUF](https://huggingface.co/SC117/Qwen4-35B-A3B-abliterated-UD-GGUF)) |
| MTP draft head | chain-v5 ([zjj1993/Qwen4-35B-A3B-MTP-ChainTuned](https://huggingface.co/zjj1993/Qwen4-35B-A3B-MTP-ChainTuned), `strata-v5`) |
| Other | GPU PCIe host→device probe about 28.4 GB/s; the PLE/n-gram table stays on the SSD |

## 2. Method

- **Server startup**: run `serve/server.py --engine strata --config <frozen-config>` directly and set `STRATA_NO_PRESET=1`, so the loader/presets cannot restore experimental parameters to defaults. The frozen config was not changed during tests; candidates were applied through temporary config copies.
- **Before each run**: stop the previous model, clean background processes, restart DWM to release VRAM, and wait for `/health`. A clean background state matters: in one check the same config gave about 89 fewer expert slots with a stale DWM.
- **Speed**: short decode used 400 tokens; long-prompt prefill used 16K / 32K / 96K with unique prompts (no prompt-cache reuse); 70K / 80K decode used a fresh ~70K–80K-token prompt followed by 400 generated tokens. Each candidate was run with two cold starts in A-B-B-A order; medians are reported.
- **Noise**: roughly ±3–5% for short decode and ±2–3% for prefill. Differences below that are treated as noise.
- **Quality**: a 41-item battery (8 code-execution tasks, 18 exact/constraint tasks, 15 retrieval tasks at 4K / 16K / 32K). The fixed baseline failures are `math-mod`, `math-work`, and `instr-short`; the baseline is **38/41**. Some earlier candidates used a 14-item subset first.
- **Quality coverage**: candidates with a plausible speed gain were run through the 41-item battery. Candidates without a speed gain did not proceed to the full quality A/B. The quality column in the tables states what was actually measured.
- **Not a standard suite**: this is a custom A/B record, not output from the standard `strata bench` suite. Absolute numbers should not be compared directly across machines or reports.

## 3. Frozen configuration (key values)

| Item | Final value |
|---|---|
| Context | `--max-context 131072` |
| KV | `--kv int8`, `--kv-resident 32768` (32768 cells per QSA layer resident in VRAM) |
| PLE / n-gram | `--ple-io direct`; the table stays on the SSD |
| RAM expert arena | `--ram-experts-gb 18` (actual ~17.5–18.0 GiB, depending on free RAM at startup) |
| GPU expert cache | `--expert-cache auto`; final ~3,817–3,848 slots, ~9.2 GiB VRAM |
| Prefill | `--prefill auto:16384` |
| VRAM reserve | `--vram-reserve-mib 386` |
| Speculative decoding | `drafting: mtp`, chain-v5, `qwen4_mtp_spec: 5`, `--mtp-hnorm stream`, server-pinned `--spec-min-p 0.5` |
| Suffix / lookup | `--suffix-draft 4`, `--lookup-max-t 16 --lookup-sizes 4,8,12,16` |
| Vision | `--vision` on |
| Environment | `STRATA_HIP_WMMA=1`, `STRATA_PIN_BY_NEED=1` |
| Learned profile | learned profile, saved every 5 minutes and on graceful exit |

Base settings that were not separately A/B-tested: `--kv int8`, `--kv-resident 32768`, `--expert-cache auto`, `--max-context 131072`.

## 4. Adopted optimizations

| Optimization | Key setting | Measured result | Quality | Notes |
|---|---|---|---|---|
| Experts resident in RAM + PLE direct | `--ram-experts-gb 18`, `--ple-io direct`, `--expert-cache auto` | Short decode 73.1 → 84.7–87.2 tok/s (+16–19%); 16K cold prefill 832 → 906–925 tok/s (+9%); SSD reads 3.6 GB/400 tokens → 0 | 41-item battery 38/41 | Base architecture. 16 GiB gives ~85.1 tok/s; unset (~13.5 GiB) gives 73.1 tok/s |
| Matrix-core prompt attention | `STRATA_HIP_WMMA=1` | 32K prefill 969.8 → 2555 tok/s (2.6×); 96K 957.4 → 2806 tok/s (2.9×); decode unchanged | 14/14; later 41-item 38/41 | Largest single gain here. Changes floating-point accumulation order; no quality flip seen on 41 items |
| Pin memory by need | `STRATA_PIN_BY_NEED=1` | On top of WMMA: 96K prefill 2806 → 3148 tok/s (+12%); decode unchanged; with learned profile 3142 vs 3140 (neutral) | 14/14 | Kept |
| Larger prefill chunks | `--prefill auto:16384` | 32K prefill 2675 → 3008 tok/s (+12.5%); 96K 2897 → 3239 tok/s (+11.8%); under reserve 386: 96K 2764 → 3170 tok/s (+14.7%) | 14/14; 41-item 38/41 | 6144 and 32768 are worse. Engine logs carry a historical Windows HIP warning for chunks ≥8192; 96K tests under load were stable on this machine |
| Lookup windows | `--lookup-max-t 16 --lookup-sizes 4,8,12,16` | Copy-style C++ rename median 111.6 → ~157 tok/s (+30–40%); normal decode unchanged; later with suffix: lookup off 104.4 → on 110.5 tok/s (+6%), rename 131.6 → 151.0 (+15%) | 41-item 38/41 | Helps whole-file copy/identifier-rename cases; complements suffix |
| chain-v5 draft head | `qwen4_mtp_spec: 5`, `--mtp-hnorm stream` | Short decode 86.3 → 97.2 tok/s (+13% vs DFlash2 baseline); draft acceptance 71.7%; spec 3/4/6 gave only 90.8 / 95.8 / 95.4 | 41-item 38/41 | chain-v5 spec 5 is best |
| suffix-draft 4 | `--suffix-draft 4` | Short decode 97.2 → 110.5 tok/s (+14% vs the then-default 3) | 41-item 38/41 | Conflicts with `--lookup-chain 4` (see §5) |
| Lower VRAM reserve | `--vram-reserve-mib 386` | Versus previous 1200: expert slots 3518 → 3616 (+98); stable under compile + video load; reserve 192 showed VRAM drop/reclaim signs | Not separately quality-tested | 386 is the stable/slot compromise; 192 dropped ~341 MB VRAM under load |
| Learned expert profile | `expert_profile_save` | Neutral (88.8 vs 86–89 tok/s); reliably saved on graceful exit | Not separately quality-tested | Kept; harmless |

### 4.1 End-to-end comparison

“De-optimized” means only the setup base config + chain-v5 (spec 5, `--mtp-hnorm stream`), with WMMA, PIN, `--ple-io direct`, 18 GiB RAM experts, prefill 16384, reserve 386, lookup, suffix 4, and learned profile removed. One clean-background run each:

| Metric | Fully optimized | De-optimized | Gain |
|---|---:|---:|---:|
| Short decode (400 tokens) | 105.1 | 67.0 | +56.9% (1.57×) |
| 16K prefill | 2593.5 | 874.4 | 2.97× |
| 32K prefill | 2948.9 | 871.5 | 3.38× |
| 96K prefill | 3103.6 | 961.8 | 3.23× |
| 80K decode | 84.9 | 59.6 | +42.4% (1.42×) |
| Expert slots | 3817 | 2953 | +864 |
| Free memory | ~3.4 GB | 7.3 GB | memory traded for speed |

> Note: each gain is relative to its own A/B baseline and cannot simply be summed. There is also session-to-session noise: later short-decode runs were mostly 101–103 tok/s; fresh 32K-prompt decode was ~85 tok/s and 70K decode ~83.4 tok/s, in the same range as the 80K decode result of 84.9.


## 5. Rejected / negative / conflicting tests

### 5.1 Drafting and decoding

| Test | Result | Verdict |
|---|---|---|
| `--spec` 3 / 4 / 6 (chain-v5) | 90.8 / 95.8 / 95.4 tok/s vs spec 5 = 97.2 | spec 5 is best |
| Earlier MTP head, spec 3 vs 4 | 85.0 / 84.4 vs 82.1 tok/s; acceptance 69% → 59% | Kept 3 at the time; later switched to chain-v5 and spec 5 |
| DFlash2 draft head | Short decode 86.3 tok/s, JSON 122.7; chain-v5 spec 5 gave 97.2 / 132.6 | chain-v5 is better; DFlash2 was replaced |
| `--lookup-chain 4` | Alone 107.2 vs 97.2 (+10%); with suffix 4: 104.6 vs 110.5 for suffix 4 alone | Fights suffix for draft budget; rejected |
| `--mtp-q4 all / proj / head` | all: 98.1 (within noise) but JSON 97.5 vs 132.6; proj: 104.0 vs 110.5; head: 108.6 vs 110.5 | All rejected |
| `--host-core sibling` | 106.3 vs 110.5 (−3.8%) | Rejected |
| `--spec-min-p 0.35` | 102.0 vs 110.5 (−7.7%) | Rejected; server pins 0.5 |
| `STRATA_SUFFIX_V2=1` | 102.0 vs 110.5 | Rejected |
| `STRATA_MTP_TOP2=1` | 103.9 vs 110.5 | Rejected |
| `STRATA_KV_PREFETCH` / `STRATA_LM_PREFETCH` | Short decode 101.9 vs 110.5; 80K decode 80.1 vs 88.5 | Both slow decode |
| `STRATA_SPEC_COUPLED` + `GUMBEL` | Short decode 104.4; 80K decode 69.2 vs 88.5 | Slower |
| `--suffix-draft 8` (added 2026-12-15) | Short 102.6 vs 101.3; 32K decode 85.0 vs 84.9; 70K decode 83.4 vs 83.3; rename 148.8 vs 141.65; JSON 134.9 vs 130.75 tok/s | No gain; copy-style tasks slightly slower; keep 4 |
| Other lookup windows | 12/4,8,12: 105.7; 8/4,8: 107.3; 16/8,12,16: 104.3; off: 104.4; chosen 16/4,8,12,16: 110.5 | Chosen setting is best |

### 5.2 Prefill, VRAM and memory

| Test | Result | Verdict |
|---|---|---|
| `--prefill auto:32768` | 16K/32K/96K prefill 2539 / 2963 / 3183 vs 16384's 2619 / 3008 / 3239 | Slightly worse; engine actually reduced it to 25344 |
| `--prefill 6144` | 16K/32K/96K prefill 2579 / 2675 / 2897 | Worse than 16384 |
| `--expert-cache-per-layer` | 32K/96K prefill 2887 / 3193 vs 3008 / 3239 | Slightly worse |
| `--prompt-cache-root` | 0.1.79 prints help and exits; unsupported | Rejected |
| `--ram-experts-gb 16` | 85.1 vs 18 GiB ~87 tok/s | Slower; 18 GiB is needed to drive SSD reads to zero |
| `--ram-experts-gb 19` | Engine caps it at 17.87 GiB; 80K decode 80.9 vs 84.9 tok/s | Slower than 18; 20 is worse |
| `--vram-reserve-mib 192` | More slots, but VRAM dropped ~341 MB under load with WDDM tightening signs | Unstable; changed to 386 |
| `--kv-resident 49152` | 70K decode 84.5 vs 83.4 for 32768 | Within noise; keep 32768 |
| `--kv-resident 65536` | 70K decode 81.4 vs 83.4 | Slower; rejected |
| `--kv-resident 20480` (added 2026-12-15) | Expert slots +52–57; pooled short decode 100.7 vs 104.8 (A1 had only 17.52 GiB RAM experts; the other three had 18.00 GiB); equal-arena A2/B2: 103.8 vs 105.8; 70K decode 86.0 vs 84.35 tok/s | No reliable speedup; long context slightly lower; keep 32768 |
| `--kv-grow` (16K→128K) | Only +10 slots; 80K decode 81.1 vs 88.5 tok/s | Rejected |
| `--expert-cache 6656 / 5120` | Engine overrides/ignores explicit values; expected slot count not reached | Unusable |
| `--prompt-cache-tail` | Same prefix cold 6737 ms → repeat 47 ms; follow-up still 6309 ms, cache 0; bare HTTP requests have no conversation ID | No benefit |
| `--adapt-async 1` | 96K prefill 2871 vs 3148 (−9%); short decode 86.0 | Rejected |
| `--vision` off | Short decode 84.7 vs 84.3; 16K prefill 906–925 vs 914–931; +4 slots | No speed gain; keep on |


### 5.3 Environment / kernel switches

| Test | Result | Verdict |
|---|---|---|
| `STRATA_EXCHANGE_ROTATE=1` | Log requires a fully mapped/pinned RAM complement; this mode is not used here; decode 90.1 vs 90.2 | Not applicable under the Windows locking mode |
| `STRATA_PLE_MMAP` (instead of direct) | 80K decode 80.6, 96K prefill 3174.4; direct gave 88.5 / 3169.9 | Flat to slower; keep direct |
| `STRATA_PREFILL_CPU_SHARE_MAX=16384` | 80K decode 84.6, 96K prefill 3117.9 | Slower |
| `STRATA_SELECT_WMMA=1` | 80K decode 83.8, 96K prefill 3127.8 | Slower |
| `STRATA_STAGER_THREADS=64` | 80K decode 84.5, 96K prefill 3124.5 | Slower |

### 5.4 Known untested or inapplicable options

- `--prefill-head-alias`: an upstream issue reports roughly 3× slower on a 16 GB card; not tested here.
- `--fast-kernels`: aimed at R9700 32 GB; not applicable here.
- `STRATA_GDN_CHUNKED`: gfx11 only; this gfx12 card already enables the default path.
- `--pool-workers`: this report used the engine's automatic pool size; no manual CPU-pool thread-count sweep was done.
- hipBLASLt tuning table: community data is roughly +1% prefill / −2% decode, within noise or negative; not tested here.
- `--ple-io ram`: the PLE table (~20 GB) plus an 18 GiB expert arena cannot both fit in 32 GB; not tested.
- Quality-loss options (lower quantization, `STRATA_ROUTE_TAIL_SKIP`, etc.) were not validated.
- No quality A/B of `--kv int8` vs `--kv fp16`; int8 is the initial deployment choice.
- Vision quality was not tested.
- Q5 vs Q6 quality/speed was not compared (Q5 was removed).
- Multi-turn conversation cache, `STRATA_SPEC_COST`, and reasoning loop recovery were not tested in this report.
- **No A/B of `--kv-resident` off**: this report only compared 32768, 49152, 65536, and 20480. Another public RX 9070 16 GB report ([issue #9032](https://github.com/Niko1221/Strata/issues/9032), Linux/RADV, UD-IQ3_XXS) measured no KV residency as better than 32768 at 96K decode; that combination was not retested here and cannot be ruled out for this configuration.
- No tests above 128K context (262144 / 524288); limited by 32 GB RAM.

## 6. Conclusion

- The biggest gains on this RX 9070 16 GB / 32 GB machine: **`STRATA_HIP_WMMA=1`** (long-prompt prefill 2.6–2.9×), **PLE table on SSD + 18 GiB RAM expert arena** (decode +16–19%, SSD reads reach zero), **`--prefill auto:16384`** (long-prompt prefill +12–15%), and **copy-oriented lookup windows + chain-v5 MTP spec 5 + suffix-draft 4** (short decode about 1.5× the de-optimized baseline; copy-style tasks markedly faster).
- Fully optimized versus de-optimized baseline: short decode 105.1 vs 67.0 tok/s (1.57×), 32K prefill 2948.9 vs 871.5 (3.38×), 80K decode 84.9 vs 59.6 (1.42×).
- The 41-item quality battery stayed at **38/41** for the adopted items that were tested, with the same failures `math-mod`, `math-work`, `instr-short`; no new failures were seen. KV int8 vs fp16 quality was not compared, which is a limitation of this report.
- Results can differ across machines, drivers, and engine versions; do not copy them blindly, especially under AMD/HIP and 16 GB VRAM. The 16K prefill chunk and 386 MiB reserve both carry engine-log warnings/risk notes; stable on this machine does not guarantee safety in every scenario.

## 7. Appendix: key launch method

```bash
# Strata control package Python, launching the server directly with the frozen run config
python serve/server.py --engine strata --config <frozen-config.json> --port 8080
```

Environment:

```text
STRATA_NO_PRESET=1
STRATA_HIP_WMMA=1
STRATA_PIN_BY_NEED=1
```

Key engine arguments from `<frozen-config.json>`:

```text
--pack <pack> --native <trunk40.gguf> --native-dense-gguf <trunk40.gguf>
--ple-gguf <model-shard-2.gguf> --ple-io direct
--expert-profile <learned-profile.bin> --expert-cache auto --ram-experts-gb 18
--prefill auto:16384 --vram-reserve-mib 386 --kv int8 --vision
--max-context 131072 --kv-resident 32768 --mtp-hnorm stream
--suffix-draft 4 --lookup-max-t 16 --lookup-sizes 4,8,12,16
--expert-profile-save <learned-profile.bin> --expert-profile-save-every 5
--mtp <chain-v5-dir> --spec 5 --spec-min-p 0.5
```

