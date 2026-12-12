# Community benchmark: RTX 5060 Laptop 8 GB, 32 GB RAM, Linux (CachyOS), Qwen4-35B-A3B GSQ-RCO-IQ3_XXS

Measured on 2026-12-12 by `@ensevengg`, with help from an AI agent (Claude Code), which ran the commands and drafted this page.

Three runs of `strata bench run` with the **draft** protocol `strata-qwen38-thinking-v1-draft.1`. The protocol's profile is for
Qwen3.8-Flash-Next. These runs use Qwen4-35B-A3B, so they are community pilot data, not an approved standard result.

**Main limits:** one laptop, one model file, one day. The GPU reached 87 to 89 °C in every run and its clock dropped. Each run has
three repetitions per prompt size, and the ranges of the compared setups overlap.

## Hardware and software

- GPU: NVIDIA GeForce RTX 5060 Laptop GPU, 8 GB (8,151 MiB), `sm_120`; PCIe 4.0 x8 under load; 94 W cap shown by `nvidia-smi`
- CPU: AMD Ryzen 7 8745HX (8 cores, 16 threads)
- RAM: 2x 16 GB DDR5 running at 5200 MT/s (30.6 GiB usable)
- Storage of the model files: WD_BLACK SN7100 4 TB NVMe
- OS: CachyOS, kernel 7.3.8-1-cachyos, KDE Plasma on Wayland; driver 620.85.02
- Strata 0.2.29 (Terminal 0.1.78), release engine `strata-q4-lite` 0.1.77, `linux-x86_64-cuda-cuda13`
- Power: plugged in, `performance` power profile
- Background: T3 Code with an idle agent session (about 2 GB of RAM), opencode (idle), the KDE desktop

## Model and configuration

- Model: `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`, GSQ-RCO-IQ3_XXS, as installed by `strata launch` 0.2.29 (the revision this release pins is
  `57c1c9fe6aeb68330d48cbe970f17e514896ba88`)
- PLE table (shard 2): `unsloth/Qwen4-35B-A3B-GGUF`, `UD-Q6_K_XL` shard 2, revision `85a51187d937d87d799be9a10fa30732ee31432c`
- Context 131,072 tokens, KV int8, 16,384 cells per layer in video memory, prefill 4096, one request at a time

Default (`default-run1`, `default-run2`): MTP drafter, pictures on (the picture reader runs on the CPU)

```sh
strata launch --family qwen4-35b-a3b --model gsq-rco-iq3_xxs --context 128k --yes --no-tui
```

DFlash2 (`dflash2`): DFlash2 drafter, pictures off

```sh
strata launch --family qwen4-35b-a3b --model gsq-rco-iq3_xxs --context 128k \
  --vision off --drafting dflash2 --set kv-resident=16384 --set prefill=4096 --yes --no-tui
```

The two `--set` values equal what setup chose by default here. The real differences are the drafter and pictures on or off.
`config.json` does not hold the engine's options, because the server was already running. They are on the `engine started` line of
each `engine.log`.

## Method

Each run used a newly loaded engine over loopback HTTP: `strata bench run --url http://127.0.0.1:8080`. Order: `default-run1`, `dflash2`,
`default-run2`. The GPU was at 56 to 58 °C when each run started. The optional concurrency stage was not run. Model loading is not
in the times. `gpu-telemetry.csv` is `nvidia-smi` sampled every 2 seconds.

## Results

Median (min-max) of three repetitions, 512-token output cap, thinking on.

| Run | Case | Prompt tok/s | Decode tok/s | TTFT s |
| --- | --- | --- | --- | --- |
| default-run1 | short | n/a | 103.7 (102.5-109.8) | 0.33 (0.30-0.57) |
| default-run2 | short | n/a | 113.6 (104.7-123.5) | 0.32 (0.25-0.39) |
| dflash2 | short | n/a | 139.2 (114.3-143.8) | 0.43 (0.30-0.47) |
| default-run1 | 4K | 2209.9 (1890.4-2232.0) | 99.3 (95.5-101.7) | 1.86 (1.84-2.17) |
| default-run2 | 4K | 2245.3 (1952.9-2580.0) | 107.5 (97.3-112.7) | 1.83 (1.60-2.11) |
| dflash2 | 4K | 2347.1 (2013.6-2524.2) | 109.1 (98.5-118.4) | 1.75 (1.63-2.04) |
| default-run1 | 16K | 2162.0 (1932.7-2477.4) | 96.6 (88.7-107.6) | 7.60 (6.63-8.49) |
| default-run2 | 16K | 2227.3 (2010.0-2647.9) | 103.2 (95.8-109.3) | 7.37 (6.20-8.16) |
| dflash2 | 16K | 2336.0 (2057.3-2685.2) | 119.8 (99.0-135.1) | 7.03 (6.12-7.98) |

All 21 required requests finished in every run; none failed or was skipped. All nine performance requests of each run reached the
512-token cap.

Against `default-run2`, the run with the same PCIe reading (next section), the DFlash2 run's median decode speed was 23% higher on the
short prompt, 1.5% higher at 4K and 16% higher at 16K. The ranges overlap in all three cases. Two things changed at once, so this does
not show how much came from the drafter and how much from turning pictures off.

## What else we saw

**The PCIe probe read 5.8 GB/s once and 14.4 GB/s twice.** The engine measures the link at start and sets itself up from the result:

| Run | Probe samples, GB/s | `pcie_frac` in `/metrics` | Expert slots |
| --- | --- | --- | ---: |
| default-run1 | 3.6, 3.6, 3.6, 5.8 | 0.10 | 2357 |
| dflash2 | 3.7, 4.1, 14.4, 14.4 | 0.25 | 2629 |
| default-run2 | 14.4, 14.4, 14.4, 14.4 | 0.25 | 2583 |

`default-run1` and `default-run2` used the same command. The second was 7 to 10% faster in median decode speed. This laptop's link
idles at PCIe gen 1 and runs at gen 4 under load, so the probe may have run before the link sped up. That cause is not confirmed, and
two runs do not prove the low reading caused the speed difference.

**Heat.** The clock was near 2,690 MHz early in the runs and often 1,600 to 2,200 MHz later, at 83 to 89 °C. In every run the third 4K
and 16K repetitions read the prompt more slowly than the first.

## Correctness and limitations

| Run | Passed | Not passed |
| --- | ---: | --- |
| default-run1 | 10 of 12 | I2, R4 |
| dflash2 | 9 of 12 | I2, R3, R4 |
| default-run2 | 8 of 12 | I1, I2, R3, R4 |

Tool calls passed 4 of 4 in every run. All misses but one are about format: the value was right, but the answer was
inside a Markdown code block (I1, I2, R4) or in bold (R3). The exception is R4 in `dflash2`, which had the wrong JSON structure. The
protocol counts all of these as failures. Every answer is in `outputs.jsonl`.

Not tested: other contexts or quantizations, long prompts past 16K, parallel requests, picture input, DFlash2 with pictures on, MTP with
pictures off, long sessions, battery power, Windows on this machine.

## Files

Each of [default-run1](default-run1/README.md), [dflash2](dflash2/README.md) and [default-run2](default-run2/README.md) holds the runner's
unchanged output, plus `engine.log` (that start only, with the home folder replaced) and `gpu-telemetry.csv`.
