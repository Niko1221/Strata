# RTX 4080 Laptop and Thunderbolt RTX 3090 in both orders

Measured by @jordicor on December 13, 2026 for the unequal NVIDIA pair in [TEST_REQUESTS.md](https://github.com/Niko1221/Strata/blob/68d642db54d4e41054f74ff09d9d173dbcaa446d/docs/TEST_REQUESTS.md).

**Both GPU orders worked.** With `--layer-split auto` and 4 GiB reserved on the display GPU, I got the same split twice per order. Raising only the requested display reserve to 6 GiB changed both splits. With the 4080 first, it ran 24 layers at 4 GiB and 18 at 6 GiB. With the 4080 last, it ran 17 and 9 respectively.

## Check the evidence without a GPU

Run this from the report directory with Python 3.12 and its standard library.

```sh
python measure.py --verify benchmark-results.json
```

[The data](benchmark-results.json) include the launch flags, actual engine arguments with relative paths, CUDA order, split logs, timing lines, all responses, and sampled memory minima. [The script](measure.py) includes the exact requests. The offline check recomputes request hashes, layer coverage, rates and medians from the shared data. The reported memory minima come from local samples. Reproducing the hardware result requires the two cards.

## Main comparison with 4 GiB reserved on the display GPU

| Order | First stage | Last stage with head and draft | Expert slots, first + last | Minimum free on display |
| --- | --- | --- | --- | ---: |
| A | 4080 Laptop, layers 0–23 | 3090, layers 24–39 | 724 + 3,361 | 6,869 MiB |
| B | 3090, layers 0–22 | 4080 Laptop, layers 23–39 | 722 + 3,287 | 3,433 MiB |

With `CUDA_DEVICE_ORDER=PCI_BUS_ID`, the engine saw `CUDA_VISIBLE_DEVICES=0,1` in A and `1,0` in B. I checked the physical devices by PCI bus ID and the 40-layer coverage against the engine logs.

**These are constrained results.** To protect Windows commit headroom, I requested 4,096 MiB of reserve on the 4080 and 16,384 MiB on the 3090 in both orders. That leaves about 8 GiB per card on paper, before other allocations. Actual free memory differed because the 4080 drove the desktop. The engine loaded dense weights for each stage only. The reserves affect placement and do not guarantee a free VRAM floor. Order B dipped below the requested 4,096 MiB. The table shows actual cache slots despite the fixed `--expert-cache 512` setting.

## Request timings

Medians across six requests per row, three in each of two launches. All repetitions count. Ranges show the minimum and maximum.

| Order | Input tokens | Prompt tok/s | Decode tok/s | First text, s (range) | Total, s (range) |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 57 | 35.55 | 41.50 | 1.68 (1.60–3.08) | 3.29 (3.19–7.88) |
| B | 57 | 48.65 | 45.75 | 1.25 (1.22–1.38) | 2.75 (2.68–4.47) |
| A | 1,301 | 742.90 | 61.50 | 1.82 (1.72–4.22) | 2.92 (2.76–5.44) |
| B | 1,301 | 405.75 | 64.00 | 3.31 (2.91–4.41) | 4.43 (3.98–5.62) |

### Individual launches in execution order

Timings are per-launch medians. Memory minima include startup through shutdown. JSON summaries use [median, minimum, maximum]. Telemetry arrays always list the physical 4080 first.

| Launch | Ready, s | First text, 57 / 1,301 tokens, s | Prompt tok/s, 57 / 1,301 | Free VRAM, 4080 / 3090, MiB | Available RAM / commit headroom, MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| A1 | 48.45 | 1.68 / 1.91 | 35.6 / 706.2 | 6,869 / 17,055 | 9,586 / 6,775 |
| B1 | 34.41 | 1.27 / 3.66 | 47.0 / 360.7 | 3,433 / 20,593 | 9,895 / 6,900 |
| B2 | 34.58 | 1.22 / 2.93 | 48.7 / 456.1 | 3,436 / 20,593 | 9,472 / 6,907 |
| A2 | 35.19 | 1.67 / 1.72 | 35.5 / 784.9 | 7,206 / 17,055 | 9,553 / 7,028 |

The first 1,301-token request took 4.22 s to first text on A1 and 3.66 s on B1. On the second block it took 4.41 s on B2 and 3.42 s on A2. Neither order won both first requests. A had lower latency on all four subsequent long inputs than B did on its four. Across the last two pairs per launch, median time to first text for that input was 1.73 s on A and 2.94 s on B. Zero prompt tokens were reused. The adaptive expert cache and OS file cache could still warm up. These runs do not predict the latency of a new document.

## Separate check with 6 GiB reserved on the display GPU

The four main launches had similar nominal budgets for the two GPUs. To test a larger imbalance, I raised only the 4080 reserve to 6,144 MiB, leaving about 6 vs 8 GiB before other allocations. I ran A6 followed by B6, one fresh launch each. Use the A command with `--set vram-reserve-mib=6144` or the B command with `--set vram-reserve-later-mib=6144`. Keep the 3090 reserve at 16,384 MiB. Use new output directories. The 4080 had about 400 MiB more free before these launches than before the first block, so this is a sensitivity check.

| Run | First stage / last stage | Expert slots, first + last | Minimum free on display | First text, 57 / 1,301 tokens, s | Total, 57 / 1,301 tokens, s |
| --- | --- | ---: | ---: | ---: | ---: |
| A6 | 4080 0–17 / 3090 18–39 | 716 + 2,975 | 7,705 MiB | 1.24 / 2.53 | 2.30 / 3.32 |
| B6 | 3090 0–30 / 4080 31–39 | 716 + 2,096 | 5,814 MiB | 1.78 / 5.75 | 3.95 / 7.24 |

Both rows show medians of three requests per size, separate from the four main launches. The short-input ordering reversed here. This single pair cannot establish an optimal reserve.

## Hardware and software

- Windows 11 Pro build 26300, NVIDIA driver 617.42, Core i9-14900HX, 2 × 16 GiB DDR5 at 5600 MT/s, internal WD PC SN560 NVMe for all weights. The display stayed active. Background load and clock speeds varied.
- RTX 4080 Laptop 12 GiB, PCIe 4.0 ×8, and RTX 3090 24 GiB over Thunderbolt, PCIe 3.0 ×4. These were the highest link states observed. Engine host-to-device probes reported 12.8 and 2.4 GB/s respectively. CUDA peer access was unavailable in both directions. The 3090 reported a 370 W power limit. The laptop limit was unavailable.
- Unmodified Terminal [`68d642d`](https://github.com/Niko1221/Strata/tree/68d642db54d4e41054f74ff09d9d173dbcaa446d) with the matching packaged GGUF tools, Python 3.12.15 and the released NVIDIA `strata.exe` from the q4_lite component 0.1.79, build `bda530469671+cuda13.0`.
- [Pinned Qwen4-35B-A3B Compact v3 inputs](https://github.com/Niko1221/Strata/blob/68d642db54d4e41054f74ff09d9d173dbcaa446d/terminal/strata_control/qwen4_family.py) from `strata-engine/Qwen4-35B-A3B-Strata`, PLE Q4 and MTP. The JSON records SHA-256 hashes. No Vision weights in the test directory. No loop adapter, calibration run, or speed projection.

## Reproduction

Use an isolated profile. I set `STRATA_QWEN4_ON_MAIN=1` and called Terminal’s `setup.qwen4_main_prepare_if_needed` on the text-only Compact profile, with HF tokenizer files under `tokenizer/` next to the weights. I reused the resulting `Compact.gguf`, Q4S v6 pack, ranked profile and MTP runtime. The converter took 233.49 s (236.61 s including its launch and checks) outside the timed launches. A setup attempt had stopped before inference because the Terminal-only source copy lacked `strata-gguf-py`. I added the bundled copy from the matching release.

Start from that **converted main-engine profile**. Check your GPU indexes and memory headroom first. These roles set `gpu_order=as_given` and retain `layer_split=auto`. Here `strata` stands for `python -B -s terminal/strata.py`.

```sh
# A
strata launch --family qwen4-35b-a3b --model Compact --context 8192 --kv int8 --parallel 1 --vision off --mtp auto --ple q4 --effort off --gpu-roles 0=helper,1=main --access local --port 18971 --no-tui --yes --set vram-reserve-mib=4096 --set vram-reserve-later-mib=16384 --set expert-cache=512 --set prefill=512 --set conversation-cache-mib=0
python measure.py 18971 A1
strata launch --stop

# B
strata launch --family qwen4-35b-a3b --model Compact --context 8192 --kv int8 --parallel 1 --vision off --mtp auto --ple q4 --effort off --gpu-roles 1=helper,0=main --access local --port 18972 --no-tui --yes --set vram-reserve-mib=16384 --set vram-reserve-later-mib=4096 --set expert-cache=512 --set prefill=512 --set conversation-cache-mib=0
python measure.py 18972 B1
strata launch --stop
```

Repeat B then A with new output directories B2 and A2. Each fresh server ran its own readiness check, one `OK` control outside the summary, then three alternating short/long pairs. I did not flush the OS file cache. The script replays the HTTP requests only. It writes local raw responses and metrics. It uses the same payloads and timing method with added checks for replay failures. Review the raw files before sharing.

On all six launches a separate Windows supervisor capped the engine working set at 12 GiB after readiness and before the control. This cap can affect file-backed reads. Paging was not measured. The supervisor sampled about once per second. Its stop thresholds were 2 GiB free display VRAM, 2 GiB available RAM and 4 GiB commit headroom. No safety stop, engine restart, driver recovery or WHEA event occurred. All trial processes and ports were released.

## Interpretation

- Streaming chat completions, temperature 0, reasoning off, output cap 80, 15 pool workers. Engine logs provided fresh prompt and generated token rates, cross-checked against `/metrics`. The client timed from request submission to the first nonempty answer delta and to `[DONE]`, excluding startup. No prefix reuse across the 24 main and 12 additional measured requests.
- Both prompts ask for the integers 1 through 20. The longer one also contains a synthetic inventory. All 36 returned the exact expected list after trimming whitespace, 70 generated tokens each. MTP accepted 34 of 35 proposals every time. This predictable output favors speculation, so these decode rates say little about open-ended chat.
- There were two main launches and one extra launch per order. Requests within a launch share cache history. The comparison changes stage placement and cache allocation together. It does not isolate a Thunderbolt penalty or establish that either order is universally faster. No single-card baseline, default reserves, vision, large context sweep, throughput under concurrency or extended soak was tested.
