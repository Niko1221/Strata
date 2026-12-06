# Qwen4-35B-A3B on a 16 GiB RTX 5080 under Windows

Measured December 5, 2026. Increasing Ultra's expert-swap budget from 64 to 512 cut a 640-token coding response from 23.47 to 12.98 seconds. A 5,939-token lookup with an eight-token answer took 5.03 seconds, up from 4.02. On UD-Q4_K_XL, a calibrated expert profile combined with moving the CPU host thread improved six-prompt median decode by about 3%. These are single-client comparisons against previously tuned configurations on the same release.

[Single-GPU follow-up: Q4 and Q8 affinity, draft settings, exact-format quality and shared-prefix reuse](single-gpu/README.md).

## Machine and method

- Ryzen 9 9950X3D, 16 physical cores, 32 logical processors, 61.6 GiB visible RAM. RTX 5080 on PCIe Gen5 x8. The installed RTX 3060 was disabled for these runs.
- Windows build 26300, NVIDIA driver 621.47. The released Windows q4_lite CUDA 13.0 package identifies itself as 0.1.75.1, commit `ecd2427a19c2`. GGUF used `strata.exe` and Ultra used `strata-q4-lite.exe`. Both used 131,072 context and int8 KV. GGUF vision was enabled. Ultra served text.
- The profile export shows settings before launcher translation. The log excerpt includes the final effective commands with local paths reduced to basenames. Each configuration started through Desktop. Requests ran serially after the engine became ready. The adaptive expert cache could evolve between prompts. Ultra's swap-budget trials each started from the same 9,210-token usage-history snapshot (SHA-256 `3caee3c5af85ada3d1c9d876d22520a8bda059a5334bc92b4b07249eac7af28d`). That history is machine-specific. The engine's startup probe is outside the timings.
- Temperature 0, seed 41. The four-prompt suite, five held-out prompts and six GGUF prompts requested reasoning off. The two default-reasoning requests and the longer Desktop generation checks used the installed high effort. The final Desktop lookup requested reasoning off. Decode rates come from engine timings. Wall time covers the whole non-streaming request and includes prefill. Capped responses count generated reasoning tokens.
- [Exact user prompts and output caps](prompts.json), [per-request timings](requests.csv), [sanitized profile settings](profiles.json), and [engine log excerpts](engine-log-excerpt.txt). The CSV records each suite in measurement order. Empty fields denote unrecorded values. `cached` counts reused prompt tokens. No request in the three GGUF confirmation runs or final Desktop checks reused any. These custom workloads have no standard-suite score.

## UD-Q4_K_XL GGUF

The baseline used the uniform 40-by-256 expert ranking, 15 CPU workers, MTP depth 4, prefill 8192, KV resident 32768 and a 1024 MiB reserve. For the candidate, set `--host-core last` and supply the calibrated ranking with `--expert-profile FILE`. The log placed the host on logical processor 30. The cache held roughly 4,350 of 10,240 experts.

| Consecutive benchmark runs | Median generated tokens/s | Six requests, seconds |
|---|---:|---:|
| Calibrated + CPU 30 | 200.10 | 7.907 |
| Previous profile | 193.85 | 8.032 |
| Calibrated + CPU 30 | 199.75 | 7.736 |

Each line is a separate launch. After the four-prompt and held-out suites, each launch ran the three `six` prompts followed by the three `six-mixed` prompts, 192 output tokens each. The two changes were confirmed together. The calibrated ranking by itself cut the first code prompt's prefill from 162-174 ms to 120-127 ms across two launches per setting. The six-request comparison cannot separate the individual contributions.

To reconstruct the calibrated profile, read `sq.expert_profile_strp` from the matching native Ultra artifact. Skip its eight-byte magic/count header. Stable-sort its 10,240 little-endian `<HHffI` records descending by the first float. Write the GGUF STRP header (magic, then five uint32 values 1, 40, 256, 10240, 10240), the sorted uint16 layer/expert pairs, then the int32 inverse rank at each `layer * 256 + expert`. The measured file had SHA-256 `a631681cc112b6b8e7c53f8558b5026855ca9c06a16d83c4ae313053a781667d`. This experiment used both artifacts from the same model family.

## Native Ultra

MTP off, chunk 1536, VRAM reserve 512 MiB. The engine reported 4,234 experts in VRAM and 6,006 in pinned host memory. The swap budget controls how many hot and cold experts may exchange places per rebalancing round. Larger budgets help when generation continues long enough to reuse the newly resident experts. Prompt processing also incurs the transfers.

| Swap budget | Four requests, s | Five held-out requests, s | Two default-reasoning requests, s | 3,008-token retrieval, s |
|---:|---:|---:|---:|---:|
| 64 | 20.61 | 26.80 | 22.17 | 2.031 |
| 8 | 20.45 | 26.97 | 22.69 | 1.875 |
| 128 | 20.17 | 24.12 | 18.48 | 2.343 |
| 256 | 19.17 | 22.70 | 16.20 | 2.672 |
| 512 | 19.08 | 21.20 | 15.30 | 2.984 |
| 1024 | 19.58 | 20.77 | 15.48 | 3.047 |

The first three timing columns are sums within one launch for the `four`, `held-out` and `default` suites, in that order. The retrieval column is one request within the first column. Each budget had one full sweep. For budgets with an additional four-prompt run the table shows the full sweep. The combined eleven-request time fell from 69.58 s at 64 to 55.58 s at 512. The 1,024 budget was slightly faster on the five held-out requests. The eight-swap budget had the fastest 3,008-token retrieval.

### Fresh Desktop check

Each row below represents one request. Restart at each budget and send the three prompts in order. With 512 swaps the two long generations were 45% and 42% shorter in wall time. The lookup was 25% slower. All three lookup runs returned the expected code.

| Swap budget | Request | Prompt tokens | Output tokens | Seconds | Generated tokens/s |
|---:|---|---:|---:|---:|---:|
| 64 | long-code | 54 | 640 | 23.469 | 27.9 |
| 64 | translation | 41 | 300 | 10.469 | 29.8 |
| 64 | lookup | 5939 | 8 | 4.015 | 34.4 |
| 256 | long-code | 54 | 640 | 14.344 | 46.2 |
| 256 | translation | 41 | 300 | 6.656 | 49.0 |
| 256 | lookup | 5939 | 8 | 5.062 | 27.2 |
| 512 | long-code | 54 | 640 | 12.984 | 51.3 |
| 512 | translation | 41 | 300 | 6.110 | 54.3 |
| 512 | lookup | 5939 | 8 | 5.031 | 21.4 |

## Other trials and limits

- On native Ultra, fusion took 26.98 s for the four prompts versus 20.61-20.64 s at baseline. Programmatic dependent launch and one-stream execution took 20.61 s and 20.72 s. With native MTP the effective depth-4 run took 36.66 s. In the CSV `native-mtp4` requested depth 4 but the launcher appended depth 2. Only `native-depth4` verified an effective depth of 4.
- The GGUF trial with a 71,430-token multiscript draft vocabulary and four-bit draft head missed the held-out checksum within its output cap. Another trial (depth 5, minimum probability 0.7) missed the arithmetic check within its cap. Those sweeps stopped at the failed assertion. The CSV contains the timings retained before each failure.
- The released GGUF binary rejected the matching RadixArk Qwen4 DFlash2 pack at startup, even with 11,781 MiB free and a supplied vocabulary. The log names a Flash-Next shape requirement. The result applies to this binary. [Drafter revision](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/tree/cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7)
- Desktop answer and GGUF image-color smoke checks passed on the selected configurations. Output equality, general quality, time to first streamed token, concurrent clients, other hardware and a 131,072-token prompt were outside this study. Per-request power, clocks, background load and storage activity were unrecorded. The small GGUF gain deserves replication across CPUs and workloads.

## Proposed launcher change

Expose an explicitly configured `--usage-swaps N` on supported native Qwen4 engines. Desktop retained the argument in the model profile but the native command omitted it until Control forwarded the flag. After that change, a fresh Desktop load included `--usage-swaps 512` and completed the requests above. An unset profile should continue to use the engine's default of 64. A launcher test should exercise both the explicit value and the unset case, with capability gating for older engines that reject the argument. The retrieval regression argues for keeping this a per-profile choice.

The GGUF measurements also support testing calibrated rankings and CPU affinity independently on another machine before recommending either by default. Related experiments cover [expert-profile ranking](https://github.com/Niko1221/Strata/pull/8213) and [other SM120 Qwen4 work](https://github.com/Niko1221/Strata/issues/8058).
