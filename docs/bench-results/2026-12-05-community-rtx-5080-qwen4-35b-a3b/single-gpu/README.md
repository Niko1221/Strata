# Single-GPU Qwen4 tuning on Windows

Windows, Ryzen 9 9950X3D, RTX 5080 16 GB, Strata Qwen4 CUDA 13 engine 0.1.75.1. Q4 and Q8 used their existing UD GGUF weights, 131,072-token context, int8 KV, calibrated expert ranking and MTP. The RTX 3060 was off.

This follow-up used custom workloads. The baseline and candidates ran locally on the same hardware and engine. Both builds used prefill 8192, a 32768-cell resident KV window and a 1024 MiB VRAM reserve. The baseline used `--host-core last`. MTP depth was 4 on Q4 and 3 on Q8. The Q8 candidate used `--host-core first --pool-cores 2,4,6,8,10,12,14`.

## Engine measurements

Each launch served four fresh prompts in a fixed order with zero cached tokens and seed 41. The suite generated 240 code tokens, 192 English prose tokens, an eight-token checksum and 160 French tokens. Timings include prompt processing and exclude load time. The held-out suite used a different code task, French prose, Ukrainian translation and a longer lookup. Both retrieval checks required the correct marker.

| Model and configuration | Four original requests, median s | Four held-out requests, median s | Correct content / 44 | Correct content and format / 44 |
|---|---:|---:|---:|---:|
| Q4 baseline | 4.281 | 3.476 | 40 | 22 |
| Q4 vocab-q4 | 4.172 | 3.711 | 40 | 21 |
| Q8 baseline | 7.187 | 5.789 | 39 | 20 |
| Q8 lower-ccd | 6.937 | 5.765 | 40 | 23 |

The selected Q8 profile pins the host thread to logical CPU 0 and seven expert workers to logical CPUs 2, 4, 6, 8, 10, 12 and 14. The held-out change was small relative to run-to-run variation. An earlier run of the saved Q8 profile scored 41/44, and the fresh baseline scored 39/44. One-run differences of a question or two provide little evidence of a reasoning improvement.

The Q4 finalist gave the MTP drafter the 40,282-token base tier from Basalt and Q4 draft-head/projection weights. Strata reported 44.3 MiB read per draft-head step versus 64.5 MiB for that vocabulary at its original precision. The finalist lost time on the multilingual held-out suite. The original Q4 profile remains the default. Basalt uses two vocabulary tiers dynamically. These Strata trials used fixed subsets, either the base tier alone or the complete list.

### All speed trials

| Model | Setting | Per-launch four-request time, s |
|---|---|---|
| Q4 | base | 4.172, 4.109, 4.328, 4.344, 4.281 |
| Q4 | table | 4.281 |
| Q4 | mapped | 4.250 |
| Q4 | chain | 4.110, 4.172, 4.250 |
| Q4 | fetch | 4.250 |
| Q4 | workers | 4.156 |
| Q8 | base | 7.187, 6.952, 7.328, 7.156, 7.219 |
| Q8 | mapped | 7.156 |
| Q8 | chain | 7.188 |
| Q8 | draft | 7.094 |
| Q8 | fetch | 7.453 |
| Q8 | workers | 6.907, 7.125, 7.000 |
| Q4 | vocab-base | 4.125 |
| Q4 | vocab-all | 4.328 |
| Q4 | vocab-q4 | 4.047, 4.172, 4.188 |
| Q4 | ram | 4.172 |
| Q4 | draft | 4.157 |
| Q4 | vocab-q4+workers | 4.187 |
| Q8 | vocab-base | 7.141 |
| Q8 | vocab-all | 7.281 |
| Q8 | vocab-q4 | 7.000 |
| Q8 | upper-ccd | 7.031 |
| Q8 | lower-ccd | 6.890, 6.937, 7.031 |
| Q8 | vocab-q4+lower-ccd | 7.204 |

Labels in the raw data come from the benchmark scripts. Table means Q4 with the matching higher-precision n-gram shard. Mapped and ram select PLE I/O. Chain sets lookup-chain to 3. Fetch sends 45% of misses over PCIe. Draft uses Q4 MTP projections. Workers requests eight expert workers. Upper and lower CCD pin workers to separate halves of this CPU. Vocab-base and vocab-all use 40,282 and 106,056 IDs. Vocab-q4 adds four-bit draft head and projections to the base subset. The runtime already chose RAM residency for the ordinary Q4 PLE table on this PC.

## Request-level quality

The same 20 custom tasks and 24 MMLU-Pro sample questions used the existing content and strict-format graders. The controls used high reasoning effort and ordinary user messages. The Q8 control here used the selected CPU placement. A correct answer in the wrong format counted only toward content. Each response had a 2,048-token cap and temperature zero. The format variants used a system instruction to honor explicit output formats and were run once per item. Ten new tasks were scored by exact answer or parsed JSON. These are small local comparisons.

| Profile | Correct / 44 | Correct and formatted / 44 | Median s | Token-limit finishes | Novel exact answers / 10 |
|---|---:|---:|---:|---:|---:|
| Q4, control | 40 | 22 | 0.86 | 0 | 3 |
| Q4, high | 39 | 39 | 0.95 | 0 | 10 |
| Q4, low | 41 | 41 | 0.62 | 0 | 10 |
| Q8, control | 40 | 23 | 1.53 | 0 | 3 |
| Q8, high | 41 | 41 | 1.43 | 0 | 9 |
| Q8, low | 39 | 39 | 1.08 | 0 | 10 |

The Q4 higher-precision table returned 40/44 content and 21/44 strict versus the standard Q4 run at 40/44 and 22/44. Both missed the same four content items.

## Shared-document test

Four separate questions used the same register as the first system message. Each block began with a fresh engine launch. The unpinned and pinned runs alternated in A/B/B/A order. The pinned request used strata_prefix with messages set to 1.

| Q8 request mode | First request times, s | Median follow-up, s | Median reused follow-up tokens | Exact answers |
|---|---:|---:|---:|---:|
| Default | 1.51, 1.53 | 1.507 | 0 | 8/8 |
| Pinned | 1.67, 1.69 | 0.274 | 7952 | 8/8 |

## Using the request presets

[Q4 exact output](Q4-exact-output.json) and [Q8 exact output](Q8-exact-output.json) are complete request bodies for the local OpenAI-compatible chat completions endpoint. Load the matching model and replace the example user message. The Q4 preset uses low reasoning effort and the Q8 preset uses high. These instructions apply only to requests that use them.

[Shared-document Q8](Q8-shared-document.json) marks the first system message as a reusable prefix. Put the stable reference document in that message and change the user question. The test used trusted synthetic records, about 8K tokens per prompt; the small sample request illustrates the field layout. Source documents from untrusted parties belong in a user message, and the explicit prefix should cover the shared messages in order.

## Implementation and reproduction

The generic Control launcher stripped draft-head options before attaching the CUDA Qwen4 MTP sidecar. The local adapter now forwards explicit draft-head vocabulary and precision for that sidecar. Engine argument tests covered MTP on, off and default, and the real launches confirmed the selected vocabulary sizes. The draft-head measurements used that local change. The upstream follow-up would be to preserve explicit `--mtp-q4` and `--mtp-draft-vocab` when CUDA GGUF attaches its Qwen4 MTP layer. An earlier failed launch exposed the DFlash2 shape mismatch discussed below. The downloaded Basalt list was converted to checked little-endian 32-bit token IDs.

The earlier DFlash2 startup failure is reproducible from the loader and kernel geometry. The installed Strata loader expects hidden size 2560, 32 query heads and eight KV heads. The Qwen4 drafter uses 2048, 16 and two respectively. Its grouped-attention kernels need a compatible implementation before this drafter can be benchmarked in Strata.

[Basalt Qwen4](https://github.com/jesdga95/basalt/blob/v0.7.0/docs/models/qwen4-35b-a3b.md) · [Basalt token list](https://github.com/jesdga95/basalt/blob/v0.7.0/data/draft-vocab/qwen4-mtp.txt) · [llama.cpp speculative decoding](https://github.com/ggml-org/llama.cpp/blob/master/docs/speculative.md) · [Qwen4 DFlash2 dimensions](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/blob/main/config.json)

## Evidence and reproduction

[Per-request speed data](speed.csv) includes every timed request, in execution order within each suite. Sum each four-request launch before taking the median. [Quality scores](quality.csv) records the content and format grades per item. [Prefix requests](prefix.csv) records first-request cost and reused tokens. Timings use seconds for wall time and milliseconds for prompt processing. Quality results are exploratory and apply to these tasks.

[Prompts and settings](workloads.json) supplies both speed suites, the document register, the 20 custom tasks, the ten additional format checks and the public MMLU-Pro item IDs. For MMLU-Pro, render the question and lettered options in their original order with the final instruction included in the manifest. Use an OpenAI-compatible chat-completions request, seed 41, temperature zero and one request at a time. For prefix tests, issue four different user questions against the identical leading system message, in the order supplied. Basalt's draft vocabulary was converted to little-endian 32-bit token IDs. These runs used the upstream list and the local Strata engine. [MMLU-Pro dataset revision](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro/tree/b189ec765aa7ed75c8acfea42df31fdae71f97be)
