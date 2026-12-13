# Two RTX 5060 Ti 16 GB cards serving Qwen4-35B-A3B

Measured by [@hargray2](https://github.com/hargray2), December 12–13, 2026 (UTC). Single-user, offline coding workloads. **175.1 generated tokens/s** on a short Python implementation and **4,396.1 fresh prompt tokens/s** scanning a ~32.7K-token CI log. These are **different requests**, medians of three, measured with the engine's own timers. Neither is a rate measured at a full 64K or 128K input.

## Machine and serving profile

2× RTX 5060 Ti (16,311 MiB reported each), PCIe Gen5 ×8/×8, Ryzen 7 9700X, 128 GB system RAM, Ubuntu Server 26.04.1, NVIDIA driver 620.70.06. Stock core and memory clocks; 180 W limit per GPU. Source-built native GGUF `strata`, not the packaged `strata-q4-lite` binary. [Engine source](https://github.com/Niko1221/Strata/tree/63b02938d2b3e8cfe8dc7c8570c74c45b8e99047); CUDA 13 toolchain, CMake Release, `STRATA_ENABLE_CUDA=ON`, `STRATA_NATIVE_EXPERTS=ON`, `STRATA_GEOMETRY=q4_lite`, `CMAKE_CUDA_ARCHITECTURES=120-real`.

[Unsloth Qwen4-35B-A3B UD-Q4_K_M, pinned revision](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-Q4_K_M). Two GGUF shards (35.18 GB total). Follow the pinned source's `docs/QWEN4_35B.md` trunk-splitting and `iq_pack.py --compat-bf16` recipe. Uniform 40×256 expert ranking (`make_profile.py --no-base --n-layer 40 --n-expert 256`). Native MTP sidecar built from the original first shard with `qwen4_mtp_rt.py --experts native`; engine confirmed native Q5_K/Q5_K. One sequential client; batch/concurrency throughput not measured. Other system services were not isolated.

## One change at a time

| Configuration, 64K window | Python decode tok/s | Fresh CI-log prefill tok/s |
|---|---:|---:|
| Packaged Balanced, 1 GPU, MTP off | 29.3 | 824.7 |
| Native UD-Q4_K_M, 1 GPU, MTP off | 103.1 | 3,160.1 |
| Native UD-Q4_K_M, 2 GPUs, MTP off | 111.9 | 4,900.4 |

The first comparison changed **both weights/pack and execution path**, and used different physical cards of the same SKU. It isn't an isolated kernel or quantization benchmark. The next comparison used the same native weights with automatic **layer split, not tensor parallelism**. The two-card load occupied ~14.2K and ~13.0K MiB; exact expert residency was not established. The engine/pack change gave the largest improvement; the second card helped prefill much more than decode.

## MTP window sweep, native dual GPU

| MTP / `--spec` | Python decode tok/s | Python wall s | CI-log prefill tok/s | Retrieval wall s | Tool round trip s | Exact tool replies |
|---|---:|---:|---:|---:|---:|---:|
| Off | 109.0 | 2.70 | 4,883.3 | 6.82 | 1.44 | 3/3 |
| 2 | 153.1 | 1.96 | 4,350.4 | 7.60 | 1.43 | 3/3 |
| **3** | **175.1** | **1.73** | **4,396.1** | **7.52** | **1.41** | **3/3** |
| 4 | 175.5 | 1.71 | 4,428.0 | 7.46 | 1.42 | 2/3 |

Off = no MTP sidecar, **not** no speculative decoding: the baseline still used `--spec 2` and reported nonzero draft counts. MTP 3 gained 61% over off on Python but lost ~10% on fresh long input. At MTP 4 one tool reply missed the exact receipt despite cache reuse. With only three trials per cell these correctness counts are observations, not reliable failure probabilities.

Temperature zero, thinking disabled. A warm-up preceded each configuration. Three tagged variations per measured task; zero reported cached input for each first request. Modes ran in order, not randomized. The off run returned HTTP 503 partway through; its retrieval and tool rows use the successful rerun on the restored endpoint. Some off rerun wall times included the local SSH forward; other sweep timings are tower loopback. Absolute TTFT not recorded. `reproduce.py` gives the sweep prompts, output caps, checks and timing definitions. `custom-runs.csv` contains the per-request numbers retained for the sweep; blanks mean not recorded. Rounded values, not synthetic raw engine logs.

## Post-reboot checks and limits

Same stock-clock native MTP 3 profile, confirmed running on both GPUs. SQL generation **170.9 tok/s**, 1.35 s median; **0/3** strict query-only replies. Three diagnostic repeats produced correct SQL when extracted and run in SQLite, but all included unsolicited prose. Fresh 32K log retrieval: **4,400.2 tok/s**, 7.51 s, 3/3 exact. Tool + cached receipt: **1.42 s**, 3/3 exact. These runs used tower loopback. The Python benchmark checked for a function and three assertions, **not** executable correctness. Neither task establishes repository-scale coding quality. Fixed workloads and short, predictable outputs can favor drafting.

Separate clock experiment (not included in headline): both GPUs +240 MHz core, memory stock, 180 W/card. 30 min 5 s, 196 coding/retrieval rounds and 40 tool pairs, all workload checks passed; no new NVIDIA Xid during this test. Medians **177.2 decode / 4,697.7 prefill**. Peak sampled temperature/power: 75°C/171 W and 68°C/158 W. This was a workload test, not a stability certification. Xid faults were observed on the tower outside this test, including at stock clocks; their cause was not determined.

## Separate standard-v1 run (December 13)

Strata Terminal 0.2.29, `strata bench run --suite standard-v1 --url http://127.0.0.1:8080 --track custom`. Existing native Qwen4 server, current draft protocol `strata-qwen38-thinking-v1-draft.1` (Qwen3.8 thinking profile, **not** a Qwen4-specific protocol). Default protocol sampling and output limits, not the custom settings above. Three performance requests per size. The runner marked the run complete, but **all nine performance outputs hit their length cap**, so TTFT is not time to a completed visible answer. Sanity: **10/12**, instruction 3/4, retrieval 3/4, tool calls 4/4. No concurrent stage. [`standard-v1-public.json`](standard-v1-public.json) contains the per-request token counts, timings, and the runner's aggregate metrics, with local metadata omitted.

| Protocol case | Prefill tok/s | Decode tok/s | TTFT s | Total s |
|---|---:|---:|---:|---:|
| short | 263.6 | 154.9 | 0.19 | 3.47 |
| prompt-4k | 2,796.2 | 146.3 | 1.47 | 4.96 |
| prompt-16k | 3,805.1 | 137.8 | 4.32 | 8.02 |

For the native run, replace `/BENCH` in `launch-example.json` with the local benchmark folder. Build the MTP pack with `python src/terminal/tools/qwen4_mtp_rt.py --gguf weights/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf --out mtp-rt --experts native`. Serve with `PYTHONPATH=src/terminal CUDA_DEVICE_ORDER=PCI_BUS_ID python -m serve.server --engine strata --config launch-example.json --host 127.0.0.1 --port 8080 --offline`. On the off arm remove `--mtp` and its argument and set `--spec 2`; for single-card testing remove `layer_split` and select one GPU. Model loading is outside the timings. Run `python reproduce.py` once per arm. Values in `custom-runs.csv` are sorted by mode, job and run; tool wall time covers both HTTP requests.
