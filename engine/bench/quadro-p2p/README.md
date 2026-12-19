# Qwen4 on two Quadro GPUs with a 16 MiB peer buffer

**Experimental CUDA build, December 13, 2026.** The base is Strata `68d642db54d4e41054f74ff09d9d173dbcaa446d` (engine 0.1.79). Normal builds remain unchanged. [The patch](handoff.patch) and [window.hpp](window.hpp) contain the tested changes. [Results](results.json) and [100 measured requests](requests.csv) accompany this report.
See the [4,000-token follow-up and replay scripts](../../../docs/bench-results/2026-12-13-community-quadro-p2p/README.md) for sustained generation on stock NVIDIA at 37.9 tokens/s.


With the same peer build, nvdriver generated chat responses faster at the median. Stock NVIDIA processed prompts faster and saved 51.475 seconds on the source archive.

## Same binary with direct GPU transfers

Both driver stacks ran the identical executable with a 16 MiB peer window. The logs confirmed peer VRAM for both prompt processing and generation in all three stock phases. The data files label these runs stock_p2p and experimental_p2p respectively.

| Measurement | Stock NVIDIA | nvdriver |
|---|---:|---:|
| Median chat generation, tokens/s | 41.5 | 56.4 |
| Median chat total, seconds | 3.042 | 2.356 |
| 4K prompt, tokens/s | 1,165.1 | 1,137.1 |
| 16K prompt, tokens/s | 2,062.6 | 1,853.7 |
| Repeated 130K prompt, tokens/s | 2,277.9 | 2,214.7 |
| Repeated 130K generation, tokens/s | 36.9 | 43.2 |
| Repeated 130K total, seconds | 59.928 | 61.154 |
| Code archive prompt, tokens/s | 274.8 | 248.3 |
| Code archive generation, tokens/s | 87.6 | 46.8 |
| Code archive total, seconds | 474.848 | 526.323 |

Both stacks retrieved all five records on each long input with zero reused tokens. Each long test ran once per stack. Chat ranged from 22.6 to 125.8 tokens/s on stock and 25.8 to 108.6 on nvdriver. Draft token counts varied across runs. The driver libraries differed too, so these figures describe the full stacks. Repeat the trials before treating small differences as reliable.

## Hardware and workload

- Linux guest, kernel 7.2.15-4-omarchy, 24 vCPUs, about 31 GiB RAM. GPU 0 is a Quadro RTX 5000 (16 GiB), GPU 1 a Quadro RTX 4000 (8 GiB). Both are Turing SM 75 with a 256 MiB BAR1 aperture (the CPU-visible GPU memory window). Separate PCIe bridges, no native peer atomics.
- Stock NVIDIA open kernel module and libraries 615.78.08. The two nvdriver configurations use [nvdriver c1121e0](https://github.com/nvdriver/nvdriver/commit/c1121e078279c175d18726fef2dbaa60e727ce1a), R580.178.04 Turing GSP firmware and application-local R580.178.04 CUDA and NVML libraries. Driver settings included `force_p2p=0x11`, `dyn_bar1_p2p=1`, `runtime_engines=1`, and `gsp_abi=620`.
- Qwen4 35B A3B GSQ RCO IQ3_S, Q4 Lite engine, Q8_0 lookup table, single sequence, 131,072 context, INT8 KV cache, 4,096-token prefill chunks, 512 MiB VRAM reserve. Memory-mapped experts and table, 28/12 layers in PCI order, multi-token prediction depth 3.
- Chat uses five rounds of three 100-token responses. The 4K and 16K tests each use five fresh inputs (4,020 and 16,058 tokens) and 24 output tokens. Medians include the first round. Input reuse was zero. Throughput is engine-reported. Durations exclude model startup.

## Earlier runs with host copies and the nvdriver peer build

| Measurement | Stock, host | nvdriver, host | nvdriver, peer window |
|---|---:|---:|---:|
| Chat generation, tokens/s | 32.3 | 32.3 | 56.4 |
| Chat range, tokens/s | 16.5–124.8 | 19.4–104.0 | 25.8–108.6 |
| Chat after round one, tokens/s | 37.05 | 35.6 | 59.7 |
| 4K prompt, tokens/s | 1,279.6 | 1,246.0 | 1,137.1 |
| 16K prompt, tokens/s | 2,054.1 | 2,036.0 | 1,853.7 |
| Repeated 130K prompt, tokens/s | 2,248.7 | 2,163.2 | 2,214.7 |
| Repeated 130K generation, tokens/s | 36.7 | 24.6 | 43.2 |
| First token, seconds | 58.019 | 60.678 | 59.263 |
| Total, seconds | 60.746 | 64.358 | 61.154 |
| Exact records retrieved | 5/5 | 5/5 | 5/5 |

The repeated prompt used 129,923 fresh tokens and generated 102. Each configuration accepted 65 of 71 draft tokens. Each long result is one run.

A separate source-code archive placed five records at 1%, 24%, 49%, 74% and 98% of the text. The peer build read 130,082 fresh tokens, retrieved all five values and produced 102 tokens. Prompt speed was 248.3 tokens/s, generation 46.8 tokens/s, first token 524.459 s, total 526.323 s. It accepted 64 of 73 draft tokens. The earlier stock archive attempt was cancelled during slow random table reads. The later stock peer run completed successfully. Do not compare the two types of 130K input as equivalent workloads.

## Transport checks

Both drivers reported peer capability. The standard topology probe chose host staging in both directions. It measured 9.37/9.53 GB/s on stock and 9.13/9.49 GB/s on nvdriver. The first forced invocation saw zero devices. After rechecking CUDA initialization, automatic device enumeration worked. On nvdriver, `strata-topo --force-p2p --no-doorbell --reps 5 --mib 16 --json` verified both copies byte for byte.

| Direction | Host GB/s | Direct GB/s | Host µs | Direct µs |
|---|---:|---:|---:|---:|
| 5000 → 4000 | 9.51 | 10.25 | 8.83 | 4.39 |
| 4000 → 5000 | 9.44 | 10.24 | 8.76 | 4.97 |

These host numbers come from the forced run. The probe still reported `topology_safe=false`. The override can fault a CUDA context. Use an isolated test machine. Copy success alone does not prove that the model used P2P.

The experimental binary maps 16 MiB of GPU 1 memory on both devices using CUDA virtual memory management. Generation uses a 327,808-byte handoff within the first 2 MiB. Prompt processing synchronously writes up to 14 MiB per piece from GPU 0, then copies locally into GPU 1's input. This adds synchronization and a local copy. The window lives for the process lifetime. Only one ordered pair and one request at a time were tested.

The transfer logs recorded 28 prompt transfers across the short suite and 32 per long run. At 32,768 bytes per row the bulk logs account for five fewer rows than the reported prompt tokens in each long run. We verified the generation buffer placement, not each kernel transaction. Both servers reported zero token reuse.

## Failed attempts and other runs

- Early stock smoke tests used the cut after layer 26. Depth 2 reached server readiness. Without drafting, 15 chat responses had a 25.5 tokens/s median. The 4K phase was cancelled.
- The earlier cut-28 SSD/direct-read trial with depth 3 produced medians of 30.4 chat, 1,400.7 at 4K and 2,230.0 at 16K. Its first prompt rates were 173.7 and 342.2 tokens/s. The tool-using suite did not finish. These settings differ from the matched runs.
- After the headless boot the GPUs were bound but the vendor utility reported no devices. The driver requested Turing firmware under 580.178.04 or 580.196.07. Only 615 and 620 were present. Staging the verified 580.178.04 image fixed enumeration. The service's 620 ABI parameter did not select the firmware on this path.
- System 615 CUDA and a separate 620 library test found no compute devices. The 580 compatibility package returned initialization error 803. Full 580.178.04 libraries with the correct shared-library links worked. During large cache allocations GPU monitoring paused. CPU profiling sampled the driver filling GPU memory. The first short run hit the 600-second readiness limit. Retrying just that phase with a 1,200-second limit succeeded.
- The standard generation peer setting plus an experimental direct prompt path fell back to a host generation buffer. The model stopped before producing a token. The driver logged failed external memory mappings and the process faulted in cuBLASLt. The five failed retrieval checks represent a missing answer.
- Virtual memory mappings of 64 and 168 MiB failed with CUDA error 401. Tests at 2 and 16 MiB passed, including a byte check after GPU writes. This motivated the smaller window. The archive test still failed twice at startup with error 401. A third launch succeeded after delaying GPU monitoring by 45 seconds. The cause of the intermittent failure is unconfirmed.

## Rebuild the experiment

Use Linux, a CUDA toolkit, GNU patch, Ninja and a working CUDA build of the parent revision. The test machine used CUDA runtime 13.4, GCC/G++ 15 and SM 75. Follow the repository's [source setup](../../../docs/SOURCE_INSTALL.md) for dependencies. Run from the checkout root with an unused output directory.

```sh
cmake -S engine -B build-q4lite -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=75 -DSTRATA_ENABLE_CUDA=ON \
  -DSTRATA_BUILD_TESTS=OFF -DSTRATA_Q4S=ON
python3 engine/bench/quadro-p2p/build.py build-q4lite build-peer-window
```

The helper reuses the original Ninja commands and libraries, changing only the two translation units in the output directory. Use `build-peer-window/strata` as the engine in a separate test profile. Keep PCI bus order, ordinals 0 and 1 and the explicit layer split at 28. The experimental executable always uses the window for this split. The benchmark environment also set `STRATA_P2P_HANDOFF=1`. Revert by selecting the standard executable. The compiler and linker commands assume the Linux Ninja layout at the pinned revision.

Check the engine log for the mapping confirmation, a decode buffer in peer VRAM and completed prefill transfers. A failed mapping stops the experiment. Do not count a host fallback or a failed start as a timing. This build has no general multi-device routing, runtime recovery or support claim for other models, HIP, SYCL or Metal. No model data, firmware or proprietary binaries are included.
