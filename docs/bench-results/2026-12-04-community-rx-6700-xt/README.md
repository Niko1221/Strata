# Community benchmark: AMD Radeon RX 6700 XT 12 GB (gfx1031), Linux, rx6000 packages

The earlier RX 6700 XT reports ([2026-10-05](../2026-10-05-community-rx-6700-xt/README.md), the maintainers' checks in
[AMD_HIP.md](../../AMD_HIP.md)) used engines built from source; AMD_HIP.md still lists the ready-made RX 6000 package as
"has a package, not tested on a real card". This report runs the **ready-made Linux rx6000 packages** on one: Qwen3.8-Flash-Next
with the standard benchmark (no RDNA2 standard run was in `bench-results/` yet), and Qwen4-35B-A3B on the q4-lite rx6000
package of 0.2.26 with the quick speed check. Both engines started and served without changes.

## Machine

- GPU: AMD Radeon RX 6700 XT 12 GB (gfx1031), amdgpu kernel driver, no system ROCm (the packages bring their own).
  The card is shared with other services (media transcoding), so every config keeps `--vram-reserve-mib 3072`.
- CPU: Xeon E5-2696 v3 (dual socket, 36 cores / 72 threads), 188 GiB RAM; Strata runs in a Docker container pinned to
  26 threads and the memory of NUMA node 0 (`--cpuset-cpus`, `--cpuset-mems`), with the GPU's PCIe slot on that node.
- OS: Unraid (Linux 6.18.29), Ubuntu 24.04 container. Model files on a 1 TB NVMe SSD.

## 1. Qwen3.8-Flash-Next IQ2_XS, standard benchmark ([standard-qwen38-iq2_xs/](standard-qwen38-iq2_xs/README.md))

`strata bench run --profile launch-ud-iq1_m-128k`, Strata 0.2.25 release with its engine `0.1.73-linux-x86_64-hip-rx6000`.
Track **custom**: the setup-written run config (`strata launch --model-path`, the IQ2_XS GGUF) with `--vram-reserve-mib 3072`
and `--max-context 262144` added.

| Case | Prompt tok/s | Decode tok/s | TTFT s |
| --- | --- | --- | --- |
| short | n/a | 27.8 (24.8-28.0) | 2.05 |
| prompt-4k | 471.2 (412.0-472.1) | 24.4 (24.1-25.3) | 8.77 |
| prompt-16k | 504.0 (489.5-505.5) | 25.2 (24.5-26.6) | 32.59 |

Sanity checks 12 of 12 (instruction 4/4, retrieval 4/4, tool calls 4/4). 7 min 27 s after the model loaded.

## 2. Qwen4-35B-A3B Q4_K_M, quick speed check ([quick-qwen4-q4_k_m/](quick-qwen4-q4_k_m/README.md))

`terminal/tools/strata_bench.py --url ... --long` (thinking off, temperature 0), over loopback.

- Engine: the official `strata-q4-lite-0.1.74-linux-x86_64-hip-rx6000.tar.gz` of v0.2.26 (SHA-256 checked), its `strata`
  program (`--geometry` prints `q4_lite`). Server code from `main` at `067c61c` (the Python server of the checkout,
  `serve/server.py --engine strata --config ...`), because the installed 0.2.25 Terminal has no Qwen4 support.
- Model: ggml-org's single-file Qwen4-35B-A3B **Q4_K_M** GGUF (`ggml-org/Qwen4-35B-A3B-GGUF`, `Qwen4-35B-A3B-Q4_K_M.gguf`,
  SHA-256 `064e8f1ca0dd253ca8e6ee0120824aec43c005163654e69f7f770bf640197dea`; 40 trunk blocks, the MTP block is a separate file),
  prepared as in [QWEN4_35B.md](../../QWEN4_35B.md): `qwen4_split_gguf.py` (trunk view), `iq_pack.py --compat-bf16`,
  `make_profile.py --no-base --n-layer 40 --n-expert 256`; the PLE table (Q5_0) read from the original file with
  `--ple-gguf`.
- Run config (hand-written): `--expert-cache auto --prefill auto --spec 2 --max-context 262144 --kv int8 --ple-io ram
  --kv-resident 32768 --vram-reserve-mib 3072 --vision`, plus a `vision` section with the CPU reader (`strata-vision`)
  and the model's mmproj. `model_name` is `qwen4-35b-a3b-ud-q4_k_xl`, a GGUF build name `qwen4_family.vision_ready`
  knows, because the engine has no `--info` for `qwen4_kind.probe` to ask; with an unknown name the server drops `--vision`.
  9.5 GB of VRAM in use.

| Test | Result (median, range) |
| --- | --- |
| chat decode | 49.3 tok/s (48.9-49.8), first token 0.67 s |
| 4K prompt | 1,061 tok/s (1,059-1,077) |
| 16K prompt | 1,156 tok/s (1,149-1,157) |
| 32K prompt | 1,127 tok/s (1,102-1,131) |
| agent session decode | 50.4 tok/s (46.1-53.3), cache hit 71.3 % |

Also observed on this setup (not part of the suite): 512K and 1,048,576-token contexts start with the same VRAM
(9.5 GB) and the same speed; pictures through the CPU reader answer in 2-4 s. An engine built from `067c61c` with
`tools/packaging/build_hip_linux.sh` (`ARCHS=gfx1031`, `-DSTRATA_GEOMETRY=q4_lite`, TheRock 7.13.0a20260515 wheels)
measured the same within noise (chat 49.5, 4K/16K/32K 1,068/1,133/1,120, agent 51.1 tok/s).

For comparison on the same machine, llama.cpp b12973 (`server-rocm`, `--n-cpu-moe 40`, MTP drafter, 128K context)
ran the same Q4_K_M at about 560 tok/s prompt and 28-36 tok/s decode.

The October report's Flash-Next numbers (IQ2_XS, decode 30-32 tok/s, prompt about 300 tok/s) are not directly comparable
with section 1: that was a source build on ROCm 7.2.4 with greedy decoding and a 256-token cap, this is the standard
protocol (thinking on, `reasoning_effort` xhigh, the model card's sampling) with 3 GB of VRAM held back.
