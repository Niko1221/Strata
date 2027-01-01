# DeepSeek-V4.1-Flash-1214 on an IBM AC922 (6x V100)

An untuned upstream build of the `strata-dsv41` engine can load this model, but on an
AC922 it starts at roughly 15 tok/s. This branch carries the changes and launch recipe
that took it to about 47 tok/s for one request and about 68 tok/s aggregate with four
concurrent requests.

The numbers below belong to the exact model and machine listed here. This is a tuning
recipe, not a general speed guarantee.

## Tested configuration

| | |
|---|---|
| Machine | IBM AC922 8335-GTW |
| CPU | 2x IBM POWER9, 22 cores / 88 threads each (SMT4): 44 cores, 176 threads |
| RAM | 256 GiB during these measurements, two NUMA nodes: node0 and node8 |
| GPU | 6x NVIDIA Tesla V100-SXM2 16 GB (sm_70) |
| OS | Ubuntu 24.04, ppc64le |
| GPU driver | NVIDIA 550.54.15 |
| CUDA | 12.4 |
| Compiler | GCC 13.3 |
| Engine base | our fork commit `e0fb280`, the tree the measured engine was built from |

The board was later upgraded to 384 GiB. That made the synthetic memory benchmark
faster but did not change single-stream decode in this setup.

## Model

- Name: `DeepSeek-V4.1-Flash-1214-RAM-offload-174GB-Uncensored`.
- Seven GGUF shards. This is an unofficial uncensored redistribution, not an official
  DeepSeek checkpoint.
- Mixed quantization: Q2_K gate/up experts, mostly IQ2_S down experts, Q3_K layers
  0/1/38/39, Q6_K/Q8_0 attention and an MXFP4 DSpark drafter. The mixture is roughly
  3.4 bits per weight.
- The weights are not part of this repository. Obtain the GGUF set and its DSpark file
  separately, and check their hashes before running.
- Model dimensions used by the engine: hidden size 5120, `moe_intermediate_size`
  2304, 40 layers, 64 attention heads.

Build the engine pack from the downloaded files:

```sh
python3 tools/dsv41/pack_gguf.py \
  --model /path/to/DeepSeek-V4.1-Flash \
  --out "$HOME/ds4-pack" \
  --dspark-gguf /path/to/dspark.gguf
```

`--pack-info` verifies that the pack has all of its files.

## Build

The CUDA build needs CMake, Ninja, CUDA 12.4 and a C++ compiler.

Two ppc64le fixes were needed:

1. nvcc's host compiler check on POWER rejects GCC 13's `__ibm128` handling in
   libstdc++. The build used a small `~/bin/nvcc-wrapper`:

   ```sh
   #!/bin/sh
   exec /usr/local/cuda/bin/nvcc "$@" \
     -D__clang__=1 -D__clang_major__=17 -D__clang_minor__=0 \
     -D__clang_patchlevel__=0 -allow-unsupported-compiler
   ```

2. GCC's `<altivec.h>` does not declare the C++ `vector` and `pixel` types with the
   compiler version used here. In the bundled GGML, the file
   `third_party/strata-ggml/ggml/src/ggml-cpu/simd-mappings.h` uses
   `__vector float` and `__vector unsigned short` and includes `<altivec.h>` for C++.
   If your build uses an external GGML checkout, apply the same change there.

Then configure and build:

```sh
cmake -S . -B build-dsv41 -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_CUDA=ON \
  -DSTRATA_BUILD_DSV41=ON \
  -DSTRATA_EXPERIMENTAL_SM60=ON \
  -DSTRATA_NATIVE_EXPERTS=ON \
  -DCMAKE_CUDA_ARCHITECTURES=70 \
  -DCMAKE_CUDA_COMPILER="$HOME/bin/nvcc-wrapper"
cmake --build build-dsv41 --target strata-dsv41
```

Use the GGML directory from your checkout in the configure step when your tree
differs from the default.

## Run

The tested engine command is:

```sh
build-dsv41/strata-dsv41 --serve --pack "$HOME/ds4-pack" \
  --gpus 0,1,2,3,4,5 \
  --dspark on \
  --max-context 524288 \
  --cpu-threads 44 \
  --mmap-experts off \
  --threads on \
  --parallel 4
```

Environment for the measured configuration:

```sh
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export DS4_STORE_GB=0
export DS4_SMALL_GRAPHS=3
export DS4_Q6K_ROWS=1
export DS4_ATTN_SPLIT=1
```

`--parallel 4` is the concurrent-agent setting. With one slot (the default, without
the flag) the same engine measured about 47 tok/s on a short decode; four slots gave
about 68 tok/s aggregate, with lower per-request speed.

`tools/ac922/run_ds41_strata.sh` wraps this as the server used on our machine:

```sh
bash tools/ac922/run_ds41_strata.sh start
bash tools/ac922/run_ds41_strata.sh status
bash tools/ac922/run_ds41_strata.sh smoke
bash tools/ac922/run_ds41_strata.sh stop
```

It expects the source at `~/strata-dsv41-src`, the binary at
`~/strata-dsv41-src/build-dsv41/strata-dsv41`, Python 3.11 and the server config at
`~/models/ds4-strata/ds41.json`. Override `DS41_SRC`, `DS41_BIN`, `STRATA_PYTHON`,
`DS41_CONFIG`, `PORT` or `BIND_HOST` as needed. The launcher defaults to
`--no-api-key` on `0.0.0.0`; use `BIND_HOST=127.0.0.1` or a firewall if the machine is
reachable by other people.

The launcher refuses a binary whose MD5 differs from the tested one. After
recompiling your own copy, either update `EXPECTED_BIN_MD5` or set
`ALLOW_BIN_MISMATCH=1`.

## Memory placement

POWER9 numbers its NUMA nodes `node0` and `node8`; nodes 1-7 do not exist. Two bugs
mattered:

- node discovery stopped at the first missing node, so only node0 was used;
- the allocator was passed logical node index 1 instead of real node ID 8, leaving
  half of the CPU-expert copies on the wrong socket.

The AC922 changes fix both. They are the source of a large part of the speedup and
also reduce cross-socket traffic. A plain `numactl` wrapper is not a substitute for
the node-ID fix.

## Flags that matter

- `--threads on` enables one host enqueue worker per GPU and parallel dispatch of
  layer work. This was worth about 10% decode.
- `DS4_STORE_GB=0` removes the extra RAM demand-store; CPU-lane experts are copied
  once into RAM.
- `DS4_SMALL_GRAPHS=3` captures two attention-projection regions per layer as small
  CUDA graphs.
- `DS4_Q6K_ROWS=1` uses a two-output-rows-per-warp Q6_K GEMV for the attention
  projections and other large Q6_K matrices. This path was checked bit-for-bit
  against the scalar kernel.
- `DS4_ATTN_SPLIT=1` enables split-KV sparse attention. It changes the summation
  order, so the last few bits of a float result can differ from the scalar path
  (about 4e-7 against a double reference). Use `0` if bit-identical results matter.
- `--dspark on` forces the DSpark drafter. With this large host-memory offload,
  adaptive mode may decide that drafting does not pay.

Other values tried and rejected include `--cpu-threads` above 44, Q6_K rows of four
per warp, forcing attention occupancy, a bigger `hc_mix_split`, and several DSpark
confidence/block settings. They were neutral or slower. The tree keeps the useful
switches and a few optional diagnostics; the defaults above are the tested set.

## Expected output and limits

- Load time is several minutes. The model needs roughly 174 GB of disk just for its
  GGUF files, plus the DSpark file and pack metadata.
- On this 256 GiB machine the model fits with CPU-lane experts read from RAM. It does
  not fit in the six 16 GiB GPUs alone.
- A single stream: about 47 tok/s. Four streams: about 68 tok/s aggregate. Long
  context is slower. Numbers depend on prompt length, `--max-context`, the number of
  slots and whether DSpark is enabled.
- These numbers were measured on the author's fork at `e0fb280`, before upstream
  restored and reorganised DeepSeek in 0.2.39. Current Strata main has a newer
  engine under `engine/src/dsv41`; this document does not measure that revision.
- This is a one-machine, one-model tuning result, not a claim that Strata is the
  fastest DeepSeek engine or that every AC922 will get the same number.

## Source changes behind these numbers

This is a documentation and launcher report only; it changes no engine code. The
measurements were made with five source files patched on top of `e0fb280` (the old
`src/dsv41` layout):

- `src/dsv41/ds4_model.cu`: node discovery with the real `node0`/`node8` IDs, the
  per-part node mapping, destruction of small CUDA graphs, and micro-graph setup;
- `src/dsv41/ds4_iq.cu`: the Q6_K rows2 GEMV path and its verification code;
- `src/dsv41/ds4_kernels.cu`: split-KV geometry `G=4, R=24, cap=40`;
- `src/dsv41/ds4_main.cpp`: the opt-in `DS4_ROUND_LOG` acceptance log in serve
  mode;
- `src/dsv41/ds4_os.hpp`: real NUMA-node binding through `mbind`, with an error
  report instead of silent fallback.

Documentation and the launcher are here so the build and settings can be audited.
Two unrelated expert-heat prototype edits from the author's working tree are
deliberately not included.
