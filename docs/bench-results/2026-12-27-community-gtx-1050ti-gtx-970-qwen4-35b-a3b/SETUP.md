# Reproducing this setup from a fresh clone

This is the recipe for the configuration this box serves now: **Qwen4-35B-A3B-GSQ-RCO IQ2_S on a GTX
1050 Ti (GP107, sm_61) with a GTX 970 (GM204, sm_52) as the second card**, on a 2013 desktop. It is
written for someone with the same two cards and a similar board, starting from a fresh clone. Every
number here was measured on that box; [README.md](README.md) has the tables, the alternatives that
lost, and how each value was chosen.

Two steps do not work out of the box today:

- **step 2**: a fresh clone of `main` does not compile for sm_52 ([#12033](https://github.com/Niko1221/Strata/pull/12033), open).
- **step 5**: the four opt-in Pascal decode switches that make this pair fast are **not in `main`**, and the
  PR that carried them ([#11408](https://github.com/Niko1221/Strata/pull/11408)) was **closed unmerged on
  2026-12-29** under Strata's cleanroom/MIT policy (its kernels are derived from `MITNC-1.0` sources, which
  the maintainer states cannot be merged; any future `sm_61` work has to be written cleanroom). So step 5
  means fetching a closed PR head yourself, and nothing on `main` reproduces those numbers.

## 1. The box

| | |
| --- | --- |
| GPU 0 (primary) | GTX 1050 Ti, 4096 MiB, GP107, sm_61, Gen2 x16 - the engine probes `6.7 GB/s host->device` |
| GPU 1 (second card) | GTX 970, 4096 MiB nominal, GM204, sm_52, **Gen2 x4** through the chipset - probed `1.5 GB/s` |
| CPU | Intel Core i5-2310, 4 cores / 4 threads, Sandy Bridge, **AVX1 only** |
| RAM | 15.6 GiB DDR3-1333 (the pinned expert arena alone is 9.4 GiB) |
| OS | Ubuntu 26.04.1 LTS, kernel 7.0.0-56, glibc 2.43 |
| Driver | 580.196.07 - the last branch that supports Kepler, Maxwell and Pascal |
| CUDA toolkit | 12.9 (`cuda-toolkit-12-9`). On this box NVIDIA's `ubuntu2404` apt pool is the only source that offers a 12.x toolkit - `apt-cache policy` shows 12.8 and 12.9 from it and nothing 12.x from the 26.04 pool. |

There is **no P2P between the two cards** (different architectures on a 2013 root complex), so every
byte the second card touches crosses host memory. That is the normal case for the mechanisms used
here, and [MULTI_GPU.md](../../MULTI_GPU.md) covers it (no NVLink needed, x4 slots fine, the engine
probes each link itself). Nothing on this box is overclocked or tuned beyond the CPU governor.

## 2. Build

A fresh clone of `main` builds fine for `61` and **fails for `52`**. CUDA 12.9 has two gaps below
compute capability 6.0 that this tree hits: `__hfma2` is not declared for `__CUDA_ARCH__ < 530`, and
`atomicAdd(double*, double)` is declared only from cc 6.0. The failure is a compile error in
`kernels/cuda/qsa_attn_sm60.cuh` (reached for older arches by `STRATA_EXPERIMENTAL_SM60`) and, if you
build the other targets, in the Inkling kernels and `vhead_bitplane.cu`. [#12033](https://github.com/Niko1221/Strata/pull/12033)
fixes it in one header, `engine/src/kernels/cuda/cuda_sm52_gaps.hpp`, included from six files; the
details are in [README.md](README.md#prerequisite-1-getting-a-binary-that-runs-on-sm_52). Until it
merges, build that branch, or build `-DCMAKE_CUDA_ARCHITECTURES="61"` and leave the 970 out: a binary
with no sm_52 cubins accepts the 970, plans it, warms it, and dies at its first real kernel
(`fused_gr_read: invalid resource handle`) after a ~30 s load.

```sh
cmake -S engine -B build-q4-fat -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CUDA_ARCHITECTURES="52;61" -DSTRATA_GEOMETRY=q4_lite -DSTRATA_ISA_FLOOR=avx \
      -DSTRATA_EXPERIMENTAL_SM60=ON \
      -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.9/bin/nvcc \
      -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-13 -DCMAKE_CXX_COMPILER=/usr/bin/g++-13
cmake --build build-q4-fat -j3
```

Three flags are specific to this box, not decoration (the fourth, `-DSTRATA_GEOMETRY=q4_lite`, is what
builds the geometry the served `--arch qwen4exp_q4_lite` path needs):

- `CMAKE_CUDA_HOST_COMPILER` / `CMAKE_CXX_COMPILER` pinned to **g++-13**: the distro's default g++ is
  15.2, which CUDA 12.9 does not accept. Separately, CUDA 12.9's headers declare `cospi`, `sinpi` and
  `rsqrt` in `cuda/std/math` where glibc 2.43 now declares them in `<cmath>`, so six declarations
  collide and **nothing compiles until those header lines are patched** - see
  [OLDER_GPUS.md](../../OLDER_GPUS.md) and [TROUBLESHOOTING.md](../../TROUBLESHOOTING.md), which
  recommend CUDA 12.8 on glibc 2.43. I am on 12.9 with the headers patched; `cuda-toolkit-12-8` is
  installable from the same pool and would be the shorter path, but I have not built with it.
- `STRATA_ISA_FLOOR=avx` because this CPU has no AVX2. I did not test what a higher floor does here,
  so treat it as matching the hardware, not as a measured choice.
- `-j3`: a fat build (both arches) needs about 45 min on this CPU and `-j3` is what keeps it inside
  15.6 GiB of RAM. `-j4` and above get killed.

Check the binary carries both arches before going on:

```sh
cuobjdump --list-elf build-q4-fat/strata | grep -oE "sm_(52|61)" | sort | uniq -c
```

This build gives 62 `sm_52` and 62 `sm_61` cubins (264,888,912 bytes); the PR #11408 build of the
same pair gives the same 62/62 at 303,342,728 bytes. If you see only one arch, the second card will
not work regardless of what you configure.

The PR #11408 build is the one §5's switches need, and since that PR is closed it has no branch to check
out. The head is still fetchable by pull ref (I re-fetched it on 2026-12-30 to compare it with what I
measured):

```sh
git fetch https://github.com/Niko1221/Strata pull/11408/head   # head 629e0d4c0, one commit
```

`629e0d4c0` is that commit rebased onto a newer `main`; the branch I measured (`d448d2ca0`) carries the
same content, and the four new kernel headers - `kq_expert_sm60.cuh`, `kq_dense_sm60.cuh`,
`fused_gr_sm60.cuh`, `kq_sm60_common.cuh` - are byte-identical between the two (same blob hashes). I
built my measured branch on top of `d448d2ca0`, not on the newer head. To build the head you need
#12033's header on top of it too: I checked that head on 2026-12-30 and `cuda_sm52_gaps.hpp` is not
there, and my one-commit fix applies to it cleanly (`git apply --check`) - I did not build that
combination.

## 3. Model files

Two downloads, both documented for this model in [QWEN4_35B.md](../../QWEN4_35B.md):

- `Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf` (13,386,391,840 B) from
  [ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF).
  **Only shard 1 is needed**: the trunk view derived from it is a complete 40-layer model, which the
  engine confirms (`experts=10240`).
- `Qwen4-35B-A3B-ngram-Q8_0.gguf` (21,760,487,616 B), the model card's own n-gram/PLE table (the
  card stores it once, in `ngram/`, as BF16 40.96 GB or Q8_0 21.76 GB; Q8_0 is what this setup uses).

My copies hash to the values in [README.md](README.md#model-and-configuration). The published revision
of that repository has changed since another report in this tree used it, so treat those hashes as an
identification of what I measured, not as a checksum you must match.

Then the three tools in this repository, exactly as they were run here:

```sh
python3 terminal/tools/qwen4_split_gguf.py \
        --gguf models/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf \
        --out  models/qwen4-iq2s/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-trunk40.gguf

python3 terminal/tools/iq_pack.py \
        --gguf models/qwen4-iq2s/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-trunk40.gguf \
        --out  models/qwen4-iq2s/pack-IQ2_S --compat-bf16

python3 terminal/tools/make_profile.py --n-layer 40 --n-expert 256 \
        --out models/qwen4-iq2s/expert-profile-40x256.bin
```

- The pack is built from the **trunk view**, not from the published shard: that is what the pack's own
  `index.txt` header says it was generated from, and `--native-dense-gguf` has to name the trunk for
  the same reason [QWEN4_35B.md](../../QWEN4_35B.md) gives - with only `--native`, the `--ple-gguf`
  file is added to the dense list too and the tensors held twice are refused as duplicates.
- `--compat-bf16` was used (it writes `compat-bf16.json`, which lists the small non-native projections
  it dequantized). No `--base`, no `--experts-bin`: the engine reads the experts from the GGUF.
- **`--iq1s-as-iq1m` was not used.** That file stores the gate/up experts of layers 1, 4 and 5 as
  IQ1_S; this build serves them as published, and the pack's `native_experts.txt` carries a distinct
  expert type for exactly those three layers. If your build refuses those tensors at start, that flag
  is the documented workaround - I have not needed it and have not measured it.
- `make_profile.py` was run **without routing traces**, which ranks all 40 x 256 = 10240 pairs
  uniformly (81,944 bytes, deterministic for a given trunk). Every tier in this setup is planned from
  that uniform profile; a profile built from `--dump-routing` traces of your own workload might fit a
  chat workload better, and I did not measure that.
- The `blk.40` MTP block is deliberately left out of the served path by the trunk tool. The
  configuration below does not use it; it drafts with the suffix drafter instead (step 5).

On disk the setup is about 36 GB (trunk 12.9 + pack 1.8 + n-gram table 21.8), on a SATA SSD.

## 4. Serve

`run-config.json` in this folder is the configuration, with the paths and the user name made relative.
It is meant for `terminal/serve/server.py`:

```sh
python3 terminal/serve/server.py --engine strata --config run-config.json --port 8001 \
        > serve.out 2>&1 &
```

Two things about the file itself:

- `host` and `api_key` are read from the config (`0.0.0.0` and `none` here, which is why there is no
  `--host`/`--no-api-key` on the command line). **`port` is not read** by `server.py` - its default is
  8095 - so `--port` has to stay on the command line. Without a key the front end prints
  `WARNING: no API key: anyone who can reach port 8001 can use the model.` and serves anyway.
- The two-card part is written as the front end's own keys, `"gpu": [0, 1]` and `"layer_split": "24"`,
  not as engine arguments. That is what makes the front end pass `--layer-split` itself and set the
  device order, and it is what makes the Monitor sample both cards.

The engine then prints its plan; on this pair with this configuration it reads:

```
layer split: CUDA0 loads the dense weights of layers 0-23 only
layer split: CUDA1 loads the dense weights of layers 24-39 only
layer split: CUDA1 runs layers 24-39, expert cache 2099 slots (2.12 GiB), 2099 of its 4096 profiled pairs
```

(`--expert-cache auto` sizes the primary's tier **after** the second card's tier is placed, which is
the only reason this fits on 4 GB cards. If the plan is smaller than that, the model files or the
arch flags are different, not the config.)

## 5. The four switches, and what they are worth

On the PR #11408 build, four opt-in variables engage on this pair. They are set in the config's `env`.
The engine prints one line per switch, but **not at start**: each appears the first time that kernel path
is actually used, so a fresh engine logs none of them until a request has run, and the log is appended to
across starts - read from the last `engine started` line, not from the top. If the four lines never appear
after a request, the binary is not a PR build or the environment did not reach it:

```
strata gr dp4a sm61: Q8 GR down/up using sm_61 int8x4 __dp4a (STRATA_GR_DP4A_SM61=1)
strata kq dense sm60: Q8_0/Q6_K/Q5_K/Q4_K/Q4_0/IQ4_XS/IQ4_NL decode GEMVs on Pascal XMAD kernel (STRATA_KQ_DENSE_SM60=1)
strata kq kquant dp4a: sm_61 DP4A Q4_K expert down + Q5_K/Q6_K dense active (STRATA_KQ_KQUANT_DP4A=1)
strata kq expert sm60: Q4_K/Q5_K/Q6_K/IQ4_NL gate+up & Q4_K/Q5_K/Q6_K/Q8_0/IQ4_NL down on Pascal XMAD kernels (STRATA_KQ_EXPERT_SM60=1)
```

Measured on this pair, the set is worth **+8-20 % decode with prefill unchanged** - the largest single
win in the report. `STRATA_KQ_DENSE_SM60` carries most of it on its own (+5-11 % over the three prompt
shapes); the other three pay almost nothing alone and only add up combined with it (+12-18 % for the
set). So: set all four, and if you are reporting numbers for another Pascal pair, report the set, not
one switch at a time - the per-switch numbers understate every combination.

What they are not: they are not output-neutral (each configuration reproduces its own answers,
different from another configuration's, and I did not run a quality suite), and they change nothing
about prefill.

One thing to know before comparing anyone's decode numbers, including yours: the suffix drafter
(`--suffix-draft`, default **3**) warms up inside an engine process, so a second request in the same
process measures **+14 %** over the first with nothing changed. That looked like build-to-build noise
until I turned it off. With `--suffix-draft 0` the same configuration repeats within **0.3-0.7 %**
across separate engine starts. Any A/B on this box - and probably on any box - should either pin
`--suffix-draft 0` or compare only the same repetition index.

## 6. What to expect, and where the walls are

Through the HTTP front end with the configuration above (`temperature: 0`), measured on the served
process rather than as an arm:

- a **3861-token** prompt: TTFT 16.87 s = **228.9 tok/s prefill**, then **23.30 tok/s decode**;
- the same text again: `cached_tokens = 3857`, TTFT 0.142 s, **25.90 tok/s decode**;
- correct answers on arithmetic, ordering and multi-step word problems; the expert-cache hit rate the
  engine prints at the end of a long request is above 90 %.

The walls, all of them hard:

- **Context is 4096** and the front end **refuses rather than truncates** a longer request (HTTP 400,
  `request exceeds the context window`). Raising it means `--max-context` plus a smaller expert cache,
  and as configured only 271 MiB is free on the 1050 Ti and 369 MiB on the 970.
- **15.6 GiB of RAM is the real limit**, not the cards: the pinned expert arena is 9.4 GiB and the
  n-gram table is read directly (`--ple-io direct`). A second card does not relieve RAM.
- **The 970 is close to full** as configured (its 20 layers of dense weights plus 2.12 GiB of expert
  cache, against ~3.4 GiB usable after the driver's reservation). If the card also drives a display,
  the storage-tier configuration in the report leaves it at 1627 MiB.
- **The PR build fails one of its own parity tests on the 970**: `gr_parity`'s Q8_0 `q8_inject` case,
  which the `main` build passes there at `5.630e-03`, fails at `5.116e+15`. Reported on #11408; the
  served answers are correct and the path as exercised here is not returning garbage, but if you run
  the PR's tests on sm_52 expect that red line.
- The sm_52 half of this is the minimum that made the engine **compile** for GM204. It is not a
  Maxwell port in any performance sense: GM204 has no half2 FMA, so the fallback goes through the
  fp32 pipe.

## 7. If your hardware is not this pair

- Older/other NVIDIA cards, and the switches by architecture: [OLDER_GPUS.md](../../OLDER_GPUS.md)
  (Opting in, Mixed cards, Building it yourself, Switches by card).
- The model files and the trunk/pack views: [QWEN4_35B.md](../../QWEN4_35B.md).
- Second cards without P2P in general: [MULTI_GPU.md](../../MULTI_GPU.md).

The three second-card mechanisms (`--expert-cache-device1`, `--peer-device`, `--layer-split`) are one
flag apart and win for different reasons; on this pair the layer split wins chat and the peer mode
wins long prompts. Which one is right for a different pair depends on the per-card link probe and the
prompt/decode mix, so do not copy my choice without reading
[the comparison](README.md#the-layer-split-auto-beats-my-hand-picked-20-and-the-curve-is-flat-until-26)
- and please report
what you find; [COMMUNITY_BENCHMARKS.md](../../COMMUNITY_BENCHMARKS.md) is how those reports come in.
