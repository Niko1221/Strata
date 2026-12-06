# Community benchmark on AMD Radeon AI PRO R9700: Qwen4-35B-A3B, ISTA-DASLab GSQ-RCO IQ2_S and IQ3_XXS

Measured on 2026-12-06 by AI Run Lab. Two of ISTA-DASLab's GSQ-RCO GGUF builds of Qwen4-35B-A3B (IQ2_S and IQ3_XXS) on one
Radeon AI PRO R9700 (gfx1201), each with all 10,240 experts in VRAM and with two smaller expert caches (`--expert-cache 4096`
and `1024`), and in a second session with and without MTP, using the draft layer that ships inside the files
([MTP section](#mtp-the-files-own-draft-layer)). Main limitations: other programs held about 10 to 11 GB of the card's 32 GB
during every run, and the engine is upstream `main` plus #7896's two-line `STRATA_D_FMTS` change, because `main` alone does
not load these files (their routed down experts include IQ2_XXS, IQ2_XS and IQ2_S).

## Hardware and software

- GPU and VRAM: AMD Radeon AI PRO R9700, 32 GB (gfx1201), one card; power cap 300 W (amdgpu `power1_cap`); the engine's
  PCIe probe read 27.4 GB/s host to device.
- CPU: AMD Ryzen 9 5950X (16 cores, 32 threads, AVX2); installed RAM: 60.7 GiB; storage: the model files and the n-gram
  table on a Crucial T710 4 TB NVMe (`CT4000T710SSD8`).
- OS: Ubuntu 26.04.1, kernel 7.0.0-42 (in-kernel amdgpu, no separate driver version); ROCm: AMD's pip ROCm SDK 10.1.0
  (`rocm-sdk-core`, `-devel`, `-libraries` and the gfx1201 device wheel), no system ROCm install.
- Strata: source build, engine 0.1.75.2, from the reference branch `qwen4-ista-gsq-rco` published with this report's pull
  request: upstream `main` at `209be8e61` + #7896's commit (cherry-picked, same patch) + parity tests for these files' expert
  types + the IQ1_S to IQ1_M step of `qwen4_split_gguf.py`. The runs used commit `e52362f19`; the branch carries the same
  tree as `65ba19cf9` (identical files, re-committed), and its head `3ed145717` adds one Python type list that the server
  does not use. Of these commits only #7896's changes the engine binary. "#PR" in the protocol runner's track notes
  (`standard/results.json`, `standard/README.md`, kept as recorded) means this branch. The IQ1_S to IQ1_M step is proposed
  upstream separately, as an opt-in `--iq1s-as-iq1m` flag of `qwen4_split_gguf.py`; it writes the same bytes (sha256 below).
- Build: `cmake -S engine -B build-hip -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF
  -DCMAKE_HIP_ARCHITECTURES=gfx1201 -DSTRATA_GEOMETRY=q4_lite -DSTRATA_BUILD_TESTS=ON`, with the HIP compiler, ROCm root
  and `CMAKE_PREFIX_PATH` pointed at the pip SDK. No hipBLASLt tuning table was used (a hand-built engine has none,
  [AMD_HIP.md](../../AMD_HIP.md)).
- Server: `terminal/serve/server.py --engine strata --config run-config.json --port 8098`, Python 3.14.4 with
  `terminal/requirements.txt`.
- Background workloads: other programs on the same card (a desktop session and other applications) used 10.9 to 11.0 GiB
  of VRAM (11,193 to 11,270 MiB just before each start) and some CPU. The server ran inside a systemd scope with a 20 GiB
  memory limit.

## Model and configuration

- Model: [ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF)
  (Apache-2.0), revision `e16ce2d2a5dd6d30fbb0b65b53b98043a484ffce`:

  | File | sha256 |
  | --- | --- |
  | `Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf` | `69d0b85a261668d35177ec19c25cbbc813554febd217c8245ae47c21ed9f03e3` |
  | `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` | `187f5736fdbb6e5a9446ac3b84f3f161a5c031fb29ebd0d413d62b7ed3d5457d` |
  | `ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf` (the n-gram / PLE table, `--ple-gguf`) | `537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e` |

  The card's BF16 n-gram table was not tested. The quantizations are ISTA-DASLab's (IST Austria), made with GSQ
  ([arXiv:2604.18556](https://arxiv.org/abs/2604.18556)) and RCO ([arXiv:2605.00649](https://arxiv.org/abs/2605.00649));
  the model card asks users of the files to cite both papers.
- Preparation, [QWEN4_35B.md](../../QWEN4_35B.md) section 2, with the reference branch's tools:

  ```sh
  python terminal/tools/qwen4_split_gguf.py --gguf Qwen4-35B-A3B-GSQ-RCO-<Q>-00001-of-00002.gguf \
      --out models/Qwen4-35B-A3B-GSQ-RCO-<Q>-trunk40.gguf
  python terminal/tools/iq_pack.py --gguf models/Qwen4-35B-A3B-GSQ-RCO-<Q>-trunk40.gguf --out models/pack-<Q> --compat-bf16
  python terminal/tools/make_profile.py --no-base --n-layer 40 --n-expert 256 --out models/expert-profile-40x256.bin
  ```

  The split tool writes the 40-block trunk view (the in-file MTP block `blk.40` is left out). For IQ2_S it also writes the
  six routed IQ1_S gate/up tensors (layers 1, 4, 5) as IQ1_M with the same values (with the opt-in tool:
  `--iq1s-as-iq1m`); IQ3_XXS has none. Trunk views:
  IQ2_S `18d29acef92776d759af927247277e3a4577786ab4f26518aca6cb1d243270d5`, IQ3_XXS
  `9d64929a3823271cf857eeae5e2e237c706dbbdb3fa5d976af8540be27d0a23b`. The expert profile is the uniform 40 x 256 ranking
  (`2d2b771dcf90d3a9d56b0ebb4180717eade94adbf4392308dfe90782040a292c`), not calibrated.
- Run configuration: QWEN4_35B.md section 3 on one card. Each folder has its `run-config.json` and the engine's log
  `engine-log.txt` (`models/` is the folder with the prepared files, `download/` the Hugging Face download folder):

  ```text
  build-hip/strata --serve --pack models/pack-<Q> --native models/<trunk view> --native-dense-gguf models/<trunk view>
    --ple-gguf download/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf --expert-profile models/expert-profile-40x256.bin
    --expert-cache auto|4096|1024 --prefill 4096 --max-context 32768 --kv fp16 --spec 2
    --vram-reserve-mib 3072 --ple-io direct
  env STRATA_NO_ARENA_THP=1; config "backend": "hip", "arch": "qwen4exp_q4_lite"
  ```

  Differences from the recipe: one card (no `gpu` list or layer split); `--vram-reserve-mib 3072` because the card also
  drives a desktop ([AMD_HIP.md](../../AMD_HIP.md)); `--ple-io direct`, so the 21.8 GB table stays on the SSD (the RDNA4
  default keeps the table in RAM when the machine has room for it plus 8 GiB, which does not fit the 20 GiB limit the
  server ran in); `lib_dirs` for the pip ROCm SDK. No MTP drafter (`--spec 2` is lookup drafting; the server reports drafting off). Thinking effort: the
  server's default for the quick check (thinking off), `xhigh` for the protocol runner.
- `--expert-cache N` is a VRAM budget of N of the largest expert slots; the engine then fits slots of each layer's own
  size. `auto` gave all 10,240 pairs (IQ2_S 9.42 GiB, IQ3_XXS 11.28 GiB); `4096` gave 5,604 (IQ2_S) and 4,682 (IQ3_XXS)
  slots in 5.16 GiB; `1024` gave 1,401 and 1,172 slots in 1.29 GiB. Experts outside the cache come from the pinned RAM
  arena: the GPU reads some of the misses over PCIe (`pcie_frac` 0.15, the gfx12 default) and the CPU pool (15 workers)
  computes the rest.

## Method

Each of the six configurations got its own fresh server start on port 8098. In order:

1. Load time: from starting `server.py` to `/health` answering `"loaded": true` (engine start, model read, expert cache
   fill). The model files had been read before, so they came partly from the file cache.
2. One known-answer request: `What is 17 + 25? Reply with the number only.`, thinking off, temperature 0. All six
   answered `42`.
3. `python terminal/strata.py bench run --url http://127.0.0.1:8098 --track custom ...`: the runner of the draft
   standard protocol ([BENCHMARK_PROTOCOL.md](../../BENCHMARK_PROTOCOL.md), `strata-qwen38-thinking-v1-draft.1`): the
   frozen fixtures, thinking on, `xhigh`, the model card's sampling (temperature 1.0), one warm-up, 3 x (short, 4K, 16K)
   with a 512-token cap, and the twelve sanity checks. **These are not standard results.** The protocol's profile is
   Qwen3.8-Flash-Next and this model is Qwen4-35B-A3B. The runner still marked every run `complete`: Qwen4 has the same
   vocabulary as Flash-Next (`qwen4_intake.py`), so the prompts measured 4,064 and 16,358 tokens, within its 2% rule. They
   are kept as a fixed thinking-on workload. One request (step 2) came before each run; the runner reports it.
4. `python terminal/tools/strata_bench.py --url http://127.0.0.1:8098 --runs 3`: the quick check that the other
   Qwen4-35B-A3B reports use (thinking off, temperature 0, 3 runs per test, no 32K prompt).
5. The server was stopped; the card was back at its earlier use (within 60 MiB) each time.

VRAM is amdgpu's `mem_info_vram_used`, read once a second. "Engine VRAM" is the reading after the load minus the reading
just before the start; it includes the expert cache, the conversation cache (2.25 GiB IQ2_S, 1.5 GiB IQ3_XXS), the K/V
cache and the buffers. Speeds are the engine's own timings; first-token times are the clients'.

## Results

### Quick check (`strata_bench.py`, thinking off)

Median (lowest-highest) of the runs. Short chat: 9 requests of 100 new tokens. 4K and 16K: 3 fresh prompts each (4,020 and
16,058 tokens). Agent: decode over the follow-up turns of 3 five-turn sessions.

| Model | Expert cache | Engine VRAM after load | Load | Short chat decode tok/s | Short chat TTFT s | 4K prompt tok/s | 4K TTFT s | 16K prompt tok/s | 16K TTFT s | Agent decode tok/s | Agent cache hit |
| --- | --- | ---: | ---: | --- | --- | --- | --- | --- | --- | --- | ---: |
| IQ2_S | all, 10,240 slots (9.42 GiB) | 12.9 GiB | 11.5 s | 86.8 (85.8-87.9) | 0.29 (0.27-0.36) | 3072.5 (2991.5-3091.4) | 1.32 (1.32-1.36) | 3244.5 (3207.0-3277.9) | 4.97 (4.92-5.03) | 84.9 (80.9-95.1) | 71.3 % |
| IQ2_S | 4096: 5,604 slots (5.16 GiB) | 8.6 GiB | 10.5 s | 75.8 (74.1-78.3) | 0.32 (0.30-0.40) | 2882.1 (2803.3-2900.6) | 1.42 (1.40-1.45) | 3055.6 (2992.5-3097.8) | 5.28 (5.21-5.39) | 76.2 (73.4-81.9) | 71.3 % |
| IQ2_S | 1024: 1,401 slots (1.29 GiB) | 4.7 GiB | 10.0 s | 67.4 (67.1-69.6) | 0.52 (0.49-0.59) | 2745.2 (2659.6-2765.0) | 1.48 (1.47-1.53) | 2834.2 (2791.3-2839.0) | 5.69 (5.68-5.78) | 68.1 (64.2-73.9) | 71.3 % |
| IQ3_XXS | all, 10,240 slots (11.28 GiB) | 14.8 GiB | 14.0 s | 83.4 (83.0-85.2) | 0.28 (0.27-0.32) | 3081.6 (2962.9-3096.8) | 1.32 (1.32-1.37) | 3201.9 (3151.4-3279.5) | 5.04 (4.92-5.12) | 81.7 (79.9-89.7) | 71.3 % |
| IQ3_XXS | 4096: 4,682 slots (5.16 GiB) | 8.7 GiB | 12.5 s | 72.5 (71.0-73.3) | 0.35 (0.32-0.41) | 2774.3 (2701.8-2792.2) | 1.47 (1.46-1.51) | 2913.5 (2870.8-2966.7) | 5.54 (5.44-5.62) | 74.7 (68.8-81.8) | 71.4 % |
| IQ3_XXS | 1024: 1,172 slots (1.29 GiB) | 4.8 GiB | 11.5 s | 63.6 (61.4-66.6) | 0.58 (0.52-0.64) | 2801.4 (2733.2-2833.2) | 1.46 (1.44-1.49) | 2858.5 (2811.8-2874.0) | 5.64 (5.62-5.74) | 68.1 (62.4-70.5) | 71.4 % |

Per-request data: `<config>/quick/results.json`; the tool's own report: `<config>/quick/README.md` (its lines "commit not a
git checkout" and "the install's own configuration, unchanged" are the tool's defaults for a server it did not start; the
commit and the settings are the ones above).

### Draft protocol runner (`strata bench run --url`, thinking on, `xhigh`)

Median (lowest-highest), n = 3 each. Every performance request reached the 512-token cap while still reasoning, so there
is no first-answer time for most of them.

| Model | Expert cache | short decode tok/s | 4K prompt tok/s | 4K decode tok/s | 4K TTFT s | 16K prompt tok/s | 16K decode tok/s | 16K TTFT s | Sanity | Not passed | Run time |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | ---: | --- | ---: |
| IQ2_S | 10,240 | 85.3 (74.6-87.0) | 2827.5 (2819.3-2845.3) | 88.3 (87.9-89.9) | 1.45 (1.44-1.46) | 2966.6 (2930.7-2979.1) | 87.0 (86.2-87.6) | 5.54 (5.51-5.60) | 8/12 | I1, I2, I3, R4 | 102 s |
| IQ2_S | 5,604 | 81.0 (79.1-81.0) | 2681.6 (2647.6-2736.1) | 80.6 (78.8-83.6) | 1.53 (1.50-1.55) | 2832.2 (2775.7-2839.8) | 79.6 (78.9-80.5) | 5.80 (5.79-5.92) | 9/12 | I1, I2, R4 | 109 s |
| IQ2_S | 1,401 | 68.8 (67.0-70.2) | 2112.4 (2060.3-2132.0) | 68.0 (62.7-68.8) | 1.95 (1.93-2.00) | 2127.2 (1512.1-2186.8) | 67.3 (66.9-67.9) | 7.72 (7.51-10.85) | 11/12 | I2 | 138 s |
| IQ3_XXS | 10,240 | 86.4 (85.1-89.1) | 2789.3 (2223.4-2798.9) | 87.4 (87.2-87.7) | 1.47 (1.47-1.84) | 2899.2 (2340.3-2912.0) | 86.1 (85.4-93.3) | 5.67 (5.64-7.01) | 10/12 | I1, I2 | 107 s |
| IQ3_XXS | 4,682 | 75.1 (74.8-76.6) | 2562.7 (2541.7-2569.9) | 75.9 (75.8-76.4) | 1.61 (1.60-1.62) | 2663.8 (2646.8-2670.5) | 76.3 (75.8-79.6) | 6.17 (6.15-6.21) | 9/12 | I1, I2, R4 | 120 s |
| IQ3_XXS | 1,172 | 64.4 (62.5-66.2) | 2064.6 (1174.5-2097.1) | 63.5 (62.9-66.0) | 1.99 (1.96-3.49) | 2137.0 (1262.3-2142.9) | 65.8 (65.1-66.1) | 7.69 (7.66-12.99) | 9/12 | I1, I2, I3 | 146 s |

Every one of the 16 failed sanity checks is the right value inside a Markdown ```` ```json ```` fence, which the protocol's
strict JSON check rejects (see `outputs.jsonl`). Tool calls passed 4/4 and the R1-R3 retrievals 3/3 in all six runs.
The low ends of the prompt ranges in three runs are single slow requests: the first 4K and 16K prompts after the start
(IQ3_XXS all experts and 1,172 slots) and one 16K repetition of IQ2_S 1,401 slots. Each run's own report: `<config>/standard/README.md`,
with `results.json` and `outputs.jsonl`.

### Memory, load and the expert cache

| Model | `--expert-cache` | Slots | Card used before start | Engine VRAM after load (peak) | Load | RAM after load (anon) | Decode expert-cache hits | 17 + 25 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| IQ2_S | auto | 10,240 | 11,193 MiB | 13,187 MiB (13,201) | 11.5 s | 10.9 GiB | every expert resident | 42 |
| IQ2_S | 4096 | 5,604 | 11,217 MiB | 8,804 MiB (8,937) | 10.5 s | 10.9 GiB | 95.3 % | 42 |
| IQ2_S | 1024 | 1,401 | 11,270 MiB | 4,859 MiB (4,911) | 10.0 s | 10.9 GiB | 70.5 % | 42 |
| IQ3_XXS | auto | 10,240 | 11,210 MiB | 15,184 MiB (15,200) | 14.0 s | 12.5 GiB | every expert resident | 42 |
| IQ3_XXS | 4096 | 4,682 | 11,235 MiB | 8,887 MiB (8,914) | 12.5 s | 12.5 GiB | 92.8 % | 42 |
| IQ3_XXS | 1024 | 1,172 | 11,242 MiB | 4,942 MiB (4,949) | 11.5 s | 12.5 GiB | 67.1 % | 42 |

The hit rates are the `decode expert cache hit rate` lines of `<config>/engine-log.txt` summed over all requests of
a run (both benchmarks). With 1,401 / 1,172 slots, 7.8 / 9.1 % of the routed experts were read over PCIe and 27 / 30 % were computed
on the CPU pool. "RAM after load" is the scope's anonymous memory: mostly the pinned expert arena (9.4 GiB IQ2_S,
11.3 GiB IQ3_XXS), which the engine keeps in every configuration. The file cache filled the rest of the 20 GiB limit;
the server ran to the end of every run. All numbers per configuration: [measurements.json](measurements.json).

## MTP: the files' own draft layer

A second session on the same machine, the same day, with the same engine binary and the same prepared files: 11 fresh
server starts, one at a time, each with a no-MTP partner. Other programs held 9.6 to 9.7 GiB of the card before each start (9,805 to 9,931 MiB).
All folders are under [mtp/](mtp/); all numbers per start are in [mtp/measurements.json](mtp/measurements.json).

**Drafter.** ISTA-DASLab's GSQ-RCO files keep Qwen4's MTP block `blk.40` (`nextn_predict_layers` 1; every matrix Q4_K, norms
F32). It is byte-identical in the IQ2_S and IQ3_XXS files, so one drafter serves both. `terminal/tools/qwen4_mtp_rt.py`
packs it with the experts left as they are; the draft vocabulary is the one setup uses:

```sh
python terminal/tools/qwen4_mtp_rt.py --gguf download/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf \
    --out models/mtp/rt-ista-q4k --experts native
cp terminal/data/draft_vocab.bin models/mtp/rt-ista-q4k/
```

(`mtp_qwen4_rt.py`, the tool in [QWEN4_35B.md](../../QWEN4_35B.md) section 9, stops on these Q4_K experts.) The A/B
drafter is Unsloth's sidecar `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` (revision `85a51187d937d87d799be9a10fa30732ee31432c`, sha256
`397b01d27efe1fc0f3f53bafb33f9d4f065cb1c22d7e4b5d042823e03b571f89`, the pair Control pins), packed the same way into
`models/mtp/rt-unsloth-q8`.

| Drafter | `experts.bin` sha256 | `dense.bin` sha256 | VRAM (engine log) |
| --- | --- | --- | ---: |
| ISTA `blk.40`, native Q4_K | `09771c037b639c4d6594079887ec922e06ba826dad48523e209c69670258f25a` | `cff344862215899669e3eff8c52212c8bb88c07ebffbd39c2c05715f41b53d02` | 576 MiB |
| Unsloth sidecar, native Q8_0 | `1a5c664e05796ecb46cf2dccf53f0c8b7725862798f740b88df5fae4ee9b067b` | `e2a8a5de2682c9b7f7f293745cd06058debab3c2e9807b6413d1a04ba646450d` | 960 MiB |

`draft_vocab.bin`: `b1e1d3a7a9e4bf862dcd5923ce661fb59bbd07907e594df5cf86a62ac235cb91`. The draft head adds 142.7 MiB (IQ2_S)
or 170.3 MiB (IQ3_XXS).

**Run line.** The configuration above (`--expert-cache auto` or `1024`) plus `--mtp models/mtp/<drafter> --spec 3
--spec-min-p 0.5`, Control's choice for a Qwen4 GGUF with MTP (`GGUF_SPEC_DEFAULT_K`, `GGUF_SPEC_MIN_P` in
`qwen4_family.py`). The engine then reports `drafting: mtp`, `spec 5`, `mtp_max 3`, `lookup 3`: n-gram lookup drafting stays
on beside MTP. The no-MTP partners use `--spec 2` as in the runs above (`drafting: off`, lookup drafts only). Each folder
has its `run-config.json` and `engine-log.txt`.

**Method per start.** Load; 17 + 25 (thinking off, temperature 0); `strata_bench.py --runs 3`; a code and a prose prompt,
3 times each, up to 700 tokens (the replies end at 316 / 452 tokens with IQ2_S, 512 / 488 with IQ3_XXS; temperature 0, thinking off, tok/s after the first token, `speed.json`); same-text prompts, 2 passes
of 256 tokens at temperature 0 (`same.json`); the server's draft counters; 17 + 25 again; stop. Every start answered `42`
at both ends, and no engine log has a "non-finite" line. Prompts: [mtp/prompts.json](mtp/prompts.json).

| Run (`mtp/` folder) | File | Drafter | `--spec` | Experts | Engine VRAM | Short chat decode tok/s | Agent decode tok/s | 4K prompt tok/s | 16K prompt tok/s | Code tok/s | Prose tok/s | Drafts accepted |
| --- | --- | --- | ---: | --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `iq2_s-no-mtp` | IQ2_S | none | 2 | 10,240 | 13,170 MiB | 85.9 (85.1-88.3) | 85.7 (81.8-90.5) * | 3,032 | 3,219 | 90.0 | 85.7 | 52% (lookup) |
| `iq2_s-mtp-ista-spec3` | IQ2_S | ISTA | 3 | 10,240 | 13,892 MiB | **128.9** (113.3-160.5) | **134.2** (117.0-147.9) | 2,447 | 2,625 | **154.0** | **131.5** | 78% |
| `iq2_s-mtp-ista-spec2` | IQ2_S | ISTA | 2 | 10,240 | 13,970 MiB | 120.7 (109.4-137.8) | 121.5 (114.5-131.0) | 2,456 | 2,638 | 145.5 | 127.7 | 86% |
| `iq2_s-mtp-ista-spec4` | IQ2_S | ISTA | 4 | 10,240 | 13,920 MiB | 122.4 (115.2-160.6) | 124.0 (113.6-138.3) | 2,475 | 2,627 | 155.0 | 126.7 | 73% |
| `iq2_s-mtp-unsloth-q8-spec3` | IQ2_S | Unsloth Q8_0 | 3 | 10,240 | 14,291 MiB | 131.9 (120.7-154.1) | 131.4 (114.5-145.6) | 2,464 | 2,668 | 158.6 | 132.9 | 78% |
| `iq2_s-no-mtp-repeat` | IQ2_S | none | 2 | 10,240 | 13,186 MiB | 85.4 (83.4-90.0) | 83.6 (77.0-103.1) | 2,881 | 3,175 | 90.6 | 85.3 | 51% (lookup) |
| `iq2_s-mtp-ista-spec3-repeat` | IQ2_S | ISTA | 3 | 10,240 | 13,907 MiB | 125.6 (119.9-149.5) | 130.3 (107.9-146.2) | 2,429 | 2,607 | 155.4 | 129.3 | 78% |
| `iq3_xxs-no-mtp` | IQ3_XXS | none | 2 | 10,240 | 15,170 MiB | 84.6 (81.8-86.8) | 83.5 (81.4-98.8) | 3,043 | 3,188 | 85.6 | 84.1 | 43% (lookup) |
| `iq3_xxs-mtp-ista-spec3` | IQ3_XXS | ISTA | 3 | 10,240 | 15,932 MiB | **120.5** (109.6-152.5) | **124.6** (115.7-135.0) | 2,423 | 2,599 | **143.5** | **122.4** | 76% |
| `iq2_s-cache-1024-no-mtp` | IQ2_S | none | 2 | 1,401 (1024 MiB) | 4,844 MiB | 67.0 (65.1-69.7) | 68.3 (64.7-75.1) | 2,719 | 2,826 | 69.7 | 69.0 | 55% (lookup) |
| `iq2_s-cache-1024-mtp-ista-spec3` | IQ2_S | ISTA | 3 | 1,401 (1024 MiB) | 5,579 MiB | **90.0** (86.1-107.1) | **99.1** (89.0-112.5) | 1,910 | 2,070 | **109.0** | **94.7** | 78% |

Median (lowest-highest) as in the quick check above; code and prose are medians of 3. \* One of the three agent sessions
failed (below), so this value comes from 10 turns instead of 15.

What it shows:

- **Decode.** All experts in VRAM, `--spec 3`, ISTA drafter, against the no-MTP partner: IQ2_S 1.50x short chat, 1.57x agent
  (1.61x against the repeat's full 15-turn baseline), 1.71x code, 1.53x prose; IQ3_XXS 1.42x / 1.49x / 1.68x / 1.46x. With
  `--expert-cache 1024`: 1.34x / 1.45x / 1.56x / 1.37x, at 5.6 GB of engine VRAM.
- **`--spec`.** 3 was the best on this card: `--spec 2` was 6% slower on short chat and code, `--spec 4` matched code (155.0)
  but was 5% slower on short chat and 4% on prose. Acceptance falls from 86% (2) over 78% (3) to 73% (4).
- **Drafter.** ISTA's Q4_K copy and Unsloth's Q8_0 sidecar accept the same share of drafts (78%). The Q8_0 drafter was 1 to
  3% faster on short chat, code and prose and 2% slower on agent turns, about the run-to-run spread (the repeat moved short
  chat by 2.6%); it costs 399 MiB more VRAM and a 2 GB download. The draft layer already in the files is enough here.
- **Same text.** With all experts in VRAM, every MTP start (both files, `--spec` 2, 3 and 4, both drafters, and the repeat,
  a separate start) gave byte-identical text to its no-MTP partner at temperature 0, on every same-text prompt and in both
  passes; the code and prose replies of the speed test were identical too. With `--expert-cache 1024` the text changes from one
  pass to the next even without MTP (first difference after 71, 671 and 1 characters on three of the four prompts), so
  that pair is no MTP check. Two more same-text prompts gave the same result;
  they are left out of the files.
- **Costs.** Engine VRAM +722 MiB (IQ2_S), +762 MiB (IQ3_XXS), +735 MiB (1024 budget). Prompt reading is 16 to 20% slower
  with all experts and 27 to 30% slower with the 1024 budget.

Disclosed issues:

- In `iq2_s-no-mtp` one agent session failed: `strata_bench.py` logged `no token came back` (session 2 ended at turn 0 after
  the model wrote a tool call and no text). The other ten starts of this session and the six of the first had no failures.
- The repeats land within 3% of the first starts on every column but one: the no-MTP 4K prompt (2,881 against 3,032 tok/s,
  one slow request).
- The no-MTP rows of this session read a little lower than the first session's (85.9 against 86.8 tok/s short chat):
  separate starts with a different background load.
- After all measurements, the two repeat starts also ran a 48-item check set of our own (not published): 38 of 48 with and without MTP, the
  same items, identical reply endings. Its files are not included.
- MTP rows are MTP plus lookup drafting; no MTP-only setting was tried.

For [QWEN4_35B.md](../../QWEN4_35B.md) section 9 readers: its run line says `--spec 4` (measured on V100); Control starts a
Qwen4 GGUF with MTP at `--spec 3 --spec-min-p 0.5`, which was also the best of 2/3/4 here. GSQ-RCO files do not need the
Unsloth sidecar: their own `blk.40` works through `qwen4_mtp_rt.py --experts native` (576 MiB of VRAM).

## Correctness and limitations

- All six starts answered 17 + 25 with `42`. The protocol runner's sanity checks: 8 to 11 of 12, every failure a correct
  value in a JSON fence (above). No other quality check was run here; the reference branch has kernel parity tests for
  these files (30 gate/up x down pairs at 2048 x 512). The MTP session adds a same-text check (above).
- Other programs used about 11 GiB of the card (9.6 to 9.7 GiB in the MTP session) and some CPU during every run. The card was not idle. Decode with the
  smaller caches also depends on the CPU pool, which shared the CPU with them.
- The 1024 rows need about 5 GB of VRAM, but they still need the RAM for the pinned arena (9.4 to 11.3 GiB). A machine
  with less RAM was not tested.
- One request preceded each protocol run, and the quick check ran after the protocol run on the same server (its cache
  was warm). Model loading is not part of any speed number.
- Not run: CUDA or any other card; contexts above 32,768 tokens and the 32K prompt (`--long`); concurrency; MTP with the
  protocol runner or with `--expert-cache 4096`; vision;
  the BF16 n-gram table; a calibrated expert profile; power draw; a comparison with llama.cpp.
- The protocol runs are outside the protocol's profile (above) and must not be listed as standard results.
