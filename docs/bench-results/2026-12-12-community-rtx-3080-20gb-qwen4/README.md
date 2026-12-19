# Qwen4-35B-A3B on one RTX 3080 20 GB at 131K and 248K context

Measured on 2026-12-12 by [@lij768423-svg](https://github.com/lij768423-svg). This [community report](../../COMMUNITY_BENCHMARKS.md) measures replay of text requests with a long cached prefix, using the unmodified Strata engine at [7db50583](https://github.com/Niko1221/Strata/commit/7db50583baa0cb355bcb156cd51651260c771546). It uses a custom workload. The [standard benchmark protocol](../../BENCHMARK_PROTOCOL.md) is still a draft.

For cached integer sequences the unmodified engine delivered median decode rates of **425.7** tokens/s at 131K and **378.8** at 248K. For the JSON array the corresponding medians were **312.8** and **284.5** tokens/s. 18/18 measured replays passed the complete answer check. Each median covers three consecutive requests in one process.

## Hardware and software

| Item | Setup |
|---|---|
| GPU | One RTX 3080 20 GB, sm_86, 68 SMs. 20,480 MiB, PCIe 4.0 ×8 observed under load, 320 W board limit before thermal management. |
| Host | AMD Ryzen 9 9950X (16 cores, 32 threads), 121.2 GiB OS-visible RAM, NVMe SSD with ext4, Ubuntu 26.04.1 LTS, Linux 7.0.0-43-generic. |
| Software | NVIDIA 615.71.09, CUDA 12.8.93, GCC 13.3.0, CMake 3.28.3, engine 0.1.78. |
| Load | One inference process, serial requests. Other host services were running. Device temperature control stayed active. No clock locking or manual power increase. |

I built the engine from source. The build used `q4_lite`, native sm_86 and a 64-row verifier limit. Relevant build commands inside the container were

```sh
mkdir /tmp/stub
ln -s /usr/local/cuda/lib64/stubs/libcuda.so /tmp/stub/libcuda.so.1
cmake -S engine --preset cuda-compile -B /out/build -DCMAKE_CUDA_ARCHITECTURES=86-real \
  -DSTRATA_GEOMETRY=q4_lite -DSTRATA_WINDOW_MAX_T=64 -DSTRATA_BUILD_TESTS=ON \
  -DCMAKE_EXE_LINKER_FLAGS=-Wl,-rpath-link,/tmp/stub
cmake --build /out/build --target qsa_topk_parity strata -j 11 -- -k 0
```

The stub was used only to link the build. Device runs used the installed NVIDIA driver.

## Model and configuration

- Qwen4-35B-A3B GSQ-RCO IQ3_XXS. Local trunk40 pack, native IQ3_XXS GGUF, Q8_0 n-gram PLE and a local expert profile. DFlash2 Q4_0 sel4 draft, 106,299-entry draft vocabulary, confidence 0.35. A local control vector was applied at scale 1.0 across layers 1–39. I identify local artifacts by SHA-256 in config.json. I have no upstream revision for the complete pack.
- 262,144-token context, int8 KV, 1,280 MiB VRAM reserve, eight conversation cache slots and twelve prompt checkpoints. Automatic expert cache, 4,096-token prefill chunks, 8,192-token conversation-cache minimum. Default inference worker settings. No manual KV streaming or calibration overrides.
- CPU vision enabled, text requests only. BF16 Qwen4 projector, 12 CPU threads and a 1,024-token image limit. No vision throughput measurement or speed projection.
- Temperature 0, seed 314159, thinking disabled. The [sanitized configuration](config.json) records the engine arguments and per-process environment differences. The local HTTP wrapper was from [alesha-pro/Strata at a2efe2679](https://github.com/alesha-pro/Strata/commit/a2efe26794b0c3958437702b9bce2985eb6bd00c), with a local hook to hash prompt and output IDs. The C++ engines were built separately as described above.

```sh
# Common options passed by the server. Replace the uppercase asset labels with local paths.
export STRATA_NO_ARENA_THP=1 STRATA_DECODE_TIMING=1
set -- --pack PACK --native NATIVE --native-dense-gguf NATIVE --ple-gguf PLE \
  --expert-profile PROFILE --expert-cache auto --prefill 4096 --max-context 262144 \
  --kv int8 --vram-reserve-mib 1280 --spec 8 --prompt-cache 12 --prompt-cache-spread \
  --conversation-cache-slots 8 --conversation-cache-min-tokens 8192 \
  --control-vector-scaled CONTROL:1.0 --cvec-mode project --control-vector-layer-range 1 39 \
  --draft dflash2 --draft-model DRAFT --draft-tap block-input --draft-conf 0.35 \
  --mtp-draft-vocab VOCAB --draft-cap 64 --lookup-max-t 64 --lookup-sizes 16,32,48,64
```

## Method

I started a fresh server process for each configuration and sent 26 requests serially on loopback. Model loading, startup and any pauses between requests are outside the latency measurements. The same server retained its expert cache and conversation state throughout one run.

1. Warm the process with a Chinese writing prompt and an English coding prompt, both capped at 96 output tokens.
2. Run two fixed tasks without an archive. The first requests the integers 101 through 220 separated by commas. The second requests a compact JSON array from `SKU-001` through `SKU-060`.
3. Repeat both tasks with the first 4,380 lines of a synthetic warehouse log and then with the full archive of 8,310 numbered records plus its header, handover slips and closing line.

For each task and length I sent one request with a one-token output cap, followed by three identical requests capped at 640 tokens. The one-token request establishes the prefix for the group. It can reuse earlier input, especially when only the final instruction changes. I report these requests separately. The three subsequent replays share state.

[bench.py](bench.py) recreates the input and measures the streaming response. To replay one configuration, start a matching local server, provide `STRATA_API_KEY` through the environment if needed, and run the following from this folder.

```sh
python3 -B bench.py --port "$PORT" --model "$MODEL" > replay.jsonl
```

The replay client prints one JSON record per response. The original collection also captured prompt and output IDs at the engine boundary. The public streaming endpoint does not provide those IDs. To summarize the published CSV offline, run `python3 -B bench.py`.

## Results on unmodified Strata

The tables show medians with the minimum and maximum in parentheses for repeated runs. Prompt and decode rates come from the engine. TTFT starts immediately before sending the request and ends at the first nonempty answer or reasoning delta. Empty stream events are ignored. Total time ends at the stream's `[DONE]` marker and includes any server queueing.

### Preparing each prefix

| Task | Prompt | Reused | New | Output | Runs | Prompt tok/s | TTFT s | Total s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Short integers | 59 | 0 | 59 | 1 | 1 | 779.4 | 0.085 | 0.085 |
| Short JSON | 65 | 0 | 65 | 1 | 1 | 727.9 | 0.099 | 0.099 |
| 131K integers | 131,092 | 0 | 131,092 | 1 | 1 | 4,710.6 | 27.873 | 27.875 |
| 131K JSON | 131,098 | 115,217 | 15,881 | 1 | 1 | 3,786.4 | 4.234 | 4.237 |
| 248K integers | 248,827 | 115,217 | 133,610 | 1 | 1 | 3,826.4 | 34.985 | 34.990 |
| 248K JSON | 248,833 | 232,638 | 16,195 | 1 | 1 | 2,950.6 | 5.557 | 5.561 |

### Repeating the same request

| Task | Prompt | Reused | New | Output | Runs | Prompt tok/s | Decode tok/s | TTFT s | Total s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Short integers | 59 | 54 | 5 | 480 | 3 | 344.8 (340.1–349.7) | 481.7 (481.1–482.0) | 0.024 (0.023–0.024) | 1.014 (1.013–1.016) |
| Short JSON | 65 | 60 | 5 | 362 | 3 | 342.5 (324.7–344.8) | 307.8 (307.4–308.0) | 0.024 (0.024–0.026) | 1.194 (1.194–1.198) |
| 131K integers | 131,092 | 131,087 | 5 | 480 | 3 | 270.3 (222.2–270.3) | 425.7 (423.6–425.8) | 0.039 (0.038–0.044) | 1.166 (1.161–1.167) |
| 131K JSON | 131,098 | 131,093 | 5 | 362 | 3 | 277.8 (263.2–282.5) | 312.8 (312.6–313.1) | 0.040 (0.038–0.040) | 1.192 (1.192–1.192) |
| 248K integers | 248,827 | 248,822 | 5 | 480 | 3 | 246.3 (242.7–268.8) | 378.8 (378.6–379.7) | 0.050 (0.049–0.051) | 1.314 (1.310–1.314) |
| 248K JSON | 248,833 | 248,828 | 5 | 362 | 3 | 246.3 (242.7–259.1) | 284.5 (284.5–284.7) | 0.051 (0.051–0.052) | 1.320 (1.319–1.320) |

The one-token runs measure prefix preparation. Their decode rates are omitted from the throughput comparison. Replay prompt rates can reflect very few fresh tokens, so they should not be used to estimate full-prompt throughput.

### Memory and operating conditions

| Run | Expert slots | Minimum free VRAM, MiB | Minimum available host RAM, MiB | Peak GPU °C | Power limit, W |
|---|---:|---:|---:|---:|---:|
| base | 10,240 / 10,240 | 1,290 | 67,639 | 72 | 320 |
| on | 10,240 / 10,240 | 1,240 | 67,543 | 78 | 320 |
| off | 10,240 / 10,240 | 1,290 | 67,630 | 79 | 320 |

I sampled device-wide free memory and temperature with `nvidia-smi` and system-wide `MemAvailable` about once per second, including process startup, warm-up and pauses. Sampling can miss shorter peaks. I did not measure paging or per-process RAM. All 78 requests returned a completed stream. Before the 131K and 248K preparation sequences the harness allowed up to 65 s of cooling if the GPU exceeded 54°C. At other boundaries above 76°C it allowed up to 12 s. Those waits are excluded from request timing and are outside the public replay script.

## Correctness and limitations

On unmodified Strata, 18/18 measured responses passed the expected-answer check.

The answer check removes whitespace and compares the complete response with the expected sequence. The output hash covers the original UTF-8 text, preserving whitespace differences. These tasks constrain the output so that repeated runs are easier to compare. They do not test retrieval from the archive, open-ended answer quality, vision or concurrent serving. A modified 20 GB card has a different memory budget from the usual 10 GB and 12 GB models.

## Supplementary comparison

I repeated the same workload on the same GPU with [the optional split top-k change](https://github.com/Niko1221/Strata/pull/9472) at `2779e5e` using a separate executable. Both comparison runs used this executable. `off` leaves the threshold unset and `on` sets `STRATA_TOPK_SPLIT_AT=65536`. This comparison is independent of the unmodified results above. Execution order was `base`, `on`, `off`. The latter two used the same binary. The collection harness confirmed the intended environment before replay. These fixed-order runs can be affected by host load, clock variation and thermal management. I did not test other Ampere cards or search for an optimal threshold.

| Task | Off tok/s | On tok/s | On vs off | Off total s | On total s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Short integers | 464.9 (464.5–465.7) | 470.0 (468.4–470.9) | +1.10% | 1.051 (1.049–1.052) | 1.039 (1.037–1.043) |
| Short JSON | 298.9 (298.8–299.6) | 301.5 (301.4–301.5) | +0.87% | 1.229 (1.226–1.229) | 1.219 (1.219–1.219) |
| 131K integers | 417.2 (417.1–417.8) | 424.1 (423.8–424.6) | +1.65% | 1.185 (1.183–1.185) | 1.165 (1.165–1.166) |
| 131K JSON | 308.2 (308.2–308.2) | 312.7 (311.1–312.8) | +1.46% | 1.209 (1.207–1.210) | 1.192 (1.191–1.198) |
| 248K integers | 376.4 (375.6–376.6) | 395.4 (395.3–395.6) | +5.05% | 1.323 (1.322–1.323) | 1.258 (1.258–1.259) |
| 248K JSON | 283.7 (283.6–283.7) | 297.1 (296.3–297.6) | +4.72% | 1.323 (1.321–1.324) | 1.263 (1.263–1.266) |

Across all three configurations, 26/26 positions matched on prompt and generated token ID hashes, text hash, token counts, cache reuse and stop reason. Draft counts and acceptance counts matched at 26/26 positions. The two comparison runs passed 18/18 (off) and 18/18 (on) answer checks. Changes use the median of the three server-reported decode rates in each group. A fixed run order and shared process state limit how far these differences can be generalized.

### Pooled throughput by context

For each length, I divided total output tokens by total engine decode seconds for the six measured requests. Total client time below is the sum for those six requests. The 18 measured replays matched across all three runs on prompt IDs, cached length, emitted IDs, text and finish reason.

| Context | Upstream tok/s | Off tok/s | On tok/s | On vs off | Off total s | On total s |
|---|---:|---:|---:|---:|---:|---:|
| Short | 387.46 | 375.49 | 378.86 | +0.90% | 6.836 | 6.776 |
| 131K | 368.24 | 362.20 | 367.50 | +1.46% | 7.180 | 7.076 |
| 248K | 331.68 | 329.92 | 346.12 | +4.91% | 7.936 | 7.569 |

At short context the threshold cannot fire. The measured +0.90% there illustrates between-process variation, and the unchanged upstream build was faster than both candidates on those short requests. The 131K difference is small relative to this variation. The larger change at 248K is specific to this fixed workload. All three runs used the same 320 W power limit throughout the samples.

## Data

- [Measurements](measurements.csv) retain individual requests, including the two warm-ups and six prefix preparations per run. `round`, `arm`, `tag` and `case` identify the run, process, configuration and request. `short`, `half` and `long` name the three input lengths. `prep1` and `prep2` prepare the integer and JSON tasks respectively. `fix` labels the measured repeats.
- `prompt`, `cached`, `generated`, `draft` and `accepted` are token counts. Fresh input is `prompt - cached`. `prefill_ms` and `ms` are engine prompt and decode durations in milliseconds. `prefill_tps` and `tps` are the corresponding rates in tokens per second. `ttft_s` and `total_s` are client seconds.
- `finish` is the stream finish reason. `correct` is the answer check for measured repeats. `response_size` is the number of characters in the response. `prompt_sha` and `ids_sha` are SHA-256 digests of the compact JSON arrays of prompt and generated IDs. `text_sha` covers the visible answer text.
- [Engine timing records](timings.jsonl) preserve the numeric timing fields for each request in execution order.
