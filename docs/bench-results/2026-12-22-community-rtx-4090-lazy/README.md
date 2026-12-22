# RTX 4090 CUDA module loading on Strata v0.2.37

Measured 2026-12-22 on one 24 GB RTX 4090. This is a focused follow-up to
[#6472](https://github.com/Niko1221/Strata/issues/6472), outside the standard suite.
The question is how much free VRAM survives first use if the engine loads CUDA modules
lazily. Both arms explicitly set `CUDA_MODULE_DATA_LOADING=EAGER`.

After the same five requests, LAZY left **340 MiB more free on Flash Next**
and **98 MiB more on Qwen4**. On Flash Next this let the 32K prompt use
layer-major prefill, cutting median prompt time by 32% while bringing
minimum sampled free VRAM down to 234 MiB.

## Hardware and software

- Ryzen 9 7950X, 64 GiB RAM, NVMe, Ubuntu 26.04.1 LTS, driver 620.73.04,
  one GeForce RTX 4090 (24,564 MiB reported, 350 W limit). Exclusive GPU compute.
  Normal host services continued. Source checkout and CPU binary inspection overlapped
  part of the Qwen4 run. Treat timing differences as descriptive.
- Same source in A and B, `7c98495a367b22cd968bb46f0a474058dbaf377b`.
  Official Linux x86_64 Control 0.1.89, bundled Python and GPU vision helper.
  Separate processes and private cache directories per launch. No system file cache flush.
- Qwen4-35B-A3B GSQ-RCO IQ3_S, Q8_0 N-gram table locked in RAM, all 10,240 experts
  in VRAM. Official strata-q4-lite 0.1.89 CUDA 13 package. [Engine arguments](qwen4-config.txt).

## Procedure

Use the model's prepared pack, tokenizer, expert profile and DFlash2 files.
The config files show the actual engine arguments with asset paths abbreviated.
Set the engine config's `env.CUDA_MODULE_LOADING` to **EAGER, LAZY, LAZY, EAGER, EAGER, LAZY**
in order (ABBA followed by AB). Leave vision at LAZY/EAGER. Keep GPU INT8 KV,
262,144 context capacity, one request at a time and a 2,048 image-token ceiling.
Run from the extracted Control directory with the matching CUDA libraries and
a fresh loopback config each time:

```sh
python/bin/python3 -B -u -m serve.server --engine strata --config "$CONFIG" --port 18084 --host 127.0.0.1 --offline
```

Check the engine process environment and the actual slot count. Sample whole-device
`nvidia-smi --query-gpu=memory.used,memory.free,power.limit --format=csv,noheader,nounits`
ten times, sleeping 170 ms before each query. Repeat immediately after these five
streamed `/v1/chat/completions` requests, then shut the server down. Report median
free MiB in each interval. These are idle samples, not peak allocation measurements.

Each request has one user message, temperature 0, reasoning effort `none`, no explicit
seed, no chat history, 48 output tokens maximum except the last (128). Exact contents
in Python notation, in order:

```python
"Reply with exactly the word ORANGE."
"Key is MAPLE. " + " apple pear"*4096 + " What was the key? Reply only with the key."
# Text followed by an inline 448 x 448 solid red RGB PNG
"What is the solid color of this picture? Answer in one English word."
"Code is CEDAR. " + " blue sky"*16384 + " Return the code at the beginning, nothing else."
"List the numbers from 1 through 100, one per line."
```

## Qwen4 results

Medians [min, max] across three launches per mode. No prompt tokens reused.

| Metric | EAGER | LAZY |
| --- | ---: | ---: |
| Free MiB before requests | 3,044 [3,044, 3,044] | 3,366 [3,366, 3,366] |
| Free MiB after requests | 2,968 [2,968, 2,968] | 3,066 [3,066, 3,066] |
| First short response delta, ms | 56.2 [56.2, 56.5] | 56.6 [56.4, 57.0] |
| 8,232-token prefill, tok/s | 9,901 [9,885, 9,941] | 9,863 [9,859, 10,013] |
| 32,807-token prefill, tok/s | 11,342 [11,341, 11,523] | 11,539 [11,508, 11,721] |
| Counting decode, tok/s | 808.1 [807.1, 808.1] | 805.5 [805.0, 806.0] |

All three pairs gained **98 MiB** after the work, down from **322 MiB** at readiness.
All five returned texts matched across launches. Counting was truncated at the
128-token cap. DFlash2 accepted 105/110 proposals each time, so multiple tokens
per verification explain the unusually high rate. This is a poor proxy for chat.

[Memory samples](qwen4-memory.csv) · [Requests](qwen4-requests.csv) · [Engine log excerpts](qwen4-engine.txt)

## Flash Next build

The Linux CUDA 13 asset in v0.2.37 targets Qwen4. For Qwen3.8-Flash-Next UD-IQ4_XS
v3.1, build the same revision for Flash Next with GCC 15.2, CUDA 13.5.37 and Ninja.
Use the CUDA 13.5 libraries for this run. The vision binary is still the release helper.

```sh
cmake -G Ninja -S engine -B "$P/flash" -DCMAKE_BUILD_TYPE=Release \
    -DSTRATA_GEOMETRY=flash_next -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_TESTS=OFF \
    -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_Q6K_EXPERTS=ON -DSTRATA_PORTABLE=ON \
    -DCMAKE_CUDA_ARCHITECTURES=89-real -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc
cmake --build "$P/flash" --target strata -j 5
```

Engine executable SHA-256 digests:

- Qwen4 `26cbf0ea32c6eeeb7607ecee3aa6d936c826919a434161fc462ea25d122d5912`
- Flash Next `dca5636965634143b962a0ed0630f23bc0ddd13ed962e01166fbbbf8e46e7070`

The [direct I/O series](flash-config.txt) used a 40 GiB host expert budget,
a fixed local expert profile, DFlash2, adaptive swaps disabled and an 8,192-token
prefill cap. The requested 4,452 cache setting yielded **5,204 actual slots**.
The dense arena stayed on. The speed projection was loaded for layers 4–44,
with its request sampling default off. File-backed expert reads and changes in
OS cache state can affect timing. The engine build and
workload differ from the old 318 MiB result in #6472 in several respects.

### Interrupted buffered runs

With a 40 GiB host expert budget the first three launches completed (EAGER, LAZY,
LAZY). Ready / warm MiB were 874 / 772, 1,212 / 1,112 and 1,212 / 1,112.
On the next EAGER launch host memory PSI full avg10 stayed at or above 5%
for 30 seconds during startup. The host watchdog stopped it before the first
request, despite more than 10 GiB of RAM remaining available. The host OOM
counter stayed at zero. The run did not complete ABBA. The lower host budget
was tested from scratch with the same watchdog and GPU slot count.

[40 GiB config and logs](buffered.txt) · [Samples](flash-40g-memory.csv) · [Requests](flash-40g-requests.csv)

At 24 GiB the first two launches (EAGER, LAZY) yielded 906 / 804 and
1,244 / 1,144 MiB before / after. The same pressure guard stopped launch three
(LAZY) before its first request. This happened with more than 28 GiB available.
One buffered vision response differed only in leading whitespace.
The guard measures stalls as well as free memory. Neither interrupted series
is pooled with the direct I/O runs.

[24 GiB config and logs](buffered.txt) · [Samples](flash-24g-memory.csv) · [Requests](flash-24g-requests.csv)

## Flash Next results with direct I/O

To limit file-cache pressure both arms used `STRATA_UNBUFFERED_LOAD=1` and
the 40 GiB budget. All six launches completed. [Configuration](flash-config.txt) ·
[Memory samples](flash-memory.csv) · [Requests](flash-requests.csv) · [Engine log excerpts](flash-engine.txt)

| Metric, median [min, max] | EAGER | LAZY |
| --- | ---: | ---: |
| Free MiB before requests | 874 [874, 874] | 1,212 [1,212, 1,212] |
| Free MiB after requests | 772 [772, 772] | 1,112 [1,112, 1,112] |
| Minimum sampled free MiB during 32K | 772 [772, 772] | 234 [234, 234] |
| First short response delta, ms | 471.6 [468.4, 476.4] | 479.3 [465.9, 479.4] |
| 8,221-token prefill, tok/s | 1,308 [1,291, 1,314] | 1,287 [1,280, 1,289] |
| 32,796-token prefill, tok/s | 2,480 [2,469, 2,485] | 3,649 [3,626, 3,667] |
| Counting decode, tok/s | 56.5 [56.5, 56.6] | 55.5 [54.9, 56.2] |

**340 MiB more free after the workload** changed which prefill path fit.
At 32K, EAGER had 789 MiB available at the decision point. The smallest
13,116-token super-chunk required 813 MiB including the 192 MiB margin.
LAZY had 1,129 MiB and ran layer-major prefill in three super-chunks.
Median prompt time fell from 13.227 to 8.989 seconds. During the request
the engine used that headroom, leaving only 234 MiB free in the lowest
sample. At 8K prefill was about 1.6% slower and counting decode about 1.8%
slower. All five texts matched across the six launches, including the same
truncated counting prefix (105/110 proposals accepted).

## Reading the data

- Each request CSV row contains the launch number, mode and measured slots. Startup
  time runs from starting Control to observing loaded health (400 ms polling).
  The before/after samples start after startup checks and after the last response.
  Each memory CSV row contains all ten free-MiB readings for that interval.
- `samples` and `min_free_mib` use separate whole-device watchdog samples about
  270 ms apart, from the request timestamp in server metrics through that time
  plus client wall duration. This approximates request boundaries. Blank means
  no sample landed inside. Shorter dips may be missed.
- Prompt tok/s uses prompt tokens read divided by engine prompt time. Decode tok/s
  and accepted/offered draft counts come from server metrics. First delta and total
  wall time are measured by the streaming client. The text hash covers concatenated
  visible UTF-8 text. The counting task has a label in place of the numeric preview.
- Two setup mistakes occurred before scoring. The production Qwen4 alias returned
  HTTP 404 on stock Control. The test then used the actual served model ID.
  Pointing Flash Next at the Qwen4 binary failed the layer-0 expert size check
  before any inference. The Flash Next build above resolved the mismatch.

## Interpretation and limits

Check the workload's low point before spending idle VRAM on experts or KV.
Neither the ready-state reading nor the warm idle gain is a safe sizing budget.
The 32K result depends on crossing a specific allocation threshold. A different
pack, reserve or workload could keep both arms on the same path. Only one host
and three repetitions per mode were tested. No full-context run, auto-sizing,
concurrent requests, numerical parity suite or long-duration reliability test.
This report leaves the default unchanged.
