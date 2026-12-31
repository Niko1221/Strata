# Glimmer session cache on RTX 5070 Ti, 2026-12-27

A is `547a140dd1c1ebb15bea1f5d52286e48adb4c92b`. B is
`31374114dcd9b3a908f3559aa9edaadb73c8a2b0`. Both use SnapshotStore.
B delegates background writes to BackgroundWriter and removes the extra
payload copies and the second disk policy.

## Return to the first conversation

All times are medians in milliseconds. TTFT runs from writing the GEN
request to receiving the first T record. Prompt and decode come from DONE.
Prompt excludes the cache lookup and restore. The last column sums the four
request durations per run before taking the median. It excludes startup,
warmup and the deliberate wait and file preparation in the cold test.

| Mode | Build | Runs | Reused tokens | TTFT | TTFT range | Prompt | Decode | Final turn | Four turns |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| off | A | 4 | 1 | 615.00 | 610.17–618.56 | 614.45 | 74.55 | 689.52 | 2161.74 |
| off | B | 4 | 1 | 614.70 | 611.27–618.11 | 614.10 | 74.50 | 689.19 | 2161.25 |
| ram | A | 4 | 2055 | 40.36 | 40.31–40.41 | 25.00 | 72.25 | 112.62 | 1650.74 |
| ram | B | 4 | 2055 | 40.49 | 40.25–40.60 | 24.95 | 72.20 | 112.79 | 1649.48 |
| disk | A | 4 | 2055 | 230.75 | 230.30–233.17 | 24.70 | 71.85 | 302.60 | 1843.24 |
| disk | B | 4 | 2055 | 189.24 | 185.45–192.08 | 24.75 | 71.85 | 261.12 | 1801.29 |
| cold | A | 2 | 2055 | 250.94 | 247.99–253.89 | 24.70 | 71.85 | 322.79 | 1867.84 |
| cold | B | 2 | 2055 | 189.68 | 187.49–191.87 | 24.80 | 71.80 | 261.47 | 1805.76 |

Median return TTFT fell 18.0% for page-cache hits and 24.4% for
page-cache misses. The latter has only two runs per build. RAM TTFT
rose 0.13 ms. The four-turn median fell 2.3% for page-cache hits.
These comparisons cover the combined change between A and B.

All five requests produced identical eight-token greedy sequences across
all 28 processes at the corresponding step. The return turn produced
`1499 1506 1513 1520 1527 1534 222 1548`. The short decode samples do
not establish sustained throughput. See [per-request data](runs.jsonl)
for the timings, output IDs and process I/O counters.

## Reproduction

- RHEL 8.10, i9-14900K, RTX 5070 Ti (sm_120), driver 620.70.06,
  CUDA 12.9.86, Samsung 990 EVO Plus 2 TB NVMe.
- Build each checkout with GCC Toolset 12 and CUDA on PATH.

```sh
cmake -S engine/src/glimmer -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build build --target strata-glimmer -j5
build/strata-glimmer --serve --model Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf --draft dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf --ctx 8192 --parallel 1 --kv auto --conversation-cache-mib "$RAM" $DISK_FLAGS
```

Use RAM 0 for off, 4096 for ram and 152 for disk and cold. For both file
tests add `--conversation-cache-dir DIR --conversation-cache-disk-mib 4096`
with a fresh private directory. INFO reported FP16 global and SWA KV.
Run ABBA for each mode in order off, ram, disk, disk, ram, off, cold.
Start one fresh process per run and quit it before the next.

Send `GEN 8 cache_prompt=1 temperature=0 ignore_eos=1 IDS` with comma-separated
IDs given by `1000 + (step * i) % 713`, starting at i = 0. Warm up with
(step 19, length 64), then send (7, 2048), (11, 2048), (17, 16).
Return to the first 2048 IDs followed by its eight generated IDs and
`1222,1234`.

In disk runs the final request read about 144.5 MiB through the file
interface but Linux reported zero storage reads in /proc/PID/io.
For cold runs wait 800 ms after the side request, fsync both private
.session files and apply POSIX_FADV_DONTNEED to each before timing the
return request. Every cold run recorded at least 140 MiB of storage reads.
This tests Linux page-cache misses. Device caches may still be warm.

## Moving session storage into UCE

A is `6f14a4067807910f6aa9ecda0cf0f13463a455d1`. B is
`4377ef80d0b0451d0f28d4cdd8591fa06b2b0670`. This second comparison
uses the same hardware, models, requests, timing definitions and seven
ABBA blocks described above. A was built from a Git archive of the baseline.
B used the working tree committed as shown above. The following commands reproduce
the builds from their respective source roots.

```sh
cmake -S engine/src/glimmer -B build-A -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build build-A --target strata-glimmer -j4
cmake -S engine/src/glimmer -B build-B -DSTRATA_BUILD_TESTS=ON -DCMAKE_CUDA_ARCHITECTURES=120 -DCMAKE_BUILD_TYPE=Release
cmake --build build-B --target strata-glimmer -j4
```

Return times and four-turn totals are in milliseconds.

| Mode | Build | Runs | Reused tokens | TTFT | TTFT range | Prompt | Decode | Final turn | Four turns |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| off | A | 4 | 1 | 615.17 | 610.37–618.58 | 614.60 | 74.65 | 689.84 | 2174.85 |
| off | B | 4 | 1 | 614.97 | 611.15–618.36 | 614.40 | 74.60 | 689.59 | 2162.43 |
| ram | A | 4 | 2055 | 39.89 | 39.80–40.15 | 24.95 | 72.35 | 112.30 | 1648.86 |
| ram | B | 4 | 2055 | 40.18 | 39.90–40.47 | 24.90 | 72.30 | 112.53 | 1648.53 |
| disk | A | 4 | 2055 | 184.18 | 183.81–188.18 | 24.80 | 71.95 | 256.04 | 1796.56 |
| disk | B | 4 | 2055 | 183.67 | 181.91–186.06 | 24.75 | 71.95 | 255.66 | 1795.32 |
| cold | A | 2 | 2055 | 187.77 | 187.21–188.34 | 24.70 | 72.05 | 259.84 | 1804.88 |
| cold | B | 2 | 2055 | 188.23 | 187.85–188.62 | 24.70 | 72.05 | 260.30 | 1805.57 |

The median return TTFT changed by less than 0.6 ms in every mode.
RAM and cold reads were slightly slower on B. The ranges overlap in
all four modes, with only two cold runs per build. Run 1 on A took
822.1 ms for the first long request with caching off. The other seven
off runs took 646.2–652.9 ms. We kept this outlier in the four-turn totals.

All 28 runs produced identical eight-token sequences at each corresponding
step. The eight disk returns recorded zero device reads. Each of the four
cold returns recorded about 144.5 MiB of device reads. See the
[per-request results for the adapter change](adapter-runs.jsonl).
