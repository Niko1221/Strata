# Strix Halo PLE startup comparison

On this Windows Strix Halo system, setting the shipped `STRATA_PLE_AUTO_RAM=0` reduced median engine-ready time for this model from **153.2 s to 80.8 s** across three fresh starts per setting (**72.4 s, or 47.3%, lower**). The override also kept substantially more physical memory available during startup. This is one custom profile on one machine; it does not support changing Strata's default.

The difference is the automatic PLE residency choice. With the variable unset, the engine selected RAM and locked the PLE table. With it set to `0`, no `--ple-io` or `STRATA_PLE_AUTO_MMAP` override was present, so the engine kept PLE in direct mode. In the third direct run, the engine warned that random reads were slow. That can make prompt processing slow even though server startup was faster.

## Measured startup

`Ready` is monotonic wall time from spawning the Python server through a successful `/health` response with `loaded=true`; `/v1/models` was also checked for the expected model ID. Three fresh server and engine processes were measured per arm. Runs were interleaved as A1, A2, C1, C2, A3, C3.

| Setting | Per-run ready time | Median (range) | PLE mode and setup |
| --- | --- | --- | --- |
| A: `STRATA_PLE_AUTO_RAM` unset | 145.3, 153.2, 153.2 s | **153.2 s** (145.3–153.2) | RAM, selected automatically; lock took 46.2, 47.4, 64.9 s |
| C: `STRATA_PLE_AUTO_RAM=0` | 80.8, 82.7, 73.7 s | **80.8 s** (73.7–82.7) | Direct, retained automatically; no RAM lock or mmap |

Direct-read probe results were 37,322 and 39,511 rows/s in C1 and C2. C3 measured 6,813 rows/s (about 28 MB/s of random 4 KiB reads) and emitted a slow-read warning. `STRATA_PLE_AUTO_MMAP` was unset in all C runs, so the engine did not switch to mmap after that warning.

| Setting | Minimum available physical memory | Peak system commit used |
| --- | --- | --- |
| A: auto RAM | median 2,726.8 MiB (2,383.9–2,979.8) | median 142,400.2 MiB (141,987.9–142,435.4) |
| C: `STRATA_PLE_AUTO_RAM=0` | median 29,840.1 MiB (28,704.6–29,910.8) | median 115,303.7 MiB (114,998.8–115,646.7) |

Memory was sampled with `GlobalMemoryStatusEx` every two seconds. Commit is total pagefile minus available pagefile. The observed values are system-wide startup peaks, not GPU-only memory measurements.

## System and build

- Windows 11 Pro, build 26300.10075 (26H2); AMD driver 32.0.32029.2010.
- AMD Ryzen AI MAX+ 395 (16 cores / 32 threads), Radeon 8060S (`gfx1151`, 20 CUs), 128,470,290,432 bytes of physical memory.
- Source revision: [`8db8753d55850a1e36cf61db19faf8f08fa90f30`](https://github.com/Niko1221/Strata/commit/8db8753d55850a1e36cf61db19faf8f08fa90f30). Windows HIP Release build, CUDA off, target `gfx1151`; engine 0.1.70, ROCm SDK `10.2.0a20260930`, hipBLASLt 1.5.0 (table 100500).
- Both arms used the same built binary and configuration. That binary contained a guarded PLE-prefetch experiment, but `STRATA_PLE_PREFETCH_RAM` was unset in both arms, so the experiment was inactive.
- The installed custom model was labeled `Huihui Qwen3.8 Flash Next Swift IQ2_XS` and reported model ID `swift-qwen3.8-flash-next-custom-huihui-qwen3-8-flash-next-swift-iq2-xs`. Its two GGUF shards were 39,788,473,344 and 28,363,693,824 bytes. Local cache metadata records revision `06a318de4011598a142ee54bcfec47c6921c958e`, but does not identify a repository. The [Huihui model page](https://huggingface.co/huihui-ai/Huihui-Qwen3.8-Flash-Next-abliterated-v2-GGUF) is a public candidate with matching Swift IQ2_XS filenames; its association with this installed model is unverified.

Shared serving settings were a 32K context, int8 KV cache, vision off, parallelism 4, batch 4, MTP Q2_0 S2, expert cache auto, and prefill auto. Each server handled one active request at a time. Neither arm passed `--ple-io`; `STRATA_PLE_AUTO_MMAP` was unset in both. The only arm-level environment difference was `STRATA_PLE_AUTO_RAM`.

## Request and output checks

After one excluded warm-up, each fresh process served the same six streamed requests serially: three 519-token short prompts and three 4,053-token prompts, with a 512-token output cap, temperature 0, thinking disabled, and zero cached prompt tokens. The actual output lengths and client timings are in [`results.json`](results.json); prompt text and generated text are omitted.

All six response SHA-256 hashes matched across A1/A2/A3/C1/C2/C3 and the installed official Strata 0.1.70 package (built from `b9edd9dbeb0b`) for the same requests. The official package was a parity reference only, not part of the startup timing comparison. This checks output identity for these requests; it is not a broader quality evaluation.

Every run returned `/health` with status `ok` and `loaded=true`, returned the expected ID from `/v1/models`, completed all six streams, and shut down cleanly. The listening port and child engine process were absent after shutdown.

## Limits

- This is a six-run, single-machine startup comparison, not the standard `strata bench run` protocol and not a general model-performance result.
- The OS file cache was not flushed, so cache state was uncontrolled. The runs were sequential and no thermal or clock trace was available (`amd-smi` was unavailable). Background workload was not recorded.
- C3's direct-read warning is material: `STRATA_PLE_AUTO_RAM=0` can reduce startup time and memory pressure while leaving a slow direct PLE path. Test the prompt workload and storage device before using this override.
- No source change or default change is proposed by this report.

The sanitized per-run records are in [`results.json`](results.json); selected engine output is in [`engine-log-excerpt.txt`](engine-log-excerpt.txt).
