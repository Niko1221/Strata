# Hy4-Flash SQ-64 on the Jetson AGX Thor (sm_110): placement, prefill chunk, Engram, context

Same machine and code as [the December report](../README.md). The model is the official `.strata` set pinned by
`terminal/strata_control/hy4_family.py`, all three files verified by size on disk:

| file | size |
| --- | ---: |
| `Hy4-Flash-SQ-64.strata` | 62,030,467,072 B |
| `Hy4-Flash-Engram-Q8.strata` | 67,584,905,216 B |
| `Hy4-Flash-Vision.strata` | 934,092,800 B |

The engine is `strata-hy4` built on the machine for `sm_110` (`-DSTRATA_BUILD_HY4=ON`, the bundled
`third_party/zstd-dec` rather than `libzstd.so.1`, `RUNPATH $ORIGIN`) and packaged as a shape component:
`id strata-hy4`, `shape hy4`, `platform linux-aarch64`, `variant cuda13`, `archs sm_121, sm_110, compute_110`,
`min_driver nvidia 580.00`. The arch list has to be `121-real;110-real;110-virtual` — an ordinary `121;110`
configure builds cubins for both but **no PTX**, so the first package this run made advertised `compute_110` (and
`sm_121`) in its manifest while carrying `sm_110` code only. Rebuilt with the fat list and re-checked on the
packaged file:

```sh
/usr/local/cuda/bin/cuobjdump --list-elf  <package>/strata-hy4   # 2 sm_110 + 2 sm_121 cubins
/usr/local/cuda/bin/cuobjdump --list-ptx <package>/strata-hy4   # 2 compute_110 PTX
python3 tools/packaging/package_engine.py --verify <package>     # ok
```

and it serves the same as the arm-by-arm baseline: `fat-base` **17.1 tok/s serial, 16.2 four-up, TTFT 0.64 s**
(the controlled baseline below is 17.1-17.3), so the arch-consistent package is what the numbers stand on.
`strata-hy4 --version` prints `0.1.67` — `HY4_VERSION` in `engine/src/hy4flash/run/hy4_main.hip.cpp` defaults to the
0.2.21-era engine numbering and nothing in the build passes it; the package version is the engine release. Nothing
compares them, and the same mismatch exists in today's x86 packages. The tokenizer is Tencent's (`tencent/Hy4-flash`: `tokenizer.json`,
`chat_template.jinja`), and the run config carries `"arch": "hy4flash"` - Hy4's own tokenizer declares
`"pre": "deepseek3"`, so a config without an arch is read as a retired DeepSeek config and the server stops
before the engine starts (the Terminal writes that key; a hand-written config has to as well).

`strata bench run --suite serving-smoke --repeat 3 --request-timeout 600`, one server per arm. The serving shape:
`--max-context 32768 --chunk 1024 --draft dfly2 --vram-experts-gb 40 --ram-experts-gb 48`. Note what those two
expert figures mean on this part: both address the **same 122.8 GiB pool**, so this is "40 GiB of the hottest
experts resident, the rest of the copy in the same memory", not a GPU pool plus a RAM pool.

## The arms that matter were run interleaved, twice each

The first pass (one run per arm, in sequence) put 9.0 tok/s on the baseline and 17.3 on `--chunk 2048` and looked
like a huge chunk effect. It was the session: the first arm ran with the 62 GB pack cold in the page cache and the
later ones warm. Re-run interleaved (`p1`, `p2`) with a warm cache, the chunk effect disappears and the placement
effects are the real ones:

| arm | serial tok/s (rounds) | median | four-up tok/s | median | serial TTFT s | vs baseline |
| --- | --- | ---: | --- | ---: | ---: | --- |
| baseline (`chunk 1024`, `dfly2`, no Engram, experts 40/48) | 17.3 17.1 | **17.2** | 16.9 16.1 | **16.5** | 0.62 | - |
| same arm, the arch-consistent fat package (`sm_121`+`sm_110`+PTX) | 17.1 | 17.1 | 16.2 | 16.2 | 0.64 | −0.6 % serial (a rounding step) |
| `--max-context 131072` | 17.2 17.4 | 17.3 | 17.0 16.9 | 16.9 | 0.62 | +0.7 % serial, +2.8 % four-up (2/2) |
| `--engram Hy4-Flash-Engram-Q8.strata` | 15.0 13.6 | 14.3 | 14.3 15.2 | 14.8 | 0.61 | **−16.9 % serial, −10.4 % four-up (0/4)** |
| `--vram-experts-gb 24` | 12.5 12.5 | 12.5 | 12.5 12.3 | 12.4 | 1.02 | **−27.2 % serial, −24.6 % four-up (0/4)** |
| `--draft off` (first pass, one round paired against `chunk 2048`) | 13.7 14.1 | 13.9 | 14.5 14.5 | 14.5 | 0.58 | −19.5 % serial, −12.6 % four-up |

What to set on a Thor, from this: keep the drafter (`dfly2` is worth ~24 % serial against `off`), give the resident
expert budget all the room the pool can spare (dropping it from 40 to 24 GiB costs a quarter of the throughput),
and leave the **Engram shard off** unless its recall is actually wanted - reading it on demand from this NVMe costs
10-17 % of throughput. **128K context is free**: on this pool SQ-64 at 131072 measured the same as at 32768
(17.3 vs 17.2 serial, TTFT 0.62 s), which is what `hy4_fit.py`'s unified-memory rule predicts for one pool.

Load times: with the pack cold in the page cache, ~15 min to a healthy server; with it cached, 15-45 s. That is a
storage question, not an engine one, but it is what makes a Thor look "stuck" on the first start of the day.

## The first pass, kept as it was run

Not comparable across rows (session/cold-cache effects, see above); kept because it is what was measured:

| arm | serial tok/s | serial TTFT s | four-up tok/s | four-up TTFT s |
| --- | ---: | ---: | ---: | ---: |
| `--chunk 1024 --draft dfly2` (first arm of the session) | 9.0 | 2.30 | 8.6 | 22.2 |
| `--chunk 2048 --draft dfly2` | 17.3 | 0.64 | 16.6 | 6.2 |
| `--chunk 1024 --draft off` | 13.6 | 0.57 | 14.0 | 3.7 |
| `--chunk 1024 --engram` | 13.2 | 0.64 | 14.3 | 3.7 |
| `--chunk 1024 --vram-experts-gb 24` | 13.4 | 0.99 | 12.1 | 9.0 |
| `--chunk 1024 --max-context 131072` | 17.3 | 0.64 | 17.0 | 3.1 |

And the chunk-size pair from that pass, interleaved (`r1`, `r2`): `--chunk 2048` measured −0.1 % serial /
−0.3 % four-up against `--chunk 1024` - no effect, which is why the controlled table above uses 1024.

## Not measured here

`parallel-mixed-v1` (the four-way serving suite with its longer phases) did not complete on this part: 7 of 10
phases, with `--request-timeout 600`. `serving-smoke`'s own four-up phase does pass (16.5 tok/s total). Picture
reading (the Vision shard) was not exercised by these suites; the file is present and its size verified.
