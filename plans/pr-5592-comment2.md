Two packaging/test findings from finishing the Hy4 side, both now in `docs/JETSON_THOR.md`:

**1. The hy4 shape package needs the fat arch list, or its manifest lies.** A `121;110` configure of `STRATA_BUILD_HY4=ON` emits cubins for both architectures but **no PTX** — the first package this run produced advertised `sm_121` + `compute_110` while the binary carried `sm_110` machine code only. The arch list has to be the one `engine/spark/build_engine.sh` uses, `121-real;110-real;110-virtual`. Rebuilt and checked on the packaged file:

```
cuobjdump --list-elf  …/strata-hy4   →  2 sm_110 + 2 sm_121 cubins
cuobjdump --list-ptx  …/strata-hy4   →  2 compute_110 PTX
package_engine.py --verify           →  ok
```

and the fat package serves the same as the arm-by-arm baseline (17.1 tok/s serial, 16.2 four-up, TTFT 0.64 s against 17.1–17.3), so the Hy4 numbers in the report stand on the arch-consistent artifact. Related and cosmetic: `strata-hy4 --version` prints `0.1.67` — `HY4_VERSION` in `engine/src/hy4flash/run/hy4_main.hip.cpp` defaults to the 0.2.21-era engine numbering and nothing in the build passes it, while the package version is the engine release. Nothing compares the two (`shape_engine._test_start` only wants the first line to start with `strata-hy4`), and the mismatch is in today's x86 packages too.

**2. `ple_parity` cannot be green on arm64, and that is upstream's design, not a Thor regression.** Its required oracle is the GSQ-RCO **Q2_0** pack at `../Q2_0/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00002-of-00002.gguf`, and the Q2_0 pack's CPU kernels are x86-only (`docs/JETSON_THOR.md` already says so), so no Thor or Spark can install it. `engine/cmake/strata_gpu_engine.cmake` makes a missing required fixture a hard error on purpose — "a test that passes by finding nothing to compare is the failure mode this project keeps re-learning" — so this branch does **not** flip it to a skip from a community PR. If you want arm64 `ctest` to be green, the minimal gate is `SKIP_RETURN_CODE 77` plus a 77 exit on hosts where the pack cannot exist; that is a maintainer call, and the ctest row in the description keeps it as a named failure (419 / 423) rather than a silent skip.


**And the same three-part problem sits in the aarch64 feed's shape-engine rows.** Reading `releases/latest/download/strata-feed-linux-aarch64.json`: `q4_lite` (Qwen4-35B-A3B) 0.1.74, `hy4` 0.1.67 and `inkling2` 0.1.73 are published for `linux-aarch64/cuda13` with `archs ["sm_121","compute_121"]` and `min_driver nvidia 580.65` — no `sm_110` machine code, PTX that cannot JIT down to `sm_110`, and a driver floor above what L4T R38 reports. So Qwen4-35B-A3B does not install or run on a Thor today, and this branch does not claim it does: the shape route goes through the same script this PR fixes (`SHAPE=q4_lite COMMIT=<40 hex> tools/packaging/build_cuda_linux_aarch64.sh`, default `ARCHS="121;110"`), but no shape package was built for `sm_110` in this pass and no Qwen4 model was served. Whether the feed publishes those shapes with `sm_110` is a release decision. (Reading that feed also turned up the `ling32` aarch64 row listing `sm_75, sm_80, sm_86, sm_89, sm_120, compute_120` — not the arm64 card list either, probably worth a look.)

Data slimming on our side: the folder keeps the controlled rounds' raw per-request JSON (compacted, `telemetry_samples` arrays replaced by a count) and the tool's summary JSON for the exploratory single runs — 9.4 MB of everything down to 1.5 MB, PR insertions from 322,929 to ~30,500.
