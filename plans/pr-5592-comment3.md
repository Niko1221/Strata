**Qwen4-35B-A3B asked about, so it was measured — and it splits the PR's claim in two.**

The v0.2.26 release publishes an aarch64 engine for that family: `strata-q4-lite-0.1.74-linux-aarch64-cuda-cuda13.tar.gz` (605 MB). On this Thor:

```
manifest      archs ["sm_121","compute_121"]   min_driver nvidia 580.65
cuobjdump     32 sm_121 cubins, no sm_110
Terminal      q4_lite 0.1.74  808 MB  cuda-cuda13   not for this computer
              It does not include support for this computer's graphics card.
```

So the arm64 feed's **shape-engine rows have exactly the three-part problem this PR fixes for the main engine** — no `sm_110` machine code, `compute_121` PTX that cannot JIT down to `sm_110`, and a driver floor above what L4T R38 reports. `q4_lite` 0.1.74, `hy4` 0.1.67 and `inkling2` 0.1.73 are all published that way (`ling32`'s aarch64 row lists `sm_75…sm_120/compute_120`, which is not the arm64 card list either — probably a copy-paste, worth a look).

Built by this branch instead — `SHAPE=q4_lite ARCHS="121;110" engine/spark/build_engine.sh` on the machine, engine 0.1.75.0 — the same geometry is accepted by the same Terminal (`q4_lite 0.1.75.0 … in use, newest`), and the model **serves**:

| cell (median of 3, `standard-v1`, 32768 / 4 slots, Compact `.strata` + PLE-Q8_0 + MTP) | prompt tok/s | decode tok/s | TTFT s |
| --- | ---: | ---: | ---: |
| short | 118.2 | 43.3 | 0.41 |
| prompt-4k | 903.0 | 41.5 | 4.51 |
| prompt-16k | 853.2 | 42.2 | 19.20 |

Sanity 9/12 (tool_call 4/4, retrieval 3/4, instruction 2/4). The suite stamps the run `nonconforming` for a bookkeeping reason, not a serving one: it wants a model file to hash and a `.strata` pack hands it none. Data in `docs/bench-results/2026-12-05-community-jetson-thor-sm110-0227/qwen4-compact-32k-standard/` (run `20261205T161712Z-99eaff41`), written by `strata bench run`; the model files are the ones the Terminal downloaded and hash-checked from the public `strata-engine/Qwen4-35B-A3B-Strata` repo (Compact 11,489,329,152 B, PLE-Q8_0 21,760,423,792 B, MTP 375,226,368 B, Vision 893,190,144 B). Engine's own placement lines are quoted in the report (`experts: 10240 in VRAM (8.00 GiB) … card free before 75.98 GiB`, `load 3.2 s`).

Two things that cost me time and are worth writing down for the next person packaging a shape engine:

- `package_engine.py` ships only the entrypoint unless you pass `--include 'strata-q4-lite'`. A component missing that program makes the Terminal say **“needs a newer engine than the one installed”** — a version message for what is actually a missing file.
- The shape arch list has to be `121-real;110-real;110-virtual`; a plain `121;110` gives cubins for both but no PTX, and the manifest then advertises `compute_110` the binary does not carry (same trap as the hy4 package).

Whether the feed should re-publish `q4_lite` / `hy4` / `inkling2` with `sm_110` is a release decision, not something I'll claim from a community branch — but the branch's script produces them (`SHAPE=… tools/packaging/build_cuda_linux_aarch64.sh`, default `ARCHS="121;110"`), and the Qwen4 numbers above are what a Thor gets when it does.
