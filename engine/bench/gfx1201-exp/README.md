# gfx1201 CPU exponent for HIP-matched expert projections

On gfx1201 the HIP SwiGLU uses `__expf(-gate)`. Host `exp2f` can differ by one
FP32 step. If this changes a later Q8 activation scale, moving an expert can
change the down projection even when gate and up matched bit for bit.

For a Linux x86-64 GCC/Clang HIP build, set `STRATA_GFX1201_SWIGLU_TABLE` to
the path of a generated table before starting the process. Enable
`STRATA_Q5K_HIP_PARITY=1` and/or `STRATA_Q6K_HIP_PARITY=1` for the
corresponding expert projections.
The CPU worker uses the table only on those gate/up paths and only if every
visible HIP device reports gfx1201. With the setting unset the worker does no
GPU discovery or table I/O. A different or unknown ISA or an invalid table
uses the existing CPU exponent. Select visible devices before starting Strata.
The table targets the tested gfx1201 instruction sequence and rounding mode.
Recheck the calibration when changing the HIP toolchain or device.

## Reproduce the table

Build these tools from the repository root on little-endian Linux. Select the
R9700 with `HIP_VISIBLE_DEVICES`. The capture uses synthetic floats only and
writes about 2.25 GiB of calibration data. `pack` checks the expected SHA-256
and replays all 570,425,344 captured finite inputs before writing the table.

```sh
hipcc --offload-arch=gfx1201 -std=c++17 -O3 engine/bench/gfx1201-exp/capture.hip -o capture
c++ -std=c++17 -O3 -Iengine/include engine/bench/gfx1201-exp/pack.cpp -o pack
./capture positive-grid positive.u32
./capture negative-grid negative.u32
./capture reference reference.u32
./pack positive.u32 negative.u32 reference.u32 gfx1201-exp.map
sha256sum gfx1201-exp.map
```

Expected SHA-256 is `5b63ed459bf49d333ea9c6db826f3e61a1397e2ed664016081a921aa25ce8aed`.
At first use the loader verifies and keeps a process-private 20,972,920-byte
snapshot. The startup cost and table memory apply per process.

## Verify

```sh
cmake --build build --target gfx1201_exp_test q6k_hip_group_test
ctest --test-dir build -R '^(gfx1201_exp|q6k_hip_group)$' --output-on-failure
./build/gfx1201_exp_test ./gfx1201-exp.map
```

The normal CPU test covers missing/truncated/corrupt tables, architecture
selection, and host fallback. The optional argument checks recorded gfx1201
outputs on both signs and around lookup boundaries. The packer performs the
full comparison against the supplied GPU capture. On a separate nine-vector
expert replay, all 4,608 exponent and 4,608 SwiGLU values matched recorded
gfx1201 outputs. These are arithmetic comparisons on one GPU architecture.
