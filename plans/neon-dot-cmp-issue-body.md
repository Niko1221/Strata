`neon_dot_cmp` fails on aarch64 in the q8_0×q8_0 row of its table; the other three families in the same test are clean.
This is CPU code (NEON), not CUDA, and it fails on the branch that adds Jetson AGX Thor support but also on the code
around it — the test is not arm-new.

### What the test compares

`engine/tests/clean_p2/neon_dot_cmp.cpp:106` registers the pair

```cpp
{"q8_0_q8_0", 34, 34, 32, neon::dot_q8_0_q8_0, neon::dot_q8_0_q8_0_opt, 1, false},
```

* **oracle** `neon::dot_q8_0_q8_0` — the ggml NEON port, `engine/src/quant/arm/arm_dots.inc:774`;
* **opt** `neon::dot_q8_0_q8_0_opt` — Strata's own vectorised kernel, `engine/src/quant/arm/dot_neon.cpp:125`,
  which accumulates into two `float32x4` lanes with `vfmaq_lane_f32` over `dn_dot32` (`vdotq_s32`) products of the two
  half scales, then `dn_hsum(acc0) + dn_hsum(acc1)` and an `std::fmaf` tail;

bit-for-bit, over 1,200,000 random/edge rows from a fixed seed (`std::mt19937_64 rng(20261201)`).

### Observed

```
  MISMATCH q8_0_q8_0 nb=8 wmode=0: oracle 0x1.8ba6p+38  (52c5d300) opt 0x1.8ba604p+38 (52c5d302)
  MISMATCH q8_0_q8_0 nb=8 wmode=0: oracle 0x1.984b0ap+21 (4a4c2585) opt 0x1.984b08p+21 (4a4c2584)
  MISMATCH q8_0_q8_0 nb=5 wmode=0: oracle 0x1.99de1ep+19 (494cef0f) opt 0x1.99de1ap+19 (494cef0d)
FAIL q8_0_q8_0    1200000 rows: 76151 mismatches (0 NaN-vs-NaN)
ok   dispatcher kernel "neon_q8_0_q8_0" equals the oracle (0 / 2000 differ)
ok   q4_K_q8_K     1200000 rows: 0 mismatches (0 NaN-vs-NaN)
ok   dispatcher kernel "neon_q4_K_q8_K" equals the oracle (0 / 2000 differ)
ok   q5_K_q8_K     1200000 rows: 0 mismatches (0 NaN-vs-NaN)
ok   dispatcher kernel "neon_q5_K_q8_K" equals the oracle (0 / 2000 differ)
ok   iq4_xs_q8_K   1200000 rows: 0 mismatches (0 NaN-vs-NaN)
ok   dispatcher kernel "neon_iq4_xs_q8_K" equals the oracle (0 / 2000 differ)
FAILED
```

The non-finite variant, `./neon_dot_cmp 300000 --nonfinite` (registered as `neon_dot_cmp_nonfinite`,
`engine/cmake/backends/clean_p2_neon.cmake:10`), same build, same signature:

```
  MISMATCH q8_0_q8_0 nb=7 wmode=0: oracle 0x1.447644p+23  (4b223b22) opt 0x1.447642p+23 (4b223b21)
  MISMATCH q8_0_q8_0 nb=5 wmode=0: oracle -0x1.736dd6p+16 (c7b9b6eb) opt -0x1.736dd8p+16 (c7b9b6ec)
FAIL q8_0_q8_0     300000 rows: 1217 mismatches (4049 NaN-vs-NaN)
ok   q4_K_q8_K     300000 rows: 0 mismatches (0 NaN-vs-NaN)
```

0.4 % of rows there, also 1-2 ULP; the 4,049 NaN-vs-NaN rows are the test's own "both NaN counts as equal" rule.

76,151 of 1,200,000 rows (**6.3 %**) differ, and they differ by **1-2 ULP of the float32 result** — the three examples
above are +2, −1, −2 in the last hex digit. The non-finite variant, `./neon_dot_cmp 300000 --nonfinite` (registered as
`neon_dot_cmp_nonfinite`, `clean_p2_neon.cmake:10`), fails the same signature on the same build:
`FAIL q8_0_q8_0 300000 rows: 1217 mismatches (4049 NaN-vs-NaN)` — 0.4 % of rows, again 1-2 ULP, with the NaN pairs
counted as matching. `q4_K_q8_K`, `q5_K_q8_K` and `iq4_xs_q8_K` are bit-exact over the same number of rows on the same
machine, in both variants.

### Reproduction

```sh
# any aarch64 build with the NEON quant tier; then
ctest --test-dir <build> -R '^neon_dot_cmp' --output-on-failure
# or directly
<build>/neon_dot_cmp                    # exit 1
<build>/neon_dot_cmp 300000 --nonfinite # exit 1
```

Machine: NVIDIA Jetson AGX Thor (aarch64, 14 cores), Ubuntu 24.04.4 on L4T R38, kernel 6.8.12-tegra, driver 580.00,
CUDA 13.0 / nvcc 13.0.48, gcc 13.3.0. The failing code is the CPU NEON tier
(`-march=armv8.2-a+dotprod+fp16+i8mm`, `-ffp-contract=fast`, `engine/cmake/backends/quant.cmake:100`), so the GPU is
only incidental. Branch `f-4559-thor` of PR #5592 (head `51b077078`), and the same two names were already failing in
the ctest run recorded in `docs/bench-results/2026-12-05-community-jetson-thor-sm110-0227/README.md`. Transcript:
`docs/bench-results/2026-12-05-community-jetson-thor-sm110-0227/tests/neon_dot_cmp.txt` and
`.../tests/neon_dot_cmp_nonfinite.txt`.

### What was checked, and is therefore probably not the cause

* Not the dispatcher: the check that asks the real table (`dot_kernel(Q8_0, Arith::Neon, Isa::Neon)`) bit-compares
  against the oracle and reports 0/2000 — and it must, because that row is registered with `ENTRY`, not `ENTRY_OPT`:
  `engine/src/quant/arm/dot_neon.cpp:287` is
  `ENTRY(Q8_0, Q8_0, q8_0_q8_0),   // the oracle: the optimised kernel measured 2 to 4 % slower than it on an M4`.
  **So the engine does not currently dispatch the failing kernel on arm64**; the failing kernel is exercised by the
  test (and by anything else that calls `dot_q8_0_q8_0_opt` directly).
* Not the half/float scale generators or the row filler: the same filler and the same seed produce bit-exact results
  for the three other families.
* Not `wmode` edge cases: the mismatches are reported at `wmode=0` (ordinary finite scales), not in the
  all-ones/zero/alternating patterns.
* Not CUDA, not the Thor's GPU, not `sm_110`.

### Why it may or may not matter

The dispatcher hands out the **oracle** for this pair today: `engine/src/quant/arm/dot_neon.cpp:287` is
`ENTRY(Q8_0, Q8_0, q8_0_q8_0), // the oracle: the optimised kernel measured 2 to 4 % slower than it on an M4`
(`ENTRY_OPT` exists and is used by other rows; note both macros register the *same* display name `"neon_q8_0_q8_0"`,
so the test's "dispatcher kernel equals the oracle" line is true by construction for this row and does not vouch for
`_opt`). So nothing in serving on arm64 is affected at the moment — the failing kernel is dead code that a parity gate
keeps honest. It becomes live the moment someone flips that row to `ENTRY_OPT` for the speed, and then the results
differ from the oracle by 1-2 ULP on ~6 % of rows.

### Environment

NVIDIA Jetson AGX Thor, aarch64 (14 cores), Ubuntu 24.04.4 on L4T R38, kernel 6.8.12-tegra, driver 580.00, gcc 13.3.0.
The NEON tier compiles with `-march=armv8.2-a+dotprod+fp16+i8mm` and `-ffp-contract=fast`
(`engine/cmake/backends/quant.cmake:100`). Seen on branch `f-4559-thor` (PR #5592, head `51b077078`); the same two
test names were failing before the Thor changes were re-ported, in the 419/423 ctest run recorded in
`docs/bench-results/2026-12-05-community-jetson-thor-sm110-0227/README.md`. **Only this one machine was measured** —
whether the same mismatch appears on Apple Silicon or Neon Spark is unknown here.

### Questions for whoever owns the NEON tier

1. Is bit-parity with the ggml port the intended contract for `dot_q8_0_q8_0_opt`, or is "within 2 ULP" acceptable for
   it (in which case the test row should say so rather than `memcmp`)?
2. If parity is the contract: is the difference the lane-split `vfmaq_lane_f32` accumulation order against ggml's
   per-block scalar `sum += d * dot`, or the `-ffp-contract=fast` in that TU (this branch had to set
   `-ffp-contract=off` for the *host* side of `quantize_act_parity` on aarch64 for a related reason — gcc contracting
   the reference's multiply into a magic-constant trick)?
3. Should the row stay on the oracle, or is the plan to move it to `_opt` once it is both faster and bit-exact?
4. `neon_dot_cmp_nonfinite` (the same binary with `300000 --nonfinite`) fails the same way — one fix, both gates.
