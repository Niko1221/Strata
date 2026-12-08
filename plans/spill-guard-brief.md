# The CUDA spill guard on arm64: what it is, what was measured, what the owner can decide

Explained before any change, as asked. Nothing in the branch changes the gate.

## 1. What the guard is, and what a spill costs

`tools/check_cuda_spills.py` (its own docstring is the spec) checks that no **release** CUDA kernel puts anything in
local memory. A kernel short of registers — or one that keeps a per-thread array the compiler cannot promote — spills
to local memory, and "every access there is a round trip to device memory through L1, in the hottest loops the engine
has". `ptxas` only reports it with `-Xptxas -v`, but the numbers are written into every object:
`cuobjdump --dump-resource-usage` gives `REG`/`STACK`/`LOCAL` per entry function and per SASS architecture, so the
check reads libraries that were built anyway and **needs no GPU**.

The rule, verbatim: *every kernel must have `STACK 0` and `LOCAL 0` on every `sm_` in the library, unless `ALLOWED`
below carries an entry for it with the measured allowance*. A byte over the allowance fails; a kernel with no entry
fails with any of either. Kernels vendored from llama.cpp (demangled name with no `::`) are skipped: they are
llama.cpp's to gate, and every kernel Strata wrote sits in `strata::` or an anonymous namespace.

## 2. The two mechanisms, and what "no baseline for sm_110" changes

| mechanism | where | what it does |
| --- | --- | --- |
| code-side allowance tables | `tools/check_cuda_spills.py`: per kernel name, per arch, the measured maximum `(STACK, LOCAL)` — merged into `ALLOWED` "by max, never lowered". Coverage today: `sm_86` 56 keys, `sm_89` 52, `sm_120` 45, **`sm_110` 35** (this PR's `_SM110_ALLOWED`, commit `720fcef6f`), **`sm_121` 33** (`_INT3_ALLOWED`, upstream, "never measured before" when it landed) | a listed kernel may spill up to its bytes; any growth fails; an unlisted kernel fails at all |
| known-violations baseline | `tools/cuda_spill_baseline.json`: per architecture, exact instance names with the bytes measured and the reason `"inherited, not yet fixed"`. Present: `sm_120` 2, `sm_86` 2, `sm_75` 2, `sm_60` explicitly `null` | a listed instance at/below its bytes passes as known; a new instance or a grown one fails. `--print-baseline` prints the entries for what was found — how the file was made |

The sentence that decides arm64 today:

> An architecture with no baseline … prints "no baseline for <sm>" and its violations **fail as before**.

Our census printed exactly that (`no baseline for sm_110: its … violations cannot be told from new ones (baselines:
sm_120, sm_75, sm_86)`): **there is no baseline entry for `sm_110` or `sm_121`**, so every arm64 violation is counted as
"not allowed" whether or not it predates the branch.

A third fact outranks both: in an ordinary arm64 **test** build the guard does not run at all.
`engine/cmake/backends/cuda.cmake` (`strata_cuda_spill_guard`, line 296) registers the test over the release libraries
`strata_kernels … strata_pf_fp4`; where those are not built the tool exits 77 and ctest's `SKIP_RETURN_CODE 77` skips it.
So on the Thor the guard has only ever run when I pointed it at a fat release tree by hand. In the 419/423 ctest run
this branch reports, the guard is not among the failures because it is skipped.

## 3. What was measured (fat release build on this Thor, `ARCHS="121;110"`)

Raw census: `docs/bench-results/2026-12-05-community-jetson-thor-sm110-0227/tests/spill-guard-census.txt`

| library | kernels | use stack/local | **not allowed** | of which |
| --- | ---: | ---: | ---: | --- |
| `libstrata_kernels.a` | 2793 (5586 entries) | 870 | **20** | 9 `sm_110`, 11 `sm_121` |
| `libstrata_core.a` | 1 | 0 | 0 | |
| `libstrata_engine.a` | 2 | 0 | 0 | |
| `libstrata_prefill.a` | 76 | 10 | 0 | all 10 are already allowed |
| `libstrata_qwen35.a` | 71 | 8 | **6** | 3 `sm_110`, 3 `sm_121` |
| `libstrata_pf_own.a` | 167 | 68 | **50** | 22 `sm_110`, 28 `sm_121` |
| `libstrata_pf_fp4.a` | 18 (on **`sm_121a`**) | 0 | 0 | |
| **total not allowed** | | | **76** | **34 `sm_110`, 42 `sm_121`** |

Two things the raw file makes clear and my first summary did not:

- **Sizes are small.** Every one is `LOCAL 0`; the `STACK` values run 8 B ×16, 16 B ×28, 24 B ×15, 32 B ×18, 40 B ×4,
  48 B ×2, 56 B ×2, 64 B ×3, 72 B ×2, 88 B ×2. These are ptxas spill frames under launch bounds, not big per-thread
  arrays.
- **They are concentrated.** By object: `moe_fused_iq_q36.cu.o` 38, `moe_fused_iq.cu.o` 12, `q36_engine.cu.o` 6,
  `iq_kernels.cu.o` 5, `dflash2.cu.o` 5, `fused_gr.cu.o` 4. By namespace: `strata::prefill::fused_q36` 38,
  `strata::kernels::{anonymous}` 19, `strata::prefill::fused` 12. They are Strata kernels, not vendored ones, and most
  of them postdate the arm64 allowance tables — which is the honest reason they are unlisted rather than forgiven.
- `libstrata_pf_fp4.a` compiles for `sm_121a`, a spelling no allowance table knows. It is clean today; a spill there
  would be ungated in a different way.

## 4. Options, with what each buys and costs

**(a) Write arm64 baselines** — `check_cuda_spills.py --print-baseline …` over a fat arm64 release build, merged by
hand into `tools/cuda_spill_baseline.json`, one entry per instance, reason `inherited, not yet fixed`.
*Gains:* arm64 is gated exactly like `sm_120`; any **new** spill on `sm_110`/`sm_121` fails, and the 76 stop being
noise. Also the natural place to record `sm_121a`. *Costs:* ~76 reviewed lines, and it freezes today's fused-prefill
spills as acceptable; the baseline file warns "another CUDA toolkit may list a slightly different set of instances;
add what it measures here, never raise a number to hide growth". *Work:* review time, no code.

**(b) Keep arm64 ungated, and say so in the docs.** *Gains:* nothing is claimed that was not run. *Costs:* no
protection on the platform with the least memory headroom; readers of the Thor row may assume the guard passed. Upstream
already lives with this shape for `sm_60` ("about 400 violations, nothing measured per instance"), so (b) is normal,
just weak. This is what the branch does now.

**(c) Cap per architecture instead of per-instance lists.** *Gains:* survives renames and template churn — with
templated kernels (`launch_chain<…>`, `native_kernel<22,true,4,512,false>`) per-instance lists age fast. *Costs:* a new
spilling kernel under the cap passes silently, which is the exact thing the guard exists for; and it is a different
mechanism from x86's.

**(d) Fix the kernels.** 38 of the 76 are in `strata::prefill::fused_q36` (`moe_fused_iq_q36.cu.o`), 12 more in
`strata::prefill::fused`; 44 of the 76 are 16 B or 24 B, which usually means one or two live values pushed out by
launch bounds rather than an array design. *Gains:* the SoC that can least afford a device round trip stops paying
one, and the baseline question goes away. *Costs:* real kernel work plus re-measurement, and it touches the fused q36
prefill path that the December numbers show is working (prompt 1353-1508 tok/s at 4K/16K on Qwen3.6).

## 5. Recommendation

Two things, in this order:

1. **Fix the CI gap the census exposed.** The guard never runs on arm64 today, in this branch or upstream: the test
   build has no release CUDA libraries, so it exits 77 and skips. A baseline nobody runs is not a gate. Either build
   the release library set in the arm64 CI job (the fat `ARCHS="121;110"` shape this branch already documents) or
   say plainly in the Thor row that arm64 is ungated.
2. **Then, if the guard is going to run, write the arm64 baselines** with `--print-baseline` over the fat build and
   merge by hand: 76 entries, all of them small (`STACK` 8 B ×16, 16 ×28, 24 ×15, 32 ×18, 40 ×4, 48 ×2, 56 ×2, 64 ×3,
   72 ×2, 88 ×2; `LOCAL 0` everywhere), concentrated in `strata::prefill::fused_q36` (38 instances,
   `moe_fused_iq_q36.cu.o`), `strata::kernels::{anonymous}` (19) and `strata::prefill::fused` (12). Note in the
   baseline `_about` that `libstrata_pf_fp4.a` compiles for **`sm_121a`**, a spelling no table knows: it is clean
   today, and a spill there would be missed twice over.

If maintainers would rather not freeze those numbers, option (d) — fixing the fused q36 spills — is the better answer
for the platform that can least afford a device round trip, and 44 of the 76 instances are 16 B or 24 B, which is
usually one or two live values pushed out by launch bounds rather than an array design.

**The measurement that would settle it:** take the worst offender (`moe_fused_iq_q36.cu.o`, the
`prefill::fused_q36::native_kernel<…>` family, 16 B stacks ×38) and re-run the standard suite's `prompt-4k`/`prompt-16k`
cells with that kernel's stack forced to zero (split the body or lower its launch bounds). If prompt throughput moves
under 1 % on the Thor, a baseline is the honest choice; if it moves more, the kernels are worth fixing first.
