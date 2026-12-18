# 2026-12-19 default-on research switches (SubQ)

## Overview
Flipped the unset default of the research-implementation switches to ON in the CUDA/shared engine; an explicit `=0` (or the value the code already parsed as off) still turns each one off. Numeric knobs are unchanged.

## Flipped sites
- engine/include/strata/kernels/hp_control.hpp:140 STRATA_HP_RESIDUAL: unset OFF -> ON (`v && v[0]=='1' && !v[1]` -> `!v || (v[0]=='1' && !v[1])`).
- engine/src/kernels/cuda/qsa_select.cu:6852 STRATA_PHOTON_KV: unset OFF -> ON (`v != nullptr && v[0] != '\0' && v[0] != '0'` -> `v == nullptr || (v[0] != '\0' && v[0] != '0')`).
- engine/src/kernels/cuda/kv_stream.cu:278 STRATA_KV_CERTIFIED: unset OFF -> ON (`e != nullptr && atoi(e) != 0` -> `e == nullptr || atoi(e) != 0`). Safe with no bounds: kv_stream_resolve only builds a plan when certified->skip and certified->recheck are supplied; every call site passes the default nullptr, so skip stays null and every page is read.
- engine/src/core/native_dense.cpp:95,97 STRATA_HC_Q8: unset/auto fell back to gfx12/false -> true (explicit 0/other value still off; STRATA_GFX12_DEFAULTS=0 still off).
- engine/src/core/native_dense.cpp:105 STRATA_HC_Q8_ALL_STAGES: unset OFF -> ON (stage-local default inverted).
- engine/src/core/native_dense.cpp:111 STRATA_HC_Q8_INJECT: unset OFF -> ON.
- engine/src/kernels/cuda/fused_gr.cu:10410 STRATA_HC_SOA128: unset OFF -> ON (same wide/tc-mode/device checks; only exactly "1" keeps it on when set).
- engine/src/prefill/prefill.cpp:1155 STRATA_HC_UPMIX: unset architecture table -> ON.
- engine/src/program/generate.cpp:7245-7246 STRATA_HC_REQ8: unset OFF -> ON (multi-GPU still warns and keeps BF16).

## Already ON (no change)
STRATA_HP_LIGHTCONE (hp_control.hpp:132, layer.cpp:1733), STRATA_HC_WIDE (fused_gr.cu:7443), Metal STRATA_HC_Q8 (metal window.cpp:1141). dsv41 sets HP_RESIDUAL/HP_LIGHTCONE to 1 in ds4_main.cpp.

## Not changed
Numeric knobs: STRATA_PHOTON_ROUTER_EPS, HC_SPLIT, HC_PERSIST, HC_Q8_TC, HC_Q8_BF16TC, HC_Q8_FAST, HC_Q8_Q4, HC_Q8_UP_FAST, HC_WIDE_FUSED, HC_WIDE_DOWN_KS, HC_UPMIX_CHECK. SYCL HC_Q8/HC_UPMIX left untouched (backend not built here).

## Verification
Build H:\Strata\default-on-build-subq (CUDA 13.5.37, sm_86;120, Release, Ninja, tests ON, native experts ON): 202/202 targets, exit 0. `strata.exe --version` -> strata 0.12.7.
ctest 10/10 passed (275.17 s): gr_upmix_parity, gr_parity, kv_steps_parity, qsa_parity, qsa_topk_parity, qsa_topk_parity_reg_always, kv_q8_parity, kv_stream_parity, arch_defaults_test, nv_defaults_test.

## Residual risk
HP_RESIDUAL, PHOTON_KV and KV_CERTIFIED have no dedicated unit-test target; they are covered indirectly by the parity suites and the full engine build. The SYCL port keeps its old opt-in defaults.
