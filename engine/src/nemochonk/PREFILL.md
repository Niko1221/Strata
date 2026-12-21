# Opt-in Turing MXFP4 prefill for GGUF

Set `STRATA_NC_FAST_PREFILL=1` before starting `strata-nemochonk` to use FP16
WMMA for grouped MXFP4 experts on sm_75. The default remains off. Activation
storage stays BF16 and accumulation stays FP32. FP16 inputs have a narrower
range, so identical output tokens are not guaranteed.

The same opt-in enables the existing PCIe staging policy for MXFP4 experts on
sm_75. Use `STRATA_PCIE_COLD_PREFILL=0` to test resident experts only or
`STRATA_PCIE_COLD_PREFILL=1` to stage host experts on every eligible prefill.
Staging trades VRAM and PCIe bandwidth for less CPU work. It can slow short
prompts on narrow links. Measure both prefill and decode on the target system.

Run `nc_unit_test` on Turing to compare a 61-token group, including a partial
last tile, against the non-WMMA kernels. The separate timing check uses
64 groups of 32 tokens each.
