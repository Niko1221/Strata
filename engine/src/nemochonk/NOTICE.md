# NemoChonk engine: third-party notices

## alesha-pro (MIT)

The sm_86 work of the fork branch `mistral5-nano-sm86` (https://github.com/alesha-pro/Strata/tree/mistral5-nano-sm86, commit
347f7427e6 "Add sm_86 CUDA rewrite for Mistral 5 Nano 95B-A7B (1x to 4x RTX 3090)", Copyright (c) 2026 alesha-pro) showed which
techniques fit the Ampere class. `ncx/ncx_sm86_experts.cuh` uses their MXFP4 decode idea (a PRMT lookup that turns four E2M1
nibbles into four packed int8 values for dp4a, `nc_mxfp4_decode_sm86.cuh`) and their int8-activation dp4a expert scheme; the
constants were re-derived and are checked against the float kernels (`ncx kbench`). No source file of the fork is copied. The
fork's hot-expert profile, live-cache swap budget and split-early CPU policies (its `SM86_OFFLOAD.md`) were studied but are not used:
the ncx pool seeds from the pack's STRP prior, admits by LRU and has its own copy overlap and CPU experts.
