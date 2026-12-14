# NaN scan of the Metal decode window (dev only)

A debugging aid for "every logit is NaN": it runs the decode window again as prefixes and names the first barrier group that makes a non-finite value.
It is not part of a release build and not in the app bundle: the code is only compiled with `-DSTRATA_METAL_DEV_TOOLS=ON` (CMake option, OFF by default), and
`engine/metal/tools/nanscan.inc` is included by `src/engine/window.cpp` only then.  A release binary has no `STRATA_METAL_NANSCAN` and reads no such variable,
so there is nothing for the settings register to list.

Use (a dev build on the Mac, a model that gives NaN, no streaming: `STRATA_METAL_STREAM=0`):

    cmake -S . -B build-dev -DSTRATA_METAL_DEV_TOOLS=ON && cmake --build build-dev -t strata
    STRATA_METAL_NANSCAN=1 build-dev/strata <the usual arguments of the failing run>      # T = the window size to scan (1 = a decode step)

Output on stderr: the number of dispatches and barrier groups, then for the first group after which the residual (R), FFN write (bo), normalised plane (xn) or
an attention / GDN / router buffer holds a NaN or Inf: the counts per buffer, the group number and each dispatch of the group with its kernel name and the weight
tensors it reads (for example `gr_up blk.0.hc_attn_up.weight`).  "no non-finite ... after any group" means the window itself is clean (look at the head or the sampler).

Found with it: UD-Q8_K_XL stores the hyper-connection down / inject weights as Q8_0 and the up weights as BF16; one kernel choice for both gave NaN from the first
layer (fixed in `Window::gr_read`).
