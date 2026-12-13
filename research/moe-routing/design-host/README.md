# Q4 Lite routing experiment

This opt-in experiment follows [Strata issue 9554](https://github.com/Niko1221/Strata/issues/9554).
It targets the common CUDA `strata` engine at [upstream commit 68d642db5](https://github.com/Niko1221/Strata/commit/68d642db54d4e41054f74ff09d9d173dbcaa446d).
The checkpoint still declares eight selected experts out of 256.
The trial selects sixteen at inference time.

**Evidence is limited to static checks and the isolated router.**
All three router variants passed on an RTX 3080 and an RTX 5060 Ti.
The complete engine, combined expert output, model quality and speed remain unverified.

## Static checks

Use Python 3.10 or newer, Git and CMake 3.18 or newer.
Run the command from the Strata repository root. The final argument is a local
Git repository containing the pinned commit. Replace `.` with a relative path
to an upstream checkout if the commit is missing locally.

```sh
python -I -B research/moe-routing/design-host/validate.py .
```

The script reads six pinned Git blobs, applies the three patches in a
temporary directory and verifies byte equality after reversing them.
It checks the order of checkpoint validation and session sizing, inspects
the CUDA branches, and runs 13 CMake script cases with a stub for compiler
definitions. It also checks 104 synthetic rows in Python and five hashes
of the [isolated router inputs](../design-device/README.md).
It leaves the source checkout unchanged. No compiler, GPU or model is needed.

## Patches

Apply the three patches in order to a separate copy of the pinned upstream
tree. The patch paths start at its repository root.

1. [host.patch](host.patch) adds the build switches, geometry and runtime guards.
   The engine checks the trained count before setting both runtime counts to 16.
2. [device.patch](../design-device/device.patch) routes prefill through the
   common selector for K16 and optionally changes its normalization.
3. [combine.patch](../design-device/combine.patch) raises four argument
   limits from 15 to 16 for the trial build. These checks do not establish
   the correctness of the combined output.

Use separate build directories for the three [variants](../design-device/README.md).
The intended target uses `STRATA_GEOMETRY=q4_lite`, `STRATA_ENABLE_CUDA=ON`,
`STRATA_WINDOW_MAX_T=8` and `STRATA_BW_Q4_BUILD=OFF`.
For a two-target build on this machine pass
`"-DCMAKE_CUDA_ARCHITECTURES=86-real;120a-real"` to CMake, including
the quotes around the semicolon-separated option. Use the same target list
for each arm. Blackwell-only sources retain their own target properties.
Test each card separately with a single visible device.
The experimental switches default to off. Keep the unmodified upstream
source as the full-engine baseline.

## Intended scope

One visible CUDA GPU at ordinal 0, a native 40-layer GGUF pack and one
text stream. A future trial needs `--serve --spec 2 --suffix-draft 0 --lookup-max-t 0`,
`--prompt-cache 0 --conversation-cache-mib 0` and read-only expert profiles.
Exclude MTP, other drafting, batching, Loop adapters, peer or remote
experts, split layers, persistent caches and routing overrides.
These patches have no effect on an installed engine by themselves.
