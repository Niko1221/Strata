# Windows HIP community benchmark: RX 9070 XT, Qwen4-35B-A3B Q4_K_M, 256K

Measured on 2026-12-10 UTC on one Windows desktop. This is a custom long-output and prefix-reuse experiment, not the Strata standard benchmark. No engine modifications.

## Environment and settings

- RX 9070 XT 16 GiB (gfx1201), Ryzen 7 9800X3D, 64 GiB DDR5; NVMe storage. PCIe width during inference, external power limit and concurrent background activity were not independently quantified.
- Windows 11 26H2 build 26300.10248; AMD driver 32.0.32029.2010; bundled ROCm 10.2.0. Strata Windows HIP q4-lite 0.1.76, aa611eaf7274260499b06b679e5480c39c36c76b; Control 0.1.77.
- Native trunk and expert pack converted from Qwen4-35B-A3B Q4_K_M, with PLE mmap and an existing expert profile. S3 uses the matching native MTP sidecar. Weights and profile are not distributed here. The exact upstream model revision is not asserted. No vision workload.

Common engine arguments (substitute your own artifacts):

    --pack <PACK> --native <NATIVE_TRUNK> --native-dense-gguf <DENSE_GGUF>
    --ple-gguf <PLE_GGUF> --expert-profile <PROFILE>
    --max-context 262144 --kv fp16 --vram-reserve-mib 2048
    --suffix-draft 0 --lookup-max-t 0 --ple-io mmap --conversation-cache-mib 0

| Arm | Additional settings |
|---|---|
| S0 baseline | expert-cache auto; prefill 4096; spec 2 without a loaded draft (no proposals) |
| S0 Auto | Same S0 settings, except prefill auto (effective 6144) |
| S3 Fixed | expert-cache 1265 requested (1355 observed); prefill 4096; spec 3; spec-min-p 0.5; matching sidecar via --mtp; automatic PCIe split |

The JSON includes targeted single-variable screens beyond the headline arms. They are exploratory, not replicated settings recommendations. Tests enforced a 6 GiB free physical RAM and commit-headroom floor.

## Method and results

Run the following to reconstruct a synthetic inventory request without starting an engine:

    python make_request.py --run RUN_ID --model ALIAS > request.json

It writes one request, not a launcher. Send it to a locally running authenticated streaming chat completions endpoint. Use one engine at a time; make the measured cold call with no reusable prefix and repeat the same request immediately in the same process for warm. Verify the cache counters. Cold does not refer to an empty OS file or expert cache. Actual generated lengths are checked against 1024/4096. Tests use seed from the data, temperature 0, reasoning effort high and streaming. Reported speed counts all generated tokens, including reasoning. Hitting the budget without visible content was possible. Client time excludes model loading; TTFT starts at request dispatch and ends on the first non-empty model delta, often reasoning. Engine prompt timing measures newly processed tokens, not wall time.

[results.json](results.json) contains 22 cold/warm pairs (44 measured requests), including exact engine timings and cache counters. Each pair includes the reconstruction seed, number of inventory rows and SHA-256 of the UTF-8 prompt. The request SHA also includes the original model alias and is expected to differ if the alias changes. Timing suffixes are seconds or milliseconds; resource headroom is GiB. Additional arrays include completed process exit codes and separate quality outcomes. No model outputs, raw prompt logs or credentials are included.

Measurements below are medians with [min, max] for replicated arms; the S3 row is a single screen, not an estimate of variance.

| Configuration | Cache | N | Actual prompt tokens | Generated tokens | Prefill tok/s | Decode tok/s | Client TTFT (s) | Client total (s) |
|---|---|---:|---|---:|---:|---:|---:|---:|
| S0 baseline 128K | cold | 3 | 131061 to 131092 | 4096 | 2834.90 [2830.60, 2867.30] | 82.60 [82.30, 82.80] | 46.33 [45.79, 46.40] | 95.84 [95.37, 96.06] |
| S0 baseline 128K | warm | 3 | 131061 to 131092 | 4096 | n/a (prefix replay) | 82.50 [82.10, 84.00] | 0.10 [0.09, 0.10] | 49.74 [48.87, 49.98] |
| S0 auto 128K | cold | 3 | 131061 to 131092 | 4096 | 3231.10 [3223.10, 3271.50] | 82.60 [82.50, 85.00] | 40.65 [40.16, 40.75] | 90.23 [88.34, 90.37] |
| S0 auto 128K | warm | 3 | 131061 to 131092 | 4096 | n/a (prefix replay) | 83.30 [82.50, 85.30] | 0.09 [0.09, 0.10] | 49.25 [48.08, 49.73] |
| S3 fixed 128K (screen) | cold | 1 | 131081 to 131081 | 4096 | 1991.00 | 118.20 | 65.93 | 100.57 |
| S3 fixed 128K (screen) | warm | 1 | 131081 to 131081 | 4096 | n/a (prefix replay) | 119.90 | 0.08 | 34.23 |

S0 Auto shortened paired 128K cold TTFT from 46.33 to 40.65 s and cold total from 95.84 to 90.23 s. Warm latency was roughly unchanged. S3 Fixed trades slower cold prompt reading for faster long-output decode on warm cache. Avoid interpreting the S3 result as a controlled change of MTP alone: its expert-cache policy is different.

## Capacity, correctness and limitations

- S0 Auto handled 194,172 and 240,191 actual fresh prompt tokens in separate synthetic fixtures. Both passed their strict final check and 3/3 tool steps, with demonstrated prefix reuse. These are capacity checks, not broad agent qualification.
- The separate 30 min 57 s S0 Auto soak completed with no runtime interruption; minimum available physical RAM / commit headroom were 28.16 / 13.96 GiB. Short cases passed 22/22. Full long workflows passed 0/22 under the strict gate; the final turn alone passed 15/22. These failures are retained and not evidence of a KV bug. No desktop IDE qualification was attempted and no matched 4096 vs auto data were collected for that workload.
- This submission is not directly comparable with the existing Windows RX 9070 XT UD-IQ3_XXS report: different trunk, draft and KV format, context limit and generated lengths. See issue #9270 for the separate expert-cache slow-state investigation; this is not a fix.
- One rig, synthetic workloads and limited seeds. No independent VRAM residency or in-task PCIe throughput measurement. No cross-machine ranking or production-readiness claim.
