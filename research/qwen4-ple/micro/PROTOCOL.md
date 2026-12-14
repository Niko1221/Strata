# Qwen4 Lite mapped PLE transfer pilot · 2026-12-14

Frozen before timing. This pilot uses the Q4 Lite CUDA kernels linked by
`ple_iq4nl_dequant_test`. It is separate from the model pilot in the parent folder.

Run sequentially, one process per GPU, with exactly the intended card visible
through `CUDA_VISIBLE_DEVICES`. Use a fresh file for each run. Preserve partial
outputs and failure logs. Record interruptions, keep the existing resource guards
and only repeat a failed or interrupted run. Use the first valid complete run on
each device, with no outlier removal, optional stopping or extra scored runs.

    micro.exe 5060ti 5060ti.csv
    micro.exe 3080 3080.csv
    python -B analyze.py 5060ti.csv 3080.csv

Both arms use the same synthetic rows in the same order. Input comes from
MT19937 seed 20261214, using signed finite binary16 scales with exponent fields
6–8, random nibbles and a +0 sentinel for the final head per token. A copies
8,192 predecoded bytes/token from mapped host memory. B copies 1,152 IQ4_NL
bytes/token to a device scratch buffer and dequantizes there. Both write the same
FP32 destination. Require bitwise equality to CPU decoding in all eight graphs
per card before timing. Abort on any mismatch or CUDA error.

Use widths 1, 3, 8, 16 in that order. At each width, warm both graphs with 256
alternating A,B launches per arm. Collect 30 pairs. Each pair uses a fresh fair
AB/BA assignment modeled by the next SplitMix64 high bit (1 means BA). Seed
each cell with 202612140000 + width, plus 100 for the RTX 3080. Do not rebalance.
Each arm records elapsed CUDA event milliseconds over 512 repeated launches
of one graph on the same nonblocking stream. Synchronize its stop event before
the next arm. Write raw values after both arms. Replays are subsamples, not
independent observations.

The primary contrast is D = (A_ms − B_ms) × 1,000 / 512 in µs per graph.
Positive favors B. At each device and width use an exact two-sided paired
sign-flip randomization test with sign count as the statistic. Under a sharp
null of no assignment effect and no carryover or interference, condition on
the time slots and ties. Independent fair assignments make the positive count
Binomial(n, 1/2) for n nonzero D values. Use twice the smaller inclusive tail,
capped at 1, with p = 1 for all ties. Apply Holm step-down to the fixed family
of eight tests at 0.05, requiring all 240 pairs. Report both raw and adjusted p.

Describe each cell with arm medians, paired median D and D order statistics
10 to 21 (one-based), including ties. This is a descriptive ordinal interval
with nominal 95.72% coverage for an independent continuous sample median.
Sequential machine timings may be dependent. These intervals have no family
coverage guarantee. CUDA timings include stream and replay gaps. They exclude
CPU row gathering, disk I/O, model execution and service latency. Do not
extrapolate the measured contrast to full-model throughput or other systems.
