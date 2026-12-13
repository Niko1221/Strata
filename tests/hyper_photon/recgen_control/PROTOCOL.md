# Periodic full refresh on a controlled recurrence

This plan fixes a second run after the exploratory timings in
[`results.csv`](results.csv). The pilot motivated the hypotheses. It will not
enter the new tests. The sampling units are randomized runs on this PC.
The 256 deterministic inputs are not independent observations.

## What could disprove the predictions

Use the integer transition, fixed 256 chunks and initial state in
[`recgen_replay.py`](recgen_replay.py). The distance is the maximum absolute
coordinate difference in units of 1/256. With an additive one-tick input
error, the input sensitivity and the propagation factor both equal one.
At each complete period, before the refresh, the error must reach K/256.
After replaying the full prefix, both coordinates must equal the reference.
There is no refresh after chunk 256. For m = floor(255/K), the number of
replayed chunks must equal K m (m + 1)/2. A single disagreement fails the
check. No significance test is appropriate for these exact equalities.

Recompute just the most recent chunk as a negative control. After m such
refreshes the last boundary error must equal m (K - 1)/256. In particular,
at K = 2 it must be 127/256. A separate finite enumeration will check the
nonexpansive inequality with signed and zero residuals, allowing nonzero
initial error. Reject on any counterexample within the assumptions. An
expanding control must expose the failure of the unweighted bound outside
those assumptions. Enumeration does not replace a general proof.

## Paired timing experiment

Use CPython 3.12 on Windows x64, one thread on a Ryzen 5 4500. Keep other
services running. Make no adjustment for OS scheduling, temperature, cache
state, CPU frequency or background load. Warm up twice per period. Use a
fresh process, a single random.Random(20261213) stream and exactly 30 rounds.
In each round shuffle the five adjacent pairs from (1,2), (2,4), (4,8),
(8,16), (16,32). For each pair independently draw getrandbits(1). Run the
larger period first if the bit is one. Each arm times four full traces with
perf_counter_ns. Check the final state outside the timed section. Keep both
times and their order. Divide each by 1024 and then by 1000 for microseconds
per generated chunk. This measures the whole loop including replay.

Record all 150 pairs and 300 arms. The endpoints occur 30 times each and the
four inner periods 60 times each. Discard no outliers. Retain interrupted
runs separately and repeat from the beginning only if the run is incomplete,
the prescribed checks fail or the resource guard stops the process.

## Inference

For each adjacent pair calculate the smaller-period time minus the
larger-period time. A positive difference favors the longer period.
Under a sharp null of no period effect on either slot and no carryover,
the randomized within-pair order gives either sign equal probability,
even if slot times drift. Count exact ties separately. For n non-ties and
k positive signs, use twice the lower binomial tail through min(k,n-k)
with probability 1/2, capped at one. An all-tied contrast has p = 1.
Apply Holm's step-down adjustment to these five two-sided tests together,
with familywise alpha 0.05. A directional speed claim for a pair requires
both an adjusted p at most 0.05 and a positive median difference.

Report all five paired medians and central order-statistic intervals with
at least 95% nominal coverage for a population median (ranks 10 and 21
for 30 observations). These intervals are pointwise, not simultaneous.
Their population interpretation requires independent identically distributed
pairs. Timing drift and carryover may limit it. Also report the per-period
sample medians and the descriptive nondominated points for error and time.
No causal or model-level claim about Qwen, QSA or physical throughput follows.

## Finite challenge fixed before collection

Use three steps, K in {1,2,3}, and the origin as the reference start.
In integer ticks (256 per unit) take every sequence of the maps
(x+1,y-1), (-y,x) and (abs(x),min(x,y)). Independently add (a,-a) for
a in {-1,0,1} at every approximate step and at every joint refresh,
including the initial boundary. Set eta and delta to the largest absolute
boundary and step perturbations respectively, in state units. At each
update require distance <= eta + sum of local errors since refresh
<= eta + K delta. Require 19,683, 6,561 and 2,187 trajectories by period,
or 28,431 trajectories and 85,293 updates in total.

Require two failed comparisons for claims outside the assumptions. Three
steps of doubling plus one tick must break the linear bound (7 > 3 ticks)
and satisfy the geometric bound. Replaying only the second translation
at K = 2 must leave a one-tick residual and allow three ticks after two
more steps, breaking the claimed two ticks for a perfect reset. Exit 1
for an in-scope witness and 2 for an invalid setup or missed control.
