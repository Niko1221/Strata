# A synthetic test of periodic full-state refresh

The [Japanese report](../RecGenBounds_ja.md) gives the paired results, the
conditional error bounds and the separate Lean verification. All scripts
for the checks and statistics use the Python standard library.
The optional [Manim figures](FIGURES.md) have separate dependencies.
Run the commands below in this directory.
The integer checks are deterministic. Timings depend on the machine and load.

## Reproduce the checks and analysis

Run `python -I -B verify_replication.py` with Python 3.12 to check the
archived raw digest, every boundary on both 256-step paths, the finite
challenge and byte equality of both reports. To run the components
separately, use a new output directory for each analysis. These commands
check the finite cases, test the statistics on invented data and reconstruct
both result tables without making new timing measurements.

```sh
python -I -B check_bounds.py
python -I -B paired_replay.py self-test
python -I -B paired_replay.py analyze replication/paired_raw.csv --outdir reanalysis
```

Compare the two CSV files in `reanalysis` with
[paired results](replication/paired_results.csv) and
[period results](replication/period_results.csv). The archived
[raw times and run order](replication/paired_raw.csv) reproduced both
tables byte for byte. An independent check used SciPy 1.17.1.
For fresh timings, run `python -I -B paired_replay.py collect --outdir fresh-run`
with another unused directory name.

## Controlled recurrence

For 256 chunks indexed from zero, fix the common input
$c_g=((17g+5)\bmod 23)-11$. The initial state is $(v,u)=(0,0)$, with the first
coordinate representing KV and the second representing the hidden state.
Use the maximum norm. Given a scalar summary $z$, the transition is
$T((v,u),z)=(v+z,v-z)$. The exact summary is $c_g$. The perturbed summary is
$c_g+1/256$. All values are represented as integers in units of $1/256$.
The inputs are prescribed for both trajectories, so this example needs no
sampler or learned decoder.

At fixed input, the distance after a transition is the absolute difference
of the incoming first coordinates, at most the incoming state distance.
At fixed state, the distance equals the absolute summary difference. Thus
$L=B=1$ and $\delta=1/256$. Starting together, the first-coordinate error
increases by one tick per approximate step. The joint error after $n$ steps
is exactly $n/256$.

After every $K$ approximate steps, record the pre-refresh distance, then
replay the first $s$ chunks from the initial state with exact summaries.
Record the post-refresh distance separately. Skip the refresh after the
last chunk. This gives $m=\lfloor255/K\rfloor$ refreshes and
$K m(m+1)/2$ replayed chunks. The control recomputes only the final transition
using the approximate state just before that transition. Its residual error
after the $q$th refresh is $q(K-1)/256$, because each earlier perturbation
of the first coordinate survives. The script checks these equalities.

## Paired replication on 13 December 2026

The [plan](https://github.com/zapabob/Strata/commit/c7235be28fd9e35168084906e87120c18b6976bb)
and [implementation](https://github.com/zapabob/Strata/commit/b35c55964a85d4f02678ab7af160d51221c7d164)
preceded collection. The [protocol](PROTOCOL.md) excludes the pilot below.
One CPython 3.12.10 thread ran on a Ryzen 5 4500 under Windows x64 with
other services running. The schedule used seed 20261213, two warm-ups per
period and 30 randomized rounds of the five adjacent pairs. Each timed run
covered four 256-chunk trajectories including prefix replays.

| K | Timed runs | Peak error | Median µs/chunk |
|---:|---:|---:|---:|
| 1 | 30 | 0.00390625 | 23.232227 |
| 2 | 60 | 0.0078125 | 12.028271 |
| 4 | 60 | 0.015625 | 5.997461 |
| 8 | 60 | 0.03125 | 2.945654 |
| 16 | 60 | 0.0625 | 1.529346 |
| 32 | 30 | 0.125 | 0.830469 |

All six periods were nondominated on measured median latency and peak
error. In all five comparisons the longer period had a positive median
time saving and a Holm-adjusted two-sided exact sign-test p-value below
0.05. The test assumes no carryover between timed runs under the sharp
null. Ranks 10 and 21 of the 30 paired differences give a pointwise
95.72% interval for a continuous IID median. Drift and cache effects may
limit that interpretation. Sampling units are the 150 randomized pairs.

## Falsification checks

One mismatch in the predicted pre-refresh error, post-refresh state or
replay count falsifies the corresponding prediction for this construction.
As a control, replacing only the last transition at K = 2 must leave
127/256 at the final refresh in the 256-chunk recurrence.

The independent [finite check](check_bounds.py) uses three transitions
per trajectory. Signed and zero perturbations at each update and boundary
gave [28,431 trajectories and 85,293 updates](replication/bounds.json)
with no in-scope violation. Exit 1 reports the first violation. Exit 2
indicates an invalid setup or a missed negative control. The detector
caught both intentionally false claims. Doubling the state gave seven
ticks against a three-tick linear prediction. A partial refresh left one
tick, producing three ticks against a two-tick prediction. Both results
respect their respective geometric and nonzero-boundary-error bounds.

## Exploratory pilot

The original [pilot results](results.csv) and [timings](timings.csv) remain
separate. To repeat only that pilot, run `python -I -B recgen_replay.py`
in a disposable copy of this directory. It replaces the two pilot files
in that copy.

The supplied data used one Python thread on an AMD Ryzen 5 4500 running
Windows x64 and CPython 3.12.10. Two warm-ups per period preceded 21 rounds
with rotating period order. Each timed sample used `perf_counter_ns` around
four complete trajectories, including all prefix replays. Divide elapsed
nanoseconds by $4\times256\times1000$ for microseconds per original chunk.
The table reports the median. Reference tracking, numerical checks, the
last-transition control and file writes run outside the timed intervals.

| K | Replayed chunks | Peak before | Peak after | Peak after last-only update | Median µs/chunk |
|---:|---:|---:|---:|---:|---:|
| 1 | 32640 | 0.00390625 | 0 | 0 | 25.317480 |
| 2 | 16256 | 0.0078125 | 0 | 0.49609375 | 12.587402 |
| 4 | 8064 | 0.015625 | 0 | 0.73828125 | 6.037695 |
| 8 | 3968 | 0.03125 | 0 | 0.84765625 | 3.096582 |
| 16 | 1920 | 0.0625 | 0 | 0.87890625 | 1.650000 |
| 32 | 896 | 0.125 | 0 | 0.84765625 | 0.900781 |

This construction exhibits equality in the conditional bound. The measured
time covers a two-integer Python recurrence. It establishes no empirical
claim about learned generation, token agreement, QSA, hardware acceleration
or storage traffic.
