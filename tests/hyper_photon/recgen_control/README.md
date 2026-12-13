# A synthetic test of periodic full-state refresh

Run `python -I -B recgen_replay.py` with Python 3.10 or newer in a writable copy
of this directory. No packages, model or network are required. This replaces
`results.csv` and `timings.csv` in that copy. The integer checks are deterministic.
Times depend on the machine and load.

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

## Timing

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
