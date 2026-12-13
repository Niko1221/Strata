# Error bounds for approximate RecGen and periodic re-encoding

[日本語版](RecGenBounds_ja.md)

[Causal paths, stream mixing and architecture figures](recgen_control/FIGURES.md#kv-paths-mhc-and-model-architecture)

**The state error stays within $K\delta$ for up to $K$ approximate updates** if
each refresh restores both the KV cache and the hidden state exactly, the
exact update does not amplify errors, and each local residual is at most
$\delta$. If a refresh leaves an error of at most $\eta$, the bound becomes
$\eta+K\delta$.

Under its assumptions, including exact recursive consistency at the
bottleneck, [Theorem A.6 in Appendix A.3 of PHOTON](https://arxiv.org/html/2512.20687v2#A1.SS3)
establishes that RecGen and HierGen produce the same output distribution.
Here we derive a conditional bound on **state error** in the approximate
case. See the [mathematical note](PhotonRecGenNote.tex) and
[references](PhotonRecGenSources.bib).

## Residual at each chunk

Let $x_g=(\mathrm{KV}_g,U_g)$ be the exact state at the start of chunk $g$
and $\hat x_g$ its approximation. Starting from the **same approximate
state** $\hat x_g$, compare the decoder's bottleneck reconstruction with
the encoder's representation of the generated chunk $c_g$.

$$
d_g=d_B\bigl(\mathrm{Dec}(\hat U_g),\mathrm{Enc}(c_g)\bigr),
\qquad \delta_g=B\,d_g .
$$

For a fixed KV cache, $B$ bounds the sensitivity of the combined chunk
summary and upper-level update to a change at the bottleneck. Using the raw
distance $d_g$ as an upper bound requires justification, such as $B\le1$.

Assume the state distance $d$ satisfies the triangle inequality and the
exact HierGen step $F$, including sampling with shared randomness, satisfies
$d(Fx,Fy)\le Ld(x,y)$. Insert $F(\hat x_g)$ as an intermediate state.
For $e_g=d(\hat x_g,x_g)$ this gives

$$
e_{g+1}\le\delta_g+L e_g .
$$

The discrete `sampleChunk` operation can jump at token selection boundaries.
Shared randomness alone does not guarantee a finite $L$. A local estimate
must cover both trajectories and all transitions being compared. Bounds on
total variation or Wasserstein distance between output distributions would
require a separate stability argument.

## Guarantee for a refresh period of $K$

Let $K$ be a positive integer. Suppose $e_s\le\eta$ at the boundary
$s=qK$, $0\le L\le1$, and $\delta_g\le\delta$ at every step. For
$0\le n\le K$,

$$
e_{s+n}\le\eta+\sum_{i=0}^{n-1}\delta_{s+i}\le\eta+K\delta .
$$

If we observe states after any scheduled refresh, $n=g\bmod K<K$.
The case $n=K$ describes the instant just before the next refresh. For
$L>1$, use the weighted bound
$L^n\eta+\sum_{i=0}^{n-1}L^{n-1-i}\delta_{s+i}$.

Re-encoding only the latest chunk can leave earlier KV errors intact.
For example, alternate the approximate step $x\mapsto x+\delta$ with
the exact step $F(x)=x$. The error grows by $\delta$ every two steps.

If each full refresh replays the prefix from the start and we skip the
refresh after the final chunk, then $N$ chunks require
$m=\lfloor(N-1)/K\rfloor$ refreshes and $K m(m+1)/2$ replayed chunks.
This counts work. I/O and parallelism also affect latency. For each $K$,
divide total elapsed time including refreshes by $N$. Compare this amortized
latency with $\eta+K\delta$. A candidate dominates another if it is at
least as good on both measures and strictly better on at least one.

## Prespecified replication on synthetic data

On 13 December 2026, we ran a [256-chunk recurrence](recgen_control/README.md)
that updates two integers, using one CPython 3.12.10 thread on Windows x64
with a Ryzen 5 4500. We fixed the
[protocol](https://github.com/zapabob/Strata/blob/c7235be28fd9e35168084906e87120c18b6976bb/tests/hyper_photon/recgen_control/PROTOCOL.md)
and [implementation](https://github.com/zapabob/Strata/commit/b35c55964a85d4f02678ab7af160d51221c7d164)
before collection. The exploratory timings informed the hypotheses and
were excluded from this analysis.

We tested whether a longer period reduced the time per chunk in each of
five adjacent comparisons. Each comparison had 30 pairs of runs with
randomized order. We subtracted the longer-period time from the
shorter-period time within each pair. All times include full prefix replay
and are in microseconds per generated chunk. The median of the paired
differences can differ from the difference of the two medians.

| Periods $K$ | Pairs favoring longer period | Median difference (µs) | Pointwise 95.72% CI for the median (µs) | Holm-adjusted $p$ |
|---|---:|---:|---:|---:|
| 1 → 2 | 30/30 | 11.255 | 10.071–12.339 | 9.31 × 10⁻⁹ |
| 2 → 4 | 30/30 | 5.922 | 5.381–6.439 | 9.31 × 10⁻⁹ |
| 4 → 8 | 30/30 | 2.787 | 2.517–3.055 | 9.31 × 10⁻⁹ |
| 8 → 16 | 28/30 | 1.321 | 1.243–1.537 | 8.68 × 10⁻⁷ |
| 16 → 32 | 30/30 | 0.663 | 0.622–0.725 | 9.31 × 10⁻⁹ |

Under the sharp null, changing the period has no effect on the time in
either run position. We assigned the order independently in each pair,
with equal probability for each order. Assuming no carryover between runs,
each nonzero difference is then equally likely to have either sign.
There were no ties. All five comparisons met both prespecified criteria.
Each median difference was positive, and each two-sided exact sign test
gave $p\le0.05$ after Holm adjustment across the five tests.
Median latency fell from 23.232 µs at $K=1$ to 0.830 µs at
$K=32$, while peak error rose from $1/256$ to $32/256$. All six points
were Pareto optimal in the [per-period results](recgen_control/replication/period_results.csv).

The intervals use the 10th and 21st ordered differences out of 30.
For independent, identically distributed differences from a continuous
distribution, each interval has 95.7226% coverage for its population
median. This is pointwise coverage. It does not guarantee simultaneous
coverage of all five medians. Background services, temperature and cache
state may affect the results. Each pair of runs is a sampling unit.
The 256 fixed chunks are not independent observations.

### Refresh and timing figures

![Full replay clears the joint error. The partial refresh leaves 28/256 after four periods.](recgen_control/figures/recgen_1_refresh_en.png)

![Peak error, extra steps and median time at six periods](recgen_control/figures/recgen_2_pareto_en.png)

![Paired medians, pointwise 95.72% confidence intervals, positive counts and Holm-adjusted p-values](recgen_control/figures/recgen_3_paired_en.png)

[Rebuild the figures with Manim](recgen_control/FIGURES.md) from the verified
raw data. The first panel shows the first 32 chunks for period eight.
Open symbols mark the state before refresh, filled symbols the state after it.

### Falsification criteria and negative controls

For this recurrence, a single discrepancy in the predicted pre-refresh
error $K/256$, post-refresh error of zero or replay count would refute
the corresponding prediction. An [independent enumeration](recgen_control/check_bounds.py)
checked the bound with rational arithmetic, including boundary errors,
using three nonexpansive maps and positive, negative and zero perturbations.
It found [no counterexamples](recgen_control/replication/bounds.json)
in 28,431 trajectories and 85,293 updates satisfying the assumptions.

Both negative controls detected violations of assumptions. With $L=2$,
the error reached $7/256$, exceeding the linear bound of $3/256$ but
satisfying the weighted bound. Recomputing only the latest chunk left
$1/256$ of error. Two steps later the error reached $3/256$, exceeding
the perfect-reset bound of $2/256$ and satisfying the bound that includes
the residual boundary error.

### Reproduce the analysis

From `tests/hyper_photon/recgen_control`, run the following command with
Python 3.12. It checks the raw data hash, errors at refresh boundaries,
the finite enumeration and both archived tables without collecting timings.

```sh
python -I -B verify_replication.py
```

To run the checks separately, choose a new directory for the reanalysis.

```sh
python -I -B check_bounds.py
python -I -B paired_replay.py self-test
python -I -B paired_replay.py analyze replication/paired_raw.csv --outdir reanalysis
```

Reanalysis of the [raw data](recgen_control/replication/paired_raw.csv)
reproduced the [paired comparisons](recgen_control/replication/paired_results.csv)
and per-period table byte for byte. An independent check used SciPy 1.17.1.
To collect new timings, run `python -I -B paired_replay.py collect --outdir fresh-run`
with Python 3.12. Times depend on the environment.

## Audit a residual trace

The [audit tool](../../tools/photon_recgen.py) uses the Python standard
library. Run this illustrative example from the repository root.

```sh
python tools/photon_recgen.py --period 2 --epsilon 0.09 --eta 0.01 --gain 1 --sensitivity 2 0.01 0.02 0.01
```

The final numbers are the raw distances $d_g$ in time order.
Alternatively, supply `--file distances.txt` with one value per line.
`--gain` sets $L$, `--sensitivity` sets $B$, and `--epsilon` sets the error
budget. The tool resets the bound to $\eta$ at each scheduled boundary
and checks the instant just before each refresh. It rounds nonnegative
products and sums upward at 80 decimal digits of precision.

- `trace_peak_bound` is the largest bound along the supplied trace, 0.07 here.
- `uniform_peak_bound` uses the same residual cap at every step, giving 0.09.
- `allowed_period_under_cap` gives the permitted period, 2 here. Zero means
  no positive period qualifies. `unbounded` means the recurrence imposes no limit.

By default the tool uses the largest observed distance as the cap.
Use `--residual-cap` to supply an independently justified upper bound on
$d_g$. Future values may exceed the sample maximum. Changing the period can
change the trajectory itself, so measure again at the proposed period
before adopting it.

## Proof assumptions and scope

The [natural-number proof](lean/PhotonRecGenPeano.lean) defines addition,
multiplication, order and residual sums from Lean 4's `Nat.zero`, `Nat.succ`
and `Nat.rec`. For nonnegative rationals with a common positive denominator
$D$, the proof applies to the numerators. Rounding nonnegative quantities
up to integer units also preserves the additive bound because
$\lceil D(a+b)\rceil\le\lceil Da\rceil+\lceil Db\rceil$. This conversion
precedes the proof. The `#guard_msgs` and `#print axioms` checks confirm
that `window`, `stateBound` and `exactRefresh` require no additional axioms.

The [rational proof](lean/PhotonRecGenBounds.lean) uses the existing
[`PhotonSystem`](lean/PhotonMHC_PeanoArithmetic_ZeroAxiom_20261211.lean)
and `PRat`. The theorem `envelope_bound` covers the weighted recurrence,
`window_bound` covers a single interval, and `hybrid_bound` and
`exact_refresh_bound` cover periodic refreshes. The main rational theorems
depend on propositional extensionality (`propext`) and quotient soundness
(`Quot.sound`). The triangle inequality, sensitivity, stability, boundary
error and residual cap are hypotheses of the relevant theorems.
Both proofs were checked with Lean 4.36.0.

A separate check changed only the rational proof's import to
`Hc/PhotonMHC_3136_ConstructiveFix.lean` from manuscript Revision 2.0.
Using Lean 4.36.0 and `#print axioms`, 9 of the manuscript's 169 theorems,
including A.6, required no additional axioms. Another 23 used only
`propext`, and 137 used both `propext` and `Quot.sound`. All 9 rational
theorems used both axioms. All 13 independent natural-number theorems
required no additional axioms. These checks establish formal dependencies.
They do not measure latency or show that a particular model satisfies
the assumptions.

## Relation to Qwen Sparse Attention

[Qiu et al., Section 2.1.2 and Figure 3](https://arxiv.org/html/2608.30320v1#S2.SS1.SSS2)
and the [official Qwen4 description](https://github.com/QwenLM/Qwen4/blob/a2d8b7b6ebc9500b13725877f2cefacae5e72e25/README.md)
describe how QSA uses a compressed index to select attention blocks.
That selection rule does not establish the RecGen hypotheses.
**We have not measured $B,L,\delta,\eta$ for Qwen4.** A bound on state
distance alone cannot establish identical output tokens or the accuracy
of PHOTON KV block selection.
