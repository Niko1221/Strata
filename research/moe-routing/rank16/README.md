# What can the sixteenth expert change?

This audit concerns rank 16 for one input and one layer. The expert ID at that
rank can change with the input. Write the sorted router masses as
`p1 ≥ ... ≥ p16 ≥ 0` with `S8 > 0`, where `Sk` sums the first k masses.
A common positive scale cancels. The grid uses integers and exact fractions.
Keep the mapping from each router rank to its original expert ID through
every permutation, including any tie resolution. An execution buffer can
hold any expert in slot 16.

## Intervention

Keep the input, ordering, selected experts, shared term and denominator fixed.
Let D be S16 for plain routing and S8 for corrected routing. Muting rank 16
means dropping just `(p16 / D) v16`. The other fifteen coefficients stay
fixed. Their sum need not be one. A new top-15 normalization would change
those coefficients. In particular, changing the input of a later layer may
also change its ranking. A whole-model comparison between k8 and k16 cannot
isolate this term.

The [independent audit and local replay](AUDIT.md) give the equality
conditions for each intervention and separate the two denominator labels,
the distinct sign cases and the repeated measurements of a physical device.

Ordering gives `16 p16 ≤ S16` and `8 p16 ≤ S8`. Both limits are attained by
equal positive masses. They bound coefficients. Without a norm bound on
v16 they place no finite bound on the change in activation.

Suppose the output of interest consists of two scores and the shared and
routed contributions are additive in these scores. Let g/D be their
positive margin with rank 16 muted. If each coordinate of v16 has magnitude
at most B, the full margin is at least `(g − 2 B p16) / D`.
The strict inequality `g > 2 B p16` guarantees the same winner.
Equality can give a tie for coordinates (−B, B). A bound for final logits
after subsequent nonlinear layers would also have to control those layers
and all rounding errors.
With more than two scores, check the margin against every competitor or
use a uniform coordinate bound over the entire vocabulary.

## Counterexamples

Take masses 16 through 1 in descending order. For the first eight experts
the difference between their two score coordinates is 1. Ranks 9 through
15 contribute zero. Rank 16 contributes −101. The shared difference is zero.

| Selection | Difference between first and second scores |
| --- | ---: |
| Stock 8 | 1 |
| Corrected 16, muted | 1 |
| Corrected 16, full | −1/100 |
| Plain 16, muted | 25/34 |
| Plain 16, full | −1/136 |
| Top 15, renormalized | 20/27 |

Negating all expert differences reverses the direction of the flip. Neither
direction identifies the correct answer without a target. A second example
uses unit masses and unit expert differences. A fixed shared difference of
−3/2 gives −1/2 for plain and +1/2 for corrected routing.

## Reproduce

Run `python -I -B audit.py` here. Compare the parsed JSON to
[`exact.json`](exact.json). The program enumerates all 4,844 nonzero
nonincreasing integer rows of length 16 with entries from 0 to 4.
Rank 16 has positive mass in 969 rows. For each such row and each
denominator, the margin numerator ranges from 1 to 17 and the two added
coordinates independently range from −2 to 2.

Of 823,650 cases, 595,650 satisfy the strict certificate. None of those
reverses or ties. Across the entire grid there are 19,380 ties and 26,220
reversals. Signs here come from integer comparisons. Repeated rows with the same
last weight or scaled margins need not give distinct decisions. These
counts describe finite enumeration, with no sampling or p-values.
After cancelling the common denominator in the sign comparison, the
grid has 1,700 distinct inputs (four last masses, 17 margins and 25
coordinate pairs). A separate test sums their multiplicities analytically.
The [CUDA checks](../design-device/COMBINE.md) test a separate implementation
on synthetic inputs. No general accuracy or latency claim follows.

Run `python -B -S -m unittest test_audit` in this directory to verify the
receipt, boundary cases and a rounding counterexample. For eight masses
of 5 followed by eight of 1, the last corrected coefficient is 1/40.
Rounding that division to binary32 gives bits `3ccccccd`. Rounding
1/48 and 48/40 separately, then rounding the product, gives `3cccccce`.
The real identity alone cannot guarantee bitwise equality between the
two evaluation orders. These are two arithmetic examples in Python.

The [discussion in Japanese](Neon-discussion-ja.md) records five
questions and answers, including corrections to the rounding and
sampling arguments. At 1, the spacing to the preceding binary32 value
is half that to the next value. At the smallest normal value both
spacings are equal. The tests cover both cases.

The [propagation example](ROUTING.md) shows how a later route can flip
the winner. For a fixed set of sixteen experts, [the sharp bound](SHARP.md)
for the corrected score-to-weight map is 9/4 from the infinity norm to
the one-norm. The [finite check](sharp-results.json) covers its equal-logit
example and a grid of integer inequalities.

[Time-dependent Cayley frames](CAYLEY.md) distinguish a coordinate
change from changing the query relative to a fixed key. The note gives
negative controls for mixed triality views and for omitting a drift term.
