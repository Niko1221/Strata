# Rank 16 audit and local replay

The independent review supplied on 14 December 2026 identified a failure
in the original Lean source. The source hashes matched both original inputs.
Its report digest is recorded below so that a corrected proof cannot be
mistaken for the original. The reviewer did not inspect the CUDA probes,
run Qwen4 or provide a validated model identifier for the review.

| Input | SHA-256 |
| --- | --- |
| Original Rank16.lean | `f4ae4fcb123a6ae9dc5a109fe9819ee03e834b49372b1c7e08aeea82ef136ea9` |
| Original Rank16.v | `c8ab1c3fc955921e882d7f1119dd6585af5677ebc308931b8a259faff74639a9` |
| Independent RESULTS.json | `c43cb9a72576d958f3315a31032717c4f8c22ea59434f323e4feed551d8cdec1` |

Lean 4.36.0 could not synthesize a decision procedure for the original
`oppositeExample`. The recovery diagnostic mentioning `sorryAx` gives no
proof of that proposition. Of the other 13 declarations, 12 had empty
global axiom reports, and `rescale` depended on `propext`. The separate
local repair unfolds the comparison and proves multiplication associativity
by induction. The original Coq statements were checked independently.
An empty dependency report still leaves the underlying type theory and the
hypotheses of each statement in force.

The [checked sources and replay commands](https://github.com/zapabob/photon-reset-certificates/tree/e5c4aa8bf93b394c0163c0a4ed52bdb47e74c8de/extensions/rank16)
include separate extremal and downstream routing lemmas. Together the four
modules check 64 Lean and 60 Coq statements including auxiliary lemmas.
The scalar inequalities behind the 9/4 estimate are machine-checked.
The argument using differentiation and integration remains a written proof.

## Which outputs can agree?

Fix the inputs, shared contribution h, sorted expert IDs with tie policy
and all expert vectors. Write a = S₈ > 0, b = S₁₅, q = p₁₆, c = b + q.
Let A and H be the weighted sums through ranks 15 and 8, respectively,
before division. Write v for the last vector. All expressions below omit
the same additive h. The table follows by multiplication by the positive
denominators in a real vector space.

| Compared routed terms | Necessary and sufficient condition for vector equality |
| --- | --- |
| (A + qv)/D and A/D, D in {a, c} | qv = 0 |
| (A + qv)/c and A/b | q(bv − A) = 0 |
| (A + qv)/a and A/b | bqv = (a − b)A |
| A/c and A/b | qA = 0 |
| A/a and A/b | (b − a)A = 0 |
| (A + qv)/a and H/a | A + qv − H = 0 |
| (A + qv)/c and H/a | a(A + qv − H) = (c − a)H |

Apply the factor c/a to the routed term only. Scaling h as well would add
(c/a − 1)h. On unit masses with identical nonzero expert vectors, ordinary
K16 and renormalized K15 agree, yet deleting the last summand with the
denominator fixed reduces the routed term to 15/16 of its previous value.
A common shift in the final logits can change their vector while preserving
the winner. A downstream routing boundary can also change the winner after
an arbitrarily small perturbation. See [routing controls](ROUTING.md).

## Counts and numerical controls

For q = 1, 2, 3, 4 there are respectively 816, 136, 16 and 1 sorted mass
rows on the grid. The score difference after adding the sixteenth term
has the sign of g + q(x − y). For x, y in [−2, 2] the worst case is
x = −2 and y = 2. A uniform strict win is equivalent to g > 4q.

| Counting unit | Cases | Certified | Ties | Reversals | Positive without certificate |
| --- | ---: | ---: | ---: | ---: | ---: |
| Distinct (q, g, x, y) | 1,700 | 700 | 40 | 160 | 800 |
| Sorted masses, per denominator | 411,825 | 297,825 | 9,690 | 13,110 | 91,200 |
| Both denominator labels | 823,650 | 595,650 | 19,380 | 26,220 | 182,400 |

No certified case ties or reverses. Only the signed numerator matters for
this grid. None of these rows counts as a model trial. With masses 4, 4, 4
and thirteen ones, a = 17 and c = 25. Rounding both divisions and the
product in (1/25)(25/17) to binary32 gives `3d70f0f0`. Rounding 1/17 once
gives `3d70f0f1`. The Python checks cover this one-ULP difference and a
second example in the opposite direction. A hardware kernel can have
different reduction and rounding semantics.

Run from the repository root with Python 3.12.

```sh
python -B -m unittest discover -s research/moe-routing/rank16
python -I -B research/moe-routing/statistics/test_paired_pilot.py
```

The [statistical protocol](../statistics/) distinguishes missing records
from completed attempts that failed and documents the balanced-order
sensitivity check. Only paired model trials can address the quality and
latency question.
