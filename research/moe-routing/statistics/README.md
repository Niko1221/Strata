# K8, K16 and K16 with rescaling

The unit of comparison is one distinct task shared by all three arms. The frozen
[pilot tasks](../tasks.json) give 18 units (6 per language) and 54 planned trials.
The [device receipt](../design-device/probe-results.json) contributes **zero** of
those units. Its six router checks and eight combine checks exercise two GPUs.
Each combine process repeats the same 34 numerical cases and five rejected
out-of-range calls. Rank 16 contributes in the isolated synthetic example. There
is no estimate of token quality, model accuracy, or speed in that evidence.

## Reproduce offline

From the repository root, with Python 3.12 and the standard library, run

```sh
python -I -B research/moe-routing/statistics/test_paired_pilot.py
python -I -B research/moe-routing/statistics/paired_pilot.py
```

The second command checks both pinned SHA-256 hashes and validates the receipt.
It prints exact detection thresholds. Once a complete matching model run exists,
add `--plan path/to/plan.json --runs path/to/runs.jsonl` to evaluate the fixed
family of nine tests. Keep the private run files local. A successful parse cannot
authenticate a run, establish matching compiler flags or rule out carryover.
Those checks require independent review of the builds and capture logs.

## Tests and limits

Each contrast subtracts the reference from the challenger. Positive exact-text
success and negative time differences favor the challenger. Use the two-sided
exact conditional McNemar test for success and two-sided paired sign tests for
wall and per-step times. Ties are excluded from the conditional binomial test
and counted in the paired median. Holm adjusts all nine p-values together at 5%.
The original [assessment](../assessment/) controls the decision. The primary
contrast is rescaled K16 against K8. Plain K16 against K8 changes the expert
count. Rescaled K16 against plain K16 tests the scale change. None isolates
the marginal effect of expert rank 16 on model answers.

| Conditional observation | Consequence |
| --- | --- |
| At most 5 discordant pairs | Even a sweep gives raw p ≥ 1/16. |
| At most 8 discordant pairs | No outcome clears Holm's first cutoff of 1/180. |
| 9 discordant pairs | A sweep gives p = 1/256. |
| 18 untied pairs, 15 wins | p = 1976/262144, above 1/180. |
| 18 untied pairs, 16 wins | p = 344/262144, below 1/180. |

With 13 or more correct baseline answers out of 18, at most five gains are
possible. A significant improvement in exact success is then unattainable even
before adjustment. Holm's later cutoffs apply only if every preceding test has
cleared its own cutoff. Assuming 18 independent untied pairs with a common
favorable-sign probability of 70%, 80%, or 90%, the chance of meeting the first
cutoff in that direction is 6.00%, 27.13%, or 73.38%. These are single-outcome
sensitivities. They do not estimate joint power or a model's success rate.

For 18 independent continuous differences with a common median, the interval
from the 5th to the 14th sorted difference has 96.91% marginal coverage by
binomial inversion. This interval is unadjusted. Timing ties require care.
The fixed tasks, shared templates, order effects, thermal history and a single
run per cell limit inference. A failed decision rule blocks an improvement
claim. It does not establish equivalence.

## Missing data and order sensitivity

Only a complete, ordered set of 54 distinct scheduled trials is admissible.
A missing or duplicate row stops the analysis before any test. An explicit
error, timeout, truncation, or empty or whitespace-only response counts as
incorrect. Even one such row suppresses all six timing tests. Their entries
have `tested=false` and use 1 only to keep the Holm family size fixed. The
three success tests still run. The independent calculator checks wins,
losses, ties and exact and adjusted probabilities against the original scorer.
It cannot turn a partial run into a complete one.

The local pilot requires a real stop within the 96-token budget. A response
at the cap without a stop remains truncated, even if its text matches.
The independent review's alternative rule allowing completion at the cap
would define a different estimand. Count only emitted IDs, including any
emitted EOS. Compare decoded strings exactly, including whitespace. A shorter
wall time can reflect fewer generated tokens even if each step costs more.

The primary binomial calibration assumes fair and independent nonzero signs
under its null. The generator shuffles tasks into groups and assigns each
of the six orders once per group. The final task shuffle is independent of
that allocation under the ideal randomization model. Marginalizing over
the first shuffle gives a uniform balanced allocation. The seed freezes
one realization. Exact balance by itself does not justify independent signs.

The supplementary `order_sensitivity` analysis holds the third arm's slot
fixed for each task in each pairwise comparison. Within each of its three
possible positions, exactly three of six tasks put the challenger first
among the remaining two arms. Enumerate all C(6,3)³ = 8,000 conditional
assignments with their multiplicities. Hold the two slot outcomes fixed,
swap the labels, and compare the absolute signed win count |wins − losses|
with the observed value, including equality in the tail. This tests a
pairwise sharp null with no carryover or interference and uniform assignment
given the constraints. Ties retain their slots. Holm is reported separately
for the same nine contrasts and outcomes. This sensitivity analysis does
not replace the frozen decision rule. No choice between analyses is made
after observing outcomes.

## 日本語要約

比較単位は各条件に共通する18問です。合算とルーターの検証は既知の入力に対する実装確認で、実モデルの標本数は0です。
正答の比較は対応のある正確McNemar検定、時間は両側符号検定とし、9検定にHolm補正を適用します。
18問すべてに差があれば第1段階の通過には16勝以上が必要です。
K8が13問以上正解した場合は、残り全問を改善しても正答率の差は補正前の5%水準に届きません。
この計画だけで16位単独の寄与、一般的な推論力の向上、実用上の同等性を主張することはできません。
欠測と重複は検定を止めます。54件が揃っていても明示的な失敗があれば不正解とし、時間の検定は実施しません。
試行順の影響は第3群の位置を固定した8,000通りの条件付き割付でも調べます。主解析の判定規則は維持します。
