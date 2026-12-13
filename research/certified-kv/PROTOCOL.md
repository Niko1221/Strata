# Frozen test of selective reads

This is a finite, synthetic attention experiment. It compares a file-backed
reference to a preview followed by zero or more reads. It does not use a GGUF
model. It makes a specific claim about requested payload bytes in the
constructed experiment. It makes no claim about disk traffic or time.

## Design before collection

Use Python 3.12 Random with seed 20261213. Draw 120 independent pseudorandom
instances in sequence. Draw one query in {0,1,2}, then 16 pages of four cells
each. In cell order draw one key in [0,7] and 16 values in [-63,63]. All draws
are discrete uniform. Each page stores 68 signed bytes in key then value order.
The reference uses every page. The preview caps keys at 6 and rounds values
down to multiples of 4. For the three queried vocabulary scores, sum the values
in columns 0,3,6,…,15, columns 1,4,7,…,13 and columns 2,5,8,…,14 respectively.
Each cell receives weight 2^(query × key). The attention normalizer is positive
and common to every score, so use the exact integer numerators to compare them.
Use the lowest index for a tied reference decision.

Build a table of the maximum absolute changes in the three numerators for
each page at **every** supported query before evaluation. The preview and
these tables are already in memory. They require storage and preprocessing.
The bound for a restored page is zero. There is no other error in this model.

Give the planner the preview and the bounds for the actual query. Read each
selected page once, recompute the scores and check the new margin. On failure
read all remaining pages and use the exact decision. Reuse pages already read.
Use separate file handles for the baseline and the policy. Keep all cases,
including ties, unchanged bytes and any regressions.

## Outcomes and rejection rules

- Any wrong returned token, exceeded bound, repeated page read, or byte count
  above the baseline falsifies the corresponding invariant. A mismatch is a
  failure even if a statistical test lacks power.
- Report uncorrected preview mismatches, certified decisions before and after
  a reload, and full fallbacks. Report total logical bytes read by each arm.
- Primary descriptive test is the two-sided exact paired sign test of requested
  payload bytes against equal win and loss probabilities among non-ties, at
  0.05. Report ties. This comparison has a structural ceiling since the policy
  can read each page at most once. Interpret the p-value solely under the
  hypothetical sign null. It cannot establish any physical I/O advantage.
  Do not apply a significance filter to correctness.
- Recreate the report twice in fresh directories and compare its bytes.
  A negative control uses stale margins to construct a false acceptance.
  This file experiment and the separate Qwen4 logit audit have distinct inputs.
