#!/bin/bash
# decode_budget.sh: the data of the decode budget at the launcher's default maximum context (ctx 131072), after a 512-token prompt (a chat) and a 4000-token prompt (documents):
#   1. the time of a verify-shaped step with 1..8 rows (weights read once, logits of every row): --bench-rows
#   2. the per-dispatch profile of one KDA layer and one MLA layer of the decode step (N = 1), each dispatch alone in its own command buffer
# Run through bg_run3.sh on m1002 (about 5 minutes).
S=$HOME/strata-mac/ling32
B=$S/bin/ling32-metal
M=$S/models/Ling-3.2-Air-SQ-96.strata
for P in 512 4000; do
  echo "=== rows benchmark, ctx 131072, prompt $P"
  $B --model $M --ctx 131072 --chunk 4096 --bench-prompt $P --bench-rows 1 2>&1 | grep -E "^rows"
done
echo "=== per-dispatch profile of the decode step, ctx 131072, prompt 512"
$B --model $M --ctx 131072 --chunk 4096 --bench-prompt 512 --gen 2 --reps 1 --profile 2>&1 | grep -E "^\[layer [35]|^  [a-z_0-9]+ +[0-9.]+ us|^  sum |^prefill [0-9]" | head -60 | cut -c1-110
