#!/bin/bash
# prof_layer.sh: the per-dispatch profile of one KDA layer and one MLA layer of the decode step (N = 1, each dispatch alone in its own command buffer) at ctx 131072 after a 512-token prompt.  Run through bg_run3.sh on m1002 (about 1 minute).
S=$HOME/strata-mac/ling32
B=$S/bin/ling32-metal
M=$S/models/Ling-3.2-Air-SQ-96.strata
$B --model $M --ctx 131072 --chunk 4096 --bench-prompt 512 --gen 2 --reps 1 --profile 2>&1 | grep -E "^\[layer [35]|^  [a-z_0-9]+ +[0-9.]+ us|^  sum |^prefill [0-9]" | head -60 | cut -c1-110
