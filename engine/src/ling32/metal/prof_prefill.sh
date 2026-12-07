#!/bin/bash
# prof_prefill.sh: the engine's per-layer prefill profile (every dispatch of one KDA layer and one MLA layer run alone in its own command buffer, best of 3, at the END of the prompt = the chunk with the most
# attention) for (prompt, chunk) = (4096, 4096), (16384, 4096), (16384, 8192).  Output goes to ~/strata-mac/ling32/logs/prof-<prompt>-<chunk>.txt.  Run through l32run.sh on m1002.
S=$HOME/strata-mac/ling32
B=$S/bin/ling32-metal
M=$S/models/Ling-3.2-Air-SQ-96.strata
for pc in "4096 4096" "16384 4096" "16384 8192"; do
  set -- $pc
  P=$1; C=$2
  # ctx: the prompt plus the profile's own extra chunk (the engine runs one more chunk at the end of the prompt)
  $B --model $M --ctx $((P + C + 600)) --chunk $C --bench-prompt $P --gen 2 --reps 1 --profile 2>&1 | grep -E "^\[layers\]|^\[layer [35]|^  [a-z_0-9]+ +[0-9.]+ us|^  sum |^prefill [0-9]" > $S/logs/prof-$P-$C.txt
  echo "done prompt $P chunk $C: $(grep -c . $S/logs/prof-$P-$C.txt) lines"
done
