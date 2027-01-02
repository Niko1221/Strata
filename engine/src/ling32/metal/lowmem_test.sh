#!/bin/bash
# lowmem_test.sh: a Metal buffer that cannot be allocated (--ctx far too large) must print the runtime's one-line message AND the plain-words note, and end with exit code 4, no crash (no signal, no core).
# The exit code is read right after the command (no pipe).  Run on m1002 through l32run.sh (the model is loaded first, about 20 s).
S=$HOME/strata-mac/ling32
B=$S/bin/ling32-metal
M=$S/models/Ling-3.2-Air-SQ-96.strata
$B --model $M --ctx 900000000 --chunk 512 > /tmp/l32_lm_out.txt 2> /tmp/l32_lm_err.txt
rc=$?
echo "exit code: $rc"
grep -E "mtl:|could not hold|warning" /tmp/l32_lm_err.txt | cut -c1-300
rm -f /tmp/l32_lm_out.txt /tmp/l32_lm_err.txt
