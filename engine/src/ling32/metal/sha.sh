#!/bin/bash
# sha.sh: sha256 of the model file on m1002 (openssl, hardware SHA2), result in logs/sha.txt, done marker logs/sha.done
B=$HOME/strata-mac/ling32
rm -f $B/logs/sha.done
t0=$(date +%s)
openssl dgst -sha256 $B/models/Ling-3.2-Air-SQ-96.strata > $B/logs/sha.txt 2>&1
echo "seconds $(( $(date +%s) - t0 ))" >> $B/logs/sha.txt
touch $B/logs/sha.done
