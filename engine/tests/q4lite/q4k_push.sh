#!/bin/bash
# q4lite KEXP: copy the parts of the worktree the kexp tests need to a box's ~/q4k/<name>.  Usage: q4k_push.sh <box> <name>
wt=/c/w-0226-q4-kexp
git -C $wt ls-files -z -co --exclude-standard -- engine/src/q4lite engine/src/ling32 engine/src/artifact engine/src/platform engine/include engine/third_party/zstd-dec engine/tests/q4lite tools/squant \
  | tar -C $wt --null -T - -cf - | ssh -o BatchMode=yes "$1" "rm -rf ~/q4k/$2 && mkdir -p ~/q4k/$2 && tar -xf - -C ~/q4k/$2 && echo pushed \$(find ~/q4k/$2 -type f | wc -l) files"
