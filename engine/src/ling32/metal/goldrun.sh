#!/bin/bash
# goldrun.sh NAME ONLY_IDS [engine args...]: (m1002) the golden jobs (jobs_all.jsonl, the ids in ONLY_IDS) into ~/strata-mac/ling32/out/NAME with the engine's own embedded kernels; environment variables of the caller (e.g. L32_MPP_TERMS) apply.
# Start it through bg_run2.sh (lock, log, timeout); copy ~/strata-mac/ling32/out/NAME back and compare on the owner PC (goldcmp.sh).
S=$HOME/strata-mac/ling32
name=$1; only=$2; shift 2
rm -rf $S/out/$name
$S/bin/ling32-metal --model $S/models/Ling-3.2-Air-SQ-96.strata --jobs $S/jobs/jobs_all.jsonl --out $S/out/$name --only $only "$@" 2>&1 | grep -v prefault
