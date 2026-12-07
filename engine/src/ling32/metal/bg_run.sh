#!/bin/bash
# bg_run.sh NAME COMMAND...: (m1002) runs COMMAND under l32run.sh with stdout / stderr in ~/strata-mac/ling32/logs/bg-NAME.log, detached from the ssh session (nohup), and writes "bg-done <rc>" as the last line.
# Poll with: tail ~/strata-mac/ling32/logs/bg-NAME.log.  Only our own folder.
S=$HOME/strata-mac/ling32
name=$1; shift
mkdir -p $S/logs
L=$S/logs/bg-$name.log
rm -f $L
nohup bash -c "NEED_GB=\${NEED_GB:-96} $S/l32run.sh $name $*; echo bg-done \$?" > $L 2>&1 < /dev/null &
echo "started $name, log $L"
