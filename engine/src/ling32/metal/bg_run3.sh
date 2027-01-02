#!/bin/bash
# bg_run3.sh NAME COMMAND...: (m1002) COMMAND under l32run.sh (lock, memory check, watchdog) as a DETACHED job with a HARD TIMEOUT (env TMO seconds, default 3600): the command runs in its own process group; when the time is up the group gets SIGTERM,
# 3 s later SIGKILL, so a hung GPU job cannot keep the gpu lock for hours.  Log: ~/strata-mac/ling32/logs/bg-NAME.log; the LAST line is "bg-done <rc>" (rc 124 = timeout).  Only our own processes.
S=$HOME/strata-mac/ling32
name=$1; shift
mkdir -p $S/logs
L=$S/logs/bg-$name.log
rm -f $L
T=${TMO:-3600}
nohup bash -c 'T=$1; shift; perl -e '"'"'my $t = shift; my $pid = fork(); if (!$pid) { setpgrp(0, 0); exec @ARGV; } $SIG{ALRM} = sub { kill "TERM", -$pid; sleep 3; kill "KILL", -$pid; print "bg-timeout\n"; exit 124 }; alarm $t; waitpid($pid, 0); exit($? >> 8)'"'"' $T "$@"; echo "bg-done $?"' _ $T env NEED_GB=${NEED_GB:-96} $S/l32run.sh $name "$@" > $L 2>&1 < /dev/null &
echo "started $name (timeout $T s), log $L"
