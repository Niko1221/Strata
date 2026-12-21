#!/bin/bash
# bg_run2.sh NAME COMMAND...: (m1002) like bg_run.sh, plus a HARD TIMEOUT (env TMO seconds, default 3600): the command runs under l32run.sh in its own process group; when the time is up the group gets SIGTERM, 3 s later SIGKILL, so a hung GPU job
# can never keep the gpu lock for hours (the lock is released by run_locked.sh's trap when its child ends).  Log: ~/strata-mac/ling32/logs/bg-NAME.log, last line "bg-done <rc>" (rc 124 = timeout).  Only our own processes.
S=$HOME/strata-mac/ling32
name=$1; shift
mkdir -p $S/logs
L=$S/logs/bg-$name.log
rm -f $L
T=${TMO:-3600}
nohup perl -e 'my $t = shift; my $pid = fork(); if (!$pid) { setpgrp(0, 0); exec @ARGV; } $SIG{ALRM} = sub { kill "TERM", -$pid; sleep 3; kill "KILL", -$pid; print "bg-timeout\n"; exit 124 }; alarm $t; waitpid($pid, 0); exit($? >> 8)' $T env NEED_GB=${NEED_GB:-96} $S/l32run.sh $name "$@" > $L 2>&1 < /dev/null &
echo "started $name (timeout $T s), log $L"
