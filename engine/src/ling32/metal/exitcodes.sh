#!/bin/bash
# exitcodes.sh: exit codes of the CLI error cases of ling32-metal, read right after each command (no pipe).  Run on m1002.  None of these loads a model or touches the GPU.
S=~/strata-mac/ling32
B=$S/bin/ling32-metal
M=$S/models/Ling-3.2-Air-SQ-96.strata
$B --version > /tmp/l32_o.txt 2> /tmp/l32_e.txt; echo "--version: rc=$? stdout=$(head -1 /tmp/l32_o.txt)"
$B --info $M --kv > /tmp/l32_o.txt 2> /tmp/l32_e.txt; echo "--info --kv: rc=$? stdout=$(head -1 /tmp/l32_o.txt)"
$B --info $S/models/does-not-exist.strata --kv > /tmp/l32_o.txt 2> /tmp/l32_e.txt; echo "--info missing file: rc=$? stderr=$(head -1 /tmp/l32_e.txt)"
$B --model $M --spec mtp > /tmp/l32_o.txt 2> /tmp/l32_e.txt; echo "--spec mtp without --mtp: rc=$? stderr=$(head -1 /tmp/l32_e.txt)"
$B --model $M --spec dfly > /tmp/l32_o.txt 2> /tmp/l32_e.txt; echo "--spec dfly: rc=$? stderr=$(head -1 /tmp/l32_e.txt)"
$B --model $M --spec foo > /tmp/l32_o.txt 2> /tmp/l32_e.txt; echo "--spec foo: rc=$? stderr=$(head -1 /tmp/l32_e.txt)"
$B --model $M --bogus-flag > /tmp/l32_o.txt 2> /tmp/l32_e.txt; echo "unknown flag: rc=$? stderr=$(head -1 /tmp/l32_e.txt)"
rm -f /tmp/l32_o.txt /tmp/l32_e.txt
