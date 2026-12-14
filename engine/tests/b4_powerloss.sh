#!/bin/bash
# B4 real power-loss harness: loopback ext4 + dm-log-writes, replay every marked commit step, then verify the
# store (old or new complete head, no torn commit, both branches restore).  Run as root.
set -euo pipefail
if [ "$(id -u)" != "0" ]; then echo "b4_powerloss: run as root (or via sudo)" >&2; exit 77; fi
HERE=$(cd "$(dirname "$0")" && pwd)
HELPER=${HELPER:-${BUILD_DIR:-$HERE/../../build}/conversation_powerloss_test}
REPLAY=${REPLAY:-$(command -v replay-log || true)}
ROUNDS=${ROUNDS:-2}
[ -x "$HELPER" ] || { echo "helper not built: $HELPER (set HELPER or BUILD_DIR)" >&2; exit 77; }
[ -n "$REPLAY" ] && [ -x "$REPLAY" ] || { echo "set REPLAY to the dm-log-writes replay-log binary" >&2; exit 77; }
modprobe dm-log-writes 2>/dev/null || true
WORK=$(mktemp -d /tmp/strata-b4-powerloss-XXXXXX)
DATA=$WORK/data.img
LOG=$WORK/log.img
BASE=$WORK/base.img
MNT=$WORK/mnt
MARKS=$WORK/marks
DM=b4pl$$
D=""
L=""
cleanup() {
    umount "$MNT" 2>/dev/null || true
    dmsetup remove "$DM" 2>/dev/null || true
    [ -n "$D" ] && losetup -d "$D" 2>/dev/null || true
    [ -n "$L" ] && losetup -d "$L" 2>/dev/null || true
    if [ "${KEEP:-0}" = "1" ]; then echo "kept: $WORK"; else rm -rf "$WORK"; fi
}
trap cleanup EXIT
mkdir -p "$MNT"
truncate -s 128M "$DATA"
truncate -s 64M "$LOG"
D=$(losetup -f --show "$DATA")
L=$(losetup -f --show "$LOG")
mkfs.ext4 -q "$D"
dd if="$D" of="$BASE" bs=1M status=none
SZ=$(blockdev --getsz "$D")
dmsetup create "$DM" --table "0 $SZ log-writes $D $L"
mount "/dev/mapper/$DM" "$MNT"
B4_DM="$DM" B4_MARKS="$MARKS" "$HELPER" create "$MNT" | tee "$WORK/create.log"
umount "$MNT"
dmsetup remove "$DM"
: > "$WORK/results.log"
base_line=$(grep -n '^base_done$' "$MARKS" | head -1 | cut -d: -f1 || true)
base_line=${base_line:-1}
mapfile -t marks < "$MARKS"
marks+=("dm-log-writes-end")
pass=0
fail=0
total=0
for round in $(seq 1 "$ROUNDS"); do
    for i in "${!marks[@]}"; do
        mark=${marks[$i]}
        total=$((total + 1))
        dd if="$BASE" of="$D" bs=1M conv=fsync status=none
        if ! "$REPLAY" --log "$L" --replay "$D" --end-mark "$mark" >"$WORK/replay.log" 2>&1; then
            echo "FAIL round=$round mark=$mark replay" | tee -a "$WORK/results.log"
            fail=$((fail + 1))
            continue
        fi
        if ! mount "$D" "$MNT" 2>"$WORK/mount.err"; then
            fsck.ext4 -fy "$D" >"$WORK/fsck.log" 2>&1 || true
            if ! mount "$D" "$MNT" 2>>"$WORK/mount.err"; then
                echo "FAIL round=$round mark=$mark mount" | tee -a "$WORK/results.log"
                fail=$((fail + 1))
                continue
            fi
        fi
        allow=""
        if [ "$i" -lt "$base_line" ]; then allow="--allow-empty"; fi
        if "$HELPER" verify "$MNT" $allow >"$WORK/verify.log" 2>&1; then
            echo "PASS round=$round mark=$mark $(cat "$WORK/verify.log")" | tee -a "$WORK/results.log"
            pass=$((pass + 1))
        else
            echo "FAIL round=$round mark=$mark $(cat "$WORK/verify.log")" | tee -a "$WORK/results.log"
            fail=$((fail + 1))
        fi
        umount "$MNT" 2>/dev/null || true
    done
done
echo "B4 power-loss: pass=$pass fail=$fail total=$total marks=${#marks[@]} rounds=$ROUNDS"
[ "$fail" -eq 0 ]
