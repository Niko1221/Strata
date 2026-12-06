#!/bin/sh
# metal/tests/mtp_moe_parity.sh BUILD_DIR - the MTP draft layer's expert formats (moe_mtp.metal) against the
# double-precision CPU reference (tests/expert_parity), at the shapes of the two models that carry such a head:
# Flash-Next (embd 2560, FFN 640: the 256-block formats' downs fall back to Q5_0 / Q5_1 / Q8_0 / IQ4_NL) and Qwen4-35B-A3B
# (embd 2048, FFN 512, 256 experts).  Each pair: 1, 3 and 8 tokens, the engine's tiles (gate/up 32,1,4; down 4,2,4).
# The K-quant and IQ4_XS downs run twice: from moe_mtp.metal (EXPERT_NO_KQ=1, a main model without STRATA_KQ_DOWN) and from
# moe.metal's STRATA_KQ_DOWN set.  Needs a Metal device.  Exit 0 = every case PASS.
set -u
B=${1:?usage: mtp_moe_parity.sh BUILD_DIR}
EP=$B/expert_parity
cd "$(dirname "$0")/.." || exit 2
fail=0
run() {
  out=$("$@" 2>&1)
  rc=$?
  line=$(printf '%s\n' "$out" | grep -E 'PASS|FAIL' | tail -1)
  printf '%-90s %s\n' "$*" "${line:-rc=$rc}"
  if [ $rc -ne 0 ] || ! printf '%s' "$line" | grep -q PASS; then fail=$((fail + 1)); printf '%s\n' "$out" | tail -5; fi
}
for nt in 1 3 8; do
  # Flash-Next shape (the build's default geometry may differ: pass it)
  for pair in Q4_0:Q4_0 IQ4_NL:IQ4_NL BF16:BF16 Q5_0:Q5_0 Q5_1:Q5_1 Q4_K:Q5_0 Q5_K:Q5_1 Q6_K:Q8_0 IQ4_XS:IQ4_NL; do
    run "$EP" --embd 2560 --ff 640 --gu "${pair%%:*}" --dn "${pair##*:}" --ntok $nt --gucfg 32,1,4 --dncfg 4,2,4
  done
  # Qwen4 shape
  for pair in Q4_0:Q4_0 IQ4_NL:IQ4_NL BF16:BF16 Q4_K:Q4_K Q5_K:Q5_K Q6_K:Q6_K IQ4_XS:IQ4_XS; do
    run env EXPERT_NO_KQ=1 "$EP" --embd 2048 --ff 512 --gu "${pair%%:*}" --dn "${pair##*:}" --ntok $nt --gucfg 32,1,4 --dncfg 4,2,4
  done
  for pair in Q4_K:Q4_K Q5_K:Q5_K Q6_K:Q6_K IQ4_XS:IQ4_XS; do
    run "$EP" --embd 2048 --ff 512 --gu "${pair%%:*}" --dn "${pair##*:}" --ntok $nt --gucfg 32,1,4 --dncfg 4,2,4
  done
done
echo "mtp_moe_parity: $fail failed"
[ $fail -eq 0 ]
