#!/bin/bash
# The PR's workload board: upstream vs this branch (default MTP) vs this branch + the opt-in DFlash2 drafter, Qwen4-35B-A3B
# UD-IQ4_XS on one RTX 3090 at 350 W. One warm-up run per arm, then 3 rounds back to back with the arm order rotated per round;
# the table reports the median of the 3 rounds per cell. Every run is a fresh `strata generate` process.
#
#   UP=<upstream strata binary> OURS=<this branch's strata binary> \
#   GGUF_DIR=<dir with Qwen4-35B-A3B-UD-IQ4_XS-0000{1,2}-of-00002.gguf> PACK_DIR=<dir, see README> \
#   PROMPTS=<make_prompts.py output dir> DF2_PACK=<df2-q8.pack> OUT=<results dir> board.sh
#
# SAMPLED=1: the "recommended sampling" rows instead (the model card's temperature 1.0 / top_p 0.95 / top_k 20, min_p 0,
# no penalties, seed 1234): rename, refactor, code and prose only.
#
# PACK_DIR holds what README.md "Setup" makes: trunk40.gguf, pack-trunk40/, rt-q4_0-dvocab/, expert-profile-40x256.bin.
set -u
: "${UP:?}" "${OURS:?}" "${GGUF_DIR:?}" "${PACK_DIR:?}" "${PROMPTS:?}" "${DF2_PACK:?}" "${OUT:?}"
mkdir -p "$OUT"
P=$PACK_DIR; Q=$PROMPTS
BASE=(--pack "$P/pack-trunk40" --native "$P/trunk40.gguf" --ple-gguf "$GGUF_DIR/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf"
      --ple-io ram --kv int8 --max-context 262144 --vram-reserve-mib 64
      --expert-profile "$P/expert-profile-40x256.bin" --expert-cache 10240)
MTP=(--mtp "$P/rt-q4_0-dvocab" --mtp-hnorm stream --mtp-q4 all --spec 4)
PLAIN=(--spec 2 --lookup-max-t 0 --suffix-draft 0)   # no drafts: every round verifies one token
SAMP=(); [ "${SAMPLED:-0}" = 1 ] && SAMP=(--temperature 1.0 --top-p 0.95 --top-k 20 --seed 1234)   # --seed turns sampling on

prompt() {  # row -> prompt flags
  case $1 in
    prose|plain-prose) echo "--prefill 512 --tokens-file $Q/prose.ids --max-new 512";;
    code|plain-code)   echo "--prefill 512 --tokens-file $Q/code.ids --max-new 512";;
    rename)            echo "--prefill 512 --tokens-file $Q/codeedit.ids --max-new 1024";;
    refactor)          echo "--prefill 512 --tokens-file $Q/codeedit2.ids --max-new 1024";;
    pp8192)            echo "--prefill auto --tokens-file $Q/pp8192.ids --max-new 2";;
    pp64k)             echo "--prefill auto --tokens-file $Q/long64k.ids --max-new 2";;
  esac
}
flags() {  # arm row -> drafting flags
  case $2 in plain-*|pp*) echo "${PLAIN[*]}"; return;; esac
  case $1 in
    up)   echo "${MTP[*]} --spec-min-p 0.35";;   # upstream's own Qwen4 MTP command
    ours) echo "${MTP[*]}";;                      # this branch's defaults
    df2)  echo "${MTP[*]} --draft dflash2 --draft-model $DF2_PACK --draft-tap block-input";;
  esac
}
one() {  # arm row round
  local a=$1 w=$2 r=$3 b=$OURS o=$OUT/r$3-$1-$2.out
  [ "$a" = up ] && b=$UP
  # shellcheck disable=SC2046
  "$b" "${BASE[@]}" $(prompt "$w") $(flags "$a" "$w") "${SAMP[@]}" > "$o" 2>&1; local rc=$?
  local dec pf tpr
  dec=$(grep -m1 '^decode ' "$o" | grep -oE '[0-9.]+ tok/s' | head -1 | cut -d' ' -f1)
  pf=$(grep -m1 '^prefill ' "$o" | grep -oE '[0-9.]+ tok/s' | head -1 | cut -d' ' -f1)
  tpr=$(grep -m1 '^speculation ' "$o" | grep -oE '[0-9.]+ tokens per round' | cut -d' ' -f1)
  echo "$a $w $r decode ${dec:-NA} prefill ${pf:-NA} tokens/round ${tpr:-NA} ids $(grep -m1 '^output' "$o" | md5sum | cut -c1-12) rc=$rc" >> "$OUT/board.txt"
}

one up code 0; one ours code 0; one df2 code 0   # warm-ups (not reported)
ORD=("up ours df2" "df2 ours up" "ours df2 up")
for r in 1 2 3; do
  for w in rename refactor code prose; do for a in ${ORD[$((r - 1))]}; do one "$a" "$w" "$r"; done; done
  [ "${SAMPLED:-0}" = 1 ] && continue
  for w in plain-code plain-prose pp8192 pp64k; do
    if [ $((r % 2)) = 1 ]; then one up "$w" "$r"; one ours "$w" "$r"; else one ours "$w" "$r"; one up "$w" "$r"; fi
  done
done
echo "done: $OUT/board.txt (median of rounds 1-3 per arm and row)"
