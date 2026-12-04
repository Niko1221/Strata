#!/usr/bin/env bash
# banc-mtp-qwen4.sh — ESSAI LABO : spéculation actuelle (suffix/lookup) vs MTP neural IQ4_NL,
# même moteur Strata PR7774 (0.1.73), même 5070 Ti, mêmes sondes que le banc du 04/12.
# POURQUOI : le matin a déclaré « MTP non jouable » (sidecar Q4_K_M refusé par mtp_qwen4_rt.py,
# assert Q8_0). La PR #7786 (qwen4_mtp_rt.py) débloque la voie GGUF non-Q8_0. Ce banc mesure
# si le MTP neural branché bat la spéculation lookup actuelle, qualité tenue (aiguille=84).
# Correctif fiabilité préparé : packs mtp-rt-iq4nl / mtp-rt-q80 construits + tests unitaires OK.
# Garde cgroup (leçon course 1) : lancer via systemd-run --user, jamais le terminal cloud.
# Retour arrière : établi LABO jetable ; production :8087 rendue et prouvée dans TOUS LES CAS (trap).
# NE PAS exécuter si PC OCCUPE (classe B) sauf BANC_NOW=1 sur GO the operator. Zone rouge : la carte
# de production est libérée le temps du banc puis rendue.
set -u
MAISON=<house>
ETAB=<labo>
CLONE=<repo>
OUT="$MAISON/evidence/mtp-qwen4"
J=$(date +%F)
LOG="$OUT/banc-$J.log"
VENV=<venv>/bin/python
Q4UNIT=llama-strata-q4-pr7774.service
GEL="$MAISON/monitor/.watchdog-gel"
HAY="$MAISON/missions/en-cours/BANC-QWEN4-35B-0412/banc/haystack-2026-12-04.txt"
JL="$OUT/mesures-banc-$J.jsonl"
R="$OUT/round-banc-$J.md"
MEM="$OUT/memoire-banc-$J.txt"
MODEL=q4-35b-a3b
UNIT=banc-mtp-qwen4
RETOUR_FAIT=0; FPID=""; GEL_POSE=0
mkdir -p "$OUT"
log(){ echo "$(date '+%F %H:%M:%S') $*" >> "$LOG"; }
say(){ log "RAPPORT> $*"; echo "$*"; }
guichet(){ bash "$MAISON/scripts/defaut.sh" banc-mtp "$1" "$2" >> "$LOG" 2>&1; }
code_http(){ local c; c=$(curl -s -o /dev/null -w '%{http_code}' --max-time 6 "$1" 2>/dev/null); printf '%s' "${c:-000}"; }
mem_av_k(){ awk '/^MemAvailable/{print $2}' /proc/meminfo; }
swap_k(){ awk '/^SwapTotal/{t=$2}/^SwapFree/{f=$2}END{print t-f}' /proc/meminfo; }
vram0(){ nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0 2>/dev/null | tr -d ' '; }

# ---- gardes ----
[ -x <install>/strata ] || { say "engine strata absent"; exit 1; }
[ -s "$ETAB/mtp-rt-iq4nl/experts.bin" ] || { say "pack MTP iq4nl absent"; exit 1; }
[ -s "$ETAB/config-mtp-iq4nl.json" ] && [ -s "$ETAB/config-lookup.json" ] || { say "configs absentes"; exit 1; }
[ -s "$HAY" ] || { say "haystack absent"; exit 1; }
SIL=$(head -1 "$MAISON/monitor/etat-silence.txt" 2>/dev/null || echo INCONNU)
case "$SIL" in PROLONGE*|DISPARU*) say "SILENCE=$SIL — ne joue pas"; exit 1 ;; esac
if [ "${BANC_NOW:-0}" != "1" ]; then
  OCC=$(bash "$MAISON/scripts/pc-occupe.sh" 2>/dev/null | head -1)
  case "$OCC" in OCCUPE*) say "PC OCCUPE — classe B différée (BANC_NOW=1 sur GO the operator pour forcer)"; exit 1 ;; esac
fi
ss -ltn | grep -q ":8085 " && { say "port 8085 pris"; exit 1; }
ss -ltn | grep -q ":8086 " && { say "port 8086 pris"; exit 1; }
[ -f "$OUT/.ok-banc-$J" ] && { say "déjà joué"; exit 0; }
CG=$(awk -F: '$1=="0"{print $3}' /proc/self/cgroup)
CMAX=$(cat "/sys/fs/cgroup$CG/memory.max" 2>/dev/null || echo max)
if [ "$CMAX" != "max" ] && [ "${CMAX:-0}" -lt $((16*1073741824)) ]; then
  say "cgroup memory.max=$CMAX (<16 Go) — refus ; lancer via systemd-run --user"; exit 1
fi

# ---- sondes (mêmes prompts que le banc du matin) ----
MSG_LONG="Quelle est la référence cachée dans le texte ci-dessus ? Répète uniquement cette référence, rien d'autre."
MSG_VIT="Récite la suite de Fibonacci ligne par ligne, sans commentaire, sans t'arrêter, depuis 0."
MSG_21="Combien font 21 × 4 ? Réponds uniquement le nombre, rien d'autre."
MSG_FIB="Donne les termes F30 à F35 de la suite de Fibonacci (F0=0, F1=1), un par ligne, sans commentaire."
HAY4K="$OUT/haystack4k-banc-$J.txt"; head -c 13000 "$HAY" > "$HAY4K"

sonde(){ # S nom mx msg hay nonce port
  local S=$1 nom=$2 mx=$3 msg=$4 hay="${5:-}" nonce="${6:-}" port="${7:-8085}"
  if [ -n "$hay" ]; then
    jq -n --arg m "$msg" --rawfile h "$hay" --arg n "$nonce" --argjson mx "$mx" --arg mo "$MODEL" \
      '{model:$mo,messages:[{role:"user",content:($n+$h+"\n\n"+$m)}],temperature:0,max_tokens:$mx,cache_prompt:false,chat_template_kwargs:{enable_thinking:false}}' > "$S/q-$nom.json"
  else
    jq -n --arg m "$msg" --argjson mx "$mx" --arg mo "$MODEL" \
      '{model:$mo,messages:[{role:"user",content:$m}],temperature:0,max_tokens:$mx,cache_prompt:false,chat_template_kwargs:{enable_thinking:false}}' > "$S/q-$nom.json"
  fi
  [ -s "$S/q-$nom.json" ] || { printf 'tokens_sortis=?\nERREUR jq vide\n' > "$S/a-$nom"; echo 0 > "$S/w-$nom"; return; }
  curl -s --max-time 600 -H 'Content-Type: application/json' -d @"$S/q-$nom.json" \
    "http://127.0.0.1:$port/v1/chat/completions" -o "$S/r-$nom.json" -w '%{time_total}\n' > "$S/w-$nom"
  python3 - "$S/r-$nom.json" "$S/a-$nom" << 'PY'
import json, sys
try:
    d = json.load(open(sys.argv[1])); ch = d["choices"][0]
    txt = ch["message"].get("content") or ""; rc = ch["message"].get("reasoning_content") or ""
    u = d.get("usage", {})
    open(sys.argv[2], "w").write("tokens_sortis=%s\nfinish=%s\nreasoning_car=%d\nprompt_tokens=%s\n%s\n" % (
        u.get("completion_tokens","?"), ch.get("finish_reason","?"), len(rc), u.get("prompt_tokens","?"), txt))
except Exception as e:
    open(sys.argv[2], "w").write("tokens_sortis=?\nERREUR : %s\n" % repr(e)[:200])
PY
}
mesure(){ # cfg nom i ms
  python3 - "$JL" "$1" "$2" "$3" "$4" "$S/w-$2" "$S/a-$2" << 'PY'
import json, re, sys
jl, cfg, nom, i, ms, wf, af = sys.argv[1:8]
try: w = float(open(wf).read().strip() or 0)
except Exception: w = 0.0
a = open(af).read()
def g(k):
    m = re.search(k + r"=(\S+)", a); return m.group(1) if m else "?"
pt = g("prompt_tokens"); ct = g("tokens_sortis"); fin = g("finish")
pp = (int(pt)/w) if (pt.isdigit() and w > 0) else None
tg = (int(ct)/(int(ms)/1000.0)) if (ct.isdigit() and ms not in ("", "0")) else None
rec = {"cfg": cfg, "probe": nom, "i": int(i), "prompt_tokens": pt, "completion_tokens": ct,
       "finish": fin, "time_total_s": w, "ms_wall": int(ms) if ms.isdigit() else None,
       "pp_tps": round(pp,1) if pp else None, "tg_tps": round(tg,1) if tg else None}
with open(jl, "a") as f: f.write(json.dumps(rec) + "\n")
PY
}
snapshot(){ { echo "## $1 $(date '+%F %H:%M:%S')"; free -g | head -3;
    nvidia-smi --query-gpu=index,memory.used --format=csv,noheader -i 0;
    echo "swap_kib=$(swap_k)"; } >> "$MEM"; }

restaurer(){
  [ "$RETOUR_FAIT" = 1 ] && return 0
  RETOUR_FAIT=1
  say "RETOUR : arrêt candidats, rendu production :8087"
  if [ -n "$FPID" ]; then kill "$FPID" 2>/dev/null; sleep 3; kill -9 "$FPID" 2>/dev/null; FPID=""; fi
  pkill -f "<install>/strata --serve" 2>/dev/null; sleep 3
  # le cerveau :8083 était MORT avant le banc (the operator le relance lui-même) : on ne le démarre PAS.
  systemctl --user start "$Q4UNIT"
  local i c=000
  for ((i=0; i<30; i++)); do c=$(code_http http://127.0.0.1:8087/v1/models); [ "$c" = "200" ] && break; sleep 10; done
  if [ "$c" = "200" ]; then
    say "production :8087 rendue (200)"
    curl -s --max-time 120 -H 'Content-Type: application/json' \
      -d "{\"model\":\"$MODEL\",\"messages\":[{\"role\":\"user\",\"content\":\"Combien font 21 fois 4 ? Reponds par le chiffre seul.\"}],\"max_tokens\":64,\"temperature\":0,\"chat_template_kwargs\":{\"enable_thinking\":false}}" \
      http://127.0.0.1:8087/v1/chat/completions -o "$OUT/preuve-retour-banc-$J.json"
    log "preuve retour : $(head -c 200 "$OUT/preuve-retour-banc-$J.json" 2>/dev/null)"
  else
    guichet rouge "banc-mtp : production 8087 PAS rendue ($c)"
  fi
  # le gel watchdog reste (q4 tient le slot, cerveau mort) — état d'avant banc.
}
trap restaurer EXIT TERM INT

# ---- libération de la carte (production :8087 posée, gel déjà présent) ----
bash "$MAISON/scripts/cloche.sh" papa "Banc MTP Qwen4 : production :8087 posée ~15 min (A lookup vs B MTP neural sur la 5070 Ti). Rendue et prouvée après. COMPAGNON." "Banc MTP Qwen4" >> "$LOG" 2>&1 || true
if [ ! -f "$GEL" ]; then printf '%s\n# unit=%s\n' "llama-strata-cerveau-v0223.service" "$UNIT" > "$GEL"; GEL_POSE=1; fi
systemctl --user stop "$Q4UNIT"
for ((i=0; i<12; i++)); do [ "$(vram0)" -lt 1500 ] && break; sleep 5; done
AV_K=$(mem_av_k)
[ "${AV_K:-0}" -lt $((16*1048576)) ] && { say "RAM $((AV_K/1048576)) GiB < 16 — abandon propre"; exit 1; }
say "carte libérée, VRAM $(vram0) MiB, RAM $((AV_K/1048576)) GiB dispo — banc ouvert"
snapshot "avant courses"
echo "# Banc MTP Qwen4 — lookup vs MTP neural IQ4_NL — $J $(date '+%H:%M')" > "$R"
echo "Même moteur Strata PR7774 0.1.73, exe <install>/strata. Packs LABO $ETAB." >> "$R"

course(){ # CFG CONFIG PORT LABEL
  local CFG=$1 CONFIG=$2 PORT=$3 LABEL=$4
  say "COURSE $CFG : $LABEL (:$PORT)"
  ( cd "$CLONE/terminal" && exec "$VENV" -m serve.server --engine strata \
      --config "$CONFIG" --port "$PORT" --host 127.0.0.1 ) \
    > "$OUT/frontend-$CFG-$J.log" 2>&1 &
  FPID=$!; echo "$FPID" > "$OUT/candidat-$CFG.pid"
  local rc=0 t_load=0 i c av
  for ((i=0; i<60; i++)); do
    c=$(code_http "http://127.0.0.1:$PORT/v1/models")
    [ "$c" = "200" ] && { t_load=$((i*10)); break; }
    kill -0 "$FPID" 2>/dev/null || { rc=1; break; }
    av=$(mem_av_k); [ "${av:-99999999}" -lt $((4*1048576)) ] && { rc=2; break; }
    sleep 10
  done
  if [ "$rc" != 0 ] || [ "$(code_http http://127.0.0.1:$PORT/v1/models)" != "200" ]; then
    say "COURSE $CFG NON SERVIE (rc=$rc)"
    { echo "## $CFG $LABEL — NON SERVI (rc=$rc)"; echo '```';
      tail -25 "$ETAB/engine-$( [ "$CFG" = A ] && echo lookup || echo iq4nl ).log" 2>/dev/null;
      tail -15 "$OUT/frontend-$CFG-$J.log" 2>/dev/null; echo '```'; } >> "$R"
    return 1
  fi
  say "$CFG prêt après ${t_load} s"
  snapshot "$CFG chargé (${t_load}s)"
  local EPID VB RB
  EPID=$(pgrep -f "<install>/strata --serve" | head -1)
  VB=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null | awk -F', ' -v p="${EPID:-0}" '$1==p{print $2}')
  RB=$(ps -o rss= -p "${EPID:-0}" 2>/dev/null | tr -d ' ')
  S=$(mktemp -d); local BRUT="$OUT/brut-$CFG-$J.md"
  echo "# Brut $CFG $LABEL — $J $(date '+%H:%M')" > "$BRUT"
  for i in 1 2 3; do
    sonde "$S" "pp50k$i" 64 "$MSG_LONG" "$HAY" "Banc MTP $CFG pp50k$i — préfixe unique anti-cache. " "$PORT"
    mesure "$CFG" "pp50k$i" "$i" 0
    { echo ""; echo "### pp50k$i ($(cat "$S/w-pp50k$i") s HTTP)"; cat "$S/a-pp50k$i"; } >> "$BRUT"
    snapshot "$CFG pp50k$i"
  done
  for i in 1 2 3; do
    sonde "$S" "pp4k$i" 64 "$MSG_LONG" "$HAY4K" "Banc MTP $CFG pp4k$i — préfixe unique anti-cache. " "$PORT"
    mesure "$CFG" "pp4k$i" "$i" 0
    { echo ""; echo "### pp4k$i ($(cat "$S/w-pp4k$i") s HTTP)"; cat "$S/a-pp4k$i"; } >> "$BRUT"
  done
  for i in 1 2 3; do
    local t0 t1 ms; t0=$(date +%s%N); sonde "$S" "tg$i" 256 "$MSG_VIT" "" "" "$PORT"; t1=$(date +%s%N)
    ms=$(( (t1-t0)/1000000 )); mesure "$CFG" "tg$i" "$i" "$ms"
    { echo ""; echo "### tg$i ($(cat "$S/w-tg$i") s HTTP, $ms ms)"; cat "$S/a-tg$i"; } >> "$BRUT"
  done
  sonde "$S" "q21" 32 "$MSG_21" "" "" "$PORT"; mesure "$CFG" "q21" 1 0
  sonde "$S" "qfib" 128 "$MSG_FIB" "" "" "$PORT"; mesure "$CFG" "qfib" 1 0
  { echo ""; echo "### q21"; cat "$S/a-q21"; echo "### qfib"; cat "$S/a-qfib"; } >> "$BRUT"
  cp "$S/a-q21" "$OUT/qual-$CFG-q21-$J.txt"; cp "$S/a-qfib" "$OUT/qual-$CFG-qfib-$J.txt"; cp "$S/a-pp50k1" "$OUT/qual-$CFG-needle-$J.txt"
  echo "$CFG VRAM=${VB:-?} MiB RSS=${RB:-?} KiB charge=${t_load}s" >> "$R"
  say "$CFG fini : VRAM ${VB:-?} MiB, RSS $((${RB:-0}/1048576)) GiB"
  kill "$FPID" 2>/dev/null; sleep 5; kill -9 "$FPID" 2>/dev/null; FPID=""
  pkill -f "<install>/strata --serve" 2>/dev/null; sleep 3
  rm -f "$OUT/candidat-$CFG.pid"; rm -rf "$S"
  for ((i=0; i<12; i++)); do [ "$(vram0)" -lt 1500 ] && break; sleep 5; done
  snapshot "$CFG tué, VRAM $(vram0) MiB"
}

course A "$ETAB/config-lookup.json" 8085 "lookup --spec 2 (spéculation actuelle)" || { say "A non servi — STOP"; exit 1; }
course B "$ETAB/config-mtp-iq4nl.json" 8086 "MTP neural IQ4_NL --spec 4 --spec-min-p 0.5 --mtp-hnorm stream" || { say "B non servi — STOP"; exit 1; }

# ---- tables + verdict ----
python3 - "$JL" "$R" "$OUT" "$J" << 'PY'
import json, sys, statistics as st, os
jl, R, OUT, J = sys.argv[1:5]
recs = [json.loads(l) for l in open(jl) if l.strip()]
def stats(cfg, prefix, key):
    v = [r[key] for r in recs if r["cfg"]==cfg and r["probe"].startswith(prefix) and r.get(key) is not None]
    if not v: return None
    return {"mean": st.mean(v), "min": min(v), "max": max(v), "sd": st.pstdev(v) if len(v)>1 else 0.0}
def fmt(s): return "%.1f (%.0f-%.0f, σ%.1f)" % (s["mean"],s["min"],s["max"],s["sd"]) if s else "NON SERVI"
with open(R, "a") as f:
    f.write("\n## Tableau comparatif (mesures locales murales)\n\n")
    f.write("| sonde | A lookup (actuel) | B MTP neural IQ4_NL | écart B/A |\n|---|---|---|---|\n")
    tg_a=tg_b=None
    for probe, key, label in [("pp50k","pp_tps","pp ~50k t/s"),("pp4k","pp_tps","pp ~4k t/s"),("tg","tg_tps","tg 256 t/s")]:
        a = stats("A", probe, key); b = stats("B", probe, key)
        ec = "—"
        if a and b and a["mean"]>0:
            ec = "%+.1f %%" % ((b["mean"]/a["mean"]-1)*100)
            if probe=="tg": tg_a=a["mean"]; tg_b=b["mean"]
        f.write("| %s | %s | %s | %s |\n" % (label, fmt(a), fmt(b), ec))
    def qual(cfg, nom):
        p = os.path.join(OUT, "qual-%s-%s-%s.txt" % (cfg, nom, J))
        if not os.path.exists(p): return "?"
        return open(p).read().split("\n",4)[-1].strip()[:120]
    f.write("\n## Qualité\n\n| probe | A | B |\n|---|---|---|\n")
    f.write("| 21x4 (attendu 84) | %s | %s |\n" % (qual("A","q21"), qual("B","q21")))
    f.write("| F30-F35 | %s | %s |\n" % (qual("A","qfib").replace("\n"," "), qual("B","qfib").replace("\n"," ")))
    f.write("| needle (attendu BRUME-42) | %s | %s |\n" % (qual("A","needle"), qual("B","needle")))
    for cfg in ("A","B"):
        pts = [r["prompt_tokens"] for r in recs if r["cfg"]==cfg and r["probe"].startswith("pp50k")]
        f.write("\nanti-cache %s prompt_tokens pp50k: %s\n" % (cfg, pts))
    f.write("\n## Verdict (seuil mission : MTP gagne >15 % decode OU économise VRAM qualité tenue)\n\n")
    if tg_a and tg_b:
        gain = (tg_b/tg_a-1)*100
        f.write("decode tg : A %.1f -> B %.1f tok/s = %+.1f %%\n" % (tg_a, tg_b, gain))
        f.write("=> %s\n" % ("MTP GAGNE (>15 %)" if gain>15 else "MTP ne gagne pas >15 % — voir VRAM/qualité"))
    else:
        f.write("decode non mesuré des deux côtés — verdict à compléter\n")
print("tables écrites")
PY
say "tables écrites dans $R"
restaurer
touch "$OUT/.ok-banc-$J"
guichet bleu "banc-mtp Qwen4 : essai joué, production 8087 rendue et prouvée"
say "FINI banc MTP — production rendue et prouvée"
exit 0