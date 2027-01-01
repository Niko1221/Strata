set -u
# Reproduce row C on the measuring host: add the env kill switch as a systemd drop-in,
# restart the serve unit, then run gate107.py and q4-uzun.py three times (TAG=C).
export PATH=/usr/lib/wsl/lib:/root/.local/bin:/usr/local/bin:/usr/bin:/bin:$PATH
U=/etc/systemd/system/strata-qwen4-2080ti.service
D=/etc/systemd/system/strata-qwen4-2080ti.service.d
W=/root/bench/20270101c; mkdir -p "$W"
BK=/root/backup-20270101/tier0-test; mkdir -p "$BK"

# 1) yedek + drop-in (STRATA_Q4_TIER_RESET=0)
cp -a "$U" "$BK/" 2>/dev/null
[ -d "$D" ] && cp -a "$D" "$BK/dropin-eski" 2>/dev/null
mkdir -p "$D"
printf '[Service]\nEnvironment=STRATA_Q4_TIER_RESET=0\n' > "$D/tier-reset.conf"
systemctl daemon-reload
echo "== drop-in:"; cat "$D/tier-reset.conf"
echo "== engine env (canli): $(systemctl show strata-qwen4-2080ti -p Environment | tr ' ' '\n' | grep -c STRATA_Q4_TIER_RESET) satir"

# 2) restart + bekle
T0=$(date +%s)
systemctl restart strata-qwen4-2080ti
python3 - <<'P'
import time, urllib.request, json
t0=time.time()
for i in range(400):
    try:
        r=urllib.request.urlopen("http://127.0.0.1:18090/health", timeout=5).read()
        j=json.loads(r)
        if j.get("status") in ("ok","ready","healthy") or j.get("model"):
            print("health %.0f s:" % (time.time()-t0), str(j)[:160]); break
    except Exception as e:
        pass
    time.sleep(1.5)
else:
    print("health ZAMAN ASIMI")
P
T1=$(date +%s); echo "restart->hazir: $((T1-T0)) sn"

# 3) olcum (ayni scriptler, TAG=C)
BASE=http://127.0.0.1:18090/v1
python3 /root/bench/gate107.py --etiket C --out "$W/gate107-C.json" --base $BASE --model qwen4-35b-a3b-q4km --gorsel 1 2>&1 | tail -4
for r in 1 2 3; do
  BASE=$BASE MODEL=qwen4-35b-a3b-q4km TAG=C RUN=$r OUT="$W/q4-uzun-C-r$r.json" python3 /root/bench/q4-uzun.py > "$W/q4-uzun-C-r$r.log" 2>&1
  tail -1 "$W/q4-uzun-C-r$r.log" | cut -c1-240
done

# 4) motor log kesiti + tier reset sayimi
LOG=/root/.local/state/strata/launch/qwen4-128k-int8.engine.log
L=$(grep -an "engine started" "$LOG" | tail -1 | cut -d: -f1)
sed -n "${L},\$p" "$LOG" > "$W/engine-log-C.txt"
echo "log satir: $(wc -l < $W/engine-log-C.txt) | tier reset satiri: $(grep -c 'tier reset' $W/engine-log-C.txt) | bitti $(date '+%T')"
