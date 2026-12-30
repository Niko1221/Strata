#!/usr/bin/env bash
# HAL-ENGINE-002 GATE4 C6 probe — bounded 2-way concurrency check against the variant.
# Usage: probe-c6.sh <container>   (runs on the measurement host; container name sanitized)
set -u
C="${1:-strata-bench-target}"  # sanitized default; original frozen tool: 4eb7ae43...
KEY=$(docker exec "$C" cat /data/state/api-key)
BODY='{"model":"qwen4-35b-a3b-ud-iq4_xs","messages":[{"role":"user","content":"Reply with exactly: CONCURRENCY-PROBE-OK"}],"max_tokens":16,"temperature":0}'
T0=$(date +%s%N)
curl -sS -m 300 -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" http://localhost:8080/v1/chat/completions -d "$BODY" -o /tmp/hal-c6-r1.json -w "R1_HTTP=%{http_code} R1_TIME_S=%{time_total}\n" &
P1=$!
curl -sS -m 300 -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" http://localhost:8080/v1/chat/completions -d "$BODY" -o /tmp/hal-c6-r2.json -w "R2_HTTP=%{http_code} R2_TIME_S=%{time_total}\n" &
P2=$!
wait $P1 $P2
T1=$(date +%s%N)
echo "WALL_MS=$(( (T1 - T0) / 1000000 ))"
python3 - <<'EOF'
import json
for f in ("/tmp/hal-c6-r1.json", "/tmp/hal-c6-r2.json"):
    try:
        d = json.load(open(f))
        u = d.get("usage", {})
        c = ((d.get("choices") or [{}])[0].get("message") or {}).get("content")
        t = d.get("timings", {})
        print(f, "| http_ok | prompt:", u.get("prompt_tokens"), "| completion:", u.get("completion_tokens"),
              "| decode_s:", t.get("predicted_per_second"), "| content_ok:", bool(c and "CONCURRENCY-PROBE-OK" in c))
    except Exception as e:
        print(f, "| PARSE_FAIL", str(e)[:80])
EOF
echo "=== GPU DURING/POST PROBE ==="
nvidia-smi --query-gpu=index,memory.used,memory.free,utilization.gpu --format=csv,noheader
docker exec "$C" sh -c 'tail -c 100000 /data/state/strata/launch/docker.engine.log | grep -aiE "oom|error|evict|slot" | tail -3' 2>/dev/null || true