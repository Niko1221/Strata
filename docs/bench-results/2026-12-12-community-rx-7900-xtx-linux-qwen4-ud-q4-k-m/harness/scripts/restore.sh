#!/usr/bin/env bash
# Emergency / final restore of production. Safe to run any time.
cd "$(dirname "$0")/.."
if pgrep -f "bench.run" >/dev/null; then
  echo "stopping the bench run (it restores production itself on SIGTERM)"; pkill -TERM -f "bench.run"
  for i in $(seq 1 120); do pgrep -f "bench.run" >/dev/null || break; sleep 1; done
fi
for p in $(pgrep -f "serve/server.py --engine strata --config .*strata-bench"); do pkill -9 -P "$p"; kill -9 "$p"; done 2>/dev/null
pkill -9 -f "bench.mockserver" 2>/dev/null
pkill -f "llama-swap.*llama-swap-test.yaml" 2>/dev/null
sleep 3
[ "$(cat /etc/<site>/gpu-mode)" = "chat" ] && sudo -n /usr/bin/systemctl start llama-swap
sleep 3
echo "llama-swap: $(systemctl is-active llama-swap)"
echo "port 8080 without key (401 = up and protected): $(curl -s -o /dev/null -w '%{http_code}' localhost:8080/v1/models)"
echo "VRAM used: $(awk '{printf "%.1f GB", $1/1e9}' $(ls /sys/class/drm/card*/device/mem_info_vram_used | head -1))"
