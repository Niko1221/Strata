#!/usr/bin/env bash
# Run on <host> from ~/strata-bench. Creates the harness venv and checks everything the run needs.
# Exit code 0 = ready. Every line says OK / WARN / FAIL.
set -u
cd "$(dirname "$0")/.."
fail=0
ok()   { echo "OK    $*"; }
warn() { echo "WARN  $*"; }
bad()  { echo "FAIL  $*"; fail=1; }

# venv (psutil for process / disk telemetry, pillow for the test images)
if [ ! -x .venv/bin/python ]; then python3 -m venv .venv || bad "venv"; fi
PYTHON_KEYRING_BACKEND=keyring.backends.null.Keyring .venv/bin/pip install -q --keyring-provider disabled --upgrade pip psutil pillow tokenizers \
  && ok "venv $(.venv/bin/python --version) with psutil + pillow + tokenizers" || bad "pip install psutil pillow"

[ "$(cat /etc/<site>/gpu-mode 2>/dev/null)" = "chat" ] && ok "gpu-mode chat" || bad "gpu-mode is not 'chat' (video mode must not be disturbed)"
sudo -n /usr/bin/systemctl start llama-swap >/dev/null 2>&1 && ok "sudo: systemctl start/stop llama-swap without password" || bad "sudoers rule missing (run prep/server-sudoers.sh)"
sudo -n /usr/local/sbin/bench-drop-caches >/dev/null 2>&1 && ok "sudo: drop caches" || warn "drop-caches rule missing (cold-start tests lose their cold arm)"
sudo -n /usr/bin/cat /etc/llama-server/env >/dev/null 2>&1 && ok "sudo: read llama-server env (MESA device pin only)" || warn "cannot read /etc/llama-server/env (swap test skips qwen3.8)"
sudo -n /usr/bin/journalctl -k -b --no-pager >/dev/null 2>&1 && ok "sudo: kernel log" || warn "kernel log not readable"

for f in /etc/strata/qwen4-35b-a3b.json /opt/strata/bin/strata /opt/strata/venv/bin/python /opt/strata/terminal/serve/server.py \
         /srv/models/strata/qwen4-35b-a3b/qwen4-35b-a3b-trunk40.gguf /srv/models/qwen4-35b-a3b-UD-Q4_K_M-00002-of-00002.gguf \
         /opt/llama-swap/bin/llama-swap /etc/llama-swap/config.yaml "$HOME/src/Strata/docs/BENCHMARK_PROTOCOL.md"; do
  [ -e "$f" ] && ok "exists $f" || bad "missing $f"
done
[ -x "$HOME/src/Strata/terminal/.venv/bin/python" ] && ok "Strata source venv (for 'strata bench run')" || warn "no ~/src/Strata/terminal/.venv (P02 official run needs it)"
"$HOME/src/Strata/terminal/.venv/bin/python" "$HOME/src/Strata/terminal/strata.py" bench run --help >/dev/null 2>&1 \
  && ok "strata bench run --help works" || warn "'strata bench run --help' failed from the source checkout - read docs/BENCHMARK_PROTOCOL.md and fix P02's command"

free_gb=$(df -BG --output=avail "$HOME" | tail -1 | tr -dc 0-9)
[ "${free_gb:-0}" -ge 80 ] && ok "free disk ${free_gb} GB" || bad "free disk ${free_gb} GB < 80"
avail=$(awk '/MemAvailable/{printf "%d", $2/1e6}' /proc/meminfo); ok "RAM available now ${avail} GB"
pgrep -fa "bench.run" >/dev/null && bad "a bench run is already running: $(pgrep -fa bench.run | head -1)" || ok "no other bench run"
# match a ComfyUI *server* (python process), not e.g. an idle tmux shell whose command line mentions a comfyui download script
pgrep -fa "python[^ ]* .*([Cc]omfy[Uu][Ii]|main\.py --listen)" >/dev/null && bad "ComfyUI is running: $(pgrep -fa "python[^ ]* .*([Cc]omfy[Uu][Ii]|main\.py --listen)" | head -1 | cut -c1-120)" || ok "ComfyUI not running (no python ComfyUI process)"
j=$(cat /sys/class/drm/card*/device/hwmon/hwmon*/temp2_input 2>/dev/null | sort -n | tail -1)
[ -n "$j" ] && ok "GPU junction now $((j/1000)) C" || warn "junction temperature not readable"
cap=$(cat /sys/class/drm/card*/device/hwmon/hwmon*/power1_cap 2>/dev/null | sort -n | tail -1)
[ -n "$cap" ] && ok "GPU power cap $((cap/1000000)) W (expected 300)" || warn "power cap not readable"
exit $fail
