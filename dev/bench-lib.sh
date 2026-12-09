#!/usr/bin/env bash
# Shared library for dev agent bench harness scripts.
# Source it with: source "$REPO/dev/bench-lib.sh"
#
# Provides:
#   report_model <port>      -> prints model ID reported by Strata server, or ""
#   extract_status           -> reads benchmark JSON from stdin, prints status
#   validate_config          -> checks configs, model files, engine binary, etc.
#
# Variables expected to be set by the sourcing script before sourcing:
#   REPO, QUALIFIED_PORT, DEV_PORT, QUALIFIED_CONFIG, DEV_CONFIG,
#   QUALIFIED_MODEL, DEV_MODEL, ABLITERATED_MODEL_FILE, STANDARD_MODEL_FILE
set -uo pipefail

# --- helpers -----------------------------------------------------------------

report_model() {
  # Print the model ID reported by a Strata server on a given port, or "".
  local port="${1:-}"
  [[ -z "$port" ]] && echo "" && return 0
  curl -sS --max-time 3 "http://127.0.0.1:$port/v1/models" 2>/dev/null \
    | python3 -c 'import json,sys; d=json.load(sys.stdin); print(d["data"][0]["id"])' 2>/dev/null || echo ""
}

extract_status() {
  # Parse the final result status from benchmark JSON output on stdin.
  python3 -c "
import sys,json
try:
    text=sys.stdin.read().strip()
    if not text:
        print('?'); sys.exit(0)
    d=json.loads(text)
    r=d[-1] if isinstance(d,list) else d
    print(r.get('result',{}).get('status','?'))
except Exception:
    print('?')
" 2>/dev/null || echo "?"
}

# --- validation (dry-run) ----------------------------------------------------

validate_config() {
  local errors=0
  local qc="${QUALIFIED_CONFIG:-}"
  local dc="${DEV_CONFIG:-}"
  local amf="${ABLITERATED_MODEL_FILE:-}"
  local smf="${STANDARD_MODEL_FILE:-}"
  local qm="${QUALIFIED_MODEL:-}"
  local dm="${DEV_MODEL:-}"
  local qp="${QUALIFIED_PORT:-1234}"
  local dp="${DEV_PORT:-19184}"

  echo "[validate] checking benchmax configuration"

  # Only check qualified config if the sourcing script set it (bench-agent-all.sh does,
  # bench-agent-quick.sh does not since it only tests the dev engine).
  if [[ -n "$qc" ]]; then
    if [[ ! -f "$qc" ]]; then
      echo "  MISSING qualified config: $qc"; errors=$((errors+1))
    else
      echo "  OK   qualified config: $qc"
    fi
  fi

  if [[ -z "$dc" || ! -f "$dc" ]]; then
    echo "  MISSING dev config: ${dc:-(unset)}"; errors=$((errors+1))
  else
    echo "  OK   dev config: $dc"
  fi

  if [[ -z "$amf" || ! -f "$amf" ]]; then
    echo "  MISSING abliterated model file: ${amf:-(unset)}"; errors=$((errors+1))
  else
    echo "  OK   abliterated model file: $(basename "$amf")"
  fi

  if [[ -n "$smf" && ! -f "$smf" ]]; then
    echo "  MISSING standard model file: $smf"; errors=$((errors+1))
  fi

  if [[ ! -x /media/scott/data/strata-build-halo/strata-q4-lite ]]; then
    echo "  MISSING dev engine binary: /media/scott/data/strata-build-halo/strata-q4-lite"; errors=$((errors+1))
  else
    echo "  OK   dev engine binary present"
  fi

  if [[ ! -f "$REPO/benchmarks/strata_graph_eval_v1.jsonl" ]]; then
    echo "  MISSING benchmark dataset"; errors=$((errors+1))
  else
    echo "  OK   benchmark dataset present"
  fi

  if [[ ! -x "$REPO/terminal/tools/strata_graph_benchmark.py" ]]; then
    echo "  MISSING benchmark tool"; errors=$((errors+1))
  else
    echo "  OK   benchmark tool present"
  fi

  # Sanity: the dev config must point at the abliterated model.
  if [[ -f "$dc" ]]; then
    local dev_model_in_cfg
    dev_model_in_cfg=$(python3 -c "import json; d=json.load(open('$dc')); print(d.get('model_name',''))" 2>/dev/null || echo "")
    if [[ "$dev_model_in_cfg" != *"abliterated"* ]]; then
      echo "  WARN dev config model_name is '$dev_model_in_cfg' (expected abliterated)"
    fi
  fi

  if [[ "$errors" -gt 0 ]]; then
    echo "[validate] $errors issue(s) found; fix before running benchmarks"
    return 1
  fi
  echo "[validate] all configuration checks passed"
  return 0
}

# --- pre-flight model identity checks ----------------------------------------

verify_live_model() {
  local port="${1:-$QUALIFIED_PORT}"
  local expected="${2:-$QUALIFIED_MODEL}"
  local actual
  actual=$(report_model "$port")
  if [[ "$actual" != "$expected" ]]; then
    echo "error: qualified service on port $port reports model '$actual' (expected $expected)"
    echo "   Cannot compare against live qualified service with wrong model loaded."
    return 1
  fi
  echo "   live qualified service on port $port confirmed: $actual"
  return 0
}

verify_dev_model() {
  local port="${1:-$DEV_PORT}"
  local expected="${2:-$DEV_MODEL}"
  local actual
  actual=$(report_model "$port")
  if [[ "$actual" != "$expected" ]]; then
    echo "error: dev engine on port $port reports model '$actual' (expected $expected)"
    echo "   Consolidation around the abliterated version requires the correct model loaded."
    return 1
  fi
  echo "   dev engine on port $port confirmed loaded: $actual"
  return 0
}
