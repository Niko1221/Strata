#!/usr/bin/env bash
# Shared library for dev agent bench harness scripts.
# Source it with: source "$REPO/dev/bench-lib.sh"
#
# Provides:
#   report_model <port>      -> prints model ID reported by Strata server, or ""
#   extract_status           -> reads benchmark JSON from stdin, prints status
#   validate_config          -> checks configs, model files, engine binary, etc.
#   verify_live_model        -> confirms qualified service reports the standard model
#   verify_dev_model         -> confirms dev engine reports the abliterated model
#   check_fleet_pressure     -> probes x1-370 fleet pressure before dev suite launch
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
  local warnings=0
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
      # Schema validation: check JSON validity and required fields.
      local qc_valid
      qc_valid=$(python3 -c "import json; d=json.load(open('$qc')); print('valid')" 2>/dev/null || echo "invalid")
      if [[ "$qc_valid" == "invalid" ]]; then
        echo "  INVALID qualified config JSON: $qc"; errors=$((errors+1))
      else
        # Check for required fields (model_name, context_size).
        local qc_fields
        qc_fields=$(python3 -c "import json; d=json.load(open('$qc')); print(d.get('model_name',''), d.get('context_size',''))" 2>/dev/null || echo "")
        if [[ -z "$qc_fields" ]]; then
          echo "  WARN qualified config missing required fields"; warnings=$((warnings+1))
        fi
        echo "  OK   qualified config: $qc (JSON valid)"
      fi
    fi
  fi

  if [[ -z "$dc" || ! -f "$dc" ]]; then
    echo "  MISSING dev config: ${dc:-(unset)}"; errors=$((errors+1))
  else
    # Schema validation: check JSON validity and required fields.
    local dc_valid
    dc_valid=$(python3 -c "import json; d=json.load(open('$dc')); print('valid')" 2>/dev/null || echo "invalid")
    if [[ "$dc_valid" == "invalid" ]]; then
      echo "  INVALID dev config JSON: $dc"; errors=$((errors+1))
    else
      # Check for required fields (model_name, context_size).
      local dc_fields
      dc_fields=$(python3 -c "import json; d=json.load(open('$dc')); print(d.get('model_name',''), d.get('context_size',''))" 2>/dev/null || echo "")
      if [[ -z "$dc_fields" ]]; then
        echo "  WARN dev config missing required fields"; warnings=$((warnings+1))
      fi
      echo "  OK   dev config: $dc (JSON valid)"
    fi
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
    # Dataset schema validation: check JSONL validity.
    local ds_valid
    ds_valid=$(python3 -c "import json; lines=[json.loads(l) for l in open('$REPO/benchmarks/strata_graph_eval_v1.jsonl') if l.strip()]; print('valid')" 2>/dev/null || echo "invalid")
    if [[ "$ds_valid" == "invalid" ]]; then
      echo "  INVALID benchmark dataset JSONL"; errors=$((errors+1))
    else
      echo "  OK   benchmark dataset present (JSONL valid)"
    fi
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
      echo "  WARN dev config model_name is '$dev_model_in_cfg' (expected abliterated)"; warnings=$((warnings+1))
    fi
  fi

  # Sanity: the qualified config must point at the standard model.
  if [[ -f "$qc" ]]; then
    local qual_model_in_cfg
    qual_model_in_cfg=$(python3 -c "import json; d=json.load(open('$qc')); print(d.get('model_name',''))" 2>/dev/null || echo "")
    if [[ "$qual_model_in_cfg" != *"compact"* ]]; then
      echo "  WARN qualified config model_name is '$qual_model_in_cfg' (expected compact)"; warnings=$((warnings+1))
    fi
  fi

  if [[ "$errors" -gt 0 ]]; then
    echo "[validate] $errors issue(s) found; fix before running benchmarks"
    return 1
  elif [[ "$warnings" -gt 0 ]]; then
    echo "[validate] $warnings warning(s) found (non-fatal)"
    return 0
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

# --- fleet pressure pre-check ------------------------------------------------

check_fleet_pressure() {
  # Probe x1-370 fleet pressure guard before launching the dev suite.
  # Returns 0 if fleet is clear, 1 if under pressure (adaptive/fixed_context
  # modes on the dev engine will likely be held).
  local ssh_target="${SSH_TARGET:-scott@192.168.1.237}"
  local known_hosts="${KNOWN_HOSTS:-/home/scott/.ssh/fleet-known-hosts}"
  local remote_guard="${REMOTE_GUARD:-/home/scott/.local/libexec/fleet-launch-pressure-guard-v1.py}"

  if [[ ! -f "$known_hosts" ]]; then
    echo "[fleet] warning: known_hosts file not found ($known_hosts); skipping fleet pressure check"
    return 0
  fi

  local output rc
  output=$(ssh -F /dev/null -o HostKeyAlias=x1-370 \
    -o "UserKnownHostsFile=$known_hosts" -o BatchMode=yes -o StrictHostKeyChecking=yes \
    -o ConnectTimeout=4 -T "$ssh_target" "/usr/bin/python3 $remote_guard" 2>&1)
  rc=$?

  if [[ $rc -eq 0 ]]; then
    echo "[fleet] x1-370 fleet pressure: clear"
    return 0
  else
    echo "[fleet] x1-370 fleet pressure: HELD — $output"
    echo "[fleet]   fixed_context and adaptive modes on the dev engine will likely be held."
    echo "[fleet]   Use STRATA_MAX_RETRIES to retry, or wait for x1-370 to recover."
    return 1
  fi
}

# --- resume / skip helper ----------------------------------------------------

case_already_completed() {
  # Return 0 (true) if ALL runs for a given (case_id, mode) are already
  # completed in the output file. Returns 1 (false) otherwise.
  # Usage: case_already_completed <jsonl_file> <case_id> <mode> <runs>
  local jsonl_file="$1"
  local case_id="$2"
  local mode="$3"
  local runs="${4:-1}"

  [[ -f "$jsonl_file" ]] || return 1

  python3 -c "
import json,sys
runs=int(sys.argv[4])
found=0
with open(sys.argv[1]) as f:
    for line in f:
        line=line.strip()
        if not line: continue
        try:
            r=json.loads(line)
        except ValueError:
            continue
        result = r.get('result') or {}
        status = result.get('status') or r.get('status')
        if r.get('case_id')==sys.argv[2] and r.get('mode')==sys.argv[3] and status=='completed':
            found+=1
sys.exit(0 if found >= runs else 1)
" "$jsonl_file" "$case_id" "$mode" "$runs" 2>/dev/null
}

# --- trend tracking -----------------------------------------------------------

# Compute aggregate metrics from results files and append to trend file.
# Usage: record_trend_from_results <trend_file> <results_dir_or_glob> [...]
record_trend_from_results() {
  local trend_file="$1"
  shift
  python3 -c "
import json,sys,glob,os
from collections import defaultdict

trend_file=sys.argv[1]
paths=sys.argv[2:]

# Expand directories into results files
expanded=[]
for p in paths:
    if os.path.isdir(p):
        expanded.extend(sorted(glob.glob(os.path.join(p,'results_*.jsonl'))))
        expanded.extend(sorted(glob.glob(os.path.join(p,'results.jsonl'))))
    else:
        expanded.extend(sorted(glob.glob(p)))

records=[]
for p in expanded:
    with open(p) as f:
        for line in f:
            line=line.strip()
            if not line: continue
            try:
                records.append(json.loads(line))
            except ValueError:
                continue

# Aggregate by (engine, mode)
agg=defaultdict(lambda: {'completed':0,'held':0,'completion_tokens':0,'model_ms':0.0,'cases':0})
for r in records:
    mode=r.get('mode')
    result=r.get('result') or {}
    status=result.get('status') or r.get('status')
    model=result.get('model')
    if 'abliterated' in (model or '').lower():
        engine='dev-0.1.77-abliterated'
    elif 'compact' in (model or '').lower():
        engine='live-0.1.75.1'
    else:
        continue
    key=(engine,mode)
    agg[key]['cases']+=1
    if status=='completed':
        agg[key]['completed']+=1
        usage=result.get('usage') or {}
        ct=usage.get('completion_tokens',0) or 0
        agg[key]['completion_tokens']+=int(ct)
        for rd in result.get('model_rounds') or []:
            agg[key]['model_ms']+=float(rd.get('latency_ms',0) or 0)
    else:
        agg[key]['held']+=1

import datetime
ts=datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
lines=[]
for key in sorted(agg):
    a=agg[key]
    tok_s=None
    lat_s=None
    if a['completed']>0 and a['model_ms']>0:
        tok_s=round(a['completion_tokens']/(a['model_ms']/1000.0),2)
        lat_s=round(a['model_ms']/1000.0,2)
    lines.append('{\"timestamp_utc\":\"%s\",\"engine\":\"%s\",\"mode\":\"%s\",\"completed\":%d,\"held\":%d,\"tok_s\":%s,\"latency_s\":%s}' % (ts,key[0],key[1],a['completed'],a['held'],tok_s if tok_s is not None else 'null',lat_s if lat_s is not None else 'null'))

with open(trend_file,'a') as f:
    for l in lines:
        f.write(l+'\n')
" "$trend_file" "$@"
}

# Print trend history from a trend file.
# Usage: show_trend <trend_file>
show_trend() {
  local trend_file="$1"
  [[ -f "$trend_file" ]] || { echo "no trend file: $trend_file"; return 0; }
  python3 -c "
import json,sys
rows=[]
with open(sys.argv[1]) as f:
    for line in f:
        line=line.strip()
        if not line: continue
        try:
            rows.append(json.loads(line))
        except ValueError:
            continue
if not rows:
    print('no trend records'); sys.exit(0)
from collections import defaultdict
by_em=defaultdict(list)
for r in rows:
    by_em[(r['engine'],r['mode'])].append(r)
for key in sorted(by_em):
    entries=by_em[key]
    print(f\"{key[0]} / {key[1]} (last {min(5,len(entries))} runs):\")
    for e in entries[-5:]:
        ts=e['timestamp_utc']; c=e['completed']; h=e['held']
        tk=e['tok_s']; la=e['latency_s']
        print('  %s completed=%s held=%s tok_s=%s latency_s=%s' % (ts,c,h,tk,la))
" "$trend_file"
}

