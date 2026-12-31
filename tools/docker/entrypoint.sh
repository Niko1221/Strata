#!/bin/sh
# Entry point of the Strata container: `strata launch --no-tui` with the settings the TUI asks for, read from environment
# variables, then stay up and stop cleanly on SIGTERM (`docker stop`).
#
#   docker run ... strata              start the server (default)
#   docker run ... strata strata ...   run any strata command instead (e.g. `strata launch --plan --model q2_0`)
#   docker run ... strata sh           a shell
#
# Settings (all optional; names match the screens of `strata launch`):
#   MODEL         model size, e.g. IQ3_XXS, Q2_0, SQ-10, SQ-64 (empty: Strata picks one for this card and says so)
#   FAMILY        model family when a size is offered by several (qwen, qwen36, hy4-flash, inkling-2-mini, swift, coder, ...)
#   MODEL_PATH    model files you already have: a folder or one .gguf, .strata, or .safetensors file inside the container (mount it read-only)
#   ALLOW_DOWNLOAD  1: go on and download the model although model files of the older layout (/data/models) were left unread (default: stop)
#   CONTEXT       32k, 64k, 128k, 256k or a number of tokens
#   PARALLEL      requests answered at the same time, 1 to 8 (empty: fit to the card)
#   VISION        off | on | gpu | cpu  (pictures; the picture reader file is downloaded with the model)
#   VISION_TOKENS  maximum image tokens per picture when the picture reader is on (empty: use its existing budget)
#   KV            int8 | q4_0 | k8v4 | fp16  (conversation memory format)
#   DRAFTING      auto | mtp | dflash2 | off  (which drafter guesses ahead; auto uses one that is already in /data and never downloads at a start, mtp / dflash2 name it and fetch it once)
#   LOOP          on | off  (Loop (2 steps), Qwen4-35B-A3B only; off unless asked; another family: ignored with one line)
#   DRAFT_VOCAB   cjk | en | cyrillic | fr | latin  (which tokens the drafter may guess; every one but cjk keeps English and code)
#   GPU / GPUS    card numbers, e.g. 0 or 0,1 (empty or "all": the engine's choice)
#   GPU_ROLES     a role for each card, e.g. 1=main,0=helper (main, helper or off; cards you do not name are off; not together with GPU / GPUS)
#   TUNE          quick | thorough | skip   (done once; RETUNE=1 tunes again)
#   PORT          port inside the container (default 8080)
#   API_KEY / API_KEY_FILE   the key clients must send. The server listens on every address inside the container, and Strata does
#                 not serve beyond loopback without a key, so one is always on: yours, or one made on the first start and kept in /data.
#   PRESET        preset name in /data (default "docker"). Settings above are saved into it; with no settings given a saved preset is reused.
#   ALLOW_ENGINE_UPDATE  1: allow fetching a newer engine from the update feed inside the container (default: 0, keeps the image's bundled engine)
#   STRATA_SET    advanced engine settings, space separated KEY=VALUE (like `strata launch --set`)
set -u

APP=/opt/strata
STRATA="$APP/terminal/bin/strata"

# Is this a Python this container can start? `test -x` alone is not a reliable yes/no: a container
# runtime's seccomp profile can deny access(X_OK) and make it answer false for a file the shell can
# still execute. Measured in this image on Docker 19.03.15's default profile: `[ -x .../python3 ]` is
# false, `[ -e .../python3 ]` is true, and the same path runs `python3 -V` normally. The launcher in
# bin/strata carries the same helper for the same reason (issue #4309).
python_usable() {
  [ -f "$1" ] || return 1        # a directory can be executable too, and it is never a Python
  [ -x "$1" ] && return 0        # the usual case, and the one a seccomp profile can answer wrongly
  "$1" -c 'pass' 2>/dev/null     # access(X_OK) denied but the file is there: let the interpreter answer
}

PYBIN="$APP/terminal/python/bin/python3"
python_usable "$PYBIN" || PYBIN=$(command -v python3 || echo python3)
STATE_DIR="${XDG_STATE_HOME:-/data/state}/strata"
KEY_FILE="${STRATA_KEY_FILE:-/data/state/api-key}"
PHASE_FILE=/run/strata-phase
PRESET="${PRESET:-docker}"
PORT="${PORT:-8080}"

say()  { printf '%s\n' "$*"; }
warn() { printf '[!] %s\n' "$*" >&2; }
die()  { printf '[X] %s\n' "$1" >&2; exit "${2:-1}"; }
phase() { printf '%s\n' "$1" > "$PHASE_FILE" 2>/dev/null || true; }

# Model files of the older layout that this image did not move (a folder you mounted at /data/models, or a move that failed) are not read here, and
# the start would download the model again. Say so and stop instead (#3421); ALLOW_DOWNLOAD=1 goes on, with the same text as a warning.
# $1: MODEL_PATH (when it is set the files are named and nothing is lost), $2: the older models folder.
legacy_models_guard() {
  [ -n "$1" ] && return 0
  stuck=$(find "$2" -maxdepth 3 \( -name '*.gguf' -o -name '*.strata' -o -name '*.safetensors' \) 2>/dev/null | head -1)
  [ -n "$stuck" ] || return 0
  msg="There are model files in ${stuck%/*} (the older image's place). This image keeps its models in /data/Strata-data/models and does not read them there, so it would download the model again (tens of GB). To use them: mount that folder read-only and set MODEL_PATH to the folder that holds the shards (docs/DOCKER.md, \"Files you already have\"), or put them in /data/Strata-data/models/<model folder>/. To download anyway: set ALLOW_DOWNLOAD=1. Nothing was downloaded."
  if [ "${ALLOW_DOWNLOAD:-0}" = "1" ]; then warn "$msg Going on, because ALLOW_DOWNLOAD=1."; else die "$msg" 2; fi
}

# ---- other commands: `docker run image strata ...`, `docker run image sh`
if [ "$#" -gt 0 ] && [ "$1" != "run" ] && [ "$1" != "serve" ]; then
  case "$1" in strata) shift; exec "$STRATA" "$@" ;; *) exec "$@" ;; esac
fi

mkdir -p /data/state /data/home /data/install /data/Strata-data /run 2>/dev/null || die "/data is not writable. Mount a volume there: -v strata-data:/data"
if ! grep -q " /data " /proc/self/mountinfo 2>/dev/null; then
  warn "/data is not a volume, so the model and your settings are lost when this container is removed. Add: -v strata-data:/data"
fi

# ---- A25 (#8839): containers keep the engine bundled in their image unless ALLOW_ENGINE_UPDATE=1 / STRATA_NO_AUTO_UPDATE=0.
# Persist the container's engine version record in /data/state/engine-version.json so restarts and upgrades stay auditable.
if [ "${ALLOW_ENGINE_UPDATE:-0}" = "1" ]; then
  STRATA_NO_AUTO_UPDATE=0
else
  STRATA_NO_AUTO_UPDATE="${STRATA_NO_AUTO_UPDATE:-1}"
fi
export STRATA_NO_AUTO_UPDATE
"$PYBIN" -c '
import json, os, time
from pathlib import Path
st = Path(os.environ.get("XDG_STATE_HOME") or "/data/state") / "engine-version.json"
st.parent.mkdir(parents=True, exist_ok=True)
prev = {}
try:
    prev = json.loads(st.read_text(encoding="utf-8"))
except (OSError, ValueError):
    prev = {}
rec = {
    "image_version": os.environ.get("STRATA_IMAGE_VERSION") or "",
    "engine_label": os.environ.get("STRATA_IMAGE_ENGINE_LABEL") or "",
    "no_auto_update": os.environ.get("STRATA_NO_AUTO_UPDATE", "1") != "0",
    "updated_at": int(time.time()),
}
if prev.get("pinned_engine"):
    rec["pinned_engine"] = prev["pinned_engine"]
st.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
' 2>/dev/null || true

# ---- plain warnings (never refusals)
cpuinfo="${STRATA_CPUINFO:-/proc/cpuinfo}"
if [ -r "$cpuinfo" ] && grep -q '^flags' "$cpuinfo" && ! grep -m1 '^flags' "$cpuinfo" | grep -qw avx2; then
  warn "This computer's CPU has no AVX2. The engine is built for CPUs with AVX2 and may stop with 'illegal instruction'."
fi
limit=$(cat /sys/fs/cgroup/memory.max 2>/dev/null || echo max)
case "$limit" in max|"") ;; *[!0-9]*) ;; *)
  gb=$((limit / 1073741824))
  warn "This container has a memory limit of ${gb} GB. Strata plans from the host's RAM (/proc/meminfo) and loads tens of GB, so a low limit can end in the container being killed. Raise or remove the limit."
esac
if [ -n "${API_KEY:-}" ] && [ "${#API_KEY}" -lt 16 ]; then
  warn "API_KEY is short (${#API_KEY} characters). Use 16 or more; 'openssl rand -hex 24' makes a good one."
fi
for legacy in HOST LOW_RAM REINSTALL RESIDENT_BUDGET_GIB KV_STREAMING LAYER_SPLIT CONFIG; do
  eval "v=\${$legacy:-}"
  [ -n "$v" ] && warn "$legacy is from the older image and is ignored here. See docs/DOCKER.md (\"From the older image\")."
done

# ---- a volume from the older (0.1.x) image: its models, packs and draft layer are in /data/models, /data/packs and /data/mtp.
# This image keeps them in /data/Strata-data. Move them over (a rename inside one volume: instant, no copy, no download).
# A folder that is its own mount (a bind mount of yours) is never touched.
legacy_moved=""
for d in models packs mtp; do
  [ -d "/data/$d" ] || continue
  grep -q " /data/$d " /proc/self/mountinfo 2>/dev/null && continue
  [ -n "$(ls -A "/data/$d" 2>/dev/null)" ] || continue
  mkdir -p "/data/Strata-data/$d" 2>/dev/null || continue
  for item in "/data/$d"/* "/data/$d"/.[!.]*; do
    [ -e "$item" ] || continue
    name=${item##*/}
    [ -e "/data/Strata-data/$d/$name" ] && continue
    if mv "$item" "/data/Strata-data/$d/$name" 2>/dev/null; then legacy_moved="$legacy_moved $d/$name"
    else warn "Could not move $item into /data/Strata-data/$d (the model is downloaded again unless you set MODEL_PATH=/data/$d/...)."; fi
  done
  rmdir "/data/$d" 2>/dev/null || true
done
[ -n "$legacy_moved" ] && say "Found model files from the older image in the volume and moved them into /data/Strata-data (no copy, nothing is downloaded again):$legacy_moved"

# ---- run settings made by an image for another card or another engine version name that image's engine folder
# (/opt/strata/components/engine/<package>/...): in this image that folder is not there, so the server would stop at the start. Drop
# them; the next step writes them again from the model files, which are kept.
for c in /data/install/strata-*.json; do
  [ -f "$c" ] || continue
  gone=$("$PYBIN" -c '
import json, os, sys
def walk(v):
    if isinstance(v, str):
        yield v
    elif isinstance(v, dict):
        for x in v.values():
            yield from walk(x)
    elif isinstance(v, list):
        for x in v:
            yield from walk(x)
try:
    cfg = json.load(open(sys.argv[1], encoding="utf-8-sig"))
except (OSError, ValueError):
    sys.exit(0)
for s in walk(cfg):
    if s.startswith("/opt/strata/components/") and not os.path.exists(s):
        print(s)
        break
' "$c" 2>/dev/null)
  if [ -n "$gone" ]; then
    say "The saved run settings $(basename "$c") name $gone, which this image does not have (made by an image for another card or engine version): making them again. The model files are kept."
    rm -f "$c"
  fi
done

# ---- is there an engine for this card?
phase checking
engine_json=$("$STRATA" components engine --output json 2>/dev/null || true)
if ! printf '%s' "$engine_json" | grep -q '"usable": *true'; then
  echo "[X] The engine in this image does not match this computer's graphics card, or the card is not visible to the container." >&2
  "$STRATA" components engine 2>&1 | sed 's/^/    /' >&2 || true
  cat >&2 <<'MSG'
    Check, in this order:
      NVIDIA  docker run --gpus all ... (needs nvidia-container-toolkit on the host; driver 580+ for the cuda13 image, 575+ for cuda12)
              podman run --device nvidia.com/gpu=all ... (or the device files by hand when Podman cannot read the toolkit's file: docs/DOCKER.md, Podman)
      AMD     docker run --device /dev/kfd --device /dev/dri --group-add video --group-add render ...
      Intel   docker run --device /dev/dri ... (add --group-add for the host's render group)
    Then pick the image for your card: docs/DOCKER.md.
MSG
  exit 3
fi

# the card is found through sysfs even when no device file was passed in: say so now instead of failing when the engine starts
# (before the model is prepared; /dev/dxg is the GPU of Docker Desktop on WSL2)
backend=$(printf '%s' "$engine_json" | sed -n 's/.*"backend": *"\([a-z0-9]*\)".*/\1/p' | head -1)
dev="${STRATA_DEV_DIR:-/dev}"
case "$backend" in
  cuda) ls "$dev"/nvidia[0-9]* >/dev/null 2>&1 || [ -e "$dev/dxg" ] || {
          echo "[X] This computer has an NVIDIA card, but the container cannot use it, so nothing would run (and the model would be prepared for nothing). Start the container with: --gpus all (Docker; needs the NVIDIA Container Toolkit on the host) or --device nvidia.com/gpu=all (Podman; needs a CDI file made with: sudo nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml)." >&2
          echo "    If Podman says it cannot find that device (an older Podman cannot read a newer toolkit's file), pass the card by hand: --device /dev/nvidia0 --device /dev/nvidiactl --device /dev/nvidia-uvm --device /dev/nvidia-uvm-tools, and the driver's libraries (libcuda, libnvidia-ml, libnvidia-ptxjitcompiler, libnvidia-nvvm) with -v ...:ro. Details: docs/DOCKER.md, Troubleshooting, Podman." >&2
          exit 3; } ;;
  hip)  [ -e "$dev/kfd" ] || { echo "[X] This is an AMD card, but /dev/kfd is not in the container. Add: --device /dev/kfd --device /dev/dri --group-add video --group-add <render group number> (docs/DOCKER.md)" >&2; exit 3; } ;;
  sycl) ls "$dev"/dri/renderD* >/dev/null 2>&1 || { echo "[X] This is an Intel card, but /dev/dri is not in the container. Add: --device /dev/dri --group-add <render group number> (docs/DOCKER.md)" >&2; exit 3; } ;;
esac

# ---- the API key
key="${API_KEY:-}"
if [ -z "$key" ] && [ -n "${API_KEY_FILE:-}" ]; then
  [ -r "$API_KEY_FILE" ] || die "API_KEY_FILE=$API_KEY_FILE cannot be read."
  key=$(tr -d '\r\n' < "$API_KEY_FILE")
fi

# ---- settings -> `strata launch` flags
set -- launch --no-tui --access lan --port "$PORT" --data-dir /data/Strata-data
have=""

preset_exists=""
if "$STRATA" launch --list-presets --output json 2>/dev/null | grep -q "\"name\": *\"$PRESET\""; then preset_exists=1; fi

model_path="${MODEL_PATH:-${GGUF_DIR:-}}"
has_model_file() {
  for candidate in "$@"; do
    [ -f "$candidate" ] && return 0
  done
  return 1
}
if [ -n "$model_path" ]; then
  # a folder that is not mounted (or a typo) must not end as "missing /xxx.gguf" after a minute of setup, and must never turn into a download
  if [ ! -e "$model_path" ]; then
    die "MODEL_PATH=$model_path is not in the container, so no model file can be found there. Mount your folder at that place, for example: -v /srv/gguf/IQ3_XXS:$model_path:ro (docs/DOCKER.md, \"Files you already have\"). Nothing was downloaded." 2
  elif [ -d "$model_path" ] \
    && ! has_model_file "$model_path"/*.gguf "$model_path"/*.strata "$model_path"/*.safetensors \
    && ! { [ -f "$model_path/model.safetensors.index.json" ] && has_model_file "$model_path"/tensors/*.safetensors; }; then
    sub=$(find "$model_path" -maxdepth 2 -xtype f \( -name '*.gguf' -o -name '*.strata' -o -name '*.safetensors' \) 2>/dev/null | head -1)
    if [ -n "$sub" ]; then
      die "MODEL_PATH=$model_path has no .gguf, .strata or .safetensors files directly in it, but there are some in ${sub%/*}. Set MODEL_PATH=${sub%/*} (the folder that holds the shards of one model). Nothing was downloaded." 2
    fi
    die "MODEL_PATH=$model_path holds no .gguf, .strata or .safetensors files. Mount the folder with the model's files (.gguf, .strata or .safetensors). Nothing was downloaded." 2
  fi
fi
legacy_models_guard "$model_path" "${STRATA_LEGACY_MODELS:-/data/models}"
[ -n "${MODEL:-}" ]       && { set -- "$@" --model "$MODEL"; have=1; }
[ -n "${FAMILY:-}" ]      && { set -- "$@" --family "$FAMILY"; have=1; }
[ -n "$model_path" ]      && { set -- "$@" --model-path "$model_path"; have=1; }
[ -n "${CONTEXT:-}" ]     && { set -- "$@" --context "$CONTEXT"; have=1; }
[ -n "${PARALLEL:-}" ] && [ "${PARALLEL}" != "auto" ] && { set -- "$@" --parallel "$PARALLEL"; have=1; }
[ -n "${KV:-}" ]          && { set -- "$@" --kv "$KV"; have=1; }
if [ -n "${VISION:-}" ]; then
  case "$(printf '%s' "$VISION" | tr 'A-Z' 'a-z')" in
    off|no|false|0) v=off ;; on|yes|true|1) v=on ;; gpu) v=gpu ;; cpu) v=cpu ;;
    *) die "VISION=$VISION is not one of off, on, gpu, cpu." 2 ;;
  esac
  set -- "$@" --vision "$v"; have=1
fi
[ -n "${VISION_TOKENS:-}" ] && { set -- "$@" --vision-tokens "$VISION_TOKENS"; have=1; }
# Helper: return 0 when /data/install/strata-*.json belongs to the requested FAMILY/MODEL (or when neither is set).
# #12331: GPU / GPU_ROLES staleness checks must NEVER wipe saved configs belonging to unrelated models on a shared volume.
cfg_matches_target() {
  "$PYBIN" -c '
import json, os, re, sys
path, fam_raw, mod_raw = sys.argv[1], sys.argv[2].strip(), sys.argv[3].strip()
if not fam_raw and not mod_raw:
    sys.exit(0)
def norm(s):
    return re.sub(r"[^a-z0-9]+", "", str(s or "").lower())
base = os.path.basename(path).lower()
stem = base[len("strata-"):-len(".json")] if base.startswith("strata-") and base.endswith(".json") else base
try:
    cfg = json.load(open(path, encoding="utf-8-sig"))
except (OSError, ValueError):
    cfg = {}
if not isinstance(cfg, dict):
    cfg = {}
cfg_fam = str(cfg.get("family") or "").strip().lower()
cfg_mod = str(cfg.get("model") or cfg.get("model_id") or "").strip().lower()
if fam_raw:
    fn = norm(fam_raw)
    if cfg_fam:
        if norm(cfg_fam) != fn and not (fn in ("qwen", "qwen35", "qwen38") and norm(cfg_fam) in ("qwen", "qwen35", "qwen38")):
            sys.exit(1)
    elif fn not in ("qwen", "qwen35", "qwen38"):
        if fn not in norm(stem):
            sys.exit(1)
if mod_raw:
    mn = norm(mod_raw)
    m_low = mod_raw.lower()
    mod_ok = (
        (cfg_mod and norm(cfg_mod) == mn)
        or stem == m_low
        or stem.endswith("-" + m_low)
        or stem.endswith("_" + m_low)
        or norm(stem) == mn
        or (fam_raw and norm(stem) == norm(fam_raw) + mn)
    )
    if not mod_ok:
        sys.exit(1)
sys.exit(0)
' "$1" "${FAMILY:-}" "${MODEL:-}" 2>/dev/null
}
gpus="${GPUS:-${GPU:-}}"
case "$gpus" in ""|all|ALL) ;; *)
  set -- "$@" --gpu "$gpus"; have=1
  # `launch --gpu` is applied when a model is first set up; a model that is already set up keeps its card. So that GPU / GPUS take effect on
  # a volume that already has the model, run settings for THIS model that name another card are dropped: setup writes them again from the files that are there.
  want=$(printf '%s' "$gpus" | tr -d ' ')
  for c in /data/install/strata-*.json; do
    [ -f "$c" ] || continue
    cfg_matches_target "$c" || continue
    cur=$("$PYBIN" -c 'import json, sys; g = json.load(open(sys.argv[1])).get("gpu"); print(",".join(map(str, g)) if isinstance(g, list) else ("" if g is None else g))' "$c" 2>/dev/null)
    if [ "$cur" != "$want" ]; then
      say "The saved run settings use graphics card '${cur:-default}', GPU/GPUS asks for '$want': making them again (model files are kept)."
      rm -f "$c"
    fi
  done ;;
esac
# GPU_ROLES=1=main,0=helper: a role for each card (main, helper or off; cards you do not name are off).
# #8540 / #12331: drop stale saved run settings ONLY for the target model whose saved gpu_roles conflict with the
# requested roles, never wiping other models on a shared /data volume and never false-wiping when setup omits an
# unused helper card from saved gpu_roles (0:None->helper).
roles=$(printf '%s' "${GPU_ROLES:-}" | tr -d ' ')
if [ -n "$roles" ]; then
  case "$gpus" in ""|all|ALL) ;; *) die "Set GPU_ROLES or GPU / GPUS, not both." 2 ;; esac
  set -- "$@" --gpu-roles "$roles"; have=1
  for c in /data/install/strata-*.json; do
    [ -f "$c" ] || continue
    cfg_matches_target "$c" || continue
    mismatch=$("$PYBIN" -c '
import json, sys
want_raw = sys.argv[2]
want = {}
for part in want_raw.replace(";", ",").split(","):
    part = part.strip()
    if not part:
        continue
    sep = "=" if "=" in part else ":" if ":" in part else None
    if sep:
        k, v = (x.strip().lower() for x in part.split(sep, 1))
        if k.isdigit():
            want[k] = v
try:
    cfg = json.load(open(sys.argv[1], encoding="utf-8-sig"))
except (OSError, ValueError):
    sys.exit(0)
cur = cfg.get("gpu_roles")
if not isinstance(cur, dict):
    print("missing")
    sys.exit(0)
cur_norm = {str(k): str(v).strip().lower() for k, v in cur.items()}
for k, v in want.items():
    got = cur_norm.get(k)
    if v == "off":
        if got not in (None, "off"):
            print(f"{k}:{got}->off")
            sys.exit(0)
    elif v == "helper":
        # #12331: if setup omitted a helper key (e.g. single-card fit or filtered card) leave the config intact
        # instead of wiping it on every restart; only regenerate on an explicit conflict (main or off).
        if got is not None and got != "helper":
            print(f"{k}:{got}->helper")
            sys.exit(0)
    elif got != v:
        print(f"{k}:{got}->{v}")
        sys.exit(0)
for k, got in cur_norm.items():
    if got in ("main", "helper") and want.get(k, "off") == "off":
        print(f"{k}:{got}->off")
        sys.exit(0)
' "$c" "$roles" 2>/dev/null)
    if [ -n "$mismatch" ]; then
      say "The saved run settings $(basename "$c") have different GPU roles ($mismatch) than GPU_ROLES='$roles': making them again (model files are kept)."
      rm -f "$c"
    fi
  done
fi
[ -n "${STRATA_SET:-}" ] && { for kv in $STRATA_SET; do set -- "$@" --set "$kv"; done; have=1; }
[ -n "${DRAFTING:-}" ] && { set -- "$@" --drafting "$DRAFTING"; have=1; }
# LOOP=on|off: Loop (2 steps), Qwen4-35B-A3B only, off unless asked. It goes through `launch --loop`, the same path the app and the Terminal use, so off really clears an earlier on in the saved
# preset (the key, the flags in both spellings and the person's copy of them). Another family: said once and left out (the launcher would say it too).
if [ -n "${LOOP:-}" ]; then
  case "$(printf '%s' "$LOOP" | tr 'A-Z' 'a-z')" in
    off|no|false|0) loop_word=off ;; on|yes|true|1) loop_word=on ;;
    *) die "LOOP=$LOOP is not one of on, off." 2 ;;
  esac
  case "$(printf '%s' "${FAMILY:-}" | tr 'A-Z' 'a-z')" in
    ""|qwen4*) set -- "$@" --loop "$loop_word"; have=1 ;;
    *) say "LOOP=$LOOP is for Qwen4-35B-A3B only, so it is ignored for FAMILY=$FAMILY." ;;
  esac
fi
[ -n "${DRAFT_VOCAB:-}" ] && { set -- "$@" --draft-vocab "$DRAFT_VOCAB"; have=1; }
[ -n "$key" ] && { set -- "$@" --api-key-env STRATA_LAUNCH_KEY; }

# tune once: ask only when this preset has not been tuned yet (a restart must not tune again for 20 minutes)
tune_mode=$(printf '%s' "${TUNE:-}" | tr 'A-Z' 'a-z')
if [ -n "$tune_mode" ] && [ "$tune_mode" != "skip" ]; then
  tuned=""
  if [ -n "$preset_exists" ] && "$STRATA" launch --list-presets 2>/dev/null | grep -E "^$PRESET[[:space:]]" | grep -qv "not tuned"; then tuned=1; fi
  if [ -n "$tuned" ] && [ "${RETUNE:-0}" != "1" ]; then
    say "This preset is already tuned; keeping the tuned settings (set RETUNE=1 to tune again)."
  else
    set -- "$@" --tune "$tune_mode"; have=1
    [ "${RETUNE:-0}" = "1" ] && set -- "$@" --retune     # without it the launcher sees a tuned preset and measures nothing (#4779)
    say "Tuning is on (TUNE=$tune_mode): the first start takes longer (up to about $([ "$tune_mode" = quick ] && echo 20 || echo 120) minutes), once."
  fi
fi
[ "${TUNE_ALLOW_SMALL:-0}" = "1" ] && set -- "$@" --tune-allow-small

if [ -n "$preset_exists" ]; then
  set -- "$@" --preset "$PRESET"
  [ -n "$have" ] && set -- "$@" --save-preset "$PRESET"
elif [ -n "$have" ]; then
  set -- "$@" --save-preset "$PRESET"
else
  warn "No MODEL was set, so Strata picks the model it recommends for this card. Set MODEL (for example MODEL=IQ3_XXS) to choose."
  set -- "$@" --save-preset "$PRESET"
fi

# ---- start; `docker stop` during the download or the load ends it cleanly, after serving it drains and stops the model
stopping=""
launch_pid=""
on_term() {
  stopping=1
  phase stopping
  say "Stop requested: shutting down."
  if [ -n "$launch_pid" ] && kill -0 "$launch_pid" 2>/dev/null; then
    kill -INT "$launch_pid" 2>/dev/null     # the launch is still downloading or loading: it stops what it started
    i=0; while kill -0 "$launch_pid" 2>/dev/null && [ "$i" -lt 30 ]; do sleep 1; i=$((i+1)); done
    kill -TERM "$launch_pid" 2>/dev/null || true
  fi
  "$STRATA" launch --stop --preset "$PRESET" || true
  exit 0
}
trap on_term TERM INT

# A command started with & by a non-interactive sh ignores SIGINT, so `kill -INT` would do nothing. The launch must see it (it is how it
# stops a download or a load cleanly), so it is started through a one-line Python that puts SIGINT back before it runs the Terminal.
RESET_INT='import os, signal, sys; signal.signal(signal.SIGINT, signal.SIG_DFL); os.execv(sys.argv[1], sys.argv[1:])'

phase preparing
if [ -n "${MODEL:-}" ]; then what="${FAMILY:+$FAMILY/}$MODEL${model_path:+ from $model_path}"
elif [ -n "$model_path" ]; then what="the model files in $model_path"
else what="the recommended model"; fi
say "Starting Strata: $what (preset '$PRESET')."
if [ -n "$key" ]; then
  STRATA_LAUNCH_KEY="$key" "$PYBIN" -c "$RESET_INT" "$STRATA" "$@" &
else
  "$PYBIN" -c "$RESET_INT" "$STRATA" "$@" &
fi
launch_pid=$!
wait "$launch_pid"
rc=$?
launch_pid=""
[ -n "$stopping" ] && exit 0
if [ "$rc" -ne 0 ]; then
  phase failed
  die "strata launch stopped with code $rc (the lines above say why). The container ends. Fix that and start it again: finished steps are not repeated, and an interrupted download continues where it stopped." "$rc"
fi

# keep the key where `docker exec ... strata monitor` and the health check can read it (private file on the volume)
( umask 077; "$STRATA" launch --show-key --preset "$PRESET" > "$KEY_FILE" 2>/dev/null ) || true
[ -s "$KEY_FILE" ] || rm -f "$KEY_FILE"
if [ -z "$key" ]; then
  warn "No API_KEY was set, so Strata made one (the server listens on all addresses in the container and will not run without a key)."
  warn "Show it with: docker exec <container> strata launch --show-key --preset $PRESET   Set your own with -e API_KEY=..."
fi
phase serving
say "Serving on port $PORT. Watch it: docker exec -it <container> strata monitor    Stop: docker stop <container>"

# ---- stay up; leave (so a restart policy can act) if the server is gone
bad=0
while [ -z "$stopping" ]; do
  sleep 10 &
  wait $!
  [ -n "$stopping" ] && break
  if "$STRATA" launch --status --output json 2>/dev/null | grep -q '"state": *"ready"'; then bad=0; else bad=$((bad+1)); fi
  if [ "$bad" -ge 3 ]; then
    phase failed
    die "The server is no longer running. Last lines of its log are in /data/install and 'docker logs'." 1
  fi
done
exit 0
