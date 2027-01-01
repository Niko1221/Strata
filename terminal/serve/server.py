"""serve/server.py - plan v0.3 P8: OpenAI and Anthropic endpoints over any engine that maps token ids to tokens.

    python -m serve.server --engine mock --port 8095            (a scripted engine, for clients and tests)
    python -m serve.server --engine strata --config strata.json --port 8080   (the real engine, resident)

Endpoints: POST /v1/chat/completions (OpenAI, stream and non-stream), POST /v1/messages (Anthropic, stream and
non-stream), GET /v1/models, GET /models, GET /props, GET /slots, GET /health, GET /mcp. One sequence at a time behind a FIFO (plan: one resident sequence).
Image generation (optional, when the config has an "images" section): POST /v1/images/generations (OpenAI's shape,
plus seed and steps) runs stable-diffusion.cpp's sd-cli for Qwen-Image-2.1-Turbo, one job at a time on the GPU the
text engine uses (serve/images.py).
Tools from MCP servers (serve/mcp.py, `"mcp_servers"` in the config or --mcp-config) are offered only to requests that
ask for them with `"strata_mcp": true` - the web app does; other clients see exactly the API they always saw.
Images (optional, when the config has a "vision" entry): OpenAI image_url parts and Anthropic image blocks (base64
data, http(s) URLs or local file paths) go through `strata-vision` (the model's mmproj file) and reach the engine as
embeddings (`GENI`).  JPEG/PNG/BMP/GIF go straight in; WebP, TIFF, AVIF, ... (agents like omp send WebP) are
converted to PNG first with Pillow.
A request whose prompt alone does not fit the engine's context is REJECTED with 400, never truncated.  When the prompt
fits but prompt plus max tokens does not (Claude Code asks for 32000, the Harness for 16384), max tokens is shortened to
the room left (less CTX_SLACK) and the thinking budget follows it; `--no-fit-max-tokens` / `"fit_max_tokens": false`
brings back the strict 400 of llama.cpp.
An unset (or 0, or -1) max tokens means "unlimited": whatever the prompt leaves of the context.

The engine boundary is `Engine.generate(prompt_ids, max_new, sampling, cancel) -> iterator of token ids`.
`StrataEngine` keeps one `strata --serve` process resident (weights, expert arena and VRAM tier load once) and
talks to it over stdin/stdout; `MockEngine` is a scripted stand-in that makes every API path testable without a GPU.
"""
from __future__ import annotations
import sys
if sys.platform == "win32":
    # CPython 3.12's WMI helper (_wmi, behind platform.system() / uname()) takes an access violation in a worker thread when WMI refuses the
    # account (0x80041003) and the caller has already gone (DIAG-WINHOST-0216). Without _wmi, platform uses the registry and the environment.
    sys.modules["_wmi"] = None

import argparse
import contextlib
import collections
import base64
import hashlib
import hmac
import codecs
import json
import math
import os
import platform
import queue
import re
import secrets
import select
import signal
import socket
import socketserver
import struct
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unicodedata
import urllib.request
import uuid
from http.client import HTTPException
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Iterator, Protocol
from urllib.parse import parse_qs, urlsplit, unquote

from jinja2 import TemplateSyntaxError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))   # run as a script (run-<model>.bat) as well as a module
from serve.server_parts import head_lora
from serve.server_parts.anthropic_api import (  # noqa: F401  (moved unchanged, file split)
    THINKING_SIGNATURE,
    anthropic_collect,
)
from serve.server_parts.base import (  # noqa: F401  (moved unchanged, file split)
    ANSWER_RESERVE_MIN,
    INKLING_ROOM_MIN_CAP,
    NO_ANSWER_LENGTH,
    NO_ANSWER_STOP,
    INKLING_BUDGET_BY_EFFORT,
    ANSWER_ROOM_MIN_CAP,
    COALESCE_BURST_MS,
    COALESCE_MIN_REQS,
    COALESCE_PREFILL,
    COALESCE_TOKENS,
    COALESCE_WAIT_MS,
    CTX_SLACK,
    ContextOverflow,
    EFFORT_TEXT,
    EFFORT_TURN,
    ENGINE_SILENCE_S,
    FIT_MIN_ROOM,
    HIGH_EFFORT,
    HOLD_KEY,
    SERVICE_TIER_REPORTED,
    check_service_tier,
    IMAGE_PAD,
    IM_END,
    KEEPALIVE_S,
    KEEP_CKPT_KEY,
    LEFTOVER_SETTLE_S,
    LOOPBACK_NAMES,
    LOOP_CHECK_EVERY,
    LOOP_COVERAGE,
    LOOP_HISTORY_WORDS,
    LOOP_TAIL_CHARS,
    LOOP_TAIL_PERIOD,
    LOW_EFFORT,
    PAR_COUNTERS,
    PICTURE_FORMATS,
    PP_CHUNK_MAX,
    PP_FLOOR_TOK_S,
    PP_SLACK,
    RATE_MIN_SPAN_S,
    RATE_WINDOW_S,
    REASONING_CLOSE,
    REASONING_WRAP_UP,
    REPEAT_STOP_TOKENS,
    SESSION_WAIT_MAX_S,
    STALL_CPU_EPS_S,
    STALL_IO_EPS_B,
    V1_V1_ALIASES,
    VISION_START,
    _timeout_env,
    engine_frozen,
    fit_floor,
    focused_recovery_prompt,
    listen_problem,
    reasoning_repeat_coverage,
    reasoning_word_chain,
    rttime_limit_note,
    write_temporary,
)
# Strix Halo Q4 opt-in (STRATA_HALO_Q4=1): enable BCO joint multi-slot prefill when STRATA_COALESCE_PREFILL is unset.
if COALESCE_PREFILL == 0 and not os.environ.get("STRATA_COALESCE_PREFILL") and os.environ.get("STRATA_HALO_Q4") not in (None, "", "0", "false", "off", "no"):
    from strata_control import qwen4_family as _q4f   # the card check of the engine's guard (a Strix Halo 8060S): nothing on any other machine
    if _q4f.halo_q4_active():
        COALESCE_PREFILL = 16
# Apple Silicon Metal opt-in (STRATA_KQP_METAL=1): enable BCO joint multi-slot prefill when STRATA_COALESCE_PREFILL is unset.
if COALESCE_PREFILL == 0 and sys.platform == "darwin" and not os.environ.get("STRATA_COALESCE_PREFILL") and os.environ.get("STRATA_KQP_METAL") not in (None, "", "0", "false", "off", "no"):
    COALESCE_PREFILL = 64
    if not os.environ.get("STRATA_COALESCE_WAIT_MS"):
        COALESCE_WAIT_MS = 20
_KQP_METAL_SAID: set = set()


def kqp_metal_coalesce(env: dict, *, platform_name: str | None = None) -> bool:
    """A Qwen4 Mac start whose engine env has STRATA_KQP_METAL on (the Control's default or the person's value): BCO joint multi-slot prefill (coalesce 64, wait 20 ms), unless STRATA_COALESCE_PREFILL names a value
    (0 too) or the process already coalesces.  True when it was turned on."""
    global COALESCE_PREFILL, COALESCE_WAIT_MS
    if (platform_name or sys.platform) != "darwin" or COALESCE_PREFILL or env.get("STRATA_COALESCE_PREFILL") not in (None, ""):
        return False
    if str(env.get("STRATA_KQP_METAL") or "").strip().lower() in ("", "0", "false", "off", "no"):
        return False
    COALESCE_PREFILL = 64
    if not env.get("STRATA_COALESCE_WAIT_MS"):
        COALESCE_WAIT_MS = 20
    return True


from serve.server_parts.core import (  # noqa: F401  (moved unchanged, file split)
    Detokenizer,
    NO_LINE,
    OPENAI_MAX_STOP,
    SPLIT_REFUSED_FEATURES,
    StopMatcher,
    TOOL_RETRY_MIN_ROOM,
    ToolMarkupHold,
    _MARKUP_OPENER,
    _WIN_DEVICES,
    _line_start,
    add_carry,
    allowed_ids,
    answer_speed,
    batch_slots_on,
    carry_leg,
    closest_declared,
    dead_markup_tail,
    markup_names,
    prefill_leg_stats,
    prompt_tokens_seen,
    request_stats,
    request_timings,
    slot_filename_problem,
    slot_save_dir,
    stop_strings,
    token_limit,
    tool_retry_note,
    top_logprobs,
)
from serve.server_parts.end_tokens import (  # noqa: F401  (moved unchanged, file split)
    end_token_ids,
)
from serve.server_parts.opencc_filter import (  # opt-in Simplified<->Traditional streaming filter
    OPENCC_PRESETS,
    OpenCCError,
    OpenCCStreamFilter,
    ToolArgDisplayFilter,
    open_converter,
)
from serve.server_parts.engines import (  # noqa: F401  (moved unchanged, file split)
    ByteTokenizer,
    ClientGone,
    DRAFT_COSTS_DEFAULT_PLATFORMS,
    DRAFT_HEAD_FAIL,
    DRAFT_HEAD_HINT,
    ENGINE_REQUEST,
    Engine,
    EngineClosing,
    EngineDied,
    EngineNonFinite,
    EngineSilent,
    EngineStarting,
    EngineStuck,
    FATAL_PREFIXES,
    GpuBusy,
    HIP_IGPU_ARCHS,
    HOOK_REASON_MAX,
    ModelBusy,
    PAGE_CSP,
    PARALLEL_MAX,
    QueueCancelled,
    QueueWaitExpired,
    SPLIT_MAX_LANES,
    ServerStopping,
    SessionRefused,
    TRANSIENT_START_MARKS,
    VisionNoRoom,
    _BTRACE,
    _POOL_CORES_OK,
    _RequestOwned,
    _VISION_ARCH_SIGNS,
    _WIN_CRASH,
    _dir_writable,
    _echoing,
    _engine_texts,
    _gpu_numbers,
    btrace,
    card_note,
    card_roles_lines,
    conversation_cache_view,
    conversation_slots,
    cpu_isa_words,
    died_note,
    draft_costs_default,
    draft_costs_dir,
    engine_arch_note,
    engine_binary,
    engine_crashed,
    engine_exit_words,
    engine_has_text,
    engine_silence_s,
    experts_loading_words,
    explain_hip_device_map,
    gpu_all_off,
    gpu_list,
    gpu_roles_active,
    gpu_speed_scores,
    hip_no_card_message,
    hip_speed_scores,
    hook_echo,
    hook_reason,
    hook_text,
    igpu_cards,
    layer_split_of,
    layer_split_value,
    learned_profile_args,
    map_hip_devices_by_cards,
    monitored_gpu,
    network_path,
    own_path_context_warning,
    parallel_args,
    parallel_flag_conflicts,
    parallel_slots,
    parse_batch_window_sample,
    parse_engine_stage_line,
    parse_hip_devices,
    parse_stage_in_flight_sample,
    pick_hip_devices,
    pool_cores_args,
    pp_floor_tok_s,
    profile_shape,
    read_engine_stage_log,
    sh_stream_warning,
    start_exit_note,
    start_failure_hint,
    start_log_marks,
    start_log_tail,
    start_log_text,
    unload_wait,
    helper_gpus,
    visible_device_order,
    vision_log_size,
    vision_log_tail,
    vision_start_error,
)
from serve.server_parts.http_api import (  # noqa: F401  (moved unchanged, file split)
    BadBody,
    CARD_PENALTIES,
    DESKTOP_FREE_MIB,
    DESKTOP_RESERVE_MIB,
    FAMILY_MODEL_NAMES,
    FAULTHANDLER_OFF,
    MODEL_CARD_SAMPLING,
    READER_NEEDS_MIB,
    SAMPLING_ALIASES,
    SHARED_KEYS,
    SPLIT_KEYS,
    Server,
    VISION_ON_DEMAND_BY_DEFAULT,
    VISION_RESERVE_MIB,
    _ON_DEMAND_NOT_WITH,
    _component_exe,
    _history_call_names,
    _is_ip,
    _name_in,
    allowed_hosts_of,
    anthropic_error_type,
    api_key_of,
    apply_saved_tuning,
    arm_faulthandler,
    asks_greedy,
    bearer_or_api_keys,
    check_request_sampling,
    clean_shared_defaults,
    default_model_name,
    desktop_vram_note,
    explicit_no_key,
    host_allowed,
    host_name,
    key_list,
    key_matches,
    matched_key,
    lift_reasoning_effort_arg,
    linux_desktop,
    load_shared_settings,
    model_card_sampling,
    open_server_warning,
    origin_allowed,
    origins_of,
    parse_config_text,
    read_config,
    mtp_greedy_default,
    request_asks_sampling,
    sampling_defaults_from_config,
    shared_preserve,
    split_joined_args,
    tool_call_recovery_setting,
    undeclared_tool_calls_setting,
    warn_budget_over_ram,
    warn_tight_ram,
    with_component_engine,
    with_current_reader,
    strip_vision_flags,
    text_only_after_reader_failure,
    vision_policy,
    with_history_tools,
)
from serve.server_parts.openai_api import (  # noqa: F401  (moved unchanged, file split)
    LPLines,
    LogprobEntries,
    PP_DONE_TAIL,
    _is_json,
    _same_json,
    _structured_logprobs,
    _with_reasoning,
    logprob_span,
    openai_collect,
)
from serve.frontend import (CALL_END, CALL_START, FUNC_END, FUNC_START, THINK_END, ChatTemplate, Event,  # noqa: E402
                            Hy4OutputParser, InklingOutputParser, JsonOutputParser, OutputParser,
                            parser_for_template, anthropic_to_messages, anthropic_tools,
                            safe_json_dumps, sanitize_json_value,
                            forced_call, images_of, literal_tags, mark_json_literals, mark_think_literals, openai_to_messages, require_messages,
                            tool_choice_of, unmark_think_literals, thinking_enabled, WRITTEN_CALLS,
                            continuation_of, CONTINUE_KEY)
from serve.mcp import McpCancelled, hub_from_config, resolve_image_results  # noqa: E402
from serve import appendlog  # noqa: E402
from serve.fifo_lock import FifoLock  # noqa: E402
from serve.hy4_flash_pictures import Hy4FlashPictures
from serve import runconfig  # noqa: E402
from serve import expert_heat  # noqa: E402
from serve import commit_limit  # noqa: E402
from serve import oomd_pacer  # noqa: E402
from serve import lastrun  # noqa: E402
from serve import hy4_kind  # noqa: E402
from serve import hy4_dialect  # noqa: E402
from serve import inkling_kind  # noqa: E402
from serve import inkling_dialect  # noqa: E402
from serve import ling32_kind  # noqa: E402
from serve import ling32_dialect  # noqa: E402
from serve import nemochonk_kind  # noqa: E402
from serve import nemochonk_dialect  # noqa: E402
from serve import nemochonk_images  # noqa: E402
from serve import muse_kind  # noqa: E402
from serve import muse_dialect  # noqa: E402
from serve import dsv41_kind  # noqa: E402
from serve import dsml  # noqa: E402
from serve import ds_pictures  # noqa: E402
from serve import qwen4_kind  # noqa: E402
from serve import hip_graph_env  # noqa: E402
from serve import kqp_default  # noqa: E402
from serve import qwen4_dialect  # noqa: E402
from serve.webfiles import subtree_file as web_subtree_file  # noqa: E402
from strata_control import engine_component  # noqa: E402
from strata_control import tls  # noqa: E402
from strata_control.childenv import arena_env, limit_own_arenas, quiet_crash_env  # noqa: E402
from strata_control import reader_room  # noqa: E402

tls.install()       # #3722: image URLs and tool servers over HTTPS are checked against the operating system's certificates
from strata_control import hipblaslt_tuning  # noqa: E402
from strata_control import speed_switches  # noqa: E402
from strata_control import vision_reader  # noqa: E402
from strata_control import draft_layer  # noqa: E402
from strata_control import drafting  # noqa: E402
from strata_control import vram_fit  # noqa: E402
from strata_control import user_args  # noqa: E402
from strata_control import gpu_roles  # noqa: E402
from serve import ready as ready_file  # noqa: E402
from serve import owner_guard  # noqa: E402
from serve import launch_identity  # noqa: E402
from serve import logit_bias as bias_api  # noqa: E402
from serve import lifeline  # noqa: E402
from serve.structured import StructuredOutputError, prepare_format, format_schema, validated_json, extract_json  # noqa: E402
from serve import constrain  # noqa: E402   (constrained decoding: token masks, optional llguidance)
from serve import responses as responses_api  # noqa: E402
from serve.responses import ResponsesError, error_body as responses_error_body  # noqa: E402
from serve import muse_vision
from serve import images as images_api  # noqa: E402
from serve import mongrelkv as mongrelkv_srv  # noqa: E402


class DraftDowngradeError(RuntimeError):
    """A15: a non-fatal first draft step failure; the server retries this chat without drafts."""


#: A15 (#10781): full GPU-fault phrase list mirrored from engine/src/program/generate.cpp:exit_if_gpu_fatal,
#: plus explicit chat-state-copy failure phrases. Any matching ERR line is classified as EngineDied (HTTP 503), never 400.
GPU_FATAL_PHRASES = (
    "fatal gpu error",
    "illegal memory access",
    "illegal address",
    "hiperrorillegaladdress",
    "cudaerrorillegaladdress",
    "unspecified launch failure",
    "launch failure",
    "cudaerrorlaunchfailure",
    "hiperrorlaunchfailure",
    "hardware exception",
    "illegal instruction",
    "misaligned address",
    "uncorrectable",
    "launch timed out",
    "device-side assert",
    "device lost",
    "device_lost",
    "ur_result_error_device_lost",
    "ccs job timeout",
    "chat state copy failed",
    "failed to copy chat state",
    "slot copy failed",
    "state copy failed",
    "pinned-memory-exhausted",
    "pinned memory exhausted",
)


def is_gpu_fatal_error(text: str | None) -> bool:
    low = str(text or "").lower()
    return bool(low) and any(p in low for p in GPU_FATAL_PHRASES)


def is_draft_step_failure(text: str | None) -> bool:
    """True when an engine ERR line reports a first-draft failure (MTP or DFlash2) without a dead GPU."""
    low = str(text or "").lower()
    if not low or is_gpu_fatal_error(low):
        return False
    return any(p in low for p in ("mtp draft step", "dflash2 draft step", "first draft failed", "draft step failed"))


def is_oom_error(text: str | None) -> bool:
    """N8: True when an engine error text indicates out-of-memory (must NOT trigger unproven rollback)."""
    low = str(text or "").lower()
    return any(p in low for p in (
        "out of memory", "cudaerrormemoryallocation", "hiperroroutofmemory",
        "oom", "cannot allocate", "not enough free vram", "memory allocation failed",
    ))


def is_pin_gpu_kill(text: str | None) -> bool:
    """A9 (#5708) / #11451: True when failure indicates host expert pinning exhausted/killed the GPU context."""
    low = str(text or "").lower()
    if not low:
        return False
    if "pinned-memory-exhausted" in low or "pinned memory exhausted" in low:
        return True
    has_pin = any(k in low for k in ("cudahostregister", "hiphostregister", "pin experts", "pinned arena", "pinning", "hostregister"))
    has_gpu_err = any(k in low for k in ("gpu", "cuda", "hip", "out of memory", "launch failure", "illegal", "failed"))
    return has_pin and has_gpu_err


def _is_laptop_or_battery(env: dict | None = None) -> bool:
    """Z1: True when running on battery power or a laptop/portable system (where idle warmup stays opt-in)."""
    src = os.environ if env is None else env
    override = str(src.get("STRATA_POWER_SOURCE") or "").strip().lower()
    if override in ("battery", "laptop", "portable", "low-power", "low_power"):
        return True
    if override in ("ac", "desktop", "mains"):
        return False
    if sys.platform == "win32":
        try:
            import ctypes
            class _SYSTEM_POWER_STATUS(ctypes.Structure):
                _fields_ = [
                    ("ACLineStatus", ctypes.c_ubyte),
                    ("BatteryFlag", ctypes.c_ubyte),
                    ("BatteryLifePercent", ctypes.c_ubyte),
                    ("SystemStatusFlag", ctypes.c_ubyte),
                    ("BatteryLifeTime", ctypes.c_ulong),
                    ("BatteryFullLifeTime", ctypes.c_ulong),
                ]
            st = _SYSTEM_POWER_STATUS()
            if ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(st)):
                if st.ACLineStatus == 0:
                    return True
                # BatteryFlag: 128 = no system battery (desktop), 255 = unknown
                if st.BatteryFlag not in (128, 255):
                    return True
                if st.ACLineStatus == 1 and st.BatteryFlag == 128:
                    return False
        except Exception:  # noqa: BLE001
            pass
    elif sys.platform.startswith("linux"):
        try:
            ps = Path("/sys/class/power_supply")
            if ps.is_dir() and any(p.name.startswith("BAT") for p in ps.iterdir()):
                return True
        except OSError:
            pass
        try:
            ct = Path("/sys/class/dmi/id/chassis_type").read_text(encoding="utf-8").strip()
            # SMBIOS portable/laptop/notebook/handheld/convertible chassis types
            if ct in ("8", "9", "10", "11", "14", "30", "31", "32"):
                return True
        except OSError:
            pass
    try:
        import psutil
        batt = psutil.sensors_battery()
        if batt is not None:
            return True
    except Exception:  # noqa: BLE001
        pass
    return False


def idle_warmup_default_enabled(env: dict | None = None) -> bool:
    """Z1: honor explicit STRATA_IDLE_WARMUP; when unset, default OFF (opt-in) on laptops/battery and ON on desktop AC."""
    src = os.environ if env is None else env
    raw = src.get("STRATA_IDLE_WARMUP")
    if raw is not None and str(raw).strip() != "":
        return str(raw).strip().lower() not in ("0", "false", "no", "off")
    return not _is_laptop_or_battery(src)


def lower_resident_budget_args(args: list[str], *, factor: float = 0.75, default_gib: float = 12.0, min_gib: float = 2.0) -> list[str]:
    """A9 (#5708): return args with a lower `--resident-budget-gib` (dropping `--resident-experts`) for pin-kill re-exec."""
    out: list[str] = []
    cur: float | None = None
    i = 0
    raw = [str(a) for a in (args or ())]
    while i < len(raw):
        if raw[i] == "--resident-experts":
            i += 1
            continue
        if raw[i] == "--resident-budget-gib" and i + 1 < len(raw):
            try:
                cur = float(raw[i + 1])
            except ValueError:
                cur = None
            i += 2
            continue
        out.append(raw[i])
        i += 1
    next_gib = max(min_gib, round((cur * factor) if (cur and cur > min_gib) else default_gib, 1))
    out += ["--resident-budget-gib", f"{next_gib:g}"]
    return out


#: A15: cautious fallback switch presets per GPU arch on 2nd death in 24h (stage 1) and escalation (stage 2).
CAUTIOUS_PRESETS_BY_ARCH: dict[str, tuple[dict[str, str], ...]] = {
    "gfx1201": ({"STRATA_R9700_Q4_EXACT": "1"}, {"STRATA_R9700_Q4": "0"}),
    "gfx1200": ({"STRATA_GFX12_WMMA_DEFAULTS": "0"},),
    "gfx110": ({"STRATA_GFX11_WMMA_DEFAULTS": "0"},),
    "gfx103": ({"STRATA_RDNA2_PERF": "0", "STRATA_GFX103_DEFAULTS": "0"},),
}


def cautious_env_for_arch(archs: list[str] | tuple[str, ...] | None, stage: int = 1) -> dict[str, str]:
    """Return cautious fallback env switches for `archs` at `stage` (1 = 2nd death, 2 = 3rd death), or {} if none."""
    norm = [str(a).strip().lower() for a in (archs or ()) if str(a).strip()]
    if not norm:
        return {}
    out: dict[str, str] = {}
    idx = max(0, int(stage) - 1)
    for a in norm:
        if a in CAUTIOUS_PRESETS_BY_ARCH:
            stages = CAUTIOUS_PRESETS_BY_ARCH[a]
            out.update(stages[min(idx, len(stages) - 1)])
            continue
        for prefix, stages in CAUTIOUS_PRESETS_BY_ARCH.items():
            if a.startswith(prefix):
                out.update(stages[min(idx, len(stages) - 1)])
                break
    return out


def _spawn_env_index(parts) -> int:
    """Index of the `env` dict inside a `StrataEngine.spawn` tuple `(exe, args, cwd, log, env, lazy, cpus)`.
    Returns 4 for real 7-tuples (and any tuple of length >= 5), or 3 for legacy 4-tuple mocks `(exe, args, cwd, env)`."""
    if len(parts) > 4:
        return 4
    if len(parts) == 4 and isinstance(parts[3], dict):
        return 3
    return -1


def _launcher_gpu_archs(cfg: dict | None) -> list[str]:
    """F1: resolve real GPU architecture strings (`gfx1201`, `sm_120`, etc.) from the launcher/hardware probe so
    `_apply_cautious_fallback()` and death logs always know the card architecture even when the engine prints no INFO arch."""
    if not isinstance(cfg, dict):
        return []
    be = str(cfg.get("backend") or "cuda").strip().lower()
    found: list[str] = []
    try:
        if be == "hip":
            linux_archs = qwen4_kind.engine_card_archs(cfg)
            if linux_archs:
                found = [str(a).strip().lower() for a in linux_archs if str(a).strip()]
        if not found:
            _b, hw_archs = drafting.hardware_of_config(cfg)
            if hw_archs:
                found = [str(a).strip().lower() for a in hw_archs if str(a).strip()]
        if not found and be == "hip":
            hip_a = engine_component.hip_archs_present()
            if hip_a:
                found = [str(a).strip().lower() for a in hip_a if str(a).strip()]
    except Exception:  # noqa: BLE001 - best-effort hardware arch lookup
        return []
    return list(dict.fromkeys(found))


def strip_draft_args(args: list[str], *, exe: str | None = None, backend: str | None = None, hy4_flash: bool = False) -> list[str]:
    """A15/F1 (#12317/#12337/#12319): remove drafting flags for safe cautious restart, tailored to each engine's CLI contract.

    - Main engine (`strata` / `strata-q4-lite`): strips MTP/DFlash2/lookup flags and passes `--spec 2 --suffix-draft 0`
      (NEVER `--spec 1`, which native IQ packs and `--serve` reject with exit 2; NEVER `--lookup-max-t`, which Arc rejects).
    - Hy4.1-Flash (`strata-hy4` / `--engram` / `hy4_flash=True`): strips `--draft`, `--draft-model`, `--draft-max`,
      `--draft-window`, `--draft-tokens`, and passes `--draft off` (prevents rediscovery of orphaned DFly model).
    - Other dedicated engines (`ling32`, `nemochonk`, `muse`, `dsv41`, `inkling`): strips draft flags and appends no unknown flags.
    """
    raw = [str(a) for a in (args or ())]
    # #12623: --prefill-head-alias requires --mtp or --draft dflash2 with --mtp-draft-vocab; strip it whenever A15 drops drafts.
    drop_bool = {"--batch-mtp", "--spec-adaptive", "--prefill-head-alias"}
    drop_val = {
        "--mtp", "--mtp-auto", "--mtp-q4", "--mtp-hnorm", "--mtp-draft-vocab",
        "--draft", "--draft-model", "--draft-max", "--draft-window", "--draft-tokens",
        "--dflash2", "--draft-conf", "--draft-fallback",
        "--draft-costs", "--draft-costs-key",
        "--spec", "--spec-min-p", "--spec-long-ctx",
        "--suffix-draft", "--lookup-max-t", "--lookup-chain",
    }
    out: list[str] = []
    i = 0
    while i < len(raw):
        tok = raw[i]
        if tok in drop_bool:
            i += 1
            continue
        if tok in drop_val:
            i += 2 if i + 1 < len(raw) and not raw[i + 1].startswith("--") else 1
            continue
        out.append(tok)
        i += 1
    # Hy4 rejects an orphaned DFly model and can rediscover it unless explicitly disabled.
    is_hy4 = bool(hy4_flash or (exe and hy4_kind.is_hy4_exe(exe)) or "--engram" in raw)
    if is_hy4:
        out += ["--draft", "off"]
        return out
    is_other_engine = bool(exe and (
        ling32_kind.is_ling32_exe(exe)
        or nemochonk_kind.is_nemochonk_exe(exe)
        or muse_kind.is_muse_exe(exe)
        or dsv41_kind.is_dsv41_exe(exe)
        or inkling_kind.is_inkling_exe(exe)
    ))
    if is_other_engine:
        return out
    out += ["--spec", "2", "--suffix-draft", "0"]
    return out


# Opt-in "reasoning_soft_landing": true.  Whatever set the budget (the config, the request, POST /settings, or the
# answer room left by max_tokens), the thinking is landed instead of cut: a note once LANDING_NOTE_SHARE of the budget
# is left (at the end of a sentence), then, at the budget, the wrap-up waits for the end of a sentence for at most
# LANDING_GRACE_SHARE of it more.  Both are shares of the budget, clamped, so they follow whatever budget applies.
REASONING_LANDING_NOTE = ("\n\nI have about {left} tokens of thinking left: time to finish my plan and get ready to "
                          "answer.\n\n")
LANDING_MIN_BUDGET = 256                    # below this, no landing: the budget is cut as before
LANDING_NOTE_SHARE, LANDING_NOTE_MIN, LANDING_NOTE_MAX = 0.15, 128, 2048
LANDING_GRACE_SHARE, LANDING_GRACE_MIN, LANDING_GRACE_MAX = 0.05, 32, 512
LANDING_ENDS = ".!?"                        # what ends a sentence (the last visible character written)


def landing_sentence_end(text):
    """True when the text written so far ends a sentence: its last visible character is . ! or ? (a line break alone,
    as after a heading such as "Vehicles:", does not count; nor does a digit's point, as in "3.")."""
    s = text.rstrip()
    return bool(s) and s[-1] in LANDING_ENDS and not (s[-1] == "." and len(s) > 1 and s[-2].isdigit())


def soft_landing_plan(budget, max_new):
    """(note_at, grace) for a thinking budget, or None below LANDING_MIN_BUDGET.  note_at: the thinking token from
    which the note is written; grace: how many tokens past the budget the wrap-up may wait for a sentence's end (never
    more than a quarter of the room max_tokens leaves past the budget, so the answer keeps its room)."""
    if not budget or budget < LANDING_MIN_BUDGET:
        return None
    note = min(LANDING_NOTE_MAX, max(LANDING_NOTE_MIN, int(budget * LANDING_NOTE_SHARE)))
    grace = min(LANDING_GRACE_MAX, max(LANDING_GRACE_MIN, int(budget * LANDING_GRACE_SHARE)))
    if max_new and max_new > 0:
        grace = min(grace, max(0, (max_new - budget) // 4))
    return budget - note, grace


def popen(what: str, args: list, role: str = "engine", **kw):
    """#735: subprocess.Popen, but Windows' refusal to start a program (WinError 4551, or 1260 when a policy blocks it:
    Smart App Control on a clean Windows 11 blocks an exe that is not signed) is said in words instead of a bare
    OSError.  On Windows the program gets no console window of its own (as serve/mcp.py's servers): a server started
    without a console (pythonw, a service, a launcher that hides it) would otherwise open one for the engine and one
    for the image encoder; their output goes through pipes and the log either way."""
    if os.name == "nt":
        kw.setdefault("creationflags", getattr(subprocess, "CREATE_NO_WINDOW", 0))
    try:
        return lifeline.popen(args, role, **kw)       # a child that cannot outlive this server (serve/lifeline.py)
    except OSError as e:
        if getattr(e, "winerror", None) in (4551, 1260):
            raise OSError(f"Windows blocked {what} ({args[0]}): Smart App Control, or an application-control policy, does "
                          "not let a program that is not signed run. Turn Smart App Control off (Windows Security > App "
                          "& browser control > Smart App Control settings), or - for the image encoder only - run setup "
                          "with --vision no (see docs/TROUBLESHOOTING.md)") from e
        raise


# How long close() gives the engine at each step of ending it (seconds). Module values so that a test can shorten them.
ENGINE_QUIT_WAIT_S, ENGINE_TERM_WAIT_S, ENGINE_KILL_WAIT_S = 20, 5, 20
ENGINE_QUIT_WAIT_WSL2_S = 60.0


def _is_wsl2(env=None) -> bool:
    """True when running under Linux WSL2 (unpinning tens of GB across the vmmem/dxgkrnl bridge takes longer than 20 s; #11044)."""
    if not sys.platform.startswith("linux"):
        return False
    src = os.environ if env is None else env
    if src.get("WSL_DISTRO_NAME") or src.get("WSL_INTEROP"):
        return True
    try:
        return "microsoft" in Path("/proc/version").read_text(encoding="utf-8", errors="ignore").lower()
    except OSError:
        return False


def engine_quit_wait_s(cfg: dict | None = None, env=None) -> float:
    """How long StrataEngine.close() waits for STOP+QUIT before terminating (#11044).
    Priority: STRATA_ENGINE_QUIT_WAIT_S env -> cfg['engine_quit_wait_s'] -> patched ENGINE_QUIT_WAIT_S -> 60 s on WSL2 -> 20 s."""
    src = os.environ if env is None else env
    raw = str(src.get("STRATA_ENGINE_QUIT_WAIT_S", "") or "").strip()
    if raw:
        try:
            val = float(raw)
            if val > 0:
                return val
        except ValueError:
            pass
    if isinstance(cfg, dict) and cfg.get("engine_quit_wait_s") is not None:
        try:
            val = float(cfg["engine_quit_wait_s"])
            if val > 0:
                return val
        except (TypeError, ValueError):
            pass
    if ENGINE_QUIT_WAIT_S != 20:
        return float(ENGINE_QUIT_WAIT_S)
    return float(ENGINE_QUIT_WAIT_WSL2_S) if _is_wsl2(src) else float(ENGINE_QUIT_WAIT_S)


def end_leftover_engines(exe: str) -> None:
    """Before an engine starts: end the ones a lost server left running (strata_control/procs.py). Only a process
    this install recorded whose starter is gone, or an orphan of exactly this executable running --serve, and only
    after its PID, start time and command line are checked again at the moment of the signal. Never raises.
    #4051: the new engine is not started while the old one still holds its memory (tens of GB take longer than the
    10 s this used to wait): a 40 GiB arena loaded beside 50 GiB the old engine had not returned put a 60 GiB PC into
    memory reclaim for good.  One still there after LEFTOVER_SETTLE_S is said in plain words, and the start goes on
    (the engine waits for the RAM itself and warns; nothing is refused)."""
    if os.environ.get("STRATA_KEEP_LEFTOVERS") == "1":
        return
    try:
        from strata_control import procs
        say = lambda text: print(text, flush=True)        # noqa: E731
        stuck = [r["pid"] for r in procs.end_leftovers(say=say, settle=LEFTOVER_SETTLE_S)["stuck"]]
        stuck += [r["pid"] for r in procs.end_orphans(exe, say=say, settle=LEFTOVER_SETTLE_S) if r["outcome"] == "stuck"]
        if stuck:
            print(f"[strata] WARNING: the engine from an earlier run (process {', '.join(map(str, stuck))}) was told to stop "
                  f"but still holds its memory after {LEFTOVER_SETTLE_S:.0f} s. Starting the next one now can leave this PC "
                  "short of RAM and very slow: wait until that process is gone (it is shown by `ps`/Task Manager), "
                  "or restart the PC if it does not go.", flush=True)
    except Exception as e:  # noqa: BLE001 - a failed check must not stop a start
        print(f"[strata] could not check for engines left by an earlier run: {type(e).__name__}", flush=True)


def combined_embeddings_path(vision_dir: Path, nbytes: int) -> Path:
    """#874: where one request's combined image-embeddings file goes.  Every request with images rewrites it (it is
    deleted after the request), which on a disk is steady heavy writing: on Linux it goes to /dev/shm when that has
    room (the engine reads it back at once), on Windows the file is opened short-lived (the cache is not forced out
    to the drive).  Anywhere else, or when /dev/shm is too small (Docker's default is 64 MB), it stays in the encoder's
    own directory, as before."""
    name = f"req-{uuid.uuid4().hex[:12]}.sve"
    shm = Path("/dev/shm")
    if os.name != "nt" and shm.is_dir() and os.access(shm, os.W_OK):
        try:
            if shutil.disk_usage(shm).free > 2 * nbytes + (16 << 20):
                return shm / f"strata-vision-{os.getpid()}-{name}"
        except OSError:
            pass
    return Path(vision_dir) / name


QUEUE_BEAT_S = 10.0         # a request waiting for the single turn sends a keep-alive this often (#1619)


# #4271: a streaming client that stops reading (a hung process, a network that dropped) leaves the thread that writes to
# it blocked once the socket buffers are full - and that thread holds the engine's turn.  A write that makes no progress
# for this long ends the request as a disconnect (the engine is stopped, the turn given back).  0: no limit, as before.
STREAM_WRITE_TIMEOUT_S = float(os.environ.get("STRATA_STREAM_WRITE_TIMEOUT_S", "60") or 0)
# Reads that had no timeout (#1317).  A blocking read of the image encoder's pipe or of the engine's READY line that
# never returned held the request turn for good: the engine then sat idle in its command loop, so no watchdog could
# fire and every later request queued behind it (the "lost step" class of #481).  Generous on purpose: a cold model
# load, a slow disk or a slow CPU encode is not a hang.  Only a process that says nothing at all for this long is
# ended; the next request starts it again.
# STRATA_ENGINE_READY_S / STRATA_VISION_READY_S / STRATA_VISION_ENCODE_S override them (0 = wait for ever, as before).


# #1317 part 2: the quick watchdog for a FROZEN engine.  engine_silence_s (above) is generous on purpose: a slow PC reads a
# prompt chunk for minutes without a line.  But an engine that prints nothing for ENGINE_STALL_S and also uses no CPU time and
# moves no bytes of I/O in that time is not slow, it is idle or frozen (a deadlock in a CUDA call, a driver stall, a lost
# step), and waiting longer cannot help: it is ended, and the next request starts it again.  An engine that is silent but
# still working is never ended by this, only reported once (the recommendation: engine_silence_s, or this variable).
# STRATA_ENGINE_STALL_S overrides it (0 = off).  Needs psutil (setup installs it); without it nothing is ended.
ENGINE_STALL_S = _timeout_env("STRATA_ENGINE_STALL_S", 90.0)
# #11578: Qwen4+MTP mid-thinking quiet-heartbeat stall watchdog (seconds of quiet heartbeats after >=256 thinking tokens
# before downgrading this turn to non-draft spec=0 and resuming seamlessly; 0 = off).
THINK_STALL_S = _timeout_env("STRATA_THINK_STALL_S", 45.0)
# --batch: new requests take the control lines (one prompt read at a time) short prompts first: a prompt of at most
# STRATA_ADMIT_SHORT_FIRST tokens goes before longer ones (opt-in; unset or 0: whoever gets the lock first), and a
# longer one that waited STRATA_ADMIT_MAX_WAIT_S (default 30) counts as short.  A chat question then waits for the one
# read in progress, not for every agent read that came before it.
try:
    ADMIT_SHORT_FIRST = max(0, int(os.environ.get("STRATA_ADMIT_SHORT_FIRST") or 0))
except ValueError:
    ADMIT_SHORT_FIRST = 0
ADMIT_MAX_WAIT_S = _timeout_env("STRATA_ADMIT_MAX_WAIT_S", 30.0) or 0.0


VISION_READY_S = _timeout_env("STRATA_VISION_READY_S", 300.0)
VISION_ENCODE_S = _timeout_env("STRATA_VISION_ENCODE_S", 300.0)
# #12844: Windows does not count the VRAM another process has just given back as free for the engine, for up to a few seconds:
# the waits before the expert cache is asked for again (elsewhere: not at all)
VRAM_SETTLE_S = (2.0, 3.0, 5.0) if sys.platform == "win32" else ()
ENGINE_READY_S = _timeout_env("STRATA_ENGINE_READY_S", 900.0)
# #7060: ENGINE_READY_S (config "engine_ready_s", STRATA_ENGINE_READY_S) is how long a start may go WITHOUT A SIGN OF LIFE, not
# how long it may take in all: a model read from a slow disk can need much longer than 15 minutes.  A sign of life is a new line in the
# engine's log or more bytes read from disk by the engine process; each one moves the deadline to ENGINE_READY_S after it.  The whole
# start ends at READY_CEILING_S (or four windows, whichever is longer) after it began, whatever it prints.
READY_CEILING_S = 7200.0
READY_POLL_S = 5.0


class ReadyDeadline:
    """The READY deadline of an engine start (#7060): `window_s` after the start, moved to `window_s` after the latest sign of life.
    `probe()` returns a tuple of counters that only grow while the engine works (log size, bytes read); any one growing is a sign of life.
    A probe that fails (psutil missing, the process gone) shows no sign: the deadline stays where it is, as before this existed."""

    def __init__(self, window_s: float, probe, now=time.monotonic, ceiling_s: float = READY_CEILING_S):
        self.window = float(window_s)
        self.probe, self.now = probe, now
        self.start = now()
        self.deadline = self.start + self.window
        self.hard = self.start + max(float(ceiling_s), 4.0 * self.window)
        self.moved = False
        self.seen = self._look()

    def _look(self):
        try:
            return tuple(self.probe())
        except Exception:  # noqa: BLE001 - a probe that cannot be read is no sign of life
            return None

    def left(self) -> float:
        """Seconds until the deadline now (<= 0: it has passed), after looking for a sign of life."""
        t = self.now()
        cur = self._look()
        if cur is not None:
            if self.seen is not None and any(c > s for c, s in zip(cur, self.seen)):
                later = min(t + self.window, self.hard)
                if later > self.deadline:
                    self.deadline, self.moved = later, True
            self.seen = cur
        return self.deadline - t

    def elapsed(self) -> float:
        return self.now() - self.start


# A stalled peer must release the request turn; 0 preserves unbounded socket waits.
PEER_STALL_S = _timeout_env("STRATA_PEER_STALL_S", 120.0)


# ------------------------------------------------------------------------------------------------ engines


class MockEngine:
    """Replays a scripted completion (text) as token ids, one per step, then the end-of-turn token.  Given a list of
    scripts, each request gets the next one and the last one repeats (a tool call, then the answer after it)."""

    def __init__(self, tokenizer, script: str | list[str], max_context: int = 32768, delay_s: float = 0.0,
                 cycle: bool = False):
        self.tok, self.max_context, self.delay = tokenizer, max_context, delay_s
        end = tokenizer.encode(IM_END, parse_special=True)
        self.scripts = [tokenizer.encode(x, parse_special=True) + end for x in ([script] if isinstance(script, str)
                                                                                 else script)]
        self.script, self.turns = self.scripts[0], 0
        # `cycle` picks the script by request position instead of advancing to the last one and staying
        # there. A harness adds requests the script author did not plan for -- a session title, a re-ask
        # after a tool result -- and with the default behaviour one extra request shifts every later
        # reply, so a run looks like a model that simply chose differently.
        self.cycle = bool(cycle)
        self.last_prompt: list[int] = []

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.last_prompt = list(ids)
        self.last_embeddings = embeddings
        self.last_sampling_constraint = (sampling or {}).get(constrain.KEY)
        if len(self.scripts) > 1:
            if self.cycle:
                self.script = self.scripts[self.turns % len(self.scripts)]
            else:
                self.script = self.scripts[min(self.turns, len(self.scripts) - 1)]
            self.turns += 1
        c = (sampling or {}).get(constrain.KEY) if getattr(self, "supports_mask", False) else None
        if c is not None:                                   # tests: MockEngine.supports_mask = True
            yield from c.mock_replay(self.script, max_new, cancel, self.delay)
            return
        for t in self.script[:max_new]:
            if cancel.is_set():
                return
            if self.delay:
                time.sleep(self.delay)
            yield t


START_RETRIES = max(0, int(os.environ.get("STRATA_START_RETRIES", "3") or 0))


def transient_start_failure(log: str | None, offset: int, elapsed_s: float, rc: int | None = None) -> bool:
    """True when the start that wrote the log from `offset` failed the transient way above: within 30 s, and its lines
    are only the launcher's own "engine started" line plus (optionally) a GPU runtime failure.  An exit with no line
    at all counts only when it was not the engine's own error exit (1: it said why on stdout)."""
    if not log or elapsed_s > 30.0:
        return False
    try:
        with open(log, "rb") as f:
            f.seek(offset)
            text = f.read(64 * 1024).decode("utf-8", "replace")
    except (OSError, ValueError):
        return False
    lines = [x.strip() for x in text.splitlines() if x.strip()]
    engine_lines = [x for x in lines if not x.startswith("[strata]")]
    if any(m in text for m in TRANSIENT_START_MARKS):
        return all(x.startswith("terminate called") or x.startswith("what()") or
                   any(m in x for m in TRANSIENT_START_MARKS) for x in engine_lines)
    # it exited without writing a single line of its own - but not when the system ended it (an illegal instruction, a
    # bad memory access, the OOM killer, a missing DLL): that is a crash a second try repeats, and the retry notice
    # must not call it a GPU runtime start (#2324: an old CPU's illegal instruction was retried 3 times as "GPU
    # runtime" and the real reason never shown)
    return not engine_lines and rc != 1 and not engine_crashed(rc)


def echo_requests(log_path: str, offset: int) -> None:
    """STRATA_REQUEST_LINES=1: one stdout line per finished request, from the engine's own summary in its log.

    The engine's stderr goes to the log file (the start narrator reads it), so a supervisor that only sees this
    process's output - a tray, llama-swap - has no per-request numbers. This re-states the engine's line with the
    total the two times make: `request prompt P cached C output O prompt_read R ms total S ms prefill X tok/s decode Y
    tok/s` (prompt_read: the time the engine spent reading the prompt's new tokens, not a time to first token).
    """
    with open(log_path, "r", encoding="utf-8", errors="replace") as f:
        f.seek(offset)
        while True:
            line = f.readline()
            if not line:
                time.sleep(0.2)
                continue
            m = ENGINE_REQUEST.search(line)
            if m:
                read_ms, gen_ms = float(m["read"]), float(m["gen_ms"])
                print("[strata] request prompt %s cached %s output %s prompt_read %.0f ms total %.0f ms prefill %s "
                      "tok/s decode %s tok/s" % (m["prompt"], m["reused"], m["gen"], read_ms, read_ms + gen_ms, m["pp"],
                                                 m["tg"]), flush=True)


OPENS_BROWSER = False        # set in main() when the server was started with --open: only then may a message say a browser opens
# the engine's start-up line when the card is nearly full (generate.cpp): "226 MiB of VRAM free with everything loaded - LOW: requests may stall; add --vram-reserve-mib 414 ..."
LOW_VRAM_LINE = re.compile(r"(?P<free>\d+) MiB of VRAM free with everything loaded - LOW: requests may stall; add --vram-reserve-mib (?P<want>\d+)")


def narrate_start(log_path: str, offset: int, args: list, done: threading.Event, heartbeat=20.0) -> None:
    """While the engine starts, say in the server window what it is doing, from its log: the start reads tens of GB
    into RAM and locks part of it for the GPU, and on many PCs everything is slow or frozen for a minute or more -
    people closed the window thinking it had hung.  The warning comes at that step, not after it."""
    gb = 0.0
    if "--native" in args:                              # about the size of the experts it will read
        try:
            gb = os.path.getsize(args[args.index("--native") + 1]) / 1e9
        except (OSError, IndexError):
            pass
    size = f"about {gb:.0f} GB" if gb >= 1 else "tens of GB"
    loading = experts_loading_words(args, size)
    t0 = last = time.time()
    said = set()

    def say(key, text):
        nonlocal last
        if key not in said:
            said.add(key)
            last = time.time()
            print(text, flush=True)

    say("weights", "[strata] starting the engine: reading the model's weights ...")
    pos = offset
    while not done.wait(0.5):
        try:
            with open(log_path, "rb") as f:
                f.seek(pos)
                chunk = f.read()
        except OSError:
            chunk = b""
        if chunk.count(b"\n"):
            cut = chunk.rfind(b"\n") + 1
            pos += cut
            for line in chunk[:cut].decode("utf-8", "replace").splitlines():
                if "PLE on" in line or "expert arena:" in line or "experts via mmap" in line:   # #505: mapped
                    say("arena", f"[strata] {loading}\n"
                                 "         YOUR PC CAN BE SLOW OR STOP RESPONDING FOR 1-3 MINUTES NOW - this is normal.\n"
                                 "         Please wait and don't close this window"
                                 + ("; the browser opens when it is ready." if OPENS_BROWSER else "; the server says when it is ready."))
                elif " loaded " in line and "GiB at" in line:
                    say("loaded", "[strata] experts loaded: " + line.split(" loaded ", 1)[1].strip() +
                        f" ({time.time() - t0:.0f} s so far)")
                elif "expert cache " in line and " slots, " in line and "auto" not in line:
                    n = line.split("expert cache ", 1)[1].split(";")[0].replace(" slots,", " experts,").strip()
                    say("cache", f"[strata] filling the GPU's expert cache ({n}) ...")
                elif "session is up" in line:
                    say("up", "[strata] almost ready ...")
                elif "of VRAM free with everything loaded - LOW" in line:
                    # #10201: the engine says this only in its own log, which a person has to dig out; the reporter ran for hours
                    # at 226 MiB free and found the line when asked.  Said here, once, in the window people read.
                    m = LOW_VRAM_LINE.search(line)
                    if m:
                        say("low_vram", f"[strata] WARNING: only {m['free']} MiB of video memory are free with the model loaded. The engine says "
                                        "requests may stall at this level (Windows moves GPU memory to system RAM when a card is this full). "
                                        f"Leave room: add --vram-reserve-mib {m['want']} to this model's options, or lower the context.")
        if time.time() - last > heartbeat:
            last = time.time()
            print(f"[strata] still starting ({time.time() - t0:.0f} s) - please wait ...", flush=True)


class ConvCacheLog:
    """#596: the engine's conversation cache as its log tells it (the engine writes "strata serve: conversation
    cache: parked N tokens ...; parked=P bytes=B evictions=E" and "restored N tokens ...; parked=P bytes=B" to stderr,
    which is the log): read on from where it was last read, from the start of the engine's current run."""
    # #879: these two completed recovery messages follow ConversationCache::clear(), which removes every parked
    # entry and its retained K/V.  Keep history counters: the clear is not a cache park or restore event.
    CLEARED = re.compile(
        r"strata serve: after non-finite logits \(#879\): (?:the restored session replaces the live one; dropped \d+ parked "
        r"conversations?|dropped the live session, \d+ checkpoints?, \d+ parked conversations? and \d+ idle slots? "
        r"\(\d+ running slots? not kept after their reply\); reading this prompt from token 0)$")
    EVENT = re.compile(r"conversation cache: (parked|skipped|restored) (\d+) tokens.*?parked=(\d+) bytes=(\d+)"
                       r"(?: evictions=(\d+))?")
    DROPPED = re.compile(r"conversation cache: dropped \d+ superseded .*?parked=(\d+)")
    SSD_PREFIX = r"strata serve: conversation cache: "
    SSD_ON = re.compile(SSD_PREFIX + r"SSD tier in .+, up to (\d+) MiB"
                        r"(?:, \d+ folders? of (?:other models or )?ended engines removed)?"
                        r"(?:, kept across restarts: (\d+) conversations? adopted from the last run, (\d+) MiB)?")
    SSD_IO = re.compile(SSD_PREFIX +
                        r"(?:(spilled) \d+ tokens to the SSD tier \([^)]*\) in \d+\.\d ms"
                        r"|read \d+ tokens back from the SSD tier in \d+\.\d ms \(this prompt starts with \d+ of them\))"
                        r"; on SSD (\d+), (\d+) MiB")
    # #6081: a park the cache refused, by reason (the engine's "skip parking (...)" / "allocation failed" lines; a
    # "skipped N tokens" line is put()'s refusal).  The first match names the reason; any other text is the size
    # estimate's own error ("estimate").
    SKIP = re.compile(r"conversation cache: (?:skip parking \((.*)\)|allocation failed; skip parking)")
    REASONS = (("gave no memory back", "ram_no_progress"), ("physical RAM admission", "ram_floor"),
               ("RAM floor after capture", "ram_after_capture"), ("exceeds available budget", "budget"),
               ("below the", "short"), ("stage CUDA", "estimate"))
    READ_MAX = 1 << 20                                  # at most the last MiB of new lines per read
    # 0.2.25: strata-inkling's own words (ink_serve.h): a conversation parked in host RAM (--slot-cache-mib) and put back, one dropped when the budget is full, and the disk layer
    # (--conversation-cache-dir): on at start, a conversation written to a file, one read back (also after a restart).
    INK_PARK = re.compile(r"\[ink-serve\] slot \d+: conversation of (\d+) tokens parked in host RAM \(([\d.]+) MiB; (\d+) parked, ([\d.]+) of ([\d.]+) MiB\)")
    INK_BACK = re.compile(r"\[ink-serve\] slot \d+: parked conversation of (\d+) tokens put back \((\d+) parked, ([\d.]+) MiB\)")
    INK_DROP = re.compile(r"\[ink-serve\] parked conversation of (\d+) tokens dropped")
    INK_NOFIT = re.compile(r"\[ink-serve\] a conversation of \d+ tokens \([\d.]+ MiB\) does not fit the [\d.]+ MiB slot cache")
    INK_DISK_ON = re.compile(r"\[ink-serve\] conversation cache on: .*?, (\d+) conversation file\(s\), ([\d.]+) of ([\d.]+) MiB")
    INK_DISK_WRITE = re.compile(r"\[ink-serve\] slot \d+: conversation of (\d+) tokens written to the conversation cache \([\d.]+ MiB, [\d.]+ s; (\d+) file\(s\), ([\d.]+) of ([\d.]+) MiB\)")
    INK_DISK_READ = re.compile(r"\[ink-serve\] slot \d+: conversation of (\d+) tokens read from the conversation cache")
    # NemoChonk logs the same host-RAM cache events under [ncx] and [metal] (#10571, #11803).
    NCX_ON = re.compile(r"\[(?:ncx|metal)\] serve: host-RAM conversation cache ON \((\d+) MiB, (\d+) slots")
    NCX_PARK = re.compile(r"\[(?:ncx|metal)\] conv-cache: parked (\d+) tokens .*?slots=(\d+)/(\d+)\s+used=([\d.]+)/(\d+)\s+MiB(?:\s+evictions=(\d+))?")
    NCX_RESTORE = re.compile(r"\[(?:ncx|metal)\] conv-cache: restored (\d+) tokens")

    def __init__(self):
        self.key, self.pos = None, 0
        self.lock = threading.Lock()                    # polls come from several request / monitor threads at once
        self.reset()

    def reset(self):
        self.after_write = False                        # the line before was a conversation file write: the RAM-park line that follows is the same park
        self.state = {"parked": 0, "bytes": 0, "evictions": 0, "parks": 0, "restores": 0, "last_event": None,
                      "last_tokens": None, "last_at": None, "refused": {}, "refused_total": 0, "last_refused": None,
                      "disk_on": False, "disk_files": 0, "disk_mib": 0.0, "disk_cap_mib": 0.0, "disk_writes": 0, "disk_reads": 0}
        self._log_budget_mib = None
        self._log_slots = None

    def poll(self, path, start) -> dict:
        """The state after the log's new lines; `start` is where the engine's current run began in it.  One poll at a
        time: a second one moved `pos` between the size check and the seek and raised ValueError (negative seek)."""
        with self.lock:
            st = self._poll(path, start)
            st["refused"] = dict(st["refused"])         # a copy: the caller's view does not move with later polls
            if self._log_budget_mib is not None:
                st["_log_budget_mib"] = self._log_budget_mib
            if self._log_slots is not None:
                st["_log_slots"] = self._log_slots
            return st

    def _refused(self, reason: str) -> None:
        st = self.state
        st["refused"][reason] = st["refused"].get(reason, 0) + 1
        st["refused_total"] += 1
        st["last_refused"] = reason

    def _ink_line(self, line: str, now: float) -> None:
        """One line of strata-inkling's serve loop (see INK_*): the same card, the same counters."""
        st = self.state
        m = self.INK_PARK.search(line)
        if m:
            st["parked"], st["bytes"] = int(m.group(3)), int(float(m.group(4)) * 1048576)
            if not self.after_write:                     # with the disk layer on, the write line already counted this park
                st["parks"] += 1
            self.after_write = False
            st["last_event"], st["last_tokens"], st["last_at"] = "parked", int(m.group(1)), now
            return
        m = self.INK_BACK.search(line)
        if m:
            st["parked"], st["bytes"] = int(m.group(2)), int(float(m.group(3)) * 1048576)
            st["restores"] += 1
            st["last_event"], st["last_tokens"], st["last_at"] = "restored", int(m.group(1)), now
            return
        if self.INK_DROP.search(line):
            st["evictions"] += 1
            return
        if self.INK_NOFIT.search(line):
            self._refused("budget")
            return
        m = self.INK_DISK_ON.search(line)
        if m:
            st["disk_on"], st["disk_files"], st["disk_mib"], st["disk_cap_mib"] = True, int(m.group(1)), float(m.group(2)), float(m.group(3))
            return
        m = self.INK_DISK_WRITE.search(line)
        if m:
            st["disk_on"], st["disk_files"], st["disk_mib"], st["disk_cap_mib"] = True, int(m.group(2)), float(m.group(3)), float(m.group(4))
            st["disk_writes"] += 1
            st["parks"] += 1
            self.after_write = True
            st["last_event"], st["last_tokens"], st["last_at"] = "parked", int(m.group(1)), now
            return
        m = self.INK_DISK_READ.search(line)
        if m:
            st["disk_reads"] += 1
            st["restores"] += 1
            st["last_event"], st["last_tokens"], st["last_at"] = "restored from disk", int(m.group(1)), now

    def _ncx_line(self, line: str, now: float) -> None:
        """One line of strata-nemochonk's serve loop (#10571): host-RAM conversation cache."""
        st = self.state
        m = self.NCX_ON.search(line)
        if m:
            self._log_budget_mib, self._log_slots = int(m.group(1)), int(m.group(2))
            return
        m = self.NCX_PARK.search(line)
        if m:
            st["parked"] = int(m.group(2))
            st["bytes"] = int(round(float(m.group(4)) * 1048576))
            if m.group(6) is not None:
                st["evictions"] = int(m.group(6))
            st["parks"] += 1
            st["last_event"], st["last_tokens"], st["last_at"] = "parked", int(m.group(1)), now
            if self._log_budget_mib is None:
                self._log_budget_mib = int(m.group(5))
            if self._log_slots is None:
                self._log_slots = int(m.group(3))
            return
        m = self.NCX_RESTORE.search(line)
        if m:
            st["restores"] += 1
            st["last_event"], st["last_tokens"], st["last_at"] = "restored", int(m.group(1)), now

    def _poll(self, path, start) -> dict:
        if not path or start is None:
            return dict(self.state)
        if self.key != (path, start):                   # another start of the engine: its cache starts empty
            self.key, self.pos = (path, start), start
            self.reset()
        try:
            size = os.path.getsize(path)
            if size < self.pos:                         # the log was emptied or replaced
                self.pos = 0
            if size - self.pos > self.READ_MAX:
                self.pos = size - self.READ_MAX
            with open(path, "rb") as f:
                f.seek(self.pos)
                data = f.read(size - self.pos)
        except OSError:
            return dict(self.state)
        end = data.rfind(b"\n") + 1                     # whole lines only: the rest is read next time
        self.pos += end
        now = time.time()
        for line in data[:end].decode("utf-8", "replace").splitlines():
            if "[ink-serve]" in line:
                self._ink_line(line, now)
                continue
            if "[ncx] " in line or "[metal] conv-cache:" in line or "[metal] serve: host-RAM conversation cache" in line:
                self._ncx_line(line, now)
                continue
            if "conversation cache:" not in line:
                if self.CLEARED.fullmatch(line):
                    self.state["parked"] = self.state["bytes"] = 0
                continue
            st = self.state
            m = self.SSD_ON.fullmatch(line)
            if m:
                st["disk_on"], st["disk_cap_mib"] = True, float(m.group(1))
                if m.group(2) is not None:
                    st["disk_files"], st["disk_mib"] = int(m.group(2)), float(m.group(3))
                continue
            m = self.SSD_IO.fullmatch(line)
            if m:
                st["disk_on"], st["disk_files"], st["disk_mib"] = True, int(m.group(2)), float(m.group(3))
                st["disk_writes" if m.group(1) else "disk_reads"] += 1
                continue
            m = self.EVENT.search(line)
            if m:
                st["parked"], st["bytes"] = int(m.group(3)), int(m.group(4))
                if m.group(5) is not None:
                    st["evictions"] = int(m.group(5))
                if m.group(1) != "skipped":
                    st["parks" if m.group(1) == "parked" else "restores"] += 1
                    st["last_event"], st["last_tokens"], st["last_at"] = m.group(1), int(m.group(2)), now
                else:
                    self._refused("put")
                continue
            m = self.DROPPED.search(line)
            if m:
                self.state["parked"] = int(m.group(1))
                continue
            m = self.SKIP.search(line)
            if m:
                text = m.group(1)
                if text is None:
                    self._refused("alloc")
                else:
                    self._refused(next((r for k, r in self.REASONS if k in text), "estimate" if text else "other"))
        return dict(self.state)


EOS_IDS = {248044, 248046}   # <|endoftext|>, <|im_end|>: the engine's default --eos-ids


def configure_batch_telemetry_env(env: dict, cfg: dict, override: bool | None) -> None:
    """Only an explicit setting changes the inherited opt-in engine environment."""
    choice = override if override is not None else cfg.get("batch_telemetry")
    if choice is True:
        env["STRATA_BATCH_TELEMETRY"] = "1"
    elif choice is False:
        env.pop("STRATA_BATCH_TELEMETRY", None)


def prefill_yield_limit(value: str | None) -> int:
    """The #656 give-way limit per request; zero disables prefill give-way."""
    try:
        limit = int(value) if value is not None else 2
    except ValueError:
        return 2
    return limit if limit >= 0 else 2


class StrataEngine:
    """The resident engine: `strata --serve` reads `GEN <max_new> <ids>` lines and streams `T <id>` lines, then
    `DONE ...`.  Requests are serialized by the service's FIFO, so one pipe is enough.

    Per-request sampling rides the same line as engine-side keys between max_new and the ids
    (`temperature=F top_p=F top_k=N seed=N`, the engine's own spelling).  An absent temperature keeps the
    engine's default, which is greedy; `temperature=0` means the same thing, so it is not forwarded.
    """
    silence_s = ENGINE_SILENCE_S         # #481: main() sets the config's engine_silence_s (survives restart())
    pp_floor_tok_s = PP_FLOOR_TOK_S      # #12541: main() sets the config's pp_floor_tok_s (survives restart())
    silent_note = None                   # #481: why the server ended a silent engine (death_note says it)
    gpu_busy = None                      # #1317: () -> bool, "the GPU is working" (the telemetry's reading); a GPU at work is not frozen
    last_err = None                      # #997: an ERR that was its last stdout line (death_note says it)
    batch = 0                            # --batch: the engine's batch slots (0: one request at a time)
    _ctl_mode = _RequestOwned()          # the request that has the control lines: solo / batch (see _RequestOwned)
    _ctl_result = _RequestOwned()
    _yielded = _RequestOwned()
    _last_done = _RequestOwned()
    _ctl_erred = _RequestOwned(False)
    _ctl_held = _RequestOwned(False)     # this thread already holds the control lines (Service.vram takes them itself)
    CONTROL_WAIT_S = 300.0               # how long vram() / session_file() wait for the control lines of a batch engine
    DRAIN_TIMEOUT_S = 300.0              # how long an interrupted request waits, with no line from its engine, for DONE / BADM
    QUARANTINE_S = 600.0                 # ... and how long a slot or the control lines stay held after that with no line

    # `last`: the figures of the engine's last DONE line.  With batch slots several requests run at once, each on its
    # own thread, so each one reads its own request's figures (Service.run records them); one at a time, the one dict.
    @property
    def batch_eos_ids(self):
        return getattr(self, "_model_eos_ids", EOS_IDS)

    @property
    def last(self):
        if self.batch:
            tl = self.__dict__.setdefault("_tl", threading.local())
            if not hasattr(tl, "last"):
                tl.last = {}
            return tl.last
        return self.__dict__.get("_last", {})

    @last.setter
    def last(self, value):
        self.__dict__["_last"] = value
        if self.batch:
            tl = self.__dict__.setdefault("_tl", threading.local())
            tl.last = value

    def __init__(self, exe: str, args: list[str], cwd: str | None = None, log: str | None = None,
                 env: dict | None = None, lazy: bool = False, cpus: list[int] | None = None, _attempt: int = 0,
                 retry_args: list[str] | None = None, retry_vram_args: list[str] | None = None,
                 inkling: bool = False, muse: bool = False):
        # #6984: the start retries below re-enter this __init__ with ten positional values, and restart() re-enters it
        # from self.spawn: this engine keeps the shape hint it was built with instead of losing it on the way.
        inkling = bool(inkling) or getattr(self, "_shape_inkling", False)
        muse = bool(muse) or getattr(self, "_shape_muse", False)
        # retry_args: the arguments to start again with, once, when this start ends before the engine is ready (an Auto start that picked DFlash2: mtp_retry_args)
        # retry_vram_args: the same start with no drafter (nodraft_retry_args), used instead when the engine ended because a card ran out of memory: swapping DFlash2 for
        # the MTP takes MORE memory from a card that is already short, so that direction is never taken then
        self.spawn = (exe, list(args), cwd, log, env, False, cpus)   # to start it again after it died (issue #27)
        # the all-cards split engine (sFNX, strata-split-N[-arch]): its GEN parser accepts fewer keys than Strata's engine (tests/split/test_split_gen_keys.py pins them)
        self.split_engine = os.path.basename(str(exe)).startswith("strata-split")
        self.hy4_engine = hy4_kind.is_hy4_exe(exe)     # the Hy4-Flash engine (serve/hy4_kind.py): one request at a time, no logprobs, no logit bias
        self.inkling_engine = inkling or inkling_kind.is_inkling_exe(exe)   # #6984: the config's arch (the model) says it too, not the exe name alone
        self._shape_inkling = inkling   # restart() and the retries below build again from this instance
        self.ling32_engine = ling32_kind.is_ling32_exe(exe)      # Ling-3.2-Air (serve/ling32_kind.py): one request at a time, a memory tier, no logprobs, no logit bias, no penalties
        self.nemochonk_engine = nemochonk_kind.is_nemochonk_exe(exe)   # NemoChonk-Nano-95B-A7B (serve/nemochonk_kind.py): a memory tier, no logprobs, no logit bias, no penalties; min_p is taken
        self.muse_engine = muse or muse_kind.is_muse_exe(exe)   # Muse Glimmer 30B (serve/muse_kind.py): the arch or program name says it
        self.dsv41_engine = dsv41_kind.is_dsv41_exe(exe)        # DeepSeek-V4.1-Flash-1214 (serve/dsv41_kind.py): direct GGUF + Engram + DSpark-3 + Vision
        self.dsv41_multi = 0                                     # READY ... multi=N: the engine's concurrent conversations (GEN needs rid=<id>)
        self._shape_muse = muse                               # restart() and the retries below build again from this instance
        self.stat = {}                   # the last request's STAT line (Ling / NemoChonk: lookahead hit rate, bytes per token, tok/s), see ling32_kind.parse_stat
        self.session_save_reclaim = '--session-save-reclaim' in args
        paths = {k: v for k, v in zip(args, args[1:]) if k in ("--native", "--pack") or ((self.ling32_engine or self.nemochonk_engine or self.muse_engine or self.dsv41_engine) and k == "--model")}
        self.model_path = paths.get("--native") or paths.get("--model") or paths.get("--pack", "pack/full")
        self.log_path = log
        self.proc, self.pump, self.log = None, None, None
        self.ended, self.unloaded = True, True
        ctx_flag = "--max-context" if "--max-context" in args else "--max-ctx" if "--max-ctx" in args else "--context"
        self.max_context = int(args[args.index(ctx_flag) + 1]) if ctx_flag in args else 4096
        self.tail_role_token = inkling_dialect.tail_role_token_of(args)   # the engine's --tail-role-token (-1: none): where its prompt checkpoint sits (_slot_prefix)
        self.can_stop = False           # the engine honours a STOP line mid-request (READY <ctx> stop)
        self.can_hold = False            # the engine takes GEN hold=N:ID (READY <ctx> ... hold)
        self.can_hold_batch = False      # ... and its --batch slots end at the hold too, BDONE hold (READY ... holdb)
        self.last = {}
        self.info = {}                   # INFO key=value facts (engine 0.1.8+): kv, expert slots, ... (Monitor tab)
        self.terminal_stages: list[dict] = []  # final layer ranges from this engine start's bounded stderr log
        self.terminal_batch_sample: dict | None = None
        self.terminal_stage_sample: dict | None = None
        self.prefill_tok_s_mean = None
        self.progress = None             # (read, total) prompt tokens while a prompt is read, from PP lines
        self.progress_ms = 0             # PP's own milliseconds since the prompt started (its third field)
        self.reused = 0                  # RESUME: prompt tokens not read again (a client takes them out of the work)
        self.silent_note = None
        self.last_err = None
        self._last_exit_code = None
        if "_slot_waiters" not in self.__dict__:   # like slot_cv, first admissions survive an engine restart
            self._slot_waiters = {}
        try:                            # a ready-made engine's BUILD.json says its version
            self.info["version"] = json.loads((Path(exe).parent / "BUILD.json").read_text()).get("version")
        except (OSError, ValueError):
            self.info["version"] = None
        if lazy:
            return
        self.unloaded = False            # `ended` stays True until READY (below): not alive while starting (#344)
        self.log = appendlog.open_append(log) if log else subprocess.DEVNULL      # #5175: the engine writes through this handle
        loading = threading.Event()                     # set once READY: the narrator below stops
        log_start = os.path.getsize(log) if log else 0  # where this start's lines begin (start_failure_hint)
        self.log_start = log_start                      # #596: the Monitor's conversation cache reads from here
        if log:
            threading.Thread(target=narrate_start, args=(log, os.path.getsize(log), args, loading),
                             daemon=True).start()
            # once per log: the follower keeps reading the same (appended) log across restarts and reloads
            if os.environ.get("STRATA_REQUEST_LINES") and os.path.abspath(log) not in _echoing:
                _echoing.add(os.path.abspath(log))
                threading.Thread(target=echo_requests, args=(log, os.path.getsize(log)), daemon=True).start()
        if log:                                          # #779: when an engine started (a crash report has the time)
            try:
                self.log.write(f"[strata] {time.strftime('%Y-%m-%d %H:%M:%S')} engine started: {exe} --serve "
                               f"{' '.join(args)}\n")
                self.log.flush()
            except OSError:
                pass
        self.max_context = 0                             # before the new process is visible: never its predecessor's
        pin = {}
        if cpus and hasattr(os, "sched_setaffinity"):    # replicas: this engine's own physical cores (serve/replicas.py)
            pin["preexec_fn"] = lambda: os.sched_setaffinity(0, cpus)
        nice = engine_nice(env)                          # Linux with built-in Radeon graphics: the desktop keeps its share of the CPU
        if nice:
            say_nice = pin.get("preexec_fn")
            pin["preexec_fn"] = lambda: (say_nice() if say_nice else None, os.nice(nice))[0]
            print(f"[strata] engine priority: nice +{nice} (this PC has built-in Radeon graphics that usually draw the desktop; "
                  "STRATA_ENGINE_NICE=0 turns it off)", flush=True)
        end_leftover_engines(exe)                        # one an earlier run lost still holds the GPU and the memory
        oomd_pacer.make_room(args)                       # Linux desktop: the file cache an earlier start left is dropped first, so the engine's RAM is free (serve/oomd_pacer.py)
        spawned_at = time.monotonic()
        try:
            self.proc = popen("the Strata engine", [exe, "--serve", *args], cwd=cwd, stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, stderr=self.log, text=True, encoding="utf-8", errors="replace",
                              bufsize=1, env=env, **pin)    # (#5044: a byte that is not UTF-8 killed the reader thread)
        except OSError:                                  # nothing started: the narrator stops, the log handle goes back
            loading.set()
            if log:
                self.log.close()
            raise
        proc = self.proc                                 # THIS start's process: a close() from another thread may set self.proc to None meanwhile (#4792)
        oomd_pacer.start(proc, loading, args=args)                # Linux desktop: keeps systemd-oomd from ending the load (serve/oomd_pacer.py); not on other systems
        # the READY read has a timeout (#1317): the lines come from a thread, up to READY, so the rest of the stream
        # stays for _pump (one reader at a time)
        ready_q: queue.Queue = queue.Queue()
        threading.Thread(target=self._ready_pump, args=(self.proc, ready_q), daemon=True).start()
        ready_window = ENGINE_READY_S                    # (read once: a config's engine_ready_s is applied before this start)
        ready_deadline = None if ready_window is None else ReadyDeadline(ready_window, self._ready_signs)
        timed_out = False
        ready_err: list[str] = []
        adapter_error = None
        while True:
            left = None if ready_deadline is None else ready_deadline.left()
            if left is not None and left <= 0:
                timed_out = True
                break
            try:
                line = ready_q.get(timeout=left if left is None or ready_window is None else min(left, READY_POLL_S))
            except queue.Empty:
                continue
            if line is None:
                break
            if self.nemochonk_engine and line.startswith("ERR head_lora "):
                adapter_error = line[len("ERR head_lora "):].strip()
            if line.startswith("INFO "):
                self._update_info(line)
            elif line.startswith("ERR") or line.startswith(FATAL_PREFIXES):
                # Capture fatal/init ERR stdout lines before READY into the per-model log and last_err so
                # startup failures are never masked behind a benign stderr tail + exit code 1.
                clean_line = line.rstrip()
                ready_err.append(clean_line)
                self.last_err = (clean_line[4:].strip() if clean_line.startswith("ERR") else clean_line)
                if self.log not in (None, subprocess.DEVNULL):
                    try:
                        self.log.write(f"[strata] {time.strftime('%Y-%m-%d %H:%M:%S')} native {clean_line}\n")
                        self.log.flush()
                    except (OSError, ValueError):
                        pass
            if line.startswith("READY"):
                f = line.split()
                self.max_context = int(f[1])
                self.can_stop = "stop" in f[2:]
                self.can_hold = "hold" in f[2:]
                self.head_loras = head_lora.capacity(f[2:])
                if self.head_loras is None and getattr(self, "nemochonk_engine", False):
                    self.head_loras = 0  # older ncx must reject an explicit selection
                self.can_hold_batch = "holdb" in f[2:]
                for tok in f[2:]:
                    if tok.startswith("multi="):
                        try:
                            n = int(tok[6:])
                        except ValueError:
                            n = 0
                        if (self.dsv41_engine or self.nemochonk_engine) and n > 1:
                            self.dsv41_multi = n
                break
        loading.set()
        if self.max_context <= 0:
            if timed_out:                               # still loading, or hung: end it, so the turn is not held for good
                try:
                    proc.kill()
                except OSError:
                    pass
            try:                                        # its pipes and our handle on its log (the log stays)
                proc.wait(timeout=5)
                if proc.returncode is not None:
                    self._last_exit_code = proc.returncode
                proc.stdin.close()
                proc.stdout.close()
                if log:
                    self.log.close()
            except (OSError, subprocess.TimeoutExpired):
                pass
            if adapter_error and proc.returncode in (1, 2):
                raise EngineDied(f"ncx: output LoRA configuration: {adapter_error}")
            if not timed_out and _attempt < START_RETRIES and \
                    transient_start_failure(log, log_start, time.monotonic() - spawned_at, proc.returncode):
                wait_s = 2.0 * (2 ** _attempt)              # 2, 4, 8 s: the previous process's GPU queues go away
                exit_words = engine_exit_words(proc.returncode)
                if start_log_marks(log, log_start):         # the runtime said so itself (hsa_exception ...)
                    print(f"[strata] the engine stopped while the GPU runtime was starting (most often right after "
                          f"another engine exited, whose GPU queues were still being released"
                          f"{'; ' + exit_words if exit_words else ''}): starting it again in {wait_s:.0f} s "
                          f"(try {_attempt + 2} of {START_RETRIES + 1})", flush=True)
                else:                                       # an exit with nothing in the log: say only what is known
                    print(f"[strata] the engine exited before it wrote anything to its log"
                          f"{' (' + exit_words + ')' if exit_words else ''}; it may be a GPU runtime that was not "
                          f"ready yet: starting it again in {wait_s:.0f} s (try {_attempt + 2} of {START_RETRIES + 1})",
                          flush=True)
                time.sleep(wait_s)
                StrataEngine.__init__(self, exe, args, cwd, log, env, lazy, cpus, _attempt + 1, retry_args, retry_vram_args)
                return
            start_log = "" if timed_out else start_log_text(log, log_start)
            # Q4-13 (#11614): older Linux libze1 loaders (e.g. 1.20.6 on Debian 13) fail under the Level Zero v2 adapter
            # with error 44 before READY; retry once with both v2 env vars set to 0 when the user did not set either.
            if not timed_out and re.search(r"level_zero.*error:\s*44\b", start_log, re.I):
                base_env = dict(os.environ if env is None else env)
                if base_env.get("SYCL_UR_USE_LEVEL_ZERO_V2") is None and base_env.get("UR_LOADER_USE_LEVEL_ZERO_V2") is None:
                    retry_env = {**base_env, "SYCL_UR_USE_LEVEL_ZERO_V2": "0", "UR_LOADER_USE_LEVEL_ZERO_V2": "0"}
                    print("[strata] Intel Level Zero v2 adapter failed with error 44 (older libze1 loader); "
                          "retrying once with SYCL_UR_USE_LEVEL_ZERO_V2=0 and UR_LOADER_USE_LEVEL_ZERO_V2=0", flush=True)
                    try:
                        with open(log, "a", encoding="utf-8") as handle:
                            handle.write(f"[strata] {time.strftime('%Y-%m-%d %H:%M:%S')} level_zero error 44; "
                                         "retrying once with SYCL_UR_USE_LEVEL_ZERO_V2=0 UR_LOADER_USE_LEVEL_ZERO_V2=0\n")
                    except (OSError, TypeError):
                        pass
                    StrataEngine.__init__(self, exe, args, cwd, log, retry_env, lazy, cpus, 0, retry_args, retry_vram_args)
                    return
            short_reason = None if timed_out else vram_fit.engine_stop_reason(start_log.splitlines())
            if short_reason and retry_vram_args and retry_vram_args != list(args):
                # a card ran out of memory (the engine's own reason is in its log): one more start with no drafter, in one quiet line
                print(f"[strata] {drafting.line('off', drafting.SHORT_OF_VRAM)}: starting again without a drafter ({short_reason})", flush=True)
                try:
                    with open(log, "a", encoding="utf-8") as handle:
                        handle.write(f"[strata] {time.strftime('%Y-%m-%d %H:%M:%S')} the engine ended before it was ready because a card was short of memory "
                                     f"(exit code {proc.returncode}); starting it again without a drafter\n")
                except (OSError, TypeError):
                    pass
                drafting.remember_note(drafting.SHORT_OF_VRAM)
                StrataEngine.__init__(self, exe, retry_vram_args, cwd, log, env, lazy, cpus, 0, None, None)
                return
            if not timed_out and not short_reason and retry_args and retry_args != list(args):
                # Auto picked DFlash2 and the engine ended before it was ready (an engine that does not take one of its flags, a drafter file it cannot read...):
                # one more start with the MTP, said in one quiet line. The person named DFlash2 themselves: no retry, the start fails with its reason below.
                print(f"[strata] {drafting.line('mtp', drafting.DIDNT_START)}: starting again with the MTP", flush=True)
                try:
                    with open(log, "a", encoding="utf-8") as handle:
                        handle.write(f"[strata] {time.strftime('%Y-%m-%d %H:%M:%S')} the engine ended before it was ready with the DFlash2 drafter "
                                     f"(exit code {proc.returncode}); starting it again with the MTP\n")
                except (OSError, TypeError):
                    pass
                drafting.remember_note(drafting.DIDNT_START)
                StrataEngine.__init__(self, exe, retry_args, cwd, log, env, lazy, cpus, 0, None, None)
                return
            why = (f"the engine did not report READY within {ready_window:.0f} s" if timed_out else
                   "the engine exited before it was ready")
            if timed_out:                               # #7060: the wait counts from the last sign of life (a new line in the log, a read from disk)
                if ready_deadline.moved:
                    why += f" of its last sign of life (it ran {ready_deadline.elapsed():.0f} s in all)"
                why += ("; \"engine_ready_s\" in the run config (seconds, 0 = no limit) or STRATA_ENGINE_READY_S sets how long a "
                        "start may stay without a sign of life")
            # EngineDied, not bare RuntimeError: a request waiting on this load must end with a 503
            # through the request path's handler - a RuntimeError there left the turn with no answer (#1527)
            note = "" if timed_out else start_exit_note(proc.returncode, exe)
            tail = start_log_tail(log, log_start)
            lines = [x for x in tail.split("\n")[2:] if x.strip()]
            if tail and lines and all(x.strip().startswith("[strata]") for x in lines) and not ready_err:
                tail += "\n  (those are the launcher's own lines: the engine itself wrote nothing)"
            err_suffix = ""
            if ready_err and ready_err[-1] not in tail:
                err_suffix = f"\n  engine error: {ready_err[-1]}"
            raise EngineDied(why + (f" (see {log})" if log else "") + note + err_suffix +
                             start_failure_hint(log, log_start) + tail)
        self.known_ctx = self.max_context   # survives a failed restart: requests keep their limit and restart it
        # (from PR #41, midhatn) a locally built engine can sit next to another release's BUILD.json: engines that
        # report their own version (INFO engine=, 0.1.8+) win, the manifest stays the fallback for older ones
        if self.info.get("engine"):
            self.info["version"] = str(self.info["engine"])
        self.terminal_stages = read_engine_stage_log(log, log_start) if log else []
        self.info.pop("commit_warning", None)           # this start only: a restart that no longer warns clears it
        try:                                            # #1607: the engine's Windows commit-limit warning, for the Monitor and the app
            warned = commit_limit.commit_warning(start_log_text(log, log_start)) if log else None
            if warned:
                self.info["commit_warning"] = warned
        except Exception:                               # noqa: BLE001 - a note must never stop a start
            pass
        try:                                            # which drafter runs, and in plain words why not the one that was asked for
            if self.inkling_engine:
                ink_log = start_log_text(log, log_start)
                self.info.update(inkling_kind.drafting_info(args, self.info, ink_log))
                left_out = inkling_kind.veto_line(ink_log)
                if left_out:                            # the engine kept DFlash 2 out to keep the model on the card: say it where the person reads the start (Terminal, app log)
                    print(f"[strata] {left_out}", flush=True)
            else:
                self.info.update(drafting.engine_info(args, start_log_text(log, log_start), drafting.take_note()))
        except Exception:                               # noqa: BLE001 - a note must never stop a start
            pass
        self.ended = False                              # READY: alive from here (restart() set it True, #344)
        self.closing = False                            # #6055: close() is ending this engine (set before its STOP)
        # the engine's stdout on a thread, so a request can wait with a timeout (heartbeats, cancel checks)
        self.gen = self.__dict__.get("gen", 0) + 1      # which engine process this is (a request notes its own); first, so
        #                                                 a request that sees the new number sees the new queues (#4451)
        self.lines: queue.Queue = queue.Queue()
        # --batch: concurrent requests in the engine's batch slots (see generate_batched).  The engine says how many
        # it runs (INFO batch_slots=N: it may have fewer than asked, or none, when they do not fit)
        asked = next((int(args[args.index(k) + 1]) for k in ("--batch", "--slots", "--parallel") if k in args), 0)
        raw_batch = int(self.info.get("batch_slots") or 0)
        # #10851: strata-glimmer reports batch_slots=1 even under --parallel 1; normalize single-slot Glimmer
        # to non-batch (GEN/self.fifo) while preserving Inkling's intentional batch_slots=1 solo-slot behavior.
        if raw_batch <= 1 and self._is_glimmer_engine():
            self.batch = 0
        else:
            self.batch = raw_batch
        if self.dsv41_multi > 1:
            self.batch = self.dsv41_multi
        if asked and self.batch != asked and not (asked == 1 and self.batch == 0 and self._is_glimmer_engine()):
            print(f"[strata] parallel requests: {asked} asked, the engine runs {self.batch or 'one at a time'} "
                  "(its log says why)", flush=True)
        _bg = args[args.index("--batch-groups") + 1] if "--batch-groups" in args else "default"
        # no `--batch-groups` (the default on a layer split) or `auto`: the engine picks the groups and says so
        # (INFO batch_groups=G); a number is the group count asked for (1 = off)
        groups = int(self.info.get("batch_groups") or 1) if _bg in ("auto", "default") else int(_bg)
        groups = groups if self.batch and groups > 0 and self.batch % groups == 0 else 1
        gs = self.batch // groups if self.batch else 0
        # slots in the order that spreads requests over the pipeline's groups first: 0, gs, 2gs, .., 1, gs+1, ..
        self.slot_order = [g * gs + t for t in range(gs) for g in range(groups)]
        self.slot_group = [b // gs if gs else 0 for b in range(self.batch)]   # each slot's pipeline group
        self.slot_groups = groups
        # pipelined groups (the engine says how many it runs: INFO batch_groups; older engines: the args).  A pipelined
        # group's window spans its slots up to its last busy one, and the engine keeps no pipelined slot as a
        # conversation cache - see pick_slot.  Not an engine that reads a conversation's next turn in its slot (INFO
        # slot_read=1): its windows leave an idle slot alone, so every slot keeps its conversation as elsewhere.
        groups_run = int(self.info.get("batch_groups") or groups)
        self.slot_gs = gs if groups > 1 and groups_run > 1 and not self.info.get("slot_read") else 0
        self.slot_q = [queue.Queue() for _ in range(self.batch)]
        self.slot_busy = [False] * self.batch
        # #1603: who owns a busy flag.  slot_claims: slots a request of this server picked or reserved and has not
        # given back; slot_releasing: slots handed to the background BDONE wait.  A busy slot in neither has no owner
        # (its flag leaked) and would keep every later request waiting for a slot that nothing will free.
        self.slot_claims: set[int] = set()
        self.slot_releasing: set[int] = set()
        self._orphan_seen: dict[int, float] = {}
        # what each slot's sessions hold (prompt + every token a window fed), so a conversation's next turn goes to
        # the slot that has its start (the engine checks it again); when the slot was last used
        self.slot_held: list[list[int]] = [[] for _ in range(self.batch)]
        self.slot_turn = [0] * self.batch   # ncx reports the recurrent checkpoint it actually saved
        self._ncx_evicted = set()
        self._ncx_handoff = None
        # Inkling-2-Mini: the prompt of the request a slot ran last (valid while slot_held[b] is not empty).  Its engine resumes the
        # next turn at the end of that prompt (the prompt-end checkpoint), not only from the whole held stream: the reply it
        # decoded (hidden thinking, a call's own spacing) is never sent back token for token (#6733)
        self.slot_prompt: list[list[int]] = [[] for _ in range(self.batch)]
        self.slot_used = [0.0] * self.batch
        self.slot_live: list[dict | None] = [None] * self.batch   # /metrics: the request in each slot
        self._dsv41_rids: dict[int, int] = {}            # --parallel: request id (rid) -> server slot, for _pump's routing
        # #1012: the admission state belongs to the server, not to one engine process.  restart() runs this again
        # while requests still wait on it (they hold these very objects), so it is made once and kept: new ones
        # would leave the waiters on a lock and a condition nobody notifies, with their counts missing from the
        # new lists.
        if "slot_cv" not in self.__dict__:
            self.slot_cv = threading.Condition()
            self.waiting = 0                            # requests waiting for the control lines (ctl)
            self.admitting = 0                          # #1603: ... and those that gave the lines back to wait for a slot
            self.par_counters = {"queued": 0, "queue_wait_s": 0.0}
            self.wait_lens: list[list[int]] = []        # ... their prompt lengths (a long read gives way to short ones)
            self.arrivals = collections.deque(maxlen=64)   # monotonic times of the last requests that came for the control lines (STRATA_COALESCE_*)
            self.ctl_epoch = 0                          # how often the control lines were taken
            self._encode_pending = 0                    # prompts currently being rendered/tokenized for this engine (PR #11650)
            self._encode_pending_lock = threading.Lock()
            self.ctl = threading.Lock()                 # one admission or solo request on the control lines at a time
        self._ctl_erred = False                         # #1059: the control lines ended on an ERR
        self._yielded = None                            # (slot, tokens read): the last request on them gave way
        self.wlock = threading.Lock()                   # stdin writes from several request threads
        self.pump = threading.Thread(target=self._pump, daemon=True)
        self.pump.start()

    def _get_encode_pending(self) -> int:
        lock = getattr(self, "_encode_pending_lock", None)
        if lock is None:
            return int(getattr(self, "_encode_pending", 0))
        with lock:
            return int(getattr(self, "_encode_pending", 0))

    def _update_info(self, line):
        fields = {}
        for kv in line.split()[1:]:
            k, _, v = kv.partition("=")
            fields[k] = int(v) if v.lstrip("-").isdigit() else v
        self.info.update(fields)

    def _route_dsv41_multi(self, line, slot_q, slot_busy, rids) -> bool:
        """Route a `strata-dsv41 --parallel N` line to its request's slot queue.  Its lines carry the request id after the
        keyword (`T <rid> <id>`, `PP <rid> ...`, `DONE <rid> ...`, `ERR <rid> ...`); an untagged ERR belongs to the
        engine and goes to every running request, and STAT/NOTE are engine telemetry with no reader on the batch path."""
        f = line.split()
        if not f:
            return False
        k = f[0]
        tagged = k in ("T", "PP", "DONE") or (k == "ERR" and len(f) >= 2 and f[1].lstrip("-").isdigit())
        if tagged:
            if len(f) < 2 or not f[1].lstrip("-").isdigit():
                return True
            rid = int(f[1])
            b = rids.get(rid)
            if b is None or not (0 <= b < len(slot_q)) or not slot_busy[b]:
                self.stale_frames = getattr(self, "stale_frames", 0) + 1
                btrace("stale frame dropped", line.strip()[:60])
                return True
            slot_q[b].put(line)
            return True
        if k == "ERR":
            for b in range(len(slot_q)):
                if slot_busy[b]:
                    slot_q[b].put(line)
            return True
        if k in ("STAT", "NOTE"):
            return True
        return False

    def _pump(self):
        proc, lines = self.proc, self.lines             # this process's: a restart replaces both (#344)
        slot_q = self.slot_q
        slot_busy = self.slot_busy                      # this process's (a restart makes new ones)
        dsv41_multi = getattr(self, "dsv41_multi", 0) > 1
        dsv41_rids = getattr(self, "_dsv41_rids", {})
        log = getattr(self, "log", None)                # retain this process's log across a restart
        line = None
        last_stdout_err = None
        for line in proc.stdout:
            # stderr already reaches the log; native ERR diagnostics use the protocol pipe.
            if line.startswith("ERR"):
                err_msg = line[4:].strip() if len(line) > 3 else line.strip()
                if err_msg:
                    last_stdout_err = err_msg
                if log not in (None, subprocess.DEVNULL):
                    try:
                        log.write(f"[strata] {time.strftime('%Y-%m-%d %H:%M:%S')} native {line.rstrip()}\n")
                        log.flush()
                    except (OSError, ValueError):      # a closed/full log must not prevent EOF publication
                        pass
            # checked before batch routing: a fatal line is never a slot's own
            if line.startswith(FATAL_PREFIXES):
                # release_gpu_waits invalidates the verifier, even if the native
                # process stays alive and prints DONE afterwards.
                if self.proc is proc:
                    err_text = line[4:].strip()
                    self.last_err = err_text
                    self.silent_note = ("Unrecoverable native verification failure: " if not is_pin_gpu_kill(err_text)
                                        else "Engine exhausted pinned memory: ") + err_text
                    self.ended = True
                try:
                    proc.terminate()
                except OSError:
                    pass
                break                           # publish EOF, never the trailing DONE
            if line.startswith(("INFO expert_slots=", "INFO pcie_frac=")):
                if self.proc is proc:
                    self._update_info(line)
                continue
            if line.startswith("BSTAT"):
                sample = parse_batch_window_sample(line)
                if sample is not None and self.proc is proc:
                    self.terminal_batch_sample = {**sample, "observed_monotonic": time.monotonic()}
                continue                        # control telemetry never enters a request's token stream
            if line.startswith("PSTAT"):
                sample = parse_stage_in_flight_sample(line)
                if sample is not None and self.proc is proc:
                    self.terminal_stage_sample = {**sample, "observed_monotonic": time.monotonic()}
                continue
            if dsv41_multi and self._route_dsv41_multi(line, slot_q, slot_busy, dsv41_rids):
                continue
            if line.startswith(("BEVICT ", "BADM ")) and getattr(self, "nemochonk_engine", False):
                # A slow client may not have consumed its BDONE yet. Order evictions
                # by engine output, so releasing that slot cannot republish stale KV.
                fields = line.split()
                if len(fields) >= 2 and fields[1].isdigit():
                    b = int(fields[1])
                    with self.slot_cv:
                        if self.proc is proc and b < len(slot_q):
                            if fields[0] == "BEVICT":
                                self._ncx_evicted.add(b)
                                self.slot_held[b], self.slot_turn[b] = [], 0
                            else:
                                self._ncx_evicted.discard(b)
                if line.startswith("BEVICT "):
                    continue
            if line.startswith("RID ") and slot_q:          # the slot has a new request: what waits there is the old one's
                f = line.split()
                if len(f) >= 3 and f[2].isdigit() and int(f[2]) < len(slot_q):
                    while not slot_q[int(f[2])].empty():
                        slot_q[int(f[2])].get_nowait()
            if line.startswith(("BT ", "BDONE ")) and slot_q:   # --batch: a batch slot's own lines
                try:
                    b = int(line.split()[1])
                    if 0 <= b < len(slot_q) and not slot_busy[b]:
                        # #4451: a frame for a slot that no request has claimed belongs to a request that is over (its
                        # slot was given back too early, or never claimed): the next request on the slot must not read it
                        self.stale_frames = getattr(self, "stale_frames", 0) + 1
                        btrace("stale frame dropped", line.strip()[:60])
                        continue
                    slot_q[b].put(line)
                    continue
                except (IndexError, ValueError):
                    pass
            lines.put(line)
        if self.proc is proc:                           # a killed engine's pump must not mark its successor dead
            self.ended = True                           # its output closed: it is gone, even before the OS says so
            # On Windows, stdout EOF can arrive microseconds before GetExitCodeProcess transitions from STILL_ACTIVE
            # to the real crash status (e.g. 0xC0000005). Wait briefly so exit_code / engine-death report the real code.
            rc = self.exit_code(proc=proc, timeout=2.0)
            if line and line.startswith("ERR"):         # #997 #890: why it exited, though no request may read it
                self.last_err = line[4:].strip()        # (a failed batch window: every request reads its slot)
            elif last_stdout_err and not getattr(self, "last_err", None):
                self.last_err = last_stdout_err
            cb = getattr(self, "_on_death_cb", None)
            if callable(cb) and rc != 0 and not getattr(self, "unloaded", False) and not getattr(self, "closing", False) and not getattr(self, "starting", False):
                try:
                    cb(rc)
                except Exception:  # noqa: BLE001
                    pass
        lines.put(None)
        for q in slot_q:
            q.put(None)

    def death_note(self) -> str:
        """Why the engine most likely ended, from the end of its log: its own watchdog (issue #29), else RAM."""
        if getattr(self, "silent_note", None):          # #481: the server ended it, not the OS or the engine itself
            return self.silent_note
        tail = wide = ""
        try:
            with open(self.log_path, "rb") as f:
                f.seek(0, 2)
                f.seek(max(0, f.tell() - 262144))
                wide = f.read().decode("utf-8", "replace")
            tail = wide[-4096:]
        except (OSError, TypeError):
            pass
        # #1705: STRATA_VERIFY_TRACE dumps are ~30 KB and push the watchdog's line out of a 4 KB tail
        for line in reversed(wide.splitlines()):
            if "issue #29" in line:
                return ("The engine stopped itself because it had stopped making progress - a hang it caught. Its log "
                        "line: " + line.strip() + " - please report it at github.com/Niko1221/Strata/issues.")
        if (self.last_err or "").startswith("fatal GPU error"):    # #4350: the engine ended itself; the next request starts it again
            return ("The graphics card reported a fatal error (" + self.last_err[len("fatal GPU error:"):].strip()[:160] + "), so the engine "
                    "ended. The next request starts it again. If this repeats, please report it at github.com/Niko1221/Strata/issues "
                    "with the log.")
        rc = self.exit_code()
        if rc is not None and rc >= 0 and not engine_crashed(rc) and self.last_err:  # its own last words on stdout: they say why
            return (f"The engine exited (code {rc}) after it reported: {self.last_err} - please report it at "
                    "github.com/Niko1221/Strata/issues with the log.")
        last = next((x.strip() for x in reversed(tail.splitlines()) if x.strip().startswith(("strata", "ERR"))), "")
        if rc is not None and rc >= 0 and not engine_crashed(rc) and last:          # it ended by itself: its own last words say why (#215)
            return (f"The engine exited (code {rc}). Its last log line: {last} - if that does not explain it, please "
                    "report it at github.com/Niko1221/Strata/issues with the log.")
        card = next((x.strip() for x in reversed(tail.splitlines())
                     if re.search(r"out of memory", x, re.I) and re.search(r"cuda|hip|vram|gpu|graphics", x, re.I)), "")
        if card and rc != -9:                             # #5078: the engine aborted on a card that was full: not a RAM story, and no dmesg to read
            return ("The engine stopped because the graphics card ran out of memory (its log says: " + card[:200] + "). Close other programs "
                    "that use the graphics card and try again. If it keeps happening, keep more graphics memory free: "
                    "strata launch --set vram-reserve-mib=2048.")
        rt_note = rttime_limit_note() if rc == -9 else ""
        if rt_note:                                       # #3238: the kernel killed it, but not for RAM
            return ("The engine was ended by signal 9. " + rt_note + " If dmesg (sudo dmesg | grep -i -E 'killed "
                    "process|out of memory') shows an out-of-memory kill instead, close other programs or use a smaller "
                    "model (Q2_0 / IQ2_XS).")
        # #7245: RAM is named only where something points at it: the engine's own log (bad_alloc ...), the kernel's kill (signal 9) or, on Linux and
        # macOS, an exit nobody can read. A crash the system itself reports (an access violation, a stack overrun, an illegal instruction, a SIGSEGV) is
        # a fault in the engine, and on Windows memory never ends a process by itself (it slows down): the 0.1.69 host-copy overrun died with
        # 0xC0000005 and this text told the reporter to close programs.
        ram_in_log = re.search(r"bad_alloc|cannot allocate memory|not enough memory|out of memory", tail, re.I)
        windows = sys.platform == "win32"
        if rc != -9 and not ram_in_log and engine_crashed(rc):
            return ("The engine crashed (" + engine_exit_words(rc) + "). That is a fault in the engine itself, not a lack of memory: closing other "
                    "programs or choosing a smaller model will not help. Please report it at github.com/Niko1221/Strata/issues with the engine log"
                    + (" and the Application error entry of Windows Event Viewer (Windows Logs, Application: the faulting module and offset)."
                       if windows else "."))
        if not windows and rc == -int(signal.SIGABRT) and not ram_in_log:  # an abort without memory evidence does not explain the cause
            return ("The engine aborted (" + engine_exit_words(rc) + "). Check the engine log "
                    "for the cause. If it repeats, please report it at "
                    "github.com/Niko1221/Strata/issues with the engine log.")
        if windows and not ram_in_log:
            return ("The engine ended and Windows gave no exit status, so the cause is not known. It is not known to be a memory problem: "
                    "Windows slows down when it runs short of memory, it does not end programs. If it repeats, please report it at "
                    "github.com/Niko1221/Strata/issues with the engine log and the Application error entry of Windows Event Viewer "
                    "(Windows Logs, Application: the faulting module and offset).")
        return ("The usual cause is running out of RAM: Linux then ends the biggest program (check: sudo dmesg | "
                "grep -i -E 'killed process|out of memory'); Windows slows down instead. Close other programs or use a "
                "smaller model (Q2_0 / IQ2_XS).")

    def alive(self) -> bool:
        proc = self.proc                                 # read once: restart() / close() may set it to None meanwhile
        return proc is not None and not getattr(self, "ended", False) and proc.poll() is None

    def exit_code(self, proc=None, timeout: float = 1.0):
        """Return the engine's exit code/signal, waiting briefly when poll() is still None right as its pipes close."""
        p = self.proc if proc is None else proc
        if p is None:
            return getattr(self, "_last_exit_code", None)
        rc = p.poll() if hasattr(p, "poll") else getattr(p, "returncode", None)
        if rc is None and hasattr(p, "wait"):
            try:
                rc = p.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                rc = p.poll() if hasattr(p, "poll") else None
        if rc is not None:
            self._last_exit_code = rc
            return rc
        return getattr(self, "_last_exit_code", None)

    def _crash_tail(self, max_lines: int = 3) -> str:
        """Trailing diagnostic reason from stdout ERR or the engine's stderr log since this start."""
        if getattr(self, "last_err", None):
            return str(self.last_err).strip()[:280]
        log_path = getattr(self, "log_path", None)
        if not log_path:
            return ""
        try:
            with open(log_path, "rb") as f:
                f.seek(0, 2)
                start = max(getattr(self, "log_start", 0) or 0, f.tell() - 8192)
                f.seek(start)
                text = f.read().decode("utf-8", "replace")
        except (OSError, TypeError, ValueError):
            return ""
        raw = [x.strip() for x in text.splitlines() if x.strip()]
        if not raw:
            return ""
        non_launcher = [x for x in raw if not x.startswith("[strata]")]
        picked = (non_launcher or raw)[-max_lines:]
        return " | ".join(picked)[:280]

    def _engine_died(self, proc=None) -> EngineDied:
        """Build an actionable EngineDied error with the real reaped exit code/signal and trailing stderr crash reason."""
        try:
            rc = self.exit_code(proc=proc) if proc is not None else self.exit_code()
        except TypeError:
            rc = self.exit_code()
        status = engine_exit_words(rc) if rc is not None else "process exited; status unavailable"
        tail = self._crash_tail()
        return EngineDied(f"the engine stopped unexpectedly ({status})" + (f": {tail}" if tail else ""))

    def unload(self):
        """Release GPU/RAM between requests, retaining the spawn config for automatic reloading."""
        self.close()
        self.unloaded = True

    RESTART_RETRY_S = 15.0   # between the tries of restart(): a dying engine's VRAM may take a while to come back

    def _ready_signs(self) -> tuple[int, int]:
        """#7060: (size of the engine's log, bytes this engine process has read from disk): both only grow while a start works,
        so a start that is slow but moving is not ended by the READY deadline.  A part that cannot be read counts as 0."""
        size = read = 0
        if self.log_path:
            try:
                size = os.path.getsize(self.log_path)
            except OSError:
                pass
        try:
            import psutil
            read = psutil.Process(self.proc.pid).io_counters().read_bytes
        except Exception:  # noqa: BLE001 - psutil missing, the process gone, no permission: the log alone
            pass
        return size, read

    @staticmethod
    def _ready_pump(proc, out: queue.Queue) -> None:
        """The engine's first lines up to READY, for a read that can time out; None when its output closed first."""
        done = False
        try:
            for line in proc.stdout:
                out.put(line)
                if line.startswith("READY"):
                    done = True
                    return
        except (OSError, ValueError):                   # the pipe closed under us (the engine was killed)
            pass
        finally:
            if not done:
                out.put(None)

    def restart(self, tries: int = 3):
        """Start the engine again (the same command) after it died; the new process has its own line queue.
        close() ends and waits for the old process first (EngineStuck when it cannot be ended).  A start that still
        exits before READY - a dead engine's VRAM can take a while to come back, notably on ROCm - is retried
        (PR #637)."""
        info = dict(self.info)
        prev_rc = getattr(self, "_last_exit_code", None)
        prev_err = getattr(self, "last_err", None)
        self.starting = True                     # prepare() answers 503 "starting" meanwhile (#344)
        try:
            self.close()
            self.closing = False
            for i in range(tries):
                # #344: not alive until READY - __init__ sets max_context to 0 and blocks until the engine says
                # READY, and a request that saw alive() in that window skipped load() and failed with "context
                # (0)".  __init__ clears `ended` itself once READY (before its pump thread can set it again).
                self.ended = True
                try:
                    self.__init__(*self.spawn)
                    break
                except Exception:
                    if getattr(self, "_last_exit_code", None) is None and prev_rc is not None:
                        self._last_exit_code = prev_rc
                    if getattr(self, "last_err", None) is None and prev_err is not None:
                        self.last_err = prev_err
                    err = sys.exc_info()[1]
                    if not isinstance(err, RuntimeError):
                        raise
                    try:
                        if self.proc is not None:
                            self.proc.wait(timeout=60)
                    except (subprocess.TimeoutExpired, OSError):
                        pass
                    # Q4-47: after a GPU bus drop (e.g. Xid 79/154), CUDA reports no device until the PC restarts;
                    # do not waste 3 restart attempts waiting on a card that cannot come back without a reboot.
                    if "no cuda-capable device is detected" in str(err).lower():
                        print("[strata] CUDA reports no CUDA-capable device is detected after a GPU fault; "
                              "restart the PC to recover the graphics card (not retrying).", flush=True)
                        raise
                    if i == tries - 1:
                        raise
                    print(f"[strata] the engine did not start (try {i + 1} of {tries}); again in "
                          f"{self.RESTART_RETRY_S:g} s", flush=True)
                    time.sleep(self.RESTART_RETRY_S)
        finally:
            self.starting = False
            # a lazy first start never reached the post-READY __init__ where slot_cv is made (#1527)
            if "slot_cv" in self.__dict__:
                with self.slot_cv:               # #1012: wake the requests that waited through it: they go on with the
                    self.slot_cv.notify_all()    # new engine, or (it did not start) end with a clean EngineDied
        self.info = {**info, **self.info}

    @staticmethod
    def _apply_telemetry_kv(dst: dict, tokens: list[str], *, accumulate: bool = False) -> None:
        """N7: parse key=value telemetry tokens from DONE / BDONE into `dst`."""
        int_keys = ("chunk", "experts_streamed", "rounds", "kv_in_vram", "copies_declined", "cpu_experts")
        accum_int = ("rounds", "copies_declined", "cpu_experts")
        float_keys = ("draft_ms", "hit_rate")
        str_keys = ("drafter", "list")
        for tok in tokens:
            key, eq, value = tok.partition("=")
            if not eq or not value:
                continue
            if key in str_keys:
                dst[key] = value
            elif key in int_keys:
                try:
                    ival = int(value)
                except ValueError:
                    continue
                if accumulate and key in accum_int:
                    dst[key] = int(dst.get(key) or 0) + ival
                else:
                    dst[key] = ival
            elif key in float_keys:
                try:
                    fval = float(value)
                except ValueError:
                    continue
                if accumulate and key == "draft_ms":
                    dst[key] = float(dst.get(key) or 0.0) + fval
                else:
                    dst[key] = fval

    def _parse_done(self, line):
        f = line.split()
        # Separate leading positional fields from trailing key=value fields (N7: an engine may append
        # drafter=, list=, rounds=, draft_ms=, kv_in_vram=, copies_declined=, hit_rate=, cpu_experts=).
        pos_end = 6
        while pos_end < len(f) and "=" not in f[pos_end]:
            pos_end += 1
        pos = f[:pos_end]
        kv_tokens = f[pos_end:]
        self.last = {"generated": int(pos[1]), "prompt_tokens": int(pos[2]), "prompt_ms": float(pos[3]),
                     "decode_ms": float(pos[4]), "finish": "cancel" if pos[5] == "stopped" else pos[5]}     # (strata-nemochonk says `stopped` for a STOP)
        if len(pos) >= 9:                                   # the conversation cache's fields (engine 0.1.3+)
            self.last.update(drafts_accepted=int(pos[6]), drafts_offered=int(pos[7]), reused=int(pos[8]))
        if len(pos) >= 11:                                  # decode hit rate fields
            self.last.update(hits=int(pos[9]), lookups=int(pos[10]))
        if len(pos) >= 14:                                  # the expert tiers (engine 0.1.31+): RAM / file blobs, file MB
            self.last.update(ram_blobs=int(pos[11]), file_blobs=int(pos[12]), file_mb=float(pos[13]))
        if len(pos) >= 15:                                  # #471 (engine 0.1.36+): the prompt tokens actually read
            self.last.update(prompt_read=int(pos[14]))
        if len(pos) >= 16:                                  # #588 (engine 0.1.39+): routed experts read over PCIe
            self.last.update(offloaded=int(pos[15]))
        if getattr(self, "nemochonk_engine", False) and len(pos) >= 13:     # strata-nemochonk (nc/fastmtp): `... reused hits lookups pred_drafted pred_accepted`
            self.last.update(pred_drafted=int(pos[11]), pred_accepted=int(pos[12]))
        StrataEngine._apply_telemetry_kv(self.last, kv_tokens, accumulate=False)

    @contextlib.contextmanager
    def _exclusive_control(self):
        """#4451 (same class): on a batch engine the control lines carry one exchange at a time, and every request takes
        them (`ctl`) before it sends or reads anything there.  VRAM and SAVE / RESTORE read the same lines for their
        answer; run beside an admission they took its PP / T / BADM lines, and the admission its answer.  They take the
        lines like a request does.  One request at a time: nothing to take."""
        ctl = self.__dict__.get("ctl")
        if not self.batch or ctl is None or self._ctl_held:
            yield
            return
        if not ctl.acquire(timeout=self.CONTROL_WAIT_S):
            raise ValueError("a request is still running; try again when it has finished")
        try:
            yield
        finally:
            ctl.release()

    def vram(self, reserve_mib: int | None, timeout: float = 120.0, device: int | None = None) -> dict:
        with self._exclusive_control():
            return self._vram(reserve_mib, timeout, device)

    def _vram(self, reserve_mib: int | None, timeout: float = 120.0, device: int | None = None) -> dict:
        """#533: `VRAM <reserve_mib>` between requests (the caller holds the service's FIFO): the engine shrinks its
        expert cache until that much VRAM is free, or grows it back when more is free; None: back to the reserve it
        started with.  -> the engine's figures (expert_slots, expert_cache_mib, vram_free_mib, ...); raises ValueError
        with the engine's reason (e.g. it was not started with --vram-elastic), EngineDied when it ended."""
        if not self.alive():
            raise EngineDied("the engine is not running")
        if device is not None and reserve_mib is None:   # per-GPU (#533): a device only makes sense with an explicit reserve.
            raise ValueError("VRAM with a device needs an explicit reserve_mib")
        cmd = "VRAM" + ("" if reserve_mib is None else f" {int(reserve_mib)}" + (f" {int(device)}" if device is not None else ""))
        self.proc.stdin.write(cmd + "\n")
        self.proc.stdin.flush()
        deadline = time.time() + timeout
        while True:
            try:
                line = self.lines.get(timeout=max(0.1, deadline - time.time()))
            except queue.Empty:
                raise EngineDied("the engine did not answer the VRAM command") from None
            if line is None:
                raise EngineDied("the engine ended")
            line = line.strip()
            if line.startswith("ERR"):
                raise ValueError(line[4:].strip() or "the engine refused the VRAM command")
            if line.startswith("VRAM "):
                out = {}
                for kv in line.split()[1:]:
                    k, _, v = kv.partition("=")
                    out[k] = int(v) if v.lstrip("-").isdigit() else v
                self.info.update({k: out[k] for k in ("expert_slots", "vram_free_mib") if k in out})
                cards = out.get("cards")                     # #533 per-GPU free, keyed by CUDA device id (a card the command did not act on is reported too).
                if isinstance(cards, str):
                    per = {}
                    for part in cards.split("|"):
                        bits = part.split(":")
                        if len(bits) == 3 and all(b.isdigit() for b in bits):   # reject any sign: a malformed engine line cannot inject a negative device or figure.
                            dev, mapped_mib, free_mib = (int(b) for b in bits)
                            per[str(dev)] = {"mapped_mib": mapped_mib, "free_mib": free_mib}
                    if per:
                        out["per_device"] = per
                self.info["vram"] = out
                return out
            if time.time() > deadline:
                raise EngineDied("the engine did not answer the VRAM command")

    @property
    def supports_mask(self) -> bool:
        """The engine takes a token mask per window (INFO token_mask=1, serve/constrain.py). With batch slots a
        masked request runs on the solo path only (generate_batched sends the mask on GEN, never on BGEN: the
        batch admission read never answers the MQ such a window would ask for). DeepSeek --parallel (multi) is
        out of that arrangement: its own request-id line protocol answers no MQ there, so it stays off.
        token_mask=2 also means it can mask a whole MTP window (MQ with drafts -> MKN); the server answers both."""
        return str((getattr(self, "info", None) or {}).get("token_mask", 0)) in ("1", "2") \
            and not getattr(self, "multi", 0)
    def _mask_reply(self, c, line="MQ"):
        # "MQ d1 d2 ..." (token_mask=2): the drafts become the multi-row lookahead (serve/constrain.py 1-2);
        # a bare "MQ" is answered as before, so an older engine never sees MKN.
        drafts = [int(w) for w in line.split()[1:] if w.lstrip("-").isdigit()]
        line = "MF" if c is None else c.reply(drafts=drafts or None)
        try:
            self.proc.stdin.write(line + "\n")
            self.proc.stdin.flush()
        except OSError:                                  # the pipe is gone: the engine died (not the client)
            raise EngineDied(f"the engine stopped unexpectedly (exit code {self.exit_code()})") from None
    def pen_from_key(self, orig_len: int, prompt_len: int) -> str:
        """` pen_from=N` for a leg that continues a request (prompt + what it generated): where the reply began, Strata's penalty window start. The all-cards split engine
        (sFNX) and Hy4-Flash (`strata-hy4`) refuse the key (GEN: unknown/unsupported key pen_from): it is not sent."""
        if (getattr(self, "split_engine", False) or getattr(self, "hy4_engine", False) or getattr(self, "inkling_engine", False)
                or getattr(self, "ling32_engine", False) or getattr(self, "nemochonk_engine", False) or prompt_len <= orig_len):
            return ""
        return f" pen_from={orig_len - 1}"
    @staticmethod
    def _penalty_keys(sampling: dict) -> str:
        keys = ""
        rp = sampling.get("repetition_penalty")
        rp_on = isinstance(rp, (int, float)) and float(rp) != 1.0
        pf = sampling.get("frequency_penalty")
        pf_on = isinstance(pf, (int, float)) and float(pf) != 0.0
        pp = sampling.get("presence_penalty")
        pp_on = isinstance(pp, (int, float)) and float(pp) != 0.0
        if rp_on:
            keys += f" penalty_repeat={float(rp)!r}"
        if pf_on:
            keys += f" penalty_freq={float(pf)!r}"
        if pp_on:
            keys += f" penalty_present={float(pp)!r}"
        if rp_on or pf_on or pp_on:
            # a penalty without a window counts over nothing: the engine's default is the last 64 tokens
            pln = sampling.get("penalty_last_n")
            if isinstance(pln, int) and not isinstance(pln, bool) and pln > 0:
                keys += f" penalty_last_n={pln}"
            else:
                keys += " penalty_last_n=64"
        return keys

    def _gen_keys(self, sampling):
        return head_lora.keys(self, sampling) + self.sampling_keys(
            sampling or {}, hy4=getattr(self, "hy4_engine", False),
            inkling=getattr(self, "inkling_engine", False), ling32=getattr(self, "ling32_engine", False),
            nemochonk=getattr(self, "nemochonk_engine", False), muse=getattr(self, "muse_engine", False),
            split=getattr(self, "split_engine", False))

    @staticmethod
    def sampling_keys(sampling: dict, *, hy4: bool = False, inkling: bool = False, ling32: bool = False, split: bool = False, nemochonk: bool = False, muse: bool = False) -> str:
        if muse:
            keys = " cache_prompt=0" if sampling.get("cache_prompt") is False else ""      # #11537: false re-reads the prompt (default reuses)
            t = sampling.get("temperature")
            if isinstance(t, (int, float)) and float(t) > 0.0:
                keys += f" temperature={float(t)!r}"
            tp = sampling.get("top_p")
            if isinstance(tp, (int, float)) and float(tp) < 1.0:
                keys += f" top_p={float(tp)!r}"
            tk = sampling.get("top_k")
            if isinstance(tk, int) and not isinstance(tk, bool) and 1 <= tk:
                keys += f" top_k={tk}"
            mp = sampling.get("min_p")
            if isinstance(mp, (int, float)) and not isinstance(mp, bool) and 0.0 <= float(mp) <= 1.0:
                keys += f" min_p={float(mp)!r}"
            keys += StrataEngine._penalty_keys(sampling)
            seed = sampling.get("seed")
            if isinstance(seed, int) and seed > 0:
                keys += f" seed={seed}"
            for p in sampling.get("strata_hy4_images") or []:
                keys += " image=" + muse_kind.encode_path(p)
            if sampling.get("ignore_eos") is True:                                         # #11760
                keys += " ignore_eos=1"
            k = top_logprobs(sampling)                                                     # #11761 (serve side)
            if k is not None:
                keys += f" logprobs={k}"
                ids = allowed_ids(sampling)
                if ids:
                    keys += " allowed=" + ",".join(str(i) for i in ids)
            return keys
        if nemochonk:
            # NemoChonk-Nano-95B-A7B (serve/nemochonk_kind.py): the GEN keys it takes are temperature, top_p, top_k, min_p and seed (+ image=<path> per picture); the model's own sampling
            # is temperature 1.0, top_p 1.0, min_p 0.005 (the card's contract, applied by model_card_sampling), penalties are refused before this (nemochonk_kind.refuse)
            keys = ""
            t = sampling.get("temperature")
            if isinstance(t, (int, float)) and float(t) > 0.0:
                keys += f" temperature={float(t)!r}"
            tp = sampling.get("top_p")
            if isinstance(tp, (int, float)) and float(tp) < 1.0:
                keys += f" top_p={float(tp)!r}"
            tk = sampling.get("top_k")
            if isinstance(tk, int) and not isinstance(tk, bool) and 1 <= tk:
                keys += f" top_k={tk}"
            mp = sampling.get("min_p")
            if isinstance(mp, (int, float)) and not isinstance(mp, bool) and 0.0 <= float(mp) <= 1.0:
                keys += f" min_p={float(mp)!r}"
            seed = sampling.get("seed")
            sampled = isinstance(t, (int, float)) and not isinstance(t, bool) and float(t) > 0.0
            if isinstance(seed, int) and not isinstance(seed, bool) and seed > 0:
                keys += f" seed={seed}"
            elif sampled and (seed is None or (isinstance(seed, int) and not isinstance(seed, bool) and seed <= 0)):
                keys += f" seed={secrets.randbelow(0x7fffffff - 1) + 1}"
            predict = sampling.get("strata_predict")                            # a predicted output (OpenAI `prediction`): the engine's speculative decoding is greedy only, so a sampled request does not carry it
            if "temperature=" not in keys and isinstance(predict, list) and predict and all(isinstance(t, int) and not isinstance(t, bool) and t >= 0 for t in predict):
                keys += " predict=" + ",".join(str(t) for t in predict)
            for p in sampling.get("strata_hy4_images") or []:                  # the pictures of the request: files the engine reads, one key each, in prompt order
                keys += " image=" + nemochonk_kind.encode_path(p)
            prefix = sampling.get("strata_prefix")                              # a shared prefix (resolve_prefix): the engine keeps a checkpoint at its end
            pn = prefix.get("tokens") if isinstance(prefix, dict) else None
            if isinstance(pn, int) and not isinstance(pn, bool) and pn > 0:
                keys += f" pin={pn}"
            hold = sampling.get(HOLD_KEY)
            if (isinstance(hold, tuple) and len(hold) == 2
                    and all(isinstance(x, int) and not isinstance(x, bool) for x in hold)
                    and hold[0] > 0 and hold[1] >= 0):
                keys += f" hold={hold[0]}:{hold[1]}"
            return keys
        if ling32:
            # Ling-3.2-Air (serve/ling32_kind.py): the GEN keys it takes are temperature, top_p, top_k and seed; anything else is `ERR unsupported key` (a request that asks for min_p
            # or a penalty is refused with a 400 before this: ling32_kind.refuse)
            keys = ""
            t = sampling.get("temperature")
            if isinstance(t, (int, float)) and float(t) > 0.0:
                keys += f" temperature={float(t)!r}"
            tp = sampling.get("top_p")
            if isinstance(tp, (int, float)) and float(tp) < 1.0:
                keys += f" top_p={float(tp)!r}"
            tk = sampling.get("top_k")
            if isinstance(tk, int) and not isinstance(tk, bool) and tk >= 0:
                keys += f" top_k={tk if 1 <= tk <= 64 else 64}"      # the engine's sampled path keeps at most 64 candidates
            seed = sampling.get("seed")
            if isinstance(seed, int) and seed > 0:
                keys += f" seed={seed}"
            for p in sampling.get("strata_hy4_images") or []:                  # the pictures of the request: files the engine reads (serve/ling32_kind.py), one key each, in prompt order
                keys += " image=" + ling32_kind.encode_path(p)
            return keys
        keys = ""
        raw = sampling.get("_hy4_flash_raw")
        if raw is not None:
            reuse, ignore = raw
            keys += f" temperature=0 cache_prompt={int(reuse)} ignore_eos={int(ignore)}"
        t = sampling.get("temperature")
        if isinstance(t, (int, float)) and float(t) > 0.0:
            keys += f" temperature={float(t)!r}"
        tp = sampling.get("top_p")
        if isinstance(tp, (int, float)) and float(tp) < 1.0:
            keys += f" top_p={float(tp)!r}"
        tk = sampling.get("top_k")
        if isinstance(tk, int) and not isinstance(tk, bool) and tk >= 0:
            # the engine's sampled path keeps at most 64 candidates: 0 ("off") and wider lists get all 64
            keys += f" top_k={tk if 1 <= tk <= 64 else 64}"
        mp = sampling.get("min_p")
        if isinstance(mp, (int, float)) and 0.0 < float(mp) <= 1.0:
            keys += f" min_p={float(mp)!r}"
        keys += StrataEngine._penalty_keys(sampling)
        seed = sampling.get("seed")
        if isinstance(seed, int) and seed == -1:        # standard convention: -1 asks for a fresh seed
            seed = secrets.randbits(63) or 1        # not the clock: Windows ticks in about 15 ms, so two requests got the same seed
        if isinstance(seed, int) and not isinstance(seed, bool) and seed > 0:
            keys += f" seed={seed}"
        elif inkling and isinstance(t, (int, float)) and not isinstance(t, bool) and float(t) > 0.0 and (
                seed is None or (isinstance(seed, int) and not isinstance(seed, bool) and seed <= 0)):
            # #7497: sampled Inkling requests without an explicit seed get a fresh random seed (matching NemoChonk).
            keys += f" seed={secrets.randbelow(0x7fffffff - 1) + 1}"
        if hy4 or inkling:
            # Hy4-Flash & Inkling-2-Mini: strip Flash-Next-only keys; pass image=<path> keys cleanly
            for p in sampling.get("strata_hy4_images") or []:
                keys += " image=" + hy4_kind.encode_path(p)
            for p in sampling.get("strata_inkling_images") or []:
                keys += " image=" + inkling_kind.encode_path(p)
            if hy4:
                # Plan 2 E4: forward OpenAI `prediction` token IDs to hy4-flash serve.cpp (`prediction=id1,id2,...`)
                predict = sampling.get("strata_predict")
                if isinstance(predict, list) and predict and all(isinstance(t, int) and not isinstance(t, bool) and t >= 0 for t in predict):
                    keys += " prediction=" + ",".join(str(t) for t in predict)
            if inkling:
                prefix = sampling.get("strata_prefix")
                if isinstance(prefix, dict):
                    pn = prefix.get("tokens")
                    if isinstance(pn, int) and not isinstance(pn, bool) and pn > 0:
                        keys += f" pin={pn}"
                if sampling.get(KEEP_CKPT_KEY) is True:     # (the server sets it, only for an engine that says ckpt_key=1)
                    keys += " ckpt=0"
            return keys
        # setup's calibration (tools/calibrate.py): engine settings for this request only, measured without a restart
        tune = sampling.get("strata_tune")
        if isinstance(tune, dict):
            for k in ("pcie_frac", "spec_min_p"):
                v = tune.get(k)
                if isinstance(v, (int, float)) and not isinstance(v, bool) and 0.0 <= float(v) <= 1.0:
                    keys += f" {k}={float(v)!r}"
            # a layer split's prompt chunks (--prefill-pipe): 0 off, 1 evened out, > 1 the rig's b/a in tokens
            v = tune.get("prefill_pipe")
            if isinstance(v, (int, float)) and not isinstance(v, bool) and 0.0 <= float(v) <= 262144.0:
                keys += f" pipe={float(v)!r}"
            # --aux-cpus for this request: 1 puts the engine's threads that are neither pool workers nor the host on the
            # spare CPUs, 0 leaves them where they were created (true/false or 1/0; the engine started without a spare CPU
            # ignores a 1).  Anything else is not sent.
            ac = tune.get("aux_cpus")
            if isinstance(ac, bool) or (isinstance(ac, (int, float)) and ac in (0, 1)):
                keys += f" aux_cpus={int(ac)}"
        # the thinking budget's hold (HOLD_KEY): set by the server for an engine that says "hold", never by a client
        hold = sampling.get(HOLD_KEY)
        if (isinstance(hold, tuple) and len(hold) == 2 and all(isinstance(x, int) and not isinstance(x, bool) for x in hold)
                and hold[0] > 0 and hold[1] >= 0):
            keys += f" hold={hold[0]}:{hold[1]}"
        # "strata_checkpoint": false - a one-shot call (a classification, a probe) whose turn no later request
        # extends: no conversation checkpoint for it (#830).  It still reuses a cached prefix.  Absent = as before.
        if sampling.get("strata_checkpoint") is False:
            keys += " ckpt=0"
        # Looped-core per-request overrides (opt-in; absent = engine start-up defaults).
        # Unknown GEN keys are ignored by older engines, but NOT by the all-cards split engine (sFNX): its parse_gen ends the request with "GEN: unknown key", so the loop
        # keys are not sent to it (it has no loop: a request's loop_passes=1, the only value an engine without --loop-adapter accepts, is already what it runs).
        lp = sampling.get("loop_passes")
        if not split and isinstance(lp, int) and not isinstance(lp, bool) and lp >= 1:
            keys += f" loop_passes={lp}"
        lco = sampling.get("loop_cd_omega")
        if not split and isinstance(lco, (int, float)) and not isinstance(lco, bool) and math.isfinite(float(lco)):
            keys += f" loop_cd_omega={float(lco)!r}"
        lct = sampling.get("loop_cd_thinking")
        if not split and isinstance(lct, bool):
            keys += f" loop_cd_thinking={1 if lct else 0}"
        # Hy4-Flash (serve/hy4_kind.py): its pictures are files the engine reads and encodes itself, one `image=<path>` key each, in prompt order (spaces and % in a path as %20 and %25)
        for p in sampling.get("strata_hy4_images") or []:
            keys += " image=" + hy4_kind.encode_path(p)
        # #2228: the pictures' keys (hex, in prompt order): the engine matches a picture by them, not by its embeddings
        ik = sampling.get("strata_img_keys")
        if isinstance(ik, list) and ik and all(isinstance(k, str) and k and all(c in "0123456789abcdef" for c in k)
                                               for k in ik):
            keys += " img_keys=" + ",".join(ik)
        # "strata_prefix" (resolved by Service.resolve_prefix to {"tokens": N}): the first N prompt tokens are a shared
        # prefix - the engine pins the checkpoint there.  Absent or unresolved = as before.
        prefix = sampling.get("strata_prefix")
        if isinstance(prefix, dict):
            pn = prefix.get("tokens")
            if isinstance(pn, int) and not isinstance(pn, bool) and pn > 0:
                keys += f" pin={pn}"
        # logprobs: the engine writes an `LP` line after each `T` line (an engine without them ignores
        # the key, so an older engine answers exactly as it did).  Absent = no LP lines at all.
        k = top_logprobs(sampling)
        if k is not None:
            keys += f" logprobs={k}"
            ids = allowed_ids(sampling)
            if ids:
                # only these ids are printed; the engine's comma-separated list, renormalised below
                keys += " allowed=" + ",".join(str(i) for i in ids)
        # Plan 2 E4: forward OpenAI `prediction` token IDs for unified `strata` running hy4-flash
        predict = sampling.get("strata_predict")
        if isinstance(predict, list) and predict and all(isinstance(t, int) and not isinstance(t, bool) and t >= 0 for t in predict):
            keys += " prediction=" + ",".join(str(t) for t in predict)
        return (
            keys
            + StrataEngine.projection_key(sampling)
            + bias_api.engine_key(sampling.get("logit_bias"))
            + ("" if split else mongrelkv_srv.engine_gen_keys(sampling))
        )

    @staticmethod
    def projection_key(sampling: dict) -> str:
        """`cvec=0|1`: the experimental-speed-projection control vector for this request, when the engine was
        started with one (--control-vector-scaled; an engine without one ignores the key).  Absent = on."""
        on = sampling.get("experimental_speed_projection")
        return f" cvec={int(on)}" if isinstance(on, bool) else ""

    def _send(self, text: str):
        btrace("send>", text[:60])
        try:
            with self.wlock:
                self.proc.stdin.write(text + "\n")
                self.proc.stdin.flush()
        except (OSError, AttributeError, ValueError):    # the pipe is gone (or a restart's close() took the process;
            # #6055: close() closed stdin - a write then raises ValueError, which reached the client as a 400 "malformed")
            if getattr(self, "closing", False):
                raise EngineClosing("this instance is draining; retry against the next instance") from None
            raise self._engine_died() from None

    def _with_rid(self, head: str) -> str:
        """The request line's head with a new id, for an engine that repeats it (`RID <id> <slot>`) before anything it writes for that
        request (INFO rid=1).  Whoever reads the control lines next skips all before it (_control, generate): the lines of a request that
        failed here while the engine went on with it.  Unchanged for an engine without it."""
        if not (getattr(self, "info", None) or {}).get("rid"):
            self._rid_want = None
            return head
        self._rid_last = getattr(self, "_rid_last", 0) + 1
        self._rid_want = self._rid_last
        return f"{head} rid={self._rid_want}"

    @staticmethod
    def _is_rid(line: str, want: int) -> bool:
        f = line.split()
        return len(f) >= 2 and f[0] == "RID" and f[1] == str(want)

    def _send_for(self, born: int, text: str):
        """#4451: a line meant for the engine process `born`.  After a restart the same slot number belongs to another
        request of the new process: a BSTOP or BYIELD that followed the old request would end that one."""
        if self.gen != born:
            raise EngineDied("the engine restarted while this request was running; it was not completed")
        self._send(text)

    def _quarantine_control(self, until: str, born: int, lines_q, slot, holding: bool) -> None:
        """#4451: a request left (cancel, disconnect, error) and the engine has not yet given the line that ends its
        exchange (`until`: DONE of a solo read, BADM of an admission) while it said nothing for DRAIN_TIMEOUT_S.  The control lines (and the
        admission's slot) stay with this exchange - nobody else is given them - until the engine confirms, so what it
        still prints can not reach a later request.  The engine silent for QUARANTINE_S more: it is ended.  (Only after a STOP or
        BSTOP, and only for silence: a generation that is still producing lines is never cut off.)"""
        busy = releasing = claims = None
        if slot is not None:
            busy, releasing, claims = self.slot_busy, self.slot_releasing, self.slot_claims
            if self.gen != born or slot >= len(busy):   # #5657: restart() moves gen before its objects
                slot = None
            else:
                with self.slot_cv:
                    releasing.add(slot)                 # busy stays: no request may take the slot
                    claims.discard(slot)

        def run():
            try:
                line = self._drain_control(until, timeout=self.QUARANTINE_S, born=born, lines_q=lines_q)
                if line is None:
                    self._end_out_of_step(born, "the engine did not end an interrupted request (STOP) in time")
                cont = bool(until == "BADM" and line and line.startswith("BADM ") and line.split()[2:3] == ["1"])
                if slot is not None and self.gen == born:
                    if cont and self.alive():
                        self._release_slot_when_done(slot, None, born)      # it went on in the slot: BSTOP, free at BDONE
                    else:
                        # An interrupted admission may have yielded before STOP.
                        # No BDONE follows a parked read. Discard it before reuse.
                        if (getattr(self, "nemochonk_engine", False) and line
                                and line.startswith("BADM ") and self.alive()):
                            try:
                                self._send_for(born, f"BSTOP {slot}")
                            except EngineDied:
                                pass
                        with self.slot_cv:
                            busy[slot] = False
                            releasing.discard(slot)
                            self.slot_cv.notify_all()
            finally:
                if holding:
                    self.ctl.release()
                with self.slot_cv:
                    self.slot_cv.notify_all()
        threading.Thread(target=run, daemon=True).start()

    def _control(self, cancel, on_token, stop_when=None, on_quiet=None, want_lp=False, lines_q=None,
                 mask_answer=None, on_progress=None):
        """Reads the control lines of the request on them (GEN / BGEN), yielding None heartbeats.  Calls on_token(id)
        for each `T`; returns ("done", None) at DONE, or ("badm", continues) at BADM (after DONE).  `stop_when()`
        true sends STOP once (the request is then read to its DONE).  `on_quiet()` runs whenever the engine has been
        quiet for half a second: between two PP lines of a read whose chunks take longer than that.
        `mask_answer(line)` answers an `MQ` line (the masked solo leg of generate_batched answers its masks here:
        the engine waits on stdin for its answer); without it an MQ line is read past as before.

        `want_lp`: a batch admission's token is the only one this reader ever sees with an `LP` line after it (a
        slot's `BT` lines carry none), so a request asking for logprobs there is a `max_tokens` 1 one: read the
        line here, for the request itself (its own lines: the engine's is shared by the slots' readers)."""
        stopped = False
        beat = time.monotonic()
        held = NO_LINE                               # a line read while looking for a token's LP line
        lines_q = self.lines if lines_q is None else lines_q   # #4451: the request's own engine's lines (a restart makes new ones)
        rid = getattr(self, "_rid_want", None)       # nothing is this request's before the engine repeated its id

        def send_stop():
            if lines_q is self.lines:               # (a STOP to the engine that replaced this one would stop another request)
                self._send("STOP")
        while True:
            if held is not NO_LINE:
                line, held = held, NO_LINE
            else:
                try:
                    # A client can leave before the first PP/token.  Poll its Event as often as _take_control does;
                    # the ten-second HTTP heartbeat is independent of how promptly STOP reaches the engine.
                    line = lines_q.get(timeout=0.5)
                except queue.Empty:
                    if cancel.is_set() and not stopped:
                        send_stop()
                        stopped = True
                    if on_quiet is not None:
                        on_quiet()
                    if time.monotonic() - beat >= 10.0:
                        beat = time.monotonic()
                        yield None
                    continue
            beat = time.monotonic()
            if line is None:
                raise self._engine_died()
            if rid is not None:
                if self._is_rid(line, rid):
                    rid = None
                continue
            if not line.startswith(("PP ", "INFO")):
                btrace("ctl<", self._ctl_mode, line.strip()[:60])
            if mask_answer is not None and isinstance(line, str) and line.startswith("MQ"):   # masked solo leg: the
                mask_answer(line)                                     # mask for its next window (the engine waits on stdin)
                continue
            if line.startswith("T "):
                t = int(line[2:])
                if want_lp:
                    # the engine writes the token and its LP line in one flush: the next line is that one, or a
                    # line this reader must still see (held for the next turn, as generate() does)
                    try:
                        held = lines_q.get(timeout=0.5)
                    except queue.Empty:
                        held = NO_LINE
                    if isinstance(held, str) and held.startswith("LP "):
                        own = getattr(cancel, "_strata_lp_lines", None)
                        if own is not None:
                            own.append((t, held))
                        held = NO_LINE
                on_token(t)
                if not stopped and (cancel.is_set() or (stop_when is not None and stop_when())):
                    send_stop()
                    stopped = True
                yield False                              # a token is pending (not a heartbeat)
            elif line.startswith("PP "):
                f = line.split()
                if len(f) >= 3 and f[1].isdigit() and f[2].isdigit():
                    done, total = int(f[1]), int(f[2])
                    self.progress = (done, total)
                    self.progress_ms = float(f[3]) if len(f) >= 4 else 0.0
                    self.prefill_tok_s_mean = float(f[4]) if len(f) >= 5 else None
                    if on_progress is not None:
                        on_progress(done, total)
                if not stopped and cancel.is_set():
                    # #879: a Stop during the prompt read went out only after the first token (or after 10 s of
                    # silence, which a stream of PP lines never allows): the engine read the whole prompt first
                    send_stop()
                    stopped = True
                yield None
            elif line.startswith("RESUME "):          # #4636: the reused prefix (the Monitor's Context gauge); read only there
                try:
                    reused = int(line.split()[1])
                    self.reused = reused
                    if on_progress is not None and reused >= 0:
                        on_progress(reused, None)
                except (IndexError, ValueError):
                    pass
            elif line.startswith("DONE"):
                self._parse_done(line)
                self._last_done = line
            elif line.startswith("BADM "):
                f = line.split()
                tail_err = " ".join(f[3:]).strip() if len(f) > 3 else ""
                if tail_err and ("err=" in tail_err.lower() or "copy_fail" in tail_err.lower() or is_gpu_fatal_error(tail_err)):
                    self.last_err = f"chat state copy failed ({tail_err})"
                    self.ended = True
                    raise EngineDied(f"the engine failed to copy chat state ({tail_err[:160]})")
                self._record_slot_turn(f)
                self._ctl_result = ("badm", len(f) >= 3 and f[2] == "1")
                return
            elif line.startswith("BCOK "):               # STRATA_COALESCE_PREFILL: <slot> <tokens>: the slot holds a waiting prompt
                pass
            elif line.startswith("YIELDED "):            # the read gave way (BYIELD): <slot> <tokens read>
                f = line.split()
                if len(f) >= 3 and f[1].lstrip("-").isdigit() and f[2].isdigit():
                    self._yielded = (int(f[1]), int(f[2]))
                    if on_progress is not None:
                        on_progress(int(f[2]), None)
            elif line.startswith("ERR"):
                self._ctl_erred = True                   # #1059: the engine refused it and is idle: no DONE follows
                self._raise_if_fatal_gpu(line)
                raise ValueError(self._err_message(line[4:]))
            if line.startswith("DONE") and self._ctl_mode == "solo":
                self._ctl_result = ("done", None)
                return

    def _raise_if_closed_under(self, finish: str | None, cancel: threading.Event) -> None:
        """#6055: a request the engine ended with "cancel" although the request itself was not cancelled, while close()
        is ending the engine: close()'s STOP cut it off.  It failed (EngineClosing, a 503 the client can retry), where
        it used to end as a successful reply with the tokens so far (none, while its prompt was read) and "length"."""
        if finish in ("cancel", "stopped") and getattr(self, "closing", False) and not cancel.is_set():
            raise EngineClosing("this instance is draining; retry against the next instance")

    def _done_finish(self) -> str | None:
        """The finish field of the DONE line the control lines read last (None: none since it was cleared)."""
        f = (getattr(self, "_last_done", None) or "").split()
        return f[5] if len(f) > 5 else None

    def _drain_control(self, until: str, timeout: float | None = None, born: int | None = None, lines_q=None,
                       mask_answer=None):
        """After a consumer left early: read the control lines up to the next `until` line (DONE or BADM) so the next
        request does not read this one's leftovers.  Returns that line (None: the engine ended or never answered).
        `born`: the engine process (self.gen) the request started on; once that one is gone there is nothing to
        drain - its end line was read already (by the request's own EngineDied), and waiting for another one held
        a request that had failed for the whole 300 s (#1012), or read the lines of the engine that replaced it.
        `timeout` (DRAIN_TIMEOUT_S) is a NO-PROGRESS limit: it counts from the last line the engine wrote, so an engine that
        is still talking (PP / T lines of a read or a decode it was told to stop but has not yet) is never given up on;
        only one that says nothing for that long is.
        `mask_answer(line)` answers an `MQ` a stopped masked leg still waits on (MF: nothing more is wanted); without
        it the engine waits on stdin and the drain runs to its timeout."""
        wait_s = self.DRAIN_TIMEOUT_S if timeout is None else timeout
        end = time.monotonic() + wait_s
        lines_q = self.lines if lines_q is None else lines_q
        while time.monotonic() < end:
            if born is not None and (self.gen != born or not self.alive()):
                return None
            try:
                line = lines_q.get(timeout=max(0.1, min(1.0, end - time.monotonic())))
            except queue.Empty:
                continue
            if line is None:
                return None
            end = time.monotonic() + wait_s                  # any line is progress
            if mask_answer is not None and isinstance(line, str) and line.startswith("MQ"):
                mask_answer(line)                            # the stopped leg still waits for its mask: answer MF
                continue
            if line.startswith("DONE"):
                self._parse_done(line)
            if line.startswith(until) or line.startswith("ERR"):
                return line
        return None

    def _record_slot_turn(self, fields: list[str]) -> None:
        """BADM <slot> <continues> [turn=<tokens>]. Older ncx engines only keep the full stream."""
        if not getattr(self, "nemochonk_engine", False) or len(fields) < 3 or not fields[1].isdigit():
            return
        slot = int(fields[1])
        if slot < len(self.slot_turn):
            size = next((f[5:] for f in fields[3:] if f.startswith("turn=")), "")
            self.slot_turn[slot] = int(size) if size.isdigit() else 0

    def _apply_bdone(self, f: list[str]) -> None:
        """BDONE counts the admission token too, but its clock starts after the admission's DONE."""
        if len(f) >= 5 and isinstance(self.last, dict):
            admission_ms = self.last.get("decode_ms")
            self.last = {**self.last, "finish": f[3],
                         "decode_ms": admission_ms + float(f[4]) if admission_ms is not None else None,
                         "generated": int(f[2]) if f[2].isdigit() else None}
            for tok in f[5:]:                                # read=<ms>: the turn's read in the slot itself (slot_read)
                key, eq, value = tok.partition("=")
                if eq and key == "read":
                    try:
                        self.last["prompt_ms"] = (self.last.get("prompt_ms") or 0.0) + float(value)
                    except ValueError:
                        pass
                elif eq and key == "drafts":                 # drafts=<checked>:<kept>: the slot's own --batch-mtp counters (#5890)
                    offered, colon, accepted = value.partition(":")
                    if colon and offered.isdigit() and accepted.isdigit():
                        self.last["drafts_offered"] = (self.last.get("drafts_offered") or 0) + int(offered)
                        self.last["drafts_accepted"] = (self.last.get("drafts_accepted") or 0) + int(accepted)
            StrataEngine._apply_telemetry_kv(self.last, f[5:], accumulate=True)

    @staticmethod
    def _err_message(text: str) -> str:
        """Turn short machine error codes from an engine's `ERR <code>` line into a plain message (P08)."""
        t = str(text or "").strip()
        if t == "context_memory" or t.startswith("context_memory "):
            detail = t[len("context_memory"):].strip()
            msg = "not enough GPU/system memory to grow the context cache for this request; start a shorter conversation or lower --ctx"
            return f"{msg} ({detail})" if detail else msg
        return t

    def _raise_if_fatal_gpu(self, line: str) -> None:
        """#4350 / A15 (#10781): classify ALL engine GPU-fault phrases (generate.cpp:exit_if_gpu_fatal) and chat-state-copy
        failures as EngineDied (HTTP 503), never HTTP 400. If the error is a non-GPU-fatal first-draft failure (MTP/DFlash2),
        raise DraftDowngradeError so the chat retries without drafts instead of failing."""
        text = line[4:].strip()
        if is_gpu_fatal_error(text):
            self.last_err = text
            self.ended = True
            detail = text[len("fatal GPU error:"):].strip() if text.lower().startswith("fatal gpu error:") else text
            raise EngineDied("the GPU reported a fatal error and the engine ended: " + detail[:200])
        if is_draft_step_failure(text):
            self._draft_downgraded = True
            raise DraftDowngradeError(text[:200])

    def _bdone_after_eos(self, slot: int, wait_s: float = 2.0, q=None):
        """#1869: a request in a slot whose consumer left at the stop token has its BDONE right behind it (the engine prints it
        in the same window).  Read it here, so the request's figures are the slot leg's (the background wait would eat it,
        and the request kept the admission's single token).  None when it does not come in `wait_s`: then the background
        wait takes over."""
        if q is None and slot >= len(self.slot_q):
            return None
        q = self.slot_q[slot] if q is None else q
        end = time.monotonic() + wait_s
        while time.monotonic() < end:
            try:
                line = q.get(timeout=max(0.05, end - time.monotonic()))
            except queue.Empty:
                return None
            if line is None:
                return None
            if line.startswith("BDONE "):
                return line
        return None

    def _end_out_of_step(self, born: int, what: str) -> None:
        """#4451: the engine did not give a line it owes (a BDONE after BSTOP, a DONE / BADM after STOP) within the
        quarantine: what it may still print can not be told from a later request's lines, so the engine is ended (the
        same end as a silent one, #481) and the next request starts it again.  Only the engine process it concerns."""
        if self.gen == born and self.alive():
            self._silent(what)

    def _check_slot_cache(self, slot, held):
        """Under slot_cv, just before making a slot available for routing."""
        if held is self.slot_held and getattr(self, "nemochonk_engine", False):
            if slot in self._ncx_evicted or str((self.info or {}).get("prefix_cache")) == "0":
                held[slot] = []
            if not held[slot]:
                self.slot_turn[slot] = 0

    def _release_slot_when_done(self, slot: int, stream: list[int] | None = None, born: int | None = None):
        """A slot whose consumer left (a stop token, a stop string, a disconnect): BSTOP it and free it once the engine
        says BDONE (in the background).  `stream`: the prompt and every token of it so far - with the tokens still to
        come before BDONE, all but the last are what the slot holds then (the next turn of its conversation)."""
        if slot >= len(self.slot_q):                    # the engine restarted with fewer slots: this one is gone
            return
        if born is not None and self.gen != born:       # #4451: the engine this slot belonged to is gone; BSTOP now would stop
            return                                      # (and the wait below would read) a request of the NEW engine
        born = self.gen if born is None else born
        try:
            self._send(f"BSTOP {slot}")
        except EngineDied:
            pass
        q, busy, held = self.slot_q[slot], self.slot_busy, self.slot_held   # this process's: restart() replaces them
        releasing, claims = self.slot_releasing, self.slot_claims
        if self.gen != born:     # #5657: a restart came in since the check above (its number moves before its objects
            return               # do): these sets may be the NEW engine's, whose request holds this slot number now
        with self.slot_cv:
            # Transfer the claim before the waiter can free the slot. A queued BDONE may let the next request
            # claim it immediately; the previous request must not discard that new claim afterwards.
            releasing.add(slot)
            claims.discard(slot)

        def wait():
            end = time.monotonic() + self.QUARANTINE_S      # no-progress limit: every line of the slot starts it again
            tail = list(stream or [])
            confirmed = False
            while time.monotonic() < end:
                try:
                    line = q.get(timeout=5.0)
                except queue.Empty:
                    if self.gen != born or not self.alive():
                        break
                    continue
                if line is None:
                    tail = []
                    break
                end = time.monotonic() + self.QUARANTINE_S
                if line.startswith("BT "):
                    try:
                        tail.append(int(line.split()[2]))
                    except (IndexError, ValueError):
                        tail = []
                if line.startswith("BDONE "):
                    confirmed = True
                    reason = line.split()[3:4]
                    if reason in (["nonfinite"], ["error"]) or (getattr(self, "nemochonk_engine", False)
                                                                and reason in (["cancel"], ["context_memory"])):
                        tail = []
                    break
            if not confirmed:
                tail = []
                # #4451: no BDONE in the quarantine from an engine that still runs: the slot is NOT handed on with its
                # lines still to come - the engine is ended instead (a dead engine's slots are free by being gone)
                self._end_out_of_step(born, "the engine did not end a stopped batch slot (BSTOP) in time")
            held[slot] = tail[:-1] if stream and tail else []
            with self.slot_cv:
                self._check_slot_cache(slot, held)
                busy[slot] = False
                releasing.discard(slot)
                self.slot_cv.notify_all()
        threading.Thread(target=wait, daemon=True).start()

    BGEN_REFUSALS_MAX = 6    # #1994: how often one request tries another slot after the engine refused a BGEN
    SLOT_PARK_S = 2.0        # ... and how long a refused slot stays out of the picks

    def _park_slot(self, slot: int) -> None:
        """#1994: the engine refused a BGEN for `slot`.  Keep it busy here for SLOT_PARK_S (no request owns it), then
        give it back: the engine's view has caught up, or the next refusal parks it again."""
        with self.slot_cv:
            self.slot_claims.discard(slot)
            self.slot_busy[slot] = True
        busy = self.slot_busy

        def free():
            with self.slot_cv:
                if slot not in self.slot_claims and slot not in self.slot_releasing:
                    busy[slot] = False
                self.slot_cv.notify_all()
        t = threading.Timer(self.SLOT_PARK_S, free)
        t.daemon = True
        t.start()

    ORPHAN_SLOT_S = 3.0   # #1603: a busy flag nobody owns this long is a leak and is given back

    def _reap_orphan_slots(self) -> list[int]:
        """#1603: free the slots whose busy flag has no owner (no request holds or reserves them and no BDONE wait is
        running for them).  The caller holds slot_cv.  A flag that leaked kept every later request waiting for a slot
        that nothing would free - with nothing running, nothing queued and nothing for the frozen-engine check to see.
        A slot is only given back after it has looked ownerless for ORPHAN_SLOT_S, so a flag set a moment before its
        owner registers is never taken."""
        now = time.monotonic()
        freed = []
        for b, busy in enumerate(self.slot_busy):
            if busy and b not in self.slot_claims and b not in self.slot_releasing:
                first = self._orphan_seen.setdefault(b, now)
                if now - first >= self.ORPHAN_SLOT_S:
                    self.slot_busy[b] = False
                    self._orphan_seen.pop(b, None)
                    freed.append(b)
            else:
                self._orphan_seen.pop(b, None)
        if freed:
            print(f"[strata] parallel: slot(s) {', '.join(map(str, freed))} were marked busy with no request using them "
                  "(issue #1603); freed, the waiting request goes on", flush=True)
            self.slot_cv.notify_all()
        return freed

    YIELDS_MAX = prefill_yield_limit(os.environ.get("STRATA_YIELDS_MAX"))   # #656/#10814: how often one request's prompt read gives way to a shorter waiting one

    def _unread_tokens(self, prompt: list[int] | None, fallback_len: int) -> int:
        """S4 (#11324): count unread tokens of `prompt` by subtracting the best cached slot/session prefix."""
        if not prompt:
            return int(fallback_len)
        best = 0
        held_list = getattr(self, "slot_held", None) or ()
        if held_list:
            agreed: dict = {}
            for b in range(len(held_list)):
                try:
                    best = max(best, self._slot_prefix(b, prompt, agreed))
                except Exception:  # noqa: BLE001
                    break
        last_solo = getattr(self, "_last_solo_prompt", None)
        if last_solo:
            lim = min(len(prompt), len(last_solo))
            i = 0
            while i < lim and prompt[i] == last_solo[i]:
                i += 1
            best = max(best, i)
        return max(1, len(prompt) - best)

    def _take_control(self, cancel, plen: int, after_epoch: int | None = None, new: bool = False, prompt=None,
                      arrival=None, text_ids=None, draining=False):
        """Waits for the control lines (one prompt read at a time), yielding None heartbeats; False when cancelled.
        `after_epoch`: a request whose read gave way lets the requests waiting then go first.
        `new`: the request's first admission, including retries with the original `arrival` until it gets a slot.
        `text_ids`: the prompt when a slot's K/V can serve its start (None: read whole, `_waiter_reads`).
        S4 (#11324 / #11411): tracks unread token count for yield decisions and enforces FIFO arrival order in _admit_next."""
        # A read returning after a give-way keeps its slot. A retry after finding no slot does not.
        parked = after_epoch is not None
        # NCX recomputes reuse from free slots at handoff, including any evictions since arrival.
        unread = (self._unread_tokens(prompt, plen)
                  if prompt is not None and not getattr(self, "nemochonk_engine", False) else int(plen))
        entry = [unread, time.monotonic() if arrival is None else arrival, new, prompt, cancel, parked, text_ids]

        def eligible():
            # Under slot_cv. A draining image must let a parked read finish
            # even when other text is waiting and the epoch hasn't advanced.
            if getattr(self, "_image_draining", 0):
                return parked or draining
            target = getattr(self, "_ncx_handoff", None)
            if target is not None and not target[4].is_set() and not all(self.slot_busy):
                return entry is target
            if parked and self.ctl_epoch <= after_epoch and self.waiting > 1:
                return False
            return not new or self._admit_next() is entry

        with self.slot_cv:
            self.waiting += 1
            self.wait_lens.append(entry)
            # Move from the slot wait to the control wait under one lock. A retry isn't another burst arrival.
            if arrival is None or self.__dict__.setdefault("_slot_waiters", {}).pop(cancel, None) is None:
                self.arrivals.append(entry[1])
        beat = time.monotonic()
        try:
            while True:
                deadline = getattr(cancel, "_strata_queue_deadline", None)
                if deadline is not None and time.monotonic() >= deadline:
                    raise QueueWaitExpired("the inference queue wait deadline expired; retry later")
                if not self.alive() and not getattr(self, "starting", False):
                    # #1012: the engine is gone and nobody is starting it again: this request was not sent, so it
                    # ends now (a clean 503) instead of waiting for control lines nothing will answer on.  While a
                    # restart is under way it keeps waiting and goes on with the new engine.
                    raise EngineDied("the engine stopped while this request waited; it was not sent")
                with self.slot_cv:
                    turn = eligible()
                left = deadline - time.monotonic() if deadline is not None else 0.5
                if turn and left > 0 and self.ctl.acquire(timeout=min(0.5, left)):
                    with self.slot_cv:  # an image or shorter request may have arrived during acquire()
                        if not eligible():
                            self.ctl.release()
                            self.slot_cv.notify_all()
                            continue
                    if self.alive():
                        if deadline is not None and time.monotonic() >= deadline:
                            self.ctl.release()
                            raise QueueWaitExpired("the inference queue wait deadline expired; retry later")
                        break
                    self.ctl.release()                  # it died (or is being restarted) while this one was getting
                    turn = False                        # the lines: not the engine this request was meant for
                if not turn:
                    with self.slot_cv:
                        # #4738 (PR #4738's approach): the turn was read, and the lock given up, before this wait: a
                        # notification sent in between is gone.  Read it again under the lock and only wait when this
                        # request still has to.
                        if not eligible() or not self.alive():
                            self.slot_cv.wait(timeout=min(0.5, max(0, left)))
                if cancel.is_set():
                    return False
                if time.monotonic() - beat >= 10.0:     # a heartbeat every 10 s, as the engine's own wait
                    beat = time.monotonic()
                    yield None
        finally:
            with self.slot_cv:
                previous_waiting = self.waiting
                self.waiting = max(0, self.waiting - 1)
                if entry in self.wait_lens:
                    self.wait_lens.remove(entry)
                if entry is getattr(self, "_ncx_handoff", None):
                    self._ncx_handoff = None
                    self.slot_cv.notify_all()
                if previous_waiting > 1 or new:
                    # a waiter that leaves (cancelled, closed) can make another one the next in turn: tell it
                    self.slot_cv.notify_all()
        with self.slot_cv:
            self.ctl_epoch += 1
            self.slot_cv.notify_all()
        return True

    def _release_preslot(self, cancel):
        """STRATA_COALESCE_PREFILL: the request that was given a slot ahead of its turn left before using it."""
        slot = getattr(cancel, "_strata_preslot", None)
        if slot is None:
            return
        cancel._strata_preslot = None
        with self.slot_cv:
            self.slot_busy[slot] = False
            self.slot_claims.discard(slot)
            self.slot_cv.notify_all()

    def _coalesce(self, cancel, lead_prompt):
        """STRATA_COALESCE_PREFILL (the caller holds the control lines and sends its BGEN right after): reserve free slots
        for requests still waiting for the control lines and send their prompts as BCO lines; the engine reads them in the
        same layer-major pass as the BGEN's prompt.  Each follower finds its slot in cancel._strata_preslot."""
        if getattr(self, "muse_engine", False):
            return
        cold_only = os.environ.get("STRATA_COALESCE_COLD_ONLY", "0").strip().lower() in ("1", "on", "true", "yes")

        def _best_prefix(prompt: list[int]) -> int:
            agreed: dict = {}
            return max((self._slot_prefix(b, prompt, agreed) for b in range(self.batch)), default=0)

        if cold_only:
            if len(lead_prompt) < 2048:
                return
            with self.slot_cv:
                # Never coalesce while any slot is actively decoding (a joint pass stalls active decode).
                if any(isinstance(lv, dict) and lv.get("state") == "decoding" for lv in self.slot_live):
                    return
                lead_prefix = _best_prefix(lead_prompt)
                if lead_prefix >= 512 or len(lead_prompt) - lead_prefix < 2048:
                    return
        picked = []
        total = len(lead_prompt)
        def seen() -> int:
            now = time.monotonic()
            with self.slot_cv:
                return max(sum(1 for t in self.arrivals if now - t <= COALESCE_BURST_MS / 1000.0), 1 + len(self.wait_lens))
        recent = seen()
        if recent < COALESCE_MIN_REQS and COALESCE_WAIT_MS > 0:
            time.sleep(0.010)                        # (the first request of a burst holds the lines before its neighbours have arrived)
            recent = seen()
        if recent < COALESCE_MIN_REQS:
            return                                   # one or two requests on this engine: a plain read, at most 10 ms lost
        if COALESCE_WAIT_MS > 0:
            time.sleep(COALESCE_WAIT_MS / 1000.0)    # the requests of a burst reach the server a few ms apart
        with self.slot_cv:
            if cold_only and any(isinstance(lv, dict) and lv.get("state") == "decoding" for lv in self.slot_live):
                return
            for e in list(self.wait_lens):
                if len(picked) >= COALESCE_PREFILL - 1:
                    break
                prompt = e[3] if len(e) > 4 else None
                rq = e[4] if len(e) > 4 else None
                if prompt is None or rq is None or rq is cancel or getattr(rq, "_strata_preslot", None) is not None:
                    continue
                if getattr(rq, "_strata_co", False) or len(prompt) < 32 or total + len(prompt) > COALESCE_TOKENS:
                    continue
                if cold_only:
                    if len(prompt) < 2048:
                        continue
                    f_prefix = _best_prefix(prompt)
                    if f_prefix >= 512 or len(prompt) - f_prefix < 2048:
                        continue
                slot = self.pick_slot(prompt)
                if slot is None:
                    break
                self.slot_busy[slot] = True
                self.slot_claims.add(slot)
                self.slot_held[slot] = []
                rq._strata_preslot = slot
                rq._strata_co = True
                total += len(prompt)
                picked.append((slot, prompt))
        for slot, prompt in picked:
            self._send(f"BCO {slot} {','.join(str(int(t)) for t in prompt)}")
        if picked:
            print(f"[strata] coalesce: {len(picked)} waiting prompt(s) ({total - len(lead_prompt)} tokens) read with this "
                  f"request's {len(lead_prompt)}", flush=True)

    def _admit_next(self):
        """S4 (#11411 / #11324, the caller holds slot_cv): FIFO fairness by arrival time (e[1]) so waiting requests
        (e.g. vision turns) are never starved. When STRATA_ADMIT_SHORT_FIRST > 0, prioritizes waiters whose unread
        token count e[0] <= ADMIT_SHORT_FIRST (or that waited >= ADMIT_MAX_WAIT_S) in arrival order within each bucket."""
        now = time.monotonic()
        ordered = [e for e in self.wait_lens if len(e) > 2 and e[2]]
        # A waiter woken by a free slot may still be asleep when another one gets here. A coalesced
        # follower already owns its slot and must be able to run even when there are no free slots.
        sleeping = getattr(self, "_slot_waiters", None)
        if sleeping:
            assigned = [e for e in ordered if len(e) > 4 and getattr(e[4], "_strata_preslot", None) is not None]
            if assigned:
                return min(assigned, key=lambda e: e[1])
            ordered.extend(sleeping.values())
        if not ordered:
            return None
        if ADMIT_SHORT_FIRST <= 0:
            return min(ordered, key=lambda e: e[1])
        def priority(entry):
            length, arrival = entry[:2]
            short = length <= ADMIT_SHORT_FIRST or now - arrival >= ADMIT_MAX_WAIT_S
            if not short and getattr(self, "nemochonk_engine", False) and len(entry) > 3:
                short = self._waiting_work(length, entry[3]) <= ADMIT_SHORT_FIRST
            return (not short, arrival)
        return min(ordered, key=priority)

    SOLO_AGAIN_MAX = 2      # how often a request left alone in a slot goes back to the solo path
    SOLO_AGAIN_MIN_LEFT = 32  # ... only with at least this many tokens still allowed (max_tokens)

    def _may_go_solo(self, left: int, times: int, embeddings) -> bool:
        """A request decoding in a slot that is alone now (no other slot busy, nobody waiting) goes back to the solo
        path with its MTP drafts: the engine continues it from the slot's sessions (its slot cache; INFO
        slot_cache=1).  STRATA_PARALLEL_SOLO=0 keeps it in the slot."""
        if (embeddings or times >= self.SOLO_AGAIN_MAX or left < self.SOLO_AGAIN_MIN_LEFT or
                not (self.info or {}).get("slot_cache") or os.environ.get("STRATA_PARALLEL_SOLO") == "0"):
            return False
        if self.slot_read and self._several_chats():        # its next turn is read in this slot: it stays
            return False
        with self.slot_cv:
            if getattr(self, "_image_draining", 0) > 0:
                return False
            return sum(1 for b in self.slot_busy if b) == 1 and self.waiting == 0

    # INFO slot_read=1: the engine reads the next turn of a conversation in the slot that holds it - no copy to its
    # main sessions and back, no other slot stopped (BGEN ... slot_read=1; it answers DONE and BADM without a token).
    # While several conversations are going on - requests in two or more slots within PARALLEL_STICKY_S seconds
    # (STRATA_PARALLEL_STICKY_S, default 20; 0: never) - a conversation stays in its slot: its next turn goes there
    # even when no other request runs at that moment, and a request left alone in its slot does not move to the solo
    # path.  Each move between the two is a copy of the whole conversation's K/V (0.3 s at 178K tokens on 2x RTX 3090,
    # with every slot stopped), and the request that arrives next stops the solo one to put it back in a slot.  A slot
    # that decodes alone is slower than the solo path, though (one group's windows, no overlap between the cards),
    # so the time is short: once the other conversations have been quiet that long, the next turn is the solo path's.
    PARALLEL_STICKY_S = float(os.environ.get("STRATA_PARALLEL_STICKY_S", "20") or 0)

    @property
    def slot_read(self) -> bool:
        return bool((self.info or {}).get("slot_read")) and os.environ.get("STRATA_SLOT_READ") != "0"

    def _several_chats(self) -> bool:
        """Requests ran in two or more slots within the last PARALLEL_STICKY_S seconds."""
        if self.PARALLEL_STICKY_S <= 0:
            return False
        now = time.time()
        with self.slot_cv:
            return sum(1 for b in range(self.batch)
                       if self.slot_busy[b] or now - self.slot_used[b] <= self.PARALLEL_STICKY_S) >= 2

    def _turn_in_slot(self, prompt: list[int]) -> bool:
        """This prompt is the next turn of a conversation a free slot holds, and several conversations are going on:
        it is read in that slot (slot_read) instead of on the solo path."""
        if not self.slot_read or not self._several_chats():
            return False
        with self.slot_cv:
            agreed = {}
            return any(not self.slot_busy[b] and self._slot_prefix(b, prompt, agreed) >= self.SLOT_PREFIX_MIN
                       for b in range(self.batch))

    INKLING_ROUTE_MIN = 32       # a held prefix shorter than this does not decide the slot

    @staticmethod
    def inkling_keep_chats() -> bool:
        """#7226: Inkling with several slots keeps a long conversation in its slot.  A request that continues nothing never takes the slot
        of a chat of SIDE_REQUEST_MIN tokens or more while another slot is free, whatever its own size, the drafter's preference for slot 0
        gives way to that, and the wrap-up pass of a thinking budget leaves the first pass's checkpoint recorded.  On unless
        STRATA_INKLING_KEEP_CHATS is 0 (or false / no / off): then every decision is as in 0.2.22.  The price: the chat that lives in another slot
        decodes without drafts (the drafter works in slot 0 only)."""
        return os.environ.get("STRATA_INKLING_KEEP_CHATS", "").strip().lower() not in ("0", "false", "no", "off")

    # A chat in slot 0 is only worth keeping from a request that continues nothing while it is alive: one that was used within this many seconds
    # (STRATA_INKLING_KEEP_IDLE_S, default 600).  A lone client that starts a new conversation after a longer pause takes slot 0 again, with the drafter, as before.
    KEEP_IDLE_S = float(os.environ.get("STRATA_INKLING_KEEP_IDLE_S", "600") or 600)

    def _keeps_slot0_chat(self) -> bool:
        """#7226: slot 0 holds a chat of SIDE_REQUEST_MIN tokens or more that was used lately, and the switch is on."""
        return bool(self.inkling_keep_chats() and len(self.slot_held[0]) >= self.SIDE_REQUEST_MIN
                    and time.time() - self.slot_used[0] <= self.KEEP_IDLE_S)

    def _is_glimmer_engine(self) -> bool:
        """True when this engine is Muse-Glimmer / strata-glimmer (no BYIELD command; single-slot runs via GEN)."""
        return bool(getattr(self, "muse_engine", False) or (getattr(self, "info", None) or {}).get("arch") == "muse-glimmer")

    def _supports_byield(self) -> bool:
        """Older ncx binaries have BSTOP but cannot park a partially read prompt."""
        if getattr(self, "nemochonk_engine", False):
            return str((getattr(self, "info", None) or {}).get("byield")) == "1"
        # #10851: a strata-glimmer without request ids (INFO rid=1) answers BYIELD with ERR unknown command.
        return not self._is_glimmer_engine() or bool((getattr(self, "info", None) or {}).get("rid"))

    _side_note_said = False      # the "--parallel 2 keeps it" line is printed once per server run

    def _inkling_route(self, prompt: list[int]) -> int:
        """Inkling-2-Mini with several slots, nothing else running: where this prompt goes.  0 is the solo path (GEN: slot 0, where
        the drafter works); another number is the slot BGEN reads it in (no drafts there).  The engine keeps one conversation per slot
        and a request that does not continue it wipes it, so (#6733, the reports of LobeHub / Hermes titles, mstrent's table):
        - the next turn of the conversation a free slot holds goes to that slot, whichever it is;
        - a short request that continues nothing (a title, a translation) while slot 0 holds a long conversation goes to another
          slot (an empty one, else the one used longest ago), and the conversation keeps slot 0 for its next turn;
        - everything else takes slot 0 as before."""
        with self.slot_cv:
            agreed = {}
            held = [0 if self.slot_busy[b] else self._slot_prefix(b, prompt, agreed) for b in range(self.batch)]
            best = max(range(self.batch), key=lambda b: (held[b], b == 0))
            if os.environ.get("STRATA_DEBUG"):
                print(f"[strata] route: prompt {len(prompt)} tokens, slots held {[len(x) for x in self.slot_held]}, busy {self.slot_busy}, "
                      f"prefix per slot {held}", flush=True)
            if held[best] >= self.INKLING_ROUTE_MIN:
                return best
            if (not self.slot_busy[0] and len(self.slot_held[0]) >= self.SIDE_REQUEST_MIN
                    and (len(prompt) < self.SIDE_REQUEST_MIN or self._keeps_slot0_chat())):
                free = [b for b in range(1, self.batch) if not self.slot_busy[b]]
                if free:
                    return min(free, key=lambda b: (bool(self.slot_held[b]), len(self.slot_held[b]) >= self.SIDE_REQUEST_MIN,
                                                    self.slot_used[b]))
            return 0

    def _waiting_work(self, length: int, prompt) -> int:
        """Estimated ncx prefill under slot_cv. Never reserve a slot here. pick_slot checks again at admission."""
        if prompt is None:
            return length
        agreed = {}
        reused = max((self._slot_prefix(b, prompt, agreed) for b in range(self.batch)
                      if not self.slot_busy[b]), default=0)
        return length - reused

    def _ncx_waiter(self, remaining, preferred=None):
        """Reserve a yield for its trigger if still eligible, else the shortest free-slot read."""
        if getattr(self, "_image_draining", 0) or all(self.slot_busy):
            return None
        best = None
        for entry in self.wait_lens:
            length, _, new, prompt, request, parked = entry[:6]
            if not new or parked or request.is_set() or getattr(request, "_strata_exclusive_image", False):
                continue
            work = self._waiting_work(length, prompt)
            if entry is preferred and 2 * work <= remaining:
                return entry
            if 2 * work <= remaining and (best is None or work < best[0]):
                best = work, entry
        return best[1] if best else None

    def _reads_in_slot(self, slot: int, ids: list[int]) -> int:
        """The tokens of `ids` a BGEN into this slot reads: all but the start it holds (the caller holds slot_cv)."""
        if self._is_glimmer_engine():
            return len(ids)     # strata-glimmer does not go on from what the slot itself holds
        return len(ids) - self._slot_prefix(slot, ids, {})

    def _waiter_reads(self, entry, reader=None) -> int:
        """The prompt tokens a waiting request would read if it were let in now (the caller holds slot_cv). The slot is
        chosen as its admission chooses it, on what is free at this moment. `reader`: the prompt of a solo read that
        would give way; its part takes a slot first."""
        length = entry[0]
        request = entry[4]
        parked = entry[5]
        ids = entry[6] if len(entry) > 6 else None
        if ids is None or parked or getattr(request, "_strata_preslot", None) is not None:
            return length
        first = self.pick_slot(reader) if reader is not None else None
        if reader is not None and first is None:
            return length
        if first is not None:
            self.slot_busy[first] = True
        try:
            slot = self.pick_slot(ids)
            return length if slot is None else self._reads_in_slot(slot, ids)
        finally:
            if first is not None:
                self.slot_busy[first] = False

    def _shorter_waiting(self, plen: int, reader=None) -> bool:
        """Give way to a waiting request that reads at most half as many tokens as this one (`plen`) and can use a slot
        (#656, #9741, #11324). The next turn of a conversation counts with what is new in it, not with its history.
        Not to a Glimmer picture request: it runs only when every slot is free, and the part read keeps one."""
        with self.slot_cv:
            if getattr(self, "_image_draining", 0):
                return False
            # Parking this read won't free a slot. A coalesced follower can be assigned one while waiting.
            free = not all(self.slot_busy)
            if getattr(self, "nemochonk_engine", False):
                return self._ncx_waiter(plen) is not None
            return any(not getattr(e[4], "_strata_exclusive_image", False) and (free or e[5] or getattr(e[4], "_strata_preslot", None) is not None)
                       and (e[0] * 2 <= plen or self._waiter_reads(e, reader) * 2 <= plen) for e in self.wait_lens)

    def generate_batched(self, ids, max_new, sampling, cancel, embeddings=None):
        """--batch.  Alone (no slot busy, nobody waiting): the solo path (GEN, with drafts: the fastest stream)
        - and when another request arrives meanwhile, this one is STOPped and continues in a batch slot (BGEN with
        its prompt + what it generated: the engine reuses that prefix).  Otherwise: BGEN into a free slot, then the
        slot's own BT lines until BDONE.  Several requests run at once; the control lines (prompt reading, admission)
        are taken one request at a time - and a long prompt read gives way at a chunk boundary to a waiting request
        with a much shorter prompt (#656: `BYIELD <slot>`; the part read waits in a slot and the read goes on after).
        A consumer that stops early leaves the engine in step: the solo request is STOPped and read to its DONE, an
        admission to its BADM, a slot is BSTOPped and freed at its BDONE."""
        if not self.alive():
            raise EngineDied("the engine is unavailable; this request was not sent")
        born = self.gen                                 # the engine process this request is sent to
        hold = (sampling or {}).get(HOLD_KEY)           # the thinking budget's hold (P2b): the reasoning tokens left when this pass starts, and </think>'s id
        ncx = getattr(self, "nemochonk_engine", False)
        exclusive_images = bool((ncx or getattr(self, "muse_engine", False)) and (sampling or {}).get("strata_hy4_images"))
        keys0 = self._gen_keys({k: v for k, v in (sampling or {}).items() if k != HOLD_KEY})   # (the hold's key goes on per leg: leg_keys below)
        c = (sampling or {}).get(constrain.KEY) if self.supports_mask and not embeddings else None
        # a masked request runs on the solo path only: a mask is never sent on a
        # BGEN - the engine parses the mask key for BGEN too and would wait on stdin for the MQ
        # admission read never gives, so engine and server would wait on each other.
        # logprobs: only an admission's token can have an LP line here (the slot's "BT" lines carry none), so the
        # server refuses these requests unless max_tokens is 1.  The lines go to the request itself, through its
        # cancel Event: several requests read control lines at once, and the engine's lp_lines is one attribute.
        want_lp = top_logprobs(sampling or {}) is not None
        if want_lp:
            cancel._strata_lp_lines = LPLines(cancel)
        out: list[int] = []
        pending: list[int] = []
        began, first_at = time.time(), None     # the request's own clocks: a slot's live view shows them in every leg
                                                # (a leg after another one starts with the reply so far)
        def arrived(t):
            nonlocal first_at
            if first_at is None:
                first_at = time.time()
            pending.append(t)
        prompt, left = list(ids), int(max_new)

        def leg_keys() -> str:
            """The budget's hold counts what this pass still has: a leg that starts after `out` tokens of it holds the rest (at least one);
            once </think> is in `out` the hold is over and no key goes."""
            if isinstance(hold, tuple) and len(hold) == 2 and hold[0] > 0 and hold[1] >= 0 and hold[1] not in out:
                return keys0 + f" hold={max(1, hold[0] - len(out))}:{hold[1]}"
            return keys0
        orig_len = len(prompt)  # a leg that continues (prompt + what it generated) names where the reply began: pen_from, the penalty window's start
        reused0 = None      # the first read's reused tokens: a continued leg's count includes this request's own output
        carry = {}          # #1869: the figures of the legs that ended in a hand-back to the solo path (the final DONE adds to them)
        yielded_legs = []    # prompt reads that gave way before producing output
        handoff = None
        arrival = time.monotonic()
        if exclusive_images:
            cancel._strata_exclusive_image = True
        # ncx can yield to an inexpensive next turn even when the rendered history is long.
        waiting_prompt = prompt if ncx and not exclusive_images and not embeddings else None
        coalesce = COALESCE_PREFILL > 1 and not ncx and not embeddings and not getattr(self, "muse_engine", False)
        admission_prompt = waiting_prompt if ncx else (None if embeddings or getattr(self, "muse_engine", False) else prompt)
        ok = yield from self._take_control(cancel, len(prompt), new=True, arrival=arrival, prompt=admission_prompt,
                                           text_ids=None if embeddings else prompt)
        if not ok:
            self._release_preslot(cancel)
            return
        holding, born = True, self.gen                  # (the engine it now has the control lines of)
        lines_q, sq = self.lines, self.slot_q           # #4451: ... and its queues; a restart makes new ones, and a request
        #                                                 of the old process must never read (or answer on) the new ones
        btrace("ctl acquired")
        slot, gen0, reserved = None, None, None
        reads = len(prompt)     # the tokens its read is worth when others wait (`_shorter_waiting`)
        pre = getattr(cancel, "_strata_preslot", None)
        if pre is not None and c is not None:             # a masked request never decodes in a slot: hand the slot a
            self._release_preslot(cancel)                 # coalesced read put it in back (STRATA_COALESCE_PREFILL)
        elif pre is not None:                             # STRATA_COALESCE_PREFILL: a request before this one read the prompt into this slot
            slot, cancel._strata_preslot = pre, None
        phase = "none"            # solo -> (admit -> slot) ; "done" once the engine has finished with this request
        stop_sent = False
        admission_pending, admission_before = False, None   # the admission's DONE is partial until BADM 0 or BDONE
        yields, solo_again, refused, slot_read_so_far = 0, 0, 0, 0
        solo_leg = None     # Inkling: (the solo leg's prompt, where its tokens begin in `out`, the engine process): slot 0 holds it when this ends
        admit_wait, admit_since, admit_said = False, 0.0, False   # #1603: waiting for a slot, since when, said
        image_drain_held = False
        parked_read = False
        immediate = False
        try:
            while True:   # a request in a slot that is left alone goes back to the solo path
                if not holding:
                    ok = yield from self._take_control(cancel, len(prompt), text_ids=None if embeddings else prompt)
                    if not ok:
                        return
                    holding, born = True, self.gen                  # (the engine it now has the control lines of)
                    lines_q, sq = self.lines, self.slot_q           # (it holds no slot of the engine before: nothing to lose)
                with self.slot_cv:
                    alone = not any(self.slot_busy) and self.waiting == 0
                if exclusive_images:
                    # Glimmer and ncx reject image-bearing BGEN: block _may_go_solo() while draining active slots
                    # and holding ctl (preventing new BGEN admissions), then run an exclusive solo GEN.
                    if not image_drain_held:
                        with self.slot_cv:
                            self._image_draining = getattr(self, "_image_draining", 0) + 1
                            self.slot_cv.notify_all()
                        image_drain_held = True
                    while True:
                        if cancel.is_set():
                            return
                        if self.gen != born or not self.alive():
                            raise EngineDied("the engine restarted while waiting to run an image request")
                        deadline = getattr(cancel, "_strata_queue_deadline", None)
                        if deadline is not None and time.monotonic() >= deadline:
                            raise QueueWaitExpired("the inference queue wait deadline expired; retry later")
                        with self.slot_cv:
                            if not any(self.slot_busy):
                                break
                            # A parked text read needs control to finish before an exclusive image can start.
                            if any(live and live["state"] == "reading" for live in self.slot_live):
                                self.ctl.release()
                                holding = False
                                self.slot_cv.notify_all()
                            wait_t = min(1.0, max(0.0, deadline - time.monotonic())) if deadline is not None else 1.0
                            self.slot_cv.wait(timeout=wait_t)
                        yield None
                        if not holding:
                            holding = yield from self._take_control(cancel, len(prompt), draining=True)
                            if not holding:
                                return
                    solo = True
                elif ncx:
                    solo = False  # start in a slot so a later request can join without replaying this one
                elif getattr(self, "inkling_engine", False) and self.batch > 1:
                    solo = alone and left > 1 and not embeddings and self._inkling_route(prompt) == 0
                else:
                    solo = (alone and left > 1 and not (not embeddings and self._turn_in_slot(prompt))
                            and not (not embeddings and (self.info or {}).get("lanes")))   # strata-glimmer lanes: a slot drafts as well
                if solo and not exclusive_images and c is None and getattr(self, "muse_engine", False) and self.batch > 1:
                    # PR #11650: Muse burst grace — concurrent arrivals encode prompts a few ms apart.
                    if self._get_encode_pending() <= 0:
                        time.sleep(0.05)
                        with self.slot_cv:
                            alone = not any(self.slot_busy) and self.waiting == 0
                        solo = (alone and left > 1 and not (not embeddings and self._turn_in_slot(prompt))
                                and self._get_encode_pending() <= 0)
                    else:
                        solo = False
                solo = solo or (alone and c is not None)  # a masked request runs on the solo path only (never BGEN)
                if solo:
                    arrival = None   # a promotion from solo is a continuation
                    if ncx and self.batch:
                        self.slot_held[0] = []
                        self.slot_turn[0] = 0
                    if getattr(self, "inkling_engine", False) and self.batch and c is None:
                        if (self.batch == 1 and not self._side_note_said and len(self.slot_held[0]) >= self.SIDE_REQUEST_MIN
                                and len(prompt) < self.SIDE_REQUEST_MIN and self._slot_prefix(0, prompt, {}) < self.INKLING_ROUTE_MIN):
                            self._side_note_said = True     # once per server run
                            print(f"[strata] a side request ({len(prompt)} tokens) replaced the cached chat ({len(self.slot_held[0])} tokens); "
                                  "--parallel 2 keeps it", flush=True)
                        self.slot_held[0] = []              # the solo path is slot 0 of this engine: the read overwrites what it held
                        self.slot_used[0] = time.time()     # (#7226: the solo path used slot 0 now: the least-recently-used choice and the keep window read it)
                        if not (" ckpt=0" in keys0 and self.inkling_keep_chats() and prompt[:len(self.slot_prompt[0])] == self.slot_prompt[0]):
                            self.slot_prompt[0] = list(prompt)   # (a later pass, ckpt=0, keeps the first pass's checkpoint: so does this record, #7226)
                        solo_leg = (list(prompt), len(out), self.gen)
                    pf = self.pen_from_key(orig_len, len(prompt))
                    head = f"GENI {left}{leg_keys()}{pf} {embeddings}" if embeddings else f"GEN {left}{leg_keys()}{pf}"
                    if c is not None:
                        head += " mask=1"                   # the engine asks MQ before every window (as generate() does)
                    self._last_done = None                  # (#879: this request's DONE decides below)
                    deadline = getattr(cancel, "_strata_queue_deadline", None)
                    if deadline is not None and time.monotonic() >= deadline:
                        raise QueueWaitExpired("the inference queue wait deadline expired; retry later")
                    self.progress, self.progress_ms, self.reused = None, 0, 0
                    self.prefill_tok_s_mean = None
                    self._send(f"{self._with_rid(head)} {','.join(str(int(t)) for t in prompt)}")
                    if deadline is not None:
                        cancel._strata_queue_deadline = None
                    started = getattr(cancel, "_strata_queue_started", None)
                    if started is not None:
                        started()
                    phase = "solo"
                    self._ctl_mode, self._ctl_result, self._yielded = "solo", None, None
                    self._ctl_erred = False
                    def others():
                        if c is not None:
                            return False                # masked: no STOP mid-leg, the leg is never handed to a slot
                        with self.slot_cv:
                            return self.waiting > 0

                    def give_way():   # at a PP line, and between two far apart (the engine takes it at its next boundary)
                        nonlocal reserved
                        if c is not None:
                            return                      # masked: no BYIELD, no reserved slot (spec 4-2)
                        done_tok = self.progress[0] if isinstance(self.progress, tuple) and self.progress else 0
                        remaining_unread = max(1, len(prompt) - done_tok)
                        if (self._supports_byield() and reserved is None and not out and not embeddings
                                and yields < self.YIELDS_MAX and self._shorter_waiting(remaining_unread, reader=prompt)):
                            with self.slot_cv:          # the slot the part read will wait in
                                reserved = self.pick_slot(prompt)
                                if reserved is not None:
                                    self.slot_busy[reserved] = True
                                    self.slot_claims.add(reserved)
                            if reserved is not None:
                                self._send_for(born, f"BYIELD {reserved}")
                    def on_tok(t):
                        if c is not None:
                            c.feed(t)                   # the grammar advances with every accepted token (as generate() does)
                        arrived(t)                      # (main's first_at bookkeeping rides the masked path too)

                    def solo_progress(done: int, total: int | None):
                        if total is not None:
                            return
                        ptotal = len(prompt)
                        clamped = min(max(0, done), ptotal)
                        if clamped > 0 and (self.progress is None or clamped > self.progress[0]):
                            self.progress = (clamped, ptotal)

                    for x in self._control(cancel, arrived if c is None else on_tok,
                                           stop_when=None if exclusive_images else others,
                                           on_quiet=None if exclusive_images else give_way,
                                           want_lp=want_lp, lines_q=lines_q, on_progress=solo_progress,
                                           # the kwarg goes only with a masked leg: tests (muse_vision) stub
                                           # _control with the old signature, and an unmasked request must
                                           # call it exactly as main does
                                           **({"mask_answer": (lambda ln: self._mask_reply(c, ln))}
                                              if c is not None else {})):
                        while pending:
                            t = pending.pop(0)
                            out.append(t)
                            yield t
                        if x is None:                       # a heartbeat (False: a token, flushed above)
                            if not exclusive_images:
                                give_way()
                            yield None
                    phase = "none"                          # its DONE is read
                    while pending:
                        t = pending.pop(0)
                        out.append(t)
                        yield t
                    if self._done_finish() == "nonfinite":    # #879 (never promoted to a slot)
                        raise EngineNonFinite("the engine's logits became non-finite (#879)")
                    if exclusive_images:
                        return
                    if self._yielded is not None and reserved is not None and self._yielded[0] == reserved:
                        yielded_legs.append(self.last)
                        slot, reserved = reserved, None     # gave way: the read goes on in that slot (below)
                    elif reserved is not None:              # it did not give way: the slot is free again
                        with self.slot_cv:
                            self.slot_busy[reserved] = False
                            self.slot_claims.discard(reserved)
                            self.slot_cv.notify_all()
                        reserved = None
                    if slot is None:
                        finish = (self.last or {}).get("finish") if isinstance(self.last, dict) else None
                        left = int(max_new) - len(out)
                        if cancel.is_set() or left <= 0 or finish in ("stop", "length", "hold") or (out and out[-1] in self.batch_eos_ids):
                            return                          # ("hold": the budget's cut: the caller wraps up or asks for more)
                        if c is not None:
                            return                    # masked: it never continues in a slot (spec 4-2); an unfinished
                                                      # answer fails the caller's validation as before (502)
                        if reused0 is None:
                            reused0 = (self.last or {}).get("reused")
                        carry_leg(carry, self.last)         # #1869: the solo leg's figures; the slot's admission (a copy of
                                                            # the held prefix: prompt_read 1) and BDONE replace them
                        if getattr(self, "inkling_engine", False) and self.batch and solo_leg is not None:
                            # #8524: slot 0 holds the solo leg's prompt + fed tokens; record them before pick_slot()
                            # so the promoted request stays in slot 0 instead of picking an idle slot and re-prefilling.
                            self.slot_held[0] = (list(ids) + out[:-1]) if out else list(prompt)
                            self.slot_used[0] = time.time()
                        prompt = list(ids) + out            # promoted: it continues in a batch slot from here
                if c is not None:
                    # masked and not alone: the batch windows never answer an MQ (the engine waits on stdin, the
                    # slot read answers nothing), so this request waits for the engine to be empty again and runs
                    # on the solo path above.  The control lines go back to the
                    # others while it waits (holding them here would stop the very requests it waits for).
                    if holding:
                        self.ctl.release()
                        holding = False
                    deadline = getattr(cancel, "_strata_queue_deadline", None)
                    if deadline is not None and time.monotonic() >= deadline:
                        raise QueueWaitExpired("the inference queue wait deadline expired; retry later")
                    if cancel.is_set():
                        return
                    with self.slot_cv:
                        self.slot_cv.wait(timeout=1.0)
                    continue
                while True:
                    if slot is None:
                        # a free slot (they free themselves at BDONE, which needs no control lines): the one that holds
                        # the start of this prompt (its conversation's last turn), else the one used longest ago.
                        # With none free the control lines are given back while waiting: a slot can be held by a read
                        # that gave way (BYIELD) and needs them to go on, so waiting with them is a deadlock - long,
                        # long, short at 0.25 s steps under parallel: 2 (ENGINE_REVIEW finding 1, reproduced in 0.1.41).
                        pick_t0 = time.monotonic()      # (Inkling: how long a pass may wait for its own conversation's slot, see pick_slot)
                        while True:
                            deadline = getattr(cancel, "_strata_queue_deadline", None)
                            if deadline is not None and time.monotonic() >= deadline:
                                raise QueueWaitExpired("the inference queue wait deadline expired; retry later")
                            patience = pick_t0 + self.OWN_SLOT_WAIT_S
                            with self.slot_cv:
                                slot = self.pick_slot(prompt, patience_until=patience)
                                if slot is not None:
                                    reads = len(prompt) if embeddings else self._reads_in_slot(slot, prompt)
                                    self.slot_busy[slot] = True
                                    self.slot_claims.add(slot)
                                    if admit_wait:
                                        admit_wait = False
                                        self.admitting = max(0, self.admitting - 1)
                                        if PAR_COUNTERS:                # STRATA_PAR_COUNTERS=1: time spent waiting for a free slot
                                            self.par_counters["queued"] += 1
                                            self.par_counters["queue_wait_s"] += time.monotonic() - admit_since
                                    break
                                if not admit_wait:          # #1603: counted while it waits for a slot (it holds no
                                    admit_wait, admit_since = True, time.monotonic()   # control lines then)
                                    self.admitting += 1
                                if arrival is not None:
                                    # Keep first admissions in order while they give back the control lines.
                                    self.__dict__.setdefault("_slot_waiters", {})[cancel] = [len(prompt), arrival, True, waiting_prompt, cancel, False]
                            if holding:
                                self.progress, self.progress_ms = None, 0
                                self.ctl.release()
                                holding = False
                            with self.slot_cv:
                                if self.pick_slot(prompt, patience_until=patience) is None:
                                    if (ENGINE_STALL_S or 0) > 0 and time.monotonic() - admit_since >= ENGINE_STALL_S:
                                        # the stall check of #1317 only watches a request on the control lines; one
                                        # waiting here is covered by looking for a slot nobody owns, and by saying so
                                        if not admit_said:
                                            admit_said = True
                                            busy = [b for b, v in enumerate(self.slot_busy) if v]
                                            print(f"[strata] parallel: a request has waited {time.monotonic() - admit_since:.0f} s "
                                                  f"for a free slot (busy: {busy}, in use: {sorted(self.slot_claims)}, "
                                                  f"ending: {sorted(self.slot_releasing)}) (issue #1603)", flush=True)
                                    self._reap_orphan_slots()
                                if self.pick_slot(prompt, patience_until=patience) is None:
                                    wait_remaining = deadline - time.monotonic() if deadline is not None else 1.0
                                    self.slot_cv.wait(timeout=min(1.0, max(0, wait_remaining)))
                            if cancel.is_set():
                                return
                            if not holding:
                                ok = yield from self._take_control(cancel, len(prompt), new=arrival is not None,
                                                                   arrival=arrival, prompt=waiting_prompt,
                                                                   text_ids=None if embeddings else prompt)
                                if not ok:
                                    return
                                holding, born = True, self.gen
                                lines_q, sq = self.lines, self.slot_q   # (a slot is claimed below, on this engine)
                    arrival = None   # owns a slot, including any preassigned or yielded read
                    if self._yielded is not None:           # it gave way: the others waiting then go first
                        yielded_read = min(len(prompt), self._yielded[1])
                        slot_read_so_far = max(slot_read_so_far, yielded_read)
                        self.slot_held[slot] = list(prompt[:self._yielded[1]])
                        if self.slot_live[slot] is None:
                            self.slot_live[slot] = {
                                "slot": slot, "request_id": getattr(cancel, "_strata_request_id", None),
                                "state": "reading", "prompt_tokens": len(prompt), "prompt_read": slot_read_so_far,
                                "generated": 0, "started": began, "first_token": None,
                            }
                        elif self.slot_live[slot]["state"] == "reading":
                            self.slot_live[slot]["prompt_read"] = max(
                                self.slot_live[slot].get("prompt_read") or 0, slot_read_so_far
                            )
                        self._yielded = None
                        yields += 1
                        self.progress, self.progress_ms = None, 0
                        # Snapshot before unlocking. Another admission can take
                        # and yield ctl before this thread gets scheduled again.
                        with self.slot_cv:
                            epoch = self.ctl_epoch
                            if ncx:
                                self._ncx_handoff = self._ncx_waiter(len(prompt) - yielded_read, handoff)
                                self.slot_cv.notify_all()
                        self.ctl.release()
                        holding = False
                        ok = yield from self._take_control(cancel, len(prompt), after_epoch=epoch)
                        if not ok:
                            return
                        if self.gen != born:                    # #4451: the slot it holds was the old engine's
                            holding = True
                            raise EngineDied("the engine restarted while this request waited for it; it was not completed")
                        holding, born = True, self.gen                  # (the engine it now has the control lines of)
                    while not sq[slot].empty():
                        sq[slot].get_nowait()
                    pf = self.pen_from_key(orig_len, len(prompt))
                    # never a mask key on this line: a masked request never reaches the admission (it waits for the
                    # solo path above); the engine's shared GEN/BGEN parser would read a mask here and wait on stdin
                    # for an MQ answer this batch read does not give
                    sr = " slot_read=1" if self.slot_read else ""    # (the engine may answer without a token: adm_from)
                    head = (f"BGENI {slot} {left}{leg_keys()}{pf} {embeddings}" if embeddings
                            else f"BGEN {slot} {left}{leg_keys()}{pf}{sr}")
                    live = {"slot": slot, "request_id": getattr(cancel, "_strata_request_id", None),
                            "state": "reading", "prompt_tokens": len(prompt),
                            "prompt_read": min(len(prompt), slot_read_so_far), "generated": 0,
                            "started": began, "first_token": None}
                    deadline = getattr(cancel, "_strata_queue_deadline", None)
                    if deadline is not None and time.monotonic() >= deadline:
                        raise QueueWaitExpired("the inference queue wait deadline expired; retry later")
                    self.slot_live[slot] = live
                    self._last_done = None                  # (#879: this admission's DONE decides below)
                    if coalesce and not getattr(cancel, "_strata_co", False):
                        self._coalesce(cancel, prompt)
                    self.progress, self.progress_ms, self.reused = None, 0, 0
                    self.prefill_tok_s_mean = None
                    self._send(f"{self._with_rid(head)} {','.join(str(int(t)) for t in prompt)}")
                    if deadline is not None:
                        cancel._strata_queue_deadline = None
                    started = getattr(cancel, "_strata_queue_started", None)
                    if started is not None:
                        started()
                    parked_read = False
                    self.slot_held[slot] = []               # the admission overwrites what the slot held
                    if not (" ckpt=0" in keys0 and self.inkling_keep_chats() and prompt[:len(self.slot_prompt[slot])] == self.slot_prompt[slot]):
                        self.slot_prompt[slot] = list(prompt)   # (Inkling: valid once the BDONE sets slot_held again; a ckpt=0 pass keeps the first pass's, #7226)
                    adm_from = len(out)                     # (the admission's own token comes after these)
                    admission_pending, admission_before = True, self.last
                    phase = "admit"
                    self._ctl_mode, self._ctl_result, self._yielded = "batch", None, None
                    self._ctl_erred = False
                    asked = False

                    def ask():        # as give_way above, for the slot this admission reads into
                        nonlocal asked, handoff
                        if asked or embeddings or yields >= self.YIELDS_MAX or not self._supports_byield():
                            return
                        if ncx:
                            with self.slot_cv:
                                handoff = self._ncx_waiter(len(prompt) - live["prompt_read"])
                            if handoff is None:
                                return
                        elif not self._shorter_waiting(reads):
                            return
                        self._send_for(born, f"BYIELD {slot}")
                        asked = True

                    def note_progress(done: int, total: int | None):
                        # the terminal layer's live prompt counter (the batch admission path)
                        if live["state"] != "reading":
                            return
                        ptotal = len(prompt) if total is None else total
                        clamped = min(max(0, done), ptotal)
                        live["prompt_read"] = clamped
                        if total is None and clamped > 0 and (self.progress is None or clamped > self.progress[0]):
                            self.progress = (clamped, ptotal)
                    try:
                        for x in self._control(cancel, arrived, on_quiet=ask,
                                               want_lp=want_lp, lines_q=lines_q, on_progress=note_progress):
                            while pending:
                                t = pending.pop(0)
                                out.append(t)
                                yield t
                            if x is None:
                                ask()
                                yield None
                    except ValueError as e:
                        # #1994: the engine says this slot is not free (its view and ours differ for a moment, or a
                        # slot it still holds).  That is not the request's fault and nothing was read: park the slot
                        # for a moment (busy here too), and wait for another one - never a 400 for the conversation.
                        if not (self._ctl_erred and str(e).startswith("BGEN:") and left >= 1 and not cancel.is_set()):
                            raise
                        refused += 1
                        print(f"[strata] parallel: the engine refused slot {slot} ({e}); trying another slot "
                              f"({refused}/{self.BGEN_REFUSALS_MAX}) (issue #1994)", flush=True)
                        if refused > self.BGEN_REFUSALS_MAX:
                            raise GpuBusy("the engine's batch slots are not free right now; try again in a moment",
                                      retry_after=5) from e
                        self.slot_live[slot] = None
                        self.slot_held[slot] = []
                        phase = "none"
                        self._ctl_erred = False
                        self._park_slot(slot)
                        slot, slot_read_so_far = None, 0
                        continue
                    cont = bool(self._ctl_result and self._ctl_result[1])
                    admission_pending = cont
                    immediate = ncx and not cont and len(out) > adm_from
                    phase = "slot" if cont else "none"
                    while pending:
                        t = pending.pop(0)
                        out.append(t)
                        yield t
                    if not cont and self._done_finish() == "nonfinite":   # #879
                        raise EngineNonFinite("the engine's logits became non-finite (#879)")
                    if not cont:
                        self._raise_if_closed_under(self._done_finish(), cancel)   # #6055
                    if not cont and self._yielded is not None and self._yielded[0] == slot:
                        parked_read = ncx
                        if not cancel.is_set():
                            yielded_legs.append(self.last)
                            continue                        # gave way: again once the shorter request is in
                        self._yielded = None
                    break
                self.progress, self.progress_ms = None, 0
                if cont:
                    # Image drain inspects this state as soon as ctl is released.
                    adm_tok = len(out) > adm_from
                    live.update(state="decoding" if adm_tok else "reading",
                                first_token=(first_at or time.time()) if adm_tok else None, generated=len(out))
                self.ctl.release()
                holding = False
                if not cont:
                    return
                gen0 = len(out) - 1 if adm_tok else len(out)   # the admission's own token: the slot feeds it first
                going_solo = False
                while True:
                    try:
                        line = sq[slot].get(timeout=10.0)
                    except queue.Empty:
                        if self.gen != born:                # #4451: the engine it was admitted on is gone (and so is its slot)
                            phase = "none"
                            raise EngineDied("the engine restarted while this request was running; it was not completed")
                        if cancel.is_set() and not stop_sent:
                            self._send_for(born, f"BSTOP {slot}")
                            stop_sent = True
                        yield None
                        continue
                    if line is None:
                        phase = "none"
                        raise self._engine_died()
                    if line.startswith("BT "):
                        t = int(line.split()[2])
                        out.append(t)
                        live["generated"] = len(out)
                        if live["first_token"] is None:
                            live.update(state="decoding", first_token=first_at or time.time())
                        if cancel.is_set():
                            if not stop_sent:
                                self._send_for(born, f"BSTOP {slot}")
                                stop_sent = True
                            continue
                        yield t
                        if not going_solo and not stop_sent and self._may_go_solo(int(max_new) - len(out), solo_again,
                                                                                  embeddings):
                            self._send_for(born, f"BSTOP {slot}")   # alone now: on with the drafts (below)
                            going_solo = True
                    elif line.startswith("BDONE "):
                        phase = "none"
                        f = line.split()
                        self._apply_bdone(f)
                        admission_pending = False
                        # what the slot's sessions hold now: the prompt and every token fed (all but the last one)
                        self.slot_held[slot] = list(prompt) + out[gen0:-1] if len(out) > gen0 else []
                        if ncx and f[3:4] in (["cancel"], ["context_memory"]):
                            self.slot_held[slot] = []
                            self.slot_turn[slot] = 0
                            if f[3] == "context_memory":
                                raise ValueError(self._err_message(f[3]))
                        if f[3:4] == ["nonfinite"]:              # #879: the engine dropped the slot's state
                            self.slot_held[slot] = []
                            raise EngineNonFinite("the engine's logits became non-finite (#879)")
                        if f[3:4] == ["error"]:                  # a request lane failed and the engine runs on (see its log)
                            self.slot_held[slot] = []
                            lane_err = EngineDied("the engine could not finish this request in its lane (see the engine log)")
                            lane_err.restarts = False
                            raise lane_err
                        self._raise_if_closed_under(f[3] if len(f) > 3 else None, cancel)   # #6055
                        if (going_solo and f[3:4] == ["cancel"] and not cancel.is_set() and len(out) < int(max_new)
                                and not (out and out[-1] in self.batch_eos_ids)):
                            # the solo path continues it: the engine copies the slot's sessions back (all but the
                            # last token are in them) and decodes with MTP drafts again
                            carry_leg(carry, self.last)         # #1869: the solo path's DONE replaces these figures
                            self.slot_live[slot] = None
                            self.slot_used[slot] = time.time()
                            with self.slot_cv:
                                self.slot_busy[slot] = False
                                self.slot_claims.discard(slot)
                                self.slot_cv.notify_all()
                            slot, gen0, slot_read_so_far = None, None, 0
                            if reused0 is None:
                                reused0 = (self.last or {}).get("reused")
                            prompt, left = list(ids) + out, int(max_new) - len(out)
                            solo_again += 1
                            btrace("back to the solo path")
                            break
                        return
        finally:
            # a consumer that left early (or an error): keep the engine and this server in step
            btrace("finally phase", phase, "slot", slot, "holding", holding)
            undrained = None                            # the line this request's exchange still owes, from an engine that runs
            try:
                if phase in ("solo", "admit") and (self.gen != born or not self.alive()):
                    phase = "none"                      # #1012: its engine is gone: nothing to stop or drain
                if phase in ("solo", "admit") and self._ctl_erred:
                    phase = "none"                      # #1059: it ended on the engine's ERR: no DONE to wait 300 s for
                if phase == "solo":
                    self._send_for(born, "STOP")
                    # a masked leg stopped at a window boundary still waits for its mask: answer MF, or its DONE
                    # never comes and the drain runs to its timeout (spec 3-3; same meaning as generate()'s 2943).
                    # the keyword goes only with a masked leg: tests wrap _drain_control with the old signature
                    if c is not None:
                        drained = self._drain_control("DONE", born=born, lines_q=lines_q,
                                                      mask_answer=lambda ln: self._mask_reply(None))
                    else:
                        drained = self._drain_control("DONE", born=born, lines_q=lines_q)
                    if drained is None and self.gen == born and self.alive():
                        undrained = "DONE"
                elif phase == "admit":
                    if len(out) == adm_from:            # still reading the prompt (no admission token yet): abort the read
                        self._send_for(born, "STOP")
                    line = self._drain_control("BADM", born=born, lines_q=lines_q)
                    if line and line.startswith("BADM "):
                        self._record_slot_turn(line.split())
                        admission_pending = line.split()[2:3] == ["1"]
                        immediate = ncx and not admission_pending and len(out) > adm_from
                        # A close can race YIELDED. Draining to BADM consumed the marker,
                        # so let the slot owner discard any partial read before reuse.
                        parked_read = ncx and asked and not admission_pending and len(out) == adm_from
                        if admission_pending:
                            phase = "slot"
                    elif line is None and self.gen == born and self.alive():
                        undrained = "BADM"
            except EngineDied:
                pass
            handed = False
            if undrained is not None:
                # #4451: the engine has not said it is done with this request; whatever it prints later must not be read
                # by the next one.  The control lines (and the admission's slot) stay quarantined until it does.
                self._quarantine_control(undrained, born, lines_q, slot if undrained == "BADM" else None, holding)
                holding, handed = False, True
            bdone_in = False
            bdone_bad = False      # that BDONE said error / nonfinite: the slot keeps nothing
            # (#7491) a consumer that stops at the budget as the engine does (BGEN carries `left`) takes the slot's BDONE here too:
            # the background wait only frees the slot, so its decode time was never counted
            if phase == "slot" and slot is not None and out and (out[-1] in self.batch_eos_ids or len(out) >= int(max_new)) and self.gen == born:
                bd = self._bdone_after_eos(slot, q=sq[slot])    # (#1869) the slot's figures, not the admission's
                if bd is not None:
                    self._apply_bdone(bd.split())
                    admission_pending = False
                    bdone_in = True
                    bdone_bad = bd.split()[3:4] in (["error"], ["nonfinite"])
            ended_on_yield = bool(yielded_legs and self.last is yielded_legs[-1])
            if admission_pending and isinstance(self.last, dict) and (self.last is not admission_before or carry):
                # A background drain owns the rest. The admission's one token and time are not this request's totals.
                self.last = {**self.last, "generated": None, "decode_ms": None}
            if reused0 is not None and isinstance(self.last, dict):
                self.last = {**self.last, "reused": reused0}
            if carry and isinstance(self.last, dict):
                self.last = add_carry(carry, self.last)
            earlier_reads = yielded_legs[:-1] if ended_on_yield else yielded_legs
            if earlier_reads and isinstance(self.last, dict):
                self.last = prefill_leg_stats(earlier_reads, self.last, len(ids))
            if holding:
                self.progress, self.progress_ms = None, 0
                self.ctl.release()
            if image_drain_held:
                with self.slot_cv:
                    self._image_draining = max(0, getattr(self, "_image_draining", 0) - 1)
                    self.slot_cv.notify_all()
                image_drain_held = False
            if admit_wait:
                with self.slot_cv:
                    self.admitting = max(0, self.admitting - 1)
                    if arrival is not None and self.__dict__.setdefault("_slot_waiters", {}).pop(cancel, None) is not None:
                        self.slot_cv.notify_all()
            # #4451 / #5657: capture this generation's slot tables before checking self.gen == born, after the drains and
            # waits above (a restart advances self.gen before replacing these objects for the new engine's requests)
            busy, claims, held, used, live_slots = (
                self.slot_busy, self.slot_claims, self.slot_held, self.slot_used, self.slot_live,
            )
            same = self.gen == born
            if solo_leg is not None and same and solo_leg[2] == self.gen and slot != 0 and len(held):
                # Inkling: slot 0 holds the solo leg's session: its prompt and every token fed (all but the last).  The next turn of
                # this conversation (or its own continuation in a slot) finds it there; a short request that continues nothing is
                # sent elsewhere (_inkling_route).  Written here, not after the leg: a client that stops at the stop token closes
                # this generator at its last yield.
                held[0] = (solo_leg[0] + out[solo_leg[1]:-1]) if len(out) > solo_leg[1] else []
                used[0] = time.time()
            if reserved is not None and same and reserved < len(busy):
                with self.slot_cv:
                    busy[reserved] = False
                    claims.discard(reserved)
                    self.slot_cv.notify_all()
            if slot is not None and same and not handed and slot < len(busy):
                live_slots[slot] = None
                used[slot] = time.time()
                if parked_read:
                    try:
                        self._send_for(born, f"BSTOP {slot}")
                    except EngineDied:
                        pass
                    held[slot] = []
                elif immediate and not cancel.is_set():
                    # BADM 0 after the first token has no BDONE. Only the prompt was forwarded.
                    held[slot] = list(prompt)
                if phase == "slot" and bdone_in:
                    stream = list(prompt) + out[gen0:] if gen0 is not None and len(out) > gen0 else None
                    lost = bdone_bad or (ncx and bd.split()[3:4] in (["cancel"], ["context_memory"]))
                    held[slot] = stream[:-1] if stream and not lost else []
                    with self.slot_cv:
                        self._check_slot_cache(slot, held)
                        busy[slot] = False
                        claims.discard(slot)
                        self.slot_cv.notify_all()
                elif phase == "slot":
                    held[slot] = []
                    stream = list(prompt) + out[gen0:] if gen0 is not None and len(out) > gen0 else None
                    self._release_slot_when_done(slot, stream, born)    # freed at its BDONE
                else:
                    with self.slot_cv:
                        self._check_slot_cache(slot, held)
                        busy[slot] = False
                        claims.discard(slot)
                        self.slot_cv.notify_all()

    slot_groups = 1         # --batch-groups (set when the engine starts)
    SLOT_PREFIX_MIN = 512   # a held prefix shorter than this is not worth unbalancing the pipeline's groups
    SLOT0_PREFIX_MAX = int(os.environ.get("STRATA_SLOT0_PREFIX", "512") or 512)   # Inkling with its drafter: a request whose best held prefix is shorter than this takes slot 0 when it is free (see pick_slot)
    SIDE_REQUEST_MIN = 2048  # #6463: protect large parked conversations (>= this many tokens) from tiny side-request eviction
    BRANCH_BOUNDARY_MIN = 8192   # the engine's message-boundary checkpoint (STRATA_CACHE_MESSAGE_BOUNDARY) starts at this many tokens
    TURN_ID = 248045        # <|im_start|>: the engine's default --turn-token (its turn checkpoint sits at the last one)

    def _slot_agree(self, b: int, prompt: list[int], agreed: dict) -> int:
        """How many leading tokens slot b's held stream and the prompt share (slice compares: streams reach 100k
        tokens); `agreed` keeps the answers of one decision."""
        if b not in agreed:
            h = self.slot_held[b]
            lo, hi = 0, min(len(h), len(prompt))
            while lo < hi:
                mid = (lo + hi + 1) // 2
                # Tokens before lo already match. Only compare the unverified interval.
                if h[lo:mid] == prompt[lo:mid]:
                    lo = mid
                else:
                    hi = mid - 1
            agreed[b] = lo
        return agreed[b]

    def _slot_prefix(self, b: int, prompt: list[int], agreed: dict) -> int:
        """What of `prompt` slot b's cache serves (the caller holds slot_cv): the slot's whole held stream (the prompt
        and what it decoded) when this prompt continues it, else its turn checkpoint - the engine takes one at the
        last <|im_start|> of a prompt (the next request of the chat renders the history again, but not the reply it
        decoded or the assistant header), so a prompt that agrees with the held tokens up to there is that chat's
        next turn too (#2518: it was only found by the engine's own source search, after pick_slot had sent it to
        another slot and the request in that slot had overwritten the chat whose cache the next one needed)."""
        h = self.slot_held[b]
        if not h or (getattr(self, "nemochonk_engine", False) and str((getattr(self, "info", None) or {}).get("prefix_cache")) == "0"):
            return 0
        if len(h) < len(prompt) and prompt[:len(h)] == h:
            return len(h)
        if getattr(self, "nemochonk_engine", False):
            # A history can omit the empty thinking suffix of the last request.
            n = self.slot_turn[b]
            return n if 0 < n < len(prompt) and n <= len(h) and prompt[:n] == h[:n] else 0
        if (getattr(self, "info", None) or {}).get("lanes"):   # lanes: the engine rolls back up to 2,048 tokens
            lo = self._slot_agree(b, prompt, agreed)
            return lo if len(h) - lo <= 2048 and 2 * lo >= len(h) else 0
        if getattr(self, "inkling_engine", False):
            # the engine's prompt-end checkpoint (ink_serve.h prompt_ckpt_prefix): the previous prompt but its last token, or, with
            # --tail-role-token (effort_position "end", the app's default) and a prompt that ends with a level turn, the prompt up to the
            # token in front of that turn (#7241): the next request keeps the history, not the old level turn
            ck = self.slot_prompt[b]
            n = inkling_dialect.ckpt_position(ck, getattr(self, "tail_role_token", -1))
            if n >= 1 and len(prompt) > n and prompt[:n] == ck[:n]:
                return n
            return 0
        if self.TURN_ID not in h:
            return 0
        lo = self._slot_agree(b, prompt, agreed)
        last = len(h) - 1 - h[::-1].index(self.TURN_ID)
        if 0 < last < len(prompt) and last <= lo:
            return last
        # a branch: the same history with the last question replaced agrees with the held stream only up to an
        # EARLIER message boundary, where the engine may hold a checkpoint of this chat
        # (STRATA_CACHE_MESSAGE_BOUNDARY, prefixes of at least BRANCH_BOUNDARY_MIN tokens).  The engine finds that
        # source itself but copies it into the slot chosen here, so another chat's slot would be overwritten (#2518).
        i = min(lo, len(prompt) - 1, last - 1)
        if i < self.BRANCH_BOUNDARY_MIN:
            return 0
        window = h[self.BRANCH_BOUNDARY_MIN:i + 1]
        if self.TURN_ID not in window:
            return 0
        i -= window[::-1].index(self.TURN_ID)
        # a boundary every other held conversation shares as well (the system prompt and tools of one client) says
        # nothing about whose it is: the old order (an empty slot, then the least recent one) keeps all chats
        if not any(self._slot_agree(c, prompt, agreed) < i for c in range(self.batch) if c != b and self.slot_held[c]):
            return 0
        return i

    OWN_SLOT_WAIT_S = 5.0     # Inkling: a pass that continues a slot's request (a thinking budget's second pass) waits this long for that slot to be released

    def drafter_in_slot_zero(self) -> bool:
        """Inkling-2-Mini started with its DSpark or DFlash 2 drafter (Qwen and every other engine: never; their slot choice is untouched).
        Both run through the engine's one drafter path, which exists only in slot 0; since the 0.2.23 lineup Control names the default one
        "dflash2" (drafting.engine_info), and the check for "dspark" alone silently turned the slot-0 preference off."""
        return bool(getattr(self, "inkling_engine", False) and (getattr(self, "info", None) or {}).get("drafting") in ("dspark", "dflash2"))

    def pick_slot(self, prompt: list[int], patience_until: float | None = None) -> int | None:
        """A free slot for `prompt` (the caller holds slot_cv): the one whose held tokens are the longest start of the
        prompt (the engine then reads only the rest), else an empty one, else the one used longest ago - so the
        conversations other slots hold stay for their next turns.  None: every slot is busy."""
        if (patience_until is not None and time.monotonic() < patience_until
                and (getattr(self, "inkling_engine", False) or (getattr(self, "info", None) or {}).get("lanes"))):   # lanes: each slot holds its own text
            # a second pass of a request (the thinking budget's wrap-up: the prompt plus what the first pass wrote plus the wrap-up) arrives while
            # the first pass's slot is still being released: it waits for that slot, instead of taking the only free one (the chat's) and wiping it
            for b in range(self.batch):
                sp = self.slot_prompt[b]
                if self.slot_busy[b] and sp and len(prompt) > len(sp) and prompt[:len(sp)] == sp:
                    return None
        free = [b for b in self.slot_order if not self.slot_busy[b]]
        if not free:
            return None
        gs = getattr(self, "slot_gs", 0)
        if gs > 1:
            # pipelined groups of several slots: the engine keeps no idle slot below a busy one as a conversation cache
            # (its pad row writes the slot), so nothing is worth keeping free for a next turn.  A group's window spans
            # its slots up to its last busy one, so first fill a hole below a busy slot of the same group (it costs no
            # extra row), then follow the spreading order
            # (reported on #793: least-recently-used picks left leading holes, [_ B], that cost a whole row each)
            def fills_hole(b):
                g0 = b - b % gs
                return any(self.slot_busy[x] for x in range(b + 1, g0 + gs))
            return min(free, key=lambda b: (not fills_hole(b), self.slot_order.index(b)))
        agreed = {}
        held_prefix = lambda b: self._slot_prefix(b, prompt, agreed)
        best = max(free, key=held_prefix)
        # #7226: slot 0 holds a long chat and another slot is free: the drafter's preference gives way (the chat keeps its slot; the request takes an empty or the
        # least recently used slot below).  STRATA_INKLING_KEEP_CHATS=0 brings back the 0.2.22 rule.
        keep0 = getattr(self, "inkling_engine", False) and self._keeps_slot0_chat() and any(b != 0 for b in free)
        if self.drafter_in_slot_zero() and 0 in free and not keep0 and (best == 0 or held_prefix(best) < self.SLOT0_PREFIX_MAX):
            # the DSpark drafter exists only for slot 0 (the engine's spec step and tap ingest are slot 0 only), so a lone request drafts only there. Nothing
            # worth keeping (a held start of fewer than SLOT0_PREFIX_MAX tokens re-prefills in well under a second) beats slot 0; a real conversation keeps its slot
            return 0
        # without --batch-groups a held prefix of any length is taken, as before
        if held_prefix(best) >= (self.SLOT_PREFIX_MIN if self.slot_groups > 1 else 1):
            return best
        # with --batch-groups: the group with the fewest busy slots first, so the requests spread over the
        # pipeline's stages (two requests in one group leave the other stage idle); then empty, then least recent
        busy_in = {}
        for b in range(self.batch):
            if self.slot_busy[b]:
                busy_in[self.slot_group[b]] = busy_in.get(self.slot_group[b], 0) + 1
        return min(free, key=lambda b: (busy_in.get(self.slot_group[b], 0) if self.slot_groups > 1 else 0,
                                        bool(self.slot_held[b]),
                                        len(self.slot_held[b]) >= self.SIDE_REQUEST_MIN,
                                        self.slot_used[b]))

    def slots_view(self) -> list[dict]:
        """/metrics: each batch slot - idle (with the tokens it holds for a next turn), reading or decoding."""
        now, view = time.time(), []
        for b in range(self.batch):
            r = self.slot_live[b]
            if r is None:
                view.append({"slot": b, "state": "idle", "held_tokens": len(self.slot_held[b])})
                continue
            ft = r.get("first_token")
            view.append({"slot": b, "state": r["state"], "prompt_tokens": r["prompt_tokens"],
                         "prompt_read": r.get("prompt_read") if r["state"] == "reading" else None,
                         "generated": r["generated"], "elapsed_s": round(now - r["started"], 1),
                         "tok_s": round(r["generated"] / max(1e-6, now - ft), 1) if ft else None})
        return view

    def generate_dsv41_multi(self, ids, max_new, sampling, cancel, embeddings=None):
        """DeepSeek-V4.1-Flash-1214 `--parallel N` (READY ... multi=N): N conversations run at once in the engine.
        Every request has an `rid` in its GEN/GENI line; the engine tags its lines with it (T/PP/DONE/ERR <rid> ...),
        `_pump` routes them to the slot queue that owns the rid, and `STOP <rid>` ends only this request.  The server's
        slots cap how many requests run and feed /metrics; the engine itself picks the conversation for each prompt."""
        if not self.alive():
            raise EngineDied("the engine is unavailable; this request was not sent")
        bias_api.validate_request(sampling or {}, self, None)
        refuse_for_split(self, sampling or {})
        born = self.gen
        slot = rid = q = rid_map = None
        busy = claims = live_slots = used = held_slots = None
        done = sent = False
        self.last = {}
        self.progress, self.progress_ms, self.reused, self.prefill_tok_s_mean = None, 0, 0, None
        self.stat = {}
        deadline = getattr(cancel, "_strata_queue_deadline", None)
        beat = time.monotonic()
        while slot is None:
            if cancel.is_set():
                return
            if deadline is not None and time.monotonic() >= deadline:
                raise QueueWaitExpired("the inference queue wait deadline expired; retry later")
            if not self.alive() and not getattr(self, "starting", False):
                raise EngineDied("the engine stopped while this request waited; it was not sent")
            with self.slot_cv:
                for b in range(self.batch):
                    if not self.slot_busy[b]:
                        slot = b
                        self.slot_busy[b] = True
                        self.slot_claims.add(b)
                        busy, claims, live_slots, used, held_slots = (self.slot_busy, self.slot_claims,
                                                                      self.slot_live, self.slot_used,
                                                                      self.slot_held)
                        break
                if slot is None:
                    left = deadline - time.monotonic() if deadline is not None else 0.5
                    self.slot_cv.wait(timeout=min(0.5, max(0.0, left)))
            if slot is None:
                if time.monotonic() - beat >= 10.0:
                    beat = time.monotonic()
                    yield None
        try:
            if self.gen != born:
                raise EngineDied("the engine restarted while this request waited for it; it was not completed")
            sq = self.slot_q[slot]
            q = sq
            while not sq.empty():
                sq.get_nowait()
            with self.wlock:
                rid = self.__dict__.get("_dsv41_next_rid", 0) + 1
                self._dsv41_next_rid = rid
            rid_map = self._dsv41_rids
            rid_map[rid] = slot
            line = f"{int(max_new)}{self._gen_keys(sampling)} rid={rid}"
            if embeddings:
                head = f"GENI {line} {embeddings}"
            else:
                head = f"GEN {line}"
            now = time.time()
            live = {"slot": slot, "request_id": getattr(cancel, "_strata_request_id", None),
                    "state": "reading", "prompt_tokens": len(ids), "prompt_read": 0, "generated": 0,
                    "started": now, "first_token": None}
            with self.slot_cv:
                if slot < len(live_slots):
                    live_slots[slot] = live
                if slot < len(held_slots):
                    held_slots[slot] = []
                used[slot] = now
            self._send_for(born, f"{head} {','.join(str(int(t)) for t in ids)}")
            sent = True
            started = getattr(cancel, "_strata_queue_started", None)
            if started is not None:
                started()
            silence = float(self.silence_s or 0)
            pp_floor = float(getattr(self, "pp_floor_tok_s", PP_FLOOR_TOK_S) or PP_FLOOR_TOK_S)
            allow = silence + min(len(ids), PP_CHUNK_MAX) / pp_floor if silence > 0 else 0.0
            picture_s = float(getattr(self, "picture_allow_s", 0.0) or 0.0)
            if allow > 0 and picture_s > allow:
                allow = picture_s
            heard, beat, read_to = time.monotonic(), time.monotonic(), 0
            stall_s = ENGINE_STALL_S or 0.0
            stall_state: dict = {}
            err_text = None
            while True:
                wait = 10.0
                if allow > 0:
                    wait = min(wait, allow - (time.monotonic() - heard))
                    if wait <= 0:
                        done = True
                        raise self._silent(f"the engine said nothing for {time.monotonic() - heard:.0f} s during "
                                           "the request")
                try:
                    line = q.get(timeout=min(wait, 0.5))
                except queue.Empty:
                    if cancel.is_set():
                        return
                    if stall_s > 0:
                        try:
                            self._stall_check(heard, stall_state, stall_s)
                        except EngineSilent:
                            done = True
                            raise
                    if allow > 0 and time.monotonic() - heard >= allow:
                        continue
                    if time.monotonic() - beat >= 10.0:
                        beat = time.monotonic()
                        yield None
                    continue
                if line is None:
                    done = True
                    raise self._engine_died(born)
                heard = time.monotonic()
                beat = heard
                if stall_state:
                    stall_state.clear()
                if line.startswith("T "):
                    f = line.split()
                    if len(f) < 3:
                        continue
                    t = int(f[2])
                    allow = silence
                    if cancel.is_set():
                        return
                    if live["state"] != "decoding":
                        live["state"] = "decoding"
                        live["first_token"] = time.time()
                    live["generated"] += 1
                    yield t
                elif line.startswith("PP "):
                    f = line.split()
                    if len(f) >= 5 and f[1] == str(rid):
                        try:
                            done_i, total = int(f[2]), int(f[3])
                            self.progress, self.progress_ms = (done_i, total), float(f[4])
                            if len(f) >= 6:
                                self.prefill_tok_s_mean = float(f[5])
                            if len(f) >= 7 and f[6].lstrip("-").isdigit():
                                self.reused = int(f[6])
                            live["prompt_read"] = max(live.get("prompt_read") or 0, done_i)
                            rate = self.prefill_tok_s_mean or 0.0
                            chunk = done_i - read_to
                            read_to = done_i
                            if silence > 0 and rate > 0 and chunk > 0:
                                allow = max(silence, PP_SLACK * chunk / rate)
                        except ValueError:
                            pass
                    if cancel.is_set():
                        return
                    yield None
                elif line.startswith("DONE "):
                    f = line.split()
                    if len(f) >= 8 and f[1] == str(rid):
                        done = True
                        self._parse_done("DONE " + " ".join(f[2:]))
                        finish = self.last.get("finish")
                        if err_text is not None:
                            raise ValueError(self._err_message(err_text))
                        if finish == "nonfinite":
                            raise EngineNonFinite("the engine's logits became non-finite (#879)")
                        self._raise_if_closed_under(finish, cancel)
                        return
                elif line.startswith("ERR "):
                    f = line.split(maxsplit=2)
                    if len(f) >= 2 and f[1] == str(rid):
                        err_text = f[2].strip() if len(f) > 2 else ""
                        continue
                    self._raise_if_fatal_gpu(line)
                    done = True
                    raise ValueError(self._err_message(line[4:].strip()))
        finally:
            if slot is not None:
                if rid is not None and sent and not done:
                    if self.gen == born and self.alive() and self.proc is not None and self.can_stop:
                        try:
                            self._send_for(born, f"STOP {rid}")
                        except (EngineDied, EngineClosing):
                            pass
                    if q is not None:
                        wait_s = self.DRAIN_TIMEOUT_S
                        end = time.monotonic() + wait_s
                        confirmed = False
                        while self.gen == born:
                            left = end - time.monotonic()
                            if left <= 0:
                                break
                            try:
                                line = q.get(timeout=min(1.0, left))
                            except queue.Empty:
                                if not self.alive() and not getattr(self, "starting", False):
                                    break
                                continue
                            if line is None:
                                break
                            end = time.monotonic() + wait_s
                            if line.startswith("DONE "):
                                f = line.split()
                                if len(f) >= 8 and f[1] == str(rid):
                                    try:
                                        self._parse_done("DONE " + " ".join(f[2:]))
                                    except (IndexError, ValueError):
                                        pass
                                    confirmed = True
                                    done = True
                                    break
                        if not confirmed and self.gen == born and self.alive():
                            self._end_out_of_step(born, "the engine did not end a stopped --parallel request "
                                                        "(STOP <rid>) in time")
                if rid_map is not None and rid is not None:
                    rid_map.pop(rid, None)
                with self.slot_cv:
                    if slot < len(live_slots):
                        live_slots[slot] = None
                    if slot < len(busy):
                        busy[slot] = False
                    claims.discard(slot)
                    self.slot_releasing.discard(slot)
                    if slot < len(used):
                        used[slot] = time.time()
                    self.slot_cv.notify_all()

    def generate(self, ids, max_new, sampling, cancel, embeddings=None, prefill_only=False):
        """Yields token ids, and None as a heartbeat every 10 s while the engine is quiet (reading a long prompt):
        the HTTP layer turns it into an SSE comment, which keeps clients' watchdogs calm and notices a client that
        has gone.  A consumer that stops early (or `cancel`) makes the engine STOP, so it does not run to max_new."""
        if not self.alive():
            raise EngineDied("the engine is unavailable; this request was not sent")
        bias_api.validate_request(sampling or {}, self, None)
        refuse_for_split(self, sampling or {})
        if getattr(self, "dsv41_multi", 0) > 1:
            yield from self.generate_dsv41_multi(ids, max_new, sampling, cancel, embeddings)
            return
        if getattr(self, "batch", 0):
            yield from self.generate_batched(ids, max_new, sampling, cancel, embeddings)
            return
        self.progress, self.progress_ms, self.reused = None, 0, 0
        self.prefill_tok_s_mean = None
        self.stat = {}                   # Ling-3.2-Air: this request's STAT line (before its DONE)
        lines_q, stop_line = self.lines, "STOP\n"
        proc0 = self.proc                # the engine this request runs on (#5573: its STOP goes to it, never to a successor)
        # logprobs: the engine writes "LP <logprob> [id:logprob ...]" right after each "T <id>" (the same
        # flush), read here before the token is yielded, so whoever takes the token finds its line in
        # lp_lines.  Not asked for = the deque stays empty and nothing on this path changes.
        want_lp = top_logprobs(sampling or {}) is not None
        self.lp_lines = LPLines(cancel)
        carry = NO_LINE                  # a line read for a token's LP line, held until it is used
        # an image request takes the same sampling keys as text (#75: it used to decode greedily whatever was asked)
        head = f"GENI {int(max_new)}{self._gen_keys(sampling)} {embeddings}" if embeddings else \
            f"GEN {int(max_new)}{self._gen_keys(sampling)}"
        c = (sampling or {}).get(constrain.KEY) if self.supports_mask and not embeddings else None
        if c is not None:
            head += " mask=1"                               # the engine asks MQ before every window
        if prefill_only:                                 # split serving (serve/split.py): read the prompt, make no token
            if embeddings or int(max_new) != 0:
                raise ValueError("prefill_only is a text prompt and max_new 0")
            head = "GEN 0 prefill=1"
        id_text = ",".join(str(int(t)) for t in ids)      # (a bad id stays the request's own ValueError)
        line = f"{self._with_rid(head)} {id_text}\n"
        rid = self._rid_want                              # nothing is this request's before the engine repeated its id
        try:
            self.proc.stdin.write(line)
            self.proc.stdin.flush()
        except (OSError, ValueError, AttributeError, EngineDied):   # the pipe is gone: the engine died (not the client)
            if getattr(self, "closing", False):         # #6055: or close() closed it (a write then raises ValueError)
                raise EngineClosing("this instance is draining; retry against the next instance") from None
            raise self._engine_died(proc0) from None
        done = False
        # #481: how long the engine may stay silent from here.  Until the first line: the request's first prompt
        # chunk at the slowest prompt reading on top of silence_s; a PP line resets it to its own chunk's time.
        silence = float(self.silence_s or 0)
        pp_floor = float(getattr(self, "pp_floor_tok_s", PP_FLOOR_TOK_S) or PP_FLOOR_TOK_S)
        allow = silence + min(len(ids), PP_CHUNK_MAX) / pp_floor if silence > 0 else 0.0
        picture_s, self.picture_allow_s = float(getattr(self, "picture_allow_s", 0.0) or 0.0), 0.0    # #7043: the CPU picture reader's time, this request only
        if allow > 0 and picture_s > allow:
            allow = picture_s                          # (a larger engine_silence_s of the person's stays: it is already above)
        heard, read_to = time.monotonic(), 0
        beat = heard
        stall_s = ENGINE_STALL_S or 0.0
        stall_state: dict = {}
        try:
            while True:
                wait = 10.0
                if allow > 0:
                    wait = min(wait, allow - (time.monotonic() - heard))
                    if wait <= 0:
                        done = True                       # no STOP and no drain: nothing is listening
                        raise self._silent(f"the engine said nothing for {time.monotonic() - heard:.0f} s during "
                                           "the request")
                try:
                    if carry is not NO_LINE:              # the line read after a token for its LP line
                        line, carry = carry, NO_LINE
                    else:
                        line = lines_q.get(timeout=min(wait, 0.5))
                except queue.Empty:
                    if cancel.is_set():
                        return
                    if stall_s > 0:
                        try:
                            self._stall_check(heard, stall_state, stall_s)
                        except EngineSilent:
                            done = True                   # as above: nothing is listening
                            raise
                    if allow > 0 and time.monotonic() - heard >= allow:
                        continue                          # enforce the expired deadline before another heartbeat
                    if time.monotonic() - beat >= 10.0:
                        beat = time.monotonic()
                        yield None                        # polling cancellation does not add HTTP heartbeats
                    continue
                if line is None:
                    done = True
                    raise self._engine_died(proc0)
                heard = time.monotonic()                  # any line is output: T, PP, RESUME, INFO ...
                beat = heard
                if rid is not None:
                    if self._is_rid(line, rid):
                        rid = None
                    continue
                if stall_state:
                    stall_state.clear()
                    
                if line.startswith("MQ"):                           # serve/constrain.py: the mask for the next window
                    self._mask_reply(c, line)
                    continue

                if line.startswith("T "):
                    allow = silence
                    if cancel.is_set():
                        return
                    t = int(line[2:])
                    if c is not None:
                        c.feed(t)
                    if want_lp:
                        # the engine writes the token and its `LP` line in one flush, so the line is
                        # here now; an engine without logprobs leaves the next line a normal one
                        try:
                            carry = lines_q.get(timeout=0.5)
                        except queue.Empty:
                            carry = NO_LINE
                        if isinstance(carry, str) and carry.startswith("LP "):
                            self.lp_lines.append((t, carry))
                            carry = NO_LINE
                    yield t
                elif line.startswith("PP "):
                    f = line.split()
                    if len(f) >= 3 and f[1].isdigit() and f[2].isdigit():
                        self.progress = (int(f[1]), int(f[2]))             # prompt progress, one per chunk: also a heartbeat (the
                        self.progress_ms = float(f[3]) if len(f) >= 4 else 0.0
                        self.prefill_tok_s_mean = float(f[4]) if len(f) >= 5 else None
                        rate, chunk = self.prefill_tok_s_mean or 0.0, int(f[1]) - read_to
                        read_to = int(f[1])
                        if silence > 0 and rate > 0 and chunk > 0:   # #481: the next chunk, as long as this one
                            allow = max(silence, PP_SLACK * chunk / rate)
                    if cancel.is_set():                   # lines reset the 10 s wait, so without this a long prompt
                        return                            # would send no keep-alives at all)
                    yield None
                elif line.startswith("RESUME "):          # the reused tokens: the first chunk starts after them
                    try:
                        read_to = self.reused = int(line.split()[1])
                    except (IndexError, ValueError):
                        pass
                elif line.startswith("STAT "):             # Ling-3.2-Air: the lookahead hit rate, bytes per token, tok/s of the request (ling32_kind.parse_stat)
                    self.stat = (nemochonk_kind if getattr(self, "nemochonk_engine", False) else ling32_kind).parse_stat(line)
                elif line.startswith("DONE"):
                    self._parse_done(line)
                    done = True
                    if self.last.get("finish") == "nonfinite":   # #879
                        raise EngineNonFinite("the engine's logits became non-finite (#879)")
                    self._raise_if_closed_under(self.last.get("finish"), cancel)
                    return
                elif line.startswith("ERR"):
                    done = True
                    self._raise_if_fatal_gpu(line)
                    self._swallow_trailing_done(lines_q)  # an engine that ended the request on ERR may still print its DONE
                    raise ValueError(self._err_message(line[4:].strip()))
        finally:
            if not done:                                  # the consumer stopped early: stop the engine, drain to DONE
                # the engine can be ended or restarted on another thread meanwhile: Engine.close() closes stdin (a
                # write then raises ValueError) before it clears `proc` (None then) - the STOP has nobody to reach, and
                # the request's own outcome must not be replaced by that error
                proc = self.proc
                if proc is not proc0:        # #5573: a restart replaced the engine; a STOP would end its successor's request
                    proc = None
                if self.can_stop and proc is not None:
                    try:
                        proc.stdin.write(stop_line)
                        proc.stdin.flush()
                    except (OSError, ValueError):
                        pass
                # #481: never an untimed wait here - it holds the request FIFO, and an engine that lost step never
                # answers.  An engine that honours STOP gets the current allowance in all (a STOP during a prompt
                # chunk is seen after it); an older one runs on to max_new, so each line only has to come in time.
                heard = time.monotonic()
                while True:
                    left = allow - (time.monotonic() - heard) if allow > 0 else None
                    try:
                        if carry is not NO_LINE:          # read already, after the last token
                            line, carry = carry, NO_LINE
                        elif left is not None and left <= 0:
                            raise queue.Empty
                        else:
                            line = lines_q.get(timeout=left)
                    except queue.Empty:
                        raise self._silent("the engine did not finish the request after it was stopped (STOP) "
                                           f"within {allow:.0f} s") from None
                    if line is not None and line.startswith("MQ"):   # stopped: it still waits for an answer
                        self._mask_reply(None)
                        continue
                    if line is None or line.startswith("ERR"):
                        break
                    if line.startswith("STAT "):
                        self.stat = (nemochonk_kind if getattr(self, "nemochonk_engine", False) else ling32_kind).parse_stat(line)
                    if line.startswith("DONE"):
                        self._parse_done(line)
                        break
                    if not self.can_stop:
                        heard = time.monotonic()

    @staticmethod
    def _swallow_trailing_done(lines_q, wait: float = 0.3) -> None:
        """A request that ends on `ERR ...` is over, but an engine that also prints the request's `DONE` after it (the DeepSeek
        engine did, after its NaN stop) would hand that DONE to the NEXT request as its own: 0 tokens at once, and every answer
        after it one request late.  So a short wait for a trailing DONE (or ERR) of the same request, taken off the queue and
        dropped, before the request is reported failed and the FIFO released.  An engine that prints only the ERR costs the wait."""
        end = time.monotonic() + wait
        while True:
            left = end - time.monotonic()
            if left <= 0:
                return
            try:
                late = lines_q.get(timeout=left)
            except queue.Empty:
                return
            if late is None or late.startswith(("DONE", "ERR")):
                return

    def _activity(self) -> tuple[float, int] | None:
        """#1317: (CPU seconds, I/O bytes) the engine process has used so far, or None when they cannot be read."""
        try:
            import psutil
            pr = psutil.Process(self.proc.pid)
            t = pr.cpu_times()
            io = pr.io_counters()
            return (t.user + t.system, io.read_bytes + io.write_bytes)
        except Exception:  # noqa: BLE001 - psutil missing, the process gone, no permission: no reading
            return None

    def _stall_check(self, heard: float, state: dict, stall_s: float) -> None:
        """#1317: called while the engine is silent.  Takes a baseline soon after the last line, and at stall_s of silence
        compares: no CPU and no I/O in all that time -> the engine is ended (EngineSilent); work going on -> one warning."""
        age = time.monotonic() - heard
        if state.get("base") is None:
            state["base"] = self._activity()
            return
        if age < state.get("next", stall_s) or state["base"] is None:
            return
        now = self._activity()
        try:
            gpu_working = bool(self.gpu_busy()) if self.gpu_busy is not None else False
        except Exception:  # noqa: BLE001 - a telemetry hiccup must not decide anything
            gpu_working = False
        if now is not None and not gpu_working and engine_frozen(state["base"], now):
            raise self._silent(f"the engine said nothing for {age:.0f} s and used no CPU or disk in that time (frozen; "
                               "STRATA_ENGINE_STALL_S sets this, 0 = off)")
        if now is not None:   # working: look again after another window from here, and say so once
            state["base"], state["next"] = now, age + stall_s
            if not state.get("warned"):
                state["warned"] = True
                print(f"[strata] the engine has said nothing for {age:.0f} s but is still working; it is not ended (the "
                      "limit is engine_silence_s). If it is stuck, \"engine_silence_s\" can be set lower.", flush=True)
        else:
            state["next"] = float("inf")   # no reading (psutil missing): nothing to decide on

    def _silent(self, what: str) -> EngineSilent:
        """#481: end an engine that lost step with the server (its main thread waits for a command the server never
        sends), so the next request starts it again: killed now, its GPU and RAM go back with the process."""
        self.silent_note = ("The engine and the server lost step (issue #481; a very slow PC can raise "
                            "\"engine_silence_s\" in the config, 0 = wait forever). If it happens again, please add "
                            "the end of the engine log to github.com/Niko1221/Strata/issues/481.")
        self.ended = True                               # not alive from now: the next request restarts it
        proc = self.proc
        try:
            proc.kill()
            proc.wait(timeout=20)                       # restart() -> close() handles one that is still exiting
        except (OSError, AttributeError, subprocess.TimeoutExpired):
            pass
        return EngineSilent(f"{what}; the server ended the engine")

    def end_for_restart(self) -> None:
        """End the engine now and mark it ended, so the next request starts it again (#3961: a run that stopped without its end event left the two sides
        out of step; the restart is what puts them back)."""
        self.ended = True
        try:
            self.proc.kill()
            self.proc.wait(timeout=20)
        except (OSError, AttributeError, subprocess.TimeoutExpired):
            pass

    def session_file(self, action: str, path: str) -> dict:
        with self._exclusive_control():
            return self._session_file(action, path)

    def _session_file(self, action: str, path: str) -> dict:
        """Disk sessions: `SAVE <path>` / `RESTORE <path>` between requests (the caller holds the service FIFO).
        -> {"tokens", "bytes", "ms"}.  SessionRefused (kind, published) when the engine refused or failed the file and
        is still in step (`SERR <kind> <0|1> <reason>`).  Any line this exchange does not allow - an unknown or
        malformed one, a bare ERR, an answer with negative counts or a non-finite time - means the two sides lost
        step: the engine is ended (EngineDied) and the next request starts it again.  EngineDied also when it ended
        by itself (a restore transfer that failed after the device state changed ends it on purpose: FATAL), and
        EngineSilent (#481) when it printed nothing valid for engine_silence_s - a SESSION progress line (one per
        block of the file moved, at most 16 MiB) counts only when its numbers are.  `SWAIT <phase> <seconds>` announces
        a step that blocks in one call (a flush, the device transfer): until the next line the wait is that step's
        explicit allowance (at most SESSION_WAIT_MAX_S) when it is longer than engine_silence_s - no more, so a step
        that never ends is still ended."""
        if action not in ("save", "restore") or any(c in path for c in "\r\n\0"):
            raise ValueError("invalid session command")
        try:
            self.proc.stdin.write(f"{'SAVE' if action == 'save' else 'RESTORE'} {path}\n")
            self.proc.stdin.flush()
        except OSError:
            raise self._engine_died() from None
        silence = float(self.silence_s or 0)
        heard = time.monotonic()
        want = "SAVED" if action == "save" else "RESTORED"

        def out_of_step(line: str) -> EngineDied:
            self.ended = True                               # not alive from now: the next request restarts it
            try:
                self.proc.kill()
                self.proc.wait(timeout=20)
            except (OSError, AttributeError, subprocess.TimeoutExpired):
                pass
            return EngineDied(f"the engine answered a session {action} with {line.strip()[:200]!r}; "
                              "the server ended the engine")

        def count(s: str) -> int:
            if not s.isdigit():                             # no sign, no blank, no fraction
                raise ValueError
            return int(s)

        last_done = -1
        allow = 0.0                                         # the announced blocking step's allowance, seconds
        while True:
            limit = max(silence, allow)
            left = limit - (time.monotonic() - heard) if silence > 0 else None
            try:
                if left is not None and left <= 0:
                    raise queue.Empty
                line = self.lines.get(timeout=left)
            except queue.Empty:
                raise self._silent(f"the engine said nothing for {limit:.0f} s during a session {action}"
                                   + (f" (in a blocking step allowed {allow:.0f} s)" if allow > silence else "")) from None
            if line is None:
                raise self._engine_died()
            f = line.split()
            head = f[0] if f else ""
            if head == "SESSION":                          # a large file moving: progress, and a heartbeat
                try:
                    if len(f) != 3:
                        raise ValueError
                    done, total = count(f[1]), count(f[2])
                    if done > total or done < last_done:
                        raise ValueError
                except ValueError:
                    raise out_of_step(line) from None
                last_done = done
                heard, allow = time.monotonic(), 0.0
                continue
            if head == "SWAIT":                            # a blocking step starts: its bounded allowance
                try:
                    if len(f) != 3 or not f[1].isalpha() or not f[1].isascii():
                        raise ValueError
                    seconds = count(f[2])
                    if not 0 < seconds <= SESSION_WAIT_MAX_S:
                        raise ValueError
                except ValueError:
                    raise out_of_step(line) from None
                heard, allow = time.monotonic(), float(seconds)
                continue
            if head == "FATAL":
                raise EngineDied(line[6:].strip() or "the engine ended during a session restore")
            if head == "SERR":
                parts = line.rstrip("\r\n").split(" ", 3)
                if len(parts) != 4 or parts[1] not in SessionRefused.STATUS or parts[2] not in ("0", "1"):
                    raise out_of_step(line)
                raise SessionRefused(parts[1], parts[3].strip(), parts[2] == "1")
            if head == want:
                try:
                    if len(f) != 4:
                        raise ValueError
                    tokens, size, ms = count(f[1]), count(f[2]), float(f[3])
                    if not math.isfinite(ms) or ms < 0:
                        raise ValueError
                except ValueError:
                    raise out_of_step(line) from None
                return {"tokens": tokens, "bytes": size, "ms": ms}
            if head == "INFO" or head == "WARN":          # engine log lines may interleave; they are not answers
                heard = time.monotonic()
                continue
            raise out_of_step(line)

    def close(self):
        """End the engine process: STOP + QUIT first (the engine frees its memory itself - unpinning tens of GB can take
        a while; ENGINE_QUIT_WAIT_S), then terminate (ENGINE_TERM_WAIT_S), then kill (ENGINE_KILL_WAIT_S).  Raises
        EngineStuck when it still runs after all three."""
        self.closing = True
        if self.proc is None:
            return
        try:
            if self.proc.poll() is None:
                try:
                    # STOP first: a request still running ends at its next step instead of being waited for (the
                    # engine reads stdin on its own thread; QUIT behind a long answer would sit in its queue).
                    # #6055: marked first, so that request fails (EngineClosing) instead of ending as a reply
                    self.closing = True
                    self.proc.stdin.write("STOP\nQUIT\n")
                    self.proc.stdin.flush()
                    self.proc.stdin.close()  # Windows' detached stdin reader must see EOF before shutdown
                    quit_wait = getattr(self, "quit_wait_s", None)
                    self.proc.wait(timeout=quit_wait if quit_wait is not None else engine_quit_wait_s())
                except (OSError, ValueError, subprocess.TimeoutExpired):
                    self.proc.terminate()
                    self.proc.wait(timeout=ENGINE_TERM_WAIT_S)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            try:
                self.proc.wait(timeout=ENGINE_KILL_WAIT_S)
            except subprocess.TimeoutExpired:
                raise EngineStuck("Strata is still releasing GPU/RAM; retry unloading after it exits") from None
        except OSError:
            pass
        finally:
            if self.proc.poll() is not None:
                self._last_exit_code = self.proc.returncode
                if self.pump is not None and self.pump.ident is not None:   # a restart can stop before starting it
                    self.pump.join(timeout=2)
                try:
                    self.proc.stdin.close()             # buffered data may flush again after the engine has exited
                except OSError:
                    pass
                self.proc.stdout.close()
                if self.log not in (None, subprocess.DEVNULL):
                    self.log.close()
                self.proc = None
                self.ended = True
                self.progress, self.last = None, {}
                self.progress_ms, self.reused = 0, 0


IMAGE_URL_MAX = 32 << 20        # an image URL is read up to this (the web app attaches pictures of up to 20 MB)


def card_free_mib(index: int | None, amd: bool = False, intel: bool = False) -> int | None:
    """Free memory of one card in MiB, from the backend's reader (NVML, the amdgpu files; an Intel card, an integrated Intel GPU:
    what the system can still give it, #6448) through telemetry.free_vram_mib; None when it cannot be read (nothing is refused for that)."""
    try:
        from serve.telemetry import free_vram_mib
        return free_vram_mib(int(index or 0), amd=amd, intel=intel)
    except Exception:                                  # noqa: BLE001
        return None


class Vision:
    """The resident image encoder: `strata-vision` (llama.cpp mtmd + the mmproj file) reads `ENC <image> <out>`
    lines and writes each image's embeddings; results are cached by the image's hash, so a conversation that
    sends the same picture again (every turn, with most clients) encodes it once."""

    cache_batches = 0   # requests inside batch(): their encoded files stay until they copied them

    @staticmethod
    def work_dir() -> Path:
        """#480: the directory for the encoder's files.  The engine reads the embeddings file named in a `GENI` line
        and the encoder the output named in an `ENC <image> <out>` line, both split at spaces, so a space in the path
        (a %TEMP% under a user name with a space) broke every image.  The system temp directory is used while its path
        has no space, then the working directory, then the system drive's root; the plain temp directory is the last
        resort (the encoder's own files are then named relative to it, see `_start`)."""
        for parent in (None, Path.cwd(), Path(os.environ.get("SystemDrive", "C:") + os.sep)):
            try:
                d = Path(tempfile.mkdtemp(prefix="strata-vision-", dir=parent))
            except OSError:
                continue                                       # not writable, or no such drive
            if " " not in str(d):
                return d
            try:
                d.rmdir()                                      # just created, so still empty
            except OSError:
                pass
        return Path(tempfile.mkdtemp(prefix="strata-vision-"))

    def __init__(self, cfg: dict, log=None, env: dict | None = None, lazy: bool = False):
        args = self.reader_args(cfg)
        self.dir = self.work_dir()
        self.spawn = (args, log, env)                   # to start it again after an unload
        # AMD: the GPU reader (strata-vision-hip) has the CPU reader (strata-vision, same program, no GPU runtime) to
        # fall back on when it does not start; _start switches to it by itself
        # the NVIDIA reader (strata-vision) is the CPU reader too, without --gpu: a GPU reader that does not start, resident or on demand, reads on the
        # processor instead of ending the launch (owner, 2026-11-10); the person's image limit stays
        cpu = vision_reader.cpu_fallback(cfg, same_program=True)
        self.fallback = (self.reader_args(cpu), log, env) if cpu else None
        self.gpu_spawn, self.cpu_spawn = self.spawn, self.fallback   # an on-demand reader tries the GPU one again at every start
        self.on_cpu = False                             # the CPU reader is what runs (the GPU one did not start, or there was no room)
        self.cpu_only = not cfg.get("gpu")              # a CPU reader by choice: an on-demand start asks the expert cache for nothing
        self.cpu_note = None                            # why, in words for the person (strata_control/reader_room.py), when the card had no room
        self.reader = None                              # "own" (Strata's) or "mtmd" (llama.cpp's) from the READY line; None for an older reader
        self.proc = None
        self.stopped = True
        self.gpu_unloaded = False                       # True when strata-vision own reader processed UNLOAD (0 MiB VRAM, process alive for fast RELOAD)
        # Encoding and process lifecycle share this lock: CPU /tokenize may run beside engine generation, while
        # unload/restart must not close or replace the reader pipe under an active encode.
        self.lock = threading.RLock()
        self.cache: dict[str, tuple[Path, int]] = {}
        # #12048: configurable vision image cache bound (vision.cache_images, default 64) applied to both batch _trim_cache and direct encode().
        try:
            _ci = int(cfg.get("cache_images") or 64)
        except (TypeError, ValueError):
            _ci = 64
        self.cache_limit = max(64, _ci)
        self._evicted_keys: set[str] = set()
        self._last_evict_warn: float = 0.0
        # opt-in (the vision section's "elastic": true, with the config's "vram_elastic"): the encoder starts with the
        # first picture and stops after elastic_idle_s without one; while it runs, the engine's expert cache keeps
        # elastic_mib of VRAM free for it (Service._vision_up / _vision_idle_down)
        self.max_tokens = self.token_limit(cfg)
        self.elastic = cfg.get("elastic") is True
        # Active v0.2.47 elastic vision: release GPU Vision VRAM immediately after image encoding completes
        # (UNLOAD + expert re-promotion Host RAM -> GPU) unless Warm-Keep eligible; Flash-Next keeps idle timer.
        self.immediate_release = bool(cfg.get("_elastic_v0247"))
        self.cuda_device = cfg.get("cuda_device")
        # A resident CPU reader has its own serialized encoder process and never changes GPU memory.
        # GPU and elastic readers must still take the engine turn before encoding or changing residency.
        self.requires_engine_turn = bool(cfg.get("gpu")) or self.elastic
        self.elastic_mib = self.elastic_ask_mib(cfg, self.max_tokens)
        self.elastic_idle_s = float(cfg.get("elastic_idle_s") or 120)
        if not lazy and not self.elastic:
            try:
                self._start()
            except Exception:
                self.shutdown()
                raise

    # What a picture may become when the config does not say (setup writes the same numbers, setup.VISION): an old, hand-edited or migrated
    # config without vision.max_tokens left the reader unclamped, and #3690 saw one picture become 93,700 image tokens (I7).  A key that is
    # there is the person's: 0 means no limit, as before.
    DEFAULT_MAX_TOKENS = {"gpu": 1024, "cpu": 300}
    QWEN4_DEFAULT_MAX_TOKENS = 1024

    @staticmethod
    def elastic_ask_mib(cfg: dict, max_tokens: int) -> int:
        """The VRAM the expert cache keeps free for an elastic reader: the config's elastic_mib when the person set one;
        for active v0.2.47 elastic vision (_elastic_v0247), dynamic mmproj_mib + act(max_tokens) + 384 MiB (~1,537 MiB at
        1,024 tokens, scaling to 3,674 MiB at 16,384 tokens); for Flash-Next (untouched), max(2048, reader_needs_mib)."""
        if cfg.get("elastic_mib"):
            return int(cfg["elastic_mib"])
        if cfg.get("_elastic_v0247"):
            mmproj_mib = 870.0
            mp = cfg.get("mmproj")
            if mp:
                try:
                    sz = Path(str(mp)).stat().st_size
                    if sz > 0:
                        mmproj_mib = sz / 1048576.0
                except OSError:
                    pass
            limit = reader_room.READER_LIMIT_DEFAULT if max_tokens is None else int(max_tokens)
            if limit == 0:
                limit = reader_room.READER_LIMIT_LARGEST
            limit = min(max(limit, 256), reader_room.READER_LIMIT_LARGEST)
            act_mib = 283.0 + max(0, limit - reader_room.READER_LIMIT_DEFAULT) * (2612.0 - 283.0) / (
                reader_room.READER_LIMIT_LARGEST - reader_room.READER_LIMIT_DEFAULT
            )
            return max(1024, min(reader_room.READER_NEEDS_AT_LIMIT_MIB, math.ceil(mmproj_mib + act_mib + 384.0)))
        return max(2048, math.ceil(reader_room.reader_needs_mib(max_tokens)))

    @staticmethod
    def token_limit(cfg: dict, *, qwen4: bool | None = None) -> int:
        """The --max-tokens of a reader config: its image_token_budget (preferred, #11655) or max_tokens (compat alias),
        else the default of its kind (GPU 1024, CPU 300; Qwen4 A22: 1024 on both CPU and GPU). Note: this is the image
        encoding resolution budget, NOT output length."""
        is_q4 = bool(cfg.get("_qwen4")) if qwen4 is None else bool(qwen4)
        raw = cfg.get("image_token_budget")
        if raw is None:
            raw = cfg.get("max_tokens")
        if raw is not None:
            try:
                val = max(0, int(raw))
                if is_q4 and val == 300 and cfg.get("image_token_budget") is None and cfg.get("_upgrade_qwen4_300"):
                    return Vision.QWEN4_DEFAULT_MAX_TOKENS
                if 0 < val < 512:
                    print(f"[strata] vision: image token budget is {val} (vision.image_token_budget / vision.max_tokens "
                          "limits screenshot encoding resolution, not output length; low values degrade click grounding)",
                          flush=True)
                return val
            except (TypeError, ValueError):
                pass
        if is_q4:
            return Vision.QWEN4_DEFAULT_MAX_TOKENS
        return Vision.DEFAULT_MAX_TOKENS["gpu" if cfg.get("gpu") else "cpu"]

    # Cap CPU image encoding at ~70% of effective logical CPUs (respecting Linux affinity & cgroup quotas,
    # keeping >= 2 threads free on 4+ thread CPUs) and run the process below normal OS priority so large
    # ViT GEMMs never freeze Windows/Linux/macOS desktops across NVIDIA, AMD, Intel, or Apple Silicon.
    CPU_THREAD_FRACTION = 0.70
    _GPU_READER_NAMES = frozenset(("strata-vision-hip", "strata-vision-hip.exe", "strata-vision-sycl", "strata-vision-sycl.exe"))

    @staticmethod
    def _cgroup_cpu_quota(v2_path: str = "/sys/fs/cgroup/cpu.max",
                          v1_quota: str = "/sys/fs/cgroup/cpu/cpu.cfs_quota_us",
                          v1_period: str = "/sys/fs/cgroup/cpu/cpu.cfs_period_us") -> int | None:
        try:
            parts = Path(v2_path).read_text(encoding="utf-8").strip().split()
            if len(parts) == 2 and parts[0] != "max":
                q, p = int(parts[0]), int(parts[1])
                if q > 0 and p > 0:
                    return max(1, math.ceil(q / p))
        except (OSError, ValueError):
            pass
        try:
            q = int(Path(v1_quota).read_text(encoding="utf-8").strip())
            p = int(Path(v1_period).read_text(encoding="utf-8").strip())
            if q > 0 and p > 0:
                return max(1, math.ceil(q / p))
        except (OSError, ValueError):
            pass
        return None

    @staticmethod
    def effective_cpu_count() -> int:
        count = os.cpu_count() or 1
        getaff = getattr(os, "sched_getaffinity", None)
        if callable(getaff):
            try:
                aff = len(getaff(0))
                if aff > 0:
                    count = min(count, aff)
            except OSError:
                pass
        if sys.platform.startswith("linux"):
            quota = Vision._cgroup_cpu_quota()
            if quota is not None:
                count = min(count, quota)
        return max(1, int(count))

    @staticmethod
    def default_cpu_threads(cpus: int | None = None) -> int:
        n = int(cpus if cpus is not None else Vision.effective_cpu_count())
        if n <= 1:
            return 1
        if n <= 3:
            return max(1, n - 1)
        return max(1, min(n - 2, int(n * Vision.CPU_THREAD_FRACTION)))

    @classmethod
    def _is_cpu_args(cls, args: list) -> bool:
        if "--gpu" in args:
            return False
        exe_base = os.path.basename(str(args[0])).lower() if args else ""
        return exe_base not in cls._GPU_READER_NAMES

    @staticmethod
    def reader_args(cfg: dict) -> list:
        absolute = lambda p: os.path.abspath(p) if os.path.dirname(str(p)) else p   # the encoder runs in its own dir (#480)  # noqa: E731
        args = [absolute(cfg["exe"]), "--mmproj", absolute(cfg["mmproj"]), "--model", absolute(cfg["model"])]
        if cfg.get("gpu"):
            args.append("--gpu")
        threads = cfg.get("threads")
        if threads:
            args += ["--threads", str(threads)]
        elif not cfg.get("gpu"):
            args += ["--threads", str(Vision.default_cpu_threads())]
        limit = Vision.token_limit(cfg)
        if limit:
            args += ["--max-tokens", str(limit)]
        if cfg.get("min_tokens"):                       # #767: mtmd's image_min_tokens (a hand-edited key)
            args += ["--min-tokens", str(cfg["min_tokens"])]
        return args

    def _ensure_dir(self) -> bool:
        """#3370: a temp cleaner (Windows Storage Sense) removes the empty work folder while the encoder is unloaded; the next
        start then failed with WinError 267 for as long as the server lived.  Make it again; pictures cached in it are gone.
        True when it was made again: a reader that is running has its `cwd` in the removed folder (#5755), so it cannot see
        the files of the new one and has to be started again."""
        if not self.dir.is_dir():
            self.dir.mkdir(parents=True, exist_ok=True)
            self.cache.clear()
            return True
        return False

    def _start(self):
        """Start the reader.  When a GPU reader that has a CPU reader to fall back on does not start (the GPU runtime does not
        load, the card is not in its build, the card is busy), the CPU reader is started instead, for good, with one log line
        and no question."""
        try:
            self._start_gpu_reader()
        except (RuntimeError, OSError) as e:
            fallback = getattr(self, "fallback", None)
            if fallback is None:
                raise
            why = " ".join(str(e).split())[:240]
            again = " until it is idle" if getattr(self, "elastic", False) else ""
            self.cpu_note = self.no_room_note(e.room) if isinstance(e, VisionNoRoom) else self.not_started_note()
            print(f"[strata] the GPU picture reader did not start ({why}); pictures are read on the CPU{again}", flush=True)
            self.spawn, self.fallback, self.on_cpu = fallback, None, True
            self._start_reader()

    def _start_gpu_reader(self):
        """`_start_reader`, tried again when the start failed in the GPU context itself on a Linux Arm machine with shared memory (DGX Spark; see
        vision_reader.retry_gpu_start): a new spawn may start while less than CONTEXT_RETRY_BUDGET_S have passed since the first one started, at most CONTEXT_RETRIES
        times, CONTEXT_RETRY_WAIT_S apart.  Every other start, and the last failure, are `_start_reader`'s as before (the CPU reader follows in `_start`).
        STRATA_VIT_PROF=1 (the reader's diagnostic switch) prints the retry count and the time of a start that needed one."""
        args, log, _env = self.spawn
        retries = 0
        first = time.monotonic()                      # the first spawn's start: a new spawn may start only within vision_reader.CONTEXT_RETRY_BUDGET_S of it
        prof = bool(os.environ.get("STRATA_VIT_PROF"))
        while True:
            since = vision_log_size(log)
            try:
                res = self._start_reader()
                if prof and retries:
                    print(f"vit-prof: GPU reader started after {retries} retries, {time.monotonic() - first:.2f} s", flush=True)
                return res
            except (RuntimeError, OSError) as e:
                text = str(e) + chr(10) + vision_log_tail(log, since=since)
                if not vision_reader.retry_gpu_start(linux=sys.platform.startswith("linux"), arm=platform.machine().lower() in ("aarch64", "arm64"),
                                                     hip="hip" in Path(str(args[0])).name.lower(), text=text, retries_done=retries,
                                                     next_start_s=time.monotonic() - first + vision_reader.CONTEXT_RETRY_WAIT_S):
                    if prof and retries:
                        print(f"vit-prof: GPU reader did not start after {retries} retries, {time.monotonic() - first:.2f} s", flush=True)
                    raise
                retries += 1
                time.sleep(vision_reader.CONTEXT_RETRY_WAIT_S)

    def no_room_note(self, room) -> str:
        """The sentence for the person when the card had no room for the reader and the processor reads instead: which card (as nvidia-smi numbers it), what
        the reader needed, what is free now that it is gone."""
        amd, intel, visible = self.visible_cards()
        card = reader_room.physical_card(room.device, visible)
        need = reader_room.whole_need_mib(room.need_mib, getattr(self, "max_tokens", None))       # the reader's whole need at its limit, not the one allocation that failed
        free_mib = (card_free_mib(card, amd, intel=True) if intel else card_free_mib(card, amd)) if card is not None else None
        return reader_room.on_processor(card, need, free_mib)

    def not_started_note(self) -> str:
        """The sentence for the person when the GPU reader did not start for any other reason and the processor reads instead: the card it would have used
        (the first one it is shown), and where the reason is (the engine log, which is the reader's stderr)."""
        _amd, _intel, visible = self.visible_cards()
        card = None if sys.platform == "darwin" else reader_room.physical_card(0, visible)       # a Mac has no numbered cards
        return reader_room.not_started_on_processor(card, getattr(self.spawn[1], "name", None))

    def visible_cards(self):
        """(is it the AMD reader, is it the SYCL reader, the cards its environment shows it: HIP_VISIBLE_DEVICES /
        ZE_AFFINITY_MASK / CUDA_VISIBLE_DEVICES or None). The SYCL flag keeps the free-VRAM read on the Intel card,
        never the NVIDIA card NVML answers first (#9823)."""
        args, _log, env = self.spawn
        name = Path(str(args[0])).name.lower()
        amd = "hip" in name
        intel = "sycl" in name
        key = "HIP_VISIBLE_DEVICES" if amd else "ZE_AFFINITY_MASK" if intel else "CUDA_VISIBLE_DEVICES"
        return amd, intel, (env if env is not None else os.environ).get(key)

    def use_cpu(self) -> bool:
        """The next start is the CPU reader's (the card has no room for the GPU one): False when there is no CPU reader to use."""
        if self.fallback is None:
            return False
        self.spawn, self.fallback, self.on_cpu = self.fallback, None, True
        return True

    def _start_reader(self):
        args, log, env = self.spawn
        self._ensure_dir()
        # cwd is the encoder's directory: the ENC lines name the files relative to it (#480: no space in the line)
        since = vision_log_size(log)                      # this start's own lines of a log that earlier starts wrote to as well
        is_cpu = self._is_cpu_args(args)
        popen_kw: dict = {}
        spawn_env = env
        if is_cpu:
            if "--threads" in args:
                idx = args.index("--threads")
                cap = args[idx + 1] if idx + 1 < len(args) else str(self.default_cpu_threads())
            else:
                cap = str(self.default_cpu_threads())
            if spawn_env is not None or any(k not in os.environ for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")):
                spawn_env = dict(os.environ if spawn_env is None else spawn_env)
                for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
                    spawn_env.setdefault(var, cap)
            if os.name == "nt":
                popen_kw["creationflags"] = (
                    getattr(subprocess, "CREATE_NO_WINDOW", 0)
                    | getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0x00004000)
                )
        self.proc = popen("the image encoder", args, role="vision", stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=log or subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace", bufsize=1,
                          env=spawn_env, cwd=self.dir, **popen_kw)
        if is_cpu and os.name != "nt" and getattr(self.proc, "pid", None):
            try:
                os.setpriority(os.PRIO_PROCESS, self.proc.pid, 5)
            except (OSError, AttributeError, ValueError):
                pass
        strays: list[str] = []
        try:
            line = self._await_ready(VISION_READY_S, strays)
        except RuntimeError as e:                       # silent for VISION_READY_S: it was ended, and it is not left half-started
            self.proc, self.stopped = None, True
            if VISION_READY_S:
                raise RuntimeError(vision_start_error("", log, waited=VISION_READY_S, strays=strays, since=since)) from None
            raise RuntimeError(str(e)) from None
        if not line.startswith("READY"):
            proc, self.proc = self.proc, None
            self.stopped = True
            code = proc.poll() if hasattr(proc, "poll") else None   # an encoder that died by itself has its status already
            try:
                proc.kill()
                proc.wait(timeout=5)
            except (OSError, subprocess.TimeoutExpired):
                pass
            if code is None:
                code = getattr(proc, "returncode", None)
            message = vision_start_error(line, log, code, strays=strays, since=since)
            room = reader_room.find((line + chr(10) + chr(10).join(strays) + chr(10) + vision_log_tail(log, since=since)).splitlines())
            raise (VisionNoRoom(message, room) if room else RuntimeError(message))
        self.stopped = False
        # "READY <n_embd> <reader>": the reader that runs (own: Strata's; an older strata-vision says only "READY <n_embd>", or "mtmd" for llama.cpp's).
        # Since 0.2.16 strata-vision has no other reader to fall back on: a GPU reader that does not start is replaced by the CPU reader (_start).
        words = line.split()
        self.reader = words[2] if len(words) > 2 else None

    #: how long a reader that has already ended may still hold its output pipe open (a debugger attached to it, a child it started) before the start is
    #: judged: the pipe's end does not come, the process's end is what counts.
    READY_GRACE_S = 2.0
    #: lines kept from a reader's output before its answer (and written to the log): enough to see what it said, not a flood
    STRAY_KEEP = 20

    def _await_ready(self, timeout: float | None, strays: list) -> str:
        """The reader's answer to its start: "READY ..." or "ERR ..." (what strata-vision prints on stdout; everything else it says goes to stderr),
        or "" when it has ended.  Any other line on stdout is a stray line - a debugger a crashing reader started, a library's banner - and is not an
        answer: it is kept in `strays` (the last STRAY_KEEP), written to the log, and the wait goes on.  A reader that is only printing is never killed.
        The wait has ONE deadline of `timeout` s (None: for ever); on it the reader is killed and the read raises RuntimeError, as `_readline` does.  A
        reader whose process has ended while a debugger or a child still holds its pipe open counts as ended after READY_GRACE_S.  The thread that
        reads stops at the answer, so the encode answers that follow are never taken by it."""
        proc = self.proc
        got: queue.Queue = queue.Queue()

        def read():
            while True:
                try:
                    line = proc.stdout.readline()
                except (OSError, ValueError):           # killed under the read
                    line = ""
                got.put(line)
                if not line or line.startswith(("READY", "ERR")):
                    return

        threading.Thread(target=read, daemon=True).start()
        deadline = None if timeout is None else time.monotonic() + timeout
        ended_at = None
        said = 0
        while True:
            now = time.monotonic()
            if deadline is not None and now >= deadline:
                try:
                    proc.kill()
                except OSError:
                    pass
                raise RuntimeError(f"the vision encoder did not start: it said nothing for {timeout:.0f} s")
            try:
                line = got.get(timeout=0.25 if deadline is None else max(0.01, min(0.25, deadline - now)))
            except queue.Empty:
                code = proc.poll() if hasattr(proc, "poll") else None
                if code is not None:
                    ended_at = now if ended_at is None else ended_at
                    if now - ended_at >= self.READY_GRACE_S:
                        return ""
                continue
            if not line or line.startswith(("READY", "ERR")):
                return line
            stray = line.strip()
            if stray:
                strays.append(stray[:300])
                del strays[:-self.STRAY_KEEP]
                said += 1
                if said <= self.STRAY_KEEP:
                    print(f"[strata] the image encoder printed on its output, not an answer: {stray[:200]}", flush=True)

    def _readline(self, timeout: float, what: str) -> str:
        """One line from the encoder, waiting at most `timeout` s (#1317).  On a timeout the encoder is killed, so the
        next request starts a fresh one, and the read raises RuntimeError instead of holding the request turn."""
        proc = self.proc
        got: queue.Queue = queue.Queue()

        def read():
            try:
                got.put(proc.stdout.readline())
            except (OSError, ValueError):               # killed under the read
                got.put("")

        threading.Thread(target=read, daemon=True).start()
        try:
            return got.get(timeout=timeout)
        except queue.Empty:
            try:
                proc.kill()
            except OSError:
                pass
            raise RuntimeError(f"{what}: it said nothing for {timeout:.0f} s") from None

    def alive(self) -> bool:
        return self.proc is not None and not self.stopped and self.proc.poll() is None

    def unload(self):
        """Stop the encoder process (its VRAM or RAM goes back); the encoded images stay cached on disk."""
        self.close()
        self.stopped = True
        self.gpu_unloaded = False
        if self.elastic and self.on_cpu:                # the next start tries the card again
            self.spawn, self.fallback, self.on_cpu = self.gpu_spawn, self.cpu_spawn, False
            self.cpu_note = None

    def unload_gpu(self) -> bool:
        """Release GPU Vision VRAM immediately while keeping the own reader process alive (~5 ms UNLOAD) for fast ~200 ms RELOAD.
        Falls back cleanly to unload() (process exit) for older readers, CPU mode, or any protocol error."""
        with self.lock:
            if not self.alive():
                self.gpu_unloaded = False
                return True
            if self.reader == "own" and not self.on_cpu and not self.cpu_only:
                try:
                    self.proc.stdin.write("UNLOAD\n")
                    self.proc.stdin.flush()
                    reply = self._readline(30.0, "vision UNLOAD").strip()
                    if reply.startswith("OK"):
                        self.gpu_unloaded = True
                        return True
                except (OSError, RuntimeError, ValueError):
                    pass
            self.unload()
            return True

    def reload_gpu(self) -> bool:
        """Reload GPU Vision weights into VRAM after unload_gpu() via RELOAD (~200-300 ms, no process respawn).
        Falls back cleanly to restart() / CPU reader if the process died or GPU RELOAD fails (e.g. OOM)."""
        with self.lock:
            if not self.alive():
                self.gpu_unloaded = False
                self.restart()
                return True
            if not self.gpu_unloaded:
                return True
            try:
                self.proc.stdin.write("RELOAD\n")
                self.proc.stdin.flush()
                reply = self._readline(VISION_READY_S or 120.0, "vision RELOAD").strip()
                if reply.startswith("OK"):
                    self.gpu_unloaded = False
                    return True
                err_msg = reply or "vision RELOAD returned EOF"
            except (OSError, RuntimeError, ValueError) as e:
                err_msg = str(e)
            # GPU RELOAD failed (e.g. tight VRAM OOM): close GPU process and fall back to CPU reader cleanly
            self.close()
            self.stopped = True
            self.gpu_unloaded = False
            if self.use_cpu():
                print(f"[strata] the GPU picture reader RELOAD failed ({err_msg[:200]}); pictures are read on the CPU", flush=True)
                self._start_reader()
                return True
            raise RuntimeError(f"vision RELOAD failed: {err_msg}")

    def _cache_hit(self, key: str) -> bool:
        """#9271: a cached entry counts only while its .sve file still exists on disk; evict deleted files so the next encode re-reads."""
        entry = self.cache.get(key)
        if entry is None:
            return False
        if Path(entry[0]).is_file():
            return True
        self.cache.pop(key, None)
        return False

    def all_cached(self, sources: list, *, strict: bool = False) -> bool:
        """Every picture of `sources` was encoded already (a conversation sends its pictures with each turn): no reader has to run.
        `strict` checks every picture and reports an unreadable one instead of treating it as uncached, so an elastic reader is not started for it."""
        try:
            with self.lock:
                # Leave the missing path visible to encode(). A running reader still has the deleted cwd.
                if not self.dir.is_dir():
                    self.cache.clear()
                hits = (self._cache_hit(hashlib.sha256(self.normalize(src if isinstance(src, bytes) else self.load(src))).hexdigest()[:32])
                        for src in sources)
                return all(list(hits)) if strict else all(hits)
        except (ValueError, OSError):
            if strict:
                raise
            return False                                # encode() says what is wrong with it

    def restart(self):
        """Start the encoder again after an unload (or if it died); the cache of encoded images is kept."""
        with self.lock:
            if self.proc is not None:
                try:
                    self.proc.kill()
                except OSError:
                    pass
            self.proc = None
            self.stopped = True
            self._start()

    @staticmethod
    def load(source: str) -> bytes:
        if source.startswith("data:"):
            try:
                return base64.b64decode(source.split(",", 1)[1])
            except (IndexError, ValueError) as e:                # no comma, or not base64
                raise ValueError(f"the image's data: URL could not be read ({e})") from None
        if source.startswith(("http://", "https://")):
            return Vision.download(source)
        path = source[7:] if source.startswith("file://") else source
        # refused before anything looks at the path: file://host/share/x.png is \\host\share\x.png ("file://C:/x.png",
        # a drive, is a client's spelling of file:///C:/x.png)
        host = re.split(r"[/\\]", path, maxsplit=1)[0] if source.startswith("file://") else ""
        if network_path(path) or host and not re.fullmatch(r"[A-Za-z]:|localhost", host, re.IGNORECASE):
            raise ValueError("an image file must be on this computer: network paths (\\\\host\\share, //host/share, "
                             "file://host/...) are not read")
        if path and os.path.isfile(path):
            try:
                return Path(path).read_bytes()
            except OSError as e:
                raise ValueError(f"the image could not be read from {path} ({e})") from None
        raise ValueError("an image must be a data: URL, an http(s) URL or a local file path")

    @staticmethod
    def download(url: str) -> bytes:
        """An image URL's bytes, at most IMAGE_URL_MAX of them: the whole response was read, so a huge or endless one
        filled the memory.  One that cannot be read is a ValueError (a 400 that says so), not a dropped connection."""
        too_big = f"the image URL's file is over {IMAGE_URL_MAX >> 20} MiB"
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "strata"}), timeout=60) as r:
                size = r.headers.get("Content-Length") or ""
                if size.isdigit() and int(size) > IMAGE_URL_MAX:
                    raise ValueError(too_big)
                data = r.read(IMAGE_URL_MAX + 1)
        except (OSError, HTTPException) as e:
            raise ValueError(f"the image URL could not be read: {e}") from None
        if len(data) > IMAGE_URL_MAX:
            raise ValueError(too_big)
        return data

    @staticmethod
    def _jpeg_exif_rotated_fast(data: bytes) -> bool | None:
        """Pure-byte JPEG APP1/EXIF Orientation check (#1229): returns True/False when conclusive, or None on
        malformed/unusual headers or XMP metadata so callers fall back to Pillow's _exif_rotated."""
        n = len(data)
        if n < 4 or data[0] != 0xFF or data[1] != 0xD8:
            return None
        pos = 2
        saw_exif = False
        saw_xmp = False
        while pos < n:
            if data[pos] != 0xFF:
                return None
            while pos < n and data[pos] == 0xFF:
                pos += 1
            if pos >= n:
                return None
            marker = data[pos]
            pos += 1
            if marker in (0xDA, 0xD9):                   # SOS / EOI: if XMP was seen without EXIF Orientation, fall back to Pillow
                return None if saw_xmp else False
            if marker == 0x00:                           # byte-stuffing outside entropy stream: malformed
                return None
            if marker == 0x01 or 0xD0 <= marker <= 0xD8:
                continue
            if pos + 2 > n:
                return None
            seg_len = (data[pos] << 8) | data[pos + 1]
            if seg_len < 2 or pos + seg_len > n:
                return None
            seg_start = pos + 2
            seg_end = pos + seg_len
            pos = seg_end
            if marker == 0xE1:
                seg_size = seg_end - seg_start
                if seg_size >= 6 and data[seg_start:seg_start + 6] == b"Exif\x00\x00":
                    if saw_exif:                         # Pillow keeps only the first Exif APP1 segment
                        continue
                    saw_exif = True
                    tiff_start = seg_start + 6
                    tiff_len = seg_end - tiff_start
                    if tiff_len < 8:
                        return None
                    endian_bytes = data[tiff_start:tiff_start + 2]
                    if endian_bytes == b"II":
                        endian = "<"
                    elif endian_bytes == b"MM":
                        endian = ">"
                    else:
                        return None
                    magic, ifd0_off = struct.unpack_from(endian + "HI", data, tiff_start + 2)
                    if magic != 42 or ifd0_off < 8 or ifd0_off + 2 > tiff_len:
                        return None
                    ifd_pos = tiff_start + ifd0_off
                    (count,) = struct.unpack_from(endian + "H", data, ifd_pos)
                    entries_start = ifd_pos + 2
                    if count > 256 or entries_start + count * 12 > seg_end:
                        return None
                    for idx in range(count):
                        entry_off = entries_start + idx * 12
                        tag, typ, cnt = struct.unpack_from(endian + "HHI", data, entry_off)
                        if tag == 0x0112:                # EXIF Orientation (TIFF SHORT, count 1); takes precedence over XMP
                            if typ != 3 or cnt != 1:
                                return None
                            (val,) = struct.unpack_from(endian + "H", data, entry_off + 8)
                            return val not in (0, 1)
                elif seg_size >= 29 and data[seg_start:seg_start + 29] == b"http://ns.adobe.com/xap/1.0/\x00":
                    saw_xmp = True
        return None

    @staticmethod
    def _exif_rotated(data: bytes) -> bool:
        """A JPEG whose EXIF Orientation says it is stored turned (phones do this for portrait photos): the decoder
        (stb_image) ignores the tag.  False without Pillow, or when the tag is missing, 1 or unreadable (#1229)."""
        try:
            import io
            from PIL import Image
            with Image.open(io.BytesIO(data), formats=PICTURE_FORMATS) as im:
                return im.getexif().get(0x0112, 1) not in (None, 0, 1)
        except Exception:  # noqa: BLE001 - any failure leaves the image as it was sent
            return False

    @staticmethod
    def normalize(data: bytes, *, force: bool = False) -> bytes:
        """The formats strata-vision's decoder (stb_image) reads pass through; anything else is converted to PNG.
        A JPEG with an EXIF Orientation other than 1 is turned upright first (needs Pillow)."""
        jpeg = data[:3] == b"\xff\xd8\xff"
        if not force and jpeg:
            fast_rot = Vision._jpeg_exif_rotated_fast(data)
            if fast_rot is False or (fast_rot is None and not Vision._exif_rotated(data)):
                return data
        elif not force and (data[:8] == b"\x89PNG\r\n\x1a\n" or data[:2] == b"BM" or
                data[:6] in (b"GIF87a", b"GIF89a")):
            return data
        try:
            import io
            from PIL import Image
        except ImportError:
            if jpeg and not force:
                return data
            raise ValueError("this image format needs Pillow (python -m pip install pillow); JPEG, PNG, BMP and "
                             "GIF work without it") from None
        try:
            im = Image.open(io.BytesIO(data), formats=PICTURE_FORMATS)
            im.load()
            from PIL import ImageOps
            im = ImageOps.exif_transpose(im)             # the camera's orientation tag, applied (#1229)
        except Exception as e:
            raise ValueError(f"the image could not be read ({e})") from None
        if im.mode in ("RGBA", "LA", "P") and "transparency" in im.info or im.mode in ("RGBA", "LA"):
            im = im.convert("RGBA")
            bg = Image.new("RGB", im.size, (255, 255, 255))   # transparent areas become white, not black
            bg.paste(im, mask=im.split()[-1])
            im = bg
        elif im.mode != "RGB":
            im = im.convert("RGB")
        out = io.BytesIO()
        im.save(out, format="PNG")
        return out.getvalue()

    def _cache_bound(self) -> int:
        try:
            return max(1, int(getattr(self, "cache_limit", 64)))
        except (TypeError, ValueError):
            return 64

    def _note_evicted(self, key: str) -> None:
        evicted = getattr(self, "_evicted_keys", None)
        if evicted is None:
            evicted = self._evicted_keys = set()
        if len(evicted) >= 4096:
            evicted.clear()
        evicted.add(key)

    def _trim_cache(self):
        """The caller holds self.lock; keep at most self.cache_limit images (default 64, #12048) once no batch still needs their paths."""
        limit = self._cache_bound()
        while len(self.cache) > limit:
            old = next(iter(self.cache))
            self.cache.pop(old)[0].unlink(missing_ok=True)
            self._note_evicted(old)


    @contextlib.contextmanager
    def retain_cache(self):
        """Keep cached images across preparation phases without holding the encoder lock."""
        with self.lock:
            self.cache_batches += 1
        try:
            yield
        finally:
            with self.lock:
                self.cache_batches -= 1
                if not self.cache_batches:
                    self._trim_cache()


    @contextlib.contextmanager
    def batch(self):
        """Keep encoded files until a request has copied them.  Acquire the service FIFO before this lock."""
        with self.lock, self.retain_cache():
            yield


    def encode_all(self, sources: list, cancel=None) -> list[tuple[Path, int]]:
        """encode() for every image of one request: the files of this request's earlier images are never evicted to
        make room for a later one (#1072: with more than 64 unique images the first was deleted before the request
        had read it).  `cancel` (#1999): a request whose client left does not encode its next pictures."""
        out: list[tuple[Path, int]] = []
        for src in sources:
            if cancel is not None and cancel.is_set():
                raise ClientGone()
            out.append(self.encode(src, keep=[p for p, _ in out]))
        return out

    def encode(self, source: str | bytes, keep=()) -> tuple[Path, int]:
        """-> (embeddings file, number of image tokens).  `source`: what load() reads, or the image's bytes.
        `keep`: files the caller still needs (never evicted by this call)."""
        data = self.normalize(source if isinstance(source, bytes) else self.load(source))
        key = hashlib.sha256(data).hexdigest()[:32]
        with self.lock:
            if self._ensure_dir() and self.alive():
                self.restart()              # #5755: that reader's cwd is the removed folder, so the file written below is
                                            # invisible to it and every picture would fail until the server is restarted
            if key in self.cache:
                cached = self.cache[key]
                if Path(cached[0]).is_file():
                    self.cache[key] = self.cache.pop(key)                  # most recently used last
                    return cached
                self.cache.pop(key, None)                                  # #9271: cached file was deleted; re-encode
            if self.proc is None or self.proc.stdin is None:           # an elastic encoder not started yet, or one that was unloaded
                raise ValueError("the picture reader is not running")
            evicted = getattr(self, "_evicted_keys", None)
            if evicted and key in evicted:
                evicted.discard(key)
                now_m = time.monotonic()
                if now_m - float(getattr(self, "_last_evict_warn", 0.0)) >= 60.0:
                    self._last_evict_warn = now_m
                    print(f"[strata] images: re-encoding a previously evicted image (vision cache limit={self._cache_bound()}); "
                          'raise "vision": {"cache_images": 256} in your run config to avoid re-encoding in long sessions', flush=True)
            img, out = self.dir / f"{key}.img", self.dir / f"{key}.sve"
            img.write_bytes(data)
            try:
                self.proc.stdin.write(f"ENC {img.name} {out.name}\n")      # relative to the encoder's cwd (#480)
                self.proc.stdin.flush()
                try:
                    line = self._readline(VISION_ENCODE_S, "the image could not be read").strip()
                    if line.startswith("ERR cannot read the image"):
                        converted = self.normalize(data, force=True)
                        if converted != data:
                            img.write_bytes(converted)
                            self.proc.stdin.write(f"ENC {img.name} {out.name}\n")
                            self.proc.stdin.flush()
                            line = self._readline(VISION_ENCODE_S, "the image could not be read").strip()
                except RuntimeError as e:                 # silent for VISION_ENCODE_S: the encoder was ended (#1317)
                    self.stopped = True                   # alive() is False, so the next request starts it again
                    raise ValueError(str(e)) from None
            finally:                                                   # #352: also when the encoder's pipe is gone
                img.unlink(missing_ok=True)
            if not line.startswith("OK"):
                raise ValueError("the image could not be read: " + (line[4:] if line.startswith("ERR") else
                                                                     "the vision encoder stopped"))
            self.cache[key] = (out, int(line.split()[1]))
            self.warn_if_over_limit(self.cache[key][1])
            if not self.cache_batches:
                held = {str(p) for p in keep} | {str(out)}
                limit = self._cache_bound()
                for old in list(self.cache):                           # oldest first, but never one still in use
                    if len(self.cache) <= limit:
                        break
                    if str(self.cache[old][0]) not in held:
                        self.cache.pop(old)[0].unlink(missing_ok=True)
                        self._note_evicted(old)
            return self.cache[key]

    def warn_if_over_limit(self, tokens: int) -> None:
        """I7: one picture that became more than 4 times the limit is logged with the numbers, so the next report has them (the reader's own
        stderr has the warm-up line).  A reader built before the limit was enforced inside it (strata-vision refuses these now) still lets them by."""
        limit = getattr(self, "max_tokens", 0)
        if limit and tokens > 4 * limit:
            print(f"[strata] images: one picture became {tokens} image tokens, more than 4 times the limit of {limit} (vision.max_tokens); "
                  "the picture reader is not applying its limit. Update the engine, and send the line 'strata-vision: warmed up at N image "
                  "tokens' from the reader's log with the report", flush=True)

    def close(self):
        with self.lock:
            proc, self.proc = self.proc, None
            if proc is None:
                self.stopped = True
                return
            try:
                proc.stdin.write("QUIT\n")
                proc.stdin.flush()
                proc.wait(timeout=10)
            except Exception:
                try:
                    proc.kill()
                except OSError:
                    pass
                try:
                    proc.wait(timeout=10)
                except (OSError, subprocess.TimeoutExpired):
                    pass
        for pipe in (proc.stdin, proc.stdout):
            if pipe is not None:
                try:
                    pipe.close()
                except OSError:                         # the reader died first: its pipe is already broken, and a stop is not a failure
                    pass
        self.stopped = True

    def shutdown(self):
        """#914: close() for good: the server ends, so the encoder's directory (one ~10 MB .sve per image, on a tmpfs
        /tmp that is RAM) goes with it instead of piling up with every start.  unload() keeps it for the restart."""
        with self.lock:
            self.close()
            shutil.rmtree(self.dir, ignore_errors=True)


class MuseVision(Vision):
    load = staticmethod(muse_vision.inline)
    normalize = staticmethod(muse_vision.rgb)


def effort_end_args(cfg: dict, exe: str, tok) -> list[str] | None:
    """#458 (opt-in): the engine arguments for "effort_position": "end" - the id of "system" as --tail-role-token, so
    the engine checkpoints in front of the trailing effort turn - or None when the config leaves it at the top (the
    default) or the engine is too old for it (said once; the prompt stays the default one).  ValueError for a value
    other than "start" / "end"."""
    pos = cfg.get("effort_position", "start")
    if pos not in ("start", "end"):
        raise ValueError(f'"effort_position" must be "start" (the default) or "end", not {pos!r}')
    if pos == "start":
        return None
    q4 = qwen4_kind.is_qwen4(cfg)
    if q4:
        # #10031: the app sets effort_position=end on every Load; keep Qwen4's trained header unless explicitly opted in on GGUF main engine
        from strata_control import qwen4_family as _q4f
        if ((cfg.get("env") or {}).get("STRATA_Q4_TAIL_EFFORT") != "1" or
                "--native-dense-gguf" not in (cfg.get("args") or []) or
                _q4f.program_of(exe) == _q4f.STRATA_PROGRAM):
            return None
    if cfg.get("arch") == "hy4-flash":           # the Hy4-Flash GGUF engine (inside the Strata engine, which does know the flag) has no trailing effort turn: the level stays where its template puts it
        return None
    try:
        with open(engine_binary(exe, cfg), "rb") as f:
            known = b"--tail-role-token" in f.read()
    except OSError:
        known = False
    if inkling_kind.is_inkling_exe(exe):         # #7241: the thinking level of Inkling-2-Mini at the end of the prompt, its own system turn
        role = tok.encode(inkling_dialect.TAIL_ROLE_TEXT, parse_special=True)
        if not known or len(role) != 1:
            print("[strata] effort_position \"end\" for Inkling-2-Mini needs an Inkling engine that keeps a checkpoint in front of the trailing "
                  "level turn (--tail-role-token); this engine has none, so the thinking level stays at the top of the prompt", flush=True)
            return None
        print("[strata] effort_position end: the thinking level of a request that is not the default goes right before the answer, so changing "
              "it keeps the cached conversation (the level then blends with the default one: it is not the same answer as at the top)", flush=True)
        return ["--tail-role-token", str(role[0])]
    role = tok.encode("system", parse_special=True)
    if not known or len(role) != 1:
        print("[strata] effort_position \"end\" needs engine 0.1.39 or newer (--tail-role-token): the reasoning "
              "effort stays at the top of the prompt", flush=True)
        return None
    if q4:
        print("[strata] Qwen4: the effort moves to the end of long text prompts. This can change answers.", flush=True)
    else:
        print("[strata] effort_position end: a request's non-default reasoning effort goes right before the answer, so "
              "changing it keeps the cached conversation", flush=True)
    return ["--tail-role-token", str(role[0])]


def loop_think_id_args(cfg: dict, exe: str | None, tok) -> list[str]:
    """Opt-in looped-adapter thinking-tag wiring for ``--loop-cd-thinking`` and per-request ``loop_cd_thinking``.

    When ``--loop-adapter`` (or ``"loop_cd_thinking": true``) is configured and ``--loop-cd-think-ids`` is not already
    present, encode ``<think>`` and ``</think>`` with the loaded tokenizer and pass ``--loop-cd-think-ids START END``
    when the engine binary supports it.  Also passes ``--loop-cd-thinking`` when ``"loop_cd_thinking": true`` is set
    in the run config.
    """
    raw_args = [str(x) for x in (cfg.get("args") or [])] + [str(x) for x in (cfg.get("user_args") or [])]
    cfg_cd_think = cfg.get("loop_cd_thinking")
    if cfg_cd_think is not None and not isinstance(cfg_cd_think, bool):
        raise ValueError(f'"loop_cd_thinking" must be true or false, not {cfg_cd_think!r}')
    if "--loop-adapter" not in raw_args and "--loop-cd-thinking" not in raw_args and cfg_cd_think is not True:
        return []
    known_ids = False
    known_flag = False
    if exe:
        try:
            with open(engine_binary(exe, cfg), "rb") as f:
                blob = f.read()
            known_ids = b"--loop-cd-think-ids" in blob
            known_flag = b"--loop-cd-thinking" in blob
        except OSError:
            pass
    out: list[str] = []
    if cfg_cd_think is True and "--loop-cd-thinking" not in raw_args:
        if known_flag:
            out.append("--loop-cd-thinking")
        else:
            print("[strata] loop_cd_thinking: this engine binary does not support --loop-cd-thinking; ignoring config key",
                  flush=True)
    if "--loop-cd-think-ids" not in raw_args and known_ids and tok is not None:
        try:
            ts = tok.encode("<think>", parse_special=True)
            te = tok.encode("</think>", parse_special=True)
        except Exception:  # noqa: BLE001
            ts, te = (), ()
        if (len(ts) == 1 and len(te) == 1 and isinstance(ts[0], int) and isinstance(te[0], int)
                and ts[0] >= 0 and te[0] >= 0 and ts[0] != te[0]):
            out.extend(["--loop-cd-think-ids", str(ts[0]), str(te[0])])
    return out


def apply_ready_timeout(cfg: dict) -> None:
    """The config's "engine_ready_s": how long a start may take before READY (default ENGINE_READY_S, 900).  A model of 300+ GB read
    from a slow disk needs more.  ValueError for anything but a number > 0."""
    global ENGINE_READY_S
    v = cfg.get("engine_ready_s")
    if v is None:
        if nemochonk_kind.is_nemochonk(cfg) and ENGINE_READY_S is not None and "STRATA_ENGINE_READY_S" not in os.environ:
            ENGINE_READY_S = max(ENGINE_READY_S, nemochonk_kind.READY_WINDOW_S)     # a tiered NemoChonk start fills its expert store before READY (a 47 GiB pack off a slow disk takes minutes)
        if ling32_kind.is_ling32(cfg) and ENGINE_READY_S is not None and "STRATA_ENGINE_READY_S" not in os.environ:
            ENGINE_READY_S = max(ENGINE_READY_S, ling32_kind.READY_WINDOW_S)     # a tiered Ling start fills its expert store before READY (1-2 minutes in Mode A, longer in B and C)
        if dsv41_kind.is_dsv41(cfg) and ENGINE_READY_S is not None and "STRATA_ENGINE_READY_S" not in os.environ:
            ENGINE_READY_S = max(ENGINE_READY_S, dsv41_kind.READY_WINDOW_S)
        return
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not v > 0:
        raise ValueError(f'"engine_ready_s" must be a number of seconds above 0, not {v!r}')
    ENGINE_READY_S = float(v)


_CARD_CLASS: list = []


def drafting_card_class() -> str:
    """The class of this computer's graphics card for the drafter table (strata_control/drafting.py), looked up once."""
    if not _CARD_CLASS:
        archs: list[str] = []
        try:
            from strata_control import engine_component
            archs = list(engine_component.cuda_archs_present()) + list(engine_component.hip_archs_present())
        except Exception:                                    # noqa: BLE001 - an unknown card is the "other" class, never an error
            pass
        _CARD_CLASS.append(drafting.card_class(archs))
    return _CARD_CLASS[0]


def drafting_vram_mib(cfg: dict, backend: str | None, archs) -> float | None:
    """MiB of graphics memory of the ONE card DFlash2 would run on, for the drafter's confidence (drafting.expected_slots); None for several cards, a
    chip that shares the computer's memory (Strix Halo, the Spark: their experts are all "resident") or a card the driver does not answer for."""
    try:
        gl = gpu_list(cfg)
        arch = str((list(archs or [""]) or [""])[0]).lower()
        if len(gl) > 1 or arch in HIP_IGPU_ARCHS or arch == "sm_121":
            return None
        if backend == "sycl":                                # Intel Arc: an iGPU that shares the computer's memory counts as "not known" (Auto then starts plain, qwen4_fit.mtp_auto_off_build)
            from serve.telemetry import gpu_reader
            g = gpu_reader((gl or [0])[0], amd=False, intel=True)   # the Arc, never the NVIDIA card that answers NVML first (#9823)
            if g.ok() and (g.read() or {}).get("unified"):
                return None
        got = gpu_vram_mib(gl or [0], hip=(backend == "hip"), intel=(backend == "sycl"))
        return float(next(iter(got.values()))) if got else None
    except Exception:                                        # noqa: BLE001 - an unreadable card keeps the plain 0.35, never stops a start
        return None


def mtp_retry_args(cfg: dict, exe: str | None, extra: list[str] | None = None) -> list[str] | None:
    """The arguments to start again with when an Auto start that picked DFlash2 ends before the engine is ready: the same start with the MTP (or no drafter, when
    the MTP layer is not on this computer). None when there is nothing to retry: the person named DFlash2 themselves (that start fails with its reason, as it
    should), the choice was not DFlash2, or the MTP arguments are the same. Builds the arguments without any line or note (engine_args announce=False)."""
    if hy4_kind.is_hy4(cfg) or inkling_kind.is_inkling(cfg) or ling32_kind.is_ling32(cfg) or nemochonk_kind.is_nemochonk(cfg) or muse_kind.is_muse(cfg) or dsv41_kind.is_dsv41(cfg):
        return None
    if drafting.normalize(cfg.get("drafting")) != "auto" or "args" not in cfg or drafting.q4_lite_draft_mode(cfg) == "dflash2":
        return None
    try:
        first = engine_args(cfg, exe, announce=False)
        if "--draft" not in first or first[first.index("--draft") + 1:first.index("--draft") + 2] != ["dflash2"]:
            return None
        alt = engine_args({**cfg, "drafting": "mtp"}, exe, announce=False) + list(extra or [])
    except Exception:                                  # noqa: BLE001 - a retry that cannot be worked out is no retry
        return None
    return alt if alt != first + list(extra or []) else None


def nodraft_retry_args(cfg: dict, exe: str | None, extra: list[str] | None = None) -> list[str] | None:
    """The arguments to start again with when an Auto start ends before the engine is ready because a card ran out of memory: the same start with no drafter
    (the draft layer and DFlash2's buffers are the biggest optional part on a card that is short), never the MTP in place of DFlash2.  None when the drafting
    was not Auto (the person named a drafter: that start fails with the engine's reason), when the first start has no drafter anyway, or when nothing differs."""
    if hy4_kind.is_hy4(cfg) or inkling_kind.is_inkling(cfg) or ling32_kind.is_ling32(cfg) or nemochonk_kind.is_nemochonk(cfg) or muse_kind.is_muse(cfg) or dsv41_kind.is_dsv41(cfg):
        return None
    is_q4 = qwen4_kind.is_qwen4(cfg)
    auto_ok = drafting.normalize(cfg.get("drafting")) == "auto" or (is_q4 and qwen4_kind.mtp_auto_asked(cfg))
    if not auto_ok or "args" not in cfg or drafting.q4_lite_draft_mode(cfg) == "dflash2":
        return None
    try:
        first = engine_args(cfg, exe, announce=False)
        if "--draft" not in first and "--mtp" not in first:
            return None
        off_cfg = {**cfg, "drafting": "off"}
        if is_q4:
            from strata_control import qwen4_family
            off_cfg["mtp"] = False
            off_cfg[qwen4_family.MTP_MODE_KEY] = "off"
        alt = engine_args(off_cfg, exe, announce=False) + list(extra or [])
    except Exception:                                  # noqa: BLE001 - a retry that cannot be worked out is no retry
        return None
    return alt if alt != first + list(extra or []) else None


def engine_args(cfg: dict, exe: str | None = None, *, announce: bool = True) -> list[str]:
    """The engine's arguments: the config's, and with several GPUs the layer split across them ("layer_split" in the
    config: "auto" by default, or the first layer of each later GPU's share, e.g. "18" or "16,32"; see
    layer_split_value). `exe` is the engine program that will start: the drafter's flags follow what that program takes
    (strata_control/drafting.py engine_form). `announce=False` builds the arguments without the "[strata] drafting" lines
    and without leaving a note for the next engine start (the retry arguments of mtp_retry_args)."""
    if qwen4_kind.needs_move_before_start(cfg):        # 0.2.34: a config that still names strata-q4-lite is moved before the start (main below); it never starts that program (a split leg neither)
        raise SystemExit("[strata] " + qwen4_kind.MOVE_FAILED_LINE.format(note="Run strata models move-to-main for it, then start it again."))
    if qwen4_kind.is_qwen4(cfg) and not cfg.get(qwen4_kind.SPLIT_MARK):    # Qwen4-35B-A3B runs on the Strata engine program: the generic start, then its sidecar / Loop / picture flags (serve/qwen4_kind.py)
        raw_cfg_args = [str(a) for a in (cfg.get("args") or [])]
        cfg_spec = raw_cfg_args[raw_cfg_args.index("--spec") + 1] if "--spec" in raw_cfg_args[:-1] else None
        args = qwen4_kind.extra_args(cfg, engine_args(qwen4_kind.split_config(cfg), exe, announce=announce), exe, announce=announce)
        if "--mtp" in args and "--spec-min-p" in args:
            # The Qwen4 sidecar supplies its default after user_args were applied. Restore only this explicit choice;
            # the sidecar's availability and the other drafter choices remain authoritative.
            choices = [g for g in user_args.groups(user_args.capture(cfg)) if user_args.flag_of(g) == "--spec-min-p" and len(g) == 2]
            if choices:
                args = user_args.merge(args, choices[-1])
        final_spec = args[args.index("--spec") + 1] if "--spec" in args[:-1] else None
        if announce and cfg_spec is not None and final_spec is not None and cfg_spec != final_spec:
            # #10626: make derived --spec precedence visible in server.log so hand-edits to args aren't silently dropped.
            src = (f"drafting={cfg.get('drafting')}" if "--draft" in args
                   else (f"qwen4_mtp_spec={cfg.get('qwen4_mtp_spec')}" if cfg.get("qwen4_mtp_spec") is not None else "drafting"))
            print(f"[strata] note: config args has --spec {cfg_spec}, overridden to --spec {final_spec} by {src} "
                  "(set --spec in user_args or via `strata launch --set spec=...` to pin it)", flush=True)
        return args
    if hy4_kind.is_hy4(cfg):                     # the Hy4-Flash engine takes none of the Flash-Next flags below (serve/hy4_kind.py)
        hy_args = hy4_kind.engine_args(cfg, exe, announce=announce)
        if cfg.get("arch") == "hy4-flash" and str(cfg.get("backend") or "cuda").strip().lower() == "cuda":
            engine_exe = exe or cfg.get("exe")
            hy_args = conversation_cache_budget_args(hy_args, engine_exe, announce, cwd=cfg.get("cwd"), min_mib=0)
            hy_args = conversation_cache_min_tokens_args(hy_args, engine_exe)
        return hy_args
    if inkling_kind.is_inkling(cfg):             # the Inkling-2-Mini engine takes its own flags (serve/inkling_kind.py)
        return inkling_kind.engine_args(cfg, exe, announce=announce)
    if ling32_kind.is_ling32(cfg):               # the Ling-3.2-Air engine takes its own flags (serve/ling32_kind.py)
        return ling32_kind.engine_args(cfg, exe, announce=announce)
    if nemochonk_kind.is_nemochonk(cfg):         # the NemoChonk-Nano-95B-A7B engine takes its own flags (serve/nemochonk_kind.py)
        return nemochonk_kind.engine_args(cfg, exe, announce=announce)
    if muse_kind.is_muse(cfg):                   # the Muse Glimmer engine takes its own flags (serve/muse_kind.py)
        return muse_kind.engine_args(cfg, exe, announce=announce)
    if dsv41_kind.is_dsv41(cfg):                 # DeepSeek-V4.1-Flash-1214 direct-GGUF engine takes its own flags (serve/dsv41_kind.py)
        return dsv41_kind.engine_args(cfg, exe, announce=announce)
    args = list(cfg["args"])
    # "user_args" (strata_control/user_args.py): the options the person set by hand, over the generated ones at every start,
    # so a setup run or the app rewriting "args" cannot undo them (#3216 #3215 #3270)
    # #6203: the options of "args" that differ from "args_written" were put there by hand and count the same (docs/TERMINAL_LAUNCH.md): drafting.apply below
    # reads "user_args" to know which of --spec / --draft-conf the person chose, so it gets the captured list, not only the stored one.
    mine = user_args.capture(cfg)
    if mine:
        args = user_args.merge(args, mine)
    if cfg.get("arch") == "hy4-flash":
        engram = hy4_kind.resolve_engram_arg(cfg, args)
        if engram:
            args += ["--engram", engram]
        parallel = cfg.get("parallel")
        if isinstance(parallel, int) and not isinstance(parallel, bool) and parallel > 1 and "--parallel" not in args:
            args += ["--parallel", str(parallel)]
        engine_exe = exe or cfg.get("exe")
        args = conversation_cache_budget_args(args, engine_exe, announce, cwd=cfg.get("cwd"), min_mib=0)
        args = conversation_cache_min_tokens_args(args, engine_exe)
        return args
    # "drafting": auto | mtp | dflash2 | off (strata_control/drafting.py; the Models screen and `strata launch --drafting` write it): which drafter
    # guesses ahead. ONE drafter per run: DFlash2 alone (no --mtp, --draft-fallback none) or the MTP alone (no DFlash2 option). Auto is DFlash2 where the engine
    # has it, on one card and on a layer split over several cards. A choice that cannot be applied (no drafter file yet, several requests at once) starts the other one if it is on this computer,
    # else none, and says why in the engine's /metrics ("drafting_note"). The start never downloads.
    shaped = {**cfg, "args": args, **({"user_args": mine} if mine else {})}
    backend, archs = drafting.hardware_of_config(cfg)   # #5109: the config's engine family, not an idle card of another vendor; and the cards it runs on
    parallel_n = cfg.get("parallel")
    binary = engine_binary(exe, cfg) if exe else None
    decision = drafting.apply(shaped, klass=drafting.card_class(archs) if archs else drafting_card_class(), data_dir=drafting.data_dir_of(args), backend=backend, archs=archs,
                              vram_mib=drafting_vram_mib(cfg, backend, archs),
                              slots=parallel_n if isinstance(parallel_n, int) and not isinstance(parallel_n, bool) else 0,
                              engine=binary,
                              stages=len(gpu_list(cfg)) if layer_split_of(cfg) else 1)
    args = shaped["args"]
    if announce:
        drafting.remember_note(decision.note)
        if decision.note:
            print(f"[strata] {drafting.line(decision.drafter, decision.note)}", flush=True)
            hint = drafting.fetch_hint(decision, model_name=cfg.get("model_name"), backend=backend, archs=archs, data_dir=drafting.data_dir_of(args), args=args,
                                       vram_mib=drafting_vram_mib(cfg, backend, archs))
            if hint:
                print(f"[strata] {hint}", flush=True)
        elif decision.flags and cfg.get(qwen4_kind.SPLIT_MARK) and qwen4_kind.draft_layer_off(cfg):
            # #8954: Qwen4 "mtp": false disables all drafting (qwen4_kind strips DFlash2 flags too); report honestly.
            msg = '"mtp": false in the config; remove it to use DFlash2'
            drafting.remember_note(msg)
            print(f"[strata] drafting: off ({msg})", flush=True)
        elif decision.flags and drafting.slot_drafts_run(args, parallel_n, layer_split_of(cfg), env=drafting.merged_env(cfg)):
            print(f"[strata] {drafting.SLOT_DRAFTS_LINE}", flush=True)
        elif decision.flags:
            window = drafting._flag_value(args, "--spec") if cfg.get(qwen4_kind.SPLIT_MARK) else None
            spec = f", --spec {window}" if window is not None else ""
            print(f"[strata] drafting: DFlash2 alone ({' '.join(decision.flags[:2])}{spec}, --draft-conf {args[args.index('--draft-conf') + 1] if '--draft-conf' in args else '-'})", flush=True)
        if decision.vocab:                                   # log only (a support log shows which draft vocabulary was used and why)
            print(f"[strata] drafting: {decision.vocab}", flush=True)
    # A card that is short of VRAM for this start (a single request on a small card, or "parallel" 2 or more, every request slot a session of its own) gets work moved off
    # the GPU, never a smaller context and never fewer requests (owner, 2026-11-02): a smaller KV window on CUDA, a smaller prompt chunk and reserve on Arc, and the
    # engine sizes the rest; one plain note says it is slower (strata_control/vram_fit.py fit_start).  The person's own values are kept.  Nothing changes without one
    # card's memory, or on a layer split.
    try:
        args, fit_parallel, fit_note = vram_fit.fit_start(cfg, args, drafting_vram_mib(cfg, backend, archs), backend)
    except Exception:                                        # noqa: BLE001 - an estimate that fails decides nothing; the engine still refuses what does not fit
        fit_parallel, fit_note = None, ""
    if fit_note and announce:                                # (announce=False builds the arguments without any line)
        print(f"[strata] {fit_note}", flush=True)
    if announce:                                             # #5715: Qwen3.6 with a context its card cannot hold: said before the start, nothing changed
        too_big = own_path_context_warning(cfg, args, drafting_vram_mib(cfg, backend, archs))
        if too_big:
            print(f"[strata] {too_big}", flush=True)
    if fit_parallel is not None:
        cfg = {**cfg, "parallel": fit_parallel}
    # "mtp": false (the Models settings, `strata launch --mtp off`, or by hand): no draft layer, whatever the args say.  A setup run
    # that writes --mtp back into the args cannot undo it, because this is applied at every start. (A DFlash2 start keeps its own --mtp DIR, which only names
    # the vocabulary for an engine that takes it that way.)
    if draft_layer.is_off(cfg) and not decision.flags:
        args, removed = draft_layer.strip(args)
        if removed:
            print(f'[strata] "mtp": false - starting without the draft layer ({" ".join(removed)} left out)', flush=True)
    # #1322: a config with a "vision" section but without --vision in its args (written by an older setup run, or edited by
    # hand) advertised images and then refused every picture ("this engine was started without --vision").  The section
    # says images are wanted: start the engine with them, and keep the encoder's VRAM free as setup does for a GPU encoder
    # (only when the config has no reserve of its own).
    if isinstance(cfg.get("vision"), dict) and "--vision" not in args:
        args.append("--vision")
        note = "added --vision"
        if cfg["vision"].get("gpu") and "--vram-reserve-mib" not in args:
            args += ["--vram-reserve-mib", "700"]
            note += " and --vram-reserve-mib 700"
        print(f'[strata] the config has a "vision" section but no --vision in its args: {note} (run setup again with '
              "--vision to write them)", flush=True)
    if layer_split_of(cfg) and "--layer-split" not in args:
        args += ["--layer-split", layer_split_value(cfg)]
    # opt-in: an auto split runs on the first card alone when it holds every profiled expert and the KV
    if layer_split_of(cfg) and cfg.get("split_skip_if_fits") and "--split-skip-if-fits" not in args:
        args.append("--split-skip-if-fits")
    # #533 (opt-in): "vram_elastic": true - the expert cache in segments, so POST /v1/vram can give VRAM back to other
    # programs and take it back; "vram_segment_mib" sets the segment size (the engine's default: 512)
    if cfg.get("vram_elastic") is True and "--vram-elastic" not in args:
        args.append("--vram-elastic")
        seg = cfg.get("vram_segment_mib")
        if isinstance(seg, int) and not isinstance(seg, bool) and seg > 0 and "--vram-segment-mib" not in args:
            args += ["--vram-segment-mib", str(seg)]
    args += parallel_args(cfg, args)
    args += pool_cores_args(cfg, args)
    # Older engines and the SYCL engine can use the prompt cache but do not understand this checkpoint policy.
    if "--prompt-cache-spread" in args and binary and engine_has_text(binary, b"--prompt-cache-spread") is False:
        args = [arg for arg in args if arg != "--prompt-cache-spread"]
        if announce:
            print("[strata] This engine does not support spreading prompt cache checkpoints, so it uses its usual checkpoint policy.", flush=True)
    args = conversation_cache_min_tokens_args(args, exe or cfg.get("exe"))
    if qwen4_kind.is_qwen4(cfg):                            # #8413: a Windows PC keeps RAM free from the parked conversations too (the GGUF build's engine; any other start is as it was)
        engine_exe = exe or cfg.get("exe")
        _takes = (lambda flag: engine_has_text(engine_exe, flag.encode())) if engine_exe else None
        args = qwen4_kind.ram_floor_args(cfg, args, takes_flag=_takes)
        args = qwen4_kind.conversation_spill_args(cfg, args, takes_flag=_takes)
    args = conversation_cache_budget_args(args, exe or cfg.get("exe"), announce, cwd=cfg.get("cwd"))
    return draft_costs_args(cfg, learned_profile_args(cfg, args), exe or cfg.get("exe"))


CONVERSATION_CACHE_MIN_TOKENS_DEFAULT = 1024


def conversation_cache_min_tokens_args(args: list[str], exe: str | None = None) -> list[str]:
    """#6463/#8357: default `--conversation-cache-min-tokens 1024` unconditionally whenever the engine binary supports the
    flag and neither `--conversation-cache-min-tokens` (including explicit `0` to park everything) was set nor
    `--conversation-cache-mib 0` explicitly disabled the RAM conversation cache, so tiny side requests (titles,
    summaries, classifications) never evict a main agent's large parked conversation."""
    if "--conversation-cache-min-tokens" in args:
        return args
    if "--conversation-cache-mib" in args:
        try:
            idx = args.index("--conversation-cache-mib")
            if idx + 1 >= len(args) or int(args[idx + 1]) <= 0:
                return args
        except (ValueError, IndexError):
            return args
    if not exe or engine_has_text(exe, b"--conversation-cache-min-tokens") is not True:
        return args
    return [*args, "--conversation-cache-min-tokens", str(CONVERSATION_CACHE_MIN_TOKENS_DEFAULT)]


def conversation_cache_budget_args(args: list[str], exe: str | None, announce: bool = True,
                                   cwd: str | os.PathLike | None = None, *, min_mib: int | None = None) -> list[str]:
    """#7044: on a PC with a lot of RAM the conversation cache is sized from it, not capped at the engine's 8 GiB: the
    engine's own `--conversation-cache-mib N` (an option it has had since #3493), only for an engine program that has it, only when the start sets none of the cache's options itself, and
    only when N is above `min_mib` (default: 8 GiB; 0 for hy4-flash whose engine default is 0). STRATA_NO_AUTO_CONVERSATION_CACHE=1 leaves it to the engine."""
    if not exe or engine_has_text(exe, b"--conversation-cache-mib") is not True:
        return args
    from strata_control import conversation_cache_size
    extra = {"min_mib": min_mib} if min_mib is not None else {}
    return conversation_cache_size.args_with_budget(
        args, say=(lambda text: print(f"[strata] {text}", flush=True)) if announce else None, cwd=cwd, **extra)


DRAFT_COSTS_DEFAULT = draft_costs_default()    # "draft_costs": true / false in a config overrides it


def draft_costs_args(cfg: dict, args: list[str], exe: str | None = None) -> list[str]:
    """Repeatable output: the engine (0.1.60+ with --draft-costs) fixes its draft window costs to a table it learned once on this computer, so
    the same request gives the same answer on every start; until the table exists it learns it in the background with today's policy.
    "draft_costs": true / false in the config overrides DRAFT_COSTS_DEFAULT.  The file name follows the model and every engine argument, so
    another model or setting gets its own table; the engine itself checks the card, the driver and its own version inside the file and
    learns again when they changed.  An engine that does not know the flag is not given it."""
    explicit = "draft_costs" in cfg
    want = cfg.get("draft_costs", DRAFT_COSTS_DEFAULT)
    if want is not True or "--draft-costs" in args:
        return args
    knows = engine_has_text(exe, b"--draft-costs") if exe else None
    # by default only an engine that is seen to have the option gets it; a config that asks for it by name gets it unless the engine is seen without it
    if knows is False or (not explicit and knows is not True):
        return args
    name = re.sub(r"[^A-Za-z0-9._-]+", "-", str(cfg.get("model_name") or "model"))[:64]
    digest = hashlib.sha256("\0".join(map(str, args)).encode("utf-8", "replace")).hexdigest()[:12]
    out = args + ["--draft-costs", str(draft_costs_dir() / f"{name}-{digest}.costs")]
    try:
        size = os.path.getsize(exe) if exe else None
    except OSError:
        size = None
    if size:
        out += ["--draft-costs-key", f"engine file {size} bytes"]
    return out


def _configured_pool_workers(cfg: dict) -> int | None:
    """#6497: explicit positive CPU thread/worker limit from `cfg["args"]` / `user_args` (`--pool-workers N` or `--threads N`) or `cfg["threads"]`."""
    try:
        args = list(cfg.get("args") or [])
        mine = user_args.capture(cfg)
        if mine:
            args = user_args.merge(args, mine)
    except Exception:                                  # noqa: BLE001
        args = list(cfg.get("args") or [])
    for flag in ("--pool-workers", "--threads"):
        for i in range(len(args) - 2, -1, -1):
            if args[i] == flag:
                try:
                    n = int(args[i + 1])
                    if n > 0:
                        return n
                except (TypeError, ValueError):
                    pass
                break
    t = cfg.get("threads")
    if isinstance(t, int) and not isinstance(t, bool) and t > 0:
        return t
    return None


def hip_visible(cfg: dict) -> list[int]:
    """AMD: the devices the engine should see, as the HIP runtime numbers them (HIP_VISIBLE_DEVICES).

    On Linux setup's KFD order is HIP's order, so the config's "gpu" is it.  On Windows setup finds the cards in the
    display-adapter order, and an integrated Radeon that HIP also enumerates takes ordinal 0 and pushes the discrete
    card to 1 (#325): setup records the ordinal `strata-device --list-devices` gave the card as "hip_ordinal", which
    wins for a one-card config.  Without it (a config from before), the config's "gpu"."""
    ordinal = cfg.get("hip_ordinal")
    if ordinal is not None and str(ordinal).strip() != "" and len(gpu_list(cfg)) <= 1:
        try:
            return [int(str(ordinal).strip())]
        except ValueError:
            pass
    return ordered_gpus(cfg)


def engine_nice(env: dict | None = None, archs: dict[int, str] | None = None, platform: str | None = None) -> int:
    """Linux only: the nice value the engine starts with.  The engine's CPU pool spins at 100% on every physical core but one and its host
    thread on another; with the desktop drawn by a built-in Radeon (HIP_IGPU_ARCHS: Strix Halo and the other APUs) the compositor then
    competes with them for the CPU, which reads as a frozen screen.  +5 gives the desktop its share and costs nothing when nothing else
    runs.  STRATA_ENGINE_NICE=N sets it (0 = off, also for any PC without such a chip).  Not on Windows / macOS."""
    if not (platform or sys.platform).startswith("linux"):
        return 0
    asked = (env or os.environ).get("STRATA_ENGINE_NICE")
    if asked is not None and str(asked).strip() != "":
        try:
            return max(0, min(19, int(str(asked).strip())))
        except ValueError:
            return 0
    ar = archs if archs is not None else hip_gpu_archs()
    return 5 if ar and any(a in HIP_IGPU_ARCHS for a in ar.values()) else 0


def hip_gpu_archs(root: str = "/sys/class/kfd/kfd/topology/nodes") -> dict[int, str] | None:
    """AMD on Linux: {HIP ordinal: "gfx1151"} from the KFD topology (GPU nodes in node order, as hip_speed_scores and setup number them).
    None when the files are not there (Windows, no ROCm driver)."""
    try:
        nodes = sorted(int(n) for n in os.listdir(root) if n.isdigit())
    except OSError:
        return None
    out: dict[int, str] = {}
    for n in nodes:
        try:
            with open(os.path.join(root, str(n), "properties")) as fh:
                props = dict(line.split() for line in fh if len(line.split()) == 2)
            ver, simd = int(props.get("gfx_target_version", 0)), int(props.get("simd_count", 0))
        except (OSError, ValueError):
            continue
        if simd > 0 and ver > 0:
            out[len(out)] = f"gfx{ver // 10000}{(ver // 100) % 100:x}{ver % 100:x}"
    return out or None


def gpu_vram_mib(indices: list[int], hip: bool = False, intel: bool = False) -> dict[int, int] | None:
    """Total VRAM of each card in MiB (NVML / amdgpu sysfs / the Intel sysfs and Level Zero files); None when any of them cannot be read."""
    try:
        from serve.telemetry import gpu_reader
    except ImportError:
        return None
    out = {}
    for i in indices:
        g = gpu_reader(i, amd=hip, intel=intel)
        if not g.ok():
            return None
        total = g.read().get("mem_total")
        if total is None:
            return None
        out[i] = int(total) >> 20
    return out


def ordered_gpus(cfg: dict, scores=None, vrams=None, archs=None) -> list[int]:
    """#1352: the cards of a layer split in the order the engine stages them.  With "layer_split": "auto" (the
    default) the faster card goes LAST - the last stage runs the head, the draft layer and the verify, and a prompt
    chunk waits on it (the reporter's 4070 Ti SUPER + 5060 Ti: a 6K prompt took 50 s one way round and 15 s the
    other); "faster" is multiprocessors x max clock.  Equal cards - scores within 5% - keep the config's order, and
    so does anything we cannot measure.  "gpu_order": "as_given" keeps the config's order whatever the cards.  A
    manual "layer_split" ("24") also keeps it: the user placed the layers.  #1576: the reorder is skipped when it
    would land the last stage on a card with less total VRAM than the one the config put there - that stage's head,
    draft and verify have a floor the smaller card cannot afford.  scores/vrams: {index: value} (tests); None asks
    the driver - injected scores without injected vrams means no VRAM check (a test seam is a test seam)."""
    gl = gpu_list(cfg)
    args = cfg.get("args") or []
    is_main_first_peer = ("--peer-device" in args or "--hy4-peer-device" in args
                          or "--peer-pool" in args or nemochonk_kind.is_nemochonk(cfg))
    if len(gl) >= 2 and is_main_first_peer and gpu_roles_active(cfg):
        roles = cfg.get("gpu_roles") or {}
        mains = [g for g in gl if roles.get(str(g)) == "main"]
        if len(mains) == 1:
            return [mains[0]] + [g for g in gl if g != mains[0]]
        return [gl[-1]] + gl[:-1]
    if len(gl) < 2 or cfg.get("gpu_order") == "as_given" or gpu_roles_active(cfg):
        return gl
    # #12341: Main-first peer engines (Qwen3.6 `--peer-device`, Hy4.1-Flash `--hy4-peer-device` / `arch="hy4-flash"`)
    # run the primary trunk on ordinal 0 and the peer on ordinal 1 — NEVER apply the layer-split "faster card last"
    # reversal, which put a smaller secondary card (e.g. RTX 4080 16 GB) as primary ahead of an RTX 5090 32 GB.
    if ("--peer-device" in args or "--hy4-peer-device" in args or cfg.get("arch") == "hy4-flash"
            or "--layer-split" in args or layer_split_value(cfg) != "auto"):
        return gl
    hip = cfg.get("backend") == "hip"
    if cfg.get("backend") == "sycl" and scores is None:
        return gl
    if hip:
        # An integrated Radeon (Strix Halo beside an R9700) is never the LAST stage: that stage runs the head, the draft layer and the
        # check of the guesses, and the iGPU usually draws the desktop.  Its "VRAM" is the BIOS carve-out (up to 96 GB), which made the
        # #1576 memory guard below keep it last.  It goes first, the cards with memory of their own follow in speed order.
        # archs: {index: "gfx1151"} (tests); None asks the KFD topology, unless scores were injected (a test seam).
        ar = archs if archs is not None else (hip_gpu_archs() if scores is None else None)
        ig = igpu_cards(gl, ar)
        if ig and len(ig) < len(gl):
            sc0 = scores if scores is not None else hip_speed_scores(gl)
            rest = [i for i in gl if i not in ig]
            if sc0 and all(i in sc0 for i in rest):
                rest = sorted(rest, key=lambda i: sc0[i]) if max(sc0[i] for i in rest) >= 1.05 * min(sc0[i] for i in rest) else rest
            out = [i for i in gl if i in ig] + rest
            if out != gl:
                print(f"[strata] layer split: card order {','.join(map(str, out))} (GPU {','.join(str(i) for i in sorted(ig))} is built-in "
                      f"graphics: it takes the first layers, never the last stage; \"gpu_order\": \"as_given\" keeps {','.join(map(str, gl))})",
                      flush=True)
            return out
    sc = scores if scores is not None else (hip_speed_scores(gl) if hip else gpu_speed_scores(gl))
    if not sc or any(i not in sc for i in gl):
        return gl
    # the decision itself (5% rule #1760, faster card last #1352, VRAM guard #1576) is strata_control/gpu_roles.speed_stage_order, which `strata launch --plan`
    # calls too (gpu_roles.from_legacy), so the plan names the same Main card as this start
    out, why, seen = gpu_roles.speed_stage_order(
        gl, sc, vrams if vrams is not None else (None if scores is not None else (lambda: gpu_vram_mib(gl, hip, intel=(cfg.get("backend") == "sycl")))))
    if why == "kept-vram":
        print(f"[strata] layer split: keeping card order {','.join(map(str, gl))} - the faster card has "
              f"less VRAM than the one the split ends on ({seen[0]} vs {seen[1]} MiB, #1576)",
              flush=True)
    elif why == "faster-last":
        print(f"[strata] layer split: card order {','.join(map(str, out))} (the faster card last; "
              f'"gpu_order": "as_given" keeps {",".join(map(str, gl))}, #1352)', flush=True)
    return out


def probe_hip_devices(exe: str, env: dict | None = None) -> list[dict] | None:
    """What the engine package's own `strata-device --list-devices` says of this computer's cards, numbered as the HIP runtime
    numbers them (parse_hip_devices).  None when no probe sits next to the engine, or a probe that fails."""
    probe = Path(exe).with_name("strata-device.exe" if os.name == "nt" else "strata-device")
    if not probe.is_file():
        return None
    try:
        done = subprocess.run([str(probe), "--list-devices"], capture_output=True, stdin=subprocess.DEVNULL, text=True, timeout=60, cwd=str(probe.parent), env=env,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except (OSError, subprocess.SubprocessError):
        return None
    if done.returncode != 0:
        return None
    return parse_hip_devices(done.stdout) or None


_HIP_NAMES_CACHE = {"at": 0.0, "exe": None, "names": None}
_HIP_NAMES_TTL = 60.0


def hip_device_names(exe: str | None, env: dict | None = None) -> list[str] | None:
    """The card names the HIP runtime itself enumerates, in its own order (the engine's numbering), cached for a minute per
    engine: what the Windows ADL2 reader lines its card number up with.  None when the probe is unavailable, and the Monitor's
    reader then keeps the registry's list (#7900XTX + RX 550: the registry lists two cards, HIP enumerates one - the old card -
    and the registry's order put the old card first)."""
    if not isinstance(exe, str) or not exe:
        return None
    now = time.monotonic()
    if _HIP_NAMES_CACHE["names"] is not None and _HIP_NAMES_CACHE["exe"] == exe and now - _HIP_NAMES_CACHE["at"] < _HIP_NAMES_TTL:
        return _HIP_NAMES_CACHE["names"]
    devices = probe_hip_devices(exe, env)
    names = [d["name"] for d in sorted(devices, key=lambda d: d["index"])] if devices else None
    _HIP_NAMES_CACHE.update(at=now, exe=exe, names=names)
    return names


def hip_resolve_card_devices(cfg: dict, env: dict, selected: list[int]) -> list[int] | None:
    """Translate OS/UI GPU indices (`gpu_roles` / `gpu` + `gpu_cards`) to HIP runtime ordinals via `strata-device --list-devices`.
    Windows WMI/DXGI order can differ from HIP's ordinal order (e.g. RX 6700S=0, RX 9060 XT=1 in WMI vs RX 9060 XT=0, RX 6700S=1 in HIP).
    Returns None to keep `selected` unchanged when no translation is needed or available."""
    if cfg.get("backend") != "hip" or not selected or not gpu_roles_active(cfg):
        return None
    gpu_cards = cfg.get("gpu_cards")
    if not isinstance(gpu_cards, dict) or not gpu_cards:
        return None
    cfg_env = cfg.get("env") or {}
    if cfg_env.get("HIP_VISIBLE_DEVICES") or cfg_env.get("ROCR_VISIBLE_DEVICES"):
        return None
    ordinal = cfg.get("hip_ordinal")
    if ordinal is not None and str(ordinal).strip() != "" and len(gpu_list(cfg)) <= 1:
        return None
    exe = cfg.get("exe")
    if not isinstance(exe, str) or not exe or engine_component.is_reference(exe):
        return None
    probe = Path(exe).with_name("strata-device.exe" if os.name == "nt" else "strata-device")
    if not probe.is_file():
        return None
    probe_env = {k: v for k, v in env.items() if k not in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES")}
    try:
        done = subprocess.run([str(probe), "--list-devices"], capture_output=True, stdin=subprocess.DEVNULL, text=True, timeout=60,
                              cwd=str(probe.parent), env=probe_env, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except (OSError, subprocess.SubprocessError):
        return None
    if done.returncode != 0:
        return None
    devices = parse_hip_devices(done.stdout)
    mapped, reason = explain_hip_device_map(selected, gpu_cards, devices)
    if reason:
        keep = ",".join(str(i) for i in selected)
        print(
            f"[strata] HIP device order: cannot map OS {selected} automatically ({reason}); "
            f'keeping HIP_VISIBLE_DEVICES={keep} - set "hip_ordinal" or "env": {{"HIP_VISIBLE_DEVICES": "..."}} '
            f"in the config if HIP orders the cards differently",
            flush=True,
        )
        return None
    if mapped is None or mapped == selected:
        return None
    by_hip = {d["index"]: d["name"] for d in devices}
    names = ", ".join(f"{i} ({by_hip.get(i, '?')})" for i in mapped)
    print(f"[strata] HIP device order: OS {selected} -> HIP_VISIBLE_DEVICES={','.join(str(i) for i in mapped)} [{names}]", flush=True)
    return mapped


def hip_auto_devices(cfg: dict, env: dict) -> list[int] | None:
    """HIP_VISIBLE_DEVICES for a start that names no card (see pick_hip_devices), asked of the engine package's own `strata-device`.
    None leaves everything as it was: a card the config or the environment names, no probe next to the engine, or a probe that fails.
    SystemExit with the plain line when no card of this computer can run."""
    if cfg.get("backend") != "hip" or gpu_list(cfg) or gpu_all_off(cfg) or str(cfg.get("hip_ordinal") if cfg.get("hip_ordinal") is not None else "").strip() \
            or env.get("HIP_VISIBLE_DEVICES") or env.get("ROCR_VISIBLE_DEVICES"):
        return None
    exe = cfg.get("exe")
    if not isinstance(exe, str) or not exe or engine_component.is_reference(exe):
        return None
    devices = probe_hip_devices(exe, env)
    if devices is None:
        return None
    visible, problem = pick_hip_devices(devices)
    if problem:
        raise SystemExit(problem)
    if visible:
        d = next(x for x in devices if x["index"] == visible[0])
        print(f"[strata] automatic GPU choice: GPU {d['index']} ({d['name']}, {d['arch']}); the engine skips cards it has no code for and "
              f"integrated chips while a card of its own can run", flush=True)
    return visible


# 0.2.10: the two parts that need the card's free VRAM are the ENGINE's own, never an environment variable of ours: the FP16 weight
# cache (bit-exact; takes only VRAM beyond 3 GiB kept free) and no loan of cache slots (only when every expert is resident and the
# prompt path's own buffers fit beside 3 GiB; KL 0.006, QUAL-PAR2).  STRATA_PF_W16_CACHE_MIB=0 and STRATA_AUTO_NOBORROW=0 turn them off.
# (The parallel-request stack, the GDN prompt speedups, the Q8_0 hyper-connection read and the fp16 decode windows are the engine's own defaults now:
# src/core/arch_defaults.cpp, generate.cpp, metal window.cpp.  Nothing here sets them.)


_PRE26_SAID: set = set()


def pre26_metal_defaults(env: dict, cfg: dict, *, platform_name: str | None = None, version: str | None = None) -> list[str]:
    """#7082: the Qwen Metal engine on macOS below 26 (no MetalPerformancePrimitives header) starts with the prompt through the decode
    windows, no prompt GEMM and no matmul layout probe, unless the person set those.  Inkling and Hy4 have their own guards (Inkling asks
    supports_metal4(), Hy4 compiles with a fallback) and are left alone.  Says why, once per process and macOS version.  Returns the names added."""
    if (platform_name or sys.platform) != "darwin" or cfg.get("backend") != "metal":
        return []
    if hy4_kind.is_hy4(cfg) or inkling_kind.is_inkling(cfg) or ling32_kind.is_ling32(cfg) or nemochonk_kind.is_nemochonk(cfg) or muse_kind.is_muse(cfg) or dsv41_kind.is_dsv41(cfg):
        return []
    from strata_control import mac_fit
    ver = mac_fit.macos_version() if version is None else version
    added = mac_fit.pre26_metal_env(env, ver)
    if added and ver not in _PRE26_SAID:
        _PRE26_SAID.add(ver)
        print(mac_fit.pre26_metal_note(ver, added), flush=True)
    return added


#: 0.2.34 (GFX1150 / R9700-DEC): setup's switch set for an integrated Radeon 780M / 890M (setup.py GFX1103_SWITCHES / GFX1150_SWITCHES) no longer holds
#: STRATA_ATTN_LANECELL=1 (setup.RETIRED_SWITCHES: the lane-cell decode attention is the slow part at long context; 890M decode at 4K / 16K +39 / +40 % without it).
#: A config an older setup wrote still carries it: a hip config whose env holds that set (these entries, with these values) starts without it.  The same name in the
#: person's own environment stays.
SETUP_IGPU_SWITCH_MARKS = {"STRATA_GDN_HEAD": "1", "STRATA_GDN_PP": "2", "STRATA_GDN_CONVL2": "1", "STRATA_GDN_NOY": "1", "STRATA_EXPERT_V2": "1",
                           "STRATA_GDN_SPLIT": "1", "STRATA_QFUSE": "1", "STRATA_PLE_BATCH": "1"}


def setup_lanecell_dropped(cfg: dict, env: dict, environ=None) -> bool:
    """Drop the STRATA_ATTN_LANECELL=1 an older setup wrote with its 780M / 890M switch set (SETUP_IGPU_SWITCH_MARKS) from the engine's env `env`.
    True when it was dropped.  Nothing for another backend, a config without that set, or a value other than 1; the person's own environment wins."""
    ce = cfg.get("env") if isinstance(cfg.get("env"), dict) else {}
    if str(cfg.get("backend") or "").lower() != "hip" or str(ce.get("STRATA_ATTN_LANECELL", "")).strip() != "1":
        return False
    if not all(str(ce.get(k, "")).strip() == v for k, v in SETUP_IGPU_SWITCH_MARKS.items()):
        return False
    shell = (os.environ if environ is None else environ).get("STRATA_ATTN_LANECELL")
    if shell is not None:
        env["STRATA_ATTN_LANECELL"] = shell
        return False
    env.pop("STRATA_ATTN_LANECELL", None)
    return True


def monitor_backend(cfg: dict, env: dict | None) -> str | None:
    """The monitor uses the configured backend, falling back to the engine environment's hint, then (#9990) to the engine family the
    person chose with `strata launch --backend` (the saved choice that also picks the engine package when the config names none): on a
    PC with an NVIDIA and an AMD card, an engine serving on the AMD card was reported (Monitor, /v1/status, the bench report) as the NVIDIA one."""
    backend = cfg.get("backend")
    if backend or not env:
        return backend
    family, _ = engine_component.split_backend(env.get(engine_component.ENV_BACKEND))
    if family in engine_component.BACKEND_MATRIX:
        return family
    saved = engine_component.saved_backend()
    return saved if saved in engine_component.BACKEND_MATRIX else backend


def child_env(cfg: dict, *, offline: bool = False) -> dict:
    """The engine's environment: the CUDA libraries setup installed (pip's nvidia packages, or the toolkit that
    compiled it) first on the library search path."""
    env = arena_env(quiet_crash_env(dict(os.environ)))   # no debugger on a user's machine (ggml's abort path forks gdb); glibc arenas capped (strata_control/childenv.py)
    hip_sel: list[int] = []
    if gpu_all_off(cfg):                             # every card Off: the engine sees none (a CPU engine runs; the others say so at start)
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["HIP_VISIBLE_DEVICES"] = ""
        if cfg.get("backend") == "sycl":
            env["ZE_AFFINITY_MASK"] = ""
            env["ONEAPI_DEVICE_SELECTOR"] = ""
    elif cfg.get("backend") == "sycl":               # Intel Arc (Level Zero / SYCL): expose only selected cards in Helper..Main order
        if os.name == "nt":
            # #12563: on Windows with built-in Intel Arc Graphics beside a discrete Arc card, an inherited
            # ZE_ENABLE_PCI_ID_DEVICE_ORDER puts the built-in iGPU at ordinal 0 and breaks ZE_AFFINITY_MASK=0.
            env.pop("ZE_ENABLE_PCI_ID_DEVICE_ORDER", None)
        sycl_cards = ordered_gpus(cfg)
        if sycl_cards:
            env["ZE_AFFINITY_MASK"] = ",".join(str(i) for i in sycl_cards)
            env.setdefault("ONEAPI_DEVICE_SELECTOR", "level_zero:gpu")
    elif cfg.get("backend") == "hip":                # AMD: numbered as HIP numbers them (hip_visible)
        hip_sel = hip_visible(cfg)
        if hip_sel:
            env["HIP_VISIBLE_DEVICES"] = ",".join(str(i) for i in hip_sel)
    elif gpu_list(cfg):                              # issue #51: the GPU(s) to run on, numbered as nvidia-smi does; CUDA's
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"      # own default order (fastest first) can number the cards otherwise
        env["CUDA_VISIBLE_DEVICES"] = ",".join(str(i) for i in ordered_gpus(cfg))
    for k, v in (cfg.get("env") or {}).items():      # engine settings the config carries (AMD: the GEMM tuning table)
        env[str(k)] = str(v)
    setup_lanecell_dropped(cfg, env)                 # 0.2.34: an older setup's STRATA_ATTN_LANECELL=1 (780M / 890M switch set) is not passed on
    qwen4_kind.with_exact_default_env(cfg, env)     # a .strata build on a matched Strix Halo / a gfx1100: the engine's EXACT switches (a name of the person's in the environment or the config wins, =0 too)
    hip_graph_env.with_gfx103_graph_env(cfg, env)    # 0.2.34: an engine on an RX 6000 card (gfx103x): the HIP runtime's graph segment scheduling off (a name of the person's wins)
    if qwen4_kind.is_qwen4(cfg):                     # #8413: a Windows start of the GGUF build keeps RAM free for the system (STRATA_RAM_KEEP_GIB; a value of the person's stays)
        _q4_merged_args = user_args.merge(list(cfg.get("args") or []), user_args.capture(cfg))
        qwen4_kind.with_ram_keep_env(cfg, _q4_merged_args, env)
        qwen4_kind.with_linux_prefill_cpu_share_env(cfg, _q4_merged_args, env)  # A9 (#8393): Linux 1.5 GiB prefill CPU-share floor
        qwen4_kind.with_batch_slot_env(cfg, _q4_merged_args, env)      # a main-route tier with several requests at once: the slots' K/V grows on demand (the engine reserves the whole context per slot otherwise)
        qwen4_kind.with_dense_arena_env(cfg, _q4_merged_args, env)     # A8: main-route tier or single-GPU GGUF on NVIDIA: dense projections in one VRAM slab (more expert slots)
        qwen4_kind.with_rtx30_exact_env(cfg, _q4_merged_args, env)      # one discrete RTX 30 (sm_86) card of 20 GiB or more: the engine's bit-exact kernels (STRATA_RTX30_Q4_EXACT=1; a name of the person's, =0 too, wins)
        kqp_default.with_kqp_default_env(cfg, _q4_merged_args, env)     # 0.2.34 X4: the KQP switches for parallel chats on a measured card with a W=128 package (serve/kqp_default.py; a name of the person's wins, =0 too)
        kqp_default.with_spec_fit_env(cfg, _q4_merged_args, env)        # a single chat on an RTX 50 card, nobody chose a draft threshold: the engine's own draft rule and up to 5 drafts if every expert is on the card (the engine checks it)
        if sys.platform == "darwin" and cfg.get("backend") == "metal":
            qwen4_kind.with_kqp_metal_env(cfg, [], env, announce="kqp_metal" not in _KQP_METAL_SAID)    # a Mac, an engine with STRATA_KQP_METAL and a wide window: on (the person's value, 0 too, wins); said once
            _KQP_METAL_SAID.add("kqp_metal")
            kqp_metal_coalesce(env)                          # ... and its joint multi-slot prefill in this server
        qwen4_kind.with_nv_fast_env(cfg, _q4_merged_args, env)          # a build + one NVIDIA card measured faster with the same quality (qwen4_family.NV_FAST_DEFAULTS; a #8211 name of the person's, =0 too, wins)
    # #6497: honor an explicit CPU thread cap (`--pool-workers N` or `threads`) in OpenMP/BLAS runtimes too unless
    # the user already set OMP_NUM_THREADS explicitly.
    pw = _configured_pool_workers(cfg)
    if pw is not None and "OMP_NUM_THREADS" not in env:
        env["OMP_NUM_THREADS"] = str(pw)
    if hy4_kind.is_hy4(cfg) or cfg.get("arch") == "hy4-flash":
        hy4_kind.with_pool_workers_env(cfg, env)
    # Cap in-process CPU Vision pools (Mistral 5 NemoChonk & Meta Muse-Glimmer honor NCXV_THREADS) at ~70%
    # of effective CPUs unless the user set NCXV_THREADS or an explicit pool-worker limit.
    if (nemochonk_kind.is_nemochonk(cfg) or muse_kind.is_muse(cfg)) and "NCXV_THREADS" not in env:
        env["NCXV_THREADS"] = str(pw if pw is not None else Vision.default_cpu_threads())
    # 0.2.17 (owner 11-19): the route tail skip is Off unless the person turned it on (STRATA_ROUTE_TAIL_SKIP=7 in the config or in their own environment).
    # The engine's own rule for an unset value is rank 7, so an unset one is set to 0 here, for a config made before 0.2.17 too.
    qwen4_kind.with_verify_async_env(cfg, env)       # #7967: a Windows Radeon RX 9000 launches the verify window from a helper thread (a value of the person's stays)
    qwen4_kind.with_loop_hipblaslt_env(cfg, list(cfg.get("args") or []), env)      # 0.2.34 X3: Loop on, Windows AMD: rocBLAS without hipBLASLt (its heuristic faulted on long prompts; a value of the person's stays)
    if qwen4_kind.is_qwen4(cfg):
        from serve import qwen4_card_env
        _q4_is_gguf = not qwen4_kind.is_strata_build(cfg)
        _q4_ctx = qwen4_card_env.probe_safe_card_context(cfg, env, is_gguf=_q4_is_gguf)
        qwen4_card_env.apply_safe_card_env(
            cfg,
            env,
            is_gguf=_q4_is_gguf,
            archs=_q4_ctx["archs"],
            vram_gib=_q4_ctx["vram_gib"],
            ram_gib=_q4_ctx["ram_gib"],
            streaming_experts=bool(_q4_ctx["streaming_experts"]),
            k_packed_spills=bool(_q4_ctx["k_packed_spills"]),
        )
    speed_switches.engine_env_defaults(env)
    pre26_metal_defaults(env, cfg)
    # Strict offline reaches children through the environment, because a tool subprocess or a model
    # loader is code this server does not own. Applied last so a profile's own `env` cannot remove
    # the policy by naming the same variable.
    if offline:
        try:
            from strata_control import offline as offline_policy
            env.update(offline_policy.OFFLINE_ENV)
        except ImportError:
            # The policy module is part of the application; without it, refuse rather than silently
            # running a child with network access under a flag that promised otherwise.
            env["STRATA_OFFLINE"] = "1"
            env["HF_HUB_OFFLINE"] = "1"
            env["TRANSFORMERS_OFFLINE"] = "1"
    dirs = [d for d in cfg.get("lib_dirs") or [] if Path(d).is_dir()]
    if dirs:
        var = "PATH" if os.name == "nt" else "LD_LIBRARY_PATH"
        env[var] = os.pathsep.join(dirs + ([env[var]] if env.get(var) else []))
    if cfg.get("backend") == "hip":
        hip_env_guard(env, cfg)
        rocblas_generic_libpath(env, cfg)
        note = sh_stream_warning(env, cfg)
        if note:
            print(note, flush=True)
        resolved = hip_resolve_card_devices(cfg, env, hip_sel)
        if resolved:
            env["HIP_VISIBLE_DEVICES"] = ",".join(str(i) for i in resolved)
        auto = hip_auto_devices(cfg, env)
        if auto:
            env["HIP_VISIBLE_DEVICES"] = ",".join(str(i) for i in auto)
    return env


def hip_env_guard(env: dict, cfg: dict) -> list[str]:
    """#654: two things in an AMD user's environment that crash the HIP runtime before it prints a line.  (1) HIP_PATH,
    HIP_DEVICE_LIB_PATH or LLVM_PATH naming a folder that is gone (a ROCm build that was deleted): the bundled runtime
    follows them.  They are dropped, and only when the folder does not exist.  (2) A TEMP / TMP / TMPDIR the engine cannot
    create a file in: the runtime's comgr JIT builds its blit kernels through temporary files and the first call
    crashes in amdhip64 (0xC0000005).  A writable folder next to the engine's log takes its place.  Returns what it
    changed (said once, on stderr); a healthy environment is left exactly as it was."""
    said: list[str] = []
    for k in ("HIP_PATH", "HIP_DEVICE_LIB_PATH", "LLVM_PATH"):
        v = env.get(k)
        if v and not Path(v).exists():
            del env[k]
            said.append(f"{k}={v} does not exist: not passed to the engine")
    bad = [k for k in ("TEMP", "TMP", "TMPDIR") if env.get(k) and not _dir_writable(env[k])]
    if bad:
        base = Path(cfg.get("log") or cfg.get("cwd") or ROOT).resolve()
        for d in (base.parent / "tmp", ROOT / "tmp"):
            try:
                d.mkdir(parents=True, exist_ok=True)
            except OSError:
                continue
            if _dir_writable(str(d)):
                for k in bad:
                    said.append(f"{k}={env[k]} is not writable: using {d}")
                    env[k] = str(d)
                break
        else:
            said.append(f"{', '.join(bad)} not writable (AMD's runtime needs a writable temporary folder)")
    for line in said:
        print(f"strata serve: AMD: {line}", file=sys.stderr, flush=True)
    return said


def rocblas_generic_target(arch: str) -> str | None:
    """The generic code-object target that covers a gfx target ("gfx1030" -> "gfx10-3-generic"), or None when there is none."""
    m = re.fullmatch(r"gfx(\d+)([0-9a-f])([0-9a-f])", arch or "")
    if not m:
        return None
    major, minor = int(m.group(1)), m.group(2)
    if major == 9 and arch in ("gfx900", "gfx902", "gfx904", "gfx906", "gfx909", "gfx90c"):
        return "gfx9-generic"
    if major == 10 and minor in "13":
        return f"gfx10-{minor}-generic"
    if major in (11, 12):
        return f"gfx{major}-generic"
    return None


def rocblas_library_dir(cfg: dict) -> Path | None:
    """The rocBLAS kernel library the HIP engine loads: <the folder of the librocblas.so it links>/rocblas/library (ldd), else
    the config's lib_dirs and the usual system folders.  None when there is no such folder."""
    found: list[Path] = []
    exe = cfg.get("exe")
    if exe and Path(exe).is_file():
        try:
            out = subprocess.run(["ldd", str(exe)], capture_output=True, text=True, timeout=10).stdout
            for line in out.splitlines():
                if "librocblas.so" in line and "=>" in line:
                    lib = line.split("=>", 1)[1].split("(")[0].strip()
                    if lib:
                        found.append(Path(lib).resolve().parent / "rocblas" / "library")
        except (OSError, subprocess.SubprocessError):
            pass
    found += [Path(d) / "rocblas" / "library" for d in cfg.get("lib_dirs") or []]
    found += [Path(d) for d in ("/opt/rocm/lib/rocblas/library", "/usr/lib64/rocblas/library", "/usr/lib/x86_64-linux-gnu/rocblas/library")]
    for d in found:
        try:
            if d.is_dir() and any(d.glob("TensileLibrary_lazy_*.dat")):
                return d
        except OSError:
            continue
    return None


def rocblas_generic_libpath(env: dict, cfg: dict, archs: dict[int, str] | None = None, lib_dir: Path | None = None,
                            cache: Path | None = None) -> str | None:
    """A distribution's rocBLAS (Fedora 45's 10.2) may ship an RDNA2 card's kernels only for the generic target, gfx10-3-generic, and
    look for the card's own name (*gfx1030*co): it finds none, every GEMM fails with an internal error and the HIP engine stops at its
    first prompt (RX 6900 XT, 2026-12-07).  The generic code is valid for the card; rocBLAS only needs to find it under the names it
    builds - TensileLibrary_lazy_gfx1030.dat, Kernels.so-000-gfx1030.hsaco and <code object>_gfx1030.hsaco.  When a visible card's
    target has no code objects of its own but its generic target has, a folder of links to the library plus those names is made once
    (in the user's cache) and ROCBLAS_TENSILE_LIBPATH points at it.  Linux only; a ROCBLAS_TENSILE_LIBPATH already set is left alone;
    returns the folder, or None when nothing was needed."""
    if not sys.platform.startswith("linux") or env.get("ROCBLAS_TENSILE_LIBPATH"):
        return None
    ar = archs if archs is not None else hip_gpu_archs()
    if not ar:
        return None
    vis = [x.strip() for x in str(env.get("HIP_VISIBLE_DEVICES") or "").split(",") if x.strip().isdigit()]
    wanted = sorted({ar[int(v)] for v in vis if int(v) in ar} if vis else set(ar.values()))
    lib = lib_dir if lib_dir is not None else rocblas_library_dir(cfg)
    if lib is None:
        return None
    try:
        names = sorted(p.name for p in lib.iterdir())
    except OSError:
        return None
    alias: dict[str, str] = {}
    for a in wanted:
        g = rocblas_generic_target(a)
        if g is None or any(a in n and n.endswith("co") for n in names) or f"TensileLibrary_lazy_{g}.dat" not in names:
            continue
        alias[a] = g
    if not alias:
        return None
    key = hashlib.sha1((str(lib.resolve()) + "|" + ",".join(f"{a}={g}" for a, g in sorted(alias.items())) + "|" + str(len(names))).encode()).hexdigest()[:12]
    base = cache if cache is not None else Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "strata" / "rocblas-generic"
    out = base / key
    if not (out / ".complete").exists():
        tmp = base / (key + ".tmp")
        try:
            shutil.rmtree(tmp, ignore_errors=True)
            tmp.mkdir(parents=True)
            for n in names:
                (tmp / n).symlink_to(lib / n)
            for a, g in alias.items():
                extra = {f"TensileLibrary_lazy_{a}.dat": f"TensileLibrary_lazy_{g}.dat", f"Kernels.so-000-{a}.hsaco": f"Kernels.so-000-{g}.hsaco"}
                for n in names:
                    if n.endswith(f"{g}.hsaco") and not n.startswith("Kernels.so"):
                        extra[n[: -len(".hsaco")] + f"_{a}.hsaco"] = n
                for new, src in extra.items():
                    if src in names and not (tmp / new).exists():
                        (tmp / new).symlink_to(lib / src)
            (tmp / ".complete").write_text("\n".join(f"{a} -> {g}" for a, g in sorted(alias.items())) + "\n")
            shutil.rmtree(out, ignore_errors=True)
            tmp.rename(out)
        except OSError as e:
            print(f"strata serve: AMD: rocBLAS has only generic kernels for {', '.join(alias)}, and the link folder could not be made: {e}",
                  file=sys.stderr, flush=True)
            return None
    env["ROCBLAS_TENSILE_LIBPATH"] = str(out)
    print(f"strata serve: AMD: rocBLAS ({lib}) has no {', '.join(alias)} kernels of their own; using its "
          f"{', '.join(sorted(set(alias.values())))} kernels under those names ({out})", file=sys.stderr, flush=True)
    return str(out)


def igpu_split_warning(cfg: dict, archs: dict[int, str] | None = None) -> str | None:
    """A plain line when the layers are split over built-in Radeon graphics AND a card with memory of its own.  A recommendation, not a
    refusal: the split runs as asked.  The iGPU's memory is the RAM, it usually draws the desktop, and compute on it can freeze the screen."""
    if cfg.get("backend") != "hip":
        return None
    gl = gpu_list(cfg)
    if len(gl) < 2:
        return None
    ar = archs if archs is not None else hip_gpu_archs()
    ig = igpu_cards(gl, ar)
    if not ig or len(ig) == len(gl):
        return None
    return ("[strata] note: GPU " + ", ".join(str(i) for i in sorted(ig)) + " is built-in graphics (its memory is the system RAM, and it "
            "usually draws the desktop). Running part of the model on it can freeze the screen and uses RAM twice; the cards with memory of "
            "their own are faster alone (docs/STRIX_HALO.md). Turn it Off in the card roles, or name only the other card, to leave it out")


def vision_card_off_igpu(env: dict, archs: dict[int, str] | None = None) -> int | None:
    """AMD: the picture reader is a separate program that sees the engine's HIP_VISIBLE_DEVICES and runs on the FIRST visible card.  With a
    layer split that starts on a built-in Radeon (Strix Halo beside an R9700) that is the iGPU: the card that draws the desktop and whose
    memory is the RAM the experts live in.  Returns the HIP ordinal of the last visible card with memory of its own (the Main stage), or
    None when nothing needs changing (one card, no integrated chip among them, or the topology is unknown)."""
    vis = [x.strip() for x in str(env.get("HIP_VISIBLE_DEVICES") or "").split(",") if x.strip().isdigit()]
    if len(vis) < 2:
        return None
    idx = [int(x) for x in vis]
    ar = archs if archs is not None else hip_gpu_archs()
    ig = igpu_cards(idx, ar)
    own = [i for i in idx if i not in ig and ar and i in ar]
    if not ig or not own:
        return None
    print(f"[strata] the picture reader runs on GPU {own[-1]}, not on the built-in graphics (GPU {','.join(str(i) for i in sorted(ig))}) "
          "that draws the desktop; \"vision\": {\"cuda_device\": N} chooses another card", flush=True)
    return own[-1]


def vision_env(cfg: dict, env: dict, archs: dict[int, str] | None = None) -> dict:
    """The image encoder's environment: the engine's, unless the config's vision section names its own "cuda_device"
    (numbered like nvidia-smi) - then the encoder runs on that card alone, so a spare GPU can hold it while the engine
    keeps all of its own cards' VRAM (#408, Efs-O).  The section's own "env" goes on top, for the encoder alone: the config's
    top-level "env" reaches the encoder too, so a setting meant only for it (#4668: {"GPU_MAX_HW_QUEUES": "1"}, when the encoder
    shares a gfx1030 card with the engine and their compute queues together exceed the 8 the kernel gives that card) would
    otherwise cap the engine as well.  Without either, nothing changes."""
    vision = cfg.get("vision") or {}
    dev = vision.get("cuda_device")
    if dev is None and cfg.get("backend") == "hip":
        dev = vision_card_off_igpu(env, archs)
    own = vision.get("env") or {}
    if dev is None and not own:
        return env
    env = dict(env)
    if dev is not None:
        if cfg.get("backend") == "hip":
            env["HIP_VISIBLE_DEVICES"] = str(dev)
        else:
            env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
            env["CUDA_VISIBLE_DEVICES"] = str(dev)
    env.update({str(k): str(v) for k, v in own.items()})
    return env


# ------------------------------------------------------------------------------------------------ end tokens


# ------------------------------------------------------------------------------------------------ core


def refuse_for_split(engine, req: dict) -> None:
    hy4_kind.refuse(engine, req)
    inkling_kind.refuse(engine, req)
    ling32_kind.refuse(engine, req)
    nemochonk_kind.refuse(engine, req)
    head_lora.keys(engine, req)
    muse_kind.refuse(engine, req)
    dsv41_kind.refuse(engine, req)
    if not getattr(engine, "split_engine", False):
        return
    if top_logprobs(req) is not None:
        raise ValueError("logprobs: not supported by the all-cards split engine; start with --split-engine off")


#: #7084: Inkling's thinking budget stays armed after a wrap-up, for a thinking turn the model opens again: at most this many tokens of it (or the budget, when smaller).
#: 0 spends the budget once, as 0.2.21 did.
INKLING_REWRAP_BUDGET = 512
MUSE_REWRAP_BUDGET = 128
INKLING_ANSWER_OPENER = "<|message_model|><|content_text|>"     # what opens the model's text turn (finish_prompt's, the empty-reply retry's)


class RawCompletionParser:
    """Preserve generated text; track only the end of reasoning for an explicit budget."""

    def __init__(self, thinking, think_end: str = THINK_END):
        self.state = "reasoning" if thinking else "content"
        self.think_end = think_end or THINK_END
        self.buf = ""
        self.pending = []
        self.rescued = self.refused = self.unread = 0

    @property
    def clean(self):
        return not self.buf

    def feed(self, delta):
        if self.state == "reasoning":
            text = self.buf + delta
            if self.think_end in text:
                self.state, self.buf = "content", ""
            else:
                # Hold only a possible split closing tag for budget boundary checks, not output.
                self.buf = ""
                for size in range(1, len(self.think_end)):
                    if text.endswith(self.think_end[:size]):
                        self.buf = self.think_end[:size]
        return [Event("content", delta)] if delta else []

    def finish(self, reason=None):
        return []


class Service:
    def __init__(self, engine: Engine, tokenizer, template: ChatTemplate, model_name: str = "qwen3.8-flash-next",
                 vision: Vision | None = None, sampling_defaults: dict | None = None,
                 fit_max_tokens: bool = True):
        self.engine, self.tok, self.template, self.model, self.vision = engine, tokenizer, template, model_name, vision
        self.literals = literal_tags(getattr(tokenizer, "control_tokens", ()))   # texts that stay text inside a message
        # #11459: exact digest matches scoped by principal/chat/tools/system; conflicting writes become a miss until evicted.
        self.turn_reasoning: collections.OrderedDict[bytes, str | None] = collections.OrderedDict()
        self.reasoning_lock = threading.Lock()
        self.cautious_state: dict | None = None       # A15: active cautious fallback state (level, env, no_drafts)
        self._death_times_24h: list[float] = []
        self._pin_reexec_done: bool = False           # A9 (#5708): lower --resident-budget-gib once on pin GPU kill
        self._eager_reload_lock = threading.Lock()
        self._eager_reload_running: bool = False
        self.eager_reload: bool = os.environ.get("STRATA_EAGER_RELOAD", "1").strip().lower() not in ("0", "false", "no", "off")
        self.idle_warmup_s: float = float(os.environ.get("STRATA_IDLE_WARMUP_S", "2.0") or 0)
        self.idle_warmup_enabled: bool = idle_warmup_default_enabled()
        self._warmup_cancel: threading.Event | None = None
        self._last_warmup_prompt: list[int] | None = None
        self._last_warmup_gen: int | None = None
        if self.engine is not None:
            try:
                setattr(self.engine, "_on_death_cb", self._on_engine_process_death)
            except Exception:  # noqa: BLE001
                pass
        self.fit_max_tokens = fit_max_tokens          # default: clamp the output cap to the room left; False (--no-fit-max-tokens) = 400
        self.aliases: list[str] = []                  # #297: other names of the model (the config's `aliases`)
        self.strict_model: bool = os.environ.get("STRATA_STRICT_MODEL", "").strip().lower() in ("1", "true", "yes", "on")
        self.any_model: bool = os.environ.get("STRATA_ANY_MODEL", "").strip().lower() in ("1", "true", "yes", "on")
        self.opencc = None                            # opt-in OpenCC output filter converter (--opencc / config "opencc" / $STRATA_OPENCC / opencc.txt)
        self.answer_room = True                       # 0.1.45: see ANSWER_ROOM_MIN_CAP (the config's "answer_room": false turns it off)
        try:                                          # Inkling: one default thinking budget for every level (STRATA_INKLING_THINKING_BUDGET, tokens, 0 = none); None: by level
            env_budget = os.environ.get("STRATA_INKLING_THINKING_BUDGET", "").strip()
            self.inkling_thinking_budget = max(0, int(env_budget)) if env_budget else None
        except ValueError:
            self.inkling_thinking_budget = None
        # #7133: Claude Code's DEFAULT thinking budget (budget_tokens 31999 on /v1/messages) is held to the default budget of the level it maps to, so 31,999 is 8,192 (high), not
        # minutes of hidden thinking; any other budget a client sends is used as it is.  STRATA_INKLING_BUDGET_CAP=0 / the config's inkling_budget_cap false: the full budget.
        self.inkling_budget_cap = os.environ.get("STRATA_INKLING_BUDGET_CAP", "").strip().lower() not in ("0", "false", "no", "off")
        self.inkling_budget_cap_said = False          # the line that says a client's budget was lowered is printed once
        self.inkling_cpu_pictures = False             # #7043: the engine reads pictures on the CPU (CUDA, cpu): a request with pictures gets a silence allowance by their size
        self.inkling_cfg = {}                         # the run config (its inkling_image_max_mp and --vision-reader), for the cap that follows the engine's reader
        self.inkling_image_max_px = 0                # #7043: pictures for Inkling's CPU reader are scaled down to this many pixels (0: no cap; set at start-up from the config)
        self.reasoning_close_retry = False            # #1053 (opt-in): close the thinking once when a reply ends inside it
        self.think_eos_ban = True                     # #5839/#9245: default ON — reactively ban stop tokens for one step on mid-thinking EOS
        self.reasoning_soft_landing = False           # opt-in: a note before the budget, the wrap-up at a sentence's end
        self.codex_compaction_cache = False           # #924 (opt-in): a Codex compaction is rendered with its conversation's tools
        self.codex_thread_titles = False              # #923 (opt-in): answer Codex's thread-title turns without the engine
        self.sampling_defaults = dict(sampling_defaults or {})   # the run config's `sampling` block
        self.model_arch = None                        # the config's family ("qwen4exp", "qwen35moe"): None = no model-card defaults
        self.shared = {}                              # the web app's Chat settings for every client (POST /settings)
        self.shared_path = None                       # where they are kept between starts (next to the config)
        self.config_effort = None                     # #1641: the config's "reasoning_effort": the level for requests with none
        self.config_output_cap = None                 # the config's "max_tokens": the cap a request that asks for none gets, and /v1/models' limit.output
        self.keep_awake = None                        # #1727 (opt-in): serve.keepawake.KeepAwake, the config's "prevent_sleep"
        self.fifo = FifoLock()                        # the engine's single turn, in arrival order
        self.slot_save_path = None                    # --slot-save-path: /slots/0?action=save|restore (off when None)
        self.mongrelkv_policy = mongrelkv_srv.MongrelKVPolicy()
        self.mongrelkv_store = mongrelkv_srv.MongrelKVPageStore()
        self.mongrelkv_route_cache = mongrelkv_srv.MongrelKVRouteCache()
        self._last_request_mongrelkv = False
        self.embeddings = threading.local()           # the current request's image embeddings file (GENI)
        self.api_key = ""                              # when set, /v1/* needs it (Bearer or x-api-key)
        self.key_limits = None                         # #5004 (the config's "api_keys"): KeyLimits when some keys
                                                       # carry their own limits; None = one shared pool, nothing counted
        # #458 (opt-in, the config's "effort_position": "end"): a non-default reasoning effort goes in a short system
        # turn before the answer instead of the top of the prompt, so switching it keeps the cached conversation
        self.effort_end = False
        # Opt-in (--loop-direct-t1 / "loop_direct_t1": true): when a looped adapter (--loop-passes N >= 2) is loaded,
        # automatically route non-thinking requests (enable_thinking=false) to stock single-pass (loop_passes=1)
        # unless the request explicitly sets loop_passes.
        self.loop_direct_t1 = False
        self.conv_log = ConvCacheLog()                  # #596: the parked conversations, from the engine's log
        self.config_path = None                         # #564: the run config the web page's Settings view edits
        self.config_lock = threading.Lock()
        # #321: browser pages of these origins may call /v1/* (CORS; "*" = any page - only with an api_key that
        # matters); empty = no CORS headers at all, as before
        self.cors_origins: list[str] = []
        # #321: origins that count as Strata's own page for /settings and MCP tools, e.g. the web app reached through a
        # reverse proxy or tunnel whose Host differs ("https://strata.example.com"); never a wildcard
        self.trusted_origins: list[str] = []
        # DNS rebinding: extra Host names this server answers to (the config's allowed_hosts, $STRATA_ALLOWED_HOSTS;
        # "*" = any), and every name it answers to, which serve() works out from the address it listens on
        self.allowed_hosts: list[str] = []
        self.host_names: set[str] = set(LOOPBACK_NAMES)
        self.status = {"busy": False, "queued": 0}      # GET /status: what the model is doing right now
        self.rate = collections.deque(maxlen=32)        # (time, generated) samples for the live tok/s window
        # "parallel" (the engine's batch slots): every running request's own status and rate window; self.status
        # then says busy while any runs and shows the newest one
        self.live_reqs: dict[int, tuple[dict, collections.deque]] = {}
        # Privacy-safe correlation for terminal telemetry. No prompts, client identity or tool text is stored.
        self.terminal_requests: dict[str, dict] = {}
        self.terminal_events = collections.deque(maxlen=128)  # fixed-shape request transitions only
        self.terminal_event_seq = 0
        # HTTP admission is reserved before generation or SSE headers. This bounds pending inference calls even
        # while a model is loading or a request is between MCP rounds; the engine's own slots remain unchanged.
        self.max_queue: int | None = None
        self.queue_timeout_s: float | None = None
        self.admission_reserved = 0
        self.admission_rejected = 0
        self.queue_timeouts = 0
        self.client_disconnect_cancels = 0
        self.draining = False
        self.active_cancels: set[threading.Event] = set()
        # #332: the API request monitor (/api-monitor) keeps the last 100 requests' prompts and answers in memory,
        # so it is off unless the config's "api_monitor" (or --api-monitor) turns it on
        self.api_monitor = False
        self.caller_detail = False                      # opt-in workspace dir & short topic hint in /metrics caller entries
        self.caller_proc = False                        # opt-in local OS process lookup in /metrics caller entries (G-33, #12820; off by default)
        self.queued_reqs: dict[str, dict] = {}          # arrival-order waiting requests for GET /metrics live.queue
        self.api_requests = collections.deque(maxlen=100)  # bounded I/O in memory; no headers or API keys
        self.request_trace = threading.local()
        self.history = collections.deque(maxlen=500)    # the last finished requests, newest last (GET /metrics)
        # since the server started (the Monitor's totals, issue #35)
        self.totals = {"since": time.time(), "requests": 0, "prompt_tokens": 0, "reused": 0, "output_tokens": 0,
                       "prompt_ms": 0.0, "wrapup_ms": 0.0, "decode_ms": 0.0,
                       "drafts_offered": 0, "drafts_accepted": 0}   # #457: the MTP drafts, summed where reported
        self.last_timings = None                         # the last finished request's, llama.cpp's names (/v1/status)
        # /metrics/prometheus' two throughput gauges need the totals as they stood at the last scrape, because
        # llama.cpp averages them over the window between two scrapes (#2341).
        self.scrape_bucket = (0, 0.0, 0, 0.0)
        from serve.prometheus import Latencies
        self.latencies = Latencies()                     # GET /metrics in Prometheus text: the latency histograms
        self.last_request_at = None                      # when a request last started or finished
        self.started_at = time.time()
        self.instance_id = uuid.uuid4().hex
        self.status_lock = threading.Lock()
        self.admission_changed = threading.Condition(self.status_lock)
        self._encode_lock = threading.Lock()             # PR #11650: serialize prompt rendering/tokenization
        self._encode_pending = 0
        self._encode_pending_lock = threading.Lock()
        self.mcp = None                                  # serve/mcp.py's McpHub when MCP servers are configured
        self.offline = False                             # no image URL fetch or MCP subprocess in strict local mode
        self.telemetry_key = ""                         # optional read-only key, valid only on /v1/telemetry
        # sharing the GPU with other programs (all off by default): unload the engine after this many idle seconds,
        # only start it again when this much VRAM is free, and run this command first (e.g. to unload another
        # server's model); the next request after an unload starts the engine again
        self.idle_unload_s = 0
        self.min_free_vram_mib = 0
        self.before_load = None
        self.before_load_timeout_s = 120.0               # #1997: how long the before_load command may run
        self.before_load_ignore_failure = False          # #1997: load even when it fails, without a VRAM check
        self.vram_free_wait_s = 15.0                     # how long a full card is waited on (memory given back)
        self.before_load_strict = False                  # #1997: refuse (503) whenever it fails
        self.vram_reserve = None                         # #533: the last POST /v1/vram reserve (None: the start's)
        self.vram_reserve_asked = False                  # a POST /v1/vram was made (vram_reserve None is then asked)
        self.vision_held = False                         # an elastic encoder holds VRAM the expert cache gave it
        self.vision_no_shrink = False                    # the engine said its cache never shrinks (no --vram-elastic)
        self.vision_no_shrink_said = False
        self.last_image_at = 0.0                         # when an image turn last ended (the elastic encoder's idle)
        self.reasoning_loop_recovery = False
        self.reasoning_budget_configured = False         # the config named reasoning_budget_tokens (0 included): no family default
        self.reasoning_budget_tokens = 0                 # #123: the config's default thinking budget (0: none)
        self.reasoning_budget_by_effort: dict[str, int] = {}   # #11594: opt-in per-effort thinking budget map (e.g. {"low": 4096})
        self.repeat_stop_tokens = REPEAT_STOP_TOKENS     # #606: one token this many times in a row ends a reply (0: off)
        self.anthropic_think_unasked = True               # #278: "anthropic_thinking": "on_request" -> False
        self.undeclared_tool_calls = "text"               # #4622: config "undeclared_tool_calls": "call" hands a call of an undeclared name to the client
        self.tool_call_recovery = True                    # default on (0.2.8): tool calls in forms next to the template's; config "tool_call_recovery": false turns it off
        # (a): a reply to a request with tools that ends in tool-call markup that is no call is written again once (default
        # on; STRATA_TOOL_MARKUP_RETRY=0 is the way back to sending it as text)
        self.tool_markup_retry = os.environ.get("STRATA_TOOL_MARKUP_RETRY", "1").strip().lower() not in ("0", "off", "false", "no")
        self.images = None                                # serve/images.py's ImageGen when the config has "images"
        self.restore_after_load = None                    # a session file an image job saved before it unloaded
        self.stop_ids = end_token_ids(tokenizer)
        self.hy4 = getattr(engine, "hy4_engine", False) is True      # the Hy4-Flash engine: its end tokens, its tagged texts that stay text in a message
        self.inkling = getattr(engine, "inkling_engine", False) is True   # the Inkling-2-Mini engine: its end tokens & channel tags
        self.ling32 = getattr(engine, "ling32_engine", False) is True    # the Ling-3.2-Air engine: its end tokens, its tagged texts that stay text in a message
        if self.ling32:
            self.stop_ids |= ling32_kind.end_ids(tokenizer)
            self.literals = literal_tags(list(getattr(tokenizer, "control_tokens", ())) + ling32_kind.literal_tags(tokenizer))
        self.nemochonk = getattr(engine, "nemochonk_engine", False) is True    # the NemoChonk-Nano-95B-A7B engine: </s> ends a turn; every control token's text typed into a message stays text
        if self.nemochonk:
            self.stop_ids = set(self.stop_ids) | nemochonk_kind.end_ids(tokenizer)
            if isinstance(engine, StrataEngine):
                engine._model_eos_ids = self.stop_ids.copy()
            self.literals = literal_tags(list(getattr(tokenizer, "control_tokens", ())) + nemochonk_kind.literal_tags(tokenizer))
        self.muse = getattr(engine, "muse_engine", False) is True      # the Muse Glimmer engine: <|eot|> ends a turn; its tagged texts stay text in a message
        self.glimmer_image_max_side = 0
        if self.muse:
            self.stop_ids = set(self.stop_ids) | muse_kind.end_ids(tokenizer)
            if isinstance(engine, StrataEngine):
                engine._model_eos_ids = self.stop_ids.copy()
            self.literals = literal_tags(list(getattr(tokenizer, "control_tokens", ())))
        self.dsv41 = getattr(engine, "dsv41_engine", False) is True    # DeepSeek-V4.1-Flash-1214: <｜end▁of▁sentence｜> (id 1) ends a turn
        if self.dsv41:
            self.stop_ids = set(self.stop_ids) | dsv41_kind.end_ids(tokenizer)
            if isinstance(engine, StrataEngine):
                engine._model_eos_ids = self.stop_ids.copy()
            self.literals = literal_tags(list(getattr(tokenizer, "control_tokens", ())) + dsv41_kind.literal_tags(tokenizer))
        if self.hy4:
            self.stop_ids |= hy4_kind.end_ids(tokenizer)
            self.literals = literal_tags(list(getattr(tokenizer, "control_tokens", ())) + hy4_kind.literal_tags(tokenizer))
        elif self.inkling:
            self.stop_ids |= inkling_kind.end_ids(tokenizer)
            if isinstance(engine, StrataEngine):
                engine._model_eos_ids = self.stop_ids.copy()
            self.literals = literal_tags(list(getattr(tokenizer, "control_tokens", ())) + inkling_kind.literal_tags(tokenizer))
        self.family = None                            # the model family: set_family() below (None: the Qwen form)
        self.parser_cls = parser_for_template(getattr(template, "source", None))   # reads the model's output (reasoning, content, tool calls): by the template's tool-call form
        if self.nemochonk:
            self.think_open, self.think_end = nemochonk_dialect.THINK_OPEN, nemochonk_dialect.THINK_CLOSE
        elif getattr(template, "_is_hy4", False):
            _hy_s = hy4_dialect.detect_suffix(getattr(template, "source", "") or "")
            self.think_open, self.think_end = f"<think{_hy_s}>", f"</think{_hy_s}>"
        else:
            self.think_open, self.think_end = "<think>", THINK_END
        # #567: a prompt re-encodes only what follows the last special token it shares with a recent prompt (the
        # same ids as a full encode: tools/strata_tokenizer.py PromptEncoder).  Tokenizers without resume points
        # encode in full.
        self.prompts = None
        if hasattr(tokenizer, "encode_marked") and hasattr(tokenizer, "max_special_len"):
            from strata_tokenizer import PromptEncoder
            # one kept prompt per conversation the engine's cache can hold (--conversation-cache-slots); the
            # encoder's own default without that setting
            slots = conversation_slots(engine)
            self.prompts = PromptEncoder(tokenizer, keep=slots) if slots is not None and slots > 0 \
                else PromptEncoder(tokenizer)

    def mask_available(self) -> bool:
        """The engine takes token masks and llguidance is importable: a JSON response format is worth
        wiring even with tools (the answer|calls grammar masks the turn).  Bare test engines without
        the INFO key fall back to the prompt directive and the validation after the turn."""
        return bool(getattr(self.engine, "supports_mask", False)) and constrain.available()

    def _with_constraint(self, sampling, tools, thinking, force=None):
        """A JSON response format on an engine that takes token masks: the request's sampling with a fresh
        serve/constrain.Constraint for this pass (the schema, and with tools also a tool call).  Anything else -
        no format, an older engine, llguidance missing, a schema llguidance cannot compile - leaves it as it was:
        the prompt directive and the validation after the turn."""
        fmt = constrain.format_of(sampling) if isinstance(sampling, dict) else None
        custom_entries = sampling.get(responses_api.CUSTOM_CALLS_KEY) if isinstance(sampling, dict) else None
        custom_calls = False
        if fmt is None and custom_entries and force is None:
            fmt = {"type": "custom_calls", "entries": custom_entries}
            custom_calls = True
        elif fmt is None and os.environ.get("STRATA_TOOL_MASK") == "1" and tools and force is None:
            # T6 (bare tool calls, opt-in): no JSON format but tools are offered - constrain the call itself
            fmt = {"type": "bare"}
        if fmt is None or force is not None:
            # a forced tool_choice appends the call's opening tag to the prompt; the grammar starts at that
            # tag and would wait for one that is already there - the directive and the validation stand in
            return sampling
        if not getattr(self.engine, "supports_mask", False):
            constrain.note_once("constrained decoding off: the engine does not take token masks (an engine with "
                                "token_mask=1 or 2 in its INFO line is needed); JSON is validated after the turn")
            return sampling
        if not constrain.available():
            constrain.note_once("constrained decoding off: python -m pip install llguidance to turn it on; JSON is "
                                "validated after the turn")
            return sampling
        try:
            vocab = self.__dict__.get("_llg_vocab")
            if vocab is None:
                vocab = self.__dict__.setdefault("_llg_vocab", constrain.Vocab(self.tok, self.stop_ids))
            # T3a opt-in (default off): STRATA_TOOL_NAME_ENUM=1 enumerates the request's declared tool names
            # in the grammar.  The names come from the very tools array this request rendered (the same
            # template_tools()/openai_tools() result the route built) - never from a later routes() call.
            names = constrain.safe_tool_names(tools) if os.environ.get("STRATA_TOOL_NAME_ENUM") == "1" else []
            c = constrain.Constraint(vocab, constrain.grammar(fmt, bool(tools), vocab, tool_names=names or None),
                                     armed=not thinking, name_enum=bool(names), custom_calls=custom_calls)
        except Exception as e:                           # noqa: BLE001 - an unsupported schema keyword, a vocab problem
            constrain.note_once(f"constrained decoding off for a request: {str(e).splitlines()[0][:200]}")
            return sampling
        constrain.note_once("constrained decoding on: JSON answers are masked token by token (llguidance)")
        return {**sampling, constrain.KEY: c}
    def set_family(self, family: str | None) -> None:
        """The model family (None: the Qwen form this server was written for)."""
        self.family = family
        self.wrap_up = qwen4_dialect.REASONING_WRAP_UP if family == "qwen4" else None
        if family == "hy4-flash":
            # hy4-flash writes `<think:TK>` and `<tool_call:TK>NAME<arg_key:TK>...`, and TK is set by the TEMPLATE
            # (`{%- set HYTK = ':6124c78e' %}`) rather than by the grammar - so it is read from the template
            # this service renders with, which is also the one the model saw. See serve/hytk.py.
            from serve import hytk
            suffix = hytk.suffix_from_template(getattr(self.template, "source", "") or "")
            if suffix is None:
                print("[strata] this pack's chat template does not look like hy4-flash's (no HYTK and no <arg_key>); "
                      "tool calls and the thinking split will not be parsed", flush=True)
            else:
                hytk.configure(suffix)
                markers = hytk.Markers(suffix)
                self.think_open = markers.think_open
                self.think_end = markers.think_close
                self.parser_cls = hytk.HyOutputParser
                self._force_text = hytk.to_hy_force
                print(f"[strata] hy4-flash markers: suffix {suffix!r} (read from the chat template)", flush=True)
        elif family == "hy4":
            suffix = hy4_dialect.detect_suffix(getattr(self.template, "source", "") or "")
            self.think_open = f"<think{suffix}>"
            self.think_end = f"</think{suffix}>"
            # The turn ends on the template's own hy_end, which is this model's eos (plus <｜hy_EOT｜> 120008 and tagged literals).
            eos = (getattr(self.tok, "special_ids", None) or {}).get("eos", None)
            hy_ends = hy4_kind.end_ids(self.tok) if hasattr(self.tok, "encode") else set()
            if eos is not None:
                self.stop_ids = (set(self.stop_ids) | {int(eos)} | hy_ends) if self.hy4 else ({int(eos)} | hy_ends)
            elif hy_ends:
                self.stop_ids = set(self.stop_ids) | hy_ends
            if not self.hy4:
                self.literals = literal_tags(list(getattr(self.tok, "control_tokens", ())) + hy4_kind.literal_tags(self.tok))
        if family == "qwen4":                                 # <|im_end|> 248046 and <|endoftext|> 248044 end a turn (serve/qwen4_dialect.py)
            self.stop_ids = set(self.stop_ids) | set(qwen4_dialect.EOS_IDS)
        if family == "deepseek41":                            # DeepSeek-V4.1-Flash-1214: parallel DSML tool calls, thinking ON, EOS id 1
            self.parser_cls = dsml.DsmlOutputParser
            self._force_text = dsml.to_dsml_force
            self.stop_ids = set(self.stop_ids) | dsv41_kind.end_ids(self.tok)
            self.literals = literal_tags(list(getattr(self.tok, "control_tokens", ())) + dsv41_kind.literal_tags(self.tok))
        if family == "nemochonk":
            self.think_end = nemochonk_dialect.THINK_CLOSE
        import serve.frontend as _frontend
        _frontend.use_family(family)

    _force_text = None
    wrap_up = None          # the family's own wrap-up of a thinking budget (set_family); None: the Qwen form's

    def wrap_up_text(self, parser) -> str:
        """What closes the thinking when its budget is spent: the parser's own (Inkling), the family's (Qwen4), else the Qwen form's.  It has to
        end the thinking the way the chat template renders it: the next turn's history then continues the stream the engine holds."""
        return getattr(parser, "wrap_up", None) or self.wrap_up or REASONING_WRAP_UP.replace(THINK_END, self.think_end)

    def force_text(self, force):
        """forced_call's opening of the call the reply must make, in this model's spelling."""
        return self._force_text(force) if self._force_text is not None else force

    def _supports_logit_bias(self) -> bool:
        """The engine takes token biases (its INFO says so) and is not the all-cards split engine or one of the
        standalone engines that refuse logit_bias - the same rules logit_bias.validate_request and refuse_for_split enforce."""
        return bool(getattr(self.engine, "info", {}).get("logit_bias") == 1
                    and not getattr(self.engine, "split_engine", False)
                    and not getattr(self.engine, "hy4_engine", False)
                    and not getattr(self.engine, "inkling_engine", False)
                    and not getattr(self.engine, "ling32_engine", False)
                    and not getattr(self.engine, "nemochonk_engine", False)
                    and not getattr(self.engine, "muse_engine", False)
                    and not getattr(self.engine, "dsv41_engine", False)
                    and not getattr(self.engine, "q4s_engine", False))

    def tool_call_ban_ids(self) -> tuple[int, ...]:
        """#8649 / #7546: the vocabulary ids of the single special tokens that open a tool call in the active parser's
        dialect (parser_cls.tool_call_openers(), the one accessor every parser defines).  tool_choice "none" bans them
        so the model cannot start a call although its tools stay in the prompt.  A tokenizer whose specials are not a
        {tag: id} map (the ByteTokenizer, '<' there being ordinary text; a {tag: True} presence map) gets nothing -
        never ban a multi-token, an ASCII string or a bool (True is an int, but it means "present", not token id 1)."""
        specials = getattr(self.tok, "special_tokens", None)
        if not isinstance(specials, dict):
            return ()
        openers = getattr(self.parser_cls, "tool_call_openers", lambda: ())()
        n_vocab = len(getattr(self.tok, "tokens", ())) or None
        ids = {tid for tid in (specials.get(tag) for tag in openers)
               if isinstance(tid, int) and not isinstance(tid, bool)
               and tid >= 0 and (n_vocab is None or tid < n_vocab)}
        return tuple(sorted(ids))

    def loaded(self) -> bool:
        return not hasattr(self.engine, "alive") or self.engine.alive()

    @property
    def has_mtp(self) -> bool:
        """True when the underlying engine has MTP (Multi-Token Prediction) drafting enabled."""
        if getattr(self, "_has_mtp", None) is not None:
            return bool(self._has_mtp)
        spawn = getattr(self.engine, "spawn", None)
        if spawn and len(spawn) > 1 and isinstance(spawn[1], (list, tuple)):
            args = spawn[1]
            if "--mtp" in args:
                idx = args.index("--mtp")
                if idx + 1 < len(args):
                    val = str(args[idx + 1]).lower()
                    if val not in ("off", "0", "false"):
                        return True
                else:
                    return True
        info = getattr(self.engine, "info", None)
        if isinstance(info, dict) and info.get("has_mtp"):
            return True
        return False

    @has_mtp.setter
    def has_mtp(self, val: bool | None) -> None:
        self._has_mtp = val

    def _think_ban_ids(self) -> tuple[int, ...]:
        """#5839/#9245: end-token ids banned during thinking passes when think_eos_ban is on, or () if unsupported."""
        if not self.think_eos_ban or self.hy4 or self.inkling or getattr(self, "q4s", False):
            return ()
        info = getattr(self.engine, "info", None)
        if not isinstance(info, dict) or info.get("logit_bias") != 1:
            return ()
        if getattr(self.engine, "split_engine", False):
            return ()
        te = self.tok.encode(self.think_end, parse_special=True)
        think_end_id = te[0] if len(te) == 1 else None
        tokens = getattr(self.tok, "tokens", None)
        vocab = len(tokens) if isinstance(tokens, (list, tuple)) and len(tokens) else None
        return tuple(sorted(
            i for i in self.stop_ids
            if isinstance(i, int) and i >= 0 and i != think_end_id and (vocab is None or i < vocab)
        ))

    def admission_limit(self) -> int | None:
        if self.max_queue is None:
            return None
        return max(1, int(getattr(self.engine, "batch", 0) or 0)) + self.max_queue

    def _terminal_event_locked(self, request_id: str, event: str, outcome: str | None = None) -> None:
        """Append one redacted transition while holding status_lock; never include request content."""
        if event not in ("queued", "admitted", "reading", "first_token", "finished", "cancelled",
                         "disconnected", "timeout", "error"):
            return
        if outcome is not None and outcome not in ("stop", "length", "cancel", "disconnect", "timeout", "error"):
            outcome = "error"
        self.terminal_event_seq += 1
        row = {"seq": self.terminal_event_seq, "at": time.time(),
               "request_id": request_id, "event": event}
        if outcome is not None:
            row["outcome"] = outcome
        self.terminal_events.append(row)

    def reserve_inference(self) -> bool | None:
        """Reserve one bounded HTTP inference call before response headers are written."""
        with self.status_lock:
            if self.draining:
                return None
            limit = self.admission_limit()
            if limit is not None and self.admission_reserved >= limit:
                self.admission_rejected += 1
                return False
            self.admission_reserved += 1
            return True

    def release_inference(self) -> None:
        with self.admission_changed:
            self.admission_reserved -= 1
            self.admission_changed.notify_all()

    def note_client_disconnect(self, cancel: threading.Event, why: str = "the client closed its connection") -> None:
        """Cancel once; count only work that was still queued or active when the client left.  `why` is kept on the
        event: the request's `done:` line says who ended it (#10201: "cancel=True" alone did not tell a client that hung
        up from a write that failed, and the reporter could not tell which of his requests the client had given up)."""
        with self.status_lock:
            if not cancel.is_set():
                request_id = getattr(cancel, "_strata_request_id", None)
                active = request_id in self.terminal_requests
                if getattr(cancel, "_strata_cancel_why", None) is None:
                    cancel._strata_cancel_why = why
                cancel.set()
                if active:
                    self.client_disconnect_cancels += 1

    @contextlib.contextmanager
    def _inference_fifo(self, deadline: float | None, cancel: threading.Event | None = None):
        if deadline is None:
            with self.fifo:
                yield
            return
        since = time.perf_counter()
        while True:
            if cancel is not None and cancel.is_set():
                raise QueueCancelled("the client disconnected while waiting for the engine")
            left = deadline - time.monotonic()
            if left <= 0:
                raise QueueWaitExpired("the inference queue wait deadline expired; retry later")
            if self.fifo.acquire(timeout=min(0.1, left), since=since):
                break
        try:
            if cancel is not None and cancel.is_set():
                raise QueueCancelled("the client disconnected while waiting for the engine")
            if time.monotonic() >= deadline:
                raise QueueWaitExpired("the inference queue wait deadline expired; retry later")
            yield
        finally:
            self.fifo.release()

    def begin_drain(self) -> int:
        """Stop new inference admission and return the number of owned calls to drain."""
        with self.admission_changed:
            self.draining = True
            self.admission_changed.notify_all()
            return self.admission_reserved

    def wait_for_drain(self, timeout: float) -> int:
        """Wait for reserved inference calls; return the number still in flight."""
        deadline = time.monotonic() + max(0.0, timeout)
        with self.admission_changed:
            while self.admission_reserved:
                left = deadline - time.monotonic()
                if left <= 0:
                    break
                self.admission_changed.wait(left)
            return self.admission_reserved

    def cancel_owned_requests(self) -> int:
        """Cancel only requests admitted by this Service, never unrelated GPU work."""
        with self.status_lock:
            active = list(self.active_cancels)
        for cancel in active:
            cancel.set()
        return len(active)

    def slot_action(self, slot: str, action: str, filename) -> tuple[int, dict]:
        """llama-server's POST /slots/{id}?action=save|restore {"filename": ...}: the conversation the engine holds,
        to or from a file in slot_save_path.  -> (HTTP status, body)."""
        def error(code, message):
            return code, {"error": {"code": code, "message": message,
                                    "type": "invalid_request_error" if code < 500 else "server_error"}}
        if self.model_arch == "hy4-flash":
            return error(501, "hy4-flash does not support session files")
        if not self.slot_save_path or not hasattr(self.engine, "session_file"):
            return error(501, "slot save/restore is disabled (start the server with --slot-save-path DIR)")
        if getattr(self.engine, "batch", 0):
            # #465 parallel requests do not hold the FIFO and share the engine's control lines: a session file
            # could interleave with a request being admitted, so the two are not combined (the engine refuses too)
            return error(501, "slot save/restore is not available with parallel requests (\"parallel\" / --batch)")
        if slot != "0":
            return error(400, "this server has one slot: 0")
        if action not in ("save", "restore"):
            return error(400, "action must be save or restore")
        why = slot_filename_problem(filename)
        if why:
            return error(400, f"filename {why}")
        path = os.path.join(self.slot_save_path, filename)
        if action == "restore":
            try:
                os.lstat(path)                              # the engine opens it without following a link
            except OSError:
                return error(404, f"no saved session named {filename}")
        self.last_request_at = time.time()                  # the idle unload counts this as activity
        with self.status_lock:
            self.status["queued"] += 1
        waiting = True
        try:
            with self.fifo:
                with self.status_lock:
                    self.status["queued"] -= 1
                waiting = False
                if action == "save" and self._last_request_mongrelkv:
                    return error(400, "MongrelKV-isolated conversations cannot be saved to slot session files")
                if not self.loaded():
                    return error(503, "the model is not loaded")
                with self.status_lock:
                    self.status.update(busy=True, phase="saving the session" if action == "save"
                                       else "restoring a session", started=time.time(), first_token=None,
                                       prompt_tokens=None, generated=None, max_tokens=None)
                try:
                    if action == 'save' and getattr(self.engine, 'session_save_reclaim', False):
                        from serve.session_save_retry import session_file
                        r = session_file(self, action, path, SessionRefused)
                    else:
                        r = self.engine.session_file(action, path)
                except SessionRefused as e:
                    body = error(e.status, str(e))
                    body[1]["error"]["kind"] = e.kind
                    if e.published:
                        body[1]["error"]["published"] = True
                    return body
                except ValueError as e:                     # the request itself (an invalid command)
                    return error(400, str(e))
                finally:
                    with self.status_lock:
                        self.status["busy"] = False
                    self.last_request_at = time.time()
        finally:
            if waiting:                                     # never reached the FIFO (an exception while waiting)
                with self.status_lock:
                    self.status["queued"] -= 1
        if action == "save":
            return 200, {"id_slot": 0, "filename": filename, "n_saved": r["tokens"], "n_written": r["bytes"],
                         "timings": {"save_ms": r["ms"]}}
        return 200, {"id_slot": 0, "filename": filename, "n_restored": r["tokens"], "n_read": r["bytes"],
                     "timings": {"restore_ms": r["ms"]}}

    def set_aliases(self, aliases) -> None:
        """#297: the config's `aliases` - a list of names (or one comma-separated string), like llama-server's --alias.
        ValueError for anything else."""
        if aliases is None:
            aliases = []
        if isinstance(aliases, str):
            aliases = aliases.split(",")
        if not isinstance(aliases, list) or not all(isinstance(x, str) for x in aliases):
            raise ValueError(f"aliases={aliases!r}: expected a list of model names")
        names = []
        for x in (x.strip() for x in aliases):
            if x and x != self.model and x not in names:
                names.append(x)
        self.aliases = names

    def model_names(self) -> list[str]:
        return [self.model, *self.aliases]

    def model_for(self, req) -> str:
        """The name to answer with: the request's own when it is the model's name or an alias (#297), else the model's.
        Other names are still served, as before."""
        asked = req.get("model") if isinstance(req, dict) else None
        return asked if isinstance(asked, str) and asked in self.aliases else self.model

    _STRATA_MODEL_PREFIXES = (
        "inkling-2-mini", "hy4-flash", "ling-3.2-air", "muse-glimmer", "qwen3.8-flash-next", "qwen3.6-", "qwen3.5-", "ornith-1.5-",
    )
    # #6778: the catalog's own size names ("iq3_s", "q2_0", "ud-q4_k_xl", "ud-iq4_xs-v31", "sq-15", "gyro-s") are Strata ids
    # too: a client set to one of them while another size is loaded gets the error, not the loaded model's answer.
    _STRATA_SIZE_NAME = re.compile(r"(?:(?:ud-)?i?q\d_[0-9a-z_]+(?:-v\d+)?|sq-\d+|gyro-[a-z])\Z")
    _FAMILY_PREFIX = re.compile(r"(?:qwen3\.8-flash-next|qwen3\.6-35b-a3b|ornith-1\.5-35b-a3b|hy4-flash|inkling-2-mini|ling-3\.2-air|muse-glimmer)-")

    @classmethod
    def is_strata_model_id(cls, asked_l: str) -> bool:
        return asked_l.startswith(cls._STRATA_MODEL_PREFIXES) or bool(cls._STRATA_SIZE_NAME.match(asked_l))

    def check_model(self, req) -> dict | None:
        """#6621: reject mismatched Strata catalog model IDs (e.g. requesting `inkling-2-mini-sq-10` while Qwen is
        loaded) and, when strict_model is enabled (--strict-model / strict_model: true / STRATA_STRICT_MODEL=1), any
        unrecognized model ID.  Generic client placeholders ('gpt-4', 'x', etc.) and the loaded model's family base
        alias (e.g. 'hy4-flash' when serving 'hy4-flash-sq-64') stay accepted by default (#297).
        any_model (--any-model / any_model: true / STRATA_ANY_MODEL=1) skips the check: every name gets the loaded
        model, matching OpenAI-compatible servers and Strata prior to #6621."""
        if self.any_model:
            return None
        asked = req.get("model") if isinstance(req, dict) else None
        if not isinstance(asked, str) or not asked.strip():
            return None
        asked_s = asked.strip()
        names = self.model_names()
        if asked_s in names:
            return None
        asked_l = asked_s.lower()
        loaded_l = {n.strip().lower() for n in names if n}
        if asked_l in loaded_l:
            return None
        bare = lambda s: self._FAMILY_PREFIX.sub("", s, count=1)       # noqa: E731 - "qwen3.8-flash-next-iq3_s" is "iq3_s"
        if bare(asked_l) in {bare(n) for n in loaded_l}:
            return None
        if not self.strict_model:
            if any(n.startswith(asked_l + "-") for n in loaded_l):
                return None
            if ((self.hy4 or getattr(self, "family", None) == "hy4-flash") and asked_l == "hy4-flash") or (self.inkling and asked_l == "inkling-2-mini") or (getattr(self, "ling32", False) and asked_l == "ling-3.2-air") or (getattr(self, "nemochonk", False) and asked_l in nemochonk_kind.MODEL_IDS) or (getattr(self, "muse", False) and asked_l == muse_kind.ARCH):
                return None
        is_strata_id = self.is_strata_model_id(asked_l)
        if not self.strict_model and not is_strata_id:
            return None
        aliases_note = f" (aliases: {', '.join(self.aliases)})" if self.aliases else ""
        return {
            "message": f"The model '{asked_s}' is not loaded; currently serving '{self.model}'{aliases_note}",
            "type": "invalid_request_error",
            "param": "model",
            "code": "model_not_found",
        }

    def reported_ctx(self) -> int:
        """The context the endpoints report (/v1/status, /v1/models, /props, /health, /slots, /metrics): the engine's,
        or the last one it reported while it restarts (max_context is 0 until READY, and a client that sizes its
        prompt from it would send nothing, #351).  Reporting only: requests are checked in prepare()."""
        return int(getattr(self.engine, "max_context", 0) or getattr(self.engine, "known_ctx", 0) or 0)

    def default_output_cap(self):
        """The cap a request that names none gets, on all three APIs: the web app's Chat setting for max_tokens when
        it is a positive number (the server sends it for every request that carries none), else the run config's
        top-level "max_tokens" (checked at start, max_tokens_from_config).  None: no cap, the request may use the
        room the context leaves.  One reader, so /v1/models, /props and the three handlers cannot disagree."""
        shared = self.shared.get("max_tokens")
        if isinstance(shared, int) and not isinstance(shared, bool) and shared > 0:
            return shared
        return self.config_output_cap

    def output_cap(self) -> int:
        """#6402: the most tokens one answer may run to, for a client that sizes a request from /v1/models.  That is
        the room the context itself leaves (ctx - CTX_SLACK, the margin prepare() enforces) - a request with no
        max_tokens gets exactly that - lowered by default_output_cap() when that is smaller.  No prompt is counted
        here: a prompt shortens the room at request time, and fit_max_tokens shortens a request to what is left."""
        room = max(0, self.reported_ctx() - CTX_SLACK)
        cap = self.default_output_cap()
        if cap:
            room = min(room, cap)
        return room

    def has_vision(self) -> bool:
        """Whether this server can read images: either a separate vision encoder (Flash-Next)
        or an in-process Hy4-Flash / Inkling-2-Mini / Ling-3.2-Air / Qwen4 (strata-q4-lite) engine that reported `images=1`."""
        if self.vision is not None:
            # A Strata engine started without --vision refuses every picture ("this engine was started without
            # --vision"): a start rule can take the switch out after the reader was made from the config's "vision"
            # section (Qwen4's: an engine or build that reads no pictures).  /health, /v1/models and the ready line
            # then said images were on.  The reader alone is not enough; an engine that keeps no start arguments
            # (a stand-in, a replica set) is taken at the config's word, as before.
            spawn = getattr(self.engine, "spawn", None)
            if isinstance(spawn, tuple) and len(spawn) > 1 and isinstance(spawn[1], list):
                if isinstance(self.vision, ds_pictures.DsPictures):
                    if not (ds_pictures.vision_wanted(spawn[1]) and any(flag in spawn[1] for flag in ("--mmproj", "--pack"))):
                        return False
                else:
                    flags = ("--vision", "--vision-shard") if isinstance(self.vision, Hy4FlashPictures) else ("--vision",)
                    if not any(flag in spawn[1] for flag in flags):
                        return False
            return True
        hy4_inline = self.hy4 or (getattr(self, "model_arch", None) == "hy4-flash" and getattr(self, "backend", None) in ("hip", "sycl"))
        return bool((hy4_inline or self.inkling or getattr(self, "ling32", False) or getattr(self, "nemochonk", False) or getattr(self, "muse", False)) and (getattr(self.engine, "info", None) or {}).get("images") == 1)

    def inkling_default_budget(self, effort) -> int:
        """Inkling's default thinking budget at a level: STRATA_INKLING_THINKING_BUDGET (or the config's inkling_thinking_budget) names one number
        for every level (0: none); else the level's own (INKLING_BUDGET_BY_EFFORT)."""
        if self.inkling_thinking_budget is not None:
            return self.inkling_thinking_budget
        word = effort if isinstance(effort, str) and effort in INKLING_BUDGET_BY_EFFORT else None
        if word is None and effort is not None:                       # a number between the words: the next word up
            try:
                x = float(effort)
                word = next(k for k, v in inkling_dialect.EFFORT_LEVEL.items() if v >= x)
            except (TypeError, ValueError, StopIteration):
                word = None
        return INKLING_BUDGET_BY_EFFORT.get(word or inkling_dialect.normalize_effort(None), INKLING_BUDGET_BY_EFFORT["low"])

    def reasoning_budget(self, req, announce: bool = False) -> int | None:
        """#123: the most tokens this request may think, or None: the request's `reasoning_budget_tokens` (or, as
        llama.cpp reads it, `thinking_budget_tokens`; or vLLM's `thinking_token_budget`, or Qwen's `thinking_budget`: the
        three names pi's thinkingTokenBudgetField can send), else the config's.  The request's own `reasoning_budget_tokens`
        wins; of the other names the first in that order does.  0 (or less) means no budget, so a request can
        turn a configured one off.  ValueError (a 400) for anything that is not a whole number."""
        req = req if isinstance(req, dict) else {}
        value = req.get("reasoning_budget_tokens")
        for alias in ("thinking_token_budget", "thinking_budget", "thinking_budget_tokens"):
            if value is None:                            # a null does not hide the other names
                value = req.get(alias)
        from_client = value is not None
        if value is None:
            effort_key = str(req.get("strata_effort") or req.get("reasoning_effort") or "").strip().lower()
            by_effort = getattr(self, "reasoning_budget_by_effort", None) or {}
            if effort_key and effort_key in by_effort:
                value = by_effort[effort_key]
            else:
                value = self.reasoning_budget_tokens
            if not value and not self.reasoning_budget_configured and getattr(self, "inkling", False):
                value = self.inkling_default_budget(req.get("strata_effort"))   # Inkling: a default by level when neither the request nor the config says (0 = none)
        if isinstance(value, float) and value.is_integer():
            value = int(value)
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"reasoning_budget_tokens={value!r}: expected a whole number of tokens (0: no budget)")
        if (from_client and value > 0 and req.get("strata_default_thinking_budget") is True and getattr(self, "inkling", False)
                and getattr(self, "inkling_budget_cap", True)):
            # #7133 (owner, option B): only Claude Code's own default (thinking.budget_tokens 31999 on /v1/messages, marked by the frontend) is held to the default of its level
            # (0: no default configured, so no cap); every other number a client sends goes through as it was
            cap = self.inkling_default_budget(req.get("strata_effort"))
            if cap and value > cap:
                if announce and not self.inkling_budget_cap_said:
                    self.inkling_budget_cap_said = True
                    print(f"[strata] the client's default thinking budget of {value} tokens is held to {cap} for Inkling at this level "
                          "(inkling_budget_cap false in the run config, or STRATA_INKLING_BUDGET_CAP=0, keeps the full budget)", flush=True)
                value = cap
        return value if value > 0 else None

    def _release_orphan_encoder(self) -> bool:
        """The engine is not running but its picture encoder still is (the engine died under a request; the encoder is a process of its own): stop it,
        and its VRAM goes back, so the free-VRAM check does not count this server's own encoder as "another program" and refuse every load after
        it, and the load that follows starts it again together with the engine (#4352). True when an encoder was stopped."""
        vision = self.vision
        if vision is None or not hasattr(vision, "alive") or not hasattr(vision, "unload") or self.loaded():
            return False
        try:
            if not vision.alive():
                return False
            print("[strata] the engine is not running but its picture encoder is: stopping the encoder to give its memory back", flush=True)
            vision.unload()
            self.vision_held = False
            return True
        except Exception as e:                              # noqa: BLE001 - freeing memory never turns a request into a crash
            print(f"[strata] the picture encoder could not be stopped: {e}", flush=True)
            return False

    def _vision_down(self) -> bool:
        """The encoder should run and does not (the engine's load starts it again).  An elastic encoder is down
        between pictures by design: it starts in the image turn (_vision_up), not with the engine."""
        return (self.vision is not None and hasattr(self.vision, "alive") and not self.vision.alive()
                and not getattr(self.vision, "elastic", False))

    def _cli_vram_reserve_mib(self) -> int:
        """Configured CLI --vram-reserve-mib of the running engine (0 when unset)."""
        spawn = getattr(self.engine, "spawn", None)
        args = spawn[1] if isinstance(spawn, (list, tuple)) and len(spawn) > 1 and isinstance(spawn[1], (list, tuple)) else ()
        for i in range(len(args) - 1):
            if str(args[i]) == "--vram-reserve-mib":
                try:
                    val = int(float(args[i + 1]))
                    if val > 0:
                        return val
                except (TypeError, ValueError):
                    pass
        return 0

    def _engine_reserve(self) -> int | None:
        """The VRAM the engine keeps free for other programs outside an elastic encoder's turn: the last POST /v1/vram
        reserve, or the engine's configured CLI --vram-reserve-mib (0 when unset) so elastic vision borrows on top of
        any CLI reserve instead of overriding it to 0."""
        return self.vram_reserve if self.vram_reserve_asked else self._cli_vram_reserve_mib()

    def _engine_has_vram_command(self) -> bool:
        """Does the running engine know the VRAM command?  The Strata engine says so in its INFO line (vram_elastic=0 or 1, every engine
        since 0.1.39; 0 refuses the command with its reason).  The Qwen3.6 engine path (src/qwen35/q36_engine.cu) reports no such key and
        has no such command: it answered "VRAM n" with its usage text ("expected: GEN <max_new> ..."), 0.2.15 release test."""
        return "vram_elastic" in (getattr(self.engine, "info", None) or {})

    def _vision_all_cached(self, sources: list, *, strict: bool = True) -> bool:
        fn = getattr(self.vision, "all_cached", None)
        if fn is None:
            return False
        try:
            return bool(fn(sources, strict=strict))
        except TypeError:
            return bool(fn(sources))

    def _vision_target_device(self) -> int | None:
        """Target GPU device ordinal (engine CUDA_VISIBLE_DEVICES / stage index) for multi-GPU single-device VRAM borrowing (#12644)."""
        v = self.vision
        gpus = getattr(self, "gpus", None)
        if not isinstance(gpus, (list, tuple)) or not gpus:
            cfg = getattr(self, "cfg", None)
            if isinstance(cfg, dict):
                gpus = ordered_gpus(cfg)
        if v is not None and getattr(v, "cuda_device", None) is not None:
            try:
                phys = int(v.cuda_device)
            except (TypeError, ValueError):
                phys = None
            if phys is not None:
                if isinstance(gpus, (list, tuple)) and gpus:
                    return gpus.index(phys) if phys in gpus else None
                return phys
        if isinstance(gpus, (list, tuple)) and len(gpus) > 1:
            return 0
        return None

    def _engine_vram_call(self, reserve_mib: int | None, device: int | None = None) -> dict:
        if device is not None:
            try:
                return self.engine.vram(reserve_mib, device=device)
            except TypeError:
                pass
        return self.engine.vram(reserve_mib)

    def _vision_up(self):
        """The image turn's start for an elastic encoder that is not running (the caller holds self.fifo): the expert
        cache first keeps the encoder's elastic_mib of VRAM free on top of the reserve, then the encoder starts (or
        fast-reloads via RELOAD if unloaded in-process). If the cache cannot shrink the encoder starts anyway, with
        automatic CPU fallback if VRAM is insufficient. A CPU reader uses no VRAM: it just starts."""
        v = self.vision
        if not getattr(v, "elastic", False):
            return
        if v.alive() and not getattr(v, "gpu_unloaded", False):
            return
        if getattr(v, "cpu_only", False):               # a CPU reader needs no VRAM, so the cache is not asked
            t0 = time.time()
            try:
                v.restart()
            except Exception as e:
                raise EngineDied(f"the image encoder failed to start: {e}") from e
            print(f"[strata] images: the image encoder started in {time.time() - t0:.1f} s, on the CPU", flush=True)
            return
        if self.loaded() and not self._engine_has_vram_command():
            self.vision_no_shrink = self.vision_no_shrink_said = True      # the Qwen3.6 engine: no VRAM command (it would answer with its usage text)
        vis_dev = self._vision_target_device()
        self.vision_last_vram_out = None
        if hasattr(self.engine, "vram") and self.loaded() and not self.vision_no_shrink:
            try:
                out = self._engine_vram_call((self._engine_reserve() or 0) + v.elastic_mib, device=vis_dev)
                self.vision_held = True
                self.vision_last_vram_out = out if isinstance(out, dict) else None
                dev_tag = f" on GPU {vis_dev}" if vis_dev is not None else ""
                print(f"[strata] images: the expert cache keeps {v.elastic_mib} MiB free{dev_tag} for the image encoder "
                      f"({out.get('expert_cache_mib')} of {out.get('expert_cache_full_mib')} MiB left)", flush=True)
            except ValueError as e:
                self.vision_no_shrink = "--vram-elastic" in str(e)     # an engine that never shrinks: not asked again
                note = "" if self.vision_no_shrink and self.vision_no_shrink_said else f" ({e})"
                self.vision_no_shrink_said = True
                self._vision_room_check(v, note)
        elif self.vision_no_shrink:
            self._vision_room_check(v, "")
        if self.vision_held:
            time.sleep(0.05 if getattr(v, "gpu_unloaded", False) else 0.2)   # let driver free-VRAM counter reflect release
        free0, t0 = self.free_vram_mib(), time.time()
        reloading = v.alive() and getattr(v, "gpu_unloaded", False)
        try:
            if reloading and hasattr(v, "reload_gpu"):
                v.reload_gpu()
            else:
                v.restart()
        except Exception as e:      # a 503 as for a non-elastic encoder at a load, not a dropped connection
            raise EngineDied(f"the image encoder failed to start: {e}") from e
        free1 = self.free_vram_mib()
        took = f", {free0 - free1} MiB of VRAM" if free0 is not None and free1 is not None else ""
        on_cpu = getattr(v, "on_cpu", False)
        verb = "reloaded" if reloading and not on_cpu else "started"
        print(f"[strata] images: the image encoder {verb} in {time.time() - t0:.2f} s{', on the CPU' if on_cpu else took}", flush=True)
        if on_cpu and self.vision_held and hasattr(self.engine, "vram") and self.loaded():
            # the CPU reader needs no VRAM: the cache takes back what it made room for
            try:
                self._vision_give_back()
            except ValueError as e:
                print(f"[strata] images: the expert cache did not grow back ({e})", flush=True)
            self.vision_held = False
        elif not on_cpu:
            self._cancel_vision_settle()

    def _cancel_vision_settle(self) -> None:
        t = getattr(self, "_vision_settle_timer", None)
        if t is not None:
            t.cancel()
            self._vision_settle_timer = None

    def _vision_give_back(self, waits=None) -> dict:
        """The image encoder is off the card (the caller holds self.fifo): the expert cache takes back what it gave, as far as the
        reserve allows.  Windows still shows the engine too little free VRAM then, so a cache that is not whole is asked for again
        after each of `waits`, between two requests (#12844)."""
        self._cancel_vision_settle()
        waits = VRAM_SETTLE_S if waits is None else waits
        out = self._engine_vram_call(self._engine_reserve(), device=self._vision_target_device())
        if waits and (out.get("expert_cache_mib") or 0) < (out.get("expert_cache_full_mib") or 0):
            t = threading.Timer(waits[0], self._vision_settle, (waits[1:],))
            t.daemon = True
            self._vision_settle_timer = t
            t.start()
        return out

    def _vision_settle(self, waits):
        try:
            with self.fifo:
                if not self.loaded() or self.vision_held:    # (an encoder that is up: its end asks)
                    return
                out = self._vision_give_back(waits)
            if (out.get("expert_cache_mib") or 0) >= (out.get("expert_cache_full_mib") or 0):
                print(f"[strata] images: the expert cache is whole again ({out.get('expert_cache_mib')} MiB)", flush=True)
        except (ValueError, EngineDied) as e:
            print(f"[strata] images: the expert cache did not grow back ({e})", flush=True)

    def _vision_post_encode(self):
        """Universal ALL-GPU Dynamic Elastic Vision (v0.2.47): immediately after image encoding completes (caller holds
        self.fifo), release Vision VRAM (UNLOAD) and re-promote experts Host RAM -> GPU so 0 MiB sits idle during
        decode (0% decode regression). Auto Warm-Keep ONLY when 100% of experts stayed resident AND >= ViT + 1 GiB
        remains free."""
        v = self.vision
        if not getattr(v, "elastic", False) or not getattr(v, "immediate_release", False):
            return
        if getattr(v, "cpu_only", False):
            return
        if not (self.vision_held or (v.alive() and not getattr(v, "gpu_unloaded", False))):
            return
        vout = getattr(self, "vision_last_vram_out", None) or {}
        cur_mib = vout.get("expert_cache_mib")
        full_mib = vout.get("expert_cache_full_mib")
        all_resident = (cur_mib is not None and full_mib is not None and cur_mib >= full_mib)
        free_after = self.free_vram_mib()
        warm_keep = (not getattr(v, "on_cpu", False)) and all_resident and (
            free_after is not None and free_after >= v.elastic_mib + 1024
        )
        if warm_keep:
            return
        if hasattr(v, "unload_gpu"):
            v.unload_gpu()
        else:
            v.unload()
        back = ""
        if self.vision_held and hasattr(self.engine, "vram") and self.loaded():
            try:
                out = self._vision_give_back()
                back = (f"; experts restored ({out.get('expert_cache_mib')} of "
                        f"{out.get('expert_cache_full_mib')} MiB)")
            except ValueError as e:
                back = f" (expert restore skipped: {e})"
            self.vision_held = False
        print(f"[strata] images: elastic vision released immediately (0 MiB idle VRAM{back})", flush=True)

    def _vision_room_check(self, v, note: str):
        """The expert cache cannot make room: the GPU reader goes into the VRAM that is free, if that is READER_NEEDS_MIB, else the
        CPU reader reads (a picture is read right either way)."""
        free = self.free_vram_mib()
        need = min(v.elastic_mib, READER_NEEDS_MIB)
        if free is not None and free < need and getattr(v, "use_cpu", lambda: False)():
            print(f"[strata] images: only {free} MiB of VRAM is free and the GPU reader needs about {need}{note}: this picture is "
                  "read on the CPU", flush=True)
        elif note:
            print(f"[strata] images: the expert cache did not make room for the image encoder{note}; starting it anyway", flush=True)

    def _vision_idle_down(self, force: bool = False) -> str:
        """An elastic encoder idle for elastic_idle_s (or force) stops, and the expert cache takes its VRAM back:
        "down", "busy" (a request holds the turn, or a picture came more recently) or "nothing" (not elastic or not
        holding anything)."""
        v = self.vision
        if not getattr(v, "elastic", False) or not (self.vision_held or v.alive()):
            return "nothing"
        if not force and time.time() - self.last_image_at < v.elastic_idle_s:
            return "busy"
        if not self.fifo.acquire(blocking=False):
            return "busy"
        try:
            v.unload()
            back = ""
            if self.vision_held and hasattr(self.engine, "vram") and self.loaded():
                out = self._vision_give_back()
                back = (f"; the expert cache took its VRAM back ({out.get('expert_cache_mib')} of "
                        f"{out.get('expert_cache_full_mib')} MiB)")
            # also when the cache never made room (a layer split, an engine without --vram-elastic): the stop happened
            print(f"[strata] images: the image encoder stopped after {v.elastic_idle_s:g} s without a picture{back}",
                  flush=True)
            self.vision_held = False
            return "down"
        finally:
            self.fifo.release()

    def start_vision_idle(self):
        v = self.vision
        if not getattr(v, "elastic", False):
            return
        print(f"[strata] images: the image encoder starts with the first picture and stops after {v.elastic_idle_s:g} s "
              f"without one", flush=True)

        def loop():
            while True:
                time.sleep(max(1.0, min(30.0, v.elastic_idle_s / 4)))
                try:
                    self._vision_idle_down()
                except Exception as e:                 # tried again at the next turn; the thread keeps running
                    print(f"[strata] images: stopping the idle image encoder: {e}", flush=True)
        threading.Thread(target=loop, daemon=True).start()

    def free_vram_mib(self) -> int | None:
        """Free VRAM on the engine's (first) GPU, from the backend's reader - NVML, the amdgpu sysfs files (#301) or
        IOKit on macOS (Metal backend); on an integrated Intel GPU what the system can still give it (#6448) - through
        telemetry.free_vram_mib; None when it can't be read (then nothing is refused)."""
        try:
            from serve.telemetry import free_vram_mib
            return free_vram_mib(int(getattr(self, "gpu_index", 0) or 0), amd=getattr(self, "backend", None) == "hip",
                                 intel=getattr(self, "backend", None) == "sycl")
        except Exception:
            return None

    FATAL_GPU_MAX = 4            # A15 (#10781): 4th fatal GPU error in 10 minutes stops restarts (room for cautious fallback + no-draft escalation)
    FATAL_GPU_WINDOW_S = 600.0
    DEATH_24H_WINDOW_S = 86400.0

    def _note_fatal_gpu_exit(self, code) -> None:
        """#4350 / A15 (#10781): classify any GPU-fatal phrase in engine.last_err as a fatal GPU exit."""
        why = getattr(self.engine, "last_err", None) or ""
        if not is_gpu_fatal_error(why):
            return
        pid = getattr(getattr(self.engine, "proc", None), "pid", None)
        seen = self.__dict__.setdefault("_fatal_gpu_pids", set())
        times = self.__dict__.setdefault("_fatal_gpu_times", [])
        now = time.time()
        if pid not in seen:                              # one death counts once, however many requests find it dead
            seen.add(pid)
            times.append(now)
        times[:] = [t for t in times if now - t < self.FATAL_GPU_WINDOW_S]
        detail = why[len("fatal GPU error:"):].strip() if why.lower().startswith("fatal gpu error:") else why
        print(f"[strata] the GPU reported a fatal error ({detail[:160]}); the engine ended "
              f"(exit code {code}) and is started again; the request that was running failed and can be sent again "
              f"({len(times)} of {self.FATAL_GPU_MAX} allowed in {self.FATAL_GPU_WINDOW_S / 60:g} minutes)", flush=True)
        if len(times) >= self.FATAL_GPU_MAX:
            raise EngineDied(f"the GPU reported a fatal error {len(times)} times in {self.FATAL_GPU_WINDOW_S / 60:g} minutes, so "
                             "the engine is not started again (the last: " + why[:160] + "). Check the graphics driver, the "
                             "card's temperature and power, and the log; a request after "
                             f"{self.FATAL_GPU_WINDOW_S / 60:g} minutes tries again")

    CRASH_LOOP_MAX = 4           # A15 (#10781): 4th death in 10 minutes stops restarts (1st normal, 2nd cautious, 3rd no-drafts)
    CRASH_LOOP_WINDOW_S = 600.0
    #: The engine's own words for the Q8_0 tensor-core fault (#6713: `__ldg` on shared memory in the hyper-connection kernels of engine 0.1.66): the known workaround.
    LAYER0_WORDS = ("layer 0 never rang", "operation not supported on global/shared address space")

    def _record_engine_death(self, code) -> int:
        """A15: emit one structured diagnostic line per death and return the count of deaths in the last 24h."""
        eng = self.engine
        if code is None and hasattr(eng, "exit_code"):
            try:
                code = eng.exit_code(timeout=1.0)
            except TypeError:
                code = eng.exit_code()
        pid = getattr(getattr(eng, "proc", None), "pid", None)
        seen = self.__dict__.setdefault("_death_24h_pids", set())
        times = self.__dict__.setdefault("_death_times_24h", [])
        now = time.time()
        times[:] = [t for t in times if now - t < self.DEATH_24H_WINDOW_S]
        if pid is None or pid not in seen:
            if pid is not None:
                seen.add(pid)
            times.append(now)
        info = getattr(eng, "info", None) or {}
        last_log = self._engine_last_words() if hasattr(self, "_engine_last_words") else str(getattr(eng, "last_err", "") or "")
        spawn = getattr(eng, "spawn", None)
        env_idx = _spawn_env_index(spawn) if isinstance(spawn, tuple) else -1
        env_map = spawn[env_idx] if env_idx >= 0 and isinstance(spawn[env_idx], dict) else {}
        switches = " ".join(f"{k}={v}" for k, v in sorted(env_map.items()) if k.startswith("STRATA_"))[:240]
        launcher_archs = getattr(self, "_launcher_archs", None) or ()
        record = {
            "engine": info.get("version") or getattr(eng, "exe", None) or "unknown",
            "card": info.get("gpu") or info.get("arch") or (launcher_archs[0] if launcher_archs else None) or getattr(self, "backend", None) or "unknown",
            "driver": info.get("driver") or "unknown",
            "file": getattr(eng, "model_path", None) or "unknown",
            "exit_code": code,
            "last_log": last_log[:200],
            "stage": "starting" if getattr(eng, "starting", False) else "serving",
            "switches": switches,
            "deaths_24h": len(times),
        }
        self._last_death_record = record
        print(
            f"[strata] engine-death: engine={record['engine']} card={record['card']} driver={record['driver']} "
            f"file={record['file']} exit_code={record['exit_code']} stage={record['stage']} "
            f"deaths_24h={record['deaths_24h']} switches={record['switches'] or 'default'} "
            f"last_log={record['last_log'] or 'none'}",
            flush=True,
        )
        return len(times)

    def _apply_cautious_fallback(self, deaths_24h: int, *, archs=None) -> dict | None:
        """A15/F1: on 2nd death in 24h, switch spawn env/args to per-arch cautious preset (or no-drafts if card has no preset);
        on 3rd+ death, escalate to stage 2 preset AND disable drafts."""
        if deaths_24h < 2:
            return None
        eng = self.engine
        spawn = getattr(eng, "spawn", None)
        if not isinstance(spawn, tuple) or len(spawn) < 2:
            return None
        if archs is None:
            info = getattr(eng, "info", None) or {}
            a = info.get("arch") or info.get("archs") or getattr(self, "_launcher_archs", None) or ()
            archs = [a] if isinstance(a, str) else list(a or ())
        stage = 1 if deaths_24h == 2 else 2
        cautious_env = cautious_env_for_arch(archs, stage=stage)
        drop_drafts = (not cautious_env) or (deaths_24h >= 3)
        parts = list(spawn)
        if drop_drafts and isinstance(parts[1], list):
            parts[1] = strip_draft_args(
                parts[1],
                exe=str(parts[0]) if parts[0] else None,
                backend=getattr(self, "backend", None),
                hy4_flash=getattr(self, "family", None) == "hy4-flash",
            )
        if cautious_env:
            env_idx = _spawn_env_index(parts)
            if env_idx >= 0:
                base_env = parts[env_idx] if isinstance(parts[env_idx], dict) else {}
                parts[env_idx] = {**base_env, **cautious_env}
        eng.spawn = tuple(parts)
        state = {"level": stage, "deaths_24h": deaths_24h, "env": dict(cautious_env), "no_drafts": bool(drop_drafts)}
        self.cautious_state = state
        print(f"[strata] A15 cautious fallback (death #{deaths_24h} in 24h): env={cautious_env or '{}'} no_drafts={drop_drafts}", flush=True)
        return state

    def _shape_name(self) -> str | None:
        """Resolve the shape engine name (`q4_lite`, `glimmer`, `hy4`, `nemochonk`, `dsv41`, `inkling2`, `ling32`) for this Service."""
        explicit = getattr(self, "_engine_shape", None)
        if explicit:
            return explicit
        eng = getattr(self, "engine", None)
        exe = getattr(eng, "exe", None)
        if not exe:
            spawn = getattr(eng, "spawn", None)
            exe = spawn[0] if isinstance(spawn, tuple) and len(spawn) >= 1 else None
        return _shape_of_config(
            {"arch": getattr(self, "model_arch", None), "family": getattr(self, "family", None)},
            exe=str(exe) if exe else None,
        )

    def _maybe_rollback_unproven_shape(self, why: str) -> dict | None:
        """N8 (#10724/#11502/#12278): if an unproven shape engine dies before completing a >2-chunk prompt
        (and NOT due to OOM), roll back automatically to engine.previous and point spawn + library env at the previous folder."""
        shape = self._shape_name()
        if not shape:
            return None
        try:
            from strata_control import engine_component as ec, shape_engine
        except Exception:  # noqa: BLE001
            return None
        if shape_engine.unproven_info(shape) is None:
            return None
        res = shape_engine.rollback_unproven(shape, reason=why, oom=is_oom_error(why))
        if not res.get("rolled_back"):
            return res
        try:
            ec.clear_resolve_cache()
            ref = getattr(self, "_component_exe_ref", None) or shape_engine.reference(shape)
            old_exe = ec.expand(ref, {"backend": getattr(self, "backend", None)}, full=False)
            eng = self.engine
            spawn = getattr(eng, "spawn", None)
            if isinstance(spawn, tuple) and len(spawn) >= 1:
                parts = list(spawn)
                parts[0] = old_exe
                env_idx = _spawn_env_index(parts)
                if env_idx >= 0 and isinstance(parts[env_idx], dict):
                    parts[env_idx] = _env_after_rollback(parts[env_idx], res.get("from_folder"), Path(old_exe).parent)
                eng.spawn = tuple(parts)
            if hasattr(eng, "exe"):
                eng.exe = old_exe
            self._unproven_rollback = res
            print(f"[strata] N8: unproven {shape} engine ({res.get('from_version')}) crashed before >2-chunk promotion; "
                  f"going back to {res.get('to_folder')} ({old_exe})", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"[strata] N8: rollback pinned {res.get('to_folder')} (exe re-resolve note: {exc})", flush=True)
        return res

    def _maybe_promote_unproven_shape(self, prompt_tokens: int) -> bool:
        """N8 (#10724/#12278): promote an unproven shape engine once a real answer completes to a prompt > 2 * prefill_chunk."""
        shape = self._shape_name()
        if not shape:
            return False
        if int(prompt_tokens or 0) <= 0:
            return False
        try:
            from strata_control import shape_engine
        except Exception:  # noqa: BLE001
            return False
        if shape_engine.unproven_info(shape) is None:
            return False
        chunk = 4096
        info = getattr(self.engine, "info", None) or {}
        if isinstance(info.get("prefill_chunk"), int) and info["prefill_chunk"] > 0:
            chunk = info["prefill_chunk"]
        else:
            spawn = getattr(self.engine, "spawn", None)
            s_args = spawn[1] if isinstance(spawn, tuple) and len(spawn) > 1 and isinstance(spawn[1], list) else []
            for i, tok in enumerate(s_args[:-1]):
                if tok == "--prefill":
                    val = str(s_args[i + 1]).split(":")[-1]
                    if val.isdigit() and int(val) > 0:
                        chunk = int(val)
                    break
        promoted = shape_engine.mark_proven(shape, prompt_tokens=int(prompt_tokens), prefill_chunk=chunk)
        if promoted:
            print(f"[strata] N8: {shape} engine promoted to proven after completing {int(prompt_tokens)}-token prompt (> {2 * chunk})", flush=True)
        return promoted

    def _maybe_pin_reexec(self, why: str) -> bool:
        """A9 (#5708): if host expert pinning killed the GPU context during startup, lower --resident-budget-gib once for restart."""
        if getattr(self, "_pin_reexec_done", False) or not is_pin_gpu_kill(why):
            return False
        eng = self.engine
        spawn = getattr(eng, "spawn", None)
        if not isinstance(spawn, tuple) or len(spawn) < 2 or not isinstance(spawn[1], list):
            return False
        parts = list(spawn)
        parts[1] = lower_resident_budget_args(parts[1])
        eng.spawn = tuple(parts)
        self._pin_reexec_done = True
        print("[strata] A9: expert pinning triggered a GPU fault; restarting with a lower --resident-budget-gib", flush=True)
        return True

    def _on_engine_process_death(self, code) -> None:
        """A15: triggered asynchronously when the engine process dies unexpectedly while idle; schedules eager reload."""
        if code == 0 or not getattr(self, "eager_reload", True):
            return
        eng = self.engine
        if (getattr(eng, "starting", False) or getattr(eng, "waiting", 0) > 0
                or getattr(eng, "admitting", 0) > 0 or any(getattr(eng, "slot_busy", ()) or ())):
            return
        self._schedule_eager_reload()

    def _schedule_eager_reload(self) -> bool:
        """A15: reload a dead engine in the background once no requests/waiters are still draining it."""
        eng = self.engine
        if (not hasattr(eng, "restart") or getattr(eng, "unloaded", False) or getattr(eng, "closing", False)
                or getattr(eng, "starting", False) or getattr(eng, "waiting", 0) > 0
                or getattr(eng, "admitting", 0) > 0 or any(getattr(eng, "slot_busy", ()) or ())):
            return False
        lock = self.__dict__.get("_eager_reload_lock")
        if lock is None:
            lock = self._eager_reload_lock = threading.Lock()
        with lock:
            if getattr(self, "_eager_reload_running", False):
                return False
            self._eager_reload_running = True

        def _worker():
            try:
                delay = float(getattr(self, "_eager_reload_delay_s", 0.05) or 0.0)
                if delay > 0:
                    time.sleep(delay)
                if (getattr(eng, "unloaded", False) or getattr(eng, "closing", False)
                        or getattr(eng, "starting", False) or getattr(eng, "waiting", 0) > 0
                        or getattr(eng, "admitting", 0) > 0 or any(getattr(eng, "slot_busy", ()) or ())):
                    return
                if hasattr(self, "fifo") and self.fifo.acquire(blocking=False):
                    try:
                        if (not self.loaded() and not getattr(eng, "unloaded", False)
                                and not getattr(eng, "closing", False) and not getattr(eng, "starting", False)):
                            self.ensure_loaded()
                    except Exception as exc:  # noqa: BLE001 - crash loop / fatal limit stops eager reload cleanly
                        print(f"[strata] eager reload stopped: {exc}", flush=True)
                    finally:
                        self.fifo.release()
            finally:
                with lock:
                    self._eager_reload_running = False

        threading.Thread(target=_worker, daemon=True, name="strata-eager-reload").start()
        return True

    def _engine_last_words(self) -> str:
        """The last error line the engine left: its own ERR line, else the end of its log since this start; '' when there is none."""
        eng = self.engine
        why = str(getattr(eng, "last_err", None) or "").strip()
        if not why and hasattr(eng, "_crash_tail"):
            try:
                why = str(eng._crash_tail() or "").strip()
            except Exception:                                   # noqa: BLE001 - a message about a crash never fails on reading the log
                why = ""
        lines = [x.strip() for x in why.splitlines() if x.strip()]
        return lines[-1][:300] if lines else ""

    def _crash_loop_text(self, count: int, why: str) -> str:
        eng = self.engine
        log = getattr(eng, "log_path", None)
        window = f"{self.CRASH_LOOP_WINDOW_S / 60:g} minutes"
        text = (f"The engine stopped {count} times in {window}, so it is not started again for now (restarting does not help when the same fault "
                f"repeats). The last thing it said: {why or 'nothing (see the log)'}. ")
        if log:
            text += f"Its log: {log}. "
        seen = why
        try:                                                    # the fault's own line may be above the last one
            with open(log, "rb") as f:
                f.seek(0, 2)
                f.seek(max(0, f.tell() - 16384))
                seen += " " + f.read().decode("utf-8", "replace")
        except (OSError, TypeError, ValueError):
            pass
        if any(w in seen for w in self.LAYER0_WORDS):
            text += ("This is the known fault of the Q8_0 tensor-core kernels (#6713, fixed in Strata 0.2.21): update to 0.2.21, or put "
                     "STRATA_HC_Q8_TC=0 and STRATA_HC_Q8_BF16TC=0 (both) in the model's run config \"env\" and start the model again. ")
        text += f"A request after {window} tries again; restarting the model from Strata does too."
        return text

    def _note_crash_loop(self, code) -> None:
        """#6896 #6830 #6849: an engine that dies at its start or on its first request was started again by every request that found it
        dead, for ever (375 starts in five hours, nothing said). Three deaths within ten minutes mean another start will not help: then
        the server stops starting it and answers 503 with the engine's last error line, its log and, for the known Q8_0 fault, the way out.
        One death counts once however many requests find it dead; after the window it tries again. (A fatal GPU error has its own
        counter above, with its own words.)"""
        pid = getattr(getattr(self.engine, "proc", None), "pid", None)
        seen = self.__dict__.setdefault("_crash_pids", set())
        times = self.__dict__.setdefault("_crash_times", [])
        now = time.time()
        times[:] = [t for t in times if now - t < self.CRASH_LOOP_WINDOW_S]
        if pid is None:                                         # no process ever existed (the program is missing or cannot be run): that start already
            return                                              # fails at once with its own plain reason ("the engine could not be started: ...")
        if pid not in seen:
            seen.add(pid)
            times.append(now)
        if len(times) >= self.CRASH_LOOP_MAX:
            why = self._engine_last_words()
            print(f"[strata] the engine stopped {len(times)} times in {self.CRASH_LOOP_WINDOW_S / 60:g} minutes (exit code {code}); "
                  f"not starting it again for now. The last thing it said: {why or 'nothing'}", flush=True)
            raise EngineDied(self._crash_loop_text(len(times), why))

    def ensure_loaded(self):
        """Start the engine if it is not running (unloaded, or it died - issue #27), after the before_load hook and
        the free-VRAM check.  The caller holds self.fifo."""
        if self.loaded() and not self._vision_down():
            return
        hook_failed = None
        if self.before_load:
            cmd = self.before_load
            print(f"[strata] before loading: {cmd if isinstance(cmd, str) else ' '.join(map(str, cmd))}", flush=True)
            why, reason = None, ""
            try:
                # #5987: its output is read (and passed on to this server's own output, as before) so that a refusal can
                # carry the command's own reason
                r = subprocess.run(cmd, shell=isinstance(cmd, str), timeout=self.before_load_timeout_s,
                                   stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                hook_echo(r.stdout)
                hook_echo(r.stderr, sys.stderr)
                if r.returncode != 0:
                    why = f"it exited with code {r.returncode}"
                    reason = hook_reason(r.stdout, stderr=r.stderr)
            except subprocess.TimeoutExpired as e:
                hook_echo(e.output)
                hook_echo(e.stderr, sys.stderr)
                why = f"it did not finish in {self.before_load_timeout_s:g} s (before_load_timeout_s)"
            except (OSError, subprocess.SubprocessError) as e:
                why = f"it could not run ({e})"
            if why is not None:
                # #1997: a failing hook (e.g. the other server's /unload that is still busy) may mean the GPU was not
                # given back.  A peer that is simply not running also makes `curl` fail (exit 7), so the exit code alone
                # does not refuse: the card's free VRAM decides (min_free_vram_mib, checked just below); "strict" always
                # refuses, "ignore" always loads.
                if self.before_load_strict and not self.before_load_ignore_failure:
                    print(f"[strata] the before_load command failed ({why}); the model stays unloaded and this "
                          "request is answered 503 - try again (before_load_strict)", flush=True)
                    # #5987: a command that refused with a line of its own (a scheduler's "no room ... for 76G of RAM")
                    # is answered with that line, made safe for the API; without one, the generic sentence
                    raise GpuBusy(reason or f"the before_load command failed ({why}): the GPU was not given back, so the "
                                            "model was not loaded; try again in a moment", retry_after=15)
                hook_failed = why
                if self.before_load_ignore_failure or not self.min_free_vram_mib:
                    print(f"[strata] the before_load command failed ({why}); loading anyway"
                          + ("" if self.before_load_ignore_failure else
                             " (set min_free_vram_mib to have the free VRAM checked, or before_load_strict to refuse)"),
                          flush=True)
                else:
                    print(f"[strata] the before_load command failed ({why}); checking the free VRAM", flush=True)
        if self.min_free_vram_mib and not (hook_failed and self.before_load_ignore_failure):
            free = self.free_vram_mib()
            if free is not None and free < self.min_free_vram_mib and self._release_orphan_encoder():
                free = self.free_vram_mib()                      # the encoder's share is back: the card is judged without our own process (#4352)
            deadline = time.time() + self.vram_free_wait_s   # memory another process just gave back can take a moment
            while free is not None and free < self.min_free_vram_mib and time.time() < deadline:
                time.sleep(0.5)
                free = self.free_vram_mib()
            if free is not None and free < self.min_free_vram_mib:
                if hook_failed and not self.before_load_ignore_failure:
                    print(f"[strata] the before_load command failed ({hook_failed}) and only {free} MiB of VRAM is "
                          f"free (the model needs {self.min_free_vram_mib}): not loading; 503", flush=True)
                raise GpuBusy(f"the GPU is in use by another program: {free} MiB of VRAM free, the model needs "
                              f"{self.min_free_vram_mib} (min_free_vram_mib) - it stays unloaded until that is free"
                              + (f"; the before_load command failed ({hook_failed})" if hook_failed else ""),
                              retry_after=15)
            if hook_failed and not self.before_load_ignore_failure:
                print(f"[strata] the before_load command failed ({hook_failed}), but {free} MiB of VRAM is free: "
                      "loading", flush=True)
        vision_started = False
        if self._vision_down():                         # first, as at a start: a GPU encoder takes its VRAM before
            print("[strata] starting the vision encoder ...", flush=True)   # the engine sizes its cache
            try:
                self.vision.restart()
            except Exception as e:
                raise EngineDied(f"the vision encoder failed to start: {e}") from e
            vision_started = True
        if self.loaded():
            return
        if getattr(self.engine, "unloaded", False):
            print("[strata] loading the model again (it was unloaded) ...", flush=True)
        else:
            code = self.engine.exit_code() if hasattr(self.engine, "exit_code") else None
            self._note_fatal_gpu_exit(code)
            self._note_crash_loop(code)
            deaths_24h = self._record_engine_death(code) if hasattr(self, "_record_engine_death") else 1
            why_now = self._engine_last_words() if hasattr(self, "_engine_last_words") else str(getattr(self.engine, "last_err", "") or "")
            if hasattr(self, "_maybe_rollback_unproven_shape"):
                self._maybe_rollback_unproven_shape(why_now)
            if hasattr(self, "_maybe_pin_reexec"):
                self._maybe_pin_reexec(why_now)
            if hasattr(self, "_apply_cautious_fallback"):
                self._apply_cautious_fallback(deaths_24h)
            print(f"[strata] the engine had stopped (exit code {code}); starting it again "
                  "(a minute or two) ...", flush=True)
        try:
            self.engine.restart()
        except Exception as e:
            # #12278: lazy first-start crash on an unproven shape engine triggers N8 rollback once (never loops).
            if (isinstance(e, EngineDied) and not getattr(self, "_lazy_unproven_rollback_done", False)
                    and _should_rollback_unproven_start(e) and hasattr(self, "_maybe_rollback_unproven_shape")):
                self._lazy_unproven_rollback_done = True
                rb = self._maybe_rollback_unproven_shape(str(e))
                if rb and rb.get("rolled_back"):
                    self.engine.restart()
                    print("[strata] the engine is running again (after unproven rollback)", flush=True)
                    if self.restore_after_load:
                        images_api.restore_session(self)
                    if self.vram_reserve is not None and hasattr(self.engine, "vram"):
                        try:
                            self.engine.vram(self.vram_reserve)
                        except (ValueError, EngineDied) as ve:
                            print(f"[strata] the VRAM reserve ({self.vram_reserve} MiB) was not applied: {ve}", flush=True)
                    return
            if vision_started:
                self.vision.unload()
            # the program could not be started at all (missing, not executable, or blocked by Windows - #735): the
            # request path answers EngineDied with a 503, but takes a bare OSError for a client that went away (#2496)
            if isinstance(e, OSError):
                raise EngineDied(f"the engine could not be started: {e}") from e
            raise
        print("[strata] the engine is running again", flush=True)
        if self.restore_after_load:                      # an image job unloaded it: its conversation comes back
            images_api.restore_session(self)
        if self.vram_reserve is not None and hasattr(self.engine, "vram"):   # #533: the reserve asked for last
            try:
                self.engine.vram(self.vram_reserve)
            except (ValueError, EngineDied) as e:
                print(f"[strata] the VRAM reserve ({self.vram_reserve} MiB) was not applied: {e}", flush=True)

    vram_wait_s = 300.0                                  # #533: how long POST /v1/vram waits for a running request

    def vram(self, reserve_mib: int | None, device: int | None = None) -> dict:
        """#533, POST /v1/vram: keep `reserve_mib` of VRAM free for other programs (None: the reserve the engine
        started with), applied between requests - a request that is running finishes first (up to wait_s).  Only an
        engine started with --vram-elastic (the config's "vram_elastic": true) can do it; it never resizes on its own.
        An unloaded engine applies it when it loads.  -> {"status": ..., and the engine's figures}."""
        if not hasattr(self.engine, "vram") or (self.loaded() and not self._engine_has_vram_command()):
            raise ValueError("this engine cannot resize its VRAM use")
        if not self.fifo.acquire(timeout=self.vram_wait_s):
            raise ModelBusy("a request is still running; try again when it has finished")
        # parallel requests do not hold the fifo: the engine's control lines (a prompt being admitted) are taken too,
        # and the engine refuses a resize while a slot decodes
        ctl = getattr(self.engine, "ctl", None) if getattr(self.engine, "batch", 0) else None
        if ctl is not None and not ctl.acquire(timeout=self.vram_wait_s):
            self.fifo.release()
            raise ModelBusy("a request is still running; try again when it has finished")
        if ctl is not None:
            self.engine._ctl_held = True                 # engine.vram() below must not wait for the lines this call holds
        try:
            if not self.loaded():
                self.vram_reserve, self.vram_reserve_asked = reserve_mib, True
                return {"status": "not loaded", "reserve_mib": reserve_mib,
                        "note": "applied when the model loads"}
            # an elastic encoder that runs keeps its VRAM on top of the asked reserve
            out = self.engine.vram(((reserve_mib or 0) + self.vision.elastic_mib) if self.vision_held else reserve_mib, device=device)
            self.vram_reserve, self.vram_reserve_asked = reserve_mib, True
            print(f"[strata] VRAM: {out.get('vram_free_mib')} MiB free, expert cache {out.get('expert_cache_mib')} of "
                  f"{out.get('expert_cache_full_mib')} MiB ({out.get('expert_slots')} experts)", flush=True)
            return {"status": "ok", **out}
        finally:
            if ctl is not None:
                self.engine._ctl_held = False
                ctl.release()
            self.fifo.release()

    def _say_died(self, e: Exception) -> None:
        """The server window's line for an engine that died (or was ended, #481) in the middle of a request."""
        note = self.engine.death_note() if hasattr(self.engine, "death_note") else ""
        log = getattr(self.engine, "log_path", None)
        print(f"[strata] {e}. {note} Reloading the engine now."
              f"{' Its log: ' + log if log else ''}", flush=True)
        if getattr(self, "eager_reload", True) and hasattr(self, "_schedule_eager_reload"):
            self._schedule_eager_reload()

    def load(self):
        """POST /load and every generation request: start the engine now if it is unloaded (raises GpuBusy)."""
        if hasattr(self, "_cancel_idle_warmup"):
            self._cancel_idle_warmup()
        # a request is on its way: the idle thread must not unload between this and the request's own start
        self.last_request_at = time.time()
        if self.loaded() and not self._vision_down():
            return
        trace = getattr(self.request_trace, "record", None)
        waiting = time.perf_counter()
        with self.status_lock:                          # #1603: waiting for the fifo to start the engine is queued, not nothing
            self.status["queued"] += 1
        counted = True
        try:
            with self.fifo:
                with self.status_lock:
                    self.status["queued"] -= 1
                counted = False
                loading = time.perf_counter()
                if trace is not None:
                    with self.status_lock:
                        trace["queue_s"] += round(loading - waiting, 3)
                        trace["state"] = "loading"
                try:
                    self.ensure_loaded()
                finally:
                    if trace is not None:
                        with self.status_lock:
                            trace["load_s"] += round(time.perf_counter() - loading, 3)
                            trace["state"] = "queued"
        finally:
            if counted:
                with self.status_lock:
                    self.status["queued"] -= 1

    UNLOAD_WAIT_S = 300.0       # #1997: POST /unload?wait=1 waits this long for the running turn (wait=<s> to choose)

    def end_engine_if_unchanged(self, born) -> bool:
        """End the engine after a request that ended without its end event (#3961), but only if it is still the engine process that request ran on
        (`born`, the engine's gen) and nobody is on it: the turn is taken without waiting, and held while the engine is ended, so a request admitted
        right after the lost one is never killed by it. A server with batch slots shares the engine between requests, so it is left alone. True when
        the engine was ended (the next request then starts it again)."""
        end = getattr(self.engine, "end_for_restart", None)
        if end is None or born is None or batch_slots_on(self.engine):
            return False
        if not self.fifo.acquire(blocking=False):              # the next request is already generating on it
            return False
        try:
            if getattr(self.engine, "gen", None) != born:      # it was ended or restarted since: that is another process
                return False
            end()
            return True
        finally:
            self.fifo.release()

    def unload_waiting(self, wait_s: float) -> str:
        """#1997: unload(), but a running or queued request is waited for (up to wait_s) instead of answering "busy":
        a peer server that needs this GPU can then free the card on the server's terms.  "busy" after wait_s."""
        deadline = time.monotonic() + max(0.0, wait_s)
        while True:
            r = self.unload()
            if r != "busy" or time.monotonic() >= deadline:
                return r
            time.sleep(0.25)

    def _clear_prompt_caches(self) -> None:
        prompts = getattr(self, "prompts", None)
        if prompts is not None:
            lock = getattr(prompts, "lock", None)
            entries = getattr(prompts, "entries", None)
            if entries is not None:
                if lock is not None:
                    with lock:
                        entries.clear()
                else:
                    entries.clear()
        for attr in ("tok", "tokenizer"):
            tok = getattr(self, attr, None)
            clear = getattr(tok, "clear_caches", None)
            if callable(clear):
                clear()

    def unload(self, idle_for: float | None = None) -> str:
        """Stop the engine between requests: "unloaded", "not loaded", "busy" (a request is running or waiting, or
        with idle_for: one ran more recently than that) or "unsupported"."""
        if not hasattr(self.engine, "unload"):
            return "unsupported"
        if not self.fifo.acquire(blocking=False):
            return "busy"
        try:
            if not self.engine.alive():
                self._release_orphan_encoder()                  # POST /unload gives the card back even when the engine already died (#4352)
                self._clear_prompt_caches()
                return "not loaded"
            with self.status_lock:
                if self.status.get("busy") or self.status.get("queued"):
                    return "busy"
            if idle_for is not None and time.time() - (self.last_request_at or self.started_at) < idle_for:
                return "busy"
            self.engine.unload()
            if self.vision is not None and hasattr(self.vision, "unload"):
                self.vision.unload()
            self.vision_held = False
            self._clear_prompt_caches()
            print(f"[strata] model unloaded{f' after {idle_for:.0f} s idle' if idle_for else ''}; "
                  "the next request loads it again", flush=True)
            return "unloaded"
        finally:
            self.fifo.release()

    def start_idle_unload(self):
        if not self.idle_unload_s or not hasattr(self.engine, "unload"):
            return
        print(f"[strata] the model unloads after {self.idle_unload_s} s without requests", flush=True)

        def loop():
            while True:
                time.sleep(max(1.0, min(30.0, self.idle_unload_s / 4)))
                try:
                    self.unload(idle_for=self.idle_unload_s)
                except EngineStuck as e:                # tried again at the next turn; the thread keeps running
                    print(f"[strata] idle unload: {e}", flush=True)
        threading.Thread(target=loop, daemon=True).start()

    # ---- Z1: idle 2s speculative warmup of last client's system prompt + formatted history (fresh engine start ONLY, F2) ----
    IDLE_WARMUP_MAX_PROMPT = 4096

    def record_warmup_prompt(self, prompt_ids: list[int] | tuple[int, ...] | None) -> None:
        """Z1/F2/#12869: remember a bounded prefix (<= 4096 tokens) of the last client's prompt for fresh-engine
        warmup after a restart/reload, and mark the current engine generation as having served a real turn so idle
        warmup NEVER replays the prompt without the assistant's reply and wipes the live KV state."""
        if prompt_ids and len(prompt_ids) >= 16:
            self._last_warmup_prompt = list(prompt_ids[:self.IDLE_WARMUP_MAX_PROMPT])
        eng = getattr(self, "engine", None)
        if eng is not None:
            self._last_real_turn_gen = getattr(eng, "gen", 0)

    def _cancel_idle_warmup(self) -> None:
        """Z1: immediately cancel any in-flight speculative warmup when a real request arrives."""
        ev = getattr(self, "_warmup_cancel", None)
        if ev is not None:
            ev.set()

    def _run_idle_warmup_once(self, *, now: float | None = None) -> str:
        """Z1/F2: if idle >= idle_warmup_s on a FRESH engine generation (never after a completed turn on this
        engine generation), run a cancellable 4-token speculative warmup once to warm decode kernels."""
        if not getattr(self, "idle_warmup_enabled", False) or getattr(self, "idle_warmup_s", 0.0) <= 0:
            return "disabled"
        prompt = getattr(self, "_last_warmup_prompt", None)
        if not prompt or not self.loaded():
            return "nothing"
        cur_gen = getattr(self.engine, "gen", 0)
        # F2: NEVER replay the previous prompt on an engine generation that already served a real turn
        # (doing so rolls the engine's KV state back to before the assistant's reply and drops the reply!).
        if getattr(self, "_last_real_turn_gen", None) == cur_gen:
            return "already_warm"
        if getattr(self, "_last_warmup_gen", None) == cur_gen:
            return "already_warm"
        t_now = time.time() if now is None else now
        if t_now - (getattr(self, "last_request_at", 0.0) or 0.0) < self.idle_warmup_s:
            return "recent"
        with self.status_lock:
            if self.status.get("busy") or self.status.get("queued"):
                return "busy"
        if not self.fifo.acquire(blocking=False):
            return "busy"
        cancel = threading.Event()
        self._warmup_cancel = cancel
        try:
            if not self.loaded() or cancel.is_set():
                return "cancelled"
            if getattr(self, "_last_real_turn_gen", None) == cur_gen:
                return "already_warm"
            warm_ids = list(prompt[:self.IDLE_WARMUP_MAX_PROMPT])
            gen = self.engine.generate(warm_ids, 4, {"temperature": 0.0}, cancel)
            for _ in gen:
                if cancel.is_set():
                    return "cancelled"
            self._last_warmup_gen = cur_gen
            self._last_warmed_len = len(warm_ids)
            return "warmed"
        except Exception:  # noqa: BLE001 - warmup never crashes the server
            return "error"
        finally:
            if self._warmup_cancel is cancel:
                self._warmup_cancel = None
            self.fifo.release()

    def start_idle_warmup(self):
        """Z1: background loop triggering speculative warmup after idle_warmup_s (default 2s) of inactivity."""
        if not getattr(self, "idle_warmup_enabled", False) or getattr(self, "idle_warmup_s", 0.0) <= 0:
            return

        def loop():
            while True:
                time.sleep(max(0.5, min(2.0, self.idle_warmup_s / 2.0)))
                try:
                    self._run_idle_warmup_once()
                except Exception:  # noqa: BLE001
                    pass
        threading.Thread(target=loop, daemon=True, name="strata-idle-warmup").start()

    def set_shared(self, defaults) -> dict:
        """The Chat settings every client gets for what it leaves out; {} / None = clients use their own again."""
        self.shared = clean_shared_defaults(
            defaults,
            hy4=(self.hy4 or getattr(self, "model_arch", None) == "hy4-flash" or getattr(self, "family", None) == "hy4-flash"),
            qwen4=(getattr(self, "family", None) == "qwen4"),
            ling32=getattr(self, "ling32", False),
            nemochonk=getattr(self, "nemochonk", False),
            muse=getattr(self, "muse", False),
            dsv41=(getattr(self, "dsv41", False) or getattr(self, "family", None) == "deepseek41"),
        )
        if self.shared_path:
            try:
                if self.shared:
                    Path(self.shared_path).write_text(json.dumps(self.shared, indent=1), encoding="utf-8")
                else:
                    Path(self.shared_path).unlink(missing_ok=True)
            except OSError as e:
                print(f"[strata] could not save the shared settings: {e}", flush=True)
        return self.shared

    def effort_default(self) -> str | None:  # (see also thinking_level_line, the start-up line that says the same)
        """The thinking level of a request that names none: the Chat settings shared with apps first, then the config's
        "reasoning_effort" (#1641).  Every API reads it here (the Responses API did not: 0.1.44.1).  Inkling-2-Mini
        too (#7035; it used to return None here, from the time it could not think): a request that names a level and
        finds none here gets inkling_dialect.DEFAULT_EFFORT (low, or STRATA_INKLING_EFFORT)."""
        return self.shared.get("reasoning_effort") or self.config_effort

    def with_shared(self, req: dict, api: str) -> dict:
        """The request with the shared thinking level and max tokens filled in where it has none of its own (the Chat
        settings first, then the config's "max_tokens")."""
        check_service_tier(req)                                  # a service_tier this server has no word for is a 400; the ones it knows change nothing (one tier, reported as standard)
        s = self.shared
        effort = self.effort_default()
        cap = self.default_output_cap()
        if not s and not effort and not cap:
            return req
        req = dict(req)
        if cap and not req.get("max_tokens") and not req.get("max_completion_tokens"):
            req["max_tokens"] = cap
        keep = shared_preserve(s)
        if keep is not None:
            # The Chat settings ask for it and the request does not: fill the gap only.  A client that sends its own
            # chat_template_kwargs keeps it (both names are checked, as the templates accept either).
            ctk = req.get("chat_template_kwargs")
            ctk = dict(ctk) if isinstance(ctk, dict) else {}
            if "preserve_thinking" not in ctk and "preserve_reasoning" not in ctk and "preserved_thinking" not in ctk:
                ctk["preserve_thinking"] = keep
                req["chat_template_kwargs"] = ctk
        if effort:
            if api == "openai":
                ctk = req.get("chat_template_kwargs") if isinstance(req.get("chat_template_kwargs"), dict) else {}
                if req.get("reasoning_effort") in (None, "") and not req.get("reasoning") and \
                        "enable_thinking" not in ctk and "reasoning_effort" not in ctk:
                    req["reasoning_effort"] = effort
            elif not req.get("thinking") and not req.get("output_config"):
                if effort == "none":
                    req["thinking"] = {"type": "disabled"}
                else:
                    req["output_config"] = {"effort": effort}
        return req

    def start_telemetry(self):
        """The hardware sampler behind GET /metrics (serve/telemetry.py), recording this server's tok/s too."""
        if getattr(self, "telemetry", None) is None:
            from serve.telemetry import Telemetry
            amd = getattr(self, "backend", None) == "hip"
            intel = getattr(self, "backend", None) == "sycl"      # the Intel cards, never the NVIDIA card NVML answers first (#9823, the #2001 rule)
            # The cards the HIP runtime itself enumerates, asked of the engine package, so the Windows ADL2 reader's card
            # number lines up with the engine's (#7900XTX + RX 550: the registry lists the old card first, HIP enumerates
            # only the XTX).  None before the engine starts, or off Windows: the reader keeps the registry's list.
            spawn = getattr(self.engine, "spawn", None) if getattr(self, "engine", None) is not None else None
            hip_names = hip_device_names(spawn[0] if spawn else None) if amd and os.name == "nt" else None
            self.telemetry = Telemetry(extra=lambda: {"tok_s": self._tok_s(), "tok_s_mean": self._tok_s_mean(),
                                                    "prefill_tok_s_mean": self._prefill_tok_s_mean()},
                                       gpu_index=int(getattr(self, "gpu_index", 0) or 0),
                                       gpu_indices=getattr(self, "gpu_indices", None),
                                       amd=amd,
                                       hip_names=hip_names,
                                       intel=intel)
            if getattr(self, "engine", None) is not None and hasattr(self.engine, "gpu_busy"):
                # #1317 / #6473: the quick frozen-engine check does not end an engine whose GPU is busy (a long prompt
                # chunk on a slow card, or one active stage of a multi-GPU split, keeps a GPU at work while the host sleeps)
                def _any_gpu_busy():
                    now = self.telemetry.snapshot()["now"]
                    if (now.get("gpu_util") or 0) >= 10:
                        return True
                    return any((g.get("util") or 0) >= 10 for g in (now.get("gpus") or ()))
                self.engine.gpu_busy = _any_gpu_busy

    def _tok_s(self):
        """tok/s over the last RATE_WINDOW_S seconds.  Returns 0.0 while nothing is generating.  With parallel requests:
        the sum of theirs."""
        with self.status_lock:
            many = [(dict(st), list(rt) if rt is not None else []) for st, rt in self.live_reqs.values()]
        if many:
            return sum(self._rate_of(st, rt) for st, rt in many)
        with self.status_lock:
            s = dict(self.status)
            rate = list(self.rate)
        return self._rate_of(s, rate)

    @staticmethod
    def _rate_of(s, rate):
        if not s.get("busy") or not s.get("first_token"):
            return 0.0
        now = time.time()
        newest = rate[-1] if rate else None
        oldest = next(((t, g) for t, g in rate if now - t <= RATE_WINDOW_S), None)
        if newest and oldest and newest[0] - oldest[0] >= RATE_MIN_SPAN_S:
            return max(0.0, (newest[1] - oldest[1]) / (newest[0] - oldest[0]))
        return s["generated"] / max(RATE_MIN_SPAN_S, now - s["first_token"])

    def _tok_s_mean(self):
        """The whole-request mean since the first token (the old formula), kept so the two can be compared."""
        with self.status_lock:
            many = [dict(st) for st, _ in self.live_reqs.values()] or [dict(self.status)]
        return sum(s["generated"] / max(1e-6, time.time() - s["first_token"]) for s in many
                   if s.get("busy") and s.get("first_token"))

    def _prefill_tok_s_mean(self):
        """Engine-reported mean over newly read tokens, excluding the cached prefix."""
        with self.status_lock:
            reading = self.status.get("busy") and self.status.get("first_token") is None
        return getattr(self.engine, "prefill_tok_s_mean", None) if reading else 0.0

    @staticmethod
    def _bounded_pretty_json(obj, limit: int = 262144) -> tuple[str, bool]:
        parts: list[str] = []
        total = 0
        stop_at = limit + 1
        for chunk in json.JSONEncoder(ensure_ascii=False, indent=2).iterencode(obj):
            if not chunk:
                continue
            need = stop_at - total
            if len(chunk) >= need:
                parts.append(chunk[:need])
                total += need
                break
            parts.append(chunk)
            total += len(chunk)
        raw = "".join(parts)
        return (raw[:limit], True) if total > limit else (raw, False)

    def begin_request(self, path, req):
        """#332: a monitor record for this request, or None when the monitor is off (nothing is kept then)."""
        if not self.api_monitor:
            return None
        inp, inp_truncated = self._bounded_pretty_json(req)
        record = {"id": uuid.uuid4().hex[:12], "path": path, "model": req.get("model") or self.model,
                  "started_at": time.time(), "state": "queued", "stream": bool(req.get("stream")),
                  "response_format": (req.get("response_format") or {}).get("type")
                  if isinstance(req.get("response_format"), dict) else None,
                  "input": inp, "input_truncated": inp_truncated,
                  "output": "", "reasoning": "", "output_truncated": False, "reasoning_truncated": False,
                  "queue_s": 0.0, "load_s": 0.0, "first_token_s": None,
                  "_clock": time.perf_counter()}
        with self.status_lock:
            self.api_requests.append(record)
        self.request_trace.record = record
        return record

    def request_records(self, request_id=None):
        with self.status_lock:
            records = list(self.api_requests)
            if request_id:
                record = next((r for r in records if r["id"] == request_id), None)
                if record is None:
                    return None
                return {k: v for k, v in record.items() if not k.startswith("_")}
            return [{k: v for k, v in r.items()
                     if k not in ("input", "output", "reasoning", "response") and not k.startswith("_")}
                    | {"wallclock_s": r.get("wallclock_s", round(time.perf_counter() - r["_clock"], 3))}
                    for r in reversed(records)]

    def _replica_live(self, view, many):
        """/metrics live.replicas: each replica's view with what it is doing now.  A request's replica is the one the
        router chose for it (st["replica"]).  tok_s: the sum of its writing requests' rates (None while none writes);
        state, generated and max_tokens: its newest writing request, else its newest reading one (None when idle)."""
        out = []
        for row in view:
            mine = [(st, rt) for st, rt in many if st.get("busy") and st.get("replica") == row.get("replica")]
            writes = [(st, rt) for st, rt in mine if st.get("first_token")]
            lead = (writes or mine or [(None, None)])[-1][0]
            out.append({**row, "state": "idle" if lead is None else "generating" if writes else "reading",
                        "tok_s": round(sum(self._rate_of(st, rt) for st, rt in writes), 1) if writes else None,
                        "generated": lead.get("generated") if lead else None,
                        "max_tokens": lead.get("max_tokens") if lead else None})
        return out

    def metrics(self, all_requests=False) -> dict:
        """GET /metrics: what the Monitor tab shows - the engine's facts, what it is doing, the last requests, and
        the hardware (with a minute of history per series)."""
        with self.status_lock:
            s = dict(self.status)
            if self.live_reqs:                          # parallel requests: the newest one's status
                s = {**s, **dict(list(self.live_reqs.values())[-1][0]), "queued": s.get("queued", 0)}
            q_reqs = list(self.queued_reqs.values())
            hist = list(self.history)
            totals = dict(self.totals)
            many = [(dict(st), list(rt) if rt is not None else []) for st, rt in self.live_reqs.values()]     # the running requests, oldest first
        now = time.time()
        progress = getattr(self.engine, "progress", None)
        replicas = hasattr(self.engine, "replica_view")
        # replicas: the requests' summed rate whenever one of them writes, also while the newest one still reads its prompt
        writing = replicas and any(st.get("busy") and st.get("first_token") for st, _ in many)
        if s.get("busy") and s.get("first_token") is None:
            state = "reading"
        elif s.get("busy"):
            state = "generating"
        elif not self.loaded():
            state = "unloaded"
        else:
            state = "idle"
        live = {"state": state, "queued": s.get("queued", 0), "phase": s.get("phase") if s.get("busy") else None,
                "prompt_tokens": s.get("prompt_tokens") if s.get("busy") else None,
                "prompt_read": None, "prompt_total": None, "generated": s.get("generated") if s.get("busy") else None,
                "max_tokens": s.get("max_tokens") if s.get("busy") else None,
                "elapsed_s": round(now - s["started"], 1) if s.get("busy") and s.get("started") else None,
                "tok_s": round(self._tok_s(), 1) if state == "generating" or writing else None,
                "tok_s_mean": round(self._tok_s_mean(), 1) if state == "generating" else None,
                "prefill_tok_s_mean": getattr(self.engine, "prefill_tok_s_mean", None) if s.get("busy") else None,
                # #4636: prompt tokens the prefix cache already held for the running request (RESUME): the Context gauge's Cached share
                "reused": int(getattr(self.engine, "reused", 0) or 0) if s.get("busy") else None,
                "tok_s_window_s": RATE_WINDOW_S if state == "generating" or writing else None,
                "caller": s.get("caller") if s.get("busy") else None,
                "queue": [{"id": q["id"], "wait_s": round(max(0.0, now - q["queued_at"]), 1),
                           "prompt_tokens": q["prompt_tokens"], "caller": q["caller"]}
                          for q in q_reqs[:50]]}
        if len(q_reqs) > 50:
            live["queue_omitted"] = len(q_reqs) - 50
        if state == "reading" and progress:
            live["prompt_read"], live["prompt_total"] = progress
        par = int(getattr(self.engine, "batch", 0) or 0)
        if par:                                         # #465: the requests running together, slot by slot
            with self.status_lock:
                running = len(self.live_reqs)
            slots = self.engine.slots_view() if hasattr(self.engine, "slots_view") else []
            # the requests in flight that are not in a slot: the one alone on the solo path, or waiting their turn
            in_slots = sum(1 for x in slots if x["state"] != "idle")
            if PAR_COUNTERS:
                live["par_counters"] = dict(self.par_counters)
            live.update(parallel=par, running=running, slots=slots, outside_slots=max(0, running - in_slots),
                        waiting=int(getattr(self.engine, "waiting", 0) or 0),
                        admitting=int(getattr(self.engine, "admitting", 0) or 0))
            if running and state == "idle":
                live["state"] = "generating"
        if replicas:                                    # opt-in replicas: each one's state and requests routed to it
            live["replicas"] = self._replica_live(self.engine.replica_view(), many)
        if hasattr(self.engine, "split_view"):          # opt-in split serving: the hand-overs so far (serve/split.py)
            live["split_serve"] = self.engine.split_view()
        engine = {"model": self.model, "max_context": self.reported_ctx(), "images": self.has_vision(),
                  # #4636: the engine process generation; a history record from an earlier one is from before a restart, so its
                  # KV cache is gone and the Context gauge must not show it as cached
                  "gen": getattr(self.engine, "gen", None),
                  **dict(getattr(self.engine, "info", {}) or {})}
        if "tp" in engine and engine.get("tp") is not None:
            _tp_s = str(engine.get("tp")).strip().lower()
            _tp_on = (_tp_s in ("1", "2", "true", "on")) if getattr(self.engine, "muse_engine", False) else (_tp_s in ("2", "true", "on"))
            engine["tp_active"] = _tp_on
            if _tp_on:
                engine["tp"] = 2
        if getattr(self.engine, "ling32_engine", False) is True:     # Ling-3.2-Air: the memory tier, experts per tier, the lookahead hit rate, tok/s (serve/ling32_kind.py)
            engine["ling32"] = ling32_kind.stats_view(getattr(self.engine, "info", None), getattr(self.engine, "last", None), getattr(self.engine, "stat", None), self.totals, args=(getattr(self.engine, "spawn", None) or (None, []))[1])
        if getattr(self.engine, "nemochonk_engine", False) is True:   # NemoChonk-Nano-95B-A7B: the memory tier, experts per tier, tok/s (serve/nemochonk_kind.py)
            engine["nemochonk"] = nemochonk_kind.stats_view(getattr(self.engine, "info", None), getattr(self.engine, "last", None), getattr(self.engine, "stat", None), self.totals)
        if getattr(self.vision, "cpu_note", None):         # the card had no room for the picture reader: the Terminal says so in its summary
            engine["vision_note"] = self.vision.cpu_note
        if getattr(self.template, "hy4_efforts", ()):
            engine["reasoning_efforts"] = list(self.template.hy4_efforts)
        tel = self.telemetry.snapshot() if getattr(self, "telemetry", None) else {"now": {}, "history": {}, "static": {}}
        parked = self.conv_log.poll(getattr(self.engine, "log_path", None), getattr(self.engine, "log_start", None))
        return {"instance_id": getattr(self, "instance_id", None),
                "engine": engine, "live": live, "requests": hist[::-1][:None if all_requests else 12],
                "conversation_cache": conversation_cache_view(engine, hist, totals, parked),
                "requests_kept": len(hist), "totals": totals, "hardware": tel["now"],
                "hardware_static":
                tel["static"], "history": tel["history"], "time": now}

    def prometheus(self) -> str:
        """GET /metrics/prometheus: the totals and what is running in Prometheus' text format, under llama-server's
        metric names (llamacpp:*) so its dashboards work unchanged; the drafts and requests as strata:*."""
        with self.status_lock:
            s, t = dict(self.status), dict(self.totals)
            running = len(self.live_reqs) or int(bool(s.get("busy")))
            prompt_n = t["prompt_tokens"] - t["reused"]               # what was read, as llama.cpp counts it
            prompt_s, decode_s = t["prompt_ms"] / 1000, t["decode_ms"] / 1000
            # llama.cpp reads these two gauges from a bucket it resets on every scrape (server_metrics::bucket,
            # "the gauges are averaged over the window between two scrapes"), so an idle server reports 0 rather
            # than its lifetime average. Keep the same window here, or the names lie to llama.cpp dashboards.
            was_prompt_n, was_prompt_s, was_predicted_n, was_decode_s = self.scrape_bucket
            self.scrape_bucket = (prompt_n, prompt_s, t["output_tokens"], decode_s)
        d_prompt_n, d_prompt_s = prompt_n - was_prompt_n, prompt_s - was_prompt_s
        d_predicted_n, d_decode_s = t["output_tokens"] - was_predicted_n, decode_s - was_decode_s
        rows = [
            ("llamacpp:prompt_tokens_total", "counter", "Prompt tokens read", prompt_n),
            ("llamacpp:prompt_tokens_cached_total", "counter", "Prompt tokens the conversation cache already held",
             t["reused"]),
            ("llamacpp:prompt_seconds_total", "counter", "Prompt read time", prompt_s),
            ("llamacpp:tokens_predicted_total", "counter", "Tokens generated", t["output_tokens"]),
            ("llamacpp:tokens_predicted_seconds_total", "counter", "Generation time", decode_s),
            ("llamacpp:prompt_tokens_seconds", "gauge", "Average prompt read throughput in tokens/s, since the last scrape",
             d_prompt_n / d_prompt_s if d_prompt_s > 0 else 0),
            ("llamacpp:predicted_tokens_seconds", "gauge", "Average generation throughput in tokens/s, since the last scrape",
             d_predicted_n / d_decode_s if d_decode_s > 0 else 0),
            ("llamacpp:requests_processing", "gauge", "Requests running", running),
            ("llamacpp:requests_deferred", "gauge", "Requests waiting their turn", s.get("queued") or 0),
            ("strata:requests_total", "counter", "Requests finished", t["requests"]),
            ("strata:drafts_offered_total", "counter", "Speculative draft tokens offered", t["drafts_offered"]),
            ("strata:drafts_accepted_total", "counter", "Speculative draft tokens accepted", t["drafts_accepted"]),
            ("strata:tool_calls_unread_total", "counter", "<tool_call> blocks returned as text (an undeclared name or a form the template does not use)",
             t.get("tool_calls_unread", 0)),
            ("strata:tool_markup_retries_total", "counter", "Replies that ended in tool-call markup that is no call and were written again once (STRATA_TOOL_MARKUP_RETRY)",
             t.get("tool_markup_retries", 0)),
            ("strata:tool_args_repaired_total", "counter", "Tool call arguments (a JSON array or object) that were damaged and read as written",
             t.get("tool_args_repaired", 0)),
            ("strata:model_loaded", "gauge", "1 while the model is loaded", int(self.loaded())),
        ]
        # #6081: the conversation cache from the engine's log: parks, restores, evictions and the refused parks by reason
        cc = self.conv_log.poll(getattr(self.engine, "log_path", None), getattr(self.engine, "log_start", None))
        rows += [
            ("strata:conversation_cache_parked", "gauge", "Conversations parked now", cc["parked"]),
            ("strata:conversation_cache_parks_total", "counter", "Conversations parked", cc["parks"]),
            ("strata:conversation_cache_restores_total", "counter", "Parked conversations restored", cc["restores"]),
            ("strata:conversation_cache_evictions_total", "counter", "Parked conversations evicted", cc["evictions"]),
        ]
        refused = "strata:conversation_cache_refused_total"
        return ("".join(f"# HELP {name} {help_}\n# TYPE {name} {kind}\n{name} {value}\n" for name, kind, help_, value in rows) +
                f"# HELP {refused} Conversations the cache did not park, by reason\n# TYPE {refused} counter\n" +
                "".join(f'{refused}{{reason="{r}"}} {n}\n' for r, n in sorted(cc["refused"].items())))

    def v1_status(self) -> dict:
        """GET /v1/status: what this server is and does, for a client that would rather ask than guess (a front-end
        that polls its OpenAI-compatible server's status, collabosm's for one): the model and its window, images,
        the APIs, what is running, and the last request's timings in llama.cpp's names.  /metrics has the rest."""
        with self.status_lock:
            s, totals = dict(self.status), dict(self.totals)
            last_t, last_at = (dict(self.last_timings) if self.last_timings else None), self.last_request_at
            running = len(self.live_reqs) if self.live_reqs else int(bool(s.get("busy")))
        tel = self.telemetry.snapshot() if getattr(self, "telemetry", None) else {"now": {}, "static": {}}
        hw, static = tel.get("now") or {}, tel.get("static") or {}

        def scaled(v, unit, digits=0):
            return round(v / unit, digits) if isinstance(v, (int, float)) else None

        busy, ctx = bool(s.get("busy")), self.reported_ctx()
        images = self.has_vision()
        return {
            "service": "strata", "model": self.model,
            "loaded": self.loaded(), "auto_load": hasattr(self.engine, "restart"),
            **({"cautious_state": dict(self.cautious_state)} if getattr(self, "cautious_state", None) else {}),
            "structured_output": {"formats": ["json_object", "json_schema"], "method": "prompt_and_validate",
                                  "constrained_decoding": bool(getattr(self.engine, "supports_mask", False) and constrain.available()),
                                  "tools_with_json": self.mask_available(),   # /v1/chat/completions takes tools + a JSON format together when the mask is on
                                  "stream_buffered": True},
            "engine": (getattr(self.engine, "info", {}) or {}).get("version"),
            "started": int(self.started_at), "uptime_s": int(time.time() - self.started_at),
            "cache_max_tokens": ctx,
            "context": {"native": ctx, "max_positions": ctx},
            # one request at a time (more wait their turn), or "parallel": N batch slots (#465)
            "concurrency": {"serving": max(1, int(getattr(self.engine, "batch", 0) or 0)),
                            "requested": getattr(self, "requested_slots", max(1, int(getattr(self.engine, "batch", 0) or 0)))},
            "dialects": ["/v1/chat/completions", "/v1/completions", "/v1/messages", "/v1/responses"],
            "vision": {"enabled": images, "available": images, "error": None},
            "image_generation": self.images.status() if self.images is not None else {"enabled": False},
            **({"supports_mongrel_kv_v2": True} if self.mongrelkv_policy.enabled else {}),
            "activity": {"requests": totals["requests"] + running,
                         "in_flight": running + int(s.get("queued") or 0),
                         "last_request_at": int(last_at) if last_at else None},
            "last_timings": last_t,
            **({"ling32": ling32_kind.stats_view(getattr(self.engine, "info", None), getattr(self.engine, "last", None), getattr(self.engine, "stat", None), self.totals, args=(getattr(self.engine, "spawn", None) or (None, []))[1])}
               if getattr(self.engine, "ling32_engine", False) is True else {}),
            **({"nemochonk": nemochonk_kind.stats_view(getattr(self.engine, "info", None), getattr(self.engine, "last", None), getattr(self.engine, "stat", None), self.totals)}
               if getattr(self.engine, "nemochonk_engine", False) is True else {}),
            "vram": dict((getattr(self.engine, "info", {}) or {}).get("vram") or {},
                         elastic=bool((getattr(self.engine, "info", {}) or {}).get("vram_elastic"))),
            "machine": {
                "at": int(time.time()),
                "gpu": {"name": static.get("gpu_name"), "used_mib": scaled(hw.get("gpu_mem_used"), 2 ** 20),
                        "total_mib": scaled(hw.get("gpu_mem_total"), 2 ** 20), "util_pct": hw.get("gpu_util"),
                        "temp_c": hw.get("gpu_temp"), "power_w": hw.get("gpu_power")} if static.get("gpu_name") else None,
                "ram": {"used_gib": scaled(hw.get("ram_used"), 2 ** 30, 1),
                        "total_gib": scaled(hw.get("ram_total"), 2 ** 30, 1)} if hw.get("ram_total") else None}}

    def render_prompt(self, messages, tools, kwargs) -> str:
        """The template rendered.  #458: with `effort_end`, a request with a non-default effort (low, medium or no
        thinking) is rendered as a default one up to the answer - the same prompt start, so the conversation cache
        keeps it - and its effort follows in a short system turn right before the answer (thinking off: the template's
        empty thinking block).  The engine (--tail-role-token) checkpoints in front of that turn."""
        if getattr(self, "family", None) == "hy4-flash":   # Hy4.1-Flash GGUF: ChatTemplate.render applies per-template low/max clamping via hy4_dialect
            return self.template.render(messages, tools=tools, **kwargs)
        if self.hy4:                                   # legacy Hy4: template reads reasoning_effort no_think | high | max (serve/hy4_dialect.py)
            return self.template.render(messages, tools=tools, **hy4_dialect.template_kwargs(kwargs))
        if getattr(self, "muse", False):               # #11760: Muse's pack template has no off switch; open user channel directly when no tools are offered
            rendered = self.template.render(messages, tools=tools, **kwargs)
            if not tools and kwargs.get("enable_thinking") is False and rendered.endswith("<|start|>assistant"):
                rendered += muse_dialect.LEAD + "user" + muse_dialect.MSG
            return rendered
        if getattr(self, "ling32", False):            # Ling's template thinks when `enable_thinking` is missing: it is always passed (serve/ling32_dialect.py)
            return self.template.render(messages, tools=tools, **ling32_dialect.template_kwargs(kwargs))
        if getattr(self, "nemochonk", False):         # NemoChonk: the template (frontend.ChatTemplate.render) always passes reasoning_effort (low / high / max, or none), serve/nemochonk_dialect.py
            return self.template.render(messages, tools=tools, **kwargs)
        if getattr(self, "family", None) == "qwen4":
            rendered = self.template.render(messages, tools=tools, **qwen4_dialect.template_kwargs(kwargs))
            if getattr(self, "effort_end", False) and not (messages and messages[-1].get("role") == "assistant"):
                return qwen4_dialect.tail_effort(rendered)
            return rendered
        if self.inkling:                               # Inkling-2-Mini: the request's thinking level reaches the template; level 0 skips the thinking turn at the prompt boundary (#6612, #6620, #6627)
            tk = inkling_dialect.template_kwargs(kwargs)
            on = bool(tk["enable_thinking"])
            tail = ""
            if getattr(self, "effort_end", False) and not (messages and isinstance(messages[-1], dict) and messages[-1].get("role") == "assistant"):
                # #7241 (opt-in, "effort_position": "end"): the history at the constant level, the request's own level as the last system turn (a
                # prefilled reply keeps the level at the top: a turn after it would cut the reply off)
                head, tail = inkling_dialect.effort_tail(kwargs)
                if tail:                    # enable_thinking too: the frontend renders the history differently when it is false
                    tk = {**tk, "reasoning_effort": head, "enable_thinking": inkling_dialect.effort_of({"reasoning_effort": head})[1] > 0.0}
            rendered = self.template.render(inkling_dialect.prepare_messages(messages, has_tools=bool(tools), thinking=on), tools=tools, **tk)
            return inkling_dialect.finish_prompt(rendered + tail, has_tools=bool(tools), thinking=on)
        effort = kwargs.get("reasoning_effort")
        off = not thinking_enabled(kwargs)
        if not self.effort_end or (not off and effort in (None, "", "xhigh", "high")):
            return self.template.render(messages, tools=tools, **kwargs)
        base = {k: v for k, v in kwargs.items() if k not in ("reasoning_effort", "enable_thinking")}
        history = self.template.render(messages, tools=tools, add_generation_prompt=False, **base)
        full = self.template.render(messages, tools=tools, add_generation_prompt=True, **kwargs)
        mine = self.template.render(messages, tools=tools, add_generation_prompt=False, **kwargs)
        if not full.startswith(mine):                  # a template this cannot take apart: rendered as asked
            return full
        tail = "" if off else EFFORT_TURN.format(EFFORT_TEXT.get(effort, EFFORT_TEXT["medium"]))
        return history + tail + full[len(mine):]

    CONTINUE_MARK = "\u2060strata-continue-here\u2060"     # never in a request (checked): where the open reply stops

    def render_continuation(self, messages, tools, kwargs) -> str:
        """continue_final_message: the prompt ends at the last character of the unfinished reply.  The reply is
        rendered as a finished one with a mark after its last character, by render_prompt (every family's own path,
        unchanged), and the prompt is cut at the mark: what the template writes after it (the end of the turn, a
        new reply) is dropped.  The answer goes on after the template's closed thinking; the thinking goes on inside
        the template's open thinking block.  A template that does not write the part to continue is a 400."""
        mode = continuation_of(messages)
        last = {k: v for k, v in messages[-1].items() if k != CONTINUE_KEY}
        if any(self.CONTINUE_MARK in str(m.get("content", "")) + str(m.get("reasoning_content", "")) for m in messages):
            raise ValueError("continue_final_message: a message holds the server's continuation mark")
        if mode == "reasoning":
            if not thinking_enabled(kwargs):
                raise ValueError("continue_final_message: the last message has only reasoning_content, and thinking is off")
            last["reasoning_content"] = last["reasoning_content"] + self.CONTINUE_MARK
            last["content"] = ""
        else:
            text = last.get("content")
            last["content"] = (text if isinstance(text, str) else "".join(
                p.get("text", "") for p in text if isinstance(p, dict))) + self.CONTINUE_MARK
        rendered = self.render_prompt(messages[:-1] + [last], tools, kwargs)
        if rendered.count(self.CONTINUE_MARK) != 1:
            raise ValueError(f"continue_final_message: this model's chat template does not write the {mode} of the last "
                             "message, so it cannot be continued")
        return rendered[:rendered.index(self.CONTINUE_MARK)]

    def encode_prompt(self, messages, tools, kwargs, store: bool = True) -> list[int]:
        """The request's prompt: the template rendered and tokenized.  #537: a <think> / </think> written inside a
        message's text is encoded as the text it is, not as the model's reasoning markers (the template's own are).
        A control token's text (<|im_start|>, <|im_end|>, <|endoftext|>, ...) inside a message is text as well: only
        the control tokens the template writes are control tokens.  `store=False` (a token count) reuses the kept
        prompts without adding or replacing one."""
        return self._encode_prompt(messages, tools, kwargs, store)[0]

    def _encode_prompt(self, messages, tools, kwargs, store=True) -> tuple[list[int], bool]:
        """Serialize rendering/tokenization across concurrent requests and track pending encodes (PR #11650)."""
        engine = getattr(self, "engine", None)
        owner = engine if engine is not None and hasattr(engine, "_encode_pending") else self
        lock = getattr(owner, "_encode_pending_lock", None)
        if lock is None:
            lock = self._encode_pending_lock
        with lock:
            owner._encode_pending = getattr(owner, "_encode_pending", 0) + 1
        try:
            with self._encode_lock:
                return self._encode_prompt_locked(messages, tools, kwargs, store)
        finally:
            with lock:
                owner._encode_pending = max(0, getattr(owner, "_encode_pending", 1) - 1)

    def _encode_prompt_locked(self, messages, tools, kwargs, store=True) -> tuple[list[int], bool]:
        """Return prompt IDs and whether the template already closed reasoning."""
        if getattr(self, "nemochonk", False):                # a tool's or a schema's KEY spelled like a control token is text as well (mark_think_literals marks values only)
            marked_tools, keys_changed = mark_json_literals(tools, self.literals)
            schema = kwargs.get("json_schema")
            schema_changed = False
            if schema is not None:
                schema, schema_changed = mark_json_literals(schema, self.literals)
            marked, _, msg_changed = mark_think_literals(messages, None, self.literals,
                                                         force=keys_changed or schema_changed)
            changed = msg_changed or keys_changed or schema_changed
            if changed:
                if not keys_changed and tools is not None:
                    marked_tools, _ = mark_json_literals(tools, self.literals, force=True)
                if not schema_changed and schema is not None:
                    schema, _ = mark_json_literals(schema, self.literals, force=True)
                if schema is not None:
                    kwargs = {**kwargs, "json_schema": schema}
        else:
            marked, marked_tools, changed = mark_think_literals(messages, tools, self.literals)
        prompt = (self.render_continuation(marked, marked_tools, kwargs) if continuation_of(messages)
                  else self.render_prompt(marked, marked_tools, kwargs))
        # Check before restoring literal tags from user text and before tokenization.
        closed = prompt.rstrip().endswith(self.think_end)
        plain = ()
        if changed:
            prompt, plain = unmark_think_literals(prompt, self.literals)
        if self.prompts is not None:            # #567: only what follows the last special shared with a recent prompt
            return self.prompts.encode(prompt, plain, store), closed
        ids = self.tok.encode(prompt, parse_special=True, plain=plain) if plain else \
            self.tok.encode(prompt, parse_special=True)
        return ids, closed

    @staticmethod
    def _fetch_images(images, fetched, cancel):
        """An image URL is downloaded first, outside the FIFO: under it, a slow server held every other request
        for as long as urlopen waited.  `fetched`: URLs `_note_unreadable_tool_images` already downloaded."""
        def fetch(src):
            if cancel is not None and cancel.is_set():
                raise ClientGone()
            if src.startswith(("http://", "https://")):
                return fetched[src] if fetched is not None and src in fetched else Vision.download(src)
            return src
        return [fetch(src) for src in images]

    def expand_image_tokens(self, images, ids, cancel=None, fetched=None, count_only=False):
        """-> (ids, encoded).  The rendered prompt's ids with each image placeholder replaced by the run of image
        tokens its picture takes - the prompt a request's answer would read.  `encoded`: the encoder's
        (embeddings file, token count) pairs, which prepare() combines into the GENI file.  Shared by `prepare()`
        and POST /tokenize, so both count the same prompt."""
        if self.offline and any(src.startswith(("http://", "https://")) for src in images):
            raise ValueError("offline mode cannot download an image URL; send a data: image instead")
        if self.vision is None:
            raise ValueError("this server was started without the vision encoder (run setup again and choose "
                             "'vision'), so it cannot read images")
        images = self._fetch_images(images, fetched, cancel)
        if count_only and isinstance(self.vision, (Hy4FlashPictures, ds_pictures.DsPictures)):
            pictures = [Vision.load(src) if isinstance(src, str) else src for src in images]
            ids, _ = self.vision.build(ids, pictures, count_only=True)
            return ids, []
        pad = self.tok.encode(IMAGE_PAD, parse_special=True)[0]
        start = self.tok.encode(VISION_START, parse_special=True)[0]
        # Encode only while the engine is idle: the engine and the image encoder (a separate process) must not
        # run on the GPU at the same time - an encode during a running request left that request stuck at
        # "reading the prompt" with CPU and GPU busy, for good (reproduced).  So encoding takes its turn in the
        # same FIFO as the requests.
        encoded = None
        # A cached CPU image count only needs the rows already in the reader cache. It can answer while the engine
        # is generating, without touching the encoder process or its cache files. Keep the cache lock across the
        # lookup and read so an engine turn cannot evict a path between them. New images and every generation request
        # retain the FIFO turn, which also protects generation's temporary embedding inputs from cache eviction.
        if count_only and not getattr(self.vision, "requires_engine_turn", True):
            lock = getattr(self.vision, "lock", None)
            cached = getattr(self.vision, "all_cached", None)
            if lock is not None and cached is not None:
                with lock:
                    if cached(images):
                        encoded = (self.vision.encode_all(images, cancel) if hasattr(self.vision, "encode_all")
                                   else [self.vision.encode(src) for src in images])
        if encoded is None:
            with self._turn(cancel):
                if not (hasattr(self.vision, "all_cached") and self.vision.all_cached(images)):
                    self._vision_up()
                try:
                    encoded = (self.vision.encode_all(images, cancel) if hasattr(self.vision, "encode_all")
                               else [self.vision.encode(src) for src in images])
                finally:
                    self.last_image_at = time.time()
                    self._vision_post_encode()
        # one placeholder per image -> one per image token.  Only the markers the template writes for an image
        # (right after the vision start) are images: the same text inside a message (an agent reading these docs,
        # #150) is kept as plain text, or it took an image's place and the counts no longer matched.
        literal = self.tok.encode(IMAGE_PAD, parse_special=False)
        out, k = [], 0
        for j, t in enumerate(ids):
            if t == pad and j > 0 and ids[j - 1] == start:
                # more pairs than images: text parts that cut both markers apart (the literal marks keep whole ones text)
                if k == len(encoded):
                    raise ValueError("the prompt and its images do not match")
                out += [pad] * encoded[k][1]
                k += 1
            elif t == pad:
                out += literal
            else:
                out.append(t)
        if k != len(encoded):
            raise ValueError("the prompt and its images do not match")
        return out, encoded

    @contextlib.contextmanager
    def _turn(self, cancel=None):
        """The engine's single turn (self.fifo) for an image encode.  #1999: a client that leaves while this request
        waits for it gives its place up (ClientGone), as a queued generation does (#1619)."""
        if cancel is None:
            self.fifo.acquire()
        else:
            since = time.perf_counter()                 # its place in line, kept between two tries
            while not self.fifo.acquire(timeout=0.25, since=since):
                if cancel.is_set():
                    raise ClientGone()
        try:
            yield
        finally:
            self.fifo.release()

    def _note_unreadable_tool_images(self, messages, cancel=None, retained=None):
        """A picture a tool returned (Claude Code's Read of an image file) that this server cannot read - it has no
        image encoder, or the encoder refuses that picture - becomes a short note in its place instead of a 400.
        Clients resend the whole history every turn, so one unreadable tool picture would fail every later request of
        the conversation; a picture the user sends keeps the 400. During prepare(), retained files carry the
        successful encodes forward to the prompt's image pass."""
        fetched = {}                     # a URL's bytes, so prepare() does not download the same picture again
        for m in messages:
            content = m.get("content")
            if m.get("role") != "tool" or not isinstance(content, list):
                continue
            for n, item in enumerate(content):
                if not isinstance(item, dict) or item.get("type") != "image":
                    continue
                why = None if self.has_vision() else "this server has no image encoder"
                if why is None:
                    src = item["source"]
                    try:
                        if cancel is not None and cancel.is_set():
                            raise ClientGone()
                        if self.offline and src.startswith(("http://", "https://")):
                            raise ValueError("offline mode cannot download an image URL")
                        if src.startswith(("http://", "https://")):
                            src = fetched[item["source"]] = Vision.download(src)   # outside the FIFO, as in prepare()
                        if self.vision is not None:
                            with self._turn(cancel):  # the encoder takes its turn with the requests (see below)
                                if retained is not None and isinstance(self.vision, Vision):
                                    # Begin retention in FIFO order without holding the encoder lock between phases.
                                    retained.enter_context(self.vision.retain_cache())
                                    retained = None
                                if not self._vision_all_cached([src], strict=True):
                                    self._vision_up()     # an elastic encoder is not running until a picture needs it
                                try:
                                    self.vision.encode(src)
                                finally:
                                    self.last_image_at = time.time()
                                    self._vision_post_encode()
                        else:
                            # Muse Glimmer in-process vision requires decoded PNG/JPEG/BMP (no GIF/truncated files)
                            raw_bytes = src if isinstance(src, bytes) else Vision.load(src)
                            if getattr(self, "muse", False):
                                muse_kind.normalize_image(raw_bytes)
                            else:
                                Vision.normalize(raw_bytes)
                    except (ValueError, OSError, RuntimeError) as e:    # RuntimeError: the encoder did not start
                        why = str(e)
                if why is not None:
                    print(f"[strata] a picture a tool returned was left out of the prompt: {why}", flush=True)
                    content[n] = {"type": "text", "text": f"[image omitted: {why}]"}
        return fetched

    def forget_prompt(self, ids):
        if self.prompts is not None:
            self.prompts.forget(ids)


    def prepare(self, messages, tools, kwargs, max_new=None, force=None, req=None, cancel=None):
        """-> (ids, thinking, max_new). An unset or non-positive max_new (some clients send -1) means "unlimited":
        the rest of the context.  `force` (forced_call): without thinking the reply starts with it, so it ends the
        prompt; with thinking, Service.run writes it once the thinking is over."""
        with contextlib.ExitStack() as retained:
            return self._prepare(messages, tools, kwargs, max_new, force, req, cancel, retained)

    def _prepare(self, messages, tools, kwargs, max_new, force, req, cancel, retained):
        # `cancel` (#1999): set when the client hangs up; the downloads, the wait for the turn and the encodes stop
        # between pictures and raise ClientGone
        if isinstance(self.vision, MuseVision):
            muse_vision.prepare_tool_images(messages, images_of([m for m in messages if m.get("role") != "tool"]))
        # Cached tool images are references in browser history, never arbitrary file paths or huge base64 strings.
        for message in messages:
            for part in message.get("content", []) if isinstance(message.get("content"), list) else []:
                source = part.get("source", "") if isinstance(part, dict) else ""
                if isinstance(part, dict) and part.get("type") == "image" and isinstance(source, str) and source.startswith("strata-tool-media:"):
                    name = source[len("strata-tool-media:"):]
                    if not re.fullmatch(r"[0-9a-f]{64}\.(png|jpg|webp)", name):
                        raise ValueError("invalid tool image reference")
                    # Clients resend old tool results. A removed cache or disabled feature must not poison
                    # every later turn; keep the other text and replace only the unavailable picture.
                    media_dir = self.mcp.media_dir if self.mcp is not None else None
                    image = Path(media_dir) / name if media_dir is not None else None
                    if image is None or not image.is_file():
                        why = "tool image cache is disabled" if image is None else "cached tool image is no longer available"
                        part.clear()
                        part.update(type="text", text=f"[image omitted: {why}]")
                    else:
                        part["source"] = str(image)
        if getattr(self, "ling32", False):   # the thinking switch is always explicit (the template's own default is ON): the request's, else the config's `thinking`
            kwargs = {**kwargs, "enable_thinking": ling32_dialect.wants_thinking(kwargs)}
        if getattr(self, "muse", False) and tools and kwargs.get("enable_thinking") is False:
            # #11760: with tools, render_prompt cannot prefill to=user so Muse still thinks at low;
            # keep thinking enabled for budget/wrap-up and reasoning restore.
            kwargs = {k: v for k, v in kwargs.items() if k != "enable_thinking"}
        fetched = self._note_unreadable_tool_images(messages, cancel, retained)
        keep_hist = (kwargs.get("preserve_thinking") is not False and kwargs.get("preserve_reasoning") is not False
                     and kwargs.get("preserved_thinking") is not False)
        # #11459: internal MCP rounds reuse the request event and do not always pass req.
        scope = getattr(cancel, "_strata_reasoning_scope", None)
        if scope is None:
            scope = self._reasoning_scope(req or {}, getattr(cancel, "_strata_key", None), tools)
            if cancel is not None:
                cancel._strata_reasoning_scope = scope
        thread = self._restore_reasoning(messages, scope, preserve=keep_hist)
        if cancel is not None:
            cancel._strata_thread = thread
        ids, closed = self._encode_prompt(messages, tools, kwargs)
        encoded_ids = ids
        thinking = thinking_enabled(kwargs)
        if thinking and not continuation_of(messages):
            thinking = not closed
            if self.parser_cls is JsonOutputParser:
                source = getattr(self.template, "source", None)
                if isinstance(source, str) and "<think>" not in source and "[THINK]" not in source:
                    thinking = False
        if force and (not thinking or self.inkling):   # Inkling: the call opens the reply (no thinking pass to wait for)
            ids = ids + self.tok.encode(force, parse_special=True)
        self.embeddings.path = None
        self.embeddings.keys = None
        images = images_of(messages)
        had_images = bool(images)
        self.embeddings.hy4 = self._drop_hy4_images(getattr(self.embeddings, "hy4", None))
        self.embeddings.inkling = self._drop_hy4_images(getattr(self.embeddings, "inkling", None))      # an earlier pass of this request left its files: gone first
        gguf_images = False
        extra_img_tokens = 0
        hy4_inline_images = (self.hy4 or (getattr(self, "model_arch", None) == "hy4-flash" and getattr(self, "backend", None) in ("hip", "sycl"))) and not isinstance(self.vision, Hy4FlashPictures)
        if images and (hy4_inline_images or self.inkling or getattr(self, "ling32", False) or getattr(self, "nemochonk", False) or (getattr(self, "muse", False) and not isinstance(self.vision, MuseVision))):    # Hy4-Flash / Inkling-2-Mini / Ling-3.2-Air / Qwen4 / Muse Glimmer: in-process engine reads pictures directly (INFO images=1)
            kind_mod = inkling_kind if self.inkling else ling32_kind if getattr(self, "ling32", False) else nemochonk_kind if getattr(self, "nemochonk", False) else muse_kind if getattr(self, "muse", False) else hy4_kind
            if (getattr(self.engine, "info", None) or {}).get("images") != 1:
                raise ValueError(kind_mod.NO_IMAGES_REPLY)
            if self.offline and any(src.startswith(("http://", "https://")) for src in images):
                raise ValueError("offline mode cannot download an image URL; send a data: image instead")
            sizes: list[int] = []

            # the reader the engine really chose (its INFO line, `vision_reader=gpu|cpu`; the Qwen rule covers Inkling) decides the cap and the silence allowance:
            # a CUDA card with the GPU reader is not capped, a small card that reads on the CPU is; an engine that does not say keeps the start-up setting
            ink_cpu = self.inkling_cpu_pictures
            ink_cap = self.inkling_image_max_px
            if self.inkling and (getattr(self.engine, "info", None) or {}).get("vision_reader") in ("gpu", "cpu"):
                ink_info = self.engine.info
                ink_cpu = inkling_kind.cpu_picture_reader(self.inkling_cfg, ink_info)
                try:
                    ink_cap = inkling_kind.image_cap_pixels(self.inkling_cfg, info=ink_info)
                except ValueError:
                    pass

            def picture(data, _cap=ink_cap if self.inkling else 0, _cpu=ink_cpu):
                if getattr(self, "muse", False):
                    return muse_kind.normalize_image(data, max_side=self.glimmer_image_max_side)
                data = Vision.normalize(data)
                if _cap:
                    data, note = inkling_kind.cap_picture(data, _cap, cpu=_cpu)
                    if note:
                        print(f"[strata] {note}", flush=True)
                if self.inkling:
                    sizes.append(inkling_kind.picture_pixels(data))
                return data
            written = kind_mod.write_images(
                images, lambda s: fetched[s] if s in fetched else Vision.load(s), picture, cancel)
            if self.inkling:
                self.embeddings.inkling = written
                # #7043: where the reader is the CPU, the engine says nothing while it reads a picture: this request may stay silent for as long as the
                # pictures take (measured), at least engine_silence_s (StrataEngine.generate)
                allow = inkling_kind.picture_allowance_s(sizes, ink_cap) if ink_cpu else 0.0
                self.embeddings.inkling_allow = allow
                if allow > float(getattr(self.engine, "silence_s", 0) or 0):
                    print(f"[strata] {len(sizes)} picture(s), {sum(sizes) / 1e6:.2f} MP in all: the engine's CPU picture reader may take a while, "
                          f"this request may stay silent for up to {allow:.0f} s", flush=True)
            else:
                self.embeddings.hy4 = written
                if getattr(self, "muse", False):
                    extra_img_tokens = muse_kind.extra_prompt_tokens(
                        written,
                        patch_count=ids.count(muse_vision.PATCH),
                        info=getattr(self.engine, "info", None),
                    )
                if getattr(self, "nemochonk", False) and nemochonk_images.expands_in_serve(getattr(self.engine, "info", None)):
                    ids = nemochonk_images.expand(ids, written)     # ncx: every grid cell's [IMG] with [IMG_BREAK] / [IMG_END], the template writes one per picture
            images = []
        if images:
            if self.offline and any(src.startswith(("http://", "https://")) for src in images):
                raise ValueError("offline mode cannot download an image URL; send a data: image instead")
            if self.vision is None:
                raise ValueError("this server was started without the vision encoder (run setup again and choose "
                                 "'vision'), so it cannot read images")
            # An image URL is downloaded first, outside the FIFO: under it, a slow server held every other request
            # for as long as urlopen waited.
            def fetch(src):
                if cancel is not None and cancel.is_set():
                    raise ClientGone()
                return fetched[src] if src in fetched else Vision.download(src) \
                    if src.startswith(("http://", "https://")) else src
            images = [fetch(src) for src in images]
            if isinstance(self.vision, (Hy4FlashPictures, ds_pictures.DsPictures)):
                ids, self.embeddings.path = self.vision.build(ids, [Vision.load(src) if isinstance(src, str) else src for src in images])
                images = []
                gguf_images = True
        if images and isinstance(self.vision, MuseVision):
            ids = muse_vision.markers(ids, len(images))
            pad, start = muse_vision.PATCH, muse_vision.START
        elif images:
            pad = self.tok.encode(IMAGE_PAD, parse_special=True)[0]
            start = self.tok.encode(VISION_START, parse_special=True)[0]
            # Encode only while the engine is idle: the engine and the image encoder (a separate process) must not
            # run on the GPU at the same time - an encode during a running request left that request stuck at
            # "reading the prompt" with CPU and GPU busy, for good (reproduced).  So encoding takes its turn in the
            # same FIFO as the requests.
        with (self._turn(cancel) if images else contextlib.nullcontext()), \
                (self.vision.batch() if images and hasattr(self.vision, "batch") else contextlib.nullcontext()):
            if images:
                if not self._vision_all_cached(images, strict=True):
                    self._vision_up()
                try:
                    encoded = (self.vision.encode_all(images, cancel) if hasattr(self.vision, "encode_all")
                               else [self.vision.encode(src) for src in images])
                finally:
                    self.last_image_at = time.time()
                    self._vision_post_encode()
                # one <|image_pad|> per image -> one per image token.  Only the markers the template writes for an image
                # (right after <|vision_start|>) are images: the same text inside a message (an agent reading these docs,
                # #150) is kept as plain text, or it took an image's place and the counts no longer matched.
                literal = self.tok.encode(IMAGE_PAD, parse_special=False)
                out, k = [], 0
                for j, t in enumerate(ids):
                    if t == pad and j > 0 and ids[j - 1] == start:
                        # more pairs than images: text parts that cut both markers apart (the literal marks keep whole ones text)
                        if k == len(encoded):
                            raise ValueError("the prompt and its images do not match")
                        out += [pad] * encoded[k][1]
                        k += 1
                    elif t == pad:
                        out += literal
                    else:
                        out.append(t)
                if k != len(encoded):
                    raise ValueError("the prompt and its images do not match")
                ids = out
            ctx = self.engine.max_context
            if ctx <= 0:
                if getattr(self.engine, "starting", False):   # #344: (re)starting, not a prompt that is too long
                    raise EngineStarting("the engine is starting (a minute or two); try again shortly")
                # a failed restart leaves max_context 0: check against the last known context, so the request reaches
                # run() - which starts the engine again - instead of failing with "exceeds the context (0)" forever
                ctx = getattr(self.engine, "known_ctx", 0)
                if ctx <= 0:
                    raise EngineStarting("the engine is starting (a minute or two); try again shortly")
            mk_meta = req.get("_mongrel_kv") if isinstance(req, dict) else None
            mk_prefix_tokens = (
                int(mk_meta.get("pos_offset") or 0) + int(mk_meta.get("n_tokens") or 0)
                if isinstance(mk_meta, dict) and mk_meta.get("format") == "mkkv"
                else 0
            )
            eff_prompt_len = len(ids) + extra_img_tokens + mk_prefix_tokens
            room = ctx - CTX_SLACK - eff_prompt_len
            hy4_canon_pad = (
                min(max(64, eff_prompt_len // 20), max(0, room - 1))
                if (self.fit_max_tokens and (self.family == "hy4-flash" or getattr(self.engine, "hy4_engine", False)))
                else 0
            )
            eff_fit_room = max(1, room - hy4_canon_pad) if room >= 1 else room
            if max_new is None or max_new <= 0 or (self.fit_max_tokens and room < 1):
                if room < 1:
                    # A prompt refused for the context is not kept (#567): the client cannot resend it unchanged.  The
                    # other refusals (engine starting, images) keep it: the same prompt comes back and its encode is reused.
                    self.forget_prompt(encoded_ids)
                    raise ContextOverflow("request exceeds the context window: "
                                          f"prompt ({eff_prompt_len} tokens) leaves no room to answer in the context "
                                          f"({ctx}); requests are never truncated", prompt=eff_prompt_len, context=ctx)
                max_new = eff_fit_room
            elif max_new > eff_fit_room:
                floor = fit_floor(ctx)
                req_floor = req.get("strata_min_completion_tokens") if isinstance(req, dict) else None
                if isinstance(req_floor, int) and not isinstance(req_floor, bool) and req_floor > 0:
                    floor = max(floor, min(req_floor, max(floor, ctx // 4)))
                if self.fit_max_tokens and room < floor:
                    # #5924: a clamp to a few hundred tokens left a thinking model no room to answer (or to write a tool
                    # call); agents resent the turn and wrote the same truncated sentence again and again.  The context is
                    # all but full: a 400 that says so makes the client compact (Claude Code reads "prompt is too long").
                    self.forget_prompt(encoded_ids)
                    raise ContextOverflow("request exceeds the context window: "
                                          f"the prompt ({eff_prompt_len} tokens) leaves {max(0, room)} of the {ctx}-token "
                                          f"context, fewer than the {floor} an answer needs; Strata never truncates "
                                          f"requests. Shorten the conversation, or send max_tokens {max(0, room)} or less",
                                          prompt=eff_prompt_len, context=ctx, max_new=max_new, min_room=floor)
                if not self.fit_max_tokens:
                    if max_new > room:
                        self.forget_prompt(encoded_ids)
                        raise ContextOverflow("request exceeds the context window: "
                                              f"prompt ({eff_prompt_len} tokens) + max tokens ({max_new}) exceeds the context "
                                              f"({ctx}); requests are never truncated. Send a smaller "
                                              f"max_tokens (at most {max(0, room)} here), or add \"fit_max_tokens\": true to the "
                                              "model's strata-<model>.json to shorten it to the room left (#545)",
                                              prompt=eff_prompt_len, context=ctx, max_new=max_new)
                else:
                    clamped = max(1, eff_fit_room)
                    print(f"[strata] max_tokens {max_new} shortened to {clamped}: the prompt ({eff_prompt_len} tokens) leaves that much "
                          f"of the context ({ctx}); \"fit_max_tokens\": false answers 400 instead", flush=True)
                    max_new = clamped          # a shorter completion beats a 400 (the default)
            if images:
                # The request's images in one file for GENI (~10 MB a picture), written once nothing above refuses the
                # request: one refused after it (the engine starting, no room) left it in the vision directory for good,
                # one more for every retry of a 503.  run() deletes it; drop_embeddings() if run() never starts.
                combined = combined_embeddings_path(self.vision.dir, sum(Path(p).stat().st_size for p, _ in encoded))
                self.embeddings.path = combined             # first, so a half-written one is found as well
                # #2228: each picture's key is its normalized bytes' hash (the encoder's file name), so the engine's
                # conversation cache matches a picture by what it is, not by its embedding floats: a picture encoded again
                # (an encoder restart, the cache's eviction) with other bits still matches its checkpoints
                self.embeddings.keys = [Path(p).stem[:16] for p, _ in encoded]
                write_temporary(combined, [p for p, _ in encoded])
        auto_prefix = False
        inkling_shared_ok = str((getattr(self.engine, "info", None) or {}).get("shared_prefix")) == "1"
        if (req is not None and "strata_prefix" not in req and self.inkling and not had_images and
                os.environ.get("STRATA_INKLING_SHARED_PREFIX") != "0" and inkling_shared_ok):
            # Pin only leading instructions; never include conversation-specific user text.
            count = 0
            for message in messages:
                if message.get("role") not in ("system", "developer"):
                    break
                count += 1
            if 0 < count < len(messages):
                req["strata_prefix"] = {"messages": count}
                auto_prefix = True
        if req is not None and req.get("strata_prefix") is not None:
            req["strata_prefix"] = self.resolve_prefix(req["strata_prefix"], messages, tools, kwargs, ids, had_images or gguf_images)
            if self.inkling and not inkling_shared_ok:
                if req["strata_prefix"]:
                    print("[strata] strata_prefix ignored: this Inkling engine does not advertise shared_prefix=1", flush=True)
                req["strata_prefix"] = {}
            elif auto_prefix:
                # Preserve uncontended cold-prefill batch shapes: an arbitrary split changes CUDA arithmetic.
                try:
                    chunk = int((getattr(self.engine, "info", None) or {}).get("chunk", 0))
                except (TypeError, ValueError):
                    chunk = 0
                n = req["strata_prefix"].get("tokens", 0)
                n = (n // chunk) * chunk if chunk > 0 else 0
                req["strata_prefix"] = {"tokens": n} if n > 0 else {}
        if self.inkling:                       # the thinking level decides (a forced call skips the thinking)
            word, level = inkling_dialect.effort_of(kwargs)
            if isinstance(req, dict):
                req["strata_effort"] = word      # (the default budget of this level: reasoning_budget)
            return ids, level > 0.0 and not force and continuation_of(messages) != "answer", max_new
        # continue_final_message: going on with the answer, the thinking is over (the parser starts in the answer)
        return ids, thinking and continuation_of(messages) != "answer", max_new

    PREFIX_END = "\u0001strata-prefix-end\u0001"          # marks where a message's shared part ends in the rendered prompt

    def resolve_prefix(self, spec, messages, tools, kwargs, ids, has_images=False) -> dict:
        """R1: `"strata_prefix"` marks the start of the prompt as a shared read-only prefix: a long document that many
        short questions follow.  Three ways to say where it ends: `{"messages": K}` (the first K messages), `{"message":
        I, "chars": N}` (the first N characters of message I's text: a document and its question in one message) or
        `{"tokens": N}`.  The engine reads the prompt in two parts there, keeps the checkpoint at the boundary pinned
        (never evicted) and does not park the branch it leaves, so N questions cost one prefix.  Returns
        {"tokens": N} (what the engine's `pin=N` takes: always a prefix of the prompt's ids, the tokenizer's merge across
        the boundary included), or {} when the prefix cannot be marked (said in the log: the request is never refused for
        it).  A malformed field is a 400."""
        keys = ("messages", "message", "chars", "tokens")
        if (not isinstance(spec, dict) or not spec or any(k not in keys for k in spec) or
                set(spec) not in ({"messages"}, {"tokens"}, {"message", "chars"})):
            raise ValueError('strata_prefix: {"messages": K} (the first K messages), {"message": I, "chars": N} (the first '
                             'N characters of message I) or {"tokens": N}')
        for k, v in spec.items():
            if not isinstance(v, int) or isinstance(v, bool) or v < (0 if k == "message" else 1):
                raise ValueError(f"strata_prefix.{k}: a whole number ({'0' if k == 'message' else '1'} or more)")
        if has_images:
            print("[strata] strata_prefix ignored: the request has images", flush=True)
            return {}
        what = ",".join(f"{k}={v}" for k, v in spec.items())

        def lcp(a, b):
            n = 0
            for x, y in zip(a, b):
                if x != y:
                    break
                n += 1
            return n

        def head_ids(msgs):
            """The ids the rendered `msgs` start with (a message's trailing marker cut at PREFIX_END when it is there)."""
            marked, marked_tools, changed = mark_think_literals(msgs, tools, self.literals)
            effort = kwargs.get("reasoning_effort")
            off = not thinking_enabled(kwargs)                # render_prompt's rule for #458's effort_end
            kw = ({k: v for k, v in kwargs.items() if k not in ("reasoning_effort", "enable_thinking")}
                  if self.family != "qwen4" and self.effort_end and (self.inkling or off or effort not in (None, "", "xhigh", "high")) else dict(kwargs))   # #7241: Inkling's history is always at the constant level
            kw["add_generation_prompt"] = False
            if self.inkling:
                marked = inkling_dialect.prepare_messages(marked)
                kw = inkling_dialect.template_kwargs(kw)
            elif self.family == "qwen4":                      # (the template itself raises on medium / max and on a conflicting pair: render_prompt's rule)
                kw = qwen4_dialect.template_kwargs(kw)
            text = self.template.render(marked, tools=marked_tools, **kw)
            if self.family == "qwen4" and self.effort_end:
                def starts_with(header):
                    tokens = self.tok.encode(header, parse_special=True)
                    return ids[:len(tokens)] == tokens
                text = qwen4_dialect.tail_effort(text, starts_with=starts_with)
            cut = text.find(self.PREFIX_END)
            if cut >= 0:
                text = text[:cut]
            if changed:
                text, plain = unmark_think_literals(text, self.literals)
                return self.tok.encode(text, parse_special=True, plain=plain)
            return self.tok.encode(text, parse_special=True)

        def safe_head_ids(msgs):
            """head_ids, but a prefix the chat template will not render alone is no reason to refuse the request (#8183, #8370, #8420): Qwen's templates raise "No user query found in messages." for a
            head that holds only the system message, and the app marks exactly that head on the first turn of an agent chat.  The request goes on without a pinned prefix, said in the log."""
            try:
                return head_ids(msgs)
            except ValueError as e:                           # TemplateRequestError is one; so is any refusal of the template's raise_exception
                print(f"[strata] strata_prefix {what} ignored: the chat template does not render that part of the conversation alone ({e})", flush=True)
                return None

        if "tokens" in spec:
            n = spec["tokens"]
        elif "messages" in spec:
            k = spec["messages"]
            if k >= len(messages):
                print(f"[strata] strata_prefix.messages={k} ignored: the request has {len(messages)} message(s) and the "
                      "prefix must leave at least the last one", flush=True)
                return {}
            head = safe_head_ids(messages[:k])
            if head is None:
                return {}
            n = lcp(head, ids)
        else:
            i, chars = spec["message"], spec["chars"]
            text = messages[i].get("content") if 0 <= i < len(messages) else None
            if not isinstance(text, str) or chars > len(text):
                print(f"[strata] strata_prefix ignored: message {i} has no text of {chars} characters", flush=True)
                return {}
            cut = messages[:i] + [{**messages[i], "content": text[:chars] + self.PREFIX_END}]
            head = safe_head_ids(cut)
            if head is None:
                return {}
            n = lcp(head, ids)
        if n < 1 or n >= len(ids) - 1:
            print(f"[strata] strata_prefix {what} ignored: it leaves no usable prefix of the {len(ids)}-token prompt "
                  f"(common start {n})", flush=True)
            return {}
        return {"tokens": n}

    def drop_embeddings(self) -> None:
        """Delete the combined image file prepare() wrote when no run() took it over (a run deletes its own as it
        ends): a request can end before its answer starts - its client gone, anything raised after prepare() - and
        then nothing else would.  The handler calls this when a request is done."""
        path, self.embeddings.path = getattr(self.embeddings, "path", None), None
        if path is not None:
            Path(path).unlink(missing_ok=True)
        self.embeddings.hy4 = self._drop_hy4_images(getattr(self.embeddings, "hy4", None))
        self.embeddings.inkling = self._drop_hy4_images(getattr(self.embeddings, "inkling", None))

    @staticmethod
    def _drop_hy4_images(paths):
        """Delete the picture files of a Hy4-Flash request (the engine has read them by the end of the request)."""
        for p in paths or []:
            try:
                Path(p).unlink(missing_ok=True)
            except OSError:
                pass
        return None

    def _note(self, n, evs, st=None, rate=None):
        with self.status_lock:
            s = self.status if st is None else st
            s["generated"] = n
            if s.get("first_token") is None:
                s["first_token"] = time.time()
            (self.rate if rate is None else rate).append((time.time(), n))   # the live rate's window (RATE_WINDOW_S)
            for ev in evs:
                if ev.kind == "reasoning":
                    s["phase"] = "thinking"
                elif ev.kind == "content":
                    s["phase"] = "answering"
                elif ev.kind == "tool_start":
                    s["phase"], s["tool"] = f"writing a tool call: {ev.call.name}", ev.call.name
                elif ev.kind == "tool_call":
                    s["phase"] = "tool call complete"
                s["tail"] = ((s.get("tail") or "") + (ev.text or ""))[-600:]
            # Parallel requests keep their own status; publish only the newest live one.
            if st is not None and self.live_reqs and list(self.live_reqs.values())[-1][0] is st:
                self.status.update(st)

    def _progress(self, last_print, every=1.0, st=None):
        """A progress line in the server window every `every` seconds while a request runs."""
        now = time.time()
        if now - last_print < every:
            return last_print
        with self.status_lock:
            s = dict(self.status if st is None else st)
        el = now - s.get("started", now)
        if s.get("first_token") is None:
            pr = getattr(self.engine, "progress", None)   # (position reached, prompt tokens): a reused prefix counts
            done = f"{pr[0]:,} of {pr[1]:,}" if pr and pr[1] else f"{s.get('prompt_tokens', 0):,}"   # as read (#29)
            print(f"[strata] reading the prompt: {done} tokens, {el:.0f} s so far", flush=True)
        else:
            rate = s["generated"] / max(RATE_MIN_SPAN_S, now - s["first_token"])
            # #984: while a thinking budget applies, the thinking line shows it, not the request's max_tokens
            limit = (f"budget {s['thinking_budget']} (max {s.get('max_tokens')})"
                     if s["phase"] == "thinking" and s.get("thinking_budget") else f"max {s.get('max_tokens')}")
            print(f"[strata] {s['phase']}: {s['generated']} of {limit} tokens, {rate:.1f} tok/s, "
                  f"{el:.0f} s", flush=True)
        return now

    @staticmethod
    def _answer_key(content, calls=()) -> str:
        """An assistant turn's answer text and its tool calls (name and arguments), as the reply wrote them or as a
        client sends them back; a tool-call turn often has no text."""
        if isinstance(content, list):
            content = "".join(p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text")
        text = content.strip() if isinstance(content, str) else ""
        norm = []
        for c in calls or ():
            if hasattr(c, "name") and hasattr(c, "arguments"):   # the reply's own ToolCall
                name, args = c.name, c.arguments
            elif isinstance(c, dict):
                f = c.get("function") if isinstance(c.get("function"), dict) else c
                name, args = f.get("name"), f.get("arguments")
            else:
                continue
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except ValueError:
                    pass
            norm.append([name, args])
        return text + ("\n\0" + json.dumps(norm, sort_keys=True, ensure_ascii=False) if norm else "")

    @staticmethod
    def _reasoning_scope(req, principal, tools) -> bytes:
        # #11459: use the authenticated identity, not a client-supplied replacement for it.
        # Only the digest lives beyond this request. Do not log keys, text or hashes.
        identity = [principal, req.get("user"), req.get("safety_identifier"),
                    req.get("conversation_id"), req.get("strata_conversation_id"),
                    req.get("strata_mcp") is True, tools]
        data = json.dumps(identity, sort_keys=True, separators=(",", ":"), default=str).encode()
        return hashlib.blake2b(data, digest_size=16).digest()

    @classmethod
    def _turn_digests(cls, messages, scope: bytes = b"") -> list[bytes]:
        """Bind each answer to the exact prior turns, including system and developer instructions."""
        h, out = hashlib.blake2b(scope, digest_size=16), []
        for m in messages:
            role, content = m.get("role"), m.get("content")
            if role == "assistant":
                content = cls._answer_key(content, m.get("tool_calls"))
            data = json.dumps([role, content], sort_keys=True, ensure_ascii=False, default=str,
                              separators=(",", ":")).encode("utf-8", "surrogatepass")
            h.update(len(data).to_bytes(8, "little") + data)
            out.append(h.digest())
        return out

    @staticmethod
    def _turn_key(before: bytes, answer: str) -> bytes:
        return hashlib.blake2b(before + answer.encode("utf-8", "surrogatepass"), digest_size=16).digest()

    TURN_REASONING_MAX = 16384      # turns whose thinking is kept by digest (about 2 KB each)

    def _remember_reasoning(self, ids, thinking, content, calls, reasoning, thread=None):
        """Never choose between different hidden replies with the same visible identity."""
        if not isinstance(thread, bytes):
            return
        key = self._answer_key(content, calls)
        if not key:
            return
        turn = self._turn_key(thread, key)
        lock = getattr(self, "reasoning_lock", None)
        def _store():
            cache = self.turn_reasoning
            if turn in cache and cache[turn] != reasoning:
                cache[turn] = None
            else:
                cache[turn] = reasoning
            cache.move_to_end(turn)
            while len(cache) > self.TURN_REASONING_MAX:
                cache.popitem(last=False)
        if lock is not None:
            with lock:
                _store()
        else:
            _store()

    def _restore_reasoning(self, messages, scope: bytes = b"", *, preserve: bool = True):
        """Missing, evicted and ambiguous prefixes stay empty. No global text fallback.
        When preserve is False (#11656: preserve_thinking=false), closed historical assistant turns before the
        last user turn are left alone."""
        digests = self._turn_digests(messages, scope)
        last_user = -1
        if not preserve:
            for idx in range(len(messages) - 1, -1, -1):
                if messages[idx].get("role") == "user":
                    last_user = idx
                    break
        lock = getattr(self, "reasoning_lock", None)
        for i, m in enumerate(messages):
            if not i or m.get("role") != "assistant" or (m.get("reasoning_content") or "").strip():
                continue
            if not preserve and i < last_user:
                continue
            key = self._answer_key(m.get("content"), m.get("tool_calls"))
            if not key:
                continue
            turn = self._turn_key(digests[i - 1], key)
            if lock is not None:
                with lock:
                    r = self.turn_reasoning.get(turn)
                    if r is not None:
                        self.turn_reasoning.move_to_end(turn)
            else:
                r = self.turn_reasoning.get(turn)
                if r is not None:
                    self.turn_reasoning.move_to_end(turn)
            if r:
                m["reasoning_content"] = r
        return digests[-1] if digests else None

    def _run_opencc(self, ids, thinking, tools, max_new, sampling, cancel, force=None,
                    declared_only=False, deferred=False, parse_tools=True, *, raw=False) -> Iterator[tuple[str, object]]:
        """Stream _run() through OpenCCStreamFilter when self.opencc is configured (skipped for raw /v1/completions).
        Flushes buffered text before switching between reasoning and content, before any non-text event (tool calls,
        done, ping), and at stream end so nothing is dropped, reordered, or leaked across event kinds."""
        if self.opencc is None or raw:
            yield from self._run(ids, thinking, tools, max_new, sampling, cancel, force, declared_only, deferred,
                                 parse_tools, **({"raw": True} if raw else {}))
            return
        filt = OpenCCStreamFilter(self.opencc)
        last_kind = None
        for kind, payload in self._run(ids, thinking, tools, max_new, sampling, cancel, force, declared_only, deferred,
                                       parse_tools):
            if kind == "event" and payload.kind in ("reasoning", "content") and payload.text:
                if last_kind is not None and payload.kind != last_kind:
                    tail = filt.flush()
                    if tail:
                        yield "event", Event(last_kind, tail)
                last_kind = payload.kind
                out = filt.feed(payload.text)
                if out:
                    yield "event", Event(payload.kind, out)
                continue
            tail = filt.flush()
            if tail:
                yield "event", Event(last_kind or "content", tail)
            yield kind, payload
        tail = filt.flush()
        if tail:
            yield "event", Event(last_kind or "content", tail)

    def run(self, ids, thinking, tools, max_new, sampling, cancel, force=None,
            declared_only=False, deferred=False, parse_tools=True, *, raw=False) -> Iterator[tuple[str, object]]:
        """The request's events (see _run); with "prevent_sleep" in the config, the PC stays awake while it runs or waits."""
        ka = self.keep_awake
        if ka is not None:
            ka.acquire()
        gate = self.key_limits
        counted = False
        try:
            if gate is not None:
                # #5004 (the config's "api_keys"): hold this request within the limits of the key it arrived with
                # before the engine queue.  The wait is the queue's own kind of wait: queue_timeout bounds it (the
                # same 429 when it expires) and a client that hangs up ends it (ClientGone, like a prepared request
                # whose client left).  The cancel Event carries the key's identity, stamped when it was watched.
                gate.acquire(getattr(cancel, "_strata_key", None), cancel=cancel,
                             deadline=None if self.queue_timeout_s is None else time.monotonic() + self.queue_timeout_s)
                counted = True
            reasoning, content, calls = [], [], []
            for item in self._run_opencc(ids, thinking, tools, max_new, sampling, cancel, force, declared_only, deferred,
                                         parse_tools, **({"raw": True} if raw else {})):
                if item[0] == "event" and item[1].kind in ("reasoning", "content"):
                    (reasoning if item[1].kind == "reasoning" else content).append(item[1].text or "")
                elif item[0] == "event" and item[1].kind == "tool_call" and item[1].call is not None:
                    calls.append(item[1].call)
                elif item[0] == "done" and not raw:
                    self._remember_reasoning(ids, thinking, "".join(content), calls, "".join(reasoning).strip(),
                                             thread=getattr(cancel, "_strata_thread", None))
                yield item
        finally:
            if counted:
                gate.release(getattr(cancel, "_strata_key", None))
            if ka is not None:
                ka.release()

    def invalidate_mongrelkv_immutable_cache(self) -> int:
        return self.mongrelkv_route_cache.invalidate_immutable_page_cache()

    def validate_mongrelkv_request(self, req: dict, *, endpoint: str | None = None) -> dict | None:
        """Fail-closed validation for MongrelKV request options (zero overhead when absent)."""
        if not isinstance(req, dict):
            return None
        return mongrelkv_srv.validate_and_prepare_request(
            req,
            policy=self.mongrelkv_policy,
            store=self.mongrelkv_store,
            route_cache=self.mongrelkv_route_cache,
            model_arch=self.model_arch,
            family=getattr(self, "family", None),
            is_mock=isinstance(self.engine, MockEngine),
            endpoint=endpoint,
            batch_mode=bool(getattr(self.engine, "batch", 0)),
        )

    def validate_loop_request(self, req: dict) -> None:
        """Check per-request ``loop_passes`` against the loaded engine's ``INFO loop_passes`` before sending a request."""
        if not isinstance(req, dict):
            return
        lp = req.get("loop_passes")
        if lp is None:
            return
        info = getattr(self.engine, "info", None) or {}
        loaded = int(info.get("loop_passes") or 0)
        if loaded >= 2:
            if lp not in (1, loaded):
                raise ValueError(
                    f"loop_passes: expected 1 (stock single-pass) or {loaded} (loaded --loop-passes), got {lp}")
        elif not isinstance(self.engine, MockEngine) or "loop_passes" in info:
            if lp != 1:
                raise ValueError(
                    f"loop_passes: engine was started without --loop-adapter (only 1 is valid, got {lp})")

    def _run(self, ids, thinking, tools, max_new, sampling, cancel, force=None,
             declared_only=False, deferred=False, parse_tools=True, *, raw=False) -> Iterator[tuple[str, object]]:
        """Yields ("event", Event) as text arrives, then ("done", {"finish": .., "completion_tokens": ..}).
        `force` (forced_call): the opening of the call the reply must make - see prepare()."""
        raw_budget = (self.reasoning_budget(sampling) if raw and thinking and any(
            (sampling or {}).get(k) is not None for k in
            ("reasoning_budget_tokens", "thinking_token_budget", "thinking_budget", "thinking_budget_tokens")) else None)
        req_is_mongrelkv = bool(isinstance(sampling, dict) and sampling.get("_mongrel_kv"))
        req_explicit_loop_passes = isinstance(sampling, dict) and sampling.get("loop_passes") is not None
        # the model card's sampling for this thinking state, then the config's block, then the Chat settings shared with
        # apps; the request's own fields win over all of them
        # #3354: when MTP drafting is active (has_mtp) and the request does not explicitly ask for sampling, a family whose engine drafts only
        # greedy requests (Qwen3.6, http_api.GREEDY_FOR_DRAFTS) stays greedy, so the MTP drafts are not silently disabled by the model card.
        # Every other family keeps the card (#7070: Flash-Next / Gyro drafts sampled requests fine).
        mtp_greedy = mtp_greedy_default(self.model_arch, self.has_mtp, sampling, self.shared, self.sampling_defaults)
        if mtp_greedy and not getattr(self, "_mtp_greedy_said", False):
            self._mtp_greedy_said = True
            print("[strata] a request that names no sampling runs greedy on this model so its MTP drafts can run; send temperature / top_p / top_k "
                  "with the request, or a \"sampling\" block in the run config, for the model card's sampling", flush=True)
        card = {} if mtp_greedy else model_card_sampling(
            self.model_arch, thinking,
            greedy=asks_greedy(sampling, self.shared, self.sampling_defaults),
        )
        defaults = {**card, **self.sampling_defaults, **self.shared}
        if defaults:                   # the request's own fields win (explicit 0 stays greedy)
            req_values = {k: v for k, v in (sampling or {}).items() if v is not None}
            sampling = {**defaults, **req_values}
        if self.loop_direct_t1 and not thinking and not req_explicit_loop_passes:
            loaded_passes = int(((getattr(self.engine, "info", None) or {}).get("loop_passes")) or 0)
            if loaded_passes >= 2:
                sampling = {**(sampling or {}), "loop_passes": 1}
        if not raw and not parse_tools and self._supports_logit_bias() and (ban_ids := self.tool_call_ban_ids()):
            # #8649 / #7546: tool_choice "none" (and post-max_rounds final answer) keeps its tools in the prompt and
            # bans the dialect's call opener instead of hiding them (the engine's own way to forbid a token); merged
            # over the caller's biases on a shallow copy so the request dict is never mutated.
            n_vocab = len(getattr(self.tok, "tokens", ())) or None
            bias = bias_api.normalize((sampling or {}).get("logit_bias"), n_vocab)
            merged = {**bias, **{tid: -100.0 for tid in ban_ids}}
            if n_vocab is None or sum(b == -100.0 for b in merged.values()) < n_vocab:   # the ban must not eat the whole vocabulary
                sampling = {**(sampling or {}), "logit_bias": merged}
        # #123: read after the merge, so a budget shared through POST /settings is seen like the other keys
        # #6734: Inkling-2-Mini writes hidden thinking whatever the request asks for (even with its effort at "none"), so its budget
        # (the request's or the answer room's) applies to every request: the parser reports the hidden block (`reasoning_now`)
        think_budget = thinking or self.inkling
        budget = raw_budget if raw else (self.reasoning_budget(sampling, announce=True) if think_budget else None)
        room_cap = INKLING_ROOM_MIN_CAP if self.inkling else ANSWER_ROOM_MIN_CAP     # Inkling: whatever max_tokens, the answer keeps its share
        if not raw and think_budget and not budget and self.answer_room and max_new and max_new >= room_cap:
            # 0.1.45: max_tokens counts the thinking too.  A client that caps the reply at 8192 (the desktop agent's
            # harness sends max_completion_tokens: 8192 on every request) and a task the model thinks long about got
            # the cut-off in the middle of the thinking and NO answer.  So thinking is closed early enough to leave
            # the answer its quarter of the cap (the budget's wrap-up: a short closing sentence, </think>, the answer).
            # A request with a budget of its own, or max_tokens below ANSWER_ROOM_MIN_CAP, is left as it was.
            budget = max_new - min(max(ANSWER_RESERVE_MIN, max_new // 4), max_new // 2)
            if max_new <= 32768 and thinking:
                print(f"[strata] thinking limited to {budget} of max_tokens {max_new} so the answer has room "
                      "(\"answer_room\": false in the config turns this off)", flush=True)
        if budget and max_new and max_new > 0:
            # #984: a budget at or near max_tokens never fires before the reply is cut off while still thinking, so
            # it has no answer.  Close the thinking early enough to leave room for one.
            reserve = min(max(ANSWER_RESERVE_MIN, max_new // 4), max_new // 2)
            if budget > max_new - reserve:
                if not self.inkling:                  # (Inkling: the default budget meets a small max_tokens all the time; the room is the rule)
                    print(f"[strata] thinking capped at {max_new - reserve} of max_tokens {max_new} to leave room for "
                          f"the answer (budget {budget})", flush=True)
                budget = max(1, max_new - reserve)
        landing = soft_landing_plan(budget, max_new) if (not raw and thinking and self.reasoning_soft_landing) else None
        noted = False                                   # the landing note was written
        if raw:
            parser = RawCompletionParser(thinking, think_end=self.think_end)
        elif not parse_tools:            # #8649 / #7546 tool_choice "none": no call is read at all - no tools given to the parser
            parser = self.parser_cls(thinking=thinking, tools=None, stream_tools=True, recover=False,
                                     declared_only=True, deferred=False, parse_tools=False)
        else:
            parser = self.parser_cls(thinking=thinking, tools=with_history_tools(tools, sampling), stream_tools=True,
                                     recover=self.tool_call_recovery, declared_only=declared_only,
                                     deferred=deferred or self.undeclared_tool_calls == "call")   # #4622: opt-in, as for a deferred tool
        if self.nemochonk and not raw and nemochonk_dialect.THINK_FIRST and list(ids[-1:]) == self.tok.encode(nemochonk_dialect.THINK, parse_special=True):
            parser.open_thinking()
        if self.opencc is not None and not raw:
            parser.display_filter = ToolArgDisplayFilter(self.opencc)
        inkling_special_ids = None
        if self.inkling and hasattr(parser, "feed_token"):
            types = getattr(self.tok, "token_types", None)
            toks = getattr(self.tok, "tokens", None)
            if types and toks:
                inkling_special_ids = {
                    i for i, ty in enumerate(types)
                    if ty == 3 and i < len(toks) and toks[i] in inkling_dialect.ALL_CHANNEL_TAGS
                }
        muse_special_ids = None
        if self.muse and hasattr(parser, "feed_token"):
            types = getattr(self.tok, "token_types", None)
            toks = getattr(self.tok, "tokens", None)
            if types and toks:
                muse_special_ids = {
                    i for i, ty in enumerate(types)
                    if ty == 3 and i < len(toks) and toks[i] in muse_dialect.ALL_CHANNEL_TAGS
                }
        think_end_special_id = None
        if self.family == "qwen4" and hasattr(parser, "feed_token") and getattr(self, "think_end", None):
            try:
                te_special = self.tok.encode(self.think_end, parse_special=True)
                te_plain = self.tok.encode(self.think_end, parse_special=False)
                if len(te_special) == 1 and te_special != te_plain:
                    think_end_special_id = te_special[0]
                    if hasattr(parser, "strict_think_end"):
                        parser.strict_think_end = True
            except Exception:                           # noqa: BLE001
                think_end_special_id = None

        def _feed_token(tid: int, piece: str):
            """Feed decoded token piece, splitting off any flushed broken-UTF-8 prefix before a real special control token."""
            if inkling_special_ids is not None:
                is_sp = tid in inkling_special_ids
                if is_sp:
                    tok_text = self.tok.tokens[tid]
                    if piece != tok_text and piece.endswith(tok_text):
                        return (parser.feed_token(piece[:-len(tok_text)], is_special=False)
                                + parser.feed_token(tok_text, is_special=True))
                return parser.feed_token(piece, is_special=is_sp)
            if muse_special_ids is not None:
                is_sp = tid in muse_special_ids
                if is_sp:
                    tok_text = self.tok.tokens[tid]
                    if piece != tok_text and piece.endswith(tok_text):
                        return (parser.feed_token(piece[:-len(tok_text)], is_special=False)
                                + parser.feed_token(tok_text, is_special=True))
                return parser.feed_token(piece, is_special=is_sp)
            if think_end_special_id is not None:
                is_sp = (tid == think_end_special_id)
                if is_sp and isinstance(self.think_end, str) and piece != self.think_end and piece.endswith(self.think_end):
                    return (parser.feed_token(piece[:-len(self.think_end)], is_special=False)
                            + parser.feed_token(self.think_end, is_special=True))
                return parser.feed_token(piece, is_special=is_sp)
            return parser.feed(piece)
        detok, n, finish = Detokenizer(self.tok), 0, "length"
        run_tok, run_len, repeated = None, 0, False     # #606: the current run of one repeated token
        thinking_n = 0                                  # tokens written while thinking (Responses' reasoning_tokens)
        stop_list = stop_strings(sampling)
        stops = StopMatcher(stop_list) if stop_list else None

        # the names the parser takes as declared: the request's tools and those its history called (#4663);
        # under tool_choice "none" nothing is declared and the markup hold (which retries on tool markup) is off (#8649)
        declared = [] if not parse_tools else [t.get("name") for t in with_history_tools(tools, sampling) or []
                                               if isinstance(t, dict) and isinstance(t.get("name"), str)]
        # (a): armed for a request with tools, across OutputParser, JsonOutputParser, Hy4OutputParser, InklingOutputParser, and NemoChonk (#11587)
        hold = ToolMarkupHold(bool(self.tool_markup_retry and declared and self.family in (None, "qwen4", "nemochonk")
                                   and issubclass(self.parser_cls, OutputParser)))
        parser_done, markup_retried, budget_wrapped = False, None, False

        def cut(evs):
            """The events with the answer's text cut at a stop string (OpenAI stop, Anthropic stop_sequences), then
            through the tool-markup hold (a).  A finished call's written values are kept for its return in the
            history (frontend.WrittenCalls)."""
            for ev in evs:
                if ev.kind == "tool_call" and ev.call is not None:
                    WRITTEN_CALLS.remember(ev.call)
            return hold.push(_cut(evs))

        def _cut(evs):
            if stops is None:
                return evs
            out = []
            for ev in evs:
                if stops.hit is not None:
                    break                               # nothing after the stop string is sent
                if ev.kind == "content":
                    text = stops.push(ev.text or "")
                    if text:
                        out.append(Event("content", text))
                    continue
                held = stops.flush()                    # a stop string does not run across a tool call or thinking
                if held:
                    out.append(Event("content", held))
                out.append(ev)
            return out
        forced_text = force                             # (a): the retry opens a forced call again (tool_choice)
        opening = []                                    # without thinking the prompt ends with the forced opening:
        forced = force                                  # a forced call keeps the mask unarmed even once the
        if force and not thinking:                      # opening has been fed (see _with_constraint)
            opening, force = parser.feed(force), None
        tail = ""                                       # the last characters written (the newlines before a call)
        ltail = ""                                      # the last characters written (reasoning_soft_landing)
        answered, close_retried = False, False          # #1053: content or a call came out; the thinking was closed
        nf_retried = False                              # #879: the request was sent again after non-finite logits
        timings, before = None, None                    # this request's timings; the engine's `last` before it
        recovery_count, reasoning_text, repeat_coverage = 0, "", 0.0
        looped, next_loop_check = False, LOOP_CHECK_EVERY       # #728: reasoning that repeats whole passages
        loop_wrap = False       # a loop closed like the budget (no effort sentence to swap)
        raw_ids = []                                    # every generated id (STRATA_DEBUG: dump raw model text)
        admission_rejected = False                      # #3040: the engine's batch slots refused it before it read anything
        emb, self.embeddings.path = getattr(self.embeddings, "path", None), None   # this run's to delete now
        img_keys, self.embeddings.keys = getattr(self.embeddings, "keys", None), None
        if emb and img_keys:
            sampling = {**(sampling or {}), "strata_img_keys": img_keys}   # #2228: sent beside the embeddings file
        hy4_images = getattr(self.embeddings, "hy4", None)                 # Hy4-Flash: the picture files of this request (kept until drop_embeddings)
        if hy4_images:
            sampling = {**(sampling or {}), "strata_hy4_images": list(hy4_images)}
        inkling_images = getattr(self.embeddings, "inkling", None)         # Inkling-2-Mini: the picture files of this request
        if inkling_images:
            sampling = {**(sampling or {}), "strata_inkling_images": list(inkling_images)}
        # Only a DONE line replaces engine.last, so a request that died, errored or was disconnected must not have
        # the PREVIOUS request's decode figures recorded as its own: each pass keeps its own DONE (a segment) if
        # one arrived.  A reasoning-budget continuation is another native generation, not another API request,
        # so the generated reasoning must not become this request's cached input (#615).
        segments = []
        image_prompt_tokens = 0                         # Inkling pictures: the prompt the engine read, with the pictures' tokens
        timed_out = False
        trace = getattr(self.request_trace, "record", None)
        caller = getattr(self.request_trace, "caller", None)
        waiting = time.perf_counter()
        first_engine_token_s = None  # this request, from entering the engine queue; includes queue/prefill
        # #465: with "parallel" (the engine's batch slots) requests run at once: each keeps its own status and rate
        # window (self.status says busy while any runs); one at a time they are self.status / self.rate, as before
        par = bool(getattr(self.engine, "batch", 0))
        st = {} if par else self.status
        rate = collections.deque(maxlen=32) if par else self.rate
        request_id = uuid.uuid4().hex[:12]
        setattr(cancel, "_strata_request_id", request_id)
        deadline = time.monotonic() + self.queue_timeout_s if self.queue_timeout_s is not None else None
        if deadline is not None:
            setattr(cancel, "_strata_queue_deadline", deadline)
        def queue_started():
            with self.status_lock:
                row = self.terminal_requests.get(request_id)
                if row is not None and row["state"] != "reading":
                    row["state"] = "reading"
                    self._terminal_event_locked(request_id, "reading")
        setattr(cancel, "_strata_queue_started", queue_started)
        def replica_selected(index: int) -> None:
            with self.status_lock:
                row = self.terminal_requests.get(request_id)
                if row is not None:
                    row["replica"] = index
                st["replica"] = index           # /metrics: the replica this request runs on (live and in its history record)
        setattr(cancel, "_strata_replica_selected", replica_selected)
        with self.status_lock:
            self.status["queued"] += 1
            queued_at = time.time()
            self.terminal_requests[request_id] = {"id": request_id, "state": "queued",
                                                    "queued_at": queued_at, "admitted_at": None,
                                                    "prompt_tokens": len(ids)}
            self.queued_reqs[request_id] = {"id": request_id, "queued_at": queued_at,
                                            "prompt_tokens": len(ids), "caller": caller}
            self._terminal_event_locked(request_id, "queued")
        queued_counted = True
        try:
            # --batch: the engine runs several requests at once (StrataEngine.generate_batched orders them)
            turn = contextlib.ExitStack()
            if not par:
                # #1619: a request waiting for the single turn sends a keep-alive every QUEUE_BEAT_S, so a client with
                # a stream idle timeout does not abort a healthy queued request (and its retry read the prompt again);
                # a client that left while queued gives its place up instead of taking the turn only to cancel there
                got = False
                while not got:
                    if cancel.is_set():
                        raise QueueCancelled("the client disconnected while waiting for the engine")
                    left = deadline - time.monotonic() if deadline is not None else QUEUE_BEAT_S
                    if left <= 0:
                        raise QueueWaitExpired("the inference queue wait deadline expired; retry later")
                    got = self.fifo.acquire(timeout=min(QUEUE_BEAT_S, left), since=waiting)     # keeps its place between two beats
                    if got:
                        if cancel.is_set():
                            self.fifo.release()
                            raise QueueCancelled("the client disconnected while waiting for the engine")
                        if deadline is not None and time.monotonic() >= deadline:
                            self.fifo.release()
                            raise QueueWaitExpired("the inference queue wait deadline expired; retry later")
                        turn.callback(self.fifo.release)
                    else:
                        yield "ping", "queued"
            with turn:
                try:
                    with self.status_lock:
                        if trace is not None:
                            trace["queue_s"] += round(time.perf_counter() - waiting, 3)
                            trace["state"] = "generating"
                        if not par:
                            self.status["queued"] -= 1
                            queued_counted = False
                            self.queued_reqs.pop(request_id, None)
                            self.terminal_requests[request_id].update(state="admitted", admitted_at=time.time())
                            self._terminal_event_locked(request_id, "admitted")
                            waited_s = time.perf_counter() - waiting
                            if waited_s >= 2.0:                  # #10201: a request that stood behind others says so (a clock and its id)
                                print(f"[strata] request {request_id}: {len(ids):,} prompt tokens, waited {waited_s:.0f} s for the engine "
                                      f"({self.status['queued']} still waiting) [{time.strftime('%Y-%m-%d %H:%M:%S')}]", flush=True)
                    # issue #27: it died in an earlier request (or was unloaded) - start it again instead of failing
                    # (parallel requests do not hold the fifo: one of them starts it, the others wait for that).
                    # #1603: a parallel request stays counted as queued until it is registered as running below -
                    # waiting here for the fifo (an image encode, a /v1/vram resize) left it neither - and one on a
                    # loaded engine has nothing to start, so it does not wait for the fifo at all
                    if not par:
                        self._last_request_mongrelkv = req_is_mongrelkv
                        self.ensure_loaded()
                    elif not (self.loaded() and not self._vision_down()):
                        with self._inference_fifo(deadline, cancel):
                            self.ensure_loaded()
                    with self.status_lock:
                        if par:
                            self.status["queued"] -= 1
                            queued_counted = False
                            self.queued_reqs.pop(request_id, None)
                            self.terminal_requests[request_id].update(state="waiting", admitted_at=time.time())
                            self._terminal_event_locked(request_id, "admitted")
                        st.update(busy=True, phase="reading the prompt", prompt_tokens=len(ids),
                                  generated=0, started=time.time(), first_token=None, tool=None, tail="",
                                  max_tokens=max_new, reasoning_recoveries=0, thinking_budget=budget, caller=caller)
                        if par:
                            self.live_reqs[id(st)] = (st, rate)
                            self.status.update(st)
                        self.last_request_at = time.time()
                        rate.clear()                    # the previous request's samples must not leak into this one
                    before = getattr(self.engine, "last", None)
                    last_print = time.time()
                    prompt, thought, wraps = ids, 0, 0  # thought: the reasoning tokens so far (the budget's count); wraps: the wrap-ups done
                    # the engine stops at the budget itself (HOLD_KEY), when it can and </think> is one token: a --batch engine
                    # only when its slots say they hold too (READY holdb)
                    hold_end = None
                    if (budget and getattr(self.engine, "can_hold", False) is True
                            and (not getattr(self.engine, "batch", 0) or getattr(self.engine, "can_hold_batch", False) is True)
                            and getattr(self.engine, "split_engine", False) is not True
                            and getattr(self.engine, "hy4_engine", False) is not True):   # (the split & Hy4 parsers refuse hold=)
                        te = self.tok.encode(self.think_end, parse_special=True)
                        hold_end = te[0] if len(te) == 1 else None
                    ban_ids = self._think_ban_ids()
                    think_eos_retries = 0           # #5839/#9245: reactive 1-token banned steps used in this request
                    ban_next_one = False            # next pass runs 1 token with stop_ids banned, then resumes unbiased
                    for ev in opening:
                        yield "event", ev
                    sampling = self._with_constraint(sampling, tools, thinking, force=forced)   # serve/constrain.py (or unchanged)
                    pass_n = 0      # (the passes of this request sent so far)
                    draft_downgraded = False
                    hy4_clamp_retried = False
                    if hasattr(self, "record_warmup_prompt"):
                        self.record_warmup_prompt(ids)
                    while True:
                        segment_before = getattr(self.engine, "last", None)
                        segments_before = len(segments)     # (#879: a pass sent again leaves no segment)
                        was_banned_step = ban_next_one
                        ban_next_one = False
                        held = hold_end is not None and budget is not None and not was_banned_step
                        if held:   # the reasoning tokens left before the budget (at least one: a cut not yet clean)
                            pass_sampling = {k: v for k, v in (sampling or {}).items() if k != HOLD_KEY}   # (a copy: the hold is this pass's own)
                            pass_sampling[HOLD_KEY] = (max(1, int(budget) + (landing[1] if landing else 0) - thought),
                                                       int(hold_end))   # (soft landing: the grace's end)
                        elif sampling and HOLD_KEY in sampling:   # (never a client's: strip it from a copy)
                            pass_sampling = {k: v for k, v in sampling.items() if k != HOLD_KEY}
                        else:
                            pass_sampling = sampling   # no hold: the engine gets the caller's own sampler object, as before P2
                        if (pass_n or os.environ.get("STRATA_INKLING_PROMPT_CKPT") == "0") and self.inkling and str((getattr(self.engine, "info", None) or {}).get("ckpt_key")) == "1":
                            # a later pass of this request (the thinking budget's wrap-up, a reply written again): the engine
                            # keeps the checkpoint the first pass saved at the end of the prompt the client sends back next
                            # (STRATA_INKLING_PROMPT_CKPT=0: no pass saves one: for an exactness A/B against an engine that has none)
                            pass_sampling = {**(pass_sampling or {}), KEEP_CKPT_KEY: True}
                        if was_banned_step:
                            merged_bias = bias_api.normalize((pass_sampling or {}).get("logit_bias"))
                            for tid in ban_ids:
                                merged_bias[tid] = -100.0
                            pass_sampling = {**(pass_sampling or {}), "logit_bias": merged_bias}
                        if draft_downgraded:
                            pass_sampling = {**(pass_sampling or {}), "spec": 0}
                        pass_n += 1
                        pass_max = 1 if was_banned_step else (max_new - n)
                        if emb and self.inkling:
                            self.engine.picture_allow_s = float(getattr(self.embeddings, "inkling_allow", 0.0) or 0.0)   # #7043 (read once by generate)
                        gen = self.engine.generate(prompt, pass_max, pass_sampling, cancel, embeddings=emb) if emb \
                            else self.engine.generate(prompt, pass_max, pass_sampling, cancel)
                        recover_prompt = None
                        seg, wrap, leaving = [], False, False   # this pass's tokens; the budget is reached; closed
                        note = False                    # the landing note is due (reasoning_soft_landing)
                        nonfinite = False               # #879: the engine ended this pass on non-finite logits
                        draft_retry = False             # A15: first draft failed (non-GPU-fatal): retry this chat without drafts
                        hy4_clamp_retry = False         # Hy4 canonicalize expansion exceeded reserved positions before first token
                        think_stall_resume = False      # #11578: Qwen4+MTP thinking stream stall guard -> downgrade to spec=0 and continue
                        think_quiet_since = None
                        opens = False                   # the thinking is over: write the forced call's opening
                        try:
                            # A value the frontend holds back (a tool call's array or object argument is sent
                            # whole, once complete) can keep the stream silent for minutes while tokens are
                            # generated; a client's idle timeout then ends the request.  Send the same keep-alive
                            # the engine's heartbeat sends when nothing has gone out for KEEPALIVE_S.
                            last_out = time.perf_counter()
                            for t in gen:
                                if t is None:               # heartbeat while the engine is quiet
                                    last_print = self._progress(last_print, st=st)
                                    last_out = time.perf_counter()
                                    if (THINK_STALL_S > 0 and self.family == "qwen4" and self.has_mtp and not draft_downgraded
                                            and not cancel.is_set() and thinking_n >= 256
                                            and (parser.state in ("reasoning", "rcall") or getattr(parser, "reasoning_now", False))):
                                        now_m = time.monotonic()
                                        if think_quiet_since is None:
                                            think_quiet_since = now_m
                                        elif now_m - think_quiet_since >= THINK_STALL_S:
                                            draft_downgraded = True
                                            think_stall_resume = True
                                            print(f"[strata] #11578: Qwen4+MTP thinking stream stalled for {now_m - think_quiet_since:.0f} s "
                                                  f"at {thinking_n} thinking tokens; downgrading this turn to non-draft (spec=0) and continuing",
                                                  flush=True)
                                            break
                                    yield "ping", None
                                    continue
                                think_quiet_since = None
                                n += 1
                                if first_engine_token_s is None:
                                    first_engine_token_s = round(time.perf_counter() - waiting, 3)
                                    with self.status_lock:
                                        row = self.terminal_requests.get(request_id)
                                        if row is not None:
                                            row["first_engine_token_s"] = first_engine_token_s
                                            self._terminal_event_locked(request_id, "first_token")
                                if trace is not None and trace["first_token_s"] is None:
                                    with self.status_lock:
                                        trace["first_token_s"] = round(time.perf_counter() - trace["_clock"], 3)
                                if t in self.stop_ids:
                                    if force and parser.state == "reasoning" and parser.buf == THINK_END:
                                        opens = True    # #537: the held </think> was the end: the call opens there
                                        break
                                    finish = "stop"
                                    raw_ids.append(t)
                                    break
                                raw_ids.append(t)
                                seg.append(t)
                                thinking_n += (parser.state in ("reasoning", "rcall") or getattr(parser, "reasoning_now", False))
                                run_len = run_len + 1 if t == run_tok else 1
                                run_tok = t
                                if self.repeat_stop_tokens and run_len >= self.repeat_stop_tokens:
                                    repeated = True     # #606: a degenerate output, not an answer: end it here
                                    break
                                piece = detok.push(t)
                                tail = (tail + piece)[-2:]
                                ltail = (ltail + piece)[-16:]
                                evs = cut(_feed_token(t, piece))
                                self._note(n, evs, st, rate)
                                last_print = self._progress(last_print, st=st)
                                for ev in evs:
                                    if self.reasoning_loop_recovery and ev.kind == "reasoning":
                                        reasoning_text += ev.text or ""
                                    if ev.kind in ("content", "tool_start", "tool_call"):
                                        answered = True
                                    yield "event", ev
                                if evs:
                                    last_out = time.perf_counter()
                                elif time.perf_counter() - last_out >= KEEPALIVE_S:
                                    last_out = time.perf_counter()
                                    yield "ping", None
                                if stops is not None and stops.hit is not None:
                                    finish = "stop"         # gen.close() below STOPs the engine, as for a stop token
                                    break
                                if budget and (parser.state == "reasoning" or getattr(parser, "reasoning_now", False)):
                                    thought += 1
                                    # at a clean point: no tag held back, no character split across tokens
                                    if parser.clean and not detok.pending():
                                        if landing is None:
                                            if thought >= budget:
                                                wrap = True
                                                budget_wrapped = True
                                                break
                                        else:
                                            # soft landing: at the end of a sentence, or once the grace is spent
                                            ended = landing_sentence_end(ltail)
                                            if thought >= budget and (ended or thought >= budget + landing[1]):
                                                wrap = True
                                                budget_wrapped = True
                                                break
                                            if not noted and thought >= landing[0] and ended:
                                                note = True
                                                break
                                if (not raw and self.reasoning_loop_recovery and not recovery_count
                                        and (parser.state == "reasoning" or getattr(parser, "reasoning_now", False))
                                        and n >= next_loop_check and parser.clean and not parser.pending
                                        and not detok.pending()):
                                    next_loop_check = n + LOOP_CHECK_EVERY
                                    repeat_coverage = reasoning_repeat_coverage(reasoning_text)
                                    chain_loop = reasoning_word_chain(reasoning_text)
                                    if repeat_coverage >= LOOP_COVERAGE or chain_loop:
                                        loop_rule = "repeat" if repeat_coverage >= LOOP_COVERAGE else "word-chain"
                                        if self.reasoning_loop_recovery == "stop":
                                            print(f"[strata] repeated reasoning detected at {n} tokens "
                                                  f"(rule={loop_rule}, coverage={repeat_coverage:.3f}); stopping reply "
                                                  "(reasoning_loop_recovery)", flush=True)
                                            looped = True        # #728 / #10001: end the reply here, as for a repeated token
                                            break
                                        if not emb:              # "recover": not for a request with pictures
                                            recover_prompt = focused_recovery_prompt(self.tok, ids, raw_ids)
                                            if recover_prompt is not None:
                                                break
                                        if parser.clean:
                                            # #8669, #2906: no xhigh sentence to swap (a low, medium or high request,
                                            # or one with pictures): close the thinking the way the budget does and let
                                            # the model answer, instead of thinking on in the loop to
                                            # reasoning_budget_tokens or the end of the context.
                                            print(f"[strata] repeated reasoning detected at {n} tokens "
                                                  f"(rule={loop_rule}, coverage={repeat_coverage:.3f}); closing thinking "
                                                  "(reasoning_loop_recovery)", flush=True)
                                            recovery_count += 1
                                            loop_wrap = True
                                            wrap = True
                                            break
                                if force:
                                    # Muse's parser may rescue a bogus partial call from its reasoning channel; only a
                                    # complete tool_call means the model really wrote its own call and the force is done.
                                    if any((ev.kind == "tool_call" and getattr(getattr(ev, "call", None), "name", None) in declared)
                                           or (ev.kind == "tool_start" and not self.muse) for ev in evs):
                                        force = None
                                    elif ((getattr(parser, "force_open", parser.clean) if self.muse else parser.clean)
                                          and (parser.state == "content" or self.muse)
                                          and not detok.pending()
                                          and (self.muse or not getattr(parser, "reasoning_now", False))):  # NemoChonk: its thinking is a dialect channel, not parser state: the forced call waits for its [/THINK]
                                        opens = True
                                        break
                        except EngineNonFinite:
                            nonfinite = True
                        except EngineDied as e:
                            finish = "error"
                            self._say_died(e)
                            raise
                        except QueueWaitExpired:
                            finish = "error"
                            timed_out = True
                            raise
                        except DraftDowngradeError as e:
                            if not draft_downgraded and n == 0 and not cancel.is_set():
                                draft_downgraded = True
                                draft_retry = True
                                del segments[segments_before:]
                                print(f"[strata] A15: first draft step failed ({e}); downgrading this chat to non-draft", flush=True)
                            else:
                                finish = "error"
                                raise EngineDied(f"draft step failed: {e}") from e
                        except ValueError as e:             # the engine's ERR line (it may have ended after it)
                            msg = str(e)
                            m_need = re.search(r"need\s+(\d+)\s+of\s+(\d+)\s+context positions", msg)
                            is_hy4_pos_err = (
                                m_need is not None
                                or re.search(r"exceeds the \d+ reserved positions", msg) is not None
                            )
                            if (self.fit_max_tokens and not hy4_clamp_retried and n == 0 and not cancel.is_set()
                                    and is_hy4_pos_err and pass_max > 1):
                                hy4_clamp_retried = True
                                if m_need:
                                    excess = max(1, int(m_need.group(1)) - int(m_need.group(2)))
                                    new_max = max(1, pass_max - excess - 64)
                                else:
                                    trim = max(64, int(len(prompt) * 0.05), pass_max // 8)
                                    new_max = max(1, pass_max - trim)
                                if new_max < pass_max:
                                    max_new = new_max
                                    hy4_clamp_retry = True
                                    del segments[segments_before:]
                                    print(f"[strata] retrying with max_tokens={new_max} after engine reserved-positions check: {msg}", flush=True)
                                else:
                                    finish = "error"
                                    print(f"[strata] the engine reported an error: {e}", flush=True)
                                    raise
                            else:
                                finish = "error"
                                print(f"[strata] the engine reported an error: {e}", flush=True)
                                raise
                        except GeneratorExit:               # the client went away: an engine that never acknowledges
                            leaving = True                  # the STOP below is ended, but no error replaces this
                            raise
                        finally:
                            try:
                                gen.close()             # STOP+drain to THIS request's DONE while still holding the
                                #                         fifo, so a stop-token break can't leave the shared engine
                                #                         queue mid-drain for the next request to read as its own DONE
                            except EngineSilent as e:   # #481: the STOP was never acknowledged: the engine is ended
                                if think_stall_resume and not leaving and not cancel.is_set():
                                    self._say_died(e)
                                else:
                                    finish = "error"
                                    self._say_died(e)
                                    if not leaving and not cancel.is_set():
                                        raise
                            segment_done = getattr(self.engine, "last", None)
                            if segment_done is not None and segment_done is not segment_before:
                                segments.append(dict(segment_done, pass_n=pass_n))   # #7430: which pass of this request it is
                        if (finish == "length"
                                and isinstance(segment_done, dict)
                                and segment_done is not segment_before
                                and segment_done.get("finish") == "stop"
                                and not was_banned_step
                                and not cancel.is_set() and not repeated and not looped
                                and not wrap and not opens and not nonfinite):
                            finish = "stop"
                        if think_stall_resume and not cancel.is_set() and n < max_new:
                            if not self.loaded():
                                self.ensure_loaded()
                            prompt = prompt + seg
                            finish = "length"
                            continue
                        if draft_retry and not cancel.is_set():
                            continue
                        if hy4_clamp_retry and not cancel.is_set():
                            continue
                        if nonfinite and not cancel.is_set():
                            # #879: the engine emitted none of the poisoned window's tokens and reads its next prompt
                            # from token 0.  Nothing sent yet: the same request once more, unseen by the client
                            if n == 0 and not nf_retried:
                                nf_retried = True
                                # the retry reads from token 0: its DONE, not this one's, says what was reused
                                del segments[segments_before:]
                                print("[strata] the engine's logits became non-finite before the first token (#879); it "
                                      "dropped its cached state: sending the request again once", flush=True)
                                continue
                            if n == 0:
                                finish = "error"
                                print("[strata] the engine's logits became non-finite again on the retry (#879): the "
                                      "request ends with an error", flush=True)
                                raise EngineNonFinite("the model's output became non-finite (NaN) twice in a row "
                                                      "(#879); the engine has dropped its cached state - send the "
                                                      "request again")
                            print(f"[strata] the engine's logits became non-finite after {n} tokens (#879): the reply "
                                  "ends here as \"length\"; the engine dropped its cached state, so the next request "
                                  "reads its prompt from the start", flush=True)
                            finish = "length"
                            break
                        if recover_prompt is not None and not cancel.is_set() and n < max_new:
                            recovery_count += 1
                            # Only the settings that break the loop are raised (temperature to at least 1.0, and
                            # presence penalty to at least 1.5 outside Qwen4 — #9197: Qwen4 thinking degrades under
                            # presence_penalty=1.5): top_p and top_k are never touched, and the request dict is copied.
                            cur_temp = float((sampling or {}).get("temperature") or 0)
                            cur_pres = float((sampling or {}).get("presence_penalty") or 0)
                            want_temp = max(1.0, cur_temp)
                            want_pres = cur_pres if getattr(self, "family", None) == "qwen4" else max(1.5, cur_pres)
                            if (want_temp, want_pres) != (cur_temp, cur_pres):
                                sampling = {**(sampling or {}), "temperature": want_temp, "presence_penalty": want_pres}
                            prompt = recover_prompt
                            with self.status_lock:
                                st["reasoning_recoveries"] = recovery_count
                            if trace is not None:
                                trace["reasoning_recoveries"] = recovery_count
                                trace["reasoning_repeat_coverage"] = round(repeat_coverage, 3)
                            print(f"[strata] repeated reasoning detected at {n} tokens "
                                  f"(rule={loop_rule}, coverage={repeat_coverage:.3f}); resuming the same output with the low-effort "
                                  "instruction (reasoning_loop_recovery)", flush=True)
                            continue
                        if (not raw and self.inkling and finish == "stop" and not close_retried and not answered and not wrap and not opens
                                and not repeated and not looped and (stops is None or stops.hit is None) and not cancel.is_set()
                                and max_new - n > 8):
                            # #6612 / #6620: the reply ended (its stop token) with no text and no call: the model wrote its hidden thinking and
                            # stopped, or stopped at once.  Never hand the client an empty reply: close the thinking if it is open, open the
                            # model's text turn, and let it answer, once.
                            close_retried = True
                            in_think = getattr(parser, "reasoning_now", False) and parser._dialect.state == "think"
                            extra = self.tok.encode(("<|end_message|>" if in_think else "") + "<|message_model|><|content_text|>", parse_special=True)
                            if max_new - n - len(extra) >= 1:
                                print("[strata] the reply ended with no answer" + (" inside its thinking" if in_think else "")
                                      + ": opening the answer and continuing once", flush=True)
                                for t in extra:
                                    n += 1
                                    raw_ids.append(t)
                                    thinking_n += (parser.state in ("reasoning", "rcall") or getattr(parser, "reasoning_now", False))
                                    evs = cut(_feed_token(t, detok.push(t)))
                                    self._note(n, evs, st, rate)
                                    for ev in evs:
                                        yield "event", ev
                                prompt = prompt + seg + extra
                                finish = "length"
                                continue
                        if (was_banned_step and seg and finish != "stop" and not (wrap or opens) and not cancel.is_set()
                                and not repeated and not looped and (stops is None or stops.hit is None) and n < max_new):
                            # #5839/#9245: the 1-token banned step cleared the EOS position; resume unbiased
                            if parser.state not in ("reasoning", "rcall"):
                                budget = st["thinking_budget"] = None
                            prompt = prompt + seg
                            finish = "length"
                            continue
                        if (not raw and ban_ids and thinking and finish == "stop" and not was_banned_step
                                and think_eos_retries < 16 and not answered and not wrap and not opens
                                and not repeated and not looped and parser.state == "reasoning"
                                and not getattr(parser, "pending", None)
                                and parser.buf != THINK_END         # #537: not after a held </think>, the end
                                and (stops is None or stops.hit is None) and not cancel.is_set() and n < max_new):
                            # #5839/#9245: stop token sampled mid-thinking with no pending tool call; step 1 token
                            # with stop_ids banned so the model writes ordinary text instead of ending the turn
                            think_eos_retries += 1
                            if raw_ids and raw_ids[-1] in self.stop_ids:
                                raw_ids.pop()
                            print(f"[strata] end token inside thinking ({think_eos_retries}/16): stepping one token "
                                  "with stop tokens banned (think_eos_ban)", flush=True)
                            ban_next_one = True
                            prompt = prompt + seg
                            finish = "length"
                            continue
                        if (not raw and self.reasoning_close_retry and thinking and finish == "stop" and not close_retried
                                and not self.inkling and not answered and not wrap and not opens
                                and (parser.state == "reasoning" or getattr(parser, "reasoning_now", False))
                                and parser.buf != THINK_END         # #537: not after a held </think>, the end
                                and (stops is None or stops.hit is None) and not cancel.is_set()
                                and not parser.has_tool_markup_to_finalize):
                            # #1053: the model wrote its reasoning and stopped before </think>: the client would get
                            # an empty answer.  Close the thinking once and let it answer.
                            close_retried = True
                            close_text = (f"\n{parser.wrap_up_short}" if getattr(parser, "wrap_up_short", None)
                                          else REASONING_CLOSE.replace(THINK_END, self.think_end))
                            extra = self.tok.encode(close_text, parse_special=True)
                            if max_new - n - len(extra) >= 1:
                                print("[strata] the reply ended inside its thinking with no answer: closing the "
                                      "thinking once and continuing (reasoning_close_retry)", flush=True)
                                parser._force_think_end = True
                                try:
                                    for t in extra:
                                        n += 1
                                        raw_ids.append(t)
                                        thinking_n += (parser.state in ("reasoning", "rcall") or getattr(parser, "reasoning_now", False))
                                        evs = cut(_feed_token(t, detok.push(t)))
                                        self._note(n, evs, st, rate)
                                        for ev in evs:
                                            yield "event", ev
                                finally:
                                    parser._force_think_end = False
                                prompt = prompt + seg + extra
                                if (sampling or {}).get(constrain.KEY) is not None:
                                    sampling[constrain.KEY].observe(extra)
                                finish = "length"
                                continue
                        if (held and not (wrap or opens) and not cancel.is_set() and finish != "stop" and not repeated
                                and not looped and n < max_new and segments and segments[-1].get("finish") == "hold"
                                and len(segments) > segments_before):
                            # the engine stopped at the hold but the cut is not clean yet (a character split across
                            # tokens, a tag held back) or the reasoning count is short: on from the live session
                            prompt = prompt + seg
                            continue
                        if (hold.armed and not hold.calls and finish == "stop" and not (wrap or opens)
                                and not cancel.is_set() and not repeated and not looped
                                and parser.state != "reasoning" and not getattr(parser, "reasoning_now", False)
                                and (stops is None or (stops.hit is None and not stops.held))):
                            # (a): the model stopped (a request with tools).  Read the rest of its output here, as the
                            # end would: a call that is whole there goes out as one; when the reply ends in tool-call
                            # markup that is no call (held back, not sent), it is written again once
                            for ev in cut(parser.finish("stop")):
                                yield "event", ev
                            parser_done = True
                            dead = dead_markup_tail(hold.text) if hold.held and not hold.calls else None
                            if dead is not None:
                                from serve import hytk as _hytk
                                names = [x for x in markup_names(hold.text) if x not in declared]
                                kind = "rejected" if names else dead[1]
                                near = closest_declared(names[0], declared) if names else None
                                retry_form = ("inkling" if self.parser_cls is InklingOutputParser
                                              else "hy4" if self.parser_cls in (Hy4OutputParser, _hytk.HyOutputParser)
                                              else "nemochonk" if self.family == "nemochonk"
                                              else "json" if issubclass(self.parser_cls, JsonOutputParser)
                                              else "xml")
                                hy_suffix = (_hytk.HyOutputParser.markers.suffix
                                             if self.parser_cls is _hytk.HyOutputParser
                                             else hy4_dialect.detect_suffix(getattr(self.template, "source", "") or ""))
                                note = tool_retry_note(kind, names[:3], declared, near, form=retry_form,
                                                       hytk_suffix=hy_suffix)
                                if self.inkling:
                                    extra = self.tok.encode(
                                        inkling_dialect.END_MSG + "<|message_user|><|content_text|>" + note
                                        + inkling_dialect.END_MSG + inkling_dialect.MSG_MODEL + (forced_text or ""),
                                        parse_special=True,
                                    )
                                elif retry_form == "hy4":
                                    extra = self.tok.encode(
                                        f"<｜hy_end{hy_suffix}｜><｜hy_start{hy_suffix}｜>user<｜hy_middle{hy_suffix}｜>"
                                        + note
                                        + f"<｜hy_end{hy_suffix}｜><｜hy_start{hy_suffix}｜>assistant<｜hy_middle{hy_suffix}｜>"
                                        + f"<think{hy_suffix}></think{hy_suffix}>"
                                        + (forced_text or ""),
                                        parse_special=True,
                                    )
                                else:
                                    extra = self.tok.encode(IM_END + "\n<|im_start|>user\n" + note + IM_END
                                                            + "\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
                                                            + (forced_text or ""), parse_special=True)
                                if max_new - n - len(extra) >= TOOL_RETRY_MIN_ROOM:
                                    dropped = hold.drop()
                                    hold.armed = False          # one retry: its own reply goes out as it is written
                                    markup_retried = {"reason": kind, "chars": len(dropped), "names": names[:3]}
                                    with self.status_lock:
                                        t = self.totals
                                        t["tool_markup_retries"] = t.get("tool_markup_retries", 0) + 1
                                        t["tool_calls_unread"] = t.get("tool_calls_unread", 0) + parser.unread
                                    print(f"[strata] the reply ended in tool-call markup that is no call ({kind}"
                                          + (f": {', '.join(names[:3])}" if names else "") + (f", closest declared "
                                          f"{near}" if near else "") + f"; {len(dropped)} characters held back): writing "
                                          "the reply's end again once (STRATA_TOOL_MARKUP_RETRY=0 turns this off)",
                                          flush=True)
                                    max_new -= len(extra)       # the note is prompt: the reply keeps inside the context
                                    prompt = prompt + seg + extra
                                    parser = (self.parser_cls(thinking=False, tools=None, stream_tools=True,
                                                              recover=False, declared_only=True, deferred=False,
                                                              parse_tools=False) if not parse_tools
                                              else self.parser_cls(thinking=False,
                                                                   tools=with_history_tools(tools, sampling),
                                                                   stream_tools=True, recover=self.tool_call_recovery,
                                                                   declared_only=declared_only,
                                                                   deferred=deferred or self.undeclared_tool_calls == "call"))
                                    if self.opencc is not None and not raw:
                                        parser.display_filter = ToolArgDisplayFilter(self.opencc)
                                    detok, tail, parser_done, force, budget = Detokenizer(self.tok), "", False, None, None
                                    if forced_text:     # a forced call (tool_choice): its opening again, read as
                                        for ev in cut(parser.feed(forced_text)):     # if the model had written it
                                            yield "event", ev
                                    finish = "length"
                                    continue
                            break
                        if note and not cancel.is_set():
                            # reasoning_soft_landing: tell the model how much thinking is left, inside its thinking,
                            # and go on from there (the same prefix + more as the wrap-up below)
                            noted = True
                            extra = self.tok.encode(REASONING_LANDING_NOTE.format(left=max(0, budget - thought)),
                                                    parse_special=True)
                            if max_new - n - len(extra) >= 1:
                                print(f"[strata] thinking budget nearly reached ({thought} of {budget} tokens): "
                                      "landing note written (reasoning_soft_landing)", flush=True)
                                for t in extra:
                                    n += 1
                                    raw_ids.append(t)
                                    thinking_n += (parser.state in ("reasoning", "rcall") or getattr(parser, "reasoning_now", False))
                                    evs = cut(_feed_token(t, detok.push(t)))
                                    self._note(n, evs, st, rate)
                                    for ev in evs:
                                        yield "event", ev
                                thought += len(extra)
                                tail, ltail = "\n\n", ""
                                prompt = prompt + seg + extra
                                continue
                            prompt = prompt + seg       # no room for the note: go on without it
                            continue
                        if not (wrap or opens) or cancel.is_set():
                            break
                        # #123: the thinking reached reasoning_budget_tokens.  Close it the way the model would (a
                        # short wrap-up and </think>) and let it answer: the next pass's prompt is this one plus what
                        # was generated plus the wrap-up, so the engine continues from the prefix it already holds.
                        # A forced call (tool_choice) is opened the same way: after the wrap-up, or where the
                        # thinking ended, after the blank line the template puts before a call.
                        if wrap:
                            wraps += 1
                            reached, opener, wrap_override = thought, "", None
                            if self.inkling and INKLING_REWRAP_BUDGET > 0 and budget:
                                # #7084: the model may open a second thinking turn after the wrap-up; with the budget cleared nothing capped it (32,000 hidden
                                # tokens, an empty reply).  Keep it armed for such a turn, shorter; the second wrap-up also opens the text turn so the model answers.
                                budget = min(budget, INKLING_REWRAP_BUDGET)
                                st["thinking_budget"] = budget
                                thought = 0
                                if wraps >= 2 and not force:
                                    opener = INKLING_ANSWER_OPENER
                            elif self.muse and tools and not force and MUSE_REWRAP_BUDGET > 0 and budget and wraps == 1:
                                # #11349 / #12535 (GL-03): with tools enabled, forcing `to=user<|message|>` blocks tool calls
                                # (causing empty stops or planning bleed into content). Open `<|eom|><|start|>assistant to=`
                                # so the model can choose its tool channel; keep a short re-wrap budget armed in case it
                                # re-enters `to=self`, falling back to `to=user<|message|>` on the second hit.
                                budget = min(budget, MUSE_REWRAP_BUDGET)
                                st["thinking_budget"] = budget
                                thought = 0
                                wrap_override = muse_dialect.WRAP_UP_TOOLS
                            else:
                                budget = st["thinking_budget"] = None
                            text = ((getattr(parser, "wrap_up_for_force", None) if force else None)
                                    or wrap_override or self.wrap_up_text(parser)) + opener + (force or "")
                        else:
                            # a forced call while Muse is inside an open channel (to=self, to=user, to=commentary) closes that channel first
                            closing = (getattr(parser, "wrap_up_for_force", "")
                                       if (getattr(parser, "reasoning_now", False)
                                           or (self.muse and getattr(parser, "channel_open", False)))
                                       else "")
                            # NemoChonk writes [TOOL_CALLS] straight after [/THINK], Muse its ` to=`
                            # channel header, and Hy4/Hy4.1-Flash its `<tool_calls:...>` straight after `</think:...>`:
                            # no Qwen-style blank line
                            text = closing + ("" if (self.nemochonk or self.muse or self.hy4 or self.family in ("hy4-flash", "hy4"))
                                              else "\n" * (2 - (len(tail) - len(tail.rstrip("\n"))))) + force
                        extra = self.tok.encode(text, parse_special=True)
                        short = getattr(parser, "wrap_up_short", None)
                        if wrap and short and not force and max_new - n - len(extra) < max(8, (max_new - n) // 2):
                            extra = self.tok.encode(short, parse_special=True)   # (Inkling: a bare <|end_message|> when room is short)
                        force = None
                        if max_new - n - len(extra) < 1:
                            break                       # no room left to answer: "length", as without a budget
                        if wrap and loop_wrap:
                            loop_wrap = False
                            print(f"[strata] repeated reasoning detected at {n} tokens (coverage={repeat_coverage:.3f}) "
                                  "and no effort sentence to swap: wrapping up the thinking (reasoning_loop_recovery)",
                                  flush=True)
                        elif wrap:
                            print(f"[strata] thinking budget reached ({reached} tokens): wrapping up the thinking"
                                  + (" (a thinking turn the model opened again: the answer is opened too)" if opener else "")
                                  + ((" at the end of a sentence" if landing_sentence_end(ltail) else
                                      ": no sentence ended within the grace") + " (reasoning_soft_landing)"
                                     if landing else ""),
                                  flush=True)
                        parser._force_think_end = bool(wrap)
                        try:
                            for t in extra:
                                n += 1
                                raw_ids.append(t)
                                thinking_n += (parser.state in ("reasoning", "rcall") or getattr(parser, "reasoning_now", False))
                                evs = cut(_feed_token(t, detok.push(t)))
                                self._note(n, evs, st, rate)
                                for ev in evs:
                                    yield "event", ev
                        finally:
                            parser._force_think_end = False
                        if stops is not None and stops.hit is not None:
                            finish = "stop"
                            break
                        prompt = prompt + seg + extra
                        if (sampling or {}).get(constrain.KEY) is not None:
                            sampling[constrain.KEY].observe(extra)       # the wrap-up ends in </think>: the answer is constrained
                    if cancel.is_set():
                        finish = "cancel"
                    elif looped:
                        print(f"[strata] the thinking repeated the same passages (coverage={repeat_coverage:.3f}) at "
                              f"{n} tokens: ended as \"length\" (reasoning_loop_recovery: \"stop\" in "
                              "strata-<model>.json; remove it to turn this off)", flush=True)
                    elif repeated:
                        print(f"[strata] the reply repeated one token ({self.tok.decode([run_tok])!r}) "
                              f"{run_len} times in a row: ended as \"length\" (repeat_stop_tokens in "
                              "strata-<model>.json; 0 turns this off). If a new request with a short prompt does the "
                              "same, restart the server and report it (#606)", flush=True)
                except GpuBusy:
                    # #3040 (PR #5044's approach): a batch engine can use up its BGEN retries before it has admitted this
                    # request.  The monitor keeps an error row, but it is not a completed generation: no prompt tokens
                    # and no part in the totals or latencies.  A continuation after native work keeps the old accounting.
                    if not segments and n == 0:
                        admission_rejected = True
                        finish = "error"
                    raise
                except GeneratorExit:                   # the client disconnected mid-stream
                    finish = "disconnect"
                    raise
                finally:
                    # #266: settle this request's status, history and totals while still holding the fifo: once
                    # it is released the next request sets its own status, which this must not record or clear
                    with self.status_lock:
                        if st.get("busy") and not timed_out:
                            last = request_stats(segments)          # only this request's own DONEs count
                            started = st.get("started", time.time())
                            cvec = (getattr(self.engine, "info", {}) or {}).get("cvec", 0)
                            loaded = str(cvec) not in ("0", "", "None")
                            hit_rate = round(last["hits"] / last["lookups"], 3) if last.get("lookups") else None
                            # #588: the share the GPU read over PCIe (--pcie-frac) or another GPU computed - not in
                            # the hit rate's lookups, which is the VRAM share of the rest (None: an older engine)
                            routed = (last.get("lookups") or 0) + (last.get("offloaded") or 0)
                            pcie_share = round(last["offloaded"] / routed, 3) \
                                if last.get("offloaded") is not None and routed else None
                            seen = 0 if admission_rejected else prompt_tokens_seen(len(ids), last)   # #471: < len(ids) when cancelled mid-read; #3040
                            if not admission_rejected and finish in ("stop", "length", "tool_calls") and n > 0 and hasattr(self, "_maybe_promote_unproven_shape"):
                                self._maybe_promote_unproven_shape(seen)
                            if (inkling_images or (hy4_images and (getattr(self, "ling32", False) or getattr(self, "nemochonk", False) or getattr(self, "muse", False)))) and not admission_rejected and finish != "cancel":
                                # Inkling's and Ling-3.2-Air's pictures are ONE placeholder id each in `ids`; the engine expands them to the picture's tokens and its DONE line
                                # counts those (the prompt it really read): that is the prompt_tokens a client is told
                                image_prompt_tokens = int(last.get("prompt_tokens") or 0)
                            record = ({
                                "id": request_id,
                                "projection": (sampling or {}).get("experimental_speed_projection") is not False
                                if loaded else None,
                                "time": started, "duration_s": round(time.time() - started, 1), "finish": finish,
                                "gen": getattr(self.engine, "gen", None),       # #4636: the engine process this record is from
                                "prompt_tokens": seen, "reused": last.get("reused"), "output_tokens": n,
                                "first_engine_token_s": first_engine_token_s,
                                # the request's whole prompt, and the tokens read of it (None: an older engine)
                                "prompt_total": len(ids), "prompt_read": last.get("prompt_read"),
                                "reasoning_recoveries": recovery_count,
                                "reasoning_repeat_coverage": round(repeat_coverage, 3),
                                "engine_generated": last.get("generated"),
                                "prompt_ms": last.get("prompt_ms"), "wrapup_ms": last.get("wrapup_ms"),
                                "decode_ms": last.get("decode_ms"),
                                "decode_tok_s": round(last["generated"] / (last["decode_ms"] / 1000), 1)
                                if n and (last.get("generated") or 0) >= 2 and last.get("decode_ms") else None,
                                "hit_rate": hit_rate, "pcie_share": pcie_share, "ram_blobs": last.get("ram_blobs"),
                                "file_blobs": last.get("file_blobs"), "file_mb": last.get("file_mb"),
                                # #457: the speculative drafts from the DONE line (None: the engine did not say)
                                "drafts_offered": last.get("drafts_offered"),
                                "drafts_accepted": last.get("drafts_accepted"),
                                # replicas: the one this request ran on (no key without replicas)
                                **({"replica": st["replica"]} if "replica" in st else {}),
                                **({"caller": caller} if caller is not None else {})})
                            if getattr(self.engine, "ling32_engine", False) is True:       # Ling-3.2-Air: the memory tier's numbers of this request (serve/ling32_kind.py stats_view)
                                record["ling32"] = ling32_kind.stats_view(getattr(self.engine, "info", None), last, getattr(self.engine, "stat", None))["last_request"]
                            if getattr(self.engine, "nemochonk_engine", False) is True:     # NemoChonk-Nano-95B-A7B: the same, serve/nemochonk_kind.py stats_view
                                record["nemochonk"] = nemochonk_kind.stats_view(getattr(self.engine, "info", None), last, getattr(self.engine, "stat", None))["last_request"]
                            self.history.append(record)
                            if not admission_rejected:                  # #3040: a refused admission did no work
                                t = self.totals
                                t["requests"] += 1
                                t["prompt_tokens"] += seen
                                t["reused"] += last.get("reused") or 0
                                t["output_tokens"] += n
                                t["prompt_ms"] += last.get("prompt_ms") or 0.0
                                t["wrapup_ms"] += last.get("wrapup_ms") or 0.0
                                t["decode_ms"] += last.get("decode_ms") or 0.0
                                t["drafts_offered"] += last.get("drafts_offered") or 0
                                t["drafts_accepted"] += last.get("drafts_accepted") or 0
                                ft0 = st.get("first_token")             # this request's own (#465: one per request)
                                self.latencies.observe(ft0 - started if ft0 else None, n,
                                                       (last.get("decode_ms") or 0.0) / 1000, time.time() - started)
                                fresh = getattr(self.engine, "last", None)
                                if fresh is not None and fresh is not before:      # the engine's clock for THIS request
                                    timings = request_timings(seen, n, last)
                                    self.last_timings = dict(timings, at=int(time.time())) if timings else None
                            self.last_request_at = time.time()
                            now = time.time()
                            el = now - st.get("started", now)
                            ft = st.get("first_token")
                            rate = answer_speed(last, n, now - ft if ft else None)
                            hit_msg = f", expert cache {hit_rate*100:.1f}% hit" if hit_rate is not None else ""
                            if hit_msg and pcie_share:
                                hit_msg += f" (+{pcie_share*100:.1f}% of the routed experts over PCIe)"
                            rate_txt = f"{rate:.1f} tok/s" if rate is not None else "no speed"
                            # #10201: who ended it, which request it was and when - the reporter's log had no clock and no
                            # way to tell a client that hung up from a request the server ended
                            why = getattr(cancel, "_strata_cancel_why", None) if cancel.is_set() else None
                            why_msg = f": {why}" if why else ""
                            print(f"[strata] done: {n} tokens in {el:.0f} s ({rate_txt}) "
                                  f"({finish}, cancel={cancel.is_set()}{why_msg}){hit_msg} "
                                  f"[request {request_id}, {time.strftime('%Y-%m-%d %H:%M:%S')}]", flush=True)
                            if not raw and finish == "length" and (parser.state in ("reasoning", "rcall") or getattr(parser, "reasoning_now", False)) and not (looped or repeated):  # #530
                                print("[strata] the reply reached max tokens while still thinking, so it has no "
                                      "answer: a thinking budget (reasoning_budget_tokens, in the request or in "
                                      "strata-<model>.json for every request) leaves room to answer", flush=True)
                            if os.environ.get("STRATA_DEBUG") and raw_ids:
                                print(f"[strata] raw: {self.tok.decode(raw_ids)!r}", flush=True)
                                print(f"[strata] raw ids: {list(raw_ids)}", flush=True)
                        st["busy"] = False
                        st.pop("tail", None)                     # #212: the answer's end is not kept once it is done
                        st.pop("tool", None)
                        st.pop("caller", None)
                        if par:
                            self.live_reqs.pop(id(st), None)
                            if self.live_reqs:              # the newest request still running
                                self.status.update(list(self.live_reqs.values())[-1][0])
                            else:
                                self.status.update(busy=False)
                                self.status.pop("tail", None)
                                self.status.pop("tool", None)
                                self.status.pop("caller", None)
        except QueueCancelled:
            finish = "cancel"
            yield "done", {"finish": "cancel", "completion_tokens": 0, "reused": 0, "timings": None,
                           "reasoning_tokens": 0, "reasoning_recoveries": 0}
            return
        except QueueWaitExpired:
            finish = "timeout"
            with self.status_lock:
                self.queue_timeouts += 1
            raise
        except Exception:
            finish = "error"
            raise
        finally:
            with self.status_lock:
                if queued_counted:
                    self.status["queued"] -= 1
                self.queued_reqs.pop(request_id, None)
                self.terminal_requests.pop(request_id, None)
                event = {"stop": "finished", "length": "finished", "cancel": "cancelled",
                         "disconnect": "disconnected", "timeout": "timeout", "error": "error"}.get(finish, "error")
                self._terminal_event_locked(request_id, event, finish)
            if emb:
                Path(emb).unlink(missing_ok=True)
        if not parser_done:
            for ev in cut(parser.finish(finish)):
                answered = answered or ev.kind in ("content", "tool_start", "tool_call") and bool((ev.text or "").strip() or ev.kind != "content")
                yield "event", ev
        for ev in hold.release():                   # no retry (or its reply): the held text goes out as it is
            answered = answered or ev.kind in ("content", "tool_start", "tool_call") and bool((ev.text or "").strip() or ev.kind != "content")
            yield "event", ev
        hold.armed = False
        if (not raw and self.inkling and not answered and finish in ("stop", "length") and max_new and max_new > INKLING_ROOM_MIN_CAP
                and not cancel.is_set()):
            # Never a silent empty reply: nothing visible could be produced (the thinking took the whole token limit, or the model stopped with
            # nothing to say even after the retry above).  Say so in the answer; finish_reason stays as it is.
            note = (NO_ANSWER_LENGTH if finish == "length" else NO_ANSWER_STOP)
            print(f"[strata] no answer could be produced ({finish}, {n} tokens, {thinking_n} of them thinking): the reply says so", flush=True)
            yield "event", Event("content", note)
        if parser.rescued or parser.refused:
            self.totals["tool_calls_from_reasoning"] = self.totals.get("tool_calls_from_reasoning", 0) + parser.rescued
            print(f"[strata] tool calls inside the thinking: {parser.rescued} read as calls, {parser.refused} kept as "
                  f"reasoning (quoted, or the turn did not end on a stop)", flush=True)
        if getattr(parser, "stray_think", 0):
            # #4077: the model wrote a closing think tag while thinking; the reasoning after it was sent as the answer
            self.totals["stray_think_closers"] = self.totals.get("stray_think_closers", 0) + parser.stray_think
            print(f"[strata] {parser.stray_think} extra closing think tag(s) in the answer were dropped (the model wrote one "
                  "while thinking, so the rest of its reasoning went out as the answer; a call after it still counts)", flush=True)
        if getattr(parser, "notes", None):
            self.totals["tool_args_repaired"] = self.totals.get("tool_args_repaired", 0) + len(parser.notes)
            print(f"[strata] {len(parser.notes)} tool call argument(s) repaired: {'; '.join(sorted(set(parser.notes)))}", flush=True)
        missing_req = getattr(parser, "missing_required", None) or []
        if missing_req:
            self.totals["tool_calls_missing_required"] = self.totals.get("tool_calls_missing_required", 0) + len(missing_req)
            desc = "; ".join(f"{m['name']} missing {','.join(m['missing'])}" for m in missing_req)
            print(f"[strata] tool call(s) missing required args ({desc})", flush=True)
        rejected = []
        if parser.unread:
            named = getattr(parser, "unread_names", None)
            print(f"[strata] {parser.unread} <tool_call> block(s) in the answer did not read as a call of a declared "
                  "tool and went back as text (a name the request did not declare, or a form the template does "
                  "not use)" + (f"; the names the model wrote: {', '.join(named)}" if named else "")
                  + "; the response carries them as strata_rejected_tool_calls, /metrics counts them", flush=True)
            with self.status_lock:
                self.totals["tool_calls_unread"] = self.totals.get("tool_calls_unread", 0) + parser.unread
            # #3796: the same names for the client (a machine-readable marker next to the text, which stays as the model wrote it)
            # #5904 / #5933 / #4622: plus the declared tool the name comes closest to, as a hint for the client or the
            # model's next turn.  Only a hint: the call is not run under that name (a guessed tool is a safety risk;
            # "undeclared_tool_calls": "call" stays the only way to run an undeclared call)
            rejected = []
            for nm in named or []:
                entry = {"name": nm, "reason": "undeclared"}
                near = closest_declared(nm, declared)
                if near:
                    entry["closest_declared"] = near
                rejected.append(entry)
        if stops is not None and stops.hit is None and stops.held:
            # the held tail was not a stop string after all
            for ev in hold.push([Event("content", stops.flush())]):
                yield "event", ev
        if image_prompt_tokens > len(ids):
            prompt_total = image_prompt_tokens
        else:
            prompt_total = None
        # #11349: if the thinking budget fired inside max_tokens and the model stopped with no visible answer or tool call,
        # report finish="length" rather than a misleading "stop" so agent loops know the reply hit a budget.
        if budget_wrapped and not answered and finish == "stop":
            finish = "length"
        done = {"finish": finish, "completion_tokens": n, "reused": (timings or {}).get("cache_n", 0),
                "timings": timings, "reasoning_tokens": thinking_n,
                "reasoning_recoveries": recovery_count}
        if stops is not None and stops.hit is not None:
            done["stop_sequence"] = stops.hit
            if finish == "length":
                # #4035: the stop string was found and cut from the answer, so the answer ended at it: "stop", not the token cap that fell on the
                # same token (the Anthropic route already says stop_sequence)
                done["finish"] = "stop"
        if prompt_total:
            done["prompt_tokens"] = prompt_total          # (a request with pictures: with their tokens; the other APIs read this)
        if rejected:
            done["rejected_tool_calls"] = rejected
        if markup_retried is not None:
            done["tool_markup_retry"] = markup_retried
        if declared:
            # strata_unread_tool_markup (GUI-C-1116 reads it): the reply the client got ends in tool-call markup that is
            # no call and is not one of strata_rejected_tool_calls' (a declared name's block that does not read, a cut one)
            text = hold.reply_text()
            tail_markup = dead_markup_tail(text)
            if tail_markup is not None:
                said = {e["name"] for e in rejected}
                if not said.intersection(markup_names(text[tail_markup[0]:])):
                    done["unread_tool_markup"] = {"reason": tail_markup[1], "chars": len(text) - tail_markup[0]}
            if "unread_tool_markup" not in done and hold.started - hold.finished and finish != "cancel" and not cancel.is_set():
                # a call the model had started (tool_start and argument pieces were sent) and the output ended inside - max tokens, or a
                # stop in the middle of it: no tool_call follows and no markup is in the answer's text to find above.  The client still
                # hears that the call was cut (chars 0: it is not in the text); the server's own retry (finish "stop", no call started)
                # never ran for it, and a cut by max tokens would only meet the same cap again.
                done["unread_tool_markup"] = {"reason": "cut_off", "chars": 0}
            if "unread_tool_markup" not in done and getattr(parser, "unread_tool_channel_chars", 0):
                # #11721 (GL-02): a declared tool's channel ended with text that was not a valid call.
                done["unread_tool_markup"] = {"reason": "tool_channel_text", "chars": int(parser.unread_tool_channel_chars)}
        yield "done", done


def _debug_req(api, req, messages, tools, max_new, thinking, prompt_tokens):
    """One compact line per request while diagnosing blank/empty turns. Set STRATA_DEBUG=1 to enable."""
    if not os.environ.get("STRATA_DEBUG"):
        return
    last = messages[-1] if messages else {}
    body = last.get("content")
    if isinstance(body, list):
        body = " ".join(p.get("text", "") for p in body if isinstance(p, dict))
    preview = (str(body or "")[:80]).replace("\n", " ")
    print(f"[strata] req {api}: msgs={len(messages)} tools={len(tools or [])} "
          f"max_tokens_raw={req.get('max_tokens')!r}/{req.get('max_completion_tokens')!r} "
          f"max_new={max_new} thinking={thinking} stream={bool(req.get('stream'))} "
          f"prompt_tokens={prompt_tokens} last={last.get('role')!r}:{preview!r}", flush=True)


# ------------------------------------------------------------------------------------------------ MCP tool loop
def run_with_mcp(svc: Service, hub, messages, tools, kw, ids, thinking, max_new, max_req, sampling, cancel,
                 mcp_names):
    """Service.run with the MCP tools executed here: the model writes a call to an MCP tool, the server runs it, adds
    the call and its result to the conversation and lets the model continue - up to `max_rounds` times.  Yields what
    Service.run yields (text, thinking, the request's own tool calls) plus ("mcp", {...}) for the tool activity, and
    one ("done", ...) at the very end with the output tokens of every round. After the last tool round, one final
    reply uses the results already obtained, with no tools offered or executed.

    `mcp_names`: the MCP tools this request offered; any other call is one of the request's own tools and ends the
    turn as always (the client answers it).  MCP calls written in the same answer are then not run (their results
    could not reach the model before the client's)."""
    max_rounds = int(hub.settings["max_rounds"])
    total, rounds, done = 0, 0, None
    finalizing = False
    messages = list(messages)
    while True:
        text, reasoning, calls, own_calls = [], [], [], 0
        run_kw = {"parse_tools": False} if finalizing else {}
        for kind, x in svc.run(ids, thinking, None if finalizing else tools, max_new, sampling, cancel,
                               declared_only=True, **run_kw):
            if kind == "done":
                done = x
                continue
            if kind == "event":
                ev: Event = x
                if ev.call is not None and ev.call.name in mcp_names:
                    if ev.kind == "tool_start":          # the model has started writing a call: say so at once
                        yield "mcp", {"event": "start", "id": ev.call.id, "name": ev.call.name}
                    elif ev.kind == "tool_call":
                        calls.append(ev.call)
                    continue                             # its argument pieces are not streamed to the client
                if ev.kind == "tool_call":
                    own_calls += 1
                elif ev.kind == "content":
                    text.append(ev.text)
                elif ev.kind == "reasoning":
                    reasoning.append(ev.text)
            yield kind, x
        total += done["completion_tokens"]
        run_them = calls and not own_calls and not finalizing and done["finish"] == "stop" and not cancel.is_set()
        if not run_them:
            for c in calls:                              # announced, never run: close them in the client's view
                yield "mcp", {"event": "result", "id": c.id, "ok": False, "skipped": True, "text": "not run",
                              "chars": 0, "truncated": False, "ms": 0}
            break
        rounds += 1
        results = []
        for c in calls:
            s, tool = hub.routes().get(c.name, (None, c.name))
            yield "mcp", {"event": "call", "id": c.id, "name": c.name, "server": s.name if s else None,
                          "tool": tool, "arguments": c.arguments, "round": rounds}
            # The call runs on a thread while this generator keeps yielding heartbeats: they reach the client as
            # keep-alives, which is how a client that went away (the web app's Stop) is noticed during a slow tool.
            box = {}

            def work(c=c, box=box):
                try:
                    box["r"] = hub.call(c.name, c.arguments, cancel)
                except McpCancelled:
                    box["cancelled"] = True
            worker = threading.Thread(target=work, daemon=True)
            worker.start()
            try:
                while worker.is_alive():
                    worker.join(1.0)
                    if worker.is_alive():
                        yield "ping", "tool"
            except GeneratorExit:
                cancel.set()                             # the client is gone: stop the tool too
                raise
            if "r" not in box:
                break
            r = box["r"]
            print(f"[strata] tool {c.name}: {'ok' if r['ok'] else 'error'}, {r['chars']:,} characters in "
                  f"{r['ms'] / 1000:.1f} s{' (truncated for the model)' if r['truncated'] else ''}", flush=True)
            results.append(r.get("model_content", r["text"]) if svc.has_vision() else r["text"])
            yield "mcp", {"event": "result", "id": c.id,
                          **({"images": r["images"], "vision": svc.has_vision()} if r.get("images") else {}),
                          **{k: r[k] for k in ("ok", "text", "chars", "truncated", "ms")}}
        if cancel.is_set() or len(results) < len(calls):
            done = {**done, "finish": "cancel"}
            break
        messages.append({"role": "assistant", "content": "".join(text).strip(),
                         **({"reasoning_content": "".join(reasoning).strip()} if reasoning else {}),
                         "tool_calls": [{"id": c.id, "type": "function",
                                         "function": {"name": c.name, "arguments": c.arguments}} for c in calls]})
        messages += [{"role": "tool", "tool_call_id": c.id, "name": c.name, "content": r}
                     for c, r in zip(calls, results)]
        if rounds >= max_rounds:
            finalizing = True
            # #9426 / #8649 (ALL-59): keep `tools` in the prompt so KV prefix cache stays intact, disable tool parsing
            # (parse_tools=False + opener logit_bias ban on the finalizing pass), and append the limit note AFTER the
            # last tool result (as a tool note, never at the start of the prompt where it busts the prefix cache or
            # violates system-at-beginning template rules). Include `name` so Muse-Glimmer's template accepts it (#11891).
            messages.append({"role": "tool", "name": "strata_mcp", "content":
                f"The tool-use limit of {max_rounds} rounds has been reached. No tools are available for this final "
                "reply. Answer the user's original request in their language using the results already obtained. "
                "Explain any gaps in the available evidence. Do not request or emit further tool calls."})
            yield "mcp", {"event": "limit", "max_rounds": max_rounds}
        try:
            ids, thinking, max_new = svc.prepare(messages, tools, kw, max_req, cancel=cancel)
        except ClientGone:                                      # #1999: the client left while a picture was prepared
            done = {**done, "finish": "cancel"}
            break
    yield "done", {**done, "completion_tokens": total, "prompt_tokens": len(ids)}


# ------------------------------------------------------------------------------------------------ OpenAI


def prompt_progress(svc: Service):
    """The last PP line as llama.cpp's `prompt_progress`, so a client written for llama.cpp reads both servers: the
    same four fields, `time_ms` elapsed since prompt reading started, and `processed` counting from token 0 so that a
    client takes the reused prefix out with `cache` (llama.cpp's rule: the timed progress is
    `(processed-cache)/(total-cache)`).  None when there is nothing to say: no PP yet, or the line that says the prompt
    is read.  An engine too old to print RESUME gives `cache` 0, which only makes a reused prefix count as work."""
    engine = svc.engine
    if getattr(engine, "batch", 0):      # --batch: the engine's progress is one global line, not this request's
        return None
    progress = getattr(engine, "progress", None)
    if not progress:
        return None
    read, total = progress
    if total <= 0 or total - read <= PP_DONE_TAIL:
        return None
    return {"total": int(total), "cache": int(getattr(engine, "reused", 0) or 0), "processed": int(read),
            "time_ms": int(getattr(engine, "progress_ms", 0) or 0)}


def openai_chunks(svc: Service, req: dict, ids, thinking, tools, max_new, cancel, run=None, force=None,
                  parse_tools=True):
    """`run`: the events to send instead of Service.run's (run_with_mcp); its ("mcp", {...}) items become chunks with
    an empty delta and a `strata_mcp` field, which only the web app reads.  `force`: see Service.run.
    `parse_tools` false (tool_choice "none"): see Service._run."""
    cid, created = "chatcmpl-" + uuid.uuid4().hex[:24], int(time.time())
    model = svc.model_for(req)
    # llama.cpp's flag, and its default: a client that wants prompt progress asks for it, and nothing changes for one
    # that does not.  Strata already sends a keep-alive comment on every PP line, so this only fills that line in.
    want_progress = bool(req.get("return_progress"))

    def chunk(delta, finish=None):
        return {"id": cid, "object": "chat.completion.chunk", "created": created, "model": model,
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}

    # #2391: the role-only chunk goes out right before the first data chunk, not before the prompt is read: a client
    # that times the first data chunk (llama-benchy's TTFR / est_ppt) would otherwise see a prefill of ~0 ms.  vLLM
    # and llama.cpp send it with the engine's first output too.  The keep-alive comments are not data and go first.
    opened = False

    def first():
        nonlocal opened
        if opened:
            return ()
        opened = True
        return (chunk({"role": "assistant", "content": ""}),)

    lp = LogprobEntries(svc, allowed_ids(req), cancel) if top_logprobs(req) is not None else None

    def with_lp(c, key):
        got = lp.spell(svc.engine, c["choices"][0]["delta"][key]) if lp is not None else None
        if got:
            c["choices"][0]["logprobs"] = {key: got}
        return c
    calls = 0
    streamed = {}                                  # tool call id -> index, for calls sent piece by piece
    finished = set()                               # ... and the ones whose final tool_call came (#211)
    answered_done = False                          # the run's own end (its "done" event) arrived
    born = getattr(svc.engine, "gen", None)        # the engine process this request is on (read again with every event: a start inside the run is its own)
    run_kw = {} if parse_tools else {"parse_tools": False}
    for kind, x in run if run is not None else svc.run(ids, thinking, tools, max_new, req, cancel, force=force,
                                                       declared_only=True, **run_kw):
        born = getattr(svc.engine, "gen", born)
        if kind == "ping":
            # a PP line: the prompt is being read and there is nothing to say yet.  It used to be only the SSE comment;
            # now it carries the progress when the client asked, and stays the comment when there is nothing to report.
            # #12108 / #11813: queued or MCP-tool waiting pings (x is not None) must NEVER leak another active request's prompt_progress.
            pp = prompt_progress(svc) if (want_progress and x is None) else None
            if pp is not None:
                yield from first()
            yield None if pp is None else {**chunk({}), "prompt_progress": pp}
        elif kind == "mcp":
            yield from first()
            c = chunk({})
            c["strata_mcp"] = x
            yield c
        elif kind == "event":
            ev: Event = x
            if ev.kind == "reasoning" and ev.text:
                yield from first()
                yield with_lp(chunk({"reasoning_content": ev.text}), "reasoning_content")
            elif ev.kind == "content" and ev.text:
                yield from first()
                yield with_lp(chunk({"content": ev.text}), "content")
            elif ev.kind == "tool_start":
                streamed[ev.call.id] = calls
                calls += 1
                yield from first()
                yield chunk({"tool_calls": [{"index": streamed[ev.call.id], "id": ev.call.id, "type": "function",
                                             "function": {"name": ev.call.name, "arguments": ""}}]})
            elif ev.kind == "tool_args":
                yield from first()
                yield chunk({"tool_calls": [{"index": streamed[ev.call.id], "function": {"arguments": ev.text}}]})
            elif ev.kind == "tool_call" and ev.call.id in streamed:
                finished.add(ev.call.id)
            elif ev.kind == "tool_call":
                yield from first()
                yield chunk({"tool_calls": [{"index": calls, "id": ev.call.id, "type": "function",
                                             "function": {"name": ev.call.name,
                                                          "arguments": safe_json_dumps(ev.call.arguments, ensure_ascii=False)}}]})
                calls += 1
        else:
            answered_done = True
            # a streamed call without its final tool_call is one the output ended inside: not "tool_calls" (#211)
            yield from first()                     # an empty answer still opens with the role
            whole = calls and streamed.keys() <= finished
            finish = "tool_calls" if whole and x["finish"] == "stop" else {"cancel": "stop"}.get(x["finish"], x["finish"])
            last = chunk({}, finish)
            pt = x.get("prompt_tokens", len(ids))     # after MCP rounds: the last round's prompt
            last["usage"] = {"prompt_tokens": pt, "completion_tokens": x["completion_tokens"],
                             "total_tokens": pt + x["completion_tokens"],
                             # the part of the prompt the conversation cache already held (OpenAI's field)
                             "prompt_tokens_details": {"cached_tokens": x.get("reused") or 0},
                             # the tokens written while thinking (OpenAI's field): Inkling's hidden thinking counts too
                             "completion_tokens_details": {"reasoning_tokens": x.get("reasoning_tokens") or 0},
                             "service_tier": SERVICE_TIER_REPORTED}
            if req.get("strata_predict"):               # a predicted output: what the engine says of it in DONE (pred_drafted, pred_accepted); nothing when its DONE has no such fields
                got = getattr(svc.engine, "last", None) or {}
                if got.get("pred_drafted") and "pred_accepted" in got:       # (drafted 0: the request was sampled, or the engine found nothing to propose: nothing to say)
                    last["usage"]["completion_tokens_details"].update(accepted_prediction_tokens=got["pred_accepted"], rejected_prediction_tokens=max(0, got["pred_drafted"] - got["pred_accepted"]))
            if x.get("timings"):
                last["timings"] = x["timings"]          # llama.cpp's field: the speed its clients show
            if x.get("rejected_tool_calls"):
                last["strata_rejected_tool_calls"] = x["rejected_tool_calls"]     # #3796: only when a call was refused as undeclared
            if x.get("unread_tool_markup"):
                last["strata_unread_tool_markup"] = x["unread_tool_markup"]
            yield last
    if not answered_done and not cancel.is_set():
        # Every admitted request ends with a "done" event that carries its finish reason. A run that simply stopped (a 200 with one chunk and no
        # finish_reason, in 0.2 s, while the engine never logged the request: #3961) used to read to the client as an empty answer that worked, and
        # /health stayed ok. It is an error now, counted in the log, so a client's retry can tell it from an answer.
        print("[strata] a request ended without an answer and without a finish reason; it is answered as an error", flush=True)
        # the engine is ended so "the next request restarts it" is true - but only that engine process, and only while nobody is on it (the turn is taken
        # without waiting): this runs after the run released its turn, and a request admitted since must not be killed by it
        ended = svc.end_engine_if_unchanged(born)
        lost = EngineDied("the engine ended the request without an answer")
        lost.restarts = bool(ended)                 # "the next request restarts it" only where the engine really was ended (not with batch slots, replicas, another request on it)
        raise lost


def structured_chunks(chunks, validator):
    """Buffer structured streams so a client never receives unvalidated content.  A turn that calls a tool is not the
    final answer: from its first call on, what was held goes out as it is and the rest streams unchecked, as
    /v1/responses does."""
    buffered = []
    heartbeat = time.monotonic()
    try:
        for chunk in chunks:
            if buffered is None:
                yield chunk
                continue
            progress = chunk is not None and "prompt_progress" in chunk
            if chunk is not None and not progress and (chunk.get("choices") or [{}])[0].get("delta", {}).get("tool_calls"):
                yield from buffered
                yield chunk
                buffered = None
                continue
            if chunk is not None and not progress:
                buffered.append(chunk)      # a progress chunk carries no content: there is nothing in it to validate
            if chunk is None or progress or time.monotonic() - heartbeat >= 1:
                heartbeat = time.monotonic()
                yield chunk if progress else None
        if buffered is None:
            return
        result = openai_collect(buffered)
        choice = result["choices"][0]
        if choice.get("finish_reason") == "tool_calls" or choice["message"].get("tool_calls"):
            # A turn that calls a tool is not an answer: with tools offered the schema is for the final answer
            # (prepare_format's with_tools directive), so the call goes out as the model wrote it, tool_calls and all,
            # instead of being failed for not being JSON. The same rule /v1/responses applies (#782).  A turn that
            # carries tool_calls beside a finish reason keeps the same rule (5ff40a546).
            for chunk in buffered:
                if chunk is not None:
                    yield chunk
            return
        content = validated_json(choice["message"]["content"], validator, choice["finish_reason"])
        # logprobs: the entries spell what the model wrote, which this function replaces with the
        # canonical JSON.  `_structured_logprobs` gives back the form the tokens spell, or None.
        content, logprobs = _structured_logprobs(choice, content)
        yield buffered[0]
        delta = {"content": content}
        if choice["message"].get("reasoning_content"):
            delta["reasoning_content"] = choice["message"]["reasoning_content"]
        piece = {"index": 0, "delta": delta, "finish_reason": None}
        if logprobs:
            piece["logprobs"] = logprobs
        yield {**buffered[0], "choices": [piece]}
        end = buffered[-1]
        if end["choices"][0].get("logprobs"):
            # those entries went out in the piece above (or were dropped with it): the closing
            # chunk must not carry a second copy
            end = {**end, "choices": [{k: v for k, v in end["choices"][0].items() if k != "logprobs"}]}
        yield end
    finally:
        chunks.close()


# ------------------------------------------------------------------------------------------------ Anthropic
_ANTHROPIC_EVENT_BLOCK_KIND = {
    "reasoning": "thinking",
    "content": "text",
    "tool_call": "tool_use",
    "tool_start": "tool_use",
}
_ANTHROPIC_STOP_REASON = {"stop": "end_turn", "length": "max_tokens", "cancel": "end_turn"}


def anthropic_output_format(req: dict):
    """The schema'd output an Anthropic request asks for, in the shape prepare_format reads."""
    oc = req.get("output_config")
    if oc is None:
        return req.get("response_format")
    if not isinstance(oc, dict):
        raise ValueError("output_config must be an object")
    fmt = oc.get("format")
    if fmt is None:
        return None
    if not isinstance(fmt, dict):
        raise ValueError("output_config.format must be an object")
    kind = fmt.get("type")
    if kind == "json_schema":
        return {"type": "json_schema", "json_schema": {"name": "output", "schema": fmt.get("schema")}}
    if kind in ("text", None):
        return None
    raise ValueError("output_config.format.type must be text or json_schema")


def anthropic_events(svc: Service, req: dict, ids, thinking, tools, max_new, cancel, force=None, deferred=False,
                     parse_tools=True, validator=None):
    mid = "msg_" + uuid.uuid4().hex[:24]
    yield "message_start", {"type": "message_start", "message": {
        "id": mid, "type": "message", "role": "assistant", "model": svc.model_for(req), "content": [],
        "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": len(ids), "output_tokens": 0, "service_tier": SERVICE_TIER_REPORTED}}}
    index, open_kind, used_tool = -1, None, False

    def close():
        if open_kind == "thinking":                # #8535: Anthropic sends the signature last, before the block stops
            yield "content_block_delta", {"type": "content_block_delta", "index": index,
                                          "delta": {"type": "signature_delta", "signature": THINKING_SIGNATURE}}
        yield "content_block_stop", {"type": "content_block_stop", "index": index}

    streamed, finished = set(), set()              # calls sent piece by piece; those whose final tool_call came (#211)
    held = []                                      # the answer's text while a schema is in force: it leaves validated
    run_kw = {} if parse_tools else {"parse_tools": False}
    for kind, x in svc.run(ids, thinking, tools, max_new, req, cancel, force=force, declared_only=True,
                           deferred=deferred, **run_kw):
        if kind == "event":
            ev: Event = x
            ev_kind = ev.kind
            if ev_kind == "tool_args":
                yield "content_block_delta", {"type": "content_block_delta", "index": index,
                                              "delta": {"type": "input_json_delta", "partial_json": ev.text}}
                continue
            if ev_kind == "tool_call" and ev.call.id in streamed:
                finished.add(ev.call.id)
                continue
            want = _ANTHROPIC_EVENT_BLOCK_KIND[ev_kind]
            if want != "tool_use":
                text = ev.text
                if not text:
                    continue
                if want == "text" and validator is not None:
                    held.append(text)              # the schema is in force: the text leaves at the turn's end, not here
                    continue
                if open_kind != want:
                    if open_kind is not None:
                        yield from close()
                    index += 1
                    open_kind = want
                    block = ({"type": "thinking", "thinking": "", "signature": THINKING_SIGNATURE}
                             if want == "thinking" else {"type": "text", "text": ""})
                    yield "content_block_start", {"type": "content_block_start", "index": index, "content_block": block}
                if want == "thinking":
                    yield "content_block_delta", {"type": "content_block_delta", "index": index,
                                                  "delta": {"type": "thinking_delta", "thinking": text}}
                else:
                    yield "content_block_delta", {"type": "content_block_delta", "index": index,
                                                  "delta": {"type": "text_delta", "text": text}}
                continue
            if ev_kind == "tool_start":
                streamed.add(ev.call.id)
                used_tool = True
            if open_kind is not None:
                yield from close()
            index += 1
            open_kind = want
            block = {"type": "tool_use", "id": ev.call.id if ev.call else "", "name":
                     ev.call.name if ev.call else "", "input": {}}
            yield "content_block_start", {"type": "content_block_start", "index": index, "content_block": block}
            if ev_kind != "tool_start":
                used_tool = True
                yield "content_block_delta", {"type": "content_block_delta", "index": index, "delta": {
                    "type": "input_json_delta", "partial_json": safe_json_dumps(ev.call.arguments, ensure_ascii=False)}}
        elif kind == "ping":
            yield None
        else:
            if open_kind is not None:
                yield from close()
            stop = "stop_sequence" if x.get("stop_sequence") is not None else \
                "tool_use" if used_tool and streamed <= finished and x["finish"] == "stop" else \
                _ANTHROPIC_STOP_REASON[x["finish"]]
            if validator is not None:
                # a turn that ends in a call is not an answer (#782): its held text goes out as written.  An answer
                # goes out validated: validated_json raises on a turn cut short (finish != stop) and on an answer
                # that is not the JSON the schema describes, so the route answers 502 / the error event instead, and
                # no text block went out before it.  A passing answer leaves as the canonical JSON, one delta.
                text = "".join(held)
                if stop != "tool_use":
                    text = validated_json(text, validator, x["finish"])
                if text:
                    index += 1
                    yield "content_block_start", {"type": "content_block_start", "index": index,
                                                  "content_block": {"type": "text", "text": ""}}
                    yield "content_block_delta", {"type": "content_block_delta", "index": index,
                                                  "delta": {"type": "text_delta", "text": text}}
                    open_kind = "text"             # close() is a generator now: it stops this block, no signature
                    yield from close()
            # the final counts (message_start could only say the whole prompt): what was read now stays for the next
            # request, a cache write; input_tokens keeps the last token, as 0 makes Claude Code count the prompt twice (#1013)
            whole = max(len(ids), int(x.get("prompt_tokens") or 0))     # (pictures: their tokens count)
            reused = max(0, min(x.get("reused") or 0, whole - 1))
            read_now = whole - reused
            delta_event = {"type": "message_delta", "delta": {"stop_reason": stop, "stop_sequence": x.get("stop_sequence")},
                           "usage": {"input_tokens": 1, "cache_creation_input_tokens": read_now - 1,
                                     "cache_read_input_tokens": reused, "output_tokens": x["completion_tokens"], "service_tier": SERVICE_TIER_REPORTED}}
            if x.get("rejected_tool_calls"):
                delta_event["strata_rejected_tool_calls"] = x["rejected_tool_calls"]     # #3796
            if x.get("unread_tool_markup"):
                delta_event["strata_unread_tool_markup"] = x["unread_tool_markup"]
            yield "message_delta", delta_event
            yield "message_stop", {"type": "message_stop"}


# ------------------------------------------------------------------------------------------------ HTTP
CHUNKED_BODY_MAX = 256 << 20                # #893: the most a Transfer-Encoding: chunked body may hold (read into memory)


def body_limit() -> int:
    """The most a request body may hold, in bytes (read into memory): 256 MiB, which is a million-token conversation
    with room to spare; STRATA_MAX_BODY_MIB changes it (0 or an unreadable value: the default).  A larger one is
    answered 413 before it is read (a Content-Length of 10 TB used to be read until the client gave up)."""
    try:
        mib = int(os.environ.get("STRATA_MAX_BODY_MIB", "0"))
    except ValueError:
        mib = 0
    return mib << 20 if mib > 0 else CHUNKED_BODY_MAX


def loads_body(body: bytes) -> dict:
    """The JSON object a request body holds.  A client that serialises a whole session (Grok Build compacts one)
    can put a byte that is no UTF-8 inside an otherwise valid body; json.loads on the bytes then fails the request
    with 'utf-8 codec can't decode byte ...' before any of it is read.  The bytes are decoded first with the same
    errors="replace" the serve uses everywhere else, so one illegal byte costs one character and the rest of the
    request answers; a body that is no JSON at all stays the 400 it was."""
    text = body.decode("utf-8", "replace") if isinstance(body, bytes) else (body or "")
    req = json.loads(text or "{}")
    if not isinstance(req, dict):
        raise ValueError("send a JSON object")
    return req


def _zstd_decompressobj():
    """A fresh zstd decompressobj (the `decompress`/`eof` stream API of zlib): Python 3.14's `compression.zstd`,
    else the pinned `zstandard`.  None when neither is importable (a source checkout with no install) - a zstd body
    then says so."""
    try:
        from compression import zstd  # noqa: F401  (3.14+)
        return zstd.decompressobj()
    except (ImportError, AttributeError):
        pass
    try:
        import zstandard
        return zstandard.ZstdDecompressor().decompressobj()
    except ImportError:
        return None


def decompress_body(raw: bytes, encoding: str, limit: int) -> bytes:
    """A request body a client sent compressed (Grok Build zips its whole compaction session): the bytes decoded
    according to Content-Encoding, at most `limit` of them out (BadBody 413 past it, so a few KB cannot expand into
    gigabytes).  gzip/deflate use the standard library, zstd `_zstd_backend`; an encoding this server does not read
    (or cannot, with no zstd) is BadBody 415, and bytes that do not decode are BadBody 400."""
    enc = encoding.split(",")[-1].strip().lower()          # a list: the applied (last) coding wins, as Transfer-Encoding
    if not raw or enc in ("", "identity"):
        return raw
    import zlib
    if enc == "zstd":
        d = _zstd_decompressobj()
        if d is None:
            raise BadBody(415, "the request body is zstd-compressed and this server has no zstd decoder")
        out = bytearray()
        for i in range(0, len(raw), 1 << 20):
            out += d.decompress(raw[i:i + (1 << 20)])
            if len(out) > limit:
                raise BadBody(413, f"the decompressed request body is larger than {limit >> 20} MiB "
                                   "(STRATA_MAX_BODY_MIB raises the limit)")
        if not getattr(d, "eof", True):
            raise BadBody(400, "the zstd request body ended early")
        return bytes(out)
    if enc in ("gzip", "x-gzip"):
        obj = zlib.decompressobj(16 + zlib.MAX_WBITS)
    elif enc == "deflate":
        # RFC 9110 lets "deflate" be the zlib stream or raw deflate; try the zlib header, fall back to raw.
        obj = zlib.decompressobj()
    else:
        raise BadBody(415, f"unsupported Content-Encoding: {encoding.strip() or enc}")
    try:
        out = obj.decompress(raw, limit + 1)
    except zlib.error:
        if enc != "deflate":
            raise BadBody(400, f"the {enc} request body does not decode") from None
        obj, out = zlib.decompressobj(-zlib.MAX_WBITS), b""
        try:
            out = obj.decompress(raw, limit + 1)
        except zlib.error:
            raise BadBody(400, "the deflate request body does not decode") from None
    if len(out) > limit:
        raise BadBody(413, f"the decompressed request body is larger than {limit >> 20} MiB "
                           "(STRATA_MAX_BODY_MIB raises the limit)")
    return out


class _ChunkedWriter:
    """Wrap a socket `wfile` to emit RFC 9112 chunked transfer encoding for SSE responses (#8121)."""

    def __init__(self, raw):
        self._raw = raw
        self._finished = False

    def write(self, data: bytes) -> int:
        if not data or self._finished:
            return 0
        try:
            self._raw.write(f"{len(data):x}\r\n".encode("ascii") + data + b"\r\n")
        except OSError:
            self._finished = True
            raise
        return len(data)

    def flush(self) -> None:
        if self._finished:
            return
        try:
            self._raw.flush()
        except OSError:
            self._finished = True
            raise

    def finish(self) -> None:
        if self._finished:
            return
        self._finished = True
        self._raw.write(b"0\r\n\r\n")
        self._raw.flush()


def make_handler(svc: Service):
    class Handler(BaseHTTPRequestHandler):
        timeout = PEER_STALL_S
        protocol_version = "HTTP/1.0"                       # non-SSE stays HTTP/1.0; _sse() upgrades per-response to HTTP/1.1 chunked (#8121)

        record = None                                       # #332: this request's monitor record, if kept
        watch_done = None                                   # #430 #431: stops this request's disconnect watcher
        cancel_event = None                                 # active generation owned by this handler
        body_read = False                                   # whether a handler took this request's body
        DRAIN_SECONDS = 5                                   # the longest an unread body is read and dropped

        def log_message(self, fmt, *args):
            pass

        def handle_one_request(self):
            self.answer_started = False
            self._sse_writer = None
            self._raw_wfile = None
            try:
                super().handle_one_request()
            finally:
                if self._sse_writer is not None:
                    try:
                        self._sse_writer.finish()
                    except OSError:
                        pass
                    self.wfile = self._raw_wfile
                    self._sse_writer = None
                    self._raw_wfile = None
                    self.protocol_version = "HTTP/1.0"
            self._drain_body()

        def send_response(self, code, message=None):
            self.answer_started = True                 # a malformed-request answer can only replace one not yet begun
            super().send_response(code, message)

        def _chunked(self) -> bool:
            """#893: a body sent as Transfer-Encoding: chunked (a relay or proxy that does not buffer it).  By RFC 9112
            it wins over a Content-Length."""
            te = self.headers.get("Transfer-Encoding", "") or ""
            return te.split(",")[-1].strip().lower() == "chunked"

        def _read_chunked(self, limit: int, keep: bool = True, deadline: float | None = None) -> bytes:
            """Decode a chunked body: at most `limit` bytes (BadBody 413 beyond it - the size is checked before a chunk
            is read, so a huge announced chunk is never allocated), BadBody 400 for a malformed one.  keep=False reads
            and drops it (the drain); `deadline` (monotonic) ends the read early."""
            parts, total = [], 0
            while True:
                if deadline is not None:
                    wait = deadline - time.monotonic()
                    if wait <= 0:
                        return b"".join(parts)
                    self.connection.settimeout(wait)
                line = self.rfile.readline(1025)
                if not line.endswith(b"\n"):
                    raise BadBody(400, "malformed chunked request body")
                try:
                    size = int(line.split(b";", 1)[0].strip(), 16)
                except ValueError:
                    raise BadBody(400, "malformed chunk size in the request body") from None
                if size < 0:
                    raise BadBody(400, "malformed chunk size in the request body")
                if size == 0:
                    for _ in range(64):                       # the trailers, including the final blank line
                        trailer = self.rfile.readline(8193)
                        if trailer == b"\r\n":
                            return b"".join(parts)
                        if not trailer.endswith(b"\r\n"):
                            raise BadBody(400, "malformed or incomplete chunked request trailers")
                    raise BadBody(400, "too many chunked request trailers")
                total += size
                if total > limit:
                    self.close_connection = True
                    raise BadBody(413, f"the request body is larger than {limit >> 20} MiB")
                left = size
                while left > 0:
                    piece = self.rfile.read(min(left, 1 << 20))
                    if not piece:
                        raise BadBody(400, "the chunked request body ended early")
                    left -= len(piece)
                    if keep:
                        parts.append(piece)
                if self.rfile.read(2) != b"\r\n":
                    raise BadBody(400, "malformed chunked request body")

        def _body(self) -> bytes:
            self.body_read = True
            limit = body_limit()
            enc = self.headers.get("Content-Encoding", "") or ""
            if self._chunked():
                return decompress_body(self._read_chunked(limit), enc, limit)
            try:
                length = int(self.headers.get("Content-Length", 0))
            except ValueError:
                raise BadBody(400, "invalid Content-Length") from None
            if length < 0:
                raise BadBody(400, "invalid Content-Length")
            if length > limit:
                self.close_connection = True               # the body is not read: the connection ends with the answer
                raise BadBody(413, f"the request body is larger than {limit >> 20} MiB "
                                   "(STRATA_MAX_BODY_MIB raises the limit)")
            return decompress_body(self.rfile.read(length), enc, limit)

        def _drain_body(self):
            """An answer sent before the body was read (a 401, a 403, /load, a method with no handler) must not close
            the connection on unread bytes: the close then sends a reset, and a client that sends its body after the
            headers (http.client, urllib, requests) gets a connection error instead of the answer.  So the body is
            read and dropped here, once, after an answer, in pieces so that its size is never held in memory.  What
            has not arrived DRAIN_SECONDS later is left unread: the limit is time, so that a conversation of many
            megabytes, at any speed the client has, still gets its answer."""
            headers = getattr(self, "headers", None)
            if self.body_read or headers is None:
                return
            if self._chunked():
                try:
                    self._read_chunked(body_limit(), keep=False, deadline=time.monotonic() + self.DRAIN_SECONDS)
                except (BadBody, OSError):
                    self.close_connection = True
                return
            try:
                left = int(headers.get("Content-Length", 0))
            except ValueError:
                return
            if left <= 0:
                return
            deadline = time.monotonic() + self.DRAIN_SECONDS
            try:
                while left > 0 and (wait := deadline - time.monotonic()) > 0:
                    self.connection.settimeout(wait)         # a client that never sends what it announced
                    piece = self.rfile.read1(min(left, 1 << 20))   # one socket read: read() would wait for it all
                    if not piece:
                        break
                    left -= len(piece)
            except OSError:
                pass

        def parse_request(self):
            """Without an API key, every request (any method) first passes the Host check: DNS rebinding protection
            (host_allowed).  With a key a rebinding page cannot authenticate, so the check is skipped: tunnels and
            proxies that pass their own name on keep working."""
            if not super().parse_request():
                return False
            host = self.headers.get("Host")
            if svc.api_key or host_allowed(host, svc.host_names, "*" in svc.allowed_hosts):
                return True
            print(f"[strata] refused a request for Host {host!r} from {self.client_address[0]}: not a name this server "
                  f"answers to (add it to \"allowed_hosts\" in the config or STRATA_ALLOWED_HOSTS, or set an API key)",
                  flush=True)
            self._json(403, {"error": {"type": "forbidden", "message":
                             f"Host {host!r} is not allowed (DNS rebinding protection). Reaching Strata under this "
                             f"name on purpose? Add it to \"allowed_hosts\" in the config (strata-<model>.json) or to "
                             f"the STRATA_ALLOWED_HOSTS environment variable, or set an API key (\"api_key\"), which "
                             f"turns this check off"}})
            return False

        def _foreign_page(self, body: bool = True) -> bool:
            """Without an API key, a /v1 POST from a browser page of another site (any site can POST text/plain
            there without a CORS preflight) would burn GPU time: an Origin header must name an allowed page, and
            then the body must be JSON.  No Origin (curl, the SDKs, other servers): any content type, as before.
            The /v1 foreign-Origin rule (owner 11-16, the same contract as the app host's /v1): an Origin header
            that is present but empty is another site too, and GET /v1 goes through the same check (body=False:
            no content type to check)."""
            origin = self.headers.get("Origin")
            if svc.api_key or origin is None:
                return False
            if not origin_allowed(origin, self.headers.get("Host"), svc.host_names,
                                  [*svc.trusted_origins, *svc.cors_origins]):
                print(f"[strata] refused an API request from the web page {origin!r} (no API key; add its host to "
                      f"\"allowed_hosts\" or its origin to \"cors_origins\" in the config)", flush=True)
                self._json(403, {"error": {"type": "forbidden", "message":
                                 f"web pages of {origin} may not use this server without an API key; set \"api_key\", "
                                 f"or add the page's host to \"allowed_hosts\" (or its origin to \"cors_origins\") "
                                 f"in the config"}})
                return True
            if body and not self.headers.get("Content-Type", "").startswith("application/json"):
                self._json(415, {"error": {"message": "send application/json"}})
                return True
            return False

        def end_headers(self):
            # HTTP/1.0 without keep-alive: the server closes the connection after every response.  Say so, or a
            # client that pools connections (.NET's SocketsHttpHandler) can put its next request on this socket
            # before the close reaches it, and that request fails with "response ended prematurely" without the
            # server ever reading it (a .NET agent app, 2026-10-03: 25 of ~1000 requests, 1-24 ms after the previous answer).
            self.send_header("Connection", "close")
            super().end_headers()

        def _watch_client(self, cancel: threading.Event) -> None:
            """#430 #431: cancel the request as soon as its client hangs up.  A non-streamed request writes nothing
            until it ends, and a streamed one only a keep-alive per prompt chunk (and the first write after a hang-up
            usually still succeeds), so a dropped request kept the engine busy until its answer or the whole prompt
            was done.  Every 0.5 s: the socket readable with nothing to read (EOF) means the client closed it.  A
            request is HTTP/1.0 and fully read here, so no later bytes are expected - data is not a hang-up."""
            done = self.watch_done = threading.Event()
            self.cancel_event = cancel
            # #5004 (the config's "api_keys"): carry the key this request arrived on to Service.run(), where the
            # per-key limits count it.  Every inference path watches its cancel Event right after creating it.
            cancel._strata_key = getattr(self, "key_id", None)
            with svc.status_lock:
                svc.active_cancels.add(cancel)
            sock = self.connection

            def watch():
                while not done.wait(0.5) and not cancel.is_set():
                    try:
                        readable, _, _ = select.select([sock], [], [], 0)
                        gone = bool(readable) and sock.recv(1, socket.MSG_PEEK) == b""
                    except (ConnectionError, TimeoutError):
                        gone = True
                    except (OSError, ValueError):            # the socket was closed here: the request has ended
                        return
                    if gone and not done.is_set():
                        self._note(outcome="disconnected")
                        svc.note_client_disconnect(cancel, "the client closed its connection (seen by the 0.5 s watcher)")
                        return

            threading.Thread(target=watch, daemon=True, name="strata-client-watch").start()

        def _note(self, **values):
            """#332: what the monitor shows about this request (nothing when the monitor is off)."""
            if self.record is not None:
                with svc.status_lock:
                    self.record.update(values)

        def _cors(self):
            """#321: CORS headers for an API path (/v1/*) and an origin the config lists in cors_origins - nothing
            otherwise, so a browser keeps every other page away from the API, /settings, /unload and the MCP tools."""
            if not svc.cors_origins or not self.path.split("?")[0].startswith("/v1/"):
                return
            origin = (self.headers.get("Origin") or "").rstrip("/")
            if "*" in svc.cors_origins:
                allow = "*"
            elif origin and origin in svc.cors_origins:
                allow = origin
                self.send_header("Vary", "Origin")
            else:
                return
            self.send_header("Access-Control-Allow-Origin", allow)
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            # the headers the preflight asks for (SDKs add their own; "*" does not cover Authorization)
            asked = self.headers.get("Access-Control-Request-Headers")
            self.send_header("Access-Control-Allow-Headers",
                             asked or "Authorization, Content-Type, x-api-key, anthropic-version, anthropic-beta")
            self.send_header("Access-Control-Max-Age", "600")

        def do_OPTIONS(self):
            # a CORS preflight: no credentials come with it, so no API key; the headers only for cors_origins
            self.send_response(204)
            self._cors()
            self.send_header("Content-Length", "0")
            self.end_headers()

        def _json(self, code, obj, headers=None, retry_after=None):
            path = self.path.split("?")[0].rstrip("/")
            if code >= 400 and isinstance(obj.get("error"), dict) and \
                    V1_V1_ALIASES.get(path, path) in ("/v1/messages", "/v1/messages/count_tokens"):
                # Anthropic's error shape: @ai-sdk/anthropic drops the message of a body without the top-level type
                request_id = "req_" + (self.record["id"] if self.record is not None else uuid.uuid4().hex[:12])
                error = {**obj["error"], "type": anthropic_error_type(code, obj["error"].get("type"))}
                obj = {"type": "error", **obj, "error": error, "request_id": request_id}
                headers = {**(headers or {}), "request-id": request_id}
            body = json.dumps(obj, ensure_ascii=False).encode()
            if self.record is not None:
                if len(body) > 1_048_576:
                    raw = body[:1_048_576].decode("utf-8", errors="replace")
                    resp_text, resp_truncated = raw[:262144], True
                else:
                    resp_text, resp_truncated = svc._bounded_pretty_json(obj)
                with svc.status_lock:
                    self.record["http_status"] = code
                    self.record.update(response=resp_text, response_truncated=resp_truncated)
                    for key in ("error", "usage", "timings"):
                        if key in obj:
                            self.record[key] = obj[key]
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            for k, v in (headers or {}).items():
                self.send_header(k, str(v))
            if retry_after is not None:
                self.send_header("Retry-After", str(retry_after))
            self._cors()
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _authorized(self) -> bool:
            self.key_id = None                             # #5004: which configured key this request came with (None = keyless)
            if not svc.api_key:
                return True
            for given in bearer_or_api_keys(self.headers):
                hit = matched_key(given, svc.api_key)
                if hit is not None:
                    self.key_id = hit                      # #5004: the per-key limits count this request against it
                    return True
            self._json(401, {"error": {"type": "authentication_error", "message": "missing or wrong API key"}})
            return False

        def _authorized_telemetry(self) -> bool:
            if not svc.api_key and not svc.telemetry_key:
                return True
            for given in bearer_or_api_keys(self.headers):
                if (svc.api_key and key_matches(given, svc.api_key)) or \
                        (svc.telemetry_key and key_matches(given, svc.telemetry_key)):
                    return True
            self._json(401, {"error": {"type": "authentication_error", "message": "missing or wrong telemetry key"}})
            return False

        def do_GET(self):
            path = self.path.split("?")[0].rstrip("/")
            if path.startswith("/v1/") and self._foreign_page(body=False):
                return
            if path.startswith("/tool-media/"):
                if not self._authorized():
                    return
                name = path[len("/tool-media/"):]
                hub = svc.mcp
                if not re.fullmatch(r"[0-9a-f]{64}\.(png|jpg|webp)", name) or not hub or not hub.media_dir:
                    self._json(404, {"error": {"message": "not found"}})
                    return
                file = Path(hub.media_dir) / name
                if not file.is_file():
                    self._json(404, {"error": {"message": "not found"}})
                    return
                body = file.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", {".png": "image/png", ".jpg": "image/jpeg", ".webp": "image/webp"}[file.suffix])
                self.send_header("Content-Length", str(len(body)))
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("Cache-Control", "private, max-age=86400")
                self.send_header("Cross-Origin-Resource-Policy", "same-origin")
                self.end_headers()
                self.wfile.write(body)
                return
            if path.startswith("/fonts/"):
                # the web app's font (Outfit, OFL: serve/web/fonts); the page falls back to the system font
                name = path[len("/fonts/"):]
                f = ROOT / "serve" / "web" / "fonts" / name
                if "/" in name or "\\" in name or not name.endswith(".woff2") or not f.is_file():
                    self._json(404, {"error": {"message": "not found"}})
                    return
                body = f.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "font/woff2")
                self.send_header("Cache-Control", "max-age=86400")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            sub = web_subtree_file(path)
            if path.startswith(("/web/locales/", "/web/vendor/")):
                # the page's translations (serve/web/locales/<lang>.json) and the vendored KaTeX (serve/web/vendor):
                # only whitelisted names and types, never a path out of those folders
                if sub is None:
                    self._json(404, {"error": {"message": "not found"}})
                    return
                body = sub[0].read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", sub[1])
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if path.startswith("/web/"):
                # the web app's own files (serve/web): styles, script, icon sprite - same origin, no CDN
                name = path[len("/web/"):]
                types = {".css": "text/css; charset=utf-8", ".js": "text/javascript; charset=utf-8",
                         ".svg": "image/svg+xml"}
                f = ROOT / "serve" / "web" / name
                ext = os.path.splitext(name)[1]
                if "/" in name or "\\" in name or ext not in types or not f.is_file():
                    self._json(404, {"error": {"message": "not found"}})
                    return
                body = f.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", types[ext])
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if path == "/metrics/prometheus":
                if self._authorized():
                    body = svc.prometheus().encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                return
            if path == "/metrics":
                from serve import prometheus
                if prometheus.wants_prometheus(self.headers.get("Accept", ""), urlsplit(self.path).query):
                    if self._authorized():   # a scraper: the text format, vLLM's names (serve/prometheus.py)
                        body = prometheus.render(svc.metrics(), svc.latencies.snapshot()).encode()
                        self.send_response(200)
                        self.send_header("Content-Type", prometheus.CONTENT_TYPE)
                        self.send_header("Content-Length", str(len(body)))
                        self.end_headers()
                        self.wfile.write(body)
                    return
                if self._authorized():
                    # the last 12 requests; `?requests=all` every one kept (the Monitor's "Show all", issue #35)
                    self._json(200, svc.metrics(all_requests="requests=all" in self.path))
                return
            if path == "/v1/telemetry":
                if self._authorized_telemetry():
                    from strata_cli.client import normalize_legacy
                    snapshot = normalize_legacy(svc.metrics(), svc.v1_status())
                    snapshot["source"] = "server-v1"
                    snapshot["work"]["slots_requested"] = getattr(svc, "requested_slots", None)
                    # Keep /metrics' established slot shape intact; enrich only this versioned contract.
                    replica_engines = (getattr(svc.engine, "engines", None)
                                       if hasattr(svc.engine, "replica_view") else None)
                    if replica_engines:
                        groups, live_slots, replica_by_slot = [], [], []
                        group_base = 0
                        all_batched = True
                        for replica, child in enumerate(replica_engines):
                            count = int(getattr(child, "batch", 0) or 0)
                            all_batched = all_batched and count > 0
                            count = max(1, count)
                            child_groups = getattr(child, "slot_group", [])
                            child_live = getattr(child, "slot_live", [])
                            for local in range(count):
                                group = child_groups[local] if local < len(child_groups) else None
                                groups.append(group_base + group if type(group) is int and group >= 0 else None)
                                live_slots.append(child_live[local] if local < len(child_live) else None)
                                replica_by_slot.append(replica)
                            group_base += int(getattr(child, "slot_groups", 0) or 0)
                        snapshot["work"]["groups"] = group_base if all_batched and group_base > 0 else None
                    else:
                        groups = getattr(svc.engine, "slot_group", [])
                        live_slots = getattr(svc.engine, "slot_live", [])
                        replica_by_slot = []
                    for slot in snapshot["work"]["slots"]:
                        i = slot.get("slot")
                        if type(i) is int and 0 <= i < len(groups):
                            slot["group"] = groups[i]
                        if type(i) is int and 0 <= i < len(replica_by_slot):
                            slot["replica"] = replica_by_slot[i]
                        if type(i) is int and 0 <= i < len(live_slots) and live_slots[i]:
                            slot["request_id"] = live_slots[i].get("request_id")
                    slot_by_id = {slot.get("request_id"): slot for slot in snapshot["work"]["slots"]
                                  if slot.get("request_id")}
                    with svc.status_lock:
                        active = list(svc.terminal_requests.values())
                        snapshot["activity"] = {"last_seq": svc.terminal_event_seq,
                                                "events": list(svc.terminal_events)[-32:]}
                        draining = svc.draining
                        admission_reserved = svc.admission_reserved
                        admission_rejected = svc.admission_rejected
                        queue_timeouts = svc.queue_timeouts
                        client_disconnect_cancels = svc.client_disconnect_cancels
                        in_flight_tokens = (sum(max(0, int(st.get("generated") or 0))
                                                for st, _ in svc.live_reqs.values())
                                            if svc.live_reqs else
                                            max(0, int(svc.status.get("generated") or 0))
                                            if svc.status.get("busy") else 0)
                        output_counter = int(svc.totals.get("output_tokens") or 0) + in_flight_tokens
                    snapshot["instance"]["id"] = svc.instance_id
                    snapshot["instance"]["state"] = "draining" if draining else "ready"
                    if getattr(svc, "launch_attestation", None) is not None:
                        snapshot["instance"]["launch_attestation"] = svc.launch_attestation
                    snapshot["rates"]["output_tokens_server_counter"] = output_counter
                    snapshot["work"]["requests_omitted"] = max(0, len(active) - 50)
                    snapshot["work"].update(max_queue=svc.max_queue, queue_timeout_s=svc.queue_timeout_s,
                                            queue_timeouts=queue_timeouts,
                                            client_disconnect_cancels=client_disconnect_cancels,
                                            admission_limit=svc.admission_limit(),
                                            admission_reserved=admission_reserved,
                                            admission_rejected=admission_rejected,
                                            oldest_queue_s=max((max(0, time.time() - row["queued_at"])
                                                                for row in active if row["state"] in ("queued", "waiting")),
                                                               default=0))
                    snapshot["work"]["requests"] = [
                        {**row, "state": slot_by_id[row["id"]]["state"] if row["id"] in slot_by_id else row["state"],
                         "slot": slot_by_id[row["id"]]["slot"] if row["id"] in slot_by_id else None,
                         "group": slot_by_id[row["id"]]["group"] if row["id"] in slot_by_id else None,
                         "replica": slot_by_id[row["id"]]["replica"] if row["id"] in slot_by_id else row.get("replica"),
                         "generated": slot_by_id[row["id"]].get("generated") if row["id"] in slot_by_id else None,
                         "prompt_read": slot_by_id[row["id"]].get("prompt_read") if row["id"] in slot_by_id else None}
                        for row in active[:50]]
                    snapshot["quality"]["request_correlation"] = "reported"
                    batch_sample = (getattr(svc.engine, "terminal_batch_sample", None)
                                    if svc.loaded() and not replica_engines else None)
                    if replica_engines:
                        replica_batches = []
                        for replica, child in enumerate(replica_engines[:16]):
                            row = {"replica": replica}
                            sample = (getattr(child, "terminal_batch_sample", None)
                                      if child.alive() else None)
                            if sample:
                                row.update(batch_sample_windows=sample["windows"],
                                           batch_sample_rows=sample["processed_rows"],
                                           batch_sample_active_rows=sample["active_rows"],
                                           batch_sample_span_s=sample["elapsed_ms"] / 1000.0,
                                           batch_sample_age_s=max(0.0, time.monotonic() -
                                                                  sample["observed_monotonic"]))
                            replica_batches.append(row)
                        snapshot["work"]["replica_batches"] = replica_batches
                    if batch_sample:
                        windows = batch_sample["windows"]
                        snapshot["work"].update(effective_rows_window=batch_sample["processed_rows"] / windows,
                                                batch_active_rows_window=batch_sample["active_rows"] / windows,
                                                batch_sample_windows=windows,
                                                batch_sample_rows=batch_sample["processed_rows"],
                                                batch_sample_active_rows=batch_sample["active_rows"],
                                                batch_sample_span_s=batch_sample["elapsed_ms"] / 1000.0,
                                                batch_sample_age_s=max(0.0, time.monotonic() -
                                                                       batch_sample["observed_monotonic"]))
                        snapshot["quality"]["batch_window_rows"] = "measured"
                        snapshot["quality"]["batch_window_source"] = "engine_bstat"
                    stage_sample = (getattr(svc.engine, "terminal_stage_sample", None)
                                    if svc.loaded() and not replica_engines else None)
                    if replica_engines:
                        replica_stage_samples = []
                        for replica, child in enumerate(replica_engines[:16]):
                            row = {"replica": replica}
                            sample = (getattr(child, "terminal_stage_sample", None)
                                      if child.alive() else None)
                            if sample:
                                row.update(stage_sample_elapsed_us=sample["elapsed_us"],
                                           stage_in_flight_us=sample["in_flight_us"],
                                           stage_sample_age_s=max(0.0, time.monotonic() -
                                                                  sample["observed_monotonic"]))
                            replica_stage_samples.append(row)
                        snapshot["work"]["replica_stage_samples"] = replica_stage_samples
                    if stage_sample:
                        snapshot["work"].update(stage_sample_elapsed_us=stage_sample["elapsed_us"],
                                                stage_in_flight_us=stage_sample["in_flight_us"],
                                                stage_sample_age_s=max(0.0, time.monotonic() -
                                                                       stage_sample["observed_monotonic"]))
                        snapshot["quality"]["stage_in_flight_source"] = "engine_pstat_host_span"
                    indices = list(getattr(svc, "gpu_indices", []) or [])
                    visibility = list(getattr(svc, "terminal_visibility_order", []) or [])
                    reported = (list(getattr(svc.engine, "terminal_stages", []) or [])
                                if svc.loaded() and not replica_engines else [])
                    stages = [{**stage, "device_index":
                               visibility[stage["engine_ordinal"]]
                               if stage["engine_ordinal"] < len(visibility) else None}
                              for stage in reported]
                    snapshot["topology"]["selected_devices"] = indices if replica_engines else visibility or indices
                    replica_devices = getattr(svc, "replica_gpu_groups", []) if replica_engines else []
                    snapshot["topology"]["replica_devices"] = [
                        {"replica": i, "devices": list(devices)}
                        for i, devices in enumerate(replica_devices[:16])]
                    replica_stages = []
                    for replica, child in enumerate((replica_engines or [])[:16]):
                        child_reported = (list(getattr(child, "terminal_stages", []) or [])
                                          if child.alive() else [])
                        spawn = getattr(child, "spawn", None)
                        child_env = spawn[4] if isinstance(spawn, tuple) and len(spawn) > 4 else None
                        child_visibility = visible_device_order(child_env, getattr(svc, "backend", None))
                        configured_cards = (set(replica_devices[replica])
                                            if replica < len(replica_devices) else set())
                        child_stages = []
                        for stage in child_reported:
                            ordinal = stage["engine_ordinal"]
                            card = (child_visibility[ordinal]
                                    if type(ordinal) is int and 0 <= ordinal < len(child_visibility) else None)
                            child_stages.append({**stage, "device_index": card if card in configured_cards else None})
                        replica_stages.append({"replica": replica, "stages": child_stages})
                    snapshot["topology"]["replica_stages"] = replica_stages
                    snapshot["topology"]["mode"] = ("layer split (engine reported)" if stages else
                                                     getattr(svc, "terminal_topology_mode", None))
                    snapshot["topology"]["configured_split"] = getattr(svc, "terminal_configured_split", None)
                    snapshot["topology"]["stages"] = stages
                    snapshot["topology"]["resolved"] = bool(stages) and all(
                        stage["device_index"] is not None for stage in stages)
                    snapshot["topology"]["source"] = "engine_start_log" if stages else None
                    snapshot["quality"]["placement"] = ("reported" if snapshot["topology"]["resolved"] else
                                                         "partial" if stages else "unavailable")
                    present = {d.get("index") for d in snapshot["devices"]}
                    for index in indices:
                        if index not in present:
                            snapshot["devices"].append({"index": index, "name": None, "mem_used": None,
                                                        "mem_total": None, "util": None, "temp": None, "power": None})
                    self._json(200, snapshot)
                return
            if path == "/api/requests" and svc.api_monitor:
                if self._authorized():
                    request_id = parse_qs(urlsplit(self.path).query).get("id", [None])[0]
                    records = svc.request_records(request_id)
                    self._json(404 if records is None else 200,
                               {"error": {"message": "request no longer retained"}} if records is None else
                               records if request_id else {"requests": records, "retention": 100, "persistent": False,
                                                          "loaded": svc.loaded(), "auto_load": hasattr(svc.engine, "restart")})
                return
            if path == "/api/expert-heat":                   # #5723: the web page's Experts view (serve/expert_heat.py)
                if self._authorized():
                    try:
                        cfg = runconfig.load(svc.config_path) if svc.config_path else None
                    except (OSError, ValueError):
                        cfg = None
                    self._json(*expert_heat.view(cfg))
                return
            if path == "/settings":
                if self._authorized():
                    self._json(200, {"shared": bool(svc.shared), "defaults": svc.shared})
                return
            if path == "/config":                            # #564: the Settings view's keys of the run config
                if self._authorized():
                    self._config_get()
                return
            if path == "/mcp":
                # the MCP servers, their state and tools (the web app's switch and Monitor card)
                if self._authorized():
                    self._json(200, svc.mcp.status() if svc.mcp else {"servers": [], "tools": 0})
                return
            if path == "" or (path == "/api-monitor" and svc.api_monitor):
                body = (ROOT / "serve" / "web" / ("monitor.html" if path else "index.html")).read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                if not path:
                    # the chat's svg/html preview is a sandboxed frame; this keeps it from navigating away to a web page
                    # (a link or <meta refresh> inside a model's html), which no sandbox flag does (serve/web/preview.js)
                    self.send_header("Content-Security-Policy", PAGE_CSP)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif path in ("/health", "/api/health"):
                body = {"status": "ok", "max_context": svc.reported_ctx(), "model": svc.model,
                        "family": svc.family,
                        "images": svc.has_vision(), "api_key": bool(svc.api_key),
                        "image_generation": svc.images is not None,
                        "loaded": svc.loaded(), "service": "strata"}
                if getattr(svc.template, "hy4_efforts", ()):
                    body["reasoning_efforts"] = list(svc.template.hy4_efforts)
                self._json(200, body)
            elif path.startswith("/v1/images/files/"):
                # response_format url: the name (32 random hex digits) is the access, as an OpenAI image URL is
                f = svc.images.file(path[len("/v1/images/files/"):]) if svc.images is not None else None
                if f is None:
                    self._json(404, {"error": {"message": "not found (the server keeps the newest images only)"}})
                    return
                body = f.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "image/png")
                self.send_header("Cache-Control", "private, max-age=86400")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif path == "/status":
                if not self._authorized():                  # #212: it shows the end of the last answer
                    return
                with svc.status_lock:
                    s = dict(svc.status)
                now = time.time()
                if s.get("busy"):
                    s["elapsed_s"] = round(now - s["started"], 1)
                    if s.get("first_token"):
                        s["tokens_per_s"] = round(svc._tok_s(), 1)
                        s["tokens_per_s_mean"] = round(svc._tok_s_mean(), 1)
                for k in ("started", "first_token", "caller"):
                    s.pop(k, None)
                if svc.key_limits is not None:      # #5004: what each api_keys entry holds right now (names, never keys)
                    s["api_keys"] = svc.key_limits.snapshot()
                self._json(200, s)
            elif path in ("/v1/models", "/models") or path.startswith(("/v1/models/", "/models/")):
                if self._authorized():
                    loaded = svc.loaded()
                    ctx = svc.reported_ctx()
                    created = int(getattr(svc, "started_at", 0) or time.time())
                    cap = svc.output_cap()
                    # #6402: the answer cap under the names clients already look for: OpenAI-shaped tools read
                    # `limit.output` (with `limit.context` beside it), llama-swap's readers read
                    # meta.llamaswap.max_output_tokens.  Without them a client guesses (1,024, 32k, or its own default)
                    # the context size under the names other APIs use too (vLLM's max_model_len, OpenRouter's
                    # context_length), so a client that sizes its window from /v1/models reads it
                    model = {"id": svc.model, "object": "model", "created": created, "owned_by": "strata",
                             "status": {"value": "loaded"},
                             "max_model_len": ctx, "context_length": ctx, "max_context_length": ctx,
                             "limit": {"context": ctx, "output": cap},
                             "meta": {"n_ctx": ctx, "llamaswap": {"max_output_tokens": cap}},
                             "architecture": {"input_modalities": ["text", "image"] if svc.has_vision() else ["text"],
                                              "output_modalities": ["text"]}}
                    if not loaded and (svc.idle_unload_s or getattr(svc.engine, "unloaded", False)):
                        model["status"] = {"value": "unloaded"}   # like llama-server's router: listed, loads on use
                        loaded = True
                    if svc.aliases:                       # #297: the aliases, and each one listed under its own id
                        model["aliases"] = list(svc.aliases)
                    data = [model, *({**model, "id": x, "alias_of": svc.model} for x in svc.aliases)]
                    data = data if loaded else []
                    if svc.images is not None:            # the image model: POST /v1/images/generations
                        data.append({"id": svc.images.model, "object": "model", "created": created, "owned_by": "strata",
                                     "status": {"value": "loaded"},
                                     "architecture": {"input_modalities": ["text"], "output_modalities": ["image"]}})
                    if path in ("/v1/models", "/models"):
                        self._json(200, {"object": "list", "data": data})
                    else:                                 # #5460: GET /v1/models/{model_id} (OpenAI model retrieve)
                        head = "/v1/models/" if path.startswith("/v1/models/") else "/models/"
                        asked = unquote(path[len(head):])
                        item = next((m for m in data if m["id"] == asked), None)
                        if item is None:
                            self._json(404, {"error": {"message": f"The model '{asked}' does not exist",
                                                       "type": "invalid_request_error", "param": "model",
                                                       "code": "model_not_found"}})
                        else:
                            self._json(200, item)
            elif path == "/props":
                if self._authorized():
                    self._props()
            elif path == "/slots":
                if self._authorized():
                    loaded = not hasattr(svc.engine, "alive") or svc.engine.alive()
                    with svc.status_lock:
                        busy = bool(svc.status.get("busy"))
                        # llama.cpp's name for what the slot's context holds: the running request's prompt size,
                        # kept after it ends (the conversation cache carries it on).  A front-end's context meter
                        # divides it by n_ctx; without the key it reads 0 % against Strata forever (#562).
                        in_use = int(svc.status.get("prompt_tokens") or 0)
                    if getattr(svc.engine, "batch", 0) and hasattr(svc.engine, "slots_view"):
                        # --batch: one entry per slot (the same view /metrics has), not one for the whole engine
                        n_ctx = svc.reported_ctx()
                        slots = [{"id": s["slot"], "n_ctx": n_ctx, "is_processing": s["state"] != "idle",
                                  "n_prompt_tokens": int(s.get("prompt_tokens") or s.get("held_tokens") or 0)}
                                 for s in svc.engine.slots_view()]
                    else:
                        slots = [{"id": 0, "n_ctx": svc.reported_ctx(), "is_processing": busy,
                                  "n_prompt_tokens": in_use}]
                    self._json(200, slots if loaded else [])
            elif path == "/v1/status":
                if self._authorized():
                    self._json(200, svc.v1_status())
            elif path == "/v1/mongrelkv/pages":
                if self._authorized():
                    if not svc.mongrelkv_policy.enabled:
                        self._json(400, {"error": {"type": "invalid_request_error", "code": "security_violation",
                                                   "message": "MongrelKV is disabled; start Strata with --enable-mongrel-kv-dir"}})
                    else:
                        qs = parse_qs(urlsplit(self.path).query)
                        tenant = (qs.get("tenant_id") or qs.get("tenant") or [self.headers.get("X-MongrelKV-Tenant") or "default"])[0]
                        self._json(200, {"tenant_id": tenant, "pages": svc.mongrelkv_store.list_for_tenant(tenant)})
            else:
                self._json(404, {"error": {"message": "not found"}})

        def do_PUT(self):
            if not self._authorized():
                return
            path = self.path.split("?")[0].rstrip("/")
            if path.startswith("/v1/") and self._foreign_page():
                return
            if path == "/v1/mongrelkv/pages":
                if not svc.mongrelkv_policy.enabled or not svc.mongrelkv_policy.allow_inline_pages:
                    self._json(400, {"error": {"type": "invalid_request_error", "code": "security_violation",
                                               "message": "MongrelKV page uploads are disabled; start Strata with --enable-mongrel-kv-dir and --mongrel-kv-allow-inline"}})
                    return
                if svc.mongrelkv_policy.manifest_required:
                    self._json(400, {"error": {"type": "invalid_request_error", "code": "security_violation",
                                               "message": "MongrelKV page uploads lack verified sidecar manifest provenance required by security policy"}})
                    return
                try:
                    cap = min(svc.mongrelkv_policy.max_inline_bytes, mongrelkv_srv.MAX_PAGE_BYTES)
                    raw_ = self._body()
                    qs = parse_qs(urlsplit(self.path).query)
                    ctype = (self.headers.get("Content-Type") or "").lower()
                    if "application/json" in ctype:
                        payload = json.loads(raw_ or b"{}")
                        if not isinstance(payload, dict):
                            raise mongrelkv_srv.MongrelKVRequestError("JSON body must be an object")
                        tenant = payload.get("tenant_id", "default")
                        handle = payload.get("handle", "")
                        b64_s = payload.get("blob_b64") or payload.get("page_b64") or ""
                        if not isinstance(b64_s, str) or not b64_s:
                            raise mongrelkv_srv.MongrelKVRequestError("blob_b64 must be a non-empty base64 string")
                        if (len(b64_s) // 4) * 3 > cap + 3:
                            raise mongrelkv_srv.MongrelKVRequestError(
                                "blob_b64 exceeds maximum inline byte limit", code="capacity_exceeded"
                            )
                        try:
                            blob = base64.b64decode(b64_s, validate=True)
                        except Exception:
                            raise mongrelkv_srv.MongrelKVRequestError("invalid base64 in blob_b64") from None
                        exp_crc = payload.get("crc32")
                        exp_sha = payload.get("sha256")
                    else:
                        tenant = (qs.get("tenant_id") or qs.get("tenant") or [self.headers.get("X-MongrelKV-Tenant") or "default"])[0]
                        handle = (qs.get("handle") or [self.headers.get("X-MongrelKV-Handle") or ""])[0]
                        exp_crc = (qs.get("crc32") or [None])[0]
                        exp_sha = (qs.get("sha256") or [None])[0]
                        blob = raw_
                    if not blob or len(blob) > cap:
                        raise mongrelkv_srv.MongrelKVRequestError(
                            f"page blob empty or exceeds maximum inline byte limit ({cap} bytes)",
                            code="capacity_exceeded",
                        )
                    status_code, stored = svc.mongrelkv_store.put(
                        tenant_id=tenant, handle=handle, blob=blob,
                        expected_crc32=exp_crc, expected_sha256=exp_sha,
                        max_page_bytes=cap,
                    )
                    self._json(status_code, {
                        "handle": stored.handle, "tenant_id": stored.tenant_id,
                        "format": stored.page_format, "sha256": stored.sha256,
                        "crc32": f"{stored.crc32:08x}", "bytes": len(stored.blob),
                        "n_tokens": stored.n_tokens, "n_layers": stored.n_layers,
                    })
                except mongrelkv_srv.MongrelKVRequestError as e:
                    self._json(e.status, {"error": {"type": "invalid_request_error", "code": e.code, "message": str(e)}})
                except (BadBody, ValueError) as e:
                    self._json(getattr(e, "status", 400), {"error": {"type": "invalid_request_error", "message": str(e)}})
                return
            self._json(404, {"error": {"message": "not found"}})

        def do_DELETE(self):
            if not self._authorized():
                return
            path = self.path.split("?")[0].rstrip("/")
            if path.startswith("/v1/") and self._foreign_page(body=False):
                return
            if path.startswith("/v1/mongrelkv/pages/"):
                if not svc.mongrelkv_policy.enabled:
                    self._json(400, {"error": {"type": "invalid_request_error", "code": "security_violation",
                                               "message": "MongrelKV is disabled; start Strata with --enable-mongrel-kv-dir"}})
                    return
                qs = parse_qs(urlsplit(self.path).query)
                tenant = (qs.get("tenant_id") or qs.get("tenant") or [self.headers.get("X-MongrelKV-Tenant") or "default"])[0]
                handle = unquote(path.removeprefix("/v1/mongrelkv/pages/"))
                if svc.mongrelkv_store.erase(tenant, handle):
                    self._json(200, {"deleted": True, "handle": handle})
                else:
                    self._json(404, {"error": {"message": "page handle not found"}})
                return
            self._json(404, {"error": {"message": "not found"}})

        def do_POST(self):
            try:
                self._post()
            except BadBody as e:                              # #893: a malformed or oversized chunked body
                self._json(e.status, {"error": {"type": "invalid_request_error", "message": str(e)}})

        def _post(self):
            if not self._authorized():
                return
            path = self.path.split("?")[0].rstrip("/")   # issue #55: Claude Code posts /v1/messages?beta=true
            path = V1_V1_ALIASES.get(path, path)         # an Anthropic client given ".../v1" as its base posts /v1/v1/messages
            if (path.startswith("/v1/") or path == "/completion") and self._foreign_page():
                return
            if path == "/settings":
                self._settings()
                return
            if path == "/config":
                self._config_post()
                return
            if path in ("/unload", "/load") and not self._control_body():
                return
            # JSON from Strata's own page only, as /settings: else a plain form POST from any site unloads the model
            if path in ("/unload", "/load") and not self._own_page("the model can be loaded or unloaded"):
                return
            # the same for the slot files: else any site could overwrite a saved conversation or replace the live one
            if path.startswith("/slots/") and not self._own_page("conversations can be saved or restored"):
                return
            if path == "/unload":                            # give the GPU back now (between requests)
                try:
                    wait_s = unload_wait(parse_qs(urlsplit(self.path).query).get("wait", [None])[0],
                                         svc.UNLOAD_WAIT_S)
                    r = svc.unload_waiting(wait_s) if wait_s else svc.unload()
                except EngineStuck as e:
                    self._json(503, {"error": {"type": "server_error", "message": str(e)}})
                    return
                self._json(409 if r == "busy" else 200, {"status": r})
                return
            if path == "/load":                              # load now, e.g. ahead of a request
                try:
                    svc.load()
                    self._json(200, {"status": "loaded"})
                except (GpuBusy, EngineStarting) as e:
                    ra = getattr(e, "retry_after", None)
                    self._json(503, {"error": {"type": "server_error", "message": str(e)}},
                               headers={"Retry-After": int(ra)} if ra else None)
                except EngineDied as e:                      # #2497: a program that cannot start (or died at READY)
                    self._json(503, {"error": {"type": "server_error", "message": died_note(e)}})
                except EngineStuck as e:                     # is a 503 with the reason, as on the request routes,
                    self._json(503, {"error": {"type": "server_error", "message": str(e)}})   # not a dropped connection
                return
            reserved = False
            try:
                if path in ("/completion", "/v1/chat/completions", "/v1/completions", "/v1/messages", "/v1/responses"):
                    reserved = svc.reserve_inference()
                    if reserved is None:
                        error = {"type": "server_error", "code": "server_draining",
                                 "message": "this instance is draining; retry against the next instance"}
                        body = responses_error_body(error["message"], "server_error", code=error["code"]) \
                            if path == "/v1/responses" else {"error": error}
                        self._json(503, body, retry_after=1)
                        return
                    if not reserved:
                        error = {"type": "rate_limit_error", "code": "admission_full",
                                 "message": "the inference admission limit is full; retry later"}
                        body = responses_error_body(error["message"], "server_error", code=error["code"]) \
                            if path == "/v1/responses" else {"error": error}
                        self._json(429, body, retry_after=1)
                        return
                req = loads_body(self._body())
                if path.startswith("/v1/responses/"):        # retrieve/delete/cancel/compact: nothing is stored
                    self._json(404, responses_error_body("this server keeps no responses (stateless); send the "
                                                         "whole conversation to POST /v1/responses", code="not_found"))
                    return
                if path in ("/v1/load", "/v1/unload"):
                    if not self._own_page("the model can be loaded or unloaded"):
                        return
                    if req.get("model") not in (None, svc.model):
                        self._json(404, {"error": {"message": "model not found"}})
                        return
                    if path == "/v1/unload":
                        wait_s = unload_wait(parse_qs(urlsplit(self.path).query).get("wait", [None])[0],
                                             svc.UNLOAD_WAIT_S)
                        result = svc.unload_waiting(wait_s) if wait_s else svc.unload()
                        if result == "busy":
                            raise ModelBusy("a request is running or queued")
                    else:
                        if not svc.fifo.acquire(blocking=False):
                            raise ModelBusy("a request is running or queued")
                        try:
                            with svc.status_lock:
                                if svc.status.get("busy") or svc.status.get("queued"):
                                    raise ModelBusy("a request is running or queued")
                            svc.ensure_loaded()
                            svc.last_request_at = time.time()
                        finally:
                            svc.fifo.release()
                        result = "loaded"
                    self._json(200, {"status": result, **svc.v1_status()})
                    return
                if path == "/v1/vram":                       # #533: give VRAM back to other programs, or take it
                    if not self._own_page("the VRAM reserve can be changed"):
                        return
                    r = req.get("reserve_mib")
                    d = req.get("device")                     # per-GPU (#533): free only this CUDA card; null/absent: every card.
                    if r is not None and (isinstance(r, bool) or not isinstance(r, int) or r < 0):
                        raise ValueError("reserve_mib: a whole number of MiB (0 or more), or null for the start's")
                    if d is not None and (isinstance(d, bool) or not isinstance(d, int) or d < 0):
                        raise ValueError("device: a CUDA device index (0 or more), or null for every card")
                    if d is not None and r is None:
                        raise ValueError("device needs an explicit reserve_mib to free")
                    try:
                        self._json(200, svc.vram(r, d))
                    except EngineDied as e:
                        self._json(503, {"error": {"type": "server_error", "message": str(e)}})
                    return
                if path in ("/v1/chat/completions", "/v1/completions", "/v1/messages", "/v1/responses"):
                    check_model = getattr(svc, "check_model", None)
                    if callable(check_model):
                        model_err = check_model(req)
                        if model_err is not None:
                            self._json(404, responses_error_body(model_err["message"], "invalid_request_error",
                                                                 code="model_not_found")
                                       if path == "/v1/responses" else {"error": model_err})
                            return
                if path in ("/completion", "/v1/chat/completions", "/v1/completions", "/v1/messages", "/v1/responses"):
                    self.record = svc.begin_request(path, req)
                    rt = getattr(svc, "request_trace", None)
                    try:
                        from serve.caller import identify_caller
                        srv_port = getattr(getattr(self, "server", None), "server_port", 0) or 0
                        if rt is not None:
                            rt.caller = identify_caller(
                                self.headers, self.client_address, srv_port, path, req,
                                detail=svc.caller_detail, proc_lookup=getattr(svc, "caller_proc", False),
                            )
                    except Exception:
                        if rt is not None:
                            rt.caller = None
                if path == "/v1/responses":
                    self._responses(req)
                elif path.startswith("/slots/"):
                    query = parse_qs(self.path.partition("?")[2])
                    try:
                        code, body = svc.slot_action(path[len("/slots/"):], (query.get("action") or [""])[0],
                                                     req.get("filename"))
                    except EngineDied as e:                  # EngineSilent included: the engine was ended
                        code, body = 500, {"error": {"code": 500, "message": str(e) + "; the next request starts "
                                                     "the engine again", "type": "server_error"}}
                    self._json(code, body)
                elif path == "/completion":
                    self._hy4_flash_completion(req)
                elif path == "/v1/chat/completions":
                    self._openai(req)
                elif path == "/v1/completions":
                    self._completions(req)
                elif path == "/v1/messages":
                    self._anthropic(req)
                elif path == "/v1/messages/count_tokens":
                    self._count_tokens(req)
                elif path in ("/tokenize", "/v1/tokenize"):
                    self._tokenize(req)
                elif path in ("/detokenize", "/v1/detokenize"):
                    self._detokenize(req)
                elif path == "/v1/images/generations":
                    self._images(req)
                else:
                    self._json(404, {"error": {"message": "not found"}})
            except EngineNonFinite as e:                    # #879, twice: not the request's fault
                print(f"[strata] 503: {e}", flush=True)
                self._json(503, responses_error_body(str(e), "server_error") if path == "/v1/responses"
                           else {"error": {"type": "server_error", "message": str(e)}})
            except mongrelkv_srv.MongrelKVRequestError as e:
                print(f"[strata] {e.status} mongrelkv ({e.code}): {e}", flush=True)
                if path == "/v1/responses":
                    self._json(e.status, responses_error_body(str(e), code=e.code))
                else:
                    self._json(e.status, {"error": {"type": "invalid_request_error", "code": e.code, "message": str(e)}})
            except ValueError as e:
                print(f"[strata] 400 invalid request: {e}", flush=True)
                if path == "/v1/responses":
                    self._json(400, responses_error_body(str(e)))
                else:
                    self._json(400, {"error": {"type": "invalid_request_error", "message": str(e)}})
            except ModelBusy as e:
                self._json(409, {"error": {"type": "model_busy", "message": str(e)}})
            except QueueWaitExpired as e:
                error = {"type": "rate_limit_error", "code": "queue_wait_timeout", "message": str(e)}
                self._note(error=error)
                body = responses_error_body(str(e), "server_error", code="queue_wait_timeout") \
                    if path == "/v1/responses" else {"error": error}
                self._json(429, body, retry_after=1)
            except StructuredOutputError as e:
                self._json(502, {"error": {"type": "structured_output_failed", "code": "structured_output_failed",
                                          "message": str(e)}})
            except (GpuBusy, EngineStarting) as e:
                ra = getattr(e, "retry_after", None)       # #1997 / #1994: a refusal that is worth retrying
                self._json(503, {"error": {"type": "server_error", "message": str(e)}},
                           headers={"Retry-After": int(ra)} if ra else None)
            except (TypeError, KeyError, AttributeError, IndexError, UnicodeError) as e:
                # a body that is JSON but the wrong shape ("messages": 5, a content part that is a number): a 400 that
                # says so, with the traceback in the log, instead of a dropped connection - unless the answer began
                if getattr(self, "answer_started", False):
                    raise
                import traceback
                print(f"[strata] 400 malformed request ({type(e).__name__}: {e}):\n" + traceback.format_exc(),
                      flush=True)
                body = {"error": {"type": "invalid_request_error",
                                  "message": f"the request is malformed ({type(e).__name__}: {e})"}}
                self._json(400, responses_error_body(body["error"]["message"]) if path == "/v1/responses" else body)
            except EngineDied as e:                          # before the answer started (not streamed)
                self._json(503, {"error": {"type": "server_error", "message": died_note(e)}})
            except EngineStuck as e:                         # an unload or restart that could not end the engine
                self._json(503, {"error": {"type": "server_error", "message": str(e)}})

            except ClientGone:                               # #1999: the client left while the request was prepared
                self._note(outcome="disconnected")
            except (ConnectionError, TimeoutError):
                self._note(outcome="disconnected")
                raise                                        # as before #332: the server's own handling
            except BadBody:
                raise
            except Exception as e:
                if getattr(self, "answer_started", False):
                    raise
                import traceback
                print(f"[strata] 500 internal error ({type(e).__name__}: {e}):\n" + traceback.format_exc(), flush=True)
                self._note(error=f"{type(e).__name__}: {e}")
                message = f"internal server error ({type(e).__name__}: {e})"
                self._json(500, responses_error_body(message, "server_error") if path == "/v1/responses"
                           else {"error": {"type": "server_error", "message": message}})
            finally:
                if reserved:
                    svc.release_inference()
                svc.drop_embeddings()                        # the images' file of a request that never got to run()
                if self.watch_done is not None:
                    self.watch_done.set()
                if self.cancel_event is not None:
                    with svc.status_lock:
                        svc.active_cancels.discard(self.cancel_event)
                record = self.record
                rt = getattr(svc, "request_trace", None)
                if record is not None:
                    with svc.status_lock:
                        record["wallclock_s"] = round(time.perf_counter() - record["_clock"], 3)
                        record["finished_at"] = time.time()
                        record["state"] = "error" if record.get("error") else record.get("outcome", "completed")
                    if rt is not None:
                        rt.record = None
                if rt is not None:
                    rt.caller = None

        def _images(self, req):
            """POST /v1/images/generations (serve/images.py): one sd-cli job in the GPU's turn."""
            gen = svc.images
            if gen is None:
                self._json(404, {"error": {"type": "invalid_request_error", "code": "images_not_set_up",
                                           "message": "image generation is not set up on this server (run setup "
                                                      "with --images qwen-image)"}})
                return
            job = images_api.parse_request(req, gen.cfg)        # ImageRequestError (a ValueError): 400
            svc.last_request_at = time.time()
            cancel = threading.Event()
            self._watch_client(cancel)
            print(f"[strata] image: {job['width']}x{job['height']}, n={job['n']}, {job['steps']} steps, "
                  f"seed {job['seed']}", flush=True)
            try:
                with images_api.gpu_turn(svc, gen, job, cancel) as policy:
                    images, figures = gen.run(job, cancel)
            except images_api.ImageJobFailed as e:
                self._json(500, {"error": {"type": "server_error", "code": "image_generation_failed",
                                           "message": str(e)}})
                return
            figures["gpu_policy"] = policy
            print(f"[strata] image done in {figures['seconds']:.1f} s ({policy})", flush=True)
            host = self.headers.get("Host") or f"{self.server.server_address[0]}:{self.server.server_address[1]}"
            scheme = "https" if (self.headers.get("X-Forwarded-Proto") or "").lower() == "https" else "http"
            self._json(200, gen.response(images, job, figures, f"{scheme}://{host}"))

        def _props(self):
            model = parse_qs(urlsplit(self.path).query).get("model", [svc.model])[0]
            if model not in svc.model_names():
                self._json(404, {"error": {"message": "model not found"}})
                return
            if not svc.loaded() and not getattr(svc.engine, "unloaded", False):
                self._json(503, {"error": {"message": "the engine is not running"}})
                return
            card_defaults = {} if mtp_greedy_default(svc.model_arch, svc.has_mtp, svc.shared, svc.sampling_defaults) else \
                model_card_sampling(svc.model_arch, True, greedy=asks_greedy(svc.shared, svc.sampling_defaults))
            defaults = {**card_defaults,
                        **svc.sampling_defaults, **svc.shared}
            names = {"repetition_penalty": "repeat_penalty", "penalty_last_n": "repeat_last_n"}
            params = {names.get(k, k): v for k, v in defaults.items()
                      if k in ("temperature", "top_p", "top_k", "min_p", "seed", "repetition_penalty",
                               "presence_penalty", "frequency_penalty", "penalty_last_n")}
            params["n_predict"] = svc.default_output_cap() or -1
            props = {"default_generation_settings": {"n_ctx": svc.reported_ctx(), "params": params},
                     "total_slots": max(1, int(getattr(svc.engine, "batch", 0) or 0)),   # #1004: the batch slots
                     "model_alias": svc.model, "chat_template": svc.template.source,
                     "chat_template_caps": svc.template.caps,
                     "modalities": {"vision": svc.has_vision()}, "models_autoload": hasattr(svc.engine, "restart"),
                     "is_sleeping": not svc.loaded()}
            if getattr(svc.template, "hy4_efforts", ()):
                props["reasoning_efforts"] = list(svc.template.hy4_efforts)
            if getattr(svc.engine, "model_path", None):
                props["model_path"] = svc.engine.model_path
            version = getattr(svc.engine, "info", {}).get("version")
            if version:
                props["build_info"] = "Strata " + str(version)
            # N7: expose latest per-request / engine telemetry snapshot when reported
            eng_last = getattr(svc.engine, "last", None)
            eng_info = getattr(svc.engine, "info", None)
            telem: dict = {}
            for src_map in (eng_info if isinstance(eng_info, dict) else {}, eng_last if isinstance(eng_last, dict) else {}):
                for k in ("drafter", "list", "rounds", "draft_ms", "kv_in_vram", "copies_declined", "hit_rate", "cpu_experts"):
                    if src_map.get(k) is not None:
                        telem[k] = src_map[k]
            if telem:
                props["telemetry"] = telem
            if svc.mongrelkv_policy.enabled:
                props["supports_mongrel_kv_v2"] = True
            self._json(200, props)

        def _control_body(self) -> bool:
            """Consume the unused control body before replying/closing (Windows otherwise sends a TCP reset)."""
            if self._chunked():
                self.body_read = True
                try:
                    self.connection.settimeout(2.0)
                    self._read_chunked(65536, keep=False)
                except BadBody as e:
                    self._json(e.status, {"error": {"message": f"control request: {e}"}})
                    return False
                except OSError:
                    self._json(400, {"error": {"message": "incomplete control request body"}})
                    return False
                return True
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._json(400, {"error": {"message": "invalid Content-Length"}})
                return False
            if not 0 <= length <= 65536:
                self._json(413, {"error": {"message": "control request body is limited to 64 KiB"}})
                return False
            timeout = self.connection.gettimeout()
            try:
                self.connection.settimeout(2.0)
                complete = len(self.rfile.read(length)) == length
            except OSError:
                complete = False
            finally:
                self.connection.settimeout(timeout)
                self.body_read = True                    # nothing left for the drain to wait for (#594)
            if not complete:
                self._json(400, {"error": {"message": "incomplete control request body"}})
            return complete

        def _own_page(self, what) -> bool:
            """Only JSON (a form or a "simple" cross-site request can't send it without a CORS preflight, which this
            server never grants) and no foreign Origin: a web page elsewhere must not change settings or run tools."""
            if not self.headers.get("Content-Type", "").startswith("application/json"):
                self._json(415, {"error": {"message": "send application/json"}})
                return False
            if self._foreign_origin():
                self._json(403, {"error": {"message": f"{what} only from Strata's own page (or an origin in the "
                                                      f"config's trusted_origins)"}})
                return False
            return True

        def _config_get(self):
            if not svc.config_path:
                self._json(404, {"error": {"message": "this server was started without a run config"}})
                return
            try:
                cfg = runconfig.load(svc.config_path)
            except (OSError, ValueError) as e:
                self._json(500, {"error": {"type": "server_error", "message": f"the run config cannot be read: {e}"}})
                return
            self._json(200, runconfig.view(cfg, svc.config_path))

        def _config_post(self):
            """#564: change a few documented keys of the run config - JSON from Strata's own page only, as
            /settings (the key is checked before); every other key of the file stays as it is."""
            body = self._body()
            if not self._own_page("the run config can be changed"):
                return
            if not svc.config_path:
                self._json(404, {"error": {"message": "this server was started without a run config"}})
                return
            try:
                req = json.loads(body or b"{}")
                with svc.config_lock:
                    cfg = runconfig.load(svc.config_path)
                    new, changed = runconfig.apply(cfg, req.get("set") if isinstance(req, dict) else None)
                    if changed:
                        bak = runconfig.save(svc.config_path, new)
            except ValueError as e:
                self._json(400, {"error": {"type": "invalid_request_error", "message": str(e)}})
                return
            except OSError as e:
                self._json(500, {"error": {"type": "server_error", "message": f"the run config cannot be written: {e}"}})
                return
            if changed:
                print(f"[strata] the Settings view changed {', '.join(changed)} in {Path(svc.config_path).name} "
                      f"(the earlier file: {bak.name}); used from the next start", flush=True)
            self._json(200, {**runconfig.view(new, svc.config_path), "changed": changed})
        def _foreign_origin(self) -> bool:
            """A web page of another origin sent this.  The Origin must be this server's own address (host and port),
            or an origin the config trusts (trusted_origins: the web app behind a reverse proxy or tunnel); no Origin
            is a client that is no browser.  Headers a proxy adds (X-Forwarded-*, CF-Ray, CF-Connecting-IP) prove
            nothing about the page that sent the request, so they open nothing."""
            origin = (self.headers.get("Origin") or "").rstrip("/")
            return bool(origin) and origin.split("://", 1)[-1] != self.headers.get("Host", "") and \
                origin not in svc.trusted_origins

        def _no_local_images(self, messages):
            """A web page of another origin must not have a file on this computer read as an image.  Without an
            api_key, _foreign_page refuses such a page unless cors_origins lets it in - and a page cors_origins lets
            in (["*"]: every page) could name any file and, CORS allowing, read what the model says about it.  data:
            and http(s) images are the page's own to send; files come from Strata's own page, a trusted origin or a
            client that is no browser.  ValueError (a 400)."""
            if self._foreign_origin() and any(not src.startswith(("data:", "http://", "https://"))
                                              for src in images_of(messages)):
                raise ValueError("a web page of another origin cannot have a file on this computer read as an "
                                 "image: send it as a data: URL (or add the page's origin to the config's "
                                 "trusted_origins)")

        def _settings(self):
            # They change what every client gets, so only the app's own page may set them
            body = self._body()
            if not self._own_page("settings can be changed"):
                return
            try:
                req = json.loads(body or b"{}")
                if not isinstance(req, dict) or "defaults" not in req:
                    self._json(400, {"error": {"type": "invalid_request_error",
                                              "message": 'the body must be {"defaults": {...}} to set them, '
                                                         'or {"defaults": null} to clear them'}})
                    return
                shared = svc.set_shared(req["defaults"])
            except ValueError as e:
                self._json(400, {"error": {"type": "invalid_request_error", "message": str(e)}})
                return
            print("[strata] other apps now use the Chat settings: " + ", ".join(f"{k}={v}" for k, v in shared.items())
                  if shared else "[strata] other apps use their own settings again", flush=True)
            self._json(200, {"shared": bool(shared), "defaults": shared})

        def _sse(self):
            self._note(http_status=200)
            self.protocol_version = "HTTP/1.1"
            self.close_connection = True
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Accel-Buffering", "no")   # nginx and similar proxies pass each event at once
            self.send_header("Transfer-Encoding", "chunked")
            self.send_header("Connection", "close")
            self._cors()
            self.end_headers()
            self._raw_wfile = self.wfile
            self._sse_writer = _ChunkedWriter(self._raw_wfile)
            self.wfile = self._sse_writer
            # (#4271) a stuck write ends as OSError: disconnected.  The connection's own PEER_STALL_S deadline stays the
            # bound when it is the shorter one: one stall rule for every socket operation.
            limits = [x for x in (STREAM_WRITE_TIMEOUT_S, self.timeout) if x]     # self.timeout: PEER_STALL_S when the class was made
            if limits:
                try:
                    self.connection.settimeout(min(limits))
                except OSError:
                    pass

        def _capture(self, items, api):
            """Retain bounded input/output for the monitor without changing the API response (the items as they
            are when the monitor is off)."""
            if self.record is None:
                return items
            return self._captured(items, api)

        def _captured(self, items, api):
            try:
                for item in items:
                    if item is not None:
                        if api == "openai":
                            delta = item["choices"][0]["delta"]
                            content, reasoning = delta.get("content", ""), delta.get("reasoning_content", "")
                            usage, timings = item.get("usage"), item.get("timings")
                        elif api == "completions":
                            content, reasoning = item["choices"][0]["text"], ""
                            usage, timings = item.get("usage"), None
                        elif api == "responses":
                            kind = item["type"]
                            content = item["delta"] if kind == "response.output_text.delta" else ""
                            reasoning = item["delta"] if kind == "response.reasoning_text.delta" else ""
                            usage, timings = (item.get("response") or {}).get("usage"), None
                        else:
                            _, event = item
                            delta = event.get("delta", {})
                            content, reasoning = delta.get("text", ""), delta.get("thinking", "")
                            usage, timings = event.get("usage"), None
                        with svc.status_lock:
                            for name, value in (("output", content), ("reasoning", reasoning)):
                                if value:
                                    cur = self.record[name]
                                    if len(cur) >= 262144:
                                        self.record[name + "_truncated"] = True
                                    elif len(cur) + len(value) > 262144:
                                        self.record[name] = cur + value[:262144 - len(cur)]
                                        self.record[name + "_truncated"] = True
                                    else:
                                        self.record[name] += value
                            if usage:
                                self.record["usage"] = usage
                            if timings:
                                self.record["timings"] = timings
                    yield item
            finally:
                items.close()

        def _hy4_flash_completion(self, req):
            """Greedy, non-streaming raw hy4-flash completion with native timing counters."""
            if svc.model_arch != "hy4-flash":
                self._json(404, {"error": {"message": "raw completion requires hy4-flash"}})
                return
            text, count = req.get("prompt"), req.get("n_predict")
            supported = {"prompt", "n_predict", "temperature", "seed", "ignore_eos", "cache_prompt", "stream"}
            if set(req) - supported or req.get("stream", False) is not False or req.get("temperature", 0) != 0:
                raise ValueError("hy4-flash /completion supports non-streaming greedy text generation")
            if not isinstance(text, str) or type(count) is not int or count < 1:
                raise ValueError("send a text prompt and a positive integer n_predict")
            reuse, ignore, seed = req.get("cache_prompt", True), req.get("ignore_eos", False), req.get("seed", 42)
            if type(reuse) is not bool or type(ignore) is not bool or type(seed) is not int or seed < 0:
                raise ValueError("invalid cache_prompt, ignore_eos or seed")
            ids = svc.tok.encode(text, parse_special=True)
            cancel = threading.Event()
            self._watch_client(cancel)
            with svc._turn(cancel):
                svc.ensure_loaded()
                engine = svc.engine
                if not getattr(engine, "info", {}).get("hy4_flash_raw_completion"):
                    raise ValueError("installed hy4-flash engine lacks raw completion support")
                if not ids or len(ids) + count > engine.max_context:
                    raise ValueError("empty prompt or request exceeds engine context")
                sampling = {"temperature": 0, "seed": seed, "_hy4_flash_raw": (reuse, ignore)}
                svc.last_request_at = time.time()
                tokens = [t for t in engine.generate(ids, count, sampling, cancel) if t is not None]
                last = dict(engine.last)
                svc.last_request_at = time.time()
            if last.get("generated") != len(tokens) or last.get("prompt_tokens") != len(ids):
                raise ValueError("hy4-flash completion token counters disagree")
            if last["finish"] not in ("length", "stop"):
                raise ValueError("hy4-flash engine ended with " + last["finish"])
            timings = request_timings(len(ids), len(tokens), last)
            steps = max(0, len(tokens) - 1)
            elapsed = last["decode_ms"]
            timings["predicted_per_second"] = steps * 1000 / elapsed if elapsed > 0 else 0
            timings["predicted_per_token_ms"] = elapsed / steps if steps else 0
            if last["prompt_ms"] > 0:
                timings["prompt_per_second"] = timings["prompt_n"] * 1000 / last["prompt_ms"]
            self._json(200, {"content": svc.tok.decode(tokens), "model": engine.model_path,
                             "tokens_predicted": len(tokens), "tokens_evaluated": len(ids),
                             "truncated": False, "stop_type": "limit" if last["finish"] == "length" else "eos",
                             "timings": timings})

        def _completions(self, req):
            """OpenAI legacy text completions over a caller-tokenized prompt (no chat template)."""
            req = svc.with_shared(req, "openai")
            prompt = req.get("prompt")
            if not isinstance(prompt, str):
                raise ValueError("prompt must be a string")
            for key in ("n", "best_of"):
                value = req.get(key, 1)
                if value != 1:
                    raise ValueError(f"{key} must be 1 (the server generates one sequence at a time)")
            if req.get("suffix") not in (None, ""):
                raise ValueError("suffix is not supported")
            if req.get("logprobs") is not None:
                raise ValueError("logprobs are not supported")
            stream_options = req.get("stream_options")
            if stream_options is not None:
                if not isinstance(stream_options, dict) or set(stream_options) - {"include_usage"}:
                    raise ValueError("stream_options supports only include_usage")
                if not req.get("stream"):
                    raise ValueError("stream_options are only supported with stream: true")
            _, _, template_kwargs = openai_to_messages({**req, "messages": []})
            thinking = thinking_enabled(template_kwargs)
            if req.get("enable_thinking") is False or req.get("thinking") is False:
                thinking = False
            thinking_cfg = req.get("thinking")
            if isinstance(thinking_cfg, dict) and thinking_cfg.get("type") == "disabled":
                thinking = False
            # Raw clients may be resuming content after an already closed reasoning block.
            thinking = thinking and prompt.rfind(svc.think_open) > prompt.rfind(svc.think_end)
            bias_api.normalize(req.get("logit_bias"), len(getattr(svc.tok, "tokens", ())) or None)
            ids = svc.tok.encode(prompt, parse_special=True)
            try:
                max_new = token_limit(req.get("max_tokens"), "max_tokens") or 0
            except (TypeError, ValueError):
                raise ValueError("max_tokens must be a whole number")
            bias_api.validate_request(req, svc.engine, len(getattr(svc.tok, "tokens", ())) or None)
            svc.reasoning_budget(req)
            stop_strings(req)
            check_request_sampling(req)
            cancel = threading.Event()
            self._watch_client(cancel)
            mk_req = svc.validate_mongrelkv_request(req, endpoint="completions")
            if mk_req is not None:
                thinking = False
            svc.validate_loop_request(req)
            svc.load()
            if "lora" in req:
                head_lora.keys(svc.engine, req)
            model = svc.model_for(req)
            cid, created = "cmpl-" + uuid.uuid4().hex[:24], int(time.time())
            max_new = max_new if max_new > 0 else None
            ctx = svc.engine.max_context
            if ctx <= 0:
                ctx = getattr(svc.engine, "known_ctx", 0)
            if ctx <= 0:
                raise EngineStarting("the engine is starting (a minute or two); try again shortly")
            mk_prefix_tokens = (
                int(mk_req.get("pos_offset") or 0) + int(mk_req.get("n_tokens") or 0)
                if isinstance(mk_req, dict) and mk_req.get("format") == "mkkv"
                else 0
            )
            room = ctx - CTX_SLACK - len(ids) - mk_prefix_tokens
            if room < 1:
                raise ValueError("request exceeds the context window: prompt leaves no room to answer")
            if max_new is None:
                max_new = room
            elif max_new > room:
                if not svc.fit_max_tokens:
                    raise ValueError(f"request exceeds the context window: prompt + max_tokens exceeds context "
                                     f"(at most {room} tokens here)")
                max_new = room

            def chunks():
                try:
                    if req.get("echo"):
                        yield {"id": cid, "object": "text_completion", "created": created, "model": model,
                               "choices": [{"text": prompt, "index": 0, "logprobs": None, "finish_reason": None}]}
                    for kind, value in svc.run(ids, thinking, None, max_new, req, cancel, raw=True):
                        if kind == "ping":
                            yield None
                        elif kind == "event":
                            if value.kind in ("content", "reasoning") and value.text:
                                yield {"id": cid, "object": "text_completion", "created": created, "model": model,
                                       "choices": [{"text": value.text, "index": 0, "logprobs": None,
                                                    "finish_reason": None}]}
                        elif kind == "done":
                            completion_tokens = value["completion_tokens"]
                            yield {"id": cid, "object": "text_completion", "created": created, "model": model,
                                   "choices": [{"text": "", "index": 0, "logprobs": None,
                                                "finish_reason": {"cancel": "stop"}.get(value["finish"], value["finish"])}],
                                   "usage": {"prompt_tokens": len(ids), "completion_tokens": completion_tokens,
                                             "total_tokens": len(ids) + completion_tokens}}
                finally:
                    cancel.set() if self.watch_done is None else None

            stream_chunks = self._capture(chunks(), "completions")
            stream = bool(req.get("stream"))
            if not stream:
                text = []
                last = None
                for item in stream_chunks:
                    if item is not None:
                        if "usage" in item:
                            last = item
                        else:
                            text.append(item["choices"][0]["text"])
                result = last or {"id": cid, "object": "text_completion", "created": created, "model": model,
                                  "choices": [{"index": 0, "text": "", "logprobs": None, "finish_reason": "length"}],
                                  "usage": {"prompt_tokens": len(ids), "completion_tokens": 0, "total_tokens": len(ids)}}
                result["choices"][0]["text"] = "".join(text)
                self._json(200, result)
                return
            self._sse()
            try:
                for item in stream_chunks:
                    if item is None:
                        self.wfile.write(b": keep-alive\n\n")
                    elif stream_options and stream_options.get("include_usage") and "usage" in item:
                        head = {k: v for k, v in item.items() if k != "usage"}
                        tail = {**item, "choices": []}
                        for part in (head, tail):
                            self.wfile.write(b"data: " + json.dumps(part, ensure_ascii=False).encode() + b"\n\n")
                    else:
                        self.wfile.write(b"data: " + json.dumps(item, ensure_ascii=False).encode() + b"\n\n")
                    self.wfile.flush()
                self.wfile.write(b"data: [DONE]\n\n")
            except OSError as e:
                self._note(outcome="disconnected")
                svc.note_client_disconnect(cancel, f"writing to the client failed ({type(e).__name__})")   # client went away: stop the engine
                stream_chunks.close()
            except EngineDied as e:                          # mid-stream: say so, then end the stream properly
                self._chat_failed(died_note(e))
            except QueueWaitExpired as e:
                self._chat_failed(str(e), "rate_limit_error", "queue_wait_timeout")
            except StructuredOutputError as e:
                self._chat_failed(str(e), "structured_output_failed", "structured_output_failed")
            except ValueError as e:                          # the engine's ERR after the stream started: the
                self._chat_failed(str(e))   # headers are sent, so no 400 now
            except (GpuBusy, EngineStarting, EngineStuck, ModelBusy) as e:
                self._chat_failed(str(e))   # _post's handler would write HTTP into the stream's body
            except ClientGone:
                raise
            except Exception:                                # no silent end: the client would take it for a whole answer
                self._chat_failed(self._stream_crashed())

        def _openai(self, req):
            req = svc.with_shared(req, "openai")
            if req.get("grammar") is not None:                # #10623: native engines have no GBNF grammar decoder; refuse loudly instead of silently generating unconstrained text
                raise ValueError("grammar is not supported; use response_format with json_object or json_schema instead")
            ck = req.get("prompt_cache_key")                  # OpenAI: a string the client groups requests by: checked and otherwise ignored (a slot is chosen by what it holds of the prompt, never by a key)
            if ck is not None and (not isinstance(ck, str) or len(ck) > 1024):
                raise ValueError("prompt_cache_key must be a string of at most 1024 characters")
            bias_api.normalize(req.get("logit_bias"), len(getattr(svc.tok, "tokens", ())) or None)
            messages, tools, kw = openai_to_messages(req)
            require_messages(messages)                # an empty conversation is a 400, as OpenAI answers it, not a reply to nothing
            self._no_local_images(messages)
            # #8649 / #7546: tool_choice "none" keeps the request's tools in the prompt (the conversation's cached prefix,
            # the same prompt tokens as absent / "auto"): no call is read and the engine bans the dialect's opener.
            no_tools = tool_choice_of(req.get("tool_choice"))[0] == "none"
            force = None if no_tools else svc.force_text(forced_call(req.get("tool_choice"), tools))      # a bad value is a 400 before anything is sent
            native_format = bool(getattr(svc, "nemochonk", False) and getattr(svc.template, "native_json_schema", False))     # NemoChonk: the schema goes into [MODEL_SETTINGS], no directive in the prompt
            _q4_dir_pos = "end" if getattr(svc, "family", None) == "qwen4" else "system"
            wants_tools = (bool(tools) or req.get("strata_mcp") is True) and not no_tools
            messages, validator = prepare_format(req.get("response_format"), messages, with_tools=wants_tools,
                                                 inject_prompt=not native_format, default_position=_q4_dir_pos)
            if validator is not None and native_format:
                kw = {**kw, "json_schema": format_schema(req.get("response_format"))}
            if validator is not None and req.get("strata_mcp") is True and not svc.mask_available():
                raise ValueError("structured response_format with MCP is not supported")
            svc.load()
            limit_new = token_limit(req.get("max_completion_tokens"), "max_completion_tokens")
            limit_old = token_limit(req.get("max_tokens"), "max_tokens")      # (both checked, whichever is used)
            max_req = max_new = limit_new or limit_old or 0                   # 0/-1: the rest
            # No cap of our own on the reply's length when logprobs are asked for: the reply is already bounded by
            # max_tokens (by the rest of the context when it is not sent), which is the only bound OpenAI and vLLM
            # put on it either.  A reply that is not streamed does hold every entry (its token, bytes and up to 20
            # alternatives) until it ends, so a long one holds a lot: streaming hands each entry out with its chunk.
            refuse_for_split(svc.engine, req)                 # (before the batch-slot rule below: its message would say to run without --parallel)
            if top_logprobs(req) is not None and batch_slots_on(svc.engine) and max_req != 1:
                # --parallel/--batch: a slot's "BT <slot> <id>" lines carry no LP line, and the batched loop never
                # calls emit_lp_line (src/program/generate.cpp); an admission -- a max_tokens 1 request -- is read
                # as GEN 1, which does write them.  Past that one token a reply would hold entries for a prefix
                # only, which a client cannot tell from the model's own answer, so the longer one is refused.
                raise ValueError('logprobs is available with "parallel" (batch slots) only for max_tokens 1; '
                                 'run the server without "--parallel" for longer replies')
            n_vocab = len(getattr(svc.tok, "tokens", ())) or None
            if top_logprobs(req) is not None and n_vocab:
                # emit_lp_line indexes the logits row with each named id as given, so an id past the vocabulary
                # would read out of bounds: refused here, before anything is sent
                bad = [i for i in allowed_ids(req) if i >= n_vocab]
                if bad:
                    raise ValueError(f"allowed_token_ids: {bad[0]} is outside the vocabulary "
                                     f"(0..{n_vocab - 1})")
            bias_api.validate_request(req, svc.engine, len(getattr(svc.tok, "tokens", ())) or None)
            use_mcp = (not no_tools) and req.get("strata_mcp") is True and svc.mcp is not None      # the web app's opt-in (serve/mcp.py); "none" runs no MCP tool
            own = {t.get("name") for t in tools or [] if isinstance(t, dict)}   # #592: a second line of defence
            if use_mcp:
                if not self._own_page("MCP tools can be used"):   # tools run with the user's rights on this PC
                    return
                svc.mcp.wait(10)                                  # servers still starting (only right after start)
                extra = svc.mcp.template_tools(exclude=own, messages=messages)   # this turn's servers (serve/tool_route.py)
                use_mcp = bool(extra)
                tools = (tools or []) + extra or None
            if force and use_mcp:
                raise ValueError("a forced tool_choice with MCP tools is not supported")
            svc.reasoning_budget(req)                         # a bad value is a 400 before anything is sent
            stop_strings(req)                                 # ... and so is a bad stop / stop_sequences
            check_request_sampling(req)                       # ... and a sampling field of the wrong type
            if getattr(svc, "nemochonk", False) or getattr(svc, "hy4", False) or getattr(svc, "model_arch", None) == "hy4-flash":              # a predicted output (OpenAI `prediction`): a malformed one is a 400; nemochonk sends `predict=`, hy4-flash sends `prediction=` (Plan 2 E4)
                predict = nemochonk_kind.predict_ids(svc.tok, req)
                if predict:
                    req = {**req, "strata_predict": predict}
            if svc.validate_mongrelkv_request(req, endpoint="chat") is not None:
                kw["enable_thinking"] = False
            svc.validate_loop_request(req)                    # ... and an unsupported loop_passes value
            cancel = threading.Event()
            self._watch_client(cancel)                       # #430 #431 (#1999: before prepare, which can take long)
            # #12326: standalone NemoChonk engines do not implement logit_bias, so keeping tools in the prompt under
            # tool_choice="none" leaves nothing to ban [TOOL_CALLS] while parse_tools=False dumps raw markup as text.
            prompt_tools = None if (no_tools and getattr(svc, "nemochonk", False) and not svc._supports_logit_bias()) else tools
            ids, thinking, max_new = svc.prepare(messages, prompt_tools, kw, max_new, force=force, req=req, cancel=cancel)
            _debug_req("openai", req, messages, tools, max_new, thinking, len(ids))
            run = run_with_mcp(svc, svc.mcp, messages, tools, kw, ids, thinking, max_new, max_req, req, cancel,
                               {t["name"] for t in extra}) if use_mcp else None
            chunks = openai_chunks(svc, req, ids, thinking, None if no_tools else tools, max_new, cancel, run=run,
                                   force=force, parse_tools=not no_tools)
            if validator is not None:
                chunks = structured_chunks(chunks, validator)
            chunks = self._capture(chunks, "openai")
            if not req.get("stream"):
                return self._json(200, openai_collect(chunks))
            self._sse()
            # OpenAI's streaming contract: with "stream_options": {"include_usage": true} the usage rides in its own
            # last chunk, "choices": []. Clients and gateways read it there (LiteLLM ignores a usage that sits on the
            # finish_reason chunk and recounts the tokens itself, too low). Without the option the chunk is unchanged.
            # A value that is not an object is ignored (the spec allows an object or null): an exception here, after the
            # headers are out, would end the stream with an empty 200.
            stream_options = req.get("stream_options")
            split_usage = isinstance(stream_options, dict) and bool(stream_options.get("include_usage"))
            try:
                for c in chunks:
                    if c is None:
                        self.wfile.write(b": keep-alive\n\n")      # an SSE comment: clients ignore it
                    elif split_usage and c.get("usage") is not None:
                        head = {k: v for k, v in c.items() if k != "usage"}
                        tail = {"id": c["id"], "object": c["object"], "created": c["created"], "model": c["model"],
                                "choices": [], "usage": c["usage"]}
                        for part in (head, tail):
                            self.wfile.write(b"data: " + json.dumps(part, ensure_ascii=False).encode() + b"\n\n")
                    else:
                        self.wfile.write(b"data: " + json.dumps(c, ensure_ascii=False).encode() + b"\n\n")
                    self.wfile.flush()
                self.wfile.write(b"data: [DONE]\n\n")
            except OSError as e:
                self._note(outcome="disconnected")
                svc.note_client_disconnect(cancel, f"writing to the client failed ({type(e).__name__})")   # client went away: stop the engine
                chunks.close()
            except EngineDied as e:                          # mid-stream: say so, then end the stream properly
                self._chat_failed(died_note(e))
            except QueueWaitExpired as e:
                self._chat_failed(str(e), "rate_limit_error", "queue_wait_timeout")
            except StructuredOutputError as e:
                self._chat_failed(str(e), "structured_output_failed", "structured_output_failed")
            except ValueError as e:                          # the engine's ERR after the stream started: the
                self._chat_failed(str(e))   # headers are sent, so no 400 now
            except (GpuBusy, EngineStarting, EngineStuck, ModelBusy) as e:
                self._chat_failed(str(e))   # _post's handler would write HTTP into the stream's body
            except ClientGone:
                raise
            except Exception:                                # no silent end: the client would take it for a whole answer
                self._chat_failed(self._stream_crashed())

        def _stream_crashed(self):
            """An unexpected error in a started stream: the traceback for the log, a plain sentence for the client."""
            import traceback
            print("[strata] error in a started stream:\n" + traceback.format_exc(), flush=True)
            return "the server failed while answering; the server's log has the details"

        def _chat_failed(self, message, kind="server_error", code=None):
            """A chat stream that cannot finish: the error object, then [DONE] (#5633).  No chunk with a made-up
            finish_reason: "error" is outside OpenAI's list and strict clients reject the chunk; the OpenAI SDKs raise
            on the error object itself, and the web app reads it."""
            error = {"type": kind, **({"code": code} if code else {}), "message": message}
            self._note(error=error)
            try:
                self.wfile.write(b"data: " + json.dumps({"error": error}).encode() + b"\n\ndata: [DONE]\n\n")
                self.wfile.flush()
            except OSError:
                self._note(outcome="disconnected")

        def _responses_ready(self, req, events):
            """Send a finished Responses result that did not run on the engine."""
            if not req.get("stream"):
                return self._json(200, responses_api.collect(events))
            self._sse()
            try:
                for e in events:
                    self.wfile.write(f"event: {e['type']}\n".encode() + b"data: " +
                                     json.dumps(e, ensure_ascii=False).encode() + b"\n\n")
                    self.wfile.flush()
            except OSError:
                self._note(outcome="disconnected")

        def _responses(self, req):
            """#451: POST /v1/responses - OpenAI's Responses API, stateless (serve/responses.py), on the chat path.
            Errors use the Responses format; once the stream has started they arrive as a response.failed event."""
            try:
                title = (responses_api.thread_title_events(req, svc.model_for(req))
                         if svc.codex_thread_titles else None)
            except ResponsesError as e:
                return self._json(e.status, e.body())
            if title is not None:
                return self._responses_ready(req, title)
            cancel = threading.Event()
            self._watch_client(cancel)                       # #430 #431 (#1999: before prepare, which can take long)
            try:
                ids, thinking, tools, max_new, asm, validator, req, force = self._responses_prepare(req, cancel)
            except ClientGone:
                self._note(outcome="disconnected")
                return
            except ResponsesError as e:
                return self._json(e.status, e.body())
            except ModelBusy as e:
                return self._json(409, responses_error_body(str(e), "server_error", code="model_busy"))
            except (GpuBusy, EngineStarting, EngineStuck, EngineDied) as e:
                ra = getattr(e, "retry_after", None)         # #1997: as chat and messages (only GpuBusy carries one)
                return self._json(503, responses_error_body(str(e), "server_error", code="server_error"),
                                  headers={"Retry-After": int(ra)} if ra else None)

            def check(text, finish):
                return validated_json(text, validator, finish)

            def events():
                yield from asm.start()
                done = None
                quiet = time.monotonic()                     # #7132: the last time a byte went out
                run_kw = {"parse_tools": False} if tool_choice_of(req.get("tool_choice"))[0] == "none" else {}
                for kind, x in svc.run(ids, thinking, tools, max_new, req, cancel, force, **run_kw):
                    if kind == "ping":
                        quiet = time.monotonic()
                        yield None
                    elif kind == "event":
                        out = asm.feed(x)
                        if out:
                            quiet = time.monotonic()
                            yield from out
                        elif time.monotonic() - quiet >= KEEPALIVE_S:   # a custom tool's input is held until its end
                            quiet = time.monotonic()
                            yield None
                    elif kind == "done":
                        done = x
                if done is not None and done["finish"] != "cancel" and not cancel.is_set():
                    yield from asm.finish(done, check)
                elif cancel.is_set() or (done or {}).get("finish") == "cancel":
                    # no final event exists: collect() must not read the last delta as the answer, a stream must not
                    # end without response.failed.  Cancelled by cancel_owned_requests, or by a client that left
                    if svc.draining:
                        raise ServerStopping("this instance is draining; retry against the next instance")
                    raise ClientGone()
            items = self._capture(events(), "responses")
            if not req.get("stream"):
                try:
                    result = responses_api.collect(items)
                except StructuredOutputError as e:
                    return self._json(502, responses_error_body(str(e), "server_error",
                                                                code="structured_output_failed"))
                except QueueWaitExpired as e:
                    return self._json(429, responses_error_body(str(e), "server_error",
                                                                code="queue_wait_timeout"), retry_after=1)
                except ServerStopping as e:                  # as a request refused while draining
                    return self._json(503, responses_error_body(str(e), "server_error", code="server_draining"),
                                      retry_after=1)
                except EngineDied as e:
                    return self._json(503, responses_error_body(died_note(e), "server_error",
                                                                code="server_error"))
                except EngineNonFinite as e:                 # #879, twice: not the request's fault
                    return self._json(503, responses_error_body(str(e), "server_error", code="server_error"))
                except ValueError as e:                      # the engine's ERR line
                    return self._json(500, responses_error_body(str(e), "server_error", code="server_error"))
                return self._json(200, result)
            self._sse()
            last = time.monotonic()

            def send(e):
                self.wfile.write(f"event: {e['type']}\n".encode() + b"data: " +
                                 json.dumps(e, ensure_ascii=False).encode() + b"\n\n")

            try:
                for e in items:
                    if e is None:
                        # Codex's idle timeout (5 minutes by default) counts events, not SSE comments: while a long
                        # prompt is read, a response.in_progress every 15 s tells it the server is still working
                        if time.monotonic() - last >= 15:
                            send(asm.in_progress())
                            last = time.monotonic()
                        else:
                            self.wfile.write(b": keep-alive\n\n")
                    else:
                        send(e)
                        last = time.monotonic()
                    self.wfile.flush()
            except OSError as e:
                self._note(outcome="disconnected")
                svc.note_client_disconnect(cancel, f"writing to the client failed ({type(e).__name__})")   # client went away: stop the engine
                items.close()
            except EngineDied as e:                          # mid-stream: response.failed, then the stream ends
                self._responses_failed(asm, died_note(e), "server_error", send)
            except ServerStopping as e:                      # server_error: ResponseErrorCode is a closed list
                self._responses_failed(asm, str(e), "server_error", send)
            except QueueWaitExpired as e:
                self._responses_failed(asm, str(e), "queue_wait_timeout", send)
            except StructuredOutputError as e:
                self._responses_failed(asm, str(e), "structured_output_failed", send)
            except ValueError as e:                          # the engine's ERR after the stream started
                self._responses_failed(asm, str(e), "server_error", send)
            except (GpuBusy, EngineStarting, EngineStuck, ModelBusy) as e:   # _post would write HTTP into the stream's body
                self._responses_failed(asm, str(e), "server_error", send)
            except ClientGone:
                raise
            except Exception:                                # no silent end: the client would take it for a whole answer
                self._responses_failed(asm, self._stream_crashed(), "server_error", send)

        def _responses_failed(self, asm, message, code, send):
            e = asm.failed(message, code)
            self._note(error=e["response"]["error"])
            try:
                send(e)
                self.wfile.flush()
            except OSError:
                pass

        def _responses_prepare(self, req, cancel=None):
            responses_api.check_request(req)
            req = {k: v for k, v in req.items() if k != "prompt_cache_key"}      # accepted and ignored here: Codex gives every sub-agent the same key (serve/responses.py)
            messages = responses_api.input_messages(req)
            tools, names, skipped = responses_api.request_tools(req)
            # #8649 / #7546: tool_choice "none" keeps the tools in the prompt (request_tools does not hide them anymore);
            # no call is read (parse_tools=False) and the engine bans the dialect's opener.
            no_tools = tool_choice_of(req.get("tool_choice"))[0] == "none"
            force = None if no_tools else svc.force_text(forced_call(req.get("tool_choice"), tools))   # "required" / {"type": "function", "name": N}
            kw = responses_api.template_kwargs(req, {"reasoning_effort": svc.effort_default()})
            try:
                self._no_local_images(messages)              # as on the chat route: no file read for a foreign page
            except ValueError as e:
                raise ResponsesError(str(e), "input") from None
            native_format = bool(getattr(svc, "nemochonk", False) and getattr(svc.template, "native_json_schema", False))
            _q4_dir_pos = "end" if getattr(svc, "family", None) == "qwen4" else "system"
            try:
                messages, validator = prepare_format(responses_api.text_format(req), messages,
                                                     with_tools=bool(tools) and not no_tools,
                                                     inject_prompt=not native_format, default_position=_q4_dir_pos)
            except ValueError as e:
                raise ResponsesError(str(e).replace("response_format", "text.format"), "text.format") from None
            if validator is not None and native_format:
                kw = {**kw, "json_schema": format_schema(responses_api.text_format(req))}
            noted = svc.__dict__.setdefault("hosted_tools_noted", set())   # said once per tool, not per request
            if set(skipped) - noted:
                print(f"[strata] /v1/responses: left out the hosted tools {', '.join(sorted(set(skipped) - noted))} "
                      f"(this server cannot run them)", flush=True)
                noted.update(skipped)
            cap = svc.default_output_cap()      # the Chat settings, else the config's "max_tokens" (#6402)
            if cap and req.get("max_output_tokens") is None:
                req = {**req, "max_output_tokens": cap}
            try:
                svc.reasoning_budget(req)                    # a bad value is a 400 before anything is sent
            except ValueError as e:
                raise ResponsesError(str(e), "reasoning_budget_tokens") from None
            try:
                stop_strings(req)
            except ValueError as e:
                raise ResponsesError(str(e), "stop") from None
            try:
                check_request_sampling(req)                   # the request is also the sampling dict (see below)
                if getattr(svc, "nemochonk", False) or getattr(svc, "hy4", False) or getattr(svc, "model_arch", None) == "hy4-flash":              # a predicted output (OpenAI `prediction`): a malformed one is a 400; nemochonk sends `predict=`, hy4-flash sends `prediction=` (Plan 2 E4)
                    predict = nemochonk_kind.predict_ids(svc.tok, req)
                    if predict:
                        req = {**req, "strata_predict": predict}
            except ValueError as e:                           # its message starts with the field's name: the param
                raise ResponsesError(str(e), str(e).partition(":")[0]) from None
            if svc.validate_mongrelkv_request(req, endpoint="responses") is not None:
                kw["enable_thinking"] = False
            svc.load()
            if "lora" in req:
                try:
                    head_lora.keys(svc.engine, req)
                except ValueError as e:
                    raise ResponsesError(str(e), "lora") from None
            try:
                svc.validate_loop_request(req)
            except ValueError as e:
                raise ResponsesError(str(e), str(e).partition(":")[0]) from None
            # #924 (opt-in): a Codex compaction request is rendered with its conversation's tools, so its prompt
            # starts as the cached one did; the parser and the response keep the request's own tools.
            # #12326: on NemoChonk without logit_bias, omit tools from the prompt under tool_choice="none".
            hide_prompt_tools = bool(no_tools and getattr(svc, "nemochonk", False) and not svc._supports_logit_bias())
            prompt_tools = None if hide_prompt_tools else tools
            shown = responses_api.prompt_tools(req, prompt_tools) if (svc.codex_compaction_cache and not hide_prompt_tools) else prompt_tools
            try:
                try:
                    ids, thinking, max_new = svc.prepare(messages, shown, kw, int(req.get("max_output_tokens") or 0), force=force,
                                                          req=req, cancel=cancel)
                except ValueError:
                    if shown is prompt_tools:
                        raise
                    shown = prompt_tools                     # too long with the kept tools: the request as sent
                    ids, thinking, max_new = svc.prepare(messages, shown, kw, int(req.get("max_output_tokens") or 0), force=force,
                                                          req=req, cancel=cancel)
            except ResponsesError:
                raise
            except ValueError as e:                          # too long for the context, an image without vision
                raise ResponsesError(str(e), "input", "context_length_exceeded" if "context" in str(e) else None) \
                    from None
            if svc.codex_compaction_cache:
                responses_api.prompt_made(req, shown)
            _debug_req("responses", req, messages, tools, max_new, thinking, len(ids))
            # #4621 / #1917: what the client's own tool_search returned in THIS request's input is declared in the
            # conversation where the search answered; after the prompt is made (so its start, and the conversation
            # cache, stay as they were) the parser and the response accept exactly those names as declared - never a
            # guessed one.  tool_choice "none" (#8649) reads no call, so the found tools join neither parser nor response.
            found, found_names = responses_api.client_found_tools(req)
            if tools is not None and found and not no_tools:
                tools = tools + [t for t in found if t["name"] not in names]
                names = {**found_names, **names}
            include = req.get("include") if isinstance(req.get("include"), list) else []
            asm = responses_api.Assembler(req, svc.model_for(req), len(ids), {} if no_tools else names,
                                          "reasoning.encrypted_content" in include, validator is not None)
            # the request is also the sampling dict, as on the chat path (temperature, top_p, top_k, seed, ...);
            # "none": the parser gets no tools either (the prompt above kept them), and Service.run reads no call
            return ids, thinking, None if no_tools else tools, max_new, asm, validator, req, force

        def _tokenize(self, req):
            """POST /tokenize: the prompt this server would read, rendered and tokenized - the model does not run.
            vLLM's /tokenize shape: a 'prompt' (plain text) or a chat 'messages' conversation, and the token ids,
            their count and the context length.  A chat request is read as /v1/chat/completions would read it
            (openai_to_messages: the same template, the same tools and thinking level), so the count a client
            plans from here is the count its request would take, `response_format`'s schema directive included.  The
            web app's `strata_mcp` is refused: the MCP tools it adds are not counted here, so the figure would be low.
            The request's `model` is accepted like the other routes accept it: this server has one model, and every
            name reaches it (the client's own deployment id)."""
            if "content" in req:                        # alternate API name for the plain text
                if "prompt" in req or "messages" in req:
                    raise ValueError("send a 'prompt' (or 'content') or a chat 'messages' conversation - "
                                     "one of them")
                req = {**req, "prompt": req["content"]}
            if bool("prompt" in req) == bool("messages" in req):
                raise ValueError("send a 'prompt' (a plain text) or a chat 'messages' conversation - not both, not neither")
            if req.get("continue_final_message"):
                raise ValueError("continue_final_message is not supported")
            if "prompt" in req:
                prompt = req["prompt"]
                if not isinstance(prompt, str):
                    raise ValueError("prompt: a text")
                # parse_special (default true): false reads control-token spellings in the text as plain
                # text, so a client that renders its own prompt can tokenize message text that cannot open a turn
                parse_special = req.get("parse_special", True)
                if not isinstance(parse_special, bool):
                    raise ValueError("parse_special: true or false")
                ids = svc.tok.encode(prompt, parse_special=parse_special)
            else:
                # Match the OpenAI route's effective request settings. In particular, shared/config reasoning
                # defaults change the rendered prompt, and a forced tool call with thinking disabled is written
                # into the prompt before generation. Counting either request without these transformations gives
                # clients a prompt length different from the one the engine reads.
                req = svc.with_shared(req, "openai")
                messages, tools, kw = openai_to_messages(req)
                require_messages(messages)
                no_tools = tool_choice_of(req.get("tool_choice"))[0] == "none"
                if (not no_tools) and req.get("strata_mcp") is True and svc.mcp is not None:
                    raise ValueError("strata_mcp is not counted: the MCP tools a chat request adds are not part of this "
                                     "count; send the request without it")
                force = None if no_tools else svc.force_text(forced_call(req.get("tool_choice"), tools))
                _q4_dir_pos = "end" if getattr(svc, "family", None) == "qwen4" else "system"
                messages, validator = prepare_format(req.get("response_format"), messages, with_tools=bool(tools) and not no_tools,
                                                     default_position=_q4_dir_pos)   # its schema is written into the prompt
                if validator is not None and req.get("strata_mcp"):
                    raise ValueError("structured response_format with MCP is not supported")   # as the chat route says it
                kw["add_generation_prompt"] = bool(req.get("add_generation_prompt", True))
                prompt_tools = None if (no_tools and getattr(svc, "nemochonk", False) and not svc._supports_logit_bias()) else tools
                ids = svc.encode_prompt(messages, prompt_tools, kw, store=False)
                if force and not thinking_enabled(kw):
                    ids = ids + svc.tok.encode(force, parse_special=True)
                images = images_of(messages)
                if images:
                    ids, _ = svc.expand_image_tokens(images, ids, count_only=True)
            self._json(200, {"count": len(ids), "tokens": ids,
                             "max_model_len": svc.reported_ctx(), "token_strs": None})

        def _detokenize(self, req):
            """POST /detokenize: token ids back to their text - the model does not run.  Standard tokenizer API shape:
            'tokens' in; the text out as 'content' and 'prompt' (vLLM)."""
            ids = req.get("tokens")
            if not isinstance(ids, list) or not all(type(t) is int and t >= 0 for t in ids):
                raise ValueError("tokens: a list of token ids")
            n_vocab = len(getattr(svc.tok, "tokens", ())) or None
            bad = [t for t in ids if n_vocab and t >= n_vocab]
            if bad:
                raise ValueError(f"tokens: {bad[0]} is outside the vocabulary (0..{n_vocab - 1})")
            try:
                text = svc.tok.decode(ids)
            except (IndexError, ValueError) as e:
                raise ValueError(f"tokens: an id this tokenizer does not have ({e})") from None
            self._json(200, {"content": text, "prompt": text})

        def _count_tokens(self, req):
            """Anthropic's token count, which Claude Code asks for its context figures: the prompt this server would
            read for the same request, rendered and tokenized - the model does not run."""
            # #6460: read client's own thinking request BEFORE with_shared injects server defaults
            raw_effort = (req.get("output_config") or {}).get("effort") if isinstance(req.get("output_config"), dict) else None
            asked_thinking = (req.get("thinking") is not None or bool(raw_effort)
                              or req.get("reasoning_budget_tokens") is not None)
            req = svc.with_shared(req, "anthropic")
            messages, tools, kw = anthropic_to_messages(req, svc.anthropic_think_unasked)
            stop_strings(req)                                 # the same 400 as the request itself would get
            check_request_sampling(req)                       # ... likewise a sampling field of the wrong type
            ids = svc.encode_prompt(messages, tools, kw, store=False)
            ctx_limit = int(getattr(svc.engine, "max_context", 0) or 0)
            near_limit = bool(ctx_limit >= 32768 and len(ids) >= int(ctx_limit * 0.85))
            if not asked_thinking and near_limit and thinking_enabled(kw):
                kw_no_think = {**kw, "enable_thinking": False}
                if getattr(svc, "family", None) in ("hy4-flash", "hy4"):
                    kw_no_think["reasoning_effort"] = "no_think"
                ids = svc.encode_prompt(messages, tools, kw_no_think, store=False)
            self._json(200, {"input_tokens": len(ids)})

        def _anthropic(self, req):
            fmt = anthropic_output_format(req)             # the client's own carrier, before the shared settings fill in
            # #6460: capture client's own thinking/effort/budget BEFORE with_shared injects server defaults
            raw_effort = (req.get("output_config") or {}).get("effort") if isinstance(req.get("output_config"), dict) else None
            asked_thinking = (req.get("thinking") is not None or bool(raw_effort)
                              or req.get("reasoning_budget_tokens") is not None)
            req = svc.with_shared(req, "anthropic")
            req = {k: v for k, v in req.items() if k != "prompt_cache_key"}      # accepted and ignored on this route
            messages, tools, kw = anthropic_to_messages(req, svc.anthropic_think_unasked)
            self._no_local_images(messages)
            callable_tools, deferred = anthropic_tools(req)     # #4663: the deferred tools are callable, unlisted
            # #8649 / #7546: Anthropic's {"type": "none"} keeps the tools in the prompt (the KV prefix, and
            # /v1/messages/count_tokens renders the same prompt): no call is read and the engine bans the dialect's opener.
            no_tools = tool_choice_of(req.get("tool_choice"))[0] == "none"
            if no_tools:
                callable_tools, deferred = None, False
            has_tools = bool((callable_tools or req.get("strata_mcp")) and not no_tools)
            messages, validator = prepare_format(fmt, messages, with_tools=has_tools)
            svc.load()
            if "lora" in req:
                head_lora.keys(svc.engine, req)
            force = None if no_tools else svc.force_text(forced_call(req.get("tool_choice"), tools, callable_tools))   # "any" / {"type": "tool", "name": N}
            max_new = token_limit(req.get("max_tokens"), "max_tokens") or 0   # 0/-1: the rest of the context
            svc.reasoning_budget(req)                         # a bad value is a 400 before anything is sent
            stop_strings(req)                                 # ... and so is a bad stop / stop_sequences
            check_request_sampling(req)                       # ... and a sampling field of the wrong type
            if svc.validate_mongrelkv_request(req, endpoint="anthropic") is not None:
                kw["enable_thinking"] = False
            svc.validate_loop_request(req)                    # ... and an unsupported loop_passes value
            cancel = threading.Event()
            self._watch_client(cancel)                       # #430 #431 (#1999: before prepare, which can take long)
            prompt_tools = None if (no_tools and getattr(svc, "nemochonk", False) and not svc._supports_logit_bias()) else tools
            try:
                ids, thinking, max_new = svc.prepare(messages, prompt_tools, kw, max_new, force=force, req=req, cancel=cancel)
            except ContextOverflow as e:
                raise ValueError(e.anthropic_text()) from None       # #4838: Anthropic's own wording first, Strata's sentence after it
            # #6460: Claude Code's auto-compaction summary omits `thinking` and runs near the context limit. Under the
            # default `"anthropic_thinking": "model"`, unasked thinking can burn the little remaining output room and
            # produce an empty summary ("summarization produced empty response"). Disable unasked thinking when the
            # request did not ask for thinking/effort/budget and the prompt is near the context ceiling.
            ctx_limit = int(getattr(svc.engine, "max_context", 0) or 0)
            req_max = token_limit(req.get("max_tokens"), "max_tokens") or 0
            near_limit = bool(ctx_limit >= 32768 and len(ids) >= int(ctx_limit * 0.85))
            if thinking and not asked_thinking and near_limit and thinking_enabled(kw):
                kw_no_think = {**kw, "enable_thinking": False}
                if getattr(svc, "family", None) in ("hy4-flash", "hy4"):
                    kw_no_think["reasoning_effort"] = "no_think"
                try:
                    ids, thinking, max_new = svc.prepare(messages, prompt_tools, kw_no_think, req_max, force=force, req=req, cancel=cancel)
                except ContextOverflow as e:
                    raise ValueError(e.anthropic_text()) from None
            _debug_req("anthropic", req, messages, tools, max_new, thinking, len(ids))
            events = anthropic_events(svc, req, ids, thinking, callable_tools, max_new, cancel, force=force,
                                      deferred=deferred, parse_tools=not no_tools, validator=validator)
            events = self._capture(events, "anthropic")
            if not req.get("stream"):
                return self._json(200, anthropic_collect(events))
            self._sse()
            try:
                for item in events:
                    if item is None:
                        self.wfile.write(b": keep-alive\n\n")
                    else:
                        name, e = item
                        self.wfile.write(f"event: {name}\n".encode() + b"data: " +
                                         json.dumps(e, ensure_ascii=False).encode() + b"\n\n")
                    self.wfile.flush()
            except OSError as e:
                self._note(outcome="disconnected")
                svc.note_client_disconnect(cancel, f"writing to the client failed ({type(e).__name__})")
                events.close()
            except EngineDied as e:                          # mid-stream: Anthropic's error event
                err = {"type": "error", "error": {"type": "api_error", "message": died_note(e)}}
                self._note(error=err["error"])
                self.wfile.write(b"event: error\ndata: " + json.dumps(err).encode() + b"\n\n")
            except StructuredOutputError as e:               # the held answer failed its schema: the error event
                err = {"type": "error", "error": {"type": "structured_output_failed", "message": str(e)}}
                self._note(error=err["error"])
                self.wfile.write(b"event: error\ndata: " + json.dumps(err).encode() + b"\n\n")
            except QueueWaitExpired as e:
                err = {"type": "error", "error": {"type": "rate_limit_error", "code": "queue_wait_timeout",
                                                   "message": str(e)}}
                self._note(error=err["error"])
                self.wfile.write(b"event: error\ndata: " + json.dumps(err).encode() + b"\n\n")
            except ValueError as e:                          # the engine's ERR after the stream started
                err = {"type": "error", "error": {"type": "api_error", "message": str(e)}}
                self._note(error=err["error"])
                self.wfile.write(b"event: error\ndata: " + json.dumps(err).encode() + b"\n\n")
            except (GpuBusy, EngineStarting, EngineStuck, ModelBusy) as e:   # _post would write HTTP into the stream's body
                self._anthropic_failed(str(e), "overloaded_error" if isinstance(e, GpuBusy) else "api_error")
            except ClientGone:
                raise
            except Exception:                                # no silent end: the client would take it for a whole answer
                self._anthropic_failed(self._stream_crashed(), "api_error")

        def _anthropic_failed(self, message, kind):
            err = {"type": "error", "error": {"type": kind, "message": message}}
            self._note(error=err["error"])
            try:
                self.wfile.write(b"event: error\ndata: " + json.dumps(err).encode() + b"\n\n")
            except OSError:
                self._note(outcome="disconnected")

    return Handler


def lan_addresses() -> list[str]:
    """This PC's IPv4 addresses on its networks (what another device types in), without loopback/link-local."""
    import socket
    first, ips = None, set()
    try:                                                # the address of the default route; sends nothing (UDP)
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))
            first = s.getsockname()[0]
    except OSError:
        pass
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ips.add(info[4][0])
    except OSError:
        pass
    ok = lambda ip: ip and not ip.startswith(("127.", "169.254.", "0."))
    return ([first] if ok(first) else []) + sorted(ip for ip in ips if ok(ip) and ip != first)


def host_names_for(bind_host: str, allowed_hosts=(), trusted_origins=()) -> set[str]:
    """Every name this server answers to besides an IP address: localhost, the address it listens on, the config's
    allowed_hosts and trusted_origins' hosts, and - listening beyond this PC (0.0.0.0 or a LAN address) - this PC's
    name and LAN addresses (the LAN addresses matter for the Origin check, which takes no IP on trust)."""
    names = set(LOOPBACK_NAMES)
    bind = host_name(bind_host)
    if bind and bind not in ("0.0.0.0", "::"):
        names.add(bind)
    if bind not in LOOPBACK_NAMES:
        try:
            pc = socket.gethostname().lower()
            names.update((pc, pc + ".local"))
        except OSError:
            pass
        names.update(("host.docker.internal", *lan_addresses()))
    names.update(x for x in allowed_hosts if x != "*")
    names.update(filter(None, (host_name(o.split("://", 1)[-1]) for o in trusted_origins)))
    return names


class KeyLimits:
    """#5004 (the config's "api_keys"): what each key may have in flight, and what that leaves the others.

    A request counts against the key it arrived with from the moment it enters `Service.run()` to the moment it
    ends: the queue wait, the prompt read and the generation all count.  While its key is at a limit the request
    waits - the queue's own kind of wait: `queue_timeout` bounds it and the same 429 answers its expiry, and a
    client that hangs up mid-wait ends it (ClientGone, as for a prepared request whose client left).

    * "max_concurrent": how many requests of that key the server holds at once.
    * "reserved_capacity": slots of a "parallel" server that only this key may sit on.  Every other key's reach
      shrinks by it - the others may hold at most `slots - reserved` at once, whether this key is using its
      reservation or not: a reserved slot waits empty rather than being borrowed.  Nothing is ever moved off a
      slot a request already holds (there is no preemption): the reservation holds at the next admission.

    A key with no entry (a plain "api_key") shares `slots - every reservation`, and so does a request whose key
    the server accepts but the block does not name.  Names are what GET /status and the logs show; the keys
    themselves never leave the config.  The class exists only when the config lists "api_keys" - without it
    nothing is counted and admission is exactly as before."""

    OTHER = "(other keys)"                 # the shared bucket; api_key_limits_of refuses it as a name

    def __init__(self, policies, slots):
        self.policies = policies                      # api_key_limits_of()'s rows, in config order
        self.by_key = {p["key"]: p for p in policies}
        self.reserved_all = sum(p["reserved_capacity"] for p in policies)
        self.slots = slots                            # callable: the engine's slots right now (its batch)
        self.held = collections.Counter()             # name -> requests inside (self.OTHER for unlisted keys)
        self.cv = threading.Condition()

    def _row(self, key):
        pol = self.by_key.get(key) if key is not None else None
        return pol, self.OTHER if pol is None else pol["name"]

    def _reach(self, pol) -> int:
        # the slots this bucket may sit on: its own key's reservation counts for it, no other key's does
        return max(0, self.slots() - (self.reserved_all - (pol["reserved_capacity"] if pol else 0)))

    def _room(self, pol, name) -> bool:
        reach = self._reach(pol)
        if pol is not None and pol["max_concurrent"] is not None:
            reach = min(reach, pol["max_concurrent"])
        return self.held[name] < reach

    def acquire(self, key, cancel=None, deadline=None) -> None:
        """Wait until this key's figures leave room, then count the request.  Raises QueueWaitExpired when
        `deadline` runs out (the handler turns it into the same 429 the engine queue's wait gets) and ClientGone
        when `cancel` says the client already left."""
        pol, name = self._row(key)
        with self.cv:
            while not self._room(pol, name):
                if cancel is not None and cancel.is_set():
                    raise ClientGone(f"the client disconnected while {name} waited for its api_keys limit to free")
                left = deadline - time.monotonic() if deadline is not None else None
                if left is not None and left <= 0:
                    raise QueueWaitExpired(f"the inference queue wait deadline expired while {name} was at its "
                                           "api_keys limit; retry later")
                self.cv.wait(0.25 if left is None else min(0.25, left))
            self.held[name] += 1

    def release(self, key) -> None:
        pol, name = self._row(key)
        with self.cv:
            self.held[name] -= 1
            self.cv.notify_all()

    def snapshot(self):
        """What GET /status shows: names, counts and limits - never a key."""
        return {"slots": self.slots(),
                "keys": [{"name": p["name"], "inflight": self.held[p["name"]],
                          "max_concurrent": p["max_concurrent"], "reserved_capacity": p["reserved_capacity"]}
                         for p in self.policies],
                "unlisted": {"inflight": self.held[self.OTHER], "max": self._reach(None)}}


def api_key_limits_of(value, slots: int):
    """#5004 (the config's "api_keys"): per-key admission limits, keyed by the key itself.  Every entry is a key
    the server accepts, like the ones in "api_key"; its object names what that key may do:

        "api_keys": {
            "hermes-key":       {"name": "hermes", "max_concurrent": 1},
            "home-assistant-key": {"name": "home assistant", "max_concurrent": 1, "reserved_capacity": 1}
        }

    "max_concurrent": requests of that key at once (default: as many as its reach).  "reserved_capacity": slots
    of a "parallel" server kept for this key alone (default 0).  "name": what GET /status and the logs call it
    (default: "key 1", "key 2", ... in order).  Like origins_of, a wrong entry stops the start rather than
    limiting less or more than meant: a value that is not a whole number, a key that is empty or "none", a field
    the server does not know, two entries sharing a name, or reservations that leave some key no slot at all
    (`slots` is the "parallel" the server starts with; KeyLimits follows the engine's own batch from then on).
    A wrong entry is named by its place in the block ("entry 2"), never by its key: a start that fails is read
    off the console and pasted into reports, and the keys themselves stay inside the config.
    Returns [{"key", "name", "max_concurrent", "reserved_capacity"}] in config order."""
    if value is None or value == "" or value == {}:
        return []
    if not isinstance(value, dict):
        raise ValueError('api_keys must be an object: {"the-key": {"max_concurrent": ..., "reserved_capacity": ...}}')
    out = []
    for i, (key, pol) in enumerate(value.items(), 1):
        key = str(key).strip()
        if not key or key.lower() == "none":
            raise ValueError(f'api_keys entry {i} is not a usable key (empty, or "none")')
        pol = {} if pol is None else pol
        if not isinstance(pol, dict):
            raise ValueError(f"api_keys entry {i} must be an object (or null)")
        unknown = sorted(set(pol) - {"name", "max_concurrent", "reserved_capacity"})
        if unknown:
            raise ValueError(f'api_keys entry {i} says {", ".join(map(repr, unknown))}, '
                             "which is not a limit (the fields are name, max_concurrent, reserved_capacity)")
        name = str(pol.get("name") or f"key {i}").strip() or f"key {i}"
        if name == KeyLimits.OTHER:
            raise ValueError(f'api_keys entry {i} may not be named "{KeyLimits.OTHER}"')
        mc = pol.get("max_concurrent")
        if mc is not None and (isinstance(mc, bool) or not isinstance(mc, int) or mc < 1):
            raise ValueError(f"api_keys entry {i}: max_concurrent must be a whole number of requests, at least 1")
        rc = pol.get("reserved_capacity")
        if rc is None:
            rc = 0
        if isinstance(rc, bool) or not isinstance(rc, int) or rc < 0:
            raise ValueError(f"api_keys entry {i}: reserved_capacity must be a whole number of slots, 0 or more")
        out.append({"key": key, "name": name, "max_concurrent": mc, "reserved_capacity": rc})
    if len({p["name"] for p in out}) != len(out):
        raise ValueError("api_keys: two entries share a name; names must differ (GET /status shows them)")
    reserved_all = sum(p["reserved_capacity"] for p in out)
    for p in out:
        if slots - (reserved_all - p["reserved_capacity"]) < 1:
            raise ValueError(f'api_keys: the reservations of the other keys leave "{p["name"]}" no slot of a '
                             f"{slots}-slot server (raise \"parallel\" or lower \"reserved_capacity\")")
        if p["max_concurrent"] and p["max_concurrent"] > slots - (reserved_all - p["reserved_capacity"]):
            print(f'[strata] api_keys: "{p["name"]}" may run {p["max_concurrent"]} at once, but only '
                  f"{slots - (reserved_all - p['reserved_capacity'])} of the {slots} slots are its reach (the rest "
                  "are reserved): the limit that holds is the reach", flush=True)
    if reserved_all >= slots:
        print("[strata] api_keys: the reservations cover every slot: a request with a key that has no "
              "reserved_capacity of its own never gets one", flush=True)
    return out


def serve(svc: Service, host="127.0.0.1", port=8095) -> ThreadingHTTPServer:
    svc.host_names = host_names_for(host, svc.allowed_hosts, svc.trusted_origins)
    svc.start_telemetry()
    httpd = Server((host, port), make_handler(svc))
    httpd.svc = svc
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd


def refresh_qwen4_gguf_profile(cfg: dict, env: dict) -> None:
    """Publish the managed CUDA GGUF profile on Load, before the engine reads it."""
    from strata_control import qwen4_family

    if str(cfg.get("backend") or "cuda").strip().lower() != "cuda" or not qwen4_kind.is_qwen4(cfg):
        return
    build = qwen4_family.build_of_model_name(cfg.get("model_name"))
    if build and not qwen4_family.is_gguf_build(build):
        return
    args = cfg.get("args") or []
    custom = user_args.capture(cfg)
    if "--expert-profile" in custom or "--native" in custom or "--ple-gguf" in custom:
        return
    if "--ple-gguf" not in args or "--expert-profile" not in args[:-1]:
        return
    trunk = qwen4_family.model_arg(args)
    profile = Path(args[args.index("--expert-profile") + 1])
    if not trunk or profile != Path(trunk).parent / qwen4_family.GGUF_PROFILE_FILE:
        return
    profile = Path(cfg.get("cwd") or ".") / profile
    try:
        if profile.is_symlink() or profile.parent.resolve() != profile.parent.absolute() or not profile.parent.is_dir():
            return
        action = qwen4_family.ensure_gguf_profile(profile, env=env)
    except (OSError, RuntimeError):                    # a busy or read-only directory should not stop the model
        return
    if action in ("calibrated", "migrated"):
        print(f"[strata] calibrated Qwen4 expert profile: {profile}", flush=True)


_SHAPE_BY_NAME = {
    "qwen4": "q4_lite",
    "qwen4-35b-a3b": "q4_lite",
    "qwen4exp_q4_lite": "q4_lite",
    "q4_lite": "q4_lite",
    "muse": "glimmer",
    "glimmer": "glimmer",
    "muse-glimmer": "glimmer",
    "hy4": "hy4",
    "hy4-flash": "hy4",
    "hy4flash": "hy4",
    "nemochonk": "nemochonk",
    "deepseek41": "dsv41",
    "dsv41": "dsv41",
    "inkling": "inkling2",
    "inkling2": "inkling2",
    "inkling2_loop": "inkling2",
    "inkling-2-mini": "inkling2",
    "ling32": "ling32",
    "ling-3.2-air": "ling32",
}

_SHAPE_BY_EXE = {
    "strata-q4-lite": "q4_lite",
    "strata-glimmer": "glimmer",
    "strata-muse": "glimmer",
    "strata-hy4": "hy4",
    "strata-nemochonk": "nemochonk",
    "strata-dsv41": "dsv41",
    "strata-inkling": "inkling2",
    "strata-ling32": "ling32",
}

_NON_ROLLBACK_START_REFUSAL = re.compile(
    r"did not report READY within|timed?[ -]?out|killed by signal 9\b|\bsigkill\b|oom-killer|systemd-oomd|"
    r"unknown argument|unknown option|unrecognized option|missing required|no such file|"
    r"cannot open|failed to open|permission denied|bad magic|split\.tensors\.count|"
    r"address already in use|port .*in use|^ncx: output LoRA configuration:",
    re.I,
)


def _shape_of_config(cfg: dict | None, exe: str | None = None) -> str | None:
    """Resolve the shape engine name (`q4_lite`, `glimmer`, `hy4`, `nemochonk`, `dsv41`, `inkling2`, `ling32`) from
    a run config's component reference, executable path (`.../shapes/<shape>/engine/...`), arch, or family."""
    from strata_control import shape_engine
    cfg = cfg if isinstance(cfg, dict) else {}
    for ref in (cfg.get("_component_exe_ref"), cfg.get("exe")):
        if engine_component.is_reference(ref):
            shape = shape_engine.shape_of_component(engine_component.reference_component(ref))
            if shape:
                return shape
    raw_exe = exe or (cfg.get("exe") if isinstance(cfg.get("exe"), str) and not engine_component.is_reference(cfg.get("exe")) else None)
    if raw_exe:
        try:
            p = Path(str(raw_exe))
            # <components>/shapes/<shape>/engine/<pkg>/<exe> or <components>/<shape>/<pkg>/<exe>
            if p.parent.parent.name.lower() == "engine" and p.parent.parent.parent.parent.name.lower() == "shapes":
                cand = p.parent.parent.parent.name
                if shape_engine.valid(cand):
                    return cand
            if shape_engine.valid(p.parent.parent.name):
                return p.parent.parent.name
            manifest_path = p.parent / engine_component.MANIFEST
            if manifest_path.is_file():
                try:
                    comp = json.loads(manifest_path.read_text(encoding="utf-8-sig")).get("component")
                    shape = shape_engine.shape_of_component(comp)
                    if shape:
                        return shape
                except (OSError, ValueError):
                    pass
            stem = p.stem.lower()
            if stem in _SHAPE_BY_EXE:
                return _SHAPE_BY_EXE[stem]
        except (OSError, ValueError):
            pass
    for key in ("arch", "family"):
        val = str(cfg.get(key) or "").strip().lower()
        if val in _SHAPE_BY_NAME:
            return _SHAPE_BY_NAME[val]
    return None


def _should_rollback_unproven_start(exc: Exception) -> bool:
    """N8 (#12278): True when a first-start `EngineDied` looks like an engine startup crash (e.g. SIGSEGV/SIGABRT/
    SIGILL/0xC0000005/fatal GPU error/empty exit before READY), NOT a timeout, OOM, SIGKILL, or config/file refusal."""
    if not isinstance(exc, EngineDied) or isinstance(exc, (EngineClosing, EngineSilent)):
        return False
    if getattr(exc, "restarts", True) is False:
        return False
    msg = str(exc or "")
    if is_oom_error(msg) or _NON_ROLLBACK_START_REFUSAL.search(msg):
        return False
    return True


def _env_after_rollback(env: dict | None, from_folder: str | None, new_pkg: Path) -> dict:
    """Return a copy of `env` with library search paths from the crashed `from_folder` removed and `new_pkg` prepended."""
    out = dict(env or {})
    var = "PATH" if os.name == "nt" else ("DYLD_LIBRARY_PATH" if sys.platform == "darwin" else "LD_LIBRARY_PATH")
    existing = [p for p in str(out.get(var) or "").split(os.pathsep) if p]
    if from_folder:
        bad = from_folder.lower()
        existing = [p for p in existing if bad not in Path(p).parts and bad not in p.replace("\\", "/").lower().split("/")]
    new_dirs = [str(d) for d in engine_component.package_lib_dirs(Path(new_pkg))]
    seen = set()
    merged = []
    for d in [*new_dirs, *existing]:
        norm = os.path.normcase(os.path.normpath(d))
        if norm not in seen:
            seen.add(norm)
            merged.append(d)
    if merged:
        out[var] = os.pathsep.join(merged)
    return out


def _try_rollback_unproven_first_start(cfg: dict, exe: str, exc: Exception, *, offline: bool = False,
                                       batch_telemetry=None):
    """N8 (#12278): roll back an unproven shape engine on first-start `EngineDied`, re-resolving exe, lib_dirs,
    vision paths, and child env cleanly to the previous working package. Returns `(rb_cfg, rb_exe, rb_env, res)` or None."""
    if not _should_rollback_unproven_start(exc):
        return None
    shape = _shape_of_config(cfg, exe)
    if not shape:
        return None
    try:
        from strata_control import shape_engine
    except Exception:  # noqa: BLE001
        return None
    unp = shape_engine.unproven_info(shape)
    if unp is None:
        return None
    # Verify the failing exe belongs to the unproven folder when running out of shapes/<shape>/engine/<folder>
    try:
        p = Path(str(exe))
        if p.parent.parent.name.lower() == "engine" and p.parent.name != unp.get("folder"):
            return None
    except (OSError, ValueError):
        pass
    why = (str(exc).strip().splitlines() or [type(exc).__name__])[0][:240]
    res = shape_engine.rollback_unproven(shape, reason=why, oom=is_oom_error(str(exc)))
    if not res.get("rolled_back"):
        return None
    engine_component.clear_resolve_cache()
    rb_cfg = dict(cfg)
    from_folder = res.get("from_folder")
    if from_folder and isinstance(rb_cfg.get("lib_dirs"), list):
        bad = str(from_folder).lower()
        rb_cfg["lib_dirs"] = [d for d in rb_cfg["lib_dirs"] if bad not in str(d).replace("\\", "/").lower().split("/")]
    ref = cfg.get("_component_exe_ref") or shape_engine.reference(shape)
    rb_cfg["exe"] = ref
    rb_cfg = with_component_engine(rb_cfg)
    rb_exe = rb_cfg["exe"]
    rb_env = _env_after_rollback(child_env(rb_cfg, offline=offline), from_folder, Path(rb_exe).parent)
    configure_batch_telemetry_env(rb_env, rb_cfg, batch_telemetry)
    print(f"[strata] N8: unproven {shape} engine ({res.get('from_version')}) failed to start ({why}); "
          f"going back to {res.get('to_folder')} ({rb_exe})", flush=True)
    return rb_cfg, rb_exe, rb_env, res


def start_engine_or_fallback(cfg: dict, exe: str, effort_end: list[str] | None, env: dict, lazy: bool, tok, *, offline: bool = False,
                             batch_telemetry=None):
    """Start the run config's engine. On first-start `EngineDied` of an unproven shape engine (N8, #12278), automatically
    roll back once to the previous package and retry with its exe/libs/vision. A config written for the all-cards split
    engine (strata_control/split_engine.py) carries the normal layer-split config under "split_fallback": if that engine
    refuses or fails to come up, say so in one plain line and start the normal one instead."""
    fb = cfg.get("split_fallback")
    extra = [*(effort_end or []), *loop_think_id_args(cfg, exe, tok)]
    try:
        return StrataEngine(exe, engine_args(cfg, exe) + extra, cwd=cfg.get("cwd"), log=cfg.get("log"), env=env, lazy=lazy,
                            retry_args=mtp_retry_args(cfg, exe, extra or None), retry_vram_args=nodraft_retry_args(cfg, exe, extra or None),
                            inkling=inkling_kind.is_inkling(cfg), muse=muse_kind.is_muse(cfg))
    except Exception as e:
        rolled = _try_rollback_unproven_first_start(cfg, exe, e, offline=offline, batch_telemetry=batch_telemetry)
        if rolled is not None:
            rb_cfg, rb_exe, rb_env, res = rolled
            rb_effort = effort_end_args(rb_cfg, rb_exe, tok)
            rb_extra = [*(rb_effort or []), *loop_think_id_args(rb_cfg, rb_exe, tok)]
            try:
                engine = StrataEngine(rb_exe, engine_args(rb_cfg, rb_exe) + rb_extra, cwd=rb_cfg.get("cwd"), log=rb_cfg.get("log"),
                                      env=rb_env, lazy=lazy, retry_args=mtp_retry_args(rb_cfg, rb_exe, rb_extra or None),
                                      retry_vram_args=nodraft_retry_args(rb_cfg, rb_exe, rb_extra or None),
                                      inkling=inkling_kind.is_inkling(rb_cfg), muse=muse_kind.is_muse(rb_cfg))
                engine._unproven_rollback = res
                engine._rolled_back_cfg = rb_cfg
                engine._rolled_back_env = rb_env
                engine.info["unproven_rollback"] = res
                return engine
            except Exception as e2:
                e = e2
        if not isinstance(fb, dict) or not fb.get("exe"):
            raise
        msg = str(e).strip()
        why = msg.splitlines()[0][:200] if msg else type(e).__name__
        # the engine's own reason ("sfnx: failed: ..." in its log tail, which the exception carries) is what a person needs to read
        own = next((ln.split("sfnx: failed: ", 1)[1].strip() for ln in reversed(msg.splitlines()) if "sfnx: failed: " in ln), "")
        if own:
            why = own[:300]
        log = cfg.get("log")
        if log:                                     # the normal engine writes the same log file: keep the split engine's
            try:
                os.replace(log, str(log) + ".split-engine")
            except OSError:
                pass
        print(f"[strata] The all-cards split engine could not start ({why}). Starting the normal layer split instead.", flush=True)
    cfg2 = {k: v for k, v in cfg.items() if k not in SPLIT_KEYS + ("exe", "args", "env", "layer_split", "replicas", "user_args", "drafting")}
    cfg2.update(fb)
    cfg2 = with_component_engine(cfg2)
    if engine_component.is_reference(cfg2["exe"]):
        exe2 = _component_exe(cfg2["exe"], cfg2)
    else:
        exe2 = cfg2["exe"] if os.path.isabs(cfg2["exe"]) else os.path.abspath(os.path.join(cfg2.get("cwd") or ".", cfg2["exe"]))
    env2 = child_env(cfg2, offline=offline)
    configure_batch_telemetry_env(env2, cfg2, batch_telemetry)
    effort2 = effort_end_args(cfg2, exe2, tok)
    extra2 = [*(effort2 or []), *loop_think_id_args(cfg2, exe2, tok)]
    engine = StrataEngine(exe2, engine_args(cfg2, exe2) + extra2, cwd=cfg2.get("cwd"), log=cfg2.get("log"), env=env2, lazy=lazy,
                          retry_args=mtp_retry_args(cfg2, exe2, extra2 or None), retry_vram_args=nodraft_retry_args(cfg2, exe2, extra2 or None),
                          inkling=inkling_kind.is_inkling(cfg2), muse=muse_kind.is_muse(cfg2))
    engine.info["split_fallback"] = True
    return engine


def start_replicas(cfg: dict, groups: list[list[int]], exe: str, effort_end: list[str], lazy: bool,
                   *, offline: bool = False):
    """Opt-in data-parallel replicas (serve/replicas.py): one StrataEngine per card group, each with its own cards, log
    and CPU cores, started together; the ReplicaEngine in front spreads the requests."""
    from serve import replicas as rp
    n = len(groups)
    cpus = rp.cpu_sets(n, cfg.get("replica_cpus") is not False)
    print(f"[strata] {n} replicas on the cards {' | '.join(','.join(map(str, g)) for g in groups)}"
          f"{' (own CPU cores each)' if cpus else ''}: requests go to the least busy one, a conversation back to its own",
          flush=True)
    engines: list = [None] * n
    errors: list = []
    arena, arena_note = rp.shared_arena_plan(cfg, n)         # opt-in: one copy of the experts in RAM for all replicas
    if arena_note:
        print(f"[strata] {arena_note}", flush=True)

    def one(i: int):
        rc = rp.replica_cfg(cfg, i, groups[i])
        if arena:
            rc["args"] = list(rc["args"]) + ["--shared-expert-arena", arena]
        try:
            engines[i] = StrataEngine(exe, engine_args(rc, exe) + effort_end, cwd=rc.get("cwd"), log=rc.get("log"),
                                      env=child_env(rc, offline=offline), lazy=lazy, cpus=cpus[i] if cpus else None,
                                      retry_args=mtp_retry_args(rc, exe, effort_end), retry_vram_args=nodraft_retry_args(rc, exe, effort_end),
                                      inkling=inkling_kind.is_inkling(rc), muse=muse_kind.is_muse(rc))
        except BaseException as e:        # noqa: BLE001
            errors.append((i, e))
    rc0 = rp.replica_cfg(cfg, 0, groups[0])
    try:
        warn_budget_over_ram(engine_args(rc0, announce=False) if "args" in rc0 else [])
    except ValueError as e:
        raise SystemExit(f"[strata] config {e}")
    if os.environ.get("STRATA_REPLICA_START", "") == "serial":
        for i in range(n):
            one(i)
    else:
        ts = [threading.Thread(target=one, args=(i,)) for i in range(n)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
    if errors and arena and len(errors) < n:
        # a replica that died while it was reading the experts into the shared arena (or any other one that failed) while
        # another one is up: the living engine took the read over (the state word in the arena), so start the failed ones
        # once more on the same arena instead of giving up the sharing
        failed = sorted(i for i, _ in errors)
        errors.clear()
        print(f"[strata] replica(s) {', '.join(map(str, failed))} did not start; starting again on the shared expert arena",
              flush=True)
        for i in failed:
            one(i)
    if errors:
        for e in engines:
            if e is not None:
                try:
                    e.close()
                except Exception:        # noqa: BLE001
                    pass
        rp.remove_arena(arena)
        i, e = errors[0]
        if arena:       # a shared arena that could not be made (no room in /dev/shm, a file of another pack): as before
            print(f"[strata] replica {i} did not start with the shared expert arena ({e}); starting every replica with "
                  "its own copy of the experts instead", flush=True)
            return start_replicas({**cfg, "replica_shared_arena": False}, groups, exe, effort_end, lazy, offline=offline)
        raise SystemExit(f"[strata] replica {i} did not start: {e}")
    load = int(cfg.get("replica_load_tokens") or rp.LOAD_TOKENS)
    eng = rp.ReplicaEngine(engines, load_tokens=load)
    if arena:
        eng.__dict__["arena_file"] = arena
        import atexit
        atexit.register(rp.remove_arena, arena)             # (a killed server leaves the file: the next start sweeps it)
    return eng


def start_split(cfg: dict, spec: dict, exe: str, effort_end: list[str], lazy: bool, *, offline: bool = False):
    """Opt-in split serving (serve/split.py): a prefill engine and a decode engine, one card each, the same model and the
    same session settings.  Started one after the other, so a shared expert arena is filled once; the SplitEngine in
    front hands a long prompt from the first to the second."""
    from serve import split as sp
    sp.check_cfg(cfg, spec)
    arena, arena_note = sp.arena_path(cfg, spec)
    work = sp.session_dir(spec)
    print(f"[strata] split serving: the prompt is read on card {spec['prefill_gpu']}, the answer is made on card "
          f"{spec['decode_gpu']} (prompts with {spec['min_prompt_tokens']}+ new tokens are handed over); {arena_note}",
          flush=True)
    engines = {}
    try:
        for role in ("prefill", "decode"):
            rc = sp.role_cfg(cfg, spec, role)
            if arena:
                rc["args"] = list(rc["args"]) + ["--shared-expert-arena", arena]
            if role == "prefill":
                warn_budget_over_ram(engine_args(rc, announce=False) if "args" in rc else [])
            engines[role] = StrataEngine(exe, engine_args(rc, exe) + effort_end, cwd=rc.get("cwd"), log=rc.get("log"),
                                         env=child_env(rc, offline=offline), lazy=lazy, retry_args=mtp_retry_args(rc, exe, effort_end),
                                         retry_vram_args=nodraft_retry_args(rc, exe, effort_end), inkling=inkling_kind.is_inkling(rc),
                                         muse=muse_kind.is_muse(rc))
    except BaseException:
        for e in engines.values():
            try:
                e.close()
            except Exception:        # noqa: BLE001
                pass
        shutil.rmtree(work, ignore_errors=True)
        raise
    return sp.SplitEngine(engines["prefill"], engines["decode"], min_tokens=spec["min_prompt_tokens"], work_dir=work,
                          arena_file=arena)


def arch_from_tokenizer(arch, pre):
    return arch or ("hy4-flash" if pre == "hy_v4" else None)


#: Universal ALL-GPU Dynamic Elastic Vision (v0.2.47): AMD HIP elastic Vision is ON by default on active
#: v0.2.47 engines (backed by non-VMM BankedSlabs in core q4_lite + UNLOAD/RELOAD in strata-vision-hip).
#: Mature Qwen3.8-Flash-Next configs (_is_flash_next_cfg) remain strictly untouched on their legacy v0.2.46 path.
VISION_ON_DEMAND_AMD_BY_DEFAULT = True
#: Flash-Next AMD default stays False so Qwen3.8-Flash-Next behavior is 100% unchanged from v0.2.46.
FLASH_NEXT_VISION_ON_DEMAND_AMD = False
#: Owner 11-11: on NVIDIA (and v0.2.47 HIP/SYCL) the on-demand reader holds no room back before the first picture
#: (apply_vision_defaults); the shrinking expert cache makes it.
VISION_NO_RESERVE_BY_DEFAULT = True


def _is_flash_next_cfg(cfg: dict) -> bool:
    """True for mature Qwen3.8-Flash-Next configs (zero-touch fence in v0.2.47);
    False for Qwen4 (q4_lite) and other active v0.2.47 engines."""
    if not isinstance(cfg, dict):
        return True
    if qwen4_kind.is_qwen4(cfg):
        return False
    arch = str(cfg.get("arch") or "").strip().lower()
    if arch and arch not in ("qwen", "qwen3", "qwen35", "qwen38", "flash_next", "swift", "coder"):
        return False
    name = str(cfg.get("model_name") or "").strip().lower()
    if name.startswith("qwen4"):
        return False
    return True


def vision_on_demand_by_default(cfg: dict) -> bool:
    """True when this config's GPU reader should start on demand without the config saying so.
    - Mature Qwen3.8-Flash-Next (_is_flash_next_cfg): keeps its exact v0.2.46 rule untouched (NVIDIA single-GPU,
      no --kv-grow / --batch / multi-GPU, AMD off unless FLASH_NEXT_VISION_ON_DEMAND_AMD).
    - Active v0.2.47 engines (Qwen4 q4_lite, etc.): Universal ALL-GPU Dynamic Elastic Vision across CUDA, HIP,
      and SYCL, including single-GPU, multi-GPU, --kv-grow, and --parallel/--batch (DGX Spark UMA stays resident)."""
    vis = cfg.get("vision")
    if not VISION_ON_DEMAND_BY_DEFAULT or not isinstance(vis, dict) or vis.get("gpu") is not True or "elastic" in vis:
        return False
    if sys.platform == "darwin":
        return False
    backend = cfg.get("backend")
    name = re.split(r"[\\/:]", str(vis.get("exe") or ""))[-1].lower()      # a path or a "component:..." reference
    if _is_flash_next_cfg(cfg):
        if vis.get("cuda_device") is not None:
            return False
        if backend not in (None, "cuda", "hip"):
            return False
        args = [str(a) for a in (cfg.get("args") or [])]
        if len(gpu_list(cfg)) > 1 or parallel_slots(cfg) or any(a in args for a in _ON_DEMAND_NOT_WITH):
            return False
        if backend == "hip":
            return FLASH_NEXT_VISION_ON_DEMAND_AMD and name in (vision_reader.GPU_READER, vision_reader.GPU_READER + ".exe") and bool(vis.get("cpu_exe"))
        if vision_reader.shared_memory_nvidia_host():
            return False
        return name in (vision_reader.CPU_READER, vision_reader.CPU_READER + ".exe")
    # Active v0.2.47 engines (q4_lite, etc.): CUDA, HIP, and SYCL, single- or multi-GPU, with --kv-grow & --batch!
    if backend not in (None, "cuda", "hip", "sycl"):
        return False
    if backend == "hip":
        return VISION_ON_DEMAND_AMD_BY_DEFAULT and name in (vision_reader.GPU_READER, vision_reader.GPU_READER + ".exe") and bool(vis.get("cpu_exe"))
    if backend == "sycl":
        return name in (vision_reader.SYCL_READER, vision_reader.SYCL_READER + ".exe") and bool(vis.get("cpu_exe"))
    if vision_reader.shared_memory_nvidia_host():      # DGX Spark 128 GB UMA: auto Warm-Keep resident
        return False
    return name in (vision_reader.CPU_READER, vision_reader.CPU_READER + ".exe")


def apply_vision_defaults(cfg: dict) -> dict:
    """cfg with the on-demand reader switched on (vision.elastic) where vision_on_demand_by_default says so; the same dict.
    - Mature Qwen3.8-Flash-Next: untouched v0.2.46 behavior.
    - Active v0.2.47 engines (q4_lite, etc.): enables elastic=True, _elastic_v0247=True (dynamic ask + immediate post-encode
      release + expert restore), and vram_elastic=True across CUDA, HIP, and SYCL with 0 MiB idle VRAM reserve."""
    if not vision_on_demand_by_default(cfg):
        return cfg
    flash_next = _is_flash_next_cfg(cfg)
    if flash_next:
        cfg["vision"] = {**cfg["vision"], "elastic": True}
        if VISION_NO_RESERVE_BY_DEFAULT and cfg.get("backend") != "hip" and "vram_elastic" not in cfg:
            cfg["vram_elastic"] = True
            return cfg
        args = list(cfg.get("args") or [])
        if "--vram-reserve-mib" not in args[:-1]:
            args += ["--vram-reserve-mib", str(VISION_RESERVE_MIB)]
        elif args[args.index("--vram-reserve-mib") + 1] == "700":
            args[args.index("--vram-reserve-mib") + 1] = str(VISION_RESERVE_MIB)
        cfg["args"] = args
        return cfg
    cfg["vision"] = {**cfg["vision"], "elastic": True, "_elastic_v0247": True}
    if VISION_NO_RESERVE_BY_DEFAULT and "vram_elastic" not in cfg:
        cfg["vram_elastic"] = True
        return cfg
    args = list(cfg.get("args") or [])
    if "--vram-reserve-mib" not in args[:-1]:
        args += ["--vram-reserve-mib", str(VISION_RESERVE_MIB)]
    elif args[args.index("--vram-reserve-mib") + 1] == "700":
        args[args.index("--vram-reserve-mib") + 1] = str(VISION_RESERVE_MIB)
    cfg["args"] = args
    return cfg


def main(argv=None, *, lifecycle_event=None, interrupt_exit_code: int = 0) -> int:
    """Serve until stopped. For as long as it runs this server holds the shared activity lease of the runtime folder (the same one `strata serve` and
    a runtime host take), so `strata update` and a calibration run see an engine that was started by running this file directly - the desktop app's
    source install does - and wait for it or refuse, instead of test-starting a second copy of the model beside it (#4463). A lease that cannot be
    taken (an exclusive holder, a runtime folder that is not usable) never stops the server.

    Its console output goes through a bounded queue (serve/nonblocking_out.py, #4479 / #2481): a console that stops taking output must not hold a
    request's turn, a cancel or an admission.  STRATA_BLOCKING_CONSOLE=1 turns it off (testers)."""
    quiet_crash_env()                                  # every child inherits it: no gdb on a user's machine (strata_control/childenv.py)
    limit_own_arenas()                                 # a server started by hand: glibc arenas capped as the managed one is (childenv.arena_env)
    arm_faulthandler()                                 # #5787: a native death names its Python line in this server's own output
    lease = None
    try:
        from strata_control import runtime as _runtime
        lease = _runtime.acquire_activity_lease(shared=True)
    except Exception:                                  # noqa: BLE001 - serving never depends on the lease
        lease = None
    last_run = lastrun.begin(os.environ.get("STRATA_RUNTIME_PROFILE")) if lastrun.wants(argv) else None   # P4b: says what happened to the last run, if it did not end normally
    try:
        if os.environ.get("STRATA_BLOCKING_CONSOLE") == "1":
            return _main(argv, lifecycle_event=lifecycle_event, interrupt_exit_code=interrupt_exit_code)
        from serve.nonblocking_out import decoupled_console
        with decoupled_console():
            return _main(argv, lifecycle_event=lifecycle_event, interrupt_exit_code=interrupt_exit_code)
    finally:
        lastrun.end(last_run)
        if lease is not None:
            try:
                os.close(lease)
            except OSError:
                pass


def max_tokens_from_config(cfg: dict):
    """The run config's optional top-level "max_tokens": the output cap a request gets when it asks for none, and
    the number /v1/models publishes as the model's limit.output, so a discovering client never asks past it. A
    positive whole number; anything else refuses to start the server (a typo'd cap should not quietly vanish).
    Absent or null: no cap, as before - a request that asks for none may use the rest of the context."""
    value = cfg.get("max_tokens")
    if value is None:
        return None
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or (isinstance(value, float) and not math.isfinite(value))     # json accepts Infinity and NaN
            or value != int(value) or value <= 0):
        raise SystemExit(f'[strata] config max_tokens={value!r}: expected a positive whole number of tokens '
                         f'(or leave the key out)')
    return int(value)


def _autocorrect_shape_config(cfg: dict) -> None:
    """Auto-correct misconfigured Hy4-Flash or Inkling-2-Mini run configs whose `--native` / `--model` points to a
    shape-engine `.strata`/`.gguf` file while `arch` / `exe` were left as the generic `strata-engine`."""
    if not isinstance(cfg, dict):
        return
    if not cfg.get("arch") and muse_kind.is_muse(cfg):
        cfg["arch"] = muse_kind.ARCH
    if not cfg.get("arch") and dsv41_kind.is_dsv41(cfg):
        cfg["arch"] = dsv41_kind.ARCH
    args = cfg.get("args")
    if not isinstance(args, list):
        return
    model_val = None
    for i, tok in enumerate(args):
        if tok in ("--native", "--model") and i + 1 < len(args):
            model_val = str(args[i + 1])
            break
    if not model_val:
        return
    base = model_val.replace("\\", "/").rsplit("/", 1)[-1].lower()
    exe = str(cfg.get("exe") or "")
    exe_base = exe.replace("\\", "/").rsplit("/", 1)[-1].lower()
    generic_exe = (not exe) or exe == "component:strata-engine" or exe_base in ("strata", "strata.exe")
    if dsv41_kind.is_dsv41(cfg) or dsv41_kind.is_dsv41_model_path(model_val):
        if cfg.get("arch") != dsv41_kind.ARCH:
            cfg["arch"] = dsv41_kind.ARCH
        if generic_exe:
            cfg["exe"] = dsv41_kind.REFERENCE
    elif hy4_kind.is_hy4_model_path(model_val) or ("--engram" in args and cfg.get("arch") != "hy4-flash" and not base.endswith(".gguf")):
        if cfg.get("arch") != hy4_kind.ARCH:
            cfg["arch"] = hy4_kind.ARCH
        if generic_exe:
            cfg["exe"] = hy4_kind.REFERENCE
    elif ling32_kind.is_ling32_model_path(model_val):
        if cfg.get("arch") != ling32_kind.ARCH:
            cfg["arch"] = ling32_kind.ARCH
        if generic_exe:
            cfg["exe"] = ling32_kind.REFERENCE
    elif nemochonk_kind.is_nemochonk_model_path(model_val):
        if cfg.get("arch") != nemochonk_kind.ARCH:
            cfg["arch"] = nemochonk_kind.ARCH
        if generic_exe:
            cfg["exe"] = nemochonk_kind.REFERENCE
    elif muse_kind.is_muse_model_path(model_val):
        if cfg.get("arch") != muse_kind.ARCH:
            cfg["arch"] = muse_kind.ARCH
        if generic_exe:
            cfg["exe"] = muse_kind.REFERENCE
    elif ("inkling" in base and (base.endswith(".strata") or base.endswith(".gguf"))) or "--dspark" in args:
        if cfg.get("arch") != inkling_kind.ARCH:
            cfg["arch"] = inkling_kind.ARCH
        if generic_exe:
            cfg["exe"] = inkling_kind.REFERENCE


def _ensure_shape_tokenizer(cfg: dict, tpath: Path) -> bool:
    """Auto-generate missing `vocab.json` on the fly locally for Hy4-Flash or Inkling-2-Mini (`.strata`/`.gguf`) models
    before failing with 'the model's tokenizer is missing'. Local-only (zero network calls on the start path)."""
    if (tpath / "vocab.json").exists():
        return True
    if not isinstance(cfg, dict):
        return False
    is_hy4 = hy4_kind.is_hy4(cfg)
    is_ink = inkling_kind.is_inkling(cfg)
    is_ling = ling32_kind.is_ling32(cfg)                # Ling-3.2-Air (tools/ling32_tokenizer.py)
    args = cfg.get("args") if isinstance(cfg.get("args"), list) else []
    model_raw = next((str(args[i + 1]) for i, tok in enumerate(args) if tok in ("--native", "--model") and i + 1 < len(args)), None)
    is_nemo = nemochonk_kind.is_nemochonk(cfg)           # NemoChonk-Nano-95B-A7B (tools/nemochonk_tokenizer.py): the pack's tokenizer/ folder next to the model
    is_muse = muse_kind.is_muse(cfg)                     # Muse Glimmer 30B: the GGUF's own metadata, written by `strata-muse --export-tokenizer`
    is_dsv41 = dsv41_kind.is_dsv41(cfg)                  # DeepSeek-V4.1-Flash-1214: GGUF metadata (strata_tokenizer.extract_dir) or sibling HF tokenizer.json
    if not is_hy4 and not is_ink and not is_ling and not is_nemo and not is_muse and not is_dsv41:
        if model_raw and hy4_kind.is_hy4_model_path(model_raw):
            is_hy4 = True
        elif model_raw and ling32_kind.is_ling32_model_path(model_raw):
            is_ling = True
        elif model_raw and nemochonk_kind.is_nemochonk_model_path(model_raw):
            is_nemo = True
        elif model_raw and muse_kind.is_muse_model_path(model_raw):
            is_muse = True
        elif model_raw and dsv41_kind.is_dsv41_model_path(model_raw):
            is_dsv41 = True
        elif model_raw and "inkling" in model_raw.lower():
            is_ink = True
        else:
            return False
    cwd = Path(str(cfg.get("cwd") or "."))
    model_path = None
    if model_raw:
        p = Path(model_raw)
        model_path = p if p.is_absolute() else (cwd / p)
    tools_dir = str(Path(__file__).resolve().parents[1] / "tools")
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    # 0a. DeepSeek-V4.1-Flash-1214 direct GGUF: extract directly from GGUF metadata or sibling HF tokenizer.json
    if is_dsv41:
        try:
            import strata_tokenizer as ST
            if model_path is not None and model_path.is_file() and model_path.suffix.lower() == ".gguf":
                ST.extract_dir(model_path, tpath)
                if (tpath / "vocab.json").is_file():
                    print(f"[strata] extracted missing tokenizer from {model_path.name} -> {tpath}", flush=True)
                    return True
        except Exception:                               # noqa: BLE001
            pass
        try:
            import strata_tokenizer as ST
            cand_dirs = []
            if model_path is not None:
                cand_dirs.append(model_path.parent)
            for d in (tpath, tpath.parent):
                if d not in cand_dirs:
                    cand_dirs.append(d)
            for base in cand_dirs:
                if (base / "tokenizer.json").is_file():
                    ST.extract_hf(base, tpath.parent if tpath.name == "tokenizer" else tpath, pre="deepseek-v3")
                    if (tpath / "vocab.json").is_file():
                        print(f"[strata] extracted missing tokenizer from {base / 'tokenizer.json'} -> {tpath}", flush=True)
                        return True
        except Exception:                               # noqa: BLE001
            pass
        return False
    # 0. Muse Glimmer: the GGUF carries the whole tokenizer; the engine writes the serve directory itself (ship/serve format)
    if is_muse and model_path is not None and model_path.is_file():
        try:
            resolved = with_component_engine(dict(cfg))
            exe_raw = resolved.get("exe")
            exe = Path(exe_raw) if exe_raw else None
            if exe is not None and not exe.is_absolute():
                exe = cwd / exe
            if exe is not None and exe.is_file():
                env = quiet_crash_env(dict(os.environ))
                var = "PATH" if os.name == "nt" else ("DYLD_LIBRARY_PATH" if sys.platform == "darwin" else "LD_LIBRARY_PATH")
                dirs = [str(exe.resolve().parent)] + [str(d) for d in (resolved.get("lib_dirs") or []) if Path(d).is_dir()]
                env[var] = os.pathsep.join(dirs + ([env[var]] if env.get(var) else []))
                done = subprocess.run([str(exe), "--export-tokenizer", str(model_path), str(tpath)],
                                      capture_output=True, text=True, errors="replace", timeout=120, env=env)
                if done.returncode == 0 and (tpath / "vocab.json").is_file():
                    print(f"[strata] exported missing tokenizer via {exe.name} -> {tpath}", flush=True)
                    return True
        except Exception:                               # noqa: BLE001
            pass
        return False
    try:
        tok_mod = __import__("hy4_tokenizer" if is_hy4 else "ling32_tokenizer" if is_ling else "nemochonk_tokenizer" if is_nemo else "inkling_tokenizer")
    except Exception:                                   # noqa: BLE001
        return False
    # 1. Direct Python Section 0 read from `.strata`
    if model_path is not None and model_path.is_file() and model_path.suffix.lower() == ".strata":
        try:
            tok_mod.convert_manifest(tok_mod.read_manifest(model_path), tpath)
            if (tpath / "vocab.json").exists():
                print(f"[strata] generated missing tokenizer from {model_path.name} -> {tpath}", flush=True)
                return True
        except Exception:                               # noqa: BLE001
            pass
    # 2. Companion tokenizer.json / tokenizer.hf.json + chat_template.jinja
    search_dirs: list[Path] = []
    if model_path is not None:
        home = model_path if (is_nemo and model_path.is_dir()) else model_path.parent       # NemoChonk: the model is a folder (the original safetensors: params.json + tekken.json) or a pack / GGUF file in one
        if is_nemo and home.name.lower() != "tokenizer":
            search_dirs.append(home / "tokenizer")                  # the pack's folder: tokenizer.json (Hugging Face) + chat_template.jinja
        search_dirs.append(home)
    for d in (tpath, tpath.parent) + ((tpath.parent / "tokenizer",) if is_nemo else ()):       # NemoChonk: serve's own folder (tokenizer-serve) beside the downloaded tokenizer/ (an own pack folder elsewhere, --model-path)
        if d not in search_dirs:
            search_dirs.append(d)
    bundled = Path(__file__).resolve().parents[1] / "data" / "nemochonk-chat_template.jinja"      # the template of the pack, for a folder that has the tokenizer but not the template
    for base in search_dirs:
        if not base.is_dir():
            continue
        for tok_name in ("tokenizer.json", "tokenizer.hf.json"):
            tj = base / tok_name
            ct = base / "chat_template.jinja"
            if is_nemo and not ct.is_file() and bundled.is_file():
                ct = bundled
            if tj.is_file() and ct.is_file():
                try:
                    tok_mod.convert_files(tj, ct, tpath)
                    if (tpath / "vocab.json").exists():
                        print(f"[strata] generated missing tokenizer from {tj} -> {tpath}", flush=True)
                        return True
                except Exception:                       # noqa: BLE001
                    pass
    # 2b. NemoChonk: Mistral's own tekken.json alone (the original model folder has no tokenizer.json); the template beside it or the pack's bundled one (tools/nemochonk_tokenizer.convert_tekken)
    if is_nemo:
        for base in search_dirs:
            tk = base / "tekken.json"
            if not tk.is_file():
                continue
            try:
                ct = base / "chat_template.jinja"
                tok_mod.convert_tekken(tk, tpath, ct.read_text(encoding="utf-8") if ct.is_file() else None)
                if (tpath / "vocab.json").exists():
                    print(f"[strata] generated missing tokenizer from {tk} -> {tpath}", flush=True)
                    return True
            except Exception:                           # noqa: BLE001
                pass
    # 3. Export via the shape engine binary (`--export-tokenizer`)
    if model_path is not None and model_path.is_file() and model_path.suffix.lower() == ".strata":
        try:
            resolved = with_component_engine(dict(cfg))
            exe_raw = resolved.get("exe")
            exe = Path(exe_raw) if exe_raw else None
            if exe is not None and not exe.is_absolute():
                exe = cwd / exe
            if exe is not None and exe.is_file():
                raw = tpath.with_name(tpath.name + "-export")
                raw.mkdir(parents=True, exist_ok=True)
                env = quiet_crash_env(dict(os.environ))
                var = "PATH" if os.name == "nt" else ("DYLD_LIBRARY_PATH" if sys.platform == "darwin" else "LD_LIBRARY_PATH")
                dirs = [str(exe.resolve().parent)] + [str(d) for d in (resolved.get("lib_dirs") or []) if Path(d).is_dir()]
                env[var] = os.pathsep.join(dirs + ([env[var]] if env.get(var) else []))
                done = subprocess.run([str(exe), "--export-tokenizer", str(model_path), str(raw)],
                                      capture_output=True, text=True, errors="replace", timeout=60, env=env)
                if done.returncode == 0 and (raw / "tokenizer.hf.json").is_file() and (raw / "chat_template.jinja").is_file():
                    tok_mod.convert_files(raw / "tokenizer.hf.json", raw / "chat_template.jinja", tpath)
                    if (tpath / "vocab.json").exists():
                        print(f"[strata] exported missing tokenizer via {exe.name} -> {tpath}", flush=True)
                        return True
        except Exception:                               # noqa: BLE001
            pass
    return (tpath / "vocab.json").exists()


def thinking_level_line(config_effort: str | None, inkling: bool, source: str | None = None) -> str | None:
    """The start-up line about the thinking level of requests that name none, or None when nothing is set.  It names only a
    level that is used (#7035): the config's `reasoning_effort` (every model), else, for Inkling-2-Mini, the level it falls
    back to (low, or STRATA_INKLING_EFFORT).  A level from a request or from the Chat settings shared with other apps wins."""
    if config_effort:
        return (f"[strata] thinking level: {config_effort} ({source or 'reasoning_effort in the config'}; a request, or the "
                "Chat settings shared with other apps, can set its own)")
    if inkling:
        return (f"[strata] thinking level: {inkling_dialect.normalize_effort(None)} (the Inkling default, no reasoning_effort in the "
                "config; a request, or the Chat settings shared with other apps, can set its own)")
    return None


def _main(argv=None, *, lifecycle_event=None, interrupt_exit_code: int = 0) -> int:
    try:                                               # files made by a run as administrator still belong to the user
        from strata_control import private_files as _pf
        _pf.adopt_user_defaults()
    except Exception:
        pass
    event_sink = lifecycle_event

    def notify_lifecycle(kind: str, payload: dict) -> None:
        nonlocal event_sink
        if event_sink is None:
            return
        try:
            event_sink(kind, payload)
        except (OSError, ValueError):
            # A closed event consumer must not strand the owned engine or API.
            event_sink = None

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engine", choices=["mock", "strata"], default="mock")
    ap.add_argument("--config", help="strata engine config (JSON: exe, args, cwd, tokenizer, model_name), "
                                     "written by setup.py")
    ap.add_argument("--host", default=None,
                    help="the address to listen on: 127.0.0.1 = this PC only (the default), 0.0.0.0 = also other devices "
                         "on your network, :: = all IPv6 interfaces (set an API key); also \"host\" in the config")
    ap.add_argument("--script-cycle", action="store_true",
                    help="with --script given more than once: repeat the scripts by position instead of advancing "
                         "to the last one and staying there, so extra requests a harness makes (a session title, "
                         "a re-ask after a tool result) cannot shift the sequence")
    ap.add_argument("--script-delay", type=float, default=0.0,
                    help="seconds to wait between the mock engine's tokens, so a turn stays live long enough for a "
                         "client to cancel it; the mock honours cancellation between tokens")
    ap.add_argument("--script", action="append",
                    help="the mock engine's answer (default: a short greeting); given more than once, requests get "
                         "them in turn and the last one repeats")
    ap.add_argument("--port", type=int, default=8095)
    ap.add_argument("--ready-file", help="write a JSON instance record once the API is bound and model state is known")
    ap.add_argument("--owner-fd", type=int, help=argparse.SUPPRESS)
    ap.add_argument("--shutdown-timeout", type=float, default=None,
                    help="opt-in graceful drain deadline in seconds (0..300) before owned requests are cancelled")
    ap.add_argument("--parallel", type=int, default=None,
                    help="request this many simultaneous engine slots without changing the saved config")
    ap.add_argument("--batch-groups", default=None,
                    help="pipeline groups: auto or a positive integer, without changing the saved config")
    ap.add_argument("--max-queue", type=int, default=None,
                    help="maximum inference calls waiting beyond effective engine slots; 0 refuses overload")
    ap.add_argument("--queue-timeout", type=float, default=None,
                    help="maximum seconds waiting for the first engine turn (0.1..600; off by default)")
    ap.add_argument("--batch-telemetry", action=argparse.BooleanOptionalAction, default=None,
                    help="opt in to low-rate engine decode-window samples for /v1/telemetry")
    ap.add_argument("--offline", action="store_true",
                    help="do not fetch remote image URLs or start MCP/tool subprocesses")
    ap.add_argument("--gpu", help="the GPU to run on, as nvidia-smi numbers them, or several for a layer split "
                                  "(\"0,2\"; also \"gpu\" in the config)")
    ap.add_argument("--tokenizer", default=str(ROOT / "pack/full/tokenizer"),
                    help="pack tokenizer directory (falls back to a byte tokenizer if absent)")
    ap.add_argument("--open", action="store_true", help="open the local page in the browser once the model is ready")
    ap.add_argument("--fit-max-tokens", action="store_true",
                    help="clamp max_tokens to the remaining context instead of rejecting the request "
                         "(the default; kept so older scripts keep working)")
    ap.add_argument("--no-fit-max-tokens", action="store_true",
                    help="answer 400 when prompt + max_tokens does not fit the context, like llama.cpp "
                         "(also \"fit_max_tokens\": false in the config). A prompt that alone does not fit is always 400")
    ap.add_argument("--api-key", default=os.environ.get("STRATA_API_KEY", ""),
                    help="require this key on /v1/* (Authorization: Bearer ... or x-api-key); also $STRATA_API_KEY. "
                         "Several keys: separate them with commas (key1,key2), as llama.cpp does")
    ap.add_argument("--opencc", default=None, metavar="CONFIG",
                    help="opt-in Simplified<->Traditional Chinese streaming output filter via OpenCC: a preset name "
                         "(s2tw, s2twp, s2t, s2hk, tw2s, ...) or a path to a .json config; also \"opencc\" in the "
                         "run config, $STRATA_OPENCC, or serve/server_parts/opencc.txt; empty or \"off\" = disabled")
    ap.add_argument("--no-api-key", action="store_true",
                    help="serve on the network without an API key (anyone who can reach the port can use the model; "
                         "also \"api_key\": \"none\" in the config). Warns once, never refuses")
    ap.add_argument("--mcp-config", help="a JSON file with MCP servers in Claude Desktop's format ({\"mcpServers\": "
                                         "{...}}); the web app's chat can use their tools (also \"mcp_servers\" in "
                                         "the config)")
    ap.add_argument("--lazy", action="store_true", help="start the API unloaded (the engine and the vision encoder start with the first request)")
    ap.add_argument("--api-monitor", action="store_true",
                    help="the API request monitor at /api-monitor: keeps the last 100 requests' prompts and answers in "
                         "memory (also \"api_monitor\": true in the config; off by default)")
    ap.add_argument("--caller-detail", action="store_true",
                    help="include workspace directory and a short in-memory topic hint in /metrics caller entries "
                         "(also \"caller_detail\": true or STRATA_CALLER_DETAIL=1; off by default)")
    ap.add_argument("--caller-proc", action="store_true",
                    help="look up local client processes by loopback TCP port for /metrics caller entries "
                         "(also \"caller_proc\": true or STRATA_CALLER_PROC=1; off by default)")
    ap.add_argument("--strict-model", action="store_true",
                    help="reject requests whose 'model' is not the loaded model or an alias "
                         "(also \"strict_model\": true in the config or $STRATA_STRICT_MODEL=1)")
    ap.add_argument("--any-model", action="store_true",
                    help="answer every request with the loaded model whatever its 'model' says, even another Strata "
                         "model's id (also \"any_model\": true in the config or $STRATA_ANY_MODEL=1)")
    ap.add_argument("--idle-unload", type=float, default=None, metavar="SECONDS",
                    help="unload the model after this many seconds without requests, so other programs (games, other "
                         "model servers) can use the VRAM; the next request loads it again (also \"idle_unload_s\" "
                         "in the config; default: never)")
    ap.add_argument("--min-free-vram-mib", type=int, default=None,
                    help="load an unloaded model only when this much VRAM is free, else answer 503 (also "
                         "\"min_free_vram_mib\" in the config; default: always load)")
    ap.add_argument("--before-load", help="a command run before the model is loaded again (e.g. to unload another "
                                          "server's model; also \"before_load\" in the config, a string or a list)")
    ap.add_argument("--slot-save-path", default=None, metavar="DIR",
                    help="enable POST /slots/0?action=save|restore {\"filename\": NAME} (llama-server's API): the "
                         "conversation the engine holds, to or from DIR/NAME (also \"slot_save_path\" in the config)")
    ap.add_argument("--replicas", type=int, default=None, metavar="N",
                    help="data-parallel replicas (opt-in): cut the \"gpu\" list into N equal groups and run one engine on "
                         "each, requests spread over them (also \"replicas\" in the config: a number, or "
                         "[{\"gpus\": [0, 1]}, {\"gpus\": [2, 3]}])")
    ap.add_argument("--split-serve", default=None, metavar="PREFILL,DECODE",
                    help="split serving (opt-in): one engine on card PREFILL reads the prompt, a second on card DECODE makes "
                         "the answer, the session handed over in RAM (also \"split_serve\" in the config: "
                         "{\"prefill_gpu\": 0, \"decode_gpu\": 1}; docs/SPLIT_SERVE.md)")
    ap.add_argument("--loop-direct-t1", action="store_true",
                    help="looped adapter (opt-in): automatically run non-thinking requests (enable_thinking=false) with "
                         "stock single-pass (loop_passes=1) unless the request explicitly sets loop_passes "
                         "(also \"loop_direct_t1\": true in the config)")
    ap.add_argument("--enable-mongrel-kv-dir", action="append", default=[], metavar="DIR",
                    help="enable Mindfall MongrelKV page loading confined strictly to DIR (repeatable; disabled by default)")
    ap.add_argument("--mongrel-kv-allow-inline", action="store_true",
                    help="allow inline base64 MongrelKV payloads and PUT /v1/mongrelkv/pages uploads (disabled by default)")
    ap.add_argument("--mongrel-kv-max-inline-bytes", type=int, default=mongrelkv_srv.MAX_PAGE_BYTES, metavar="N",
                    help="maximum inline/upload MongrelKV page size in bytes (default: 256 MiB)")
    ap.add_argument("--mongrel-kv-hmac-key", default=None, help="manifest HMAC-SHA256 verification key")
    ap.add_argument("--mongrel-kv-hmac-key-file", default=None, metavar="FILE",
                    help="read manifest HMAC-SHA256 verification key from FILE")
    ap.add_argument("--mongrel-kv-require-hmac", action="store_true",
                    help="require verified HMAC-SHA256 sidecar manifest for all MongrelKV pages")
    ap.add_argument("--mongrel-kv-system-prompt-sha256", default=None, metavar="HEX64",
                    help="require sidecar manifest system_prompt_sha256 to match HEX64")
    ap.add_argument("--mongrel-kv-require-system-prompt-sha256", action="store_true",
                    help="require sidecar manifest to include a valid system_prompt_sha256")
    ap.add_argument("--mongrel-kv-base-fingerprint", default=None, metavar="HEX64",
                    help="require sidecar manifest base_fingerprint.vo_basis_sha256 to match HEX64")
    ap.add_argument("--mongrel-kv-require-base-fingerprint", action="store_true",
                    help="require sidecar manifest to include base_fingerprint.vo_basis_sha256")
    ap.add_argument("--mongrel-kv-expected-oscar-rv-folded", choices=["true", "false"], default=None,
                    help="require sidecar manifest base_fingerprint.is_oscar_rv_folded boolean to match")
    ap.add_argument("--mongrel-kv-model-fingerprint", default=None, metavar="HEX64",
                    help="require hybrid envelope / manifest model_fingerprint to match HEX64")
    ap.add_argument("--mongrel-kv-tokenizer-fingerprint", default=None, metavar="HEX64",
                    help="require hybrid envelope tokenizer_fingerprint to match HEX64")
    ap.add_argument("--mongrel-kv-adapter-fingerprint", default=None, metavar="HEX64",
                    help="require hybrid envelope adapter_fingerprint to match HEX64")
    ap.add_argument("--mongrel-kv-immutable-page-cache", action="store_true",
                    help="opt-in immutable snapshot mode skipping disk re-read on warm page paths (disabled by default)")
    ap.add_argument("--mongrel-kv-strict-disk-reverify", action="store_true",
                    help="force full disk re-read and SHA-256/CRC32 re-verification on every MongrelKV request")
    launch_args = list(sys.argv[1:] if argv is None else argv)
    a = ap.parse_args(launch_args)
    if a.engine == "strata" and (_rt := rttime_limit_note()):   # #3238: say it before the first unexplained -9
        print("[strata] WARNING: " + _rt, flush=True)
    global OPENS_BROWSER
    OPENS_BROWSER = bool(a.open)
    # Every ordinary way of being asked to stop takes Ctrl+C's path (QUIT to the engine, then exit): SIGTERM (#96 docker
    # stop; systemd), SIGHUP (the terminal closed, ssh dropped), and on Windows Ctrl+Break and the console's close,
    # logoff and shutdown events. They are installed before anything slow starts, so one that arrives while the model
    # loads is not the default "die at once". SIGINT keeps Python's own handler (a second Ctrl+C stops waiting).
    termination = "sigint"
    finished = threading.Event()                        # set when the clean stop is over (a Windows console handler waits for it)

    def request_stop(reason: str):
        nonlocal termination
        termination = reason
        if threading.current_thread() is threading.main_thread():
            raise KeyboardInterrupt
        import _thread
        _thread.interrupt_main()
    lifeline.install_stop_handlers(request_stop, finished)
    if a.owner_fd is not None:
        if os.name == "nt" and a.config:
            try:
                _pre_cfg = json.loads(Path(a.config).read_bytes().decode("utf-8-sig"))
                if isinstance(_pre_cfg, dict) and _pre_cfg.get("images"):
                    images_api.preload_png_deps()
            except Exception:  # noqa: BLE001 - main()'s own config read below reports any error
                pass
        try:
            owner_guard.start(a.owner_fd, grace=(a.shutdown_timeout or 0) + 40)
        except (OSError, ValueError) as exc:
            ap.error(str(exc))
    if a.shutdown_timeout is not None and not 0 <= a.shutdown_timeout <= 300:
        ap.error("--shutdown-timeout must be in 0..300 seconds")
    config_bytes = Path(a.config).read_bytes() if a.config else b""
    cfg = parse_config_text(config_bytes.decode("utf-8-sig"), a.config) if a.config else {}   # Notepad adds a BOM
    if cfg:
        try:
            from strata_control import control_paths
            cfg = control_paths.repoint(cfg)
        except ImportError:
            pass
    if a.config and qwen4_kind.needs_move_before_start(cfg):        # 0.2.34: a Qwen4 tier saved for strata-q4-lite (no package holds it) is moved to the main engine here, once, and started from the rewritten config
        qwen4_kind.move_before_start(a.config, cfg)
        config_bytes = Path(a.config).read_bytes()
        cfg = parse_config_text(config_bytes.decode("utf-8-sig"), a.config)
    if a.config and str(cfg.get("backend") or "").lower() == "hip" and "gpu" not in cfg:    # 0.2.34: an AMD config that lost its card: the engine package says which card can run it (serve/hip_card_repair.py)
        from serve import hip_card_repair
        if hip_card_repair.repair_at_start(a.config, cfg):
            config_bytes = Path(a.config).read_bytes()
            cfg = parse_config_text(config_bytes.decode("utf-8-sig"), a.config)
    split_joined_args(cfg)
    if a.config and a.engine == "strata" and not hy4_kind.is_hy4(cfg) and not inkling_kind.is_inkling(cfg) and not ling32_kind.is_ling32(cfg) and not nemochonk_kind.is_nemochonk(cfg) and not muse_kind.is_muse(cfg) and not dsv41_kind.is_dsv41(cfg):     # (custom shape engines have no Flash-Next tuning knobs)
        cfg = apply_saved_tuning(cfg)
    attestation_key = os.environ.pop("STRATA_OWNER_ATTEST_KEY", None)
    launch_attestation = None
    if a.owner_fd is not None:
        if attestation_key is None or not re.fullmatch(r"[0-9a-f]{64}", attestation_key):
            ap.error("owned server needs a private launch attestation key")
        launch_attestation = launch_identity.attestation(bytes.fromhex(attestation_key),
                                                          config_bytes, launch_args)
    if "batch_telemetry" in cfg and type(cfg["batch_telemetry"]) is not bool:
        ap.error("batch_telemetry must be true or false")
    try:
        ready_path = ready_file.preflight(a.ready_file) if a.ready_file else None
    except ValueError as e:
        ap.error(str(e))
    max_queue = a.max_queue if a.max_queue is not None else cfg.get("max_queue")
    if max_queue is not None and (isinstance(max_queue, bool) or not isinstance(max_queue, int)
                                  or not 0 <= max_queue <= 4096):
        ap.error("--max-queue / max_queue must be a whole number in 0..4096")
    queue_timeout = a.queue_timeout if a.queue_timeout is not None else cfg.get("queue_timeout")
    if queue_timeout is not None and (isinstance(queue_timeout, bool) or not isinstance(queue_timeout, (int, float))
                                      or not math.isfinite(queue_timeout) or not 0.1 <= queue_timeout <= 600):
        ap.error("--queue-timeout / queue_timeout must be finite seconds in 0.1..600")
    if queue_timeout is not None and max_queue is None:
        ap.error("--queue-timeout requires --max-queue / max_queue to bound pending calls")
    if a.parallel is not None:
        if a.parallel < 1 or a.parallel > 1024:
            ap.error("--parallel must be in 1..1024; the engine may reduce it to the supported count")
        if parallel_flag_conflicts(cfg):
            ap.error("--parallel conflicts with an explicit --batch/--slots in the saved engine args")
        cfg["parallel"] = a.parallel
    if a.batch_groups is not None:
        if a.batch_groups != "auto" and (not a.batch_groups.isdecimal() or int(a.batch_groups) < 1):
            ap.error("--batch-groups must be auto or a positive integer")
        if not cfg or "args" not in cfg:
            ap.error("--batch-groups needs an engine config")
        if "--batch-groups" in cfg["args"]:
            ap.error("--batch-groups conflicts with the saved engine args")
        cfg["args"] = [*cfg["args"], "--batch-groups", a.batch_groups]
    lift_reasoning_effort_arg(cfg)
    if a.replicas is not None:
        cfg["replicas"] = a.replicas
    if a.split_serve is not None:
        pair = [x.strip() for x in a.split_serve.split(",")]
        if len(pair) != 2 or not all(x.isdecimal() for x in pair):
            ap.error("--split-serve takes two card numbers: PREFILL,DECODE (for example 0,1)")
        cfg["split_serve"] = {**(cfg.get("split_serve") if isinstance(cfg.get("split_serve"), dict) else {}),
                              "prefill_gpu": int(pair[0]), "decode_gpu": int(pair[1])}
    if a.gpu is not None:
        cfg["gpu"] = int(a.gpu) if a.gpu.strip().isdigit() else a.gpu
    a.host = a.host or cfg.get("host") or "127.0.0.1"   # issue #26: the run scripts pass no --host, the config can
    supplied_args = argv if argv is not None else sys.argv[1:]
    if ("STRATA_API_KEY" in os.environ and not os.environ["STRATA_API_KEY"].strip()) or \
            any((x == "--api-key" and i + 1 < len(supplied_args) and not supplied_args[i + 1].strip()) or
                x.strip() == "--api-key=" for i, x in enumerate(supplied_args)):
        print("[strata] an API key was given but it is empty: set a key, or leave it out", file=sys.stderr)
        return 2
    raw_key = a.api_key or cfg.get("api_key", "")
    if not raw_key and isinstance(cfg.get("api_key_env"), str) and cfg["api_key_env"].strip():
        # #12675: fail closed when config names an env var for the API key and it is absent/empty.
        env_name = cfg["api_key_env"].strip()
        raw_key = os.environ.get(env_name, "")
        if not raw_key.strip():
            print(
                f"[strata] config api_key_env={env_name!r} is empty or not set: refusing to start without an API key",
                file=sys.stderr,
            )
            return 2
    no_key_chosen = bool(getattr(a, "no_api_key", False)) or explicit_no_key(raw_key)
    if explicit_no_key(raw_key):
        raw_key = ""
    try:
        preflight_api_key = api_key_of(raw_key)
    except ValueError as e:
        print(f"[strata] {e}: set a key, or leave it out", file=sys.stderr)
        return 2
    # A key is recommended on a network, never required (owner decision 2026-10-20): the banner below warns once.
    try:                                                # before the minutes of loading: is the port free?
        Server((a.host, a.port), BaseHTTPRequestHandler).server_close()
    except OSError as e:
        ap.error(listen_problem(a.host, a.port, e))
    if cfg:
        _autocorrect_shape_config(cfg)
    if cfg.get("tokenizer"):
        a.tokenizer = cfg["tokenizer"]
    tok = ByteTokenizer()
    tcfg = {}
    tpath = Path(a.tokenizer)
    if a.engine == "strata" and not (tpath / "vocab.json").exists():
        _ensure_shape_tokenizer(cfg, tpath)
    if a.engine == "strata" and not (tpath / "vocab.json").exists() and str(cfg.get("arch") or "").lower() == "nemochonk":
        from strata_control import nemochonk_family
        alt = nemochonk_family.serve_tokenizer_dir(tpath, data_dir=Path(a.config).parent if a.config else None)
        if alt != tpath and _ensure_shape_tokenizer(cfg, alt) and (alt / "vocab.json").exists():
            tpath = alt
    if a.engine == "strata" and not (tpath / "vocab.json").exists():
        ap.error(f"the model's tokenizer is missing ({tpath / 'vocab.json'}); run setup again")
    if (tpath / "vocab.json").exists():
        import strata_tokenizer as ST
        vocab = json.loads((tpath / "vocab.json").read_text(encoding="utf-8"))
        tokens = [None] * len(vocab)
        for t, i in vocab.items():
            tokens[i] = t
        merges = [m for m in (tpath / "merges.txt").read_text(encoding="utf-8").split("\n") if m]       # (a blank line is no merge)
        types = json.loads((tpath / "token_type.json").read_text())
        try:                                            # the pack's pre-tokenizer name and special ids
            tcfg = json.loads((tpath / "tokenizer.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
        try:
            tok = ST.Tokenizer(tokens, merges, types, tcfg.get("pre") or "qwen35", tcfg.get("special_ids") or None,
                               normalizer=tcfg.get("normalizer"), ignore_merges=tcfg.get("ignore_merges"))
        except ST.UnknownPreTokenizer as e:             # a model with its own splitting rule: stop here, never split with another's
            ap.error(f"the model's tokenizer ({tpath}): {e}")
    if a.engine == "strata" and not cfg.get("arch") and arch_from_tokenizer(None, tcfg.get("pre")):
        cfg["arch"] = arch_from_tokenizer(None, tcfg.get("pre"))
        print(f"[strata] inferred model family {cfg['arch']} from the tokenizer; "
              f"add \"arch\": \"{cfg['arch']}\" to the config to say it outright", flush=True)
    # Compile the model's exported template (or the bundled one) before loading the model or vision encoder.
    template_path = tpath / "chat_template.jinja"
    has_pack_template = template_path.exists()
    template_source = template_path if has_pack_template else ROOT / "serve/chat_template.jinja"
    try:
        chat_template = ChatTemplate(template_source)
    except TemplateSyntaxError as exc:
        label = "the model's tokenizer/chat_template.jinja" if has_pack_template else "Strata's built-in chat template"
        print(f"[strata] model chat template could not be compiled ({type(exc).__name__}, line {exc.lineno}). "
              f"Check {label}.",
              file=sys.stderr, flush=True)
        return 2
    hub = hub_from_config(cfg, a.mcp_config)            # before the minutes of loading: a bad entry stops here
    if a.offline and (hub is not None or cfg.get("before_load") or a.before_load):
        ap.error("--offline requires MCP servers and before_load commands to be disabled in this profile")
    if a.offline:
        # The same decision, reported through the policy module so the two cannot drift: a profile
        # that permits a network source is refused here rather than on its first request.
        try:
            from strata_control import offline as offline_policy
            blocked = offline_policy.ensure_strictly_offline(cfg)
        except ImportError:
            blocked = []
        if blocked:
            ap.error("--offline cannot be strict for this profile: " + "; ".join(blocked))
    mk_hmac: bytes | None = None
    if a.mongrel_kv_hmac_key is not None:
        mk_hmac = a.mongrel_kv_hmac_key.encode("utf-8")
    elif a.mongrel_kv_hmac_key_file:
        try:
            mk_hmac = mongrelkv_srv.load_hmac_key_file(a.mongrel_kv_hmac_key_file)
        except mongrelkv_srv.MongrelKVRequestError as exc:
            raise SystemExit(f"[strata] MongrelKV HMAC key file error: {exc}") from None
    elif isinstance(cfg.get("mongrel_kv_hmac_key"), str) and cfg["mongrel_kv_hmac_key"]:
        mk_hmac = cfg["mongrel_kv_hmac_key"].encode("utf-8")
    mk_dirs = tuple(a.enable_mongrel_kv_dir or cfg.get("mongrel_kv_dirs") or ())
    mk_fold = (None if a.mongrel_kv_expected_oscar_rv_folded is None
               else a.mongrel_kv_expected_oscar_rv_folded == "true")
    mk_policy = mongrelkv_srv.MongrelKVPolicy(
        allowed_dirs=mk_dirs,
        allow_inline_pages=bool(a.mongrel_kv_allow_inline or cfg.get("mongrel_kv_allow_inline") is True),
        max_inline_bytes=max(1, min(int(a.mongrel_kv_max_inline_bytes), mongrelkv_srv.MAX_PAGE_BYTES)),
        hmac_key=mk_hmac,
        hmac_key_file=a.mongrel_kv_hmac_key_file or None,
        require_hmac=bool(a.mongrel_kv_require_hmac or cfg.get("mongrel_kv_require_hmac") is True),
        expected_system_prompt_sha256=a.mongrel_kv_system_prompt_sha256 or cfg.get("mongrel_kv_system_prompt_sha256"),
        require_system_prompt_sha256=bool(a.mongrel_kv_require_system_prompt_sha256 or cfg.get("mongrel_kv_require_system_prompt_sha256") is True),
        expected_base_fingerprint=a.mongrel_kv_base_fingerprint or cfg.get("mongrel_kv_base_fingerprint"),
        require_base_fingerprint=bool(a.mongrel_kv_require_base_fingerprint or cfg.get("mongrel_kv_require_base_fingerprint") is True),
        expected_is_oscar_rv_folded=mk_fold,
        expected_model_fingerprint=a.mongrel_kv_model_fingerprint or cfg.get("mongrel_kv_model_fingerprint"),
        expected_tokenizer_fingerprint=a.mongrel_kv_tokenizer_fingerprint or cfg.get("mongrel_kv_tokenizer_fingerprint"),
        expected_adapter_fingerprint=a.mongrel_kv_adapter_fingerprint or cfg.get("mongrel_kv_adapter_fingerprint"),
        immutable_page_cache=bool(a.mongrel_kv_immutable_page_cache or cfg.get("mongrel_kv_immutable_page_cache") is True),
        strict_disk_reverify=bool(a.mongrel_kv_strict_disk_reverify or cfg.get("mongrel_kv_strict_disk_reverify") is True),
    )
    if mk_policy.enabled:
        model_dir_cand = None
        args_list = cfg.get("args") if isinstance(cfg.get("args"), list) else []
        for idx, tok_arg in enumerate(args_list):
            if tok_arg == "--pack" and idx + 1 < len(args_list):
                raw_p = str(args_list[idx + 1])
                model_dir_cand = raw_p if os.path.isabs(raw_p) else os.path.abspath(os.path.join(cfg.get("cwd") or ".", raw_p))
                break
        if not model_dir_cand and isinstance(cfg.get("model_dir"), str) and cfg["model_dir"]:
            raw_p = cfg["model_dir"]
            model_dir_cand = raw_p if os.path.isabs(raw_p) else os.path.abspath(os.path.join(cfg.get("cwd") or ".", raw_p))
        try:
            mongrelkv_srv.apply_model_dir_base_fingerprint(model_dir_cand, mk_policy)
        except mongrelkv_srv.MongrelKVRequestError as exc:
            raise SystemExit(f"[strata] MongrelKV base fingerprint policy error: {exc}") from None
    lazy = False
    if a.engine == "strata":
        if not cfg:
            ap.error("--engine strata needs --config")
        cfg = vision_policy(apply_vision_defaults(with_component_engine(qwen4_kind.amd_main_cpu_reader(cfg))))          # (#5266: Read pictures off = no --vision and no reader, whatever the args say; AMD main route: the CPU reader, qwen4_kind.amd_main_cpu_reader)
        vision = None
        # The engine's own environment. It carries the offline policy too: an engine that fetched a
        # missing shard or a plugin would break the promise the flag makes.
        env = child_env(cfg, offline=a.offline)
        configure_batch_telemetry_env(env, cfg, a.batch_telemetry)
        sampling_defaults = sampling_defaults_from_config(cfg)
        if sampling_defaults:
            pretty = ", ".join(f"{k}={v}" for k, v in sampling_defaults.items())
            print(f"[strata] sampling defaults from the config: {pretty}", flush=True)
        lazy = a.lazy or cfg.get("lazy_load") is True
        for line in card_roles_lines(cfg):             # the card roles: said first; every card Off stops here, before anything touches a card
            print(line, flush=True)
        _orig_vision_cfg = dict(cfg["vision"]) if isinstance(cfg.get("vision"), dict) else None
        _orig_vision_args = list(cfg.get("args") or []) if _orig_vision_cfg is not None else None
        if cfg.get("vision"):
            elastic = cfg["vision"].get("elastic") is True
            print("the vision encoder starts with the first picture (elastic) ..." if elastic else
                  "loading the vision encoder ..." if not lazy else
                  "vision encoder unloaded; it starts with the model ...", flush=True)
            # relative paths are the config's cwd's, as for the engine below; component references on both
            # vision.exe and vision.cpu_exe resolve dynamically to the active engine component (#12278).
            vcfg = {k: (os.path.abspath(os.path.join(cfg.get("cwd") or ".", v))
                        if k in ("exe", "cpu_exe", "mmproj", "model") and isinstance(v, str)
                        and not os.path.isabs(v) and not engine_component.is_reference(v) else v)
                    for k, v in cfg["vision"].items()}
            _vis_ref_err = None
            for _vkey in ("exe", "cpu_exe"):
                if engine_component.is_reference(cfg["vision"].get(_vkey)):
                    try:
                        vcfg[_vkey] = engine_component.expand(cfg["vision"][_vkey], cfg)
                    except engine_component.EngineMissing as _ve:
                        if _vkey == "exe":
                            _vis_ref_err = _ve
                        else:
                            vcfg.pop(_vkey, None)
            pw_cap = _configured_pool_workers(cfg)
            if pw_cap is not None and not vcfg.get("threads"):              # #6497: inherit explicit CPU thread cap
                vcfg["threads"] = pw_cap
            if qwen4_kind.is_qwen4(cfg):                                    # A22 (#7947): 1,024 picture tokens default on Qwen4 (CPU and GPU)
                vcfg["_qwen4"] = True
                vcfg["_upgrade_qwen4_300"] = not qwen4_kind.is_strata_build(cfg)
            if vcfg.get("elastic") is True and layer_split_of(cfg):
                # the engine turns --vram-elastic off on a layer split (a cache per GPU): the encoder still starts
                # with the first picture and stops when idle, but its VRAM has to be free already
                print('[strata] images: on a layer split the expert cache cannot make room for the image encoder (the '
                      'engine turns --vram-elastic off); keep its VRAM free with "--vram-reserve-mib" on the '
                      "encoder's GPU, or the first picture may not get it", flush=True)
            try:
                if _vis_ref_err is not None:
                    raise RuntimeError(str(_vis_ref_err))
                gone = vision_reader.missing_file(vcfg)
                if gone:
                    raise FileNotFoundError(f"{gone} is not there")
                reader_class = MuseVision if muse_kind.uses_muse_reader(cfg.get("exe")) else Vision
                vision = reader_class(vcfg, log=appendlog.open_append(cfg["log"]) if cfg.get("log") else None,
                                env=vision_env(cfg, env), lazy=lazy)
            except (RuntimeError, OSError) as e:             # #5266: a reader that does not start (GPU, then CPU) never stops the engine: text only, one plain line
                cfg = text_only_after_reader_failure(cfg, e)
                vision = None
        print("model unloaded; the first request loads it ..." if lazy else
              "loading the model (the first start takes a minute or two) ...", flush=True)
        from serve import replicas as rp
        try:
            groups = rp.gpu_groups(cfg)
        except rp.ReplicaConfigError as e:
            raise SystemExit(f"[strata] config {e}")
        if cfg.get("arch") == "hy4-flash" and groups:
            devices = [card for group in groups for card in group]
            if any(len(group) != 1 for group in groups) or len(set(devices)) != len(devices):
                ap.error("each hy4-flash replica needs one distinct GPU")
        if not groups:  # start_replicas checks the per-engine budget on its own card group
            try:
                warn_budget_over_ram(engine_args(cfg, announce=False) if "args" in cfg else [])
            except ValueError as e:                     # #6809: an Inkling "layer_split" is checked in there
                raise SystemExit(f"[strata] config {e}")
        note = None if groups else card_note(cfg, env)
        if note:
            print(note, flush=True)
        arch_line = engine_arch_note(cfg)
        if arch_line:
            print(arch_line, flush=True)
        igpu_line = igpu_split_warning(cfg)
        if igpu_line:
            print(igpu_line, flush=True)
        if not groups and layer_split_of(cfg):
            try:
                split = layer_split_value(cfg)          # #644: before the (minutes-long) start
            except ValueError as e:
                raise SystemExit(f"[strata] config {e}")
            print(f"[strata] layer split across GPUs {gpu_list(cfg)} ({split})", flush=True)
        elif not groups and len(gpu_list(cfg)) > 1:
            _resolved_args = engine_args(cfg, announce=False) if "args" in cfg else []
            if "--peer-device" in _resolved_args or "--hy4-peer-device" in _resolved_args:
                print(f"[strata] GPUs {ordered_gpus(cfg)}: the later card(s) serve as the peer expert tier (--peer-device)",
                      flush=True)
        # a relative "exe" is the config's cwd's: Windows' CreateProcess resolves "engine/strata.exe" against nothing
        # it is told about (WinError 2), so it is made absolute here
        if engine_component.is_reference(cfg["exe"]):      # "component:strata-engine": the engine package for this PC
            exe = _component_exe(cfg["exe"], cfg)
        else:
            exe = cfg["exe"] if os.path.isabs(cfg["exe"]) else os.path.abspath(os.path.join(cfg.get("cwd") or ".", cfg["exe"]))
        try:
            silence = engine_silence_s(cfg)             # #481: checked before the (minutes-long) start
            pp_floor = pp_floor_tok_s(cfg)              # #12541: checked before start
            apply_ready_timeout(cfg)
        except ValueError as e:
            raise SystemExit(f"[strata] config {e}")
        try:
            effort_end = effort_end_args(cfg, exe, tok)  # #458
            loop_think = loop_think_id_args(cfg, exe, tok)
        except ValueError as e:
            raise SystemExit(f"[strata] config {e}")
        from serve import split as split_mod
        try:
            split = split_mod.split_spec(cfg)
            if split:
                split_mod.check_cfg(cfg, split)
        except split_mod.SplitConfigError as e:
            raise SystemExit(f"[strata] config {e}")
        refresh_qwen4_gguf_profile(cfg, env)
        _is_strata_main = not (
            bool(split) or hy4_kind.is_hy4(cfg) or inkling_kind.is_inkling(cfg) or ling32_kind.is_ling32(cfg)
            or nemochonk_kind.is_nemochonk(cfg) or muse_kind.is_muse(cfg) or dsv41_kind.is_dsv41(cfg)
        )
        mk_engine_args = mk_policy.to_engine_args() if (_is_strata_main and mk_policy.enabled) else []
        extra_args = [*(effort_end or []), *loop_think, *mk_engine_args]
        if groups:
            engine = start_replicas(cfg, groups, exe, extra_args, lazy, offline=a.offline)
        elif split:
            engine = start_split(cfg, split, exe, extra_args, lazy, offline=a.offline)
        else:
            engine = start_engine_or_fallback(cfg, exe, [*(effort_end or []), *mk_engine_args], env, lazy, tok, offline=a.offline, batch_telemetry=a.batch_telemetry)
        # #12278: if first-start N8 rollback switched away from a broken engine version, switch any vision reader
        # that came from the rolled-back-from folder over to the rolled-back package too.
        _rb_info = getattr(engine, "_unproven_rollback", None)
        _rb_cfg = getattr(engine, "_rolled_back_cfg", None)
        _rb_env = getattr(engine, "_rolled_back_env", None)
        if _rb_info and isinstance(_rb_cfg, dict) and _orig_vision_cfg is not None:
            _from_dir = str(_rb_info.get("from_folder") or "").lower()
            _cur_vexe = str((getattr(vision, "spawn", ((),))[0][0]) if (vision is not None and getattr(vision, "spawn", None) and vision.spawn[0]) else "").replace("\\", "/").lower()
            if vision is None or (_from_dir and _from_dir in _cur_vexe.split("/")):
                if vision is not None:
                    try:
                        vision.shutdown()
                    except Exception:  # noqa: BLE001
                        pass
                    vision = None
                _rb_vis_cfg = with_current_reader({**_rb_cfg, "vision": _orig_vision_cfg}, Path(_rb_cfg["exe"]).parent)
                if isinstance(_rb_vis_cfg.get("vision"), dict):
                    _rb_vcfg = dict(_rb_vis_cfg["vision"])
                    for _vkey in ("exe", "cpu_exe"):
                        if engine_component.is_reference(_rb_vcfg.get(_vkey)):
                            try:
                                _rb_vcfg[_vkey] = engine_component.expand(_rb_vcfg[_vkey], _rb_vis_cfg)
                            except engine_component.EngineMissing:
                                if _vkey == "cpu_exe":
                                    _rb_vcfg.pop(_vkey, None)
                    if qwen4_kind.is_qwen4(_rb_vis_cfg):
                        _rb_vcfg["_qwen4"] = True
                        _rb_vcfg["_upgrade_qwen4_300"] = not qwen4_kind.is_strata_build(_rb_vis_cfg)
                    try:
                        _rc = MuseVision if muse_kind.uses_muse_reader(_rb_cfg.get("exe")) else Vision
                        vision = _rc(_rb_vcfg, log=appendlog.open_append(_rb_cfg["log"]) if _rb_cfg.get("log") else None,
                                     env=vision_env(_rb_cfg, _rb_env or env), lazy=lazy)
                    except (RuntimeError, OSError) as _ve:
                        cfg = text_only_after_reader_failure(cfg, _ve)
                        vision = None
        engine.silence_s = silence                      # an attribute of its own: restart() keeps it
        engine.pp_floor_tok_s = pp_floor                # #12541: survives restart() and propagates to replicas/split
        warn_tight_ram(engine.info.get("arena_mib"))
        note = desktop_vram_note(cfg.get("backend"), engine.info.get("vram_free_mib"), engine.spawn[1],
                                 linux_desktop()) if not groups and not split else None
        if note:                                        # #560 #516: before --open starts a browser on that card
            print(note, flush=True)
    else:
        effort_end = None
        engine, vision, sampling_defaults = MockEngine(tok, a.script or [
            "Thinking about it.</think>\n\nHello from the mock engine."],
            cycle=getattr(a, "script_cycle", False),
            delay_s=getattr(a, "script_delay", 0.0) or 0.0), None, {}
    svc = Service(engine, tok, chat_template,
                  model_name=default_model_name(cfg), vision=vision,
                  sampling_defaults=sampling_defaults,
                  fit_max_tokens=a.fit_max_tokens or (not a.no_fit_max_tokens and cfg.get("fit_max_tokens") is not False))
    svc.gpus = ordered_gpus(cfg)
    svc.launch_attestation = launch_attestation
    hy4_backend = str(cfg.get("backend") or "").strip().lower()
    if cfg.get("arch") == "hy4-flash" and "--vision-shard" in cfg.get("args", []) and a.engine == "strata" and hy4_backend not in ("hip", "sycl"):
        svc.vision = Hy4FlashPictures(tmp_dir=Path(cfg["log"]).parent / "hy4-flash-pictures" if cfg.get("log") else None)
    svc.offline = a.offline
    svc.mongrelkv_policy = mk_policy
    svc.mongrelkv_route_cache = mongrelkv_srv.MongrelKVRouteCache.from_policy(mk_policy)
    # Opt-in OpenCC Simplified<->Traditional output & tool-display filter: --opencc / config "opencc" / $STRATA_OPENCC / opencc.txt.
    cfg_opencc = cfg.get("opencc")
    opencc_spec = (
        (a.opencc if a.opencc is not None else None)
        or (str(cfg_opencc) if isinstance(cfg_opencc, str) and cfg_opencc.strip() else None)
        or os.environ.get("STRATA_OPENCC", "")
        or ""
    ).strip()
    if not opencc_spec and cfg_opencc is not False:
        try:
            opencc_spec = (ROOT / "serve/server_parts/opencc.txt").read_text(encoding="utf-8").strip()
        except OSError:
            pass
    if opencc_spec and opencc_spec.lower() not in ("off", "none", "false", "0"):
        try:
            svc.opencc = open_converter(opencc_spec)
            print(f"[strata] OpenCC output filter · {opencc_spec}", flush=True)
        except OpenCCError as exc:
            print(f"[strata] OpenCC output filter disabled: {exc}", flush=True)
    svc.max_queue = max_queue
    svc.queue_timeout_s = float(queue_timeout) if queue_timeout is not None else None
    if a.engine == "strata":                            # the model card's sampling when nothing else is said (see MODEL_CARD_SAMPLING)
        svc.model_arch = cfg.get("arch") or "qwen4exp"
        svc._engine_shape = _shape_of_config(getattr(engine, "_rolled_back_cfg", cfg), getattr(engine, "exe", exe))
        svc._component_exe_ref = cfg.get("_component_exe_ref")
        _l_archs = _launcher_gpu_archs(cfg)
        if _l_archs:
            svc._launcher_archs = list(_l_archs)
            if isinstance(getattr(engine, "info", None), dict):
                engine.info.setdefault("archs", list(_l_archs))
                engine.info.setdefault("arch", _l_archs[0])
        svc.set_family("hy4-flash" if svc.model_arch == "hy4-flash" else "hy4" if svc.hy4 else "inkling2" if svc.inkling else "ling32" if svc.ling32 else "nemochonk" if svc.nemochonk
                       else "muse" if svc.muse else "qwen4" if (qwen4_kind.is_qwen4(cfg) or getattr(svc.template, "_is_qwen4", False)) else None)
        if svc.hy4 and svc.family != "hy4-flash":
            svc._force_text = hy4_dialect.force_text
        elif svc.inkling:
            svc._force_text = inkling_dialect.force_text
        elif svc.ling32:
            svc._force_text = ling32_dialect.force_text
            ling32_dialect.set_default(ling32_kind.thinking_default(cfg))      # `--thinking on|off` of the launcher (cfg "thinking"); a request's own setting wins
            print(f"[strata] Ling-3.2-Air: thinking is {ling32_kind.thinking_default(cfg)} for requests that name none", flush=True)
        elif svc.nemochonk:
            svc._force_text = nemochonk_dialect.force_text
            nemochonk_dialect.set_default(nemochonk_kind.default_effort(cfg))   # the run config's `reasoning_effort` (low / high / max / none), high by default; a request's own wins
            print(f"[strata] NemoChonk-Nano-95B-A7B: reasoning effort is {nemochonk_kind.default_effort(cfg)} for requests that name none; sampling temperature 1.0, top_p 1.0, min_p 0.005 unless the request says", flush=True)
        elif svc.muse:
            svc._force_text = muse_dialect.force_text
            _meff = muse_kind.default_effort(cfg)
            _mstr = muse_dialect.STRENGTH_FOR_EFFORT.get(_meff)
            print(f"[strata] Muse-Glimmer: reasoning effort is {_meff}" + (f" (strength {_mstr})" if _mstr else "") + " for requests that name none", flush=True)
            try:
                svc.glimmer_image_max_side = muse_kind.cpu_image_max_side(cfg)
            except ValueError as e:
                raise SystemExit(f"[strata] config {e}")
        elif svc.dsv41 or dsv41_kind.is_dsv41(cfg):
            svc.set_family("deepseek41")
            if svc.vision is None:
                from strata_control import dsv41_family as _dsv41_fam
                tok_ids = getattr(tok, "ids", None)
                img_tok = tok_ids.get(_dsv41_fam.IMAGE_TOKEN_STR) if isinstance(tok_ids, dict) else None
                if img_tok is None and isinstance(getattr(engine, "info", None), dict):
                    raw_img = engine.info.get("image_token_id")
                    if raw_img is not None:
                        try:
                            img_tok = int(raw_img)
                        except (TypeError, ValueError):
                            img_tok = None
                ds_pic = ds_pictures.DsPictures.from_config(cfg, image_token=img_tok)
                if ds_pic is not None:
                    svc.vision = ds_pic
            print(f"[strata] DeepSeek-V4.1-Flash-1214: reasoning effort is {dsv41_kind.default_effort(cfg)} (thinking ON); sampling temperature 1.0, top_p 1.0 unless the request says", flush=True)
        requested = cfg.get("parallel")
        if requested is None:
            args = cfg.get("args", [])
            for flag in ("--batch", "--slots", "--parallel"):
                if flag in args and args.index(flag) + 1 < len(args):
                    try:
                        requested = int(args[args.index(flag) + 1])
                    except ValueError:
                        pass
        per_replica = requested if isinstance(requested, int) and not isinstance(requested, bool) and requested > 0 else 1
        svc.requested_slots = per_replica * len(groups) if groups else per_replica
    svc.answer_room = cfg.get("answer_room") is not False
    svc.config_output_cap = max_tokens_from_config(cfg)  # a bad cap refuses to start instead of quietly vanishing
    if svc.inkling:                                     # #7043: a cap on the pictures the CPU picture reader gets (the reader the run config names, else CUDA and cpu), its own setting, 0 = off
        svc.inkling_cfg = cfg
        svc.inkling_cpu_pictures = inkling_kind.cpu_picture_reader(cfg)
        try:
            svc.inkling_image_max_px = inkling_kind.image_cap_pixels(cfg)
        except ValueError as e:
            raise SystemExit(f"[strata] config {e}")
        if svc.inkling_image_max_px:
            print(f"[strata] pictures: scaled down to at most {svc.inkling_image_max_px / 1e6:.2f} MP before the engine reads them "
                  "(inkling_image_max_mp in the run config, in megapixels, sets another size, 0 turns it off)", flush=True)
    if cfg.get("inkling_thinking_budget") is not None:     # Inkling-2-Mini's default thinking budget (tokens, 0 = none); else STRATA_INKLING_THINKING_BUDGET
        v = cfg["inkling_thinking_budget"]
        if isinstance(v, bool) or not isinstance(v, int) or v < 0:
            raise SystemExit(f"[strata] config \"inkling_thinking_budget\" must be a whole number of tokens (0: none), not {v!r}")
        svc.inkling_thinking_budget = v
    if cfg.get("inkling_budget_cap") is not None:          # #7133: false = Claude Code's default thinking budget is used as asked (else held to its level's default); STRATA_INKLING_BUDGET_CAP=0 does the same
        if not isinstance(cfg["inkling_budget_cap"], bool):
            raise SystemExit(f"[strata] config \"inkling_budget_cap\" must be true or false, not {cfg['inkling_budget_cap']!r}")
        svc.inkling_budget_cap = cfg["inkling_budget_cap"]
    svc.reasoning_close_retry = cfg.get("reasoning_close_retry") is True    # #1053: opt-in, off by default
    if cfg.get("think_eos_ban") is not None and not isinstance(cfg["think_eos_ban"], bool):
        raise SystemExit(f"[strata] config \"think_eos_ban\" must be true or false, not {cfg['think_eos_ban']!r}")
    svc.think_eos_ban = cfg.get("think_eos_ban", True) is not False         # #5839/#9245: default ON; explicit false turns it off
    if cfg.get("engine_quit_wait_s") is not None:
        try:
            qws = float(cfg["engine_quit_wait_s"])
            if qws <= 0 or not math.isfinite(qws):
                raise ValueError
        except (TypeError, ValueError):
            raise SystemExit(f"[strata] config \"engine_quit_wait_s\" must be a positive number of seconds, not {cfg['engine_quit_wait_s']!r}")
        if hasattr(svc.engine, "quit_wait_s"):
            svc.engine.quit_wait_s = qws
        else:
            try:
                setattr(svc.engine, "quit_wait_s", qws)
            except Exception:  # noqa: BLE001
                pass
    svc.reasoning_soft_landing = cfg.get("reasoning_soft_landing") is True  # opt-in, off by default
    if cfg.get("images"):                               # image generation (serve/images.py), set up by setup --images
        icfg = {k: (os.path.abspath(os.path.join(cfg.get("cwd") or ".", v))
                    if k in ("exe", "diffusion_model", "vae", "llm", "out_dir") and isinstance(v, str)
                    and not os.path.isabs(v) else v)
                for k, v in cfg["images"].items()}
        try:
            svc.images = images_api.ImageGen(icfg, log=appendlog.open_append(cfg["log"]) if cfg.get("log") else None)
        except ValueError as e:
            raise SystemExit(f"[strata] config: {e}")
        gone = svc.images.missing()
        if gone:
            print(f"[strata] image generation: missing {', '.join(gone)} - requests fail until setup --images has run "
                  "again", flush=True)
        noise_problem = svc.images.noise_problem()
        if noise_problem:
            print(f"[strata] image generation: {noise_problem}", flush=True)
        vae_problem = svc.images.vae_problem()
        if vae_problem:
            print(f"[strata] image generation: {vae_problem}", flush=True)
        print(f"[strata] image generation: {svc.images.model} {icfg.get('quant') or ''} on "
              f"{icfg.get('backend') or '?'} (POST /v1/images/generations; GPU policy {svc.images.policy})", flush=True)
    if cfg.get("prevent_sleep") is not None and not isinstance(cfg["prevent_sleep"], bool):
        raise SystemExit(f"[strata] config \"prevent_sleep\" must be true or false, not {cfg['prevent_sleep']!r}")
    from serve.keepawake import KeepAwake
    svc.keep_awake = KeepAwake.create(cfg.get("prevent_sleep") is True)      # #1727: opt-in, Windows only
    level_source = None
    if qwen4_kind.is_qwen4(cfg) and cfg.get("reasoning_effort") is None:       # Qwen4-35B-A3B: the launcher's thinking effort (off | low | high | xhigh) is the level of requests that name none
        level_source = qwen4_kind.effort_source(cfg)                           # (named in the start line below: which key the level came from)
        cfg["reasoning_effort"] = qwen4_kind.effort_default(cfg)
    if svc.muse and cfg.get("reasoning_effort") is None:
        cfg["reasoning_effort"] = muse_kind.default_effort(cfg)
        level_source = "effort in the config" if cfg.get("effort") is not None else "Muse-Glimmer default (strength 512)"
    if cfg.get("reasoning_effort") is not None:         # #1641: the thinking level of requests that name none
        try:
            svc.config_effort = clean_shared_defaults(
                {"reasoning_effort": cfg["reasoning_effort"]},
                hy4=(hy4_kind.is_hy4(cfg) or cfg.get("arch") == "hy4-flash" or svc.model_arch == "hy4-flash"),
                qwen4=qwen4_kind.is_qwen4(cfg),
                ling32=ling32_kind.is_ling32(cfg),
                nemochonk=nemochonk_kind.is_nemochonk(cfg),
                muse=svc.muse,
                dsv41=(getattr(svc, "dsv41", False) or dsv41_kind.is_dsv41(cfg)),
            ).get("reasoning_effort")
        except ValueError as e:
            raise SystemExit(f"[strata] config {e}")
    line = thinking_level_line(svc.config_effort, svc.inkling, level_source)
    if line:
        print(line, flush=True)
    svc.codex_thread_titles = cfg.get("codex_thread_titles") is True    # #923: opt-in, off by default
    svc.codex_compaction_cache = cfg.get("codex_compaction_cache") is True   # #924: opt-in, off by default
    try:
        svc.set_aliases(cfg.get("aliases"))             # #297: other names the model answers to
    except ValueError as e:
        raise SystemExit(f"[strata] config {e}")
    if svc.aliases:
        print(f"[strata] model aliases: {', '.join(svc.aliases)}", flush=True)
    if a.strict_model or cfg.get("strict_model") is True:
        svc.strict_model = True
    if a.any_model or cfg.get("any_model") is True:
        svc.any_model = True
    if svc.any_model and svc.strict_model:
        raise SystemExit("[strata] strict_model and any_model are opposites: turn one of them off")
    svc.api_key = preflight_api_key
    # #5004 (the config's "api_keys"): keys with their own admission limits.  They are keys the server accepts,
    # so they join the accepted set before the telemetry-key clash check below sees it.  The reservations are
    # sanity-checked against the "parallel" asked for here; KeyLimits follows the engine's own batch after that.
    par = a.parallel if getattr(a, "parallel", None) is not None else cfg.get("parallel")
    key_slots = par if isinstance(par, int) and not isinstance(par, bool) and par >= 1 else 1
    try:
        key_policies = api_key_limits_of(cfg.get("api_keys"), key_slots)
    except ValueError as e:
        raise SystemExit(f"[strata] config {e}")
    if key_policies:
        if no_key_chosen:
            raise SystemExit('[strata] config "api_keys" and the choice to serve without a key contradict each other')
        merged = key_list(svc.api_key)
        merged += [p["key"] for p in key_policies if p["key"] not in merged]
        svc.api_key = merged
        svc.key_limits = KeyLimits(key_policies, lambda: max(1, int(getattr(svc.engine, "batch", 0) or 0)))
        print(f"[strata] api_keys: {len(key_policies)} key(s) with their own limits "
              f"({', '.join(p['name'] for p in key_policies)}); GET /status shows what each holds", flush=True)
    try:
        svc.telemetry_key = api_key_of(os.environ.get("STRATA_TELEMETRY_KEY") or cfg.get("telemetry_read_key", ""))
    except ValueError as e:
        print(f"[strata] invalid telemetry_read_key: {e}", file=sys.stderr)
        return 2
    if set(key_list(svc.api_key)) & set(key_list(svc.telemetry_key)):
        print("[strata] telemetry_read_key must differ from every inference API key", file=sys.stderr)
        return 2
    if not svc.api_key and "api_key" in cfg and not no_key_chosen:             # #569: written, but empty: the server has none (a warning, not a stop)
        print("[strata] the api_key in the config is empty: this server has no API key (anyone who can reach it can "
              "use it); set one, or leave api_key out", file=sys.stderr, flush=True)
    svc.cors_origins = origins_of(cfg.get("cors_origins"), "cors_origins", wildcard=True)
    svc.trusted_origins = origins_of(cfg.get("trusted_origins"), "trusted_origins", wildcard=False)
    try:
        svc.allowed_hosts = allowed_hosts_of(cfg.get("allowed_hosts"), os.environ.get("STRATA_ALLOWED_HOSTS", ""))
    except ValueError as e:
        raise SystemExit(f"[strata] config {e}")
    if svc.allowed_hosts:
        print("[strata] Host check off: any name reaches this server (allowed_hosts \"*\")" if "*" in svc.allowed_hosts
              else f"[strata] also answers to the host names {', '.join(svc.allowed_hosts)} (allowed_hosts)", flush=True)
    svc.api_monitor = a.api_monitor or cfg.get("api_monitor") is True
    _cd_env = os.environ.get("STRATA_CALLER_DETAIL", "").strip().lower()
    svc.caller_detail = (a.caller_detail or cfg.get("caller_detail") is True
                         or (cfg.get("caller_detail") is not False and _cd_env in ("1", "true", "yes", "on")))
    _cp_env = os.environ.get("STRATA_CALLER_PROC", "").strip().lower()
    svc.caller_proc = (a.caller_proc or cfg.get("caller_proc") is True
                       or (cfg.get("caller_proc") is not False and _cp_env in ("1", "true", "yes", "on")))
    if svc.api_monitor:
        print("[strata] API request monitor on (/api-monitor): the last 100 requests' prompts and answers are kept in "
              "memory" + ("" if svc.api_key else "; anyone who can reach this server can read them (no API key)"),
              flush=True)
    if svc.caller_detail:
        print("[strata] caller detail on (/metrics): workspace names and short prompt hints are kept in memory"
              + ("" if svc.api_key else "; anyone who can reach this server can read them (no API key)"),
              flush=True)
    if svc.cors_origins:
        print(f"[strata] CORS on /v1/* for {', '.join(svc.cors_origins)}"
              + ("" if svc.api_key or "*" not in svc.cors_origins else
                 " - WARNING: any web page may use the model (no API key)"), flush=True)
    svc.idle_unload_s = a.idle_unload if a.idle_unload is not None else float(cfg.get("idle_unload_s") or 0)
    svc.min_free_vram_mib = a.min_free_vram_mib if a.min_free_vram_mib is not None else \
        int(cfg.get("min_free_vram_mib") or 0)
    svc.before_load = a.before_load or cfg.get("before_load") or None
    try:
        svc.before_load_timeout_s = float(cfg.get("before_load_timeout_s") or svc.before_load_timeout_s)
    except (TypeError, ValueError):
        print("[strata] \"before_load_timeout_s\" in the config is not a number; using "
              f"{svc.before_load_timeout_s:g} s", flush=True)
    svc.before_load_ignore_failure = cfg.get("before_load_ignore_failure") is True
    svc.before_load_strict = cfg.get("before_load_strict") is True
    # --slot-save-path is relative to the working directory the server was started in; the config's slot_save_path
    # to the config's "cwd" (the engine's folder) when it has one.  Either way the engine gets an absolute path.
    if a.slot_save_path or cfg.get("slot_save_path"):
        try:
            svc.slot_save_path = slot_save_dir(a.slot_save_path) if a.slot_save_path else \
                slot_save_dir(cfg["slot_save_path"], cfg.get("cwd"))
        except (ValueError, OSError) as e:
            raise SystemExit(f"[strata] {e}")
        print(f"[strata] slot save/restore on: {svc.slot_save_path} (session files are kept until deleted: "
              "about 1.2 GB per 63K-token conversation; restore only files this server wrote)", flush=True)
    mode = str(cfg.get("anthropic_thinking") or "model")   # #278: "on_request" = only when the request asks
    if mode not in ("model", "on_request"):
        raise SystemExit(f"[strata] config anthropic_thinking must be \"model\" or \"on_request\", not {mode!r}")
    svc.anthropic_think_unasked = mode == "model"
    svc.tool_call_recovery = tool_call_recovery_setting(cfg)
    svc.undeclared_tool_calls = undeclared_tool_calls_setting(cfg)
    retry = cfg.get("tool_markup_retry", True)         # (a): false (or STRATA_TOOL_MARKUP_RETRY=0) sends the markup as text
    if not isinstance(retry, bool):
        raise SystemExit(f"[strata] config \"tool_markup_retry\" must be true or false, not {retry!r}")
    svc.tool_markup_retry = svc.tool_markup_retry and retry
    etu = cfg.get("env_to_user", False)                # opt-in: see frontend._env_to_user
    if not isinstance(etu, bool):
        raise SystemExit(f"[strata] config \"env_to_user\" must be true or false, not {etu!r}")
    import serve.frontend as _frontend
    _frontend.ENV_TO_USER = etu
    rs = cfg.get("repeat_stop_tokens", REPEAT_STOP_TOKENS)   # #606: opt-out with 0
    if isinstance(rs, bool) or not isinstance(rs, int) or rs < 0:
        raise SystemExit(f"[strata] config \"repeat_stop_tokens\" must be a whole number >= 0 (0 = off), not {rs!r}")
    svc.repeat_stop_tokens = rs
    svc.effort_end = bool(effort_end)                   # #458: "effort_position": "end" with an engine that has it
    cfg_direct_t1 = cfg.get("loop_direct_t1")
    if cfg_direct_t1 is not None and not isinstance(cfg_direct_t1, bool):
        raise SystemExit(f'[strata] config "loop_direct_t1" must be true or false, not {cfg_direct_t1!r}')
    svc.loop_direct_t1 = bool(a.loop_direct_t1 or cfg_direct_t1 is True or qwen4_kind.loop_direct_default(cfg))
    if svc.loop_direct_t1 and int((getattr(engine, "info", None) or {}).get("loop_passes") or 0) >= 2:
        print("[strata] loop_direct_t1: non-thinking requests (enable_thinking=false) run stock single-pass "
              "(loop_passes=1) unless overridden", flush=True)
    if cfg.get("reasoning_budget_tokens") is not None:  # #123: a default thinking budget for every request
        svc.reasoning_budget_configured = True
        try:
            svc.reasoning_budget_tokens = cfg["reasoning_budget_tokens"]
            budget = svc.reasoning_budget({})
        except ValueError as e:
            raise SystemExit(f"[strata] config {e}")
        if budget:
            print(f"[strata] thinking budget: {budget} tokens (reasoning_budget_tokens; a request can set its own)",
                  flush=True)
    if isinstance(cfg.get("reasoning_budget_by_effort"), dict):   # #11594: opt-in per-effort thinking budget map
        parsed_by_eff = {}
        for k, v in cfg["reasoning_budget_by_effort"].items():
            if v is not None and not isinstance(v, bool) and isinstance(v, (int, float)) and float(v).is_integer():
                parsed_by_eff[str(k).strip().lower()] = max(0, int(v))
        svc.reasoning_budget_by_effort = parsed_by_eff
    # B16 (#12138): default reasoning_loop_recovery to "recover" for Qwen4-35B-A3B when not explicitly set in config.
    default_recovery = "recover" if qwen4_kind.is_qwen4(cfg) else False
    recovery = cfg.get("reasoning_loop_recovery", default_recovery)   # #728: false (default) | "stop" | "recover" (true)
    if recovery is True:
        recovery = "recover"
    if recovery is not False and recovery not in ("stop", "recover"):
        raise SystemExit("[strata] config \"reasoning_loop_recovery\" must be false, \"stop\" or \"recover\", "
                         f"not {recovery!r}")
    if recovery == "recover" and svc.nemochonk:
        print("[strata] reasoning_loop_recovery \"recover\" is not supported for nemochonk; using \"stop\" instead",
              flush=True)
        recovery = "stop"
    svc.reasoning_loop_recovery = recovery
    monitor_env = env if a.engine == "strata" else None
    telemetry_backend = monitor_backend(cfg, monitor_env)
    svc.gpu_index = monitored_gpu(gpu_list(cfg), monitor_env, telemetry_backend)   # the card the engine runs on (#51, #4640)
    svc.gpu_indices = gpu_list(cfg)                     # ... or every card of a layer split (issue #112)
    if a.engine == "strata" and groups:                 # replicas: every card of every group
        svc.gpu_indices = [c for g in groups for c in g]
        svc.gpu_index = svc.gpu_indices[0]
        svc.replica_gpu_groups = groups
    if a.engine == "strata" and split:                  # split serving: the two cards (the prefill card first)
        svc.gpu_indices = [split["prefill_gpu"], split["decode_gpu"]]
        svc.gpu_index = split["decode_gpu"]
    if a.engine == "strata" and not groups and not split:    # helper / peer cards too, so the Monitor samples them
        roles = {}
        base = list(svc.gpu_indices or [svc.gpu_index])
        for card, role in helper_gpus(cfg, env):
            if card not in base:
                base.append(card)
                roles[card] = role
        if len(base) > len(svc.gpu_indices or []):
            svc.gpu_indices = base
            print("[strata] Monitor: watching " + ", ".join(
                f"GPU {c} ({roles.get(c, 'main')})" for c in base) + " (as nvidia-smi numbers them)", flush=True)
    svc.terminal_visibility_order = visible_device_order(monitor_env, telemetry_backend)
    svc.terminal_topology_mode = ("replicas (configured)" if a.engine == "strata" and groups
                                  else "split serve (configured)" if a.engine == "strata" and split
                                  else "layer split (configured)" if a.engine == "strata" and layer_split_of(cfg)
                                  else "single GPU or CPU" if a.engine == "strata" else "mock")
    svc.terminal_configured_split = (layer_split_value(cfg) if a.engine == "strata" and layer_split_of(cfg)
                                     else None)
    svc.backend = telemetry_backend
    if a.config:
        svc.config_path = a.config                      # #564: the web page's Settings view
    if a.config:                                        # the Chat settings shared with other apps, from last time
        svc.shared_path = str(Path(a.config).with_suffix("")) + ".shared-settings.json"
        svc.shared = load_shared_settings(
            svc.shared_path,
            hy4=(svc.hy4 or svc.model_arch == "hy4-flash" or getattr(svc, "family", None) == "hy4-flash"),
            qwen4=(getattr(svc, "family", None) == "qwen4"),
            ling32=getattr(svc, "ling32", False),
            nemochonk=getattr(svc, "nemochonk", False),
            muse=svc.muse,
            dsv41=(getattr(svc, "dsv41", False) or getattr(svc, "family", None) == "deepseek41" or dsv41_kind.is_dsv41(cfg)),
        )   # #4933/#11077: one unknown key no longer clears the rest; honor loaded model family levels
        if svc.shared:
            print("[strata] other apps use the Chat settings: " +
                  ", ".join(f"{k}={v}" for k, v in svc.shared.items()), flush=True)
    if hub is not None:
        import atexit
        svc.mcp = hub
        # #2343: tool images reach a model that reads pictures unless the config says "image_results": false
        hub.settings["image_results"] = resolve_image_results(hub.settings, svc.has_vision())
        if hub.settings["image_results"]:
            hub.media_dir = Path(a.config).with_suffix(".tool-media") if a.config else Path.cwd() / ".tool-media"
        print(f"[strata] starting {len(hub.servers)} MCP server{'s' * (len(hub.servers) != 1)} for the web app's "
              f"chat: {', '.join(hub.servers)}", flush=True)
        hub.start()
        atexit.register(hub.close)                      # the servers Strata started end with it
    httpd = serve(svc, host=a.host, port=a.port)
    bound_port = httpd.server_address[1]               # --port 0: report the port the OS actually assigned
    svc.start_idle_unload()
    svc.start_vision_idle()
    svc.start_idle_warmup()
    here = "[::1]" if a.host == "::" else "127.0.0.1" if a.host in ("0.0.0.0", "") else f"[{a.host}]" if ":" in a.host else a.host
    print(f"ready: http://{here}:{bound_port}/v1  (OpenAI: /v1/chat/completions, Anthropic: /v1/messages, "
          f"context {engine.max_context} tokens{', images on' if svc.has_vision() else ''}"
          f"{', API key required' if svc.api_key else ''})", flush=True)
    print(f"       open http://{here}:{bound_port}/ in a browser to chat; close this window to stop the model", flush=True)
    if a.host not in ("127.0.0.1", "localhost", "::1"):
        # issue #26: reachable from other devices - say at which address, and what can still block it
        ips = [f"[{a.host}]"] if ":" in a.host and a.host != "::" else [] if a.host == "::" else lan_addresses()
        for ip in ips:
            print(f"       from other devices: http://{ip}:{bound_port}/   (API: http://{ip}:{bound_port}/v1)", flush=True)
        if not ips:
            address = "[<this PC's IPv6 address>]" if a.host == "::" else "<this PC's IP address>"
            print(f"       from other devices: http://{address}:{bound_port}/", flush=True)
        if not svc.api_key:
            print("       WARNING: " + open_server_warning(bound_port, tools=svc.mcp is not None),
                  flush=True)
        if os.name == "nt":
            print("       nothing arrives? Windows Firewall blocks it until allowed: accept its prompt for Python, or run "
                  "in an admin PowerShell:\n         New-NetFirewallRule -DisplayName \"Strata " + str(bound_port) + "\" "
                  "-Direction Inbound -Protocol TCP -LocalPort " + str(bound_port) + " -Action Allow -Profile Private\n"
                  "       (and set this network to Private in Windows' network settings)", flush=True)
    if a.open and cfg.get("open_browser") is not False:   # #609: the config's "open_browser": false wins (an older
        import webbrowser                                  # run-<model>.bat still passes --open)
        # on its own thread: webbrowser.open waits for the browser launcher, which on Linux can run for as long as
        # the browser does, and the main thread must be free to take Ctrl+C and SIGTERM (#1872)
        threading.Thread(target=webbrowser.open, daemon=True, name="strata-open-browser",
                         args=(f"http://{here}:{bound_port}/",)).start()
    if ready_path is not None or event_sink is not None:
        ready_host = f"[{here}]" if ":" in here and not here.startswith("[") else here
        record = {"schema_version": 1, "instance_id": svc.instance_id, "pid": os.getpid(),
                  "api_url": f"http://{ready_host}:{bound_port}", "bound_host": a.host, "bound_port": bound_port,
                  "model_id": svc.model, "model_state": "unloaded" if lazy else "ready",
                  "api_state": "ready", "created_at": time.time()}
    interrupted = False
    drained = True
    try:
        # inside the try: a SIGTERM that arrives the moment the ready file is visible (a supervisor that reads it and
        # stops the server at once) takes the clean stop below, not an uncaught KeyboardInterrupt with the file left behind
        if ready_path is not None:
            try:
                ready_file.publish(ready_path, record)
            except OSError as e:
                print(f"[strata] could not write ready file ({type(e).__name__})", file=sys.stderr)
                return 6                                # the finally below closes everything once
        if event_sink is not None:
            notify_lifecycle("ready", record)
        while True:
            time.sleep(1)                               # Windows never delivers Ctrl+C to an untimed Event.wait()
    except KeyboardInterrupt:
        interrupted = True
        notify_lifecycle("stopping", {"reason": termination, "instance_id": svc.instance_id})
        print("\n[strata] stopping (Ctrl+C again to end the engine at once) ...", flush=True)
    finally:
        cancelled = 0
        if a.shutdown_timeout is not None:
            pending = svc.begin_drain()
            notify_lifecycle("draining", {"instance_id": svc.instance_id,
                                          "pending_requests": pending,
                                          "deadline_s": a.shutdown_timeout})
            if pending:
                print(f"[strata] draining {pending} inference call(s) for up to {a.shutdown_timeout:g} s ...",
                      flush=True)
            pending = svc.wait_for_drain(a.shutdown_timeout)
            if pending:
                cancelled = svc.cancel_owned_requests()
                print(f"[strata] drain deadline expired; cancelling {cancelled} owned request(s) ...", flush=True)
                svc.wait_for_drain(5)
                drained = False
        else:
            # #6055: without --shutdown-timeout there is no wait, but a request that arrives while the engine closes is
            # still refused (503 server_draining, retry elsewhere) instead of being accepted and cut off with 0 tokens
            svc.begin_drain()
        closers =[httpd.shutdown, getattr(engine, "close", None), vision.shutdown if vision else None,
                   hub.close if hub is not None else None]
        try:
            for close in filter(None, closers):
                try:
                    close()
                except KeyboardInterrupt:               # a second Ctrl+C: don't wait for the engine to free its memory
                    if getattr(engine, "proc", None):
                        engine.proc.kill()
                        try:
                            from serve import cache_drop
                            cache_drop.drop_after_exit(engine)       # opt-in (STRATA_DROP_CACHE_ON_EXIT=1), default unchanged
                        except Exception as e:  # noqa: BLE001 - never block the exit
                            print(f"[strata] could not release the model files' cache: {e}", flush=True)
        finally:
            if ready_path is not None:
                ready_file.remove_if_owned(ready_path, svc.instance_id)
            finished.set()
        if interrupted:
            print("[strata] stopped", flush=True)
    exit_code = (8 if not drained else
                 interrupt_exit_code if interrupted and termination == "sigint" else 0)
    notify_lifecycle("stopped", {"instance_id": svc.instance_id, "reason": termination if interrupted else "normal",
                                 "drained": drained, "cancelled_requests": cancelled,
                                 "exit_code": exit_code})
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
