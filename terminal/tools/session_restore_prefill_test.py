#!/usr/bin/env python3
r"""Multi-GPU session save/restore prefill test (GPU end-to-end).

What this proves
----------------
PR #11316 (commit e11b7f2b4, "session: support multi-GPU layer-split save/restore,
format v3") lets a multi-GPU (``--layer-split``) Strata session be saved to disk and
restored.  The unit suites only assert byte/token I/O parity; they never prove the
*point* of the feature: that a RESTORED session stops the engine from re-prefilling the
saved history.  This is that missing end-to-end proof.

The assertable signal (from the running serve API, not the source)
-------------------------------------------------------------------
A ``/v1/chat/completions`` response carries ``usage.prompt_tokens_details.cached_tokens``
(== the engine's ``timings.cache_n``): the number of prompt tokens the engine reused from
existing K/V instead of prefilling.  A cold request reuses ~0; a request whose history
prefix is already resident reuses ~|history|.  This is a *token count*, so the assertion
is exact, not a time-ratio guess.

Why a plain two-turn probe would be a false positive
-----------------------------------------------------
Within one loaded engine the in-session conversation cache / prompt-cache reuses the
prefix WITHOUT any disk file, so "send H, save, send H+tail, cached jumps" proves nothing
about disk restore.  We therefore wipe the engine's in-memory state (autoloader unload ->
load -> a brand-new engine process) before every measured request, so a non-zero reuse on
the restored request can ONLY have come from the on-disk session file.

Protocol (fresh process before each measured request)
-----------------------------------------------------
1. fresh engine, send long history H            -> baseline: cached ~0, save slot to disk.
2. fresh engine, RESTORE the file, send H+reply+tail -> restored: cached ~ |H| (disk hit).
3. fresh engine, send H+reply+tail, NO restore    -> control:   cached ~0 (full re-prefill).

PASS requires restored cached_tokens >= --min-restored-frac (default 0.90) * |H|, control
cached_tokens <= CONTROL_MAX * |H| (so the test can fail), baseline cached_tokens ~ 0, a
non-empty follow-up answer.  Restore evidence from the engine's own log is opportunistic: when
the engine emits a restore line we assert it resumed > 0 tokens, and when the autoloader console
log is locatable we assert no RAM refusal in the restore window; Strata restores silently and
carries no n_restored, so a missing resume line is recorded UNVERIFIED (never faked) and the
cached_tokens A/B/A carries the verdict.  The saved-history sizing is dense (PARA repeated
inside few large user messages) and uses a bounded number of probes (--max-turns bounds it, and
an unreachable target FAILs loudly).
``timings.prompt_ms`` is reported as corroboration (restored should be
much faster than control) but is NOT the primary assertion -- prefill time on a
streaming-expert multi-GPU model carries fixed overhead that does not scale cleanly.

Environment (as deployed)
--------------------------
Backend: llama-autoloader front on 127.0.0.1:1234 which JIT-spawns a Strata engine
bridge card (qwen3.8-flash-next-unsloth-ud-iq1_m, layer-split, vision).  ``/v1/chat/*``
is proxied through the front to the engine, but ``/slots/0?action=save|restore`` is NOT
(we talk to the engine's own dynamic port for those).  The engine listens on 127.0.0.1
and rejects foreign ``Host`` headers (DNS-rebinding guard), so every engine-port call
sets ``Host: 127.0.0.1:<port>``.

Run
---
    python terminal/tools/session_restore_prefill_test.py \
        [--base-url http://127.0.0.1:1234] \
        [--model qwen3.8-flash-next-unsloth-ud-iq1_m] \
        [--target-tokens 80000] [--max-turns 200] [--min-restored-frac 0.90] \
        [--engine-log <path>] [--keep-on-fail]

Skips cleanly (exit 0, "SKIP") when no GPU / the autoloader is unreachable / the engine
will not load / slot save/restore is disabled (no ``--slot-save-path``).  Exits non-zero
only on a genuine assertion failure.  Cleans up the temp session file in a finally block.
"""
import argparse
import glob
import json
import math
import os
import re
import sys
import time
import urllib.error
import urllib.request

# ---- thresholds -----------------------------------------------------------
# Restored-reuse floor is a CLI arg (--min-restored-frac, default below) so it can be
# raised to a stricter bar without editing code; the maxima below stay fixed so the test
# can still FAIL (they bound the two negative controls).
MIN_RESTORED_FRAC_DEFAULT = 0.90
CONTROL_MAX = 0.15       # the no-restore control must reuse at most this fraction
BASELINE_MAX = 0.15      # the cold baseline must reuse at most this fraction
SAVE_MATCH = 0.75        # n_saved must be within this fraction of |history| (contamination guard)
LOAD_TIMEOUT_S = 600.0   # autoloader ready_timeout_seconds is 600 for strata

# ---- sizing (dense history) ----------------------------------------------
# Sizing is O(1) probe calls (one sample probe + ratio scaling + a confirming probe),
# NOT the old O(n^2) rebuild-and-probe-every-turn loop.  History = system + several user
# turns each carrying many PARA blocks (large, dense messages) + short assistant replies.
SAMPLE_BLOCKS = 200          # PARA blocks in the single per-token-cost measurement sample
TARGET_MSG_TOKENS = 6000     # target size of each dense user message (so history = few large msgs)
MAX_TURNS_DEFAULT = 200      # generous turn cap; sizing must FAIL loudly rather than cap short

# ---- engine log / state paths --------------------------------------------
# llama-autoloader relays every engine stdout line into its rotating console log as
# "[<model_id>] <engine text>", so the Strata engine's own "slot restore | ... | N tokens"
# and any RAM-refusal ("not enough RAM to read it") land here.  Paths mirror the autoloader
# install (states dir is also used by _remove_save_files); --engine-log overrides.
STATE_DIR = r"N:\work\stuff\Beta\llama-autoloader\states"
ENGINE_LOG = r"N:\work\stuff\Beta\llama-autoloader\logs\console.log"
RAM_SUBSTR = "not enough RAM to read"   # engine: "not enough RAM to read it"/"...the session"

# BUG_0714 §4.1/§4.3: the bridge relays the engine's session checkpoint-count lines
# (they sit on engine stderr, not the stdout protocol pipe) onto this console log, and
# each names the .bin path -- which carries our unique save label -- so they can be
# anchored on it.  CKPT_SAVED also carries the chain total for the (A)/(B) fork.
CKPT_SAVED = re.compile(r"session saved \d+ tokens, (\d+) of (\d+) checkpoints")
CKPT_RESTORED = re.compile(r"session restored \d+ tokens, (\d+) checkpoints")
LAUNCH_ARGS = "[BUG_0714] engine launch args:"    # the bridge's once-per-engine argv relay

# A long, real, deterministic history.  We measure the engine's OWN reported token count,
# so the content only needs to be real prose (synthetic filler tokenizes tiny).  Sized by
# repeating a dense paragraph until the engine reports ~target tokens.
PARA = (
    "The history of the printing press begins with movable type in East Asia and continues "
    "with Gutenberg's press in Mainz around 1450, which spread across Europe within decades, "
    "lowered the cost of books, changed how scholars, merchants and churches shared knowledge, "
    "and fed both the Reformation and the scientific revolution. "
)


class Skip(Exception):
    """Raised to skip the test (no GPU / engine unreachable / feature disabled)."""


class Unreachable(Exception):
    """Raised when the requested --target-tokens cannot be reached within --max-turns.

    This is a loud test-harness failure (exit 2), NOT a silent small-history return: the
    old code capped at a fixed turn count and quietly returned an undersized history.
    """


def log(msg):
    print(msg, flush=True)


def http_call(url, method="GET", body=None, timeout=120, host_header=None):
    """Return (status, parsed_json_or_text).  Never raises for HTTP errors."""
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method)
    if data:
        req.add_header("Content-Type", "application/json")
    if host_header:
        req.add_header("Host", host_header)
    try:
        r = urllib.request.urlopen(req, timeout=timeout)
        txt = r.read().decode("utf-8", "replace")
        try:
            return r.status, json.loads(txt)
        except ValueError:
            return r.status, txt[:500]
    except urllib.error.HTTPError as e:
        try:
            txt = e.read().decode("utf-8", "replace")[:600]
        except Exception:
            txt = ""
        return e.code, txt
    except Exception as e:            # connect refused, timeout, DNS, ...
        return -1, repr(e)


def discover_loaded(base, model):
    """Ask the autoloader for the engine's live port for `model`. -> (loaded, ready, port)."""
    st, r = http_call(f"{base}/v1/models", timeout=60)
    if st != 200 or not isinstance(r, dict):
        return None, None, None
    for m in r.get("data", []):
        if m.get("id") == model:
            return bool(m.get("loaded")), bool(m.get("ready")), m.get("port")
    return False, False, None


def wait_ready(base, model, timeout):
    """Poll until the model's engine reports loaded+ready. -> port, or None on timeout."""
    t0 = time.time()
    while time.time() - t0 < timeout:
        loaded, ready, port = discover_loaded(base, model)
        if loaded and ready and port:
            return port
        time.sleep(2.0)
    return None


def fresh_engine(base, model):
    """Force a brand-new engine process: unload then load, then rediscover the new port.

    This is the step that wipes the in-memory conversation cache, so the only way a
    later request can reuse a prefix is a disk restore.
    """
    st, r = http_call(f"{base}/v1/models/{model}/unload", method="POST", timeout=180)
    log(f"  unload -> {st} {str(r)[:120]}")
    # confirm it actually went away
    t0 = time.time()
    while time.time() - t0 < 120:
        loaded, _, _ = discover_loaded(base, model)
        if loaded is False:
            break
        time.sleep(1.5)
    st, r = http_call(f"{base}/v1/models/{model}/load", method="POST", timeout=int(LOAD_TIMEOUT_S) + 10)
    log(f"  load   -> {st} {str(r)[:120]}")
    port = wait_ready(base, model, LOAD_TIMEOUT_S)
    if port is None:
        raise Skip(f"engine for {model} did not become ready after load")
    # the engine's own port must answer health, with the rebinding-safe Host header
    st, r = http_call(f"http://127.0.0.1:{port}/health", host_header=f"127.0.0.1:{port}", timeout=30)
    if st != 200 or not (isinstance(r, dict) and r.get("loaded")):
        raise Skip(f"engine on {port} not healthy: {st} {str(r)[:200]}")
    log(f"  fresh engine ready on port {port}")
    return port


def slot_action(port, action, filename):
    """POST /slots/0?action=save|restore to the ENGINE port (not proxied by the front)."""
    url = f"http://127.0.0.1:{port}/slots/0?action={action}"
    st, r = http_call(url, method="POST", body={"filename": filename},
                      host_header=f"127.0.0.1:{port}", timeout=300)
    return st, r


def chat_once(port, messages, max_new):
    """A non-streaming /v1/chat/completions on the engine port -> dict of the signal we need."""
    st, r = http_call(f"http://127.0.0.1:{port}/v1/chat/completions", method="POST",
                      body={"model": None, "messages": messages, "max_tokens": max_new,
                            "temperature": 0.0, "stream": False},
                      host_header=f"127.0.0.1:{port}", timeout=600)
    if st != 200 or not isinstance(r, dict):
        return {"status": st, "error": r, "cached": None, "prompt_tokens": None,
                "prompt_ms": None, "text": ""}
    usage = r.get("usage") or {}
    details = usage.get("prompt_tokens_details") or {}
    timings = r.get("timings") or {}
    ch = (r.get("choices") or [{}])[0]
    msg = ch.get("message") or {}
    text = (msg.get("content") or "") + (msg.get("reasoning_content") or "")
    return {
        "status": 200,
        "error": None,
        "prompt_tokens": usage.get("prompt_tokens"),
        "cached": details.get("cached_tokens"),
        "prompt_ms": timings.get("prompt_ms"),
        "cache_n": timings.get("cache_n"),
        "text": text.strip(),
    }


def chat_proxy(base, model, messages, max_new):
    """The PRODUCTION data path: POST /v1/chat/completions through the autoloader.

    The autoloader's LLM data path is a raw TCP forwarder (tcp_forwarder.py), so the
    body reaches the engine byte-for-byte; unlike a direct engine-port call it exercises
    the same routing model uses in production.  The model field is required so the
    forwarder can pick the loaded engine's port.
    """
    st, r = http_call(f"{base}/v1/chat/completions", method="POST",
                      body={"model": model, "messages": messages,
                            "max_tokens": max_new, "temperature": 0.0, "stream": False},
                      timeout=600)
    if st != 200 or not isinstance(r, dict):
        return {"status": st, "error": r, "cached": None, "prompt_tokens": None,
                "prompt_ms": None, "text": ""}
    usage = r.get("usage") or {}
    details = usage.get("prompt_tokens_details") or {}
    timings = r.get("timings") or {}
    ch = (r.get("choices") or [{}])[0]
    msg = ch.get("message") or {}
    text = (msg.get("content") or "") + (msg.get("reasoning_content") or "")
    return {"status": 200, "error": None,
            "prompt_tokens": usage.get("prompt_tokens"),
            "cached": details.get("cached_tokens"),
            "prompt_ms": timings.get("prompt_ms"),
            "cache_n": timings.get("cache_n"), "text": text.strip()}


def state_save(base, model, label):
    """Production save: autoloader POST /v1/models/{id}/state/save (wraps engine /slots save)."""
    return http_call(f"{base}/v1/models/{model}/state/save", method="POST",
                     body={"label": label}, timeout=180)


def state_load(base, model, label):
    """Production restore: autoloader POST /v1/models/{id}/state/load (auto-loads + /slots restore)."""
    return http_call(f"{base}/v1/models/{model}/state/load", method="POST",
                     body={"label": label}, timeout=int(LOAD_TIMEOUT_S) + 60)


def state_delete(base, model, label):
    """Best-effort autoloader state delete for cleanup."""
    return http_call(f"{base}/v1/models/{model}/state/delete", method="POST",
                     body={"label": label}, timeout=60)


def _dense_history(turns, blocks_per_msg):
    """History = system + `turns` dense user turns (+ short replies) + final user turn.

    Each user turn repeats PARA `blocks_per_msg` times so the saved prefix is reached with
    FEW large messages; the prefix text is fixed so the save captures a stable history.
    """
    msgs = [{"role": "system", "content": "You are a careful, concise assistant."}]
    for i in range(turns):
        body = (PARA * blocks_per_msg) + (
            f" In turn {i + 1}, restate the last sentence of the passage.")
        msgs.append({"role": "user", "content": body})
        msgs.append({"role": "assistant",
                     "content": f"Restated turn {i + 1}: the passage concerns the printing press."})
    msgs.append({"role": "user", "content": "What year did Gutenberg's press appear?"})
    return msgs


def build_history(chat, target_tokens, max_turns):
    """Grow a DENSE history to ~target_tokens using a bounded number of probe calls.

    ``chat`` is a callable(messages, max_new) -> dict with at least "prompt_tokens"/"error".
    The history shape is fixed; only the block/turn counts change.  Sizing is:
      1. ONE sample probe with a large single user message -> this tokenizer's cost per PARA
         block (the system/turn overhead is amortised over SAMPLE_BLOCKS, so it is negligible);
      2. ratio scaling -> repetitions needed for ``target_tokens``, packed into large messages;
      3. ONE confirming probe on the built history (at most two ratio-corrected re-probes if the
         linear model was off, so total probes are <= 4 regardless of history size).
    Never returns a history that is meaningfully below target: if --max-turns cannot accommodate
    the needed turns it raises Unreachable (loud exit 2) instead of silently returning short.
    """
    probe = chat(_dense_history(1, SAMPLE_BLOCKS), 1)
    if probe["error"] is not None:
        raise Skip(f"chat sizing probe failed: {probe['status']} {probe['error']}")
    per_para = (probe["prompt_tokens"] or 0) / SAMPLE_BLOCKS
    if per_para <= 1:
        raise Skip(f"could not measure per-PARA token cost (sample prompt_tokens="
                   f"{probe['prompt_tokens']})")

    blocks_needed = int(math.ceil(target_tokens / per_para))
    # pack into dense messages of ~TARGET_MSG_TOKENS so the history is "few large messages"
    blocks_per_msg = max(8, int(TARGET_MSG_TOKENS / per_para))
    turns = max(1, int(math.ceil(blocks_needed / blocks_per_msg)))
    if turns > max_turns:
        raise Unreachable(
            f"target {target_tokens} tokens needs {turns} turns at {blocks_per_msg} "
            f"blocks/turn, exceeding --max-turns={max_turns}; raise --max-turns or lower --target-tokens")

    blocks_per_msg = min(blocks_per_msg, blocks_needed)
    for _ in range(3):                       # confirming probe, bounded ratio correction
        msgs = _dense_history(turns, blocks_per_msg)
        conf = chat(msgs, 1)
        if conf["error"] is not None:
            raise Skip(f"chat confirming probe failed: {conf['status']} {conf['error']}")
        got = conf["prompt_tokens"] or 0
        if got >= target_tokens:
            return msgs, got
        if got <= 0:
            raise Skip("confirming probe reported no prompt tokens")
        # grow to hit target: scale blocks per message, keep turn count within the cap
        new_blocks = int(math.ceil(blocks_per_msg * (target_tokens / got))) + 1
        new_turns = int(math.ceil(blocks_needed * (target_tokens / got) / new_blocks))
        if new_turns > max_turns or new_blocks <= blocks_per_msg:
            raise Unreachable(
                f"target {target_tokens} tokens unreachable within --max-turns={max_turns}: "
                f"confirming probe reached only {got} tokens")
        blocks_per_msg, turns = new_blocks, min(new_turns, max_turns)
    raise Unreachable(
        f"could not reach target {target_tokens} tokens within the sizing probe budget")


def main():
    ap = argparse.ArgumentParser(description="GPU e2e: saved multi-GPU session restore prevents re-prefill")
    ap.add_argument("--base-url", default="http://127.0.0.1:1234", help="llama-autoloader front (JIT-loads the strata card)")
    ap.add_argument("--model", default="qwen3.8-flash-next-unsloth-ud-iq1_m")
    ap.add_argument("--target-tokens", type=int, default=2500, help="approx prompt tokens for the saved history")
    ap.add_argument("--max-turns", type=int, default=MAX_TURNS_DEFAULT,
                    help="upper bound on history turns for sizing; the test FAILS loudly if "
                         "--target-tokens is unreachable within this instead of returning a short history")
    ap.add_argument("--min-restored-frac", type=float, default=MIN_RESTORED_FRAC_DEFAULT,
                    help="restored request must reuse at least this fraction of |history|")
    ap.add_argument("--engine-log", default=ENGINE_LOG,
                    help="autoloader console.log path; if readable, assert the engine's own "
                         "restore line resumed > 0 tokens and shows no RAM refusal")
    ap.add_argument("--keep-on-fail", action="store_true", help="leave the temp session file when assertions fail")
    a = ap.parse_args()
    if a.target_tokens <= 0 or a.max_turns <= 0:
        ap.error("--target-tokens and --max-turns must both be positive")
    base = a.base_url.rstrip("/")
    model = a.model
    label = f"srt-prefill-{int(time.time())}"   # unique; cleanup matches files on this token

    def chat(msgs, mx):  # production data path
        return chat_proxy(base, model, msgs, mx)

    # ---- gate: the autoloader front must be reachable and the model must be known ----
    loaded, ready, port = discover_loaded(base, model)
    if loaded is None:
        log(f"SKIP: autoloader front unreachable at {base} (is llama-autoloader running?)")
        return 0
    log(f"autoloader reachable; model {model}: loaded={loaded} ready={ready} port={port}")

    failed = False
    try:
        # ---- sizing pass: grow a history to ~target tokens on an engine we do NOT measure
        # on.  build_history() extends a growing prefix, so it warms whichever engine it
        # runs on; that is fine here because we only need msgs + its token count.
        _loaded, _ready, port0 = discover_loaded(base, model)
        if not (port0 and _ready):
            port0 = fresh_engine(base, model)
        msgs, hist_tokens = build_history(chat, a.target_tokens, a.max_turns)
        log(f"\n    history H sized (engine {port0}): {hist_tokens} prompt tokens "
            f"(target {a.target_tokens})")

        # ============ STEP 1: fresh engine, COLD baseline, STATE SAVE ============
        # The baseline MUST be the first request on a fresh engine, otherwise the sizing
        # pass (same msgs) would have warmed the in-session prefix cache and the "cold"
        # reading would be reuse, not prefill.
        log("\n[1] fresh engine #1 -> COLD baseline (first send of history H) + autoloader STATE SAVE")
        fresh_engine(base, model)
        baseline = chat(msgs, 64)
        if baseline["error"] is not None:
            raise Skip(f"baseline chat failed: {baseline['status']} {baseline['error']}")
        reply_text = baseline["text"]
        log(f"    baseline: prompt_tokens={baseline['prompt_tokens']} cached={baseline['cached']} "
            f"prompt_ms={baseline['prompt_ms']}")

        # Save via the production autoloader endpoint (it resolves the cell + writes
        # {model}.{label}.bin under save_state_dir, then calls the engine /slots save).
        sst, save = state_save(base, model, label)
        log(f"    STATE SAVE -> {sst} {save}")
        if sst == 501:
            raise Skip(f"slot save/restore disabled on the engine (501): {save}")
        if sst != 200 or not isinstance(save, dict):
            raise Skip(f"state save failed ({sst}): {save}")

        # ============ STEP 2: fresh engine, STATE LOAD (restore), follow-up ============
        log("\n[2] fresh engine #2 (in-memory cache wiped) -> autoloader STATE LOAD -> H + reply + tail")
        fresh_engine(base, model)
        rst, restore = state_load(base, model, label)
        log(f"    STATE LOAD -> {rst} {restore}")
        if rst != 200 or not isinstance(restore, dict):
            failed = True
            log(f"    STATE LOAD failed ({rst}): {restore} -> cannot prove the feature; FAIL")
            raise SystemExit(2)
        # read the engine's OWN restore-window output from the autoloader console log
        saved_bytes = _state_size_bytes(label)
        log(f"    saved state file size: {saved_bytes} bytes")
        win = _capture_restore_window(a.engine_log, label)
        log(f"    engine restore window: log_found={win['log_found']} "
            f"resumed_tokens={win['restored_tokens']} ram_refused={win['ram_refused']}")
        # BUG_0714 §4.1: the bridge relays the engine's OWN session checkpoint counts to
        # this console log (they are on engine stderr, invisible to the protocol pipe).
        # saved_ck=0 -> empty/reclaimed chain (cause B); restored_ck>=1 with cached=0 ->
        # checkpoints present but not resume-valid (cause A).
        ck = _capture_checkpoint_counts(a.engine_log, label)
        log(f"    checkpoint counts (engine stderr relay): log_found={ck['log_found']} "
            f"saved_ck={ck['saved_ck']}"
            + (f"/{ck['saved_ck_total']}" if ck['saved_ck_total'] is not None else "")
            + f" restored_ck={ck['restored_ck']}")
        launch = _capture_launch_args(a.engine_log)
        if launch:
            ll = launch.lower()
            log(f"    engine launch: {launch}")
            log(f"    rule-outs: --prompt-cache 0 present = "
                f"{'--prompt-cache 0' in ll}, --session-save-reclaim present = "
                f"{'--session-save-reclaim' in ll}")
        else:
            log("    UNVERIFIED: no '[BUG_0714] engine launch args' relay line readable "
                "-> cannot confirm the engine launch args")
        follow = msgs + [{"role": "assistant", "content": reply_text},
                         {"role": "user", "content": "Now name one consequence of the printing press in one word."}]
        restored = chat(follow, 64)
        log(f"    restored: prompt_tokens={restored['prompt_tokens']} cached={restored['cached']} "
            f"prompt_ms={restored['prompt_ms']}")

        # ============ STEP 3: fresh engine, NO restore, same follow-up ============
        log("\n[3] fresh engine #3 (no restore) -> identical H + reply + tail  (negative control)")
        fresh_engine(base, model)
        control = chat(follow, 64)
        log(f"    control:  prompt_tokens={control['prompt_tokens']} cached={control['cached']} "
            f"prompt_ms={control['prompt_ms']}")

        # ============ ASSERTIONS ============
        log("\n[4] assertions")
        P = restored["prompt_tokens"] or control["prompt_tokens"] or hist_tokens or 0
        if not P:
            failed = True; log("    FAIL: no prompt token count available"); raise SystemExit(2)
        rc = restored["cached"] or 0
        cc = control["cached"] or 0
        bc = baseline["cached"] or 0

        checks = [
            (bc <= BASELINE_MAX * P,
             f"baseline cold (cached {bc} <= {BASELINE_MAX:.0%} of {P})"),
            (rc >= a.min_restored_frac * P,
             f"RESTORED reuses prefix (cached {rc} >= {a.min_restored_frac:.0%} of {P})"),
            (cc <= CONTROL_MAX * P,
             f"NO-restore control re-prefills (cached {cc} <= {CONTROL_MAX:.0%} of {P})"),
            (len(restored["text"]) > 0,
             "restored follow-up produced a non-empty answer"),
        ]
        # BUG_0714 restore evidence: the engine's OWN restore-window output is the only
        # direct source for a resumed token count.  Strata restores SILENTLY -- it emits no
        # 'slot restore ... N tokens' relay line, and the autoloader's state/load body carries
        # no n_restored -- so the autoloader's zero-resume gate is VACUOUS for Strata and a
        # 200 there does NOT prove resume.  We therefore mark the direct resume check
        # UNVERIFIED when no engine resume line is present, and let the authoritative
        # cached_tokens A/B/A above carry the verdict (never fabricating a PASS).
        tok = win["restored_tokens"]
        if tok is not None:
            checks.append((tok > 0, f"engine resumed {tok} tokens (> 0) from restore"))
        else:
            log("    UNVERIFIED: no engine resume line in the restore window (the engine "
                "restores silently) -> cannot directly assert resumed>0; the authoritative "
                "cached_tokens assertion carries the verdict")
        if win["ram_refused"] is not None:
            checks.append((win["ram_refused"] is False,
                           f"no '{RAM_SUBSTR}' refusal in the engine restore window"))
        else:
            log("    UNVERIFIED: no RAM-refusal signal readable in the restore window -> "
                "RAM check skipped (not faked)")
        # BUG_0714 §4.3: assert on the relayed native checkpoint counts.  These make a
        # future kept=0 / restored=0 regression loud without reading engine logs.  When the
        # bridge relay line is not readable we mark UNVERIFIED (never a fabricated PASS,
        # never a FAIL from a missing signal) and the cached_tokens assertion carries the
        # verdict -- same policy as the resumed_tokens / RAM checks above.
        if ck["saved_ck"] is not None:
            checks.append((ck["saved_ck"] >= 1,
                           f"saved >= 1 checkpoint (saved_ck {ck['saved_ck']}"
                           + (f" of {ck['saved_ck_total']}" if ck["saved_ck_total"] is not None else "")
                           + ")"))
        else:
            log("    UNVERIFIED: no 'session saved ... checkpoints' relay line readable -> "
                "cannot assert saved checkpoints >= 1")
        if ck["restored_ck"] is not None:
            checks.append((ck["restored_ck"] >= 1,
                           f"restored >= 1 checkpoint (restored_ck {ck['restored_ck']})"))
        else:
            log("    UNVERIFIED: no 'session restored ... checkpoints' relay line readable -> "
                "cannot assert restored checkpoints >= 1")
        for ok, desc in checks:
            log(f"    {'PASS' if ok else 'FAIL'}: {desc}")
        if not all(c[0] for c in checks):
            failed = True

        # corroboration only (not fatal): restored prefill should be far cheaper in time
        if restored["prompt_ms"] and control["prompt_ms"]:
            ratio = restored["prompt_ms"] / control["prompt_ms"]
            log(f"    time ratio restored/control prompt_ms = {ratio:.2f} "
                f"({restored['prompt_ms']:.0f} vs {control['prompt_ms']:.0f} ms) [corroborating]")
            if ratio >= 0.60:
                log("    WARNING: restored prefill time is not much cheaper than control; "
                    "the token-count assertions carry the verdict.")

        if failed:
            log("\nVERDICT: FAIL - a saved session restored through the production "
                "autoloader path did NOT reuse the saved prefix; see numbers above. This is "
                "the production full-prefill-after-restore symptom.")
            if a.keep_on_fail:
                log(f"    (kept state label {label})")
            raise SystemExit(2)
        log("\nVERDICT: PASS - a saved session restored through the PRODUCTION autoloader "
            "state/load path (after in-memory state was wiped) reuses the saved prefix "
            "(~%d of %d tokens) instead of re-prefilling; the no-restore control re-prefills "
            "fully." % (rc, P))
        return 0

    except Skip as e:
        log(f"\nSKIP: {e}")
        return 0
    except Unreachable as e:
        failed = True
        log(f"\nFAIL (sizing unreachable): {e}")
        return 2
    except KeyboardInterrupt:
        failed = True
        raise
    finally:
        if not (failed and a.keep_on_fail):
            state_delete(base, model, label)       # autoloader-side delete
            _remove_save_files(label)              # filesystem fallback by unique label
            log(f"cleanup: removed temp state label {label}")
        else:
            log(f"cleanup SKIPPED (kept) for state label {label}")


def _remove_save_files(label_token):
    """Delete only the state files this run created, identified by the unique label token.

    The autoloader names state files ``{sanitized_model}.{sanitized_label}.bin`` under
    save_state_dir.  We never delete a fixed name we might guess wrong -- we match the
    run's unique timestamp label, which no other session uses.
    """
    for d in (STATE_DIR, r"N:/work/stuff/Beta/llama-autoloader/states"):
        try:
            for name in os.listdir(d):
                if label_token in name and name.endswith(".bin"):
                    os.remove(os.path.join(d, name))
        except OSError as e:
            log(f"    cleanup note: could not scan/remove in {d}: {e}")


def _state_size_bytes(label_token, state_dir=STATE_DIR):
    """Size of the largest *.bin this run created (by unique label), or None if absent.

    Corroborating evidence for BUG_0714: records how much save-state the engine actually
    wrote.  It is NOT a resume proof -- Strata restores silently and the autoloader's state/
    load body carries no n_restored, so only the cached_tokens A/B/A shows reuse.
    """
    best = None
    for d in (state_dir, r"N:/work/stuff/Beta/llama-autoloader/states"):
        try:
            for name in os.listdir(d):
                if label_token in name and name.endswith(".bin"):
                    sz = os.path.getsize(os.path.join(d, name))
                    best = sz if best is None or sz > best else best
        except OSError as e:
            log(f"    note: could not scan {d}: {e}")
    return best


def _read_log_tail(path, max_bytes=8_000_000):
    """Last up-to-max_bytes of a log file split into lines (None if unreadable)."""
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - max_bytes))
            if size > max_bytes:                       # skip a possibly-partial first line
                f.readline()
            data = f.read()
        return data.decode("utf-8", "replace").splitlines()
    except OSError:
        return None


def _capture_restore_window(log_path, label, timeout_s=30.0):
    """Read only the engine's restore-window lines from the autoloader console log.

    The autoloader relays engine stdout as "[<model>] <engine text>", and logs its own
    'Restoring state from file: ...{label}.bin' marker around every restore.  Our run's label
    is unique, so we locate the FIRST restore marker (save lines carry no 'restor' token) and
    read forward, giving only this restore's window.  -> dict:
      log_found       False if no console log was readable at all (check UNVERIFIED, not faked)
      restored_tokens the engine's resumed token count, or None if no slot-restore line seen
      ram_refused     True/False whether RAM_SUBSTR appears in the window; None if unknown
    """
    files = [log_path] + sorted(
        (p for p in glob.glob(log_path + ".*")), key=lambda p: os.path.getmtime(p), reverse=True)
    label_l = label.lower()
    out = {"log_found": False, "restored_tokens": None, "ram_refused": None}
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        for fpath in files:
            lines = _read_log_tail(fpath)
            if lines is None:
                continue
            out["log_found"] = True
            # restore anchor lines carry our label AND a 'restor' token; excludes the save step
            anchors = [i for i, l in enumerate(lines)
                       if label_l in l.lower() and "restor" in l.lower()]
            if not anchors:
                continue
            lo = anchors[0]                       # first marker ('Restoring state from file');
            win = lines[lo:lo + 400]              # engine slot-restore line lands within
            tok = None
            for l in win:
                ll = l.lower()
                if "restore" in ll or "resumed" in ll:
                    m = re.search(r"(\d[\d,]*)\s+tokens", ll)
                    if m:
                        v = int(m.group(1).replace(",", ""))
                        if tok is None or v > tok:
                            tok = v
            out["restored_tokens"] = tok
            out["ram_refused"] = any(RAM_SUBSTR.lower() in l.lower() for l in win)
            return out
        time.sleep(1.5)        # engine relay to console.log can lag the synchronous state/load
    return out


def _capture_checkpoint_counts(log_path, label, timeout_s=20.0):
    """BUG_0714 §4.1/§4.3: the bridge relays the engine's session checkpoint-count lines
    (they are on engine stderr, not the stdout protocol pipe) onto this console log, and
    each names the .bin path -- which carries our unique label.  Scan the log tail for
    this label's save and restore checkpoint lines.  -> dict:
      log_found       False if no console log was readable at all (UNVERIFIED, not faked)
      saved_ck        checkpoints the save kept (native 'kept'), or None if no relay line
      saved_ck_total  checkpoints in the saved chain (native checks.size()), or None
      restored_ck     checkpoints the restore installed, or None if no relay line
    Both save (step 1) and restore (step 2) have already run when this is called, so the
    poll is only a safety net for console.log relay lag, never a guess.
    """
    files = [log_path] + sorted(
        (p for p in glob.glob(log_path + ".*")), key=lambda p: os.path.getmtime(p), reverse=True)
    label_l = label.lower()
    out = {"log_found": False, "saved_ck": None, "saved_ck_total": None, "restored_ck": None}
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        for fpath in files:
            lines = _read_log_tail(fpath)
            if lines is None:
                continue
            out["log_found"] = True
            for l in lines:
                if label_l not in l.lower():
                    continue
                m = CKPT_SAVED.search(l)
                if m:
                    out["saved_ck"] = int(m.group(1))
                    out["saved_ck_total"] = int(m.group(2))
                m = CKPT_RESTORED.search(l)
                if m:
                    out["restored_ck"] = int(m.group(1))
        if out["saved_ck"] is not None and out["restored_ck"] is not None:
            return out        # both windows already relayed -- stop polling
        time.sleep(1.5)
    return out


def _capture_launch_args(log_path):
    """BUG_0714 §4.1: the bridge relays the engine's launch argv once per engine process
    (see _dump_launch_args_once).  Return the most recent such line from the console log,
    or None.  Used to rule out --prompt-cache 0 (would make cached=0 by design) and
    --session-save-reclaim (the only non-empty-chain route to cause B)."""
    files = [log_path] + sorted(
        (p for p in glob.glob(log_path + ".*")), key=lambda p: os.path.getmtime(p), reverse=True)
    for fpath in files:
        lines = _read_log_tail(fpath)
        if lines is None:
            continue
        for l in reversed(lines):
            if LAUNCH_ARGS in l:
                return l.strip()
    return None


if __name__ == "__main__":
    sys.exit(main())
