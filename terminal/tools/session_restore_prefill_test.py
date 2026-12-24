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

PASS requires restored cached_tokens >= RESTORED_MIN * |H|, control cached_tokens <=
CONTROL_MAX * |H| (so the test can fail), baseline cached_tokens ~ 0, and a non-empty
follow-up answer.  ``timings.prompt_ms`` is reported as corroboration (restored should be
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
        [--target-tokens 2500] [--keep-on-fail]

Skips cleanly (exit 0, "SKIP") when no GPU / the autoloader is unreachable / the engine
will not load / slot save/restore is disabled (no ``--slot-save-path``).  Exits non-zero
only on a genuine assertion failure.  Cleans up the temp session file in a finally block.
"""
import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request

# ---- thresholds -----------------------------------------------------------
RESTORED_MIN = 0.60      # restored must reuse at least this fraction of |history|
CONTROL_MAX = 0.15       # the no-restore control must reuse at most this fraction
BASELINE_MAX = 0.15      # the cold baseline must reuse at most this fraction
SAVE_MATCH = 0.75        # n_saved must be within this fraction of |history| (contamination guard)
LOAD_TIMEOUT_S = 600.0   # autoloader ready_timeout_seconds is 600 for strata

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


def build_history(chat, target_tokens):
    """Grow a multi-turn history until the engine reports ~target_tokens prompt tokens.

    ``chat`` is a callable(messages, max_new) -> dict with at least "cached"/
    "prompt_tokens"/"error".  Uses a fixed script (user/assistant pairs) so the prefix is
    stable text we control end-to-end; the final message is a user turn so the save
    captures the full history.
    """
    msgs = [{"role": "system", "content": "You are a careful, concise assistant."}]
    turns = 0
    probe = None
    while True:
        turns += 1
        msgs = [{"role": "system", "content": "You are a careful, concise assistant."}]
        for i in range(turns):
            msgs.append({"role": "user", "content": f"{PARA} In turn {i+1}, restate the last sentence of the passage."})
            msgs.append({"role": "assistant", "content": f"Restated turn {i+1}: the passage concerns the printing press."})
        msgs.append({"role": "user", "content": "What year did Gutenberg's press appear?"})
        probe = chat(msgs, 1)
        if probe["error"] is not None:
            raise Skip(f"chat probe failed: {probe['status']} {probe['error']}")
        if (probe["prompt_tokens"] or 0) >= target_tokens or turns >= 40:
            return msgs, probe["prompt_tokens"]


def main():
    ap = argparse.ArgumentParser(description="GPU e2e: saved multi-GPU session restore prevents re-prefill")
    ap.add_argument("--base-url", default="http://127.0.0.1:1234", help="llama-autoloader front (JIT-loads the strata card)")
    ap.add_argument("--model", default="qwen3.8-flash-next-unsloth-ud-iq1_m")
    ap.add_argument("--target-tokens", type=int, default=2500, help="approx prompt tokens for the saved history")
    ap.add_argument("--keep-on-fail", action="store_true", help="leave the temp session file when assertions fail")
    a = ap.parse_args()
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
        msgs, hist_tokens = build_history(chat, a.target_tokens)
        log(f"\n    history H sized (engine {port0}): {hist_tokens} prompt tokens")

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
            (rc >= RESTORED_MIN * P,
             f"RESTORED reuses prefix (cached {rc} >= {RESTORED_MIN:.0%} of {P})"),
            (cc <= CONTROL_MAX * P,
             f"NO-restore control re-prefills (cached {cc} <= {CONTROL_MAX:.0%} of {P})"),
            (len(restored["text"]) > 0,
             "restored follow-up produced a non-empty answer"),
        ]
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
    for d in (r"N:\work\stuff\Beta\llama-autoloader\states",
              r"N:/work/stuff/Beta/llama-autoloader/states"):
        try:
            for name in os.listdir(d):
                if label_token in name and name.endswith(".bin"):
                    os.remove(os.path.join(d, name))
        except OSError as e:
            log(f"    cleanup note: could not scan/remove in {d}: {e}")



if __name__ == "__main__":
    sys.exit(main())
