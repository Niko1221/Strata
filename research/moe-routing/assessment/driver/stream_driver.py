"""One fresh child, an unmeasured warm-up and a single greedy Qwen4 GEN.

decode_steps is emitted tokens including EOS, an apparent step count.
The native DONE protocol does not report hardware iteration counts.
"""
from contextlib import contextmanager, suppress
from decimal import Decimal, DecimalException
from math import isfinite
import os
import subprocess
from threading import Event, Timer
from time import perf_counter_ns

EOS = (248044, 248046)


class _Fault(Exception):
    pass


class _Deadline(Exception):
    pass


@contextmanager
def _deadline(child, stage, seconds):
    # Enforce one absolute budget for both the pipe write and the entire reply.
    # A line of progress never replenishes the budget.
    expired = Event()

    def interrupt():
        expired.set()
        with suppress(OSError):
            child.kill()

    timer = Timer(seconds, interrupt)
    timer.daemon = True
    timer.start()
    start = perf_counter_ns()
    try:
        yield
    finally:
        elapsed = perf_counter_ns() - start
        timer.cancel()
        timer.join()
        if expired.is_set() or elapsed > seconds * 1e9:
            raise _Deadline(stage + "_timeout") from None


def _send(child, data):
    pending = memoryview(data)
    while pending:
        written = child.stdin.write(pending)
        if not written:
            raise _Fault("broken_pipe")
        pending = pending[written:]
    child.stdin.flush()


def _line(child):
    line = child.stdout.readline(65537)
    if not line.endswith(b"\n") or not line.strip():
        raise _Fault("incomplete_line")
    fields = line.split()
    if fields[0] == b"ERR":
        raise _Fault("engine_error")
    return fields


def _ready(child):
    while True:
        tag = _line(child)[0]
        if tag == b"READY":
            return
        if tag in (b"T", b"DONE"):
            raise _Fault("unexpected_before_ready")


def _request(child, ids, limit, timeout_ns, stage):
    data = ("GEN " + str(limit) + " " + ",".join(map(str, ids)) + "\n").encode("ascii")
    produced = []
    with _deadline(child, stage, timeout_ns / 1e9):
        start = perf_counter_ns()
        _send(child, data)
        while True:
            f = _line(child)
            if f[0] == b"T":
                if len(f) != 2 or not f[1].isdigit() or len(produced) >= limit:
                    raise _Fault("invalid_token")
                if produced and produced[-1] in EOS:
                    raise _Fault("token_after_eos")
                produced.append(int(f[1]))
            elif f[0] == b"DONE":
                wall_ns = perf_counter_ns() - start
                break
            elif f[0] in (b"RESUME", b"REUSED"):
                # Native GEN reports reuse before prefill and at its end.
                if f[1:] != [b"0"]:
                    raise _Fault("resume")
            elif f[0] != b"PP":
                raise _Fault("unexpected_response")
    if len(f) < 9:
        raise _Fault("short_done")
    generated, prompt_tokens = map(int, f[1:3])
    prompt_ms, decode_ms = [Decimal(x.decode("ascii")) for x in f[3:5]]
    finish = f[5].decode("ascii")
    accepted, offered, resume = map(int, f[6:9])
    if accepted != 0 or offered != 0:
        raise _Fault("draft")
    if resume != 0:
        raise _Fault("resume")
    if generated != len(produced) or not produced or prompt_tokens != len(ids):
        raise _Fault("count_mismatch")
    if finish not in ("length", "stop"):
        raise _Fault("abnormal_finish")
    if (finish == "stop") != (produced[-1] in EOS):
        raise _Fault("stop_mismatch")
    if not (prompt_ms.is_finite() and decode_ms.is_finite()
            and 0 <= prompt_ms * 1_000_000 <= timeout_ns
            and 0 <= decode_ms * 1_000_000 <= timeout_ns):
        raise _Fault("invalid_time")
    ticks = decode_ms * 1_000_000
    if ticks != int(ticks) or (stage == "gen" and not 0 < ticks <= wall_ns <= timeout_ns):
        raise _Fault("invalid_decode_time")
    return dict(prompt_tokens=prompt_tokens, prompt_ms=float(prompt_ms), decode_ms=float(decode_ms),
                finish=finish, draft_accepted=accepted, draft_offered=offered, resume=resume,
                decode_ns=int(ticks), wall_ns=wall_ns, generated_tokens=generated,
                decode_steps=len(produced), produced_toks=produced, step_basis="emitted_tokens_including_eos")


def _validate(ids):
    if not isinstance(ids, list) or not ids or any(type(t) is not int or not 0 <= t < 2**31 for t in ids):
        raise ValueError("expected a non-empty list of token IDs")


def run_trial(trial, *, plan_sha256, engine_sha256, gguf_sha256, exe, args, env,
              token_ids, warmup_ids, decode, max_new, timeout_ns,
              ready_timeout_s=120, warmup_tokens=2, cwd=None, quit_timeout_s=5):
    """Pass a path for exe. A sequence is allowed for the local Python fixture.

    The caller verifies the binary and GGUFs. All child failures yield one
    retained row. Invalid configuration is rejected before launch.
    """
    ids = token_ids.get(trial["task"])
    _validate(ids)
    _validate(warmup_ids)
    if not callable(decode) or not all(type(x) is int and x > 0 for x in (max_new, warmup_tokens, timeout_ns)):
        raise ValueError("invalid limits or decoder")
    if not all(type(x) in (int, float) and isfinite(x) and 0 < x < 1e7
               for x in (ready_timeout_s, timeout_ns / 1e9, quit_timeout_s)):
        raise ValueError("invalid deadline")
    forbidden = {"--serve", "--temperature", "--temp", "--seed", "--batch"}
    if not isinstance(args, (tuple, list)) or any(not isinstance(a, str) or a.split("=")[0] in forbidden for a in args):
        raise ValueError("use common single-request greedy arguments, without --serve")
    command = list(exe) if isinstance(exe, (list, tuple)) else [exe]
    row = dict(trial, plan_sha256=plan_sha256, engine_sha256=engine_sha256, gguf_sha256=gguf_sha256)
    stage = "launch"
    try:
        child = subprocess.Popen([*command, "--serve", *args], cwd=cwd, env={**os.environ, **env},
                                 stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                 bufsize=0, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        try:
            stage = "ready"
            with _deadline(child, stage, ready_timeout_s):
                _ready(child)
            stage = "warmup"
            _request(child, warmup_ids, warmup_tokens, timeout_ns, stage)
            stage = "gen"
            row.update(_request(child, ids, max_new, timeout_ns, stage))
            stage = "quit"
            with _deadline(child, stage, quit_timeout_s):
                _send(child, b"QUIT\n")
                for line in child.stdout:
                    if line.split()[:1] in ([b"T"], [b"DONE"], [b"ERR"]):
                        raise _Fault("trailing_response")
                if child.wait() != 0:
                    raise _Fault("nonzero_exit")
        finally:
            if child.poll() is None:
                child.kill()
            for pipe in (child.stdin, child.stdout):
                with suppress(OSError):
                    pipe.close()
            child.wait(timeout=quit_timeout_s)
    except _Deadline as e:
        return dict(row, status="timeout", reason=str(e))
    except _Fault as e:
        return dict(row, status="error", reason=stage + "_" + str(e))
    except (OSError, ValueError, OverflowError, DecimalException, subprocess.SubprocessError):
        return dict(row, status="error", reason=stage + "_failed")
    visible = [t for t in row["produced_toks"] if t not in EOS]
    try:
        output = decode(visible)
        if not isinstance(output, str):
            raise TypeError
    except Exception:
        return dict(row, status="error", reason="decode_error")
    result = dict(row, visible_tokens=len(visible), output=output)
    if row["finish"] == "length":
        return dict(result, status="truncated", reason="length")
    return dict(result, status="ok")
