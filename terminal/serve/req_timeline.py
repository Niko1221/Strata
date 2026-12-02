"""serve/req_timeline.py - STRATA_REQ_TIMELINE=1 (default off, log only): one `[strata] timeline:` line per chat request with the Python
server's stage boundaries, from the moment the POST is being handled to the moment the answer's last byte is written.  The engine prints its own
half (`strata timeline: engine req=...`, STRATA_REQ_TIMELINE too); tools/pancake/req_timeline.py joins the two logs into one table.

Nothing is computed or reordered: a stamp is one clock read at a boundary that already exists.  A request runs on one thread (the HTTP handler's;
the engine's stdout reader only fills a queue), so the stamps live in a thread-local.  With the switch off every function returns at the first
test and no byte of any response or log changes.

Stages (each name is stamped once per request, the first time):
  recv        the POST handler starts (headers read, the body is next)
  prepare0    Service.prepare starts (the JSON is parsed and validated by now)
  rendered    the chat template is rendered (encode_prompt)
  encoded     the prompt's ids are known (the incremental encoder's tail encode included)
  fifo        the engine's single turn is held
  gen0        Engine.generate starts
  gen_built   the GEN line is built (the ids joined)
  gen_written the GEN line is in the engine's pipe
  e_first     the first line the engine sent for this request
  e_resume    RESUME (the reused tokens are reported)
  e_pp1       the first PP line (the first prompt chunk is done)
  e_reused    REUSED (the prompt pass is over)
  e_t1        the first token line
  e_done      DONE
  w_first     the first byte of the streamed answer (the role / keep-alive event)
  w_t1        the first write after the first token line was read (the first token reaches the socket)
  w_last      the last write
  end         the handler returns
"""
from __future__ import annotations

import os
import threading
import time

ENABLED = os.environ.get("STRATA_REQ_TIMELINE") == "1"

_local = threading.local()
_seq_lock = threading.Lock()
_seq = 0


class Timeline:
    __slots__ = ("seq", "marks", "ids", "path", "writes", "write_s", "t1_seen")

    def __init__(self, seq: int, path: str = ""):
        self.seq, self.marks, self.ids, self.path = seq, {}, None, path
        self.writes, self.write_s, self.t1_seen = 0, 0.0, False


def _now() -> tuple[float, float]:
    return time.monotonic() * 1000.0, time.time() * 1000.0


def begin(path: str = "") -> None:
    """The POST handler starts: a new timeline for this thread (the one before it, if it was never emitted, is dropped)."""
    if not ENABLED:
        return
    global _seq
    with _seq_lock:
        _seq += 1
        n = _seq
    tl = Timeline(n, path)
    tl.marks["recv"] = _now()
    _local.tl = tl


def current() -> "Timeline | None":
    return getattr(_local, "tl", None) if ENABLED else None


def mark(name: str) -> None:
    """Stamp `name` on this thread's timeline, the first time only."""
    if not ENABLED:
        return
    tl = getattr(_local, "tl", None)
    if tl is not None and name not in tl.marks:
        tl.marks[name] = _now()


def set_ids(n: int) -> None:
    if not ENABLED:
        return
    tl = getattr(_local, "tl", None)
    if tl is not None:
        tl.ids = n


def engine_line(line: str) -> None:
    """Called for every line the engine sends while this request's generate() reads: stamps the first line, RESUME, the first PP, REUSED, the
    first token and DONE."""
    if not ENABLED:
        return
    tl = getattr(_local, "tl", None)
    if tl is None:
        return
    m = tl.marks
    if "e_first" not in m:
        m["e_first"] = _now()
    if line.startswith("T "):
        if "e_t1" not in m:
            m["e_t1"] = _now()
            tl.t1_seen = True
    elif line.startswith("PP "):
        if "e_pp1" not in m:
            m["e_pp1"] = _now()
    elif line.startswith("RESUME "):
        if "e_resume" not in m:
            m["e_resume"] = _now()
    elif line.startswith("REUSED"):
        if "e_reused" not in m:
            m["e_reused"] = _now()
    elif line.startswith("DONE"):
        if "e_done" not in m:
            m["e_done"] = _now()


class TimedWriter:
    """A write-through proxy for the handler's wfile that stamps the writes of a streamed answer (and how long the socket calls took)."""

    def __init__(self, inner, tl: Timeline):
        self._inner, self._tl = inner, tl

    def write(self, data):
        tl = self._tl
        t0 = time.monotonic()
        try:
            return self._inner.write(data)
        finally:
            t1 = time.monotonic()
            now = (t1 * 1000.0, time.time() * 1000.0)
            tl.writes += 1
            tl.write_s += t1 - t0
            if "w_first" not in tl.marks:
                tl.marks["w_first"] = now
            if tl.t1_seen and "w_t1" not in tl.marks:
                tl.marks["w_t1"] = now
            tl.marks["w_last"] = now

    def flush(self):
        return self._inner.flush()

    def __getattr__(self, name):
        return getattr(self._inner, name)


def wrap_writer(wfile):
    """The wfile of a streamed answer, timed when the switch is on and a timeline is open on this thread; else the same object."""
    tl = current()
    return TimedWriter(wfile, tl) if tl is not None else wfile


def _gap(m: dict, a: str, b: str) -> float:
    if a in m and b in m and m[b][0] >= m[a][0]:
        return m[b][0] - m[a][0]
    return -1.0


def format_line(tl: Timeline) -> str:
    """The one line.  A gap is -1.0 when one of its boundaries was not reached (an error path, a non-streamed answer, a cancelled request)."""
    m = tl.marks
    g = lambda a, b: _gap(m, a, b)   # noqa: E731
    wall = lambda k: round(m[k][1]) if k in m else -1   # noqa: E731
    return (f"[strata] timeline: server req={tl.seq} ids={tl.ids if tl.ids is not None else -1} path={tl.path or '-'}"
            f" | recv_to_prepare={g('recv', 'prepare0'):.1f} render={g('prepare0', 'rendered'):.1f} encode={g('rendered', 'encoded'):.1f}"
            f" encoded_to_gen={g('encoded', 'gen0'):.1f} (fifo={g('encoded', 'fifo'):.1f})"
            f" | gen_join={g('gen0', 'gen_built'):.1f} gen_write={g('gen_built', 'gen_written'):.1f}"
            f" | write_to_first_engine_line={g('gen_written', 'e_first'):.1f} to_resume={g('gen_written', 'e_resume'):.1f}"
            f" to_pp1={g('gen_written', 'e_pp1'):.1f} to_reused={g('gen_written', 'e_reused'):.1f} to_t1={g('gen_written', 'e_t1'):.1f}"
            f" | t1_read_to_socket={g('e_t1', 'w_t1'):.1f} t1_to_done={g('e_t1', 'e_done'):.1f} done_to_last_write={g('e_done', 'w_last'):.1f}"
            f" last_write_to_end={g('w_last', 'end'):.1f}"
            f" | recv_to_t1_socket={g('recv', 'w_t1'):.1f} recv_to_end={g('recv', 'end'):.1f}"
            f" | writes={tl.writes} write_ms={tl.write_s * 1000.0:.1f}"
            f" | wall_ms recv={wall('recv')} gen_written={wall('gen_written')} e_t1={wall('e_t1')} w_t1={wall('w_t1')} end={wall('end')}")


def emit(print_fn=print) -> "str | None":
    """The handler returns: stamp `end`, print the line when the request reached the engine (a request that never sent a GEN line - a refusal,
    a GET - prints nothing), and close this thread's timeline."""
    if not ENABLED:
        return None
    tl = getattr(_local, "tl", None)
    if tl is None:
        return None
    _local.tl = None
    if "gen_written" not in tl.marks:
        return None
    tl.marks["end"] = _now()
    line = format_line(tl)
    print_fn(line, flush=True)
    return line
