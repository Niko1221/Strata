#!/usr/bin/env python3
"""req_timeline.py - joins the two halves of STRATA_REQ_TIMELINE=1 into one table, one row per request.

    python tools/pancake/req_timeline.py SERVER_LOG [ENGINE_LOG] [--replay replay.jsonl] [--json] [--only-reusing]

The server prints `[strata] timeline: server req=N ids=... | ...` (terminal/serve/req_timeline.py) and the engine prints
`strata timeline: engine req=N prompt=... | ...` (engine/include/strata/program/req_timeline.hpp), both with `wall_ms` stamps (the clock of one
machine).  A server line and an engine line belong together when their token counts are equal (server ids = engine prompt) and the server's
`gen_written` wall time is the nearest one before the engine's `arrive` (the same GEN line).  With one log file for both (`2>&1`), pass it once.
--replay adds the client's view from replay_turns.py's replay.jsonl (ttft_s, prompt_ms) in order of the requests.

Per request the table says, in milliseconds and in the order the request passes them:
  prepare   (server)  recv_to_prepare, render, encode            - JSON parse + validation, chat template, the incremental tokenizer
  to_engine (server)  encoded_to_gen, gen_join, gen_write        - the FIFO turn, the id join, the pipe write
  pipe      (both)    engine arrive - server gen_written         - the pipe and the engine's reader thread
  engine    (engine)  line pick-up, parse, adapt drain, park, restore, set-up, first chunk, prompt pass, prompt-tail round, first window
  stream    (server)  t1_read_to_socket                          - the first token line to the socket
  decode    (engine)  first_t_to_dec_end, dec_end_to_done
  end       (server)  done_to_last_write, last_write_to_end
What is MEASURED is each number a log line carries; what is DERIVED is marked: `ttft_engine` (engine r0 to first token), `ttft_server` (server recv
to the first token on the socket) and `outside_engine` (ttft_server minus the engine's line-to-first-token) are differences of measured stamps.
"""
from __future__ import annotations

import argparse
import json
import re
import sys

KV = re.compile(r"([A-Za-z_0-9]+)=(-?\d+(?:\.\d+)?)")


def parse_line(line: str) -> dict:
    d = {k: float(v) for k, v in KV.findall(line)}
    m = re.search(r"walk=([a-z]+)", line)
    if m:
        d["walk"] = m.group(1)
    return d


def read(paths):
    server, engine = [], []
    for path in paths:
        for raw in open(path, errors="replace"):
            if "timeline: server req=" in raw:
                server.append(parse_line(raw))
            elif "timeline: engine req=" in raw:
                engine.append(parse_line(raw))
    return server, engine


def join(server, engine):
    """-> [(server dict, engine dict | None)] in server order."""
    used, out = set(), []
    for s in server:
        best, best_d = None, None
        for i, e in enumerate(engine):
            if i in used or int(e.get("prompt", -1)) != int(s.get("ids", -2)):
                continue
            d = e.get("arrive", -1) - s.get("gen_written", -1)       # wall ms of the engine's stdin thread minus the server's pipe write
            if -50.0 <= d <= 5000.0 and (best_d is None or d < best_d):
                best, best_d = i, d
        if best is not None:
            used.add(best)
        out.append((s, engine[best] if best is not None else None))
    return out


def row(s: dict, e: dict | None, client: dict | None = None) -> dict:
    r = {"req": int(s.get("req", -1)), "ids": int(s.get("ids", -1))}
    for k in ("recv_to_prepare", "render", "encode", "encoded_to_gen", "gen_join", "gen_write", "t1_read_to_socket", "done_to_last_write",
              "last_write_to_end", "recv_to_t1_socket", "recv_to_end"):
        r[k] = s.get(k)
    if e is not None:
        r["reused"], r["read"] = int(e.get("reused", -1)), int(e.get("read", -1))
        r["walk"], r["floor"], r["short_read"] = e.get("walk"), e.get("floor"), e.get("short_read")
        r["pipe"] = round(e["arrive"] - s["gen_written"], 1) if "arrive" in e and "gen_written" in s else None
        for k in ("idle_wait", "arrive_to_line", "line_to_r0", "r0_to_prompt0", "adapt_drain", "park", "restore", "prompt0_to_pp1",
                  "prompt0_to_pdone", "prompt_tail", "pdone_to_first_t", "first_t_to_dec_end", "r0_to_resume", "df2_rebuild",
                  "resume_to_prompt0", "pdone_to_win0", "win0_to_first_t", "dec_end_to_done", "r0_to_first_t", "line_to_done"):
            r["e_" + k] = e.get(k)
        if r.get("recv_to_t1_socket", -1) >= 0 and e.get("line_to_done") is not None and e.get("r0_to_first_t", -1) >= 0:
            r["outside_engine"] = round(r["recv_to_t1_socket"] - (e["line_to_r0"] + e["r0_to_first_t"]), 1)   # DERIVED
    if client:
        r["client_ttft_ms"] = round(1000.0 * client["ttft_s"], 1) if client.get("ttft_s") is not None else None
        r["client_prompt_ms"] = client.get("prompt_ms")
    return r


def fmt(v):
    return "   -" if v is None or v < 0 else f"{v:7.1f}"


COLUMNS = [
    ("req", "req", 4), ("ids", "ids", 6), ("reused", "reused", 6), ("read", "read", 6), ("walk", "walk", 8), ("recv_to_prepare", "parse", 6), ("render", "render", 6), ("encode", "encode", 6),
    ("encoded_to_gen", "->gen", 6), ("gen_join", "join", 5), ("gen_write", "write", 5), ("pipe", "pipe", 5), ("e_arrive_to_line", "pickup", 6),
    ("e_line_to_r0", "parse", 5), ("e_adapt_drain", "adapt", 5), ("e_park", "park", 6), ("e_restore", "restr", 6),
    ("e_r0_to_resume", "r0>rsm", 6), ("e_df2_rebuild", "df2", 5), ("e_resume_to_prompt0", "rsm>p0", 6), ("e_prompt0_to_pp1", "p0>pp1", 7), ("e_prompt0_to_pdone", "prompt", 7), ("e_prompt_tail", "ptail", 6),
    ("e_pdone_to_win0", "p>win0", 6), ("e_win0_to_first_t", "1stwin", 7), ("t1_read_to_socket", "t1>sock", 7), ("e_first_t_to_dec_end", "decode", 7),
    ("e_dec_end_to_done", "end>dn", 6), ("done_to_last_write", "dn>wr", 6), ("recv_to_t1_socket", "ttft_srv", 8), ("outside_engine", "outside", 7),
    ("client_ttft_ms", "ttft_cli", 8),
]


def table(rows) -> str:
    out = [" ".join(f"{h:>{w}}" for _, h, w in COLUMNS)]
    for r in rows:
        cells = []
        for key, _, w in COLUMNS:
            v = r.get(key)
            cells.append(f"{(v or chr(45)):>{w}}" if key == "walk" else f"{int(v):>{w}d}" if key in ("req", "ids", "reused", "read") and v is not None else f"{fmt(v):>{w}}"[-w:].rjust(w))
        out.append(" ".join(cells))
    return "\n".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logs", nargs="+", help="the server log, and the engine log if it is another file")
    ap.add_argument("--replay", help="replay.jsonl of tools/pancake/replay_turns.py (the client's ttft_s, in request order)")
    ap.add_argument("--json", action="store_true", help="one JSON object per request instead of the table")
    ap.add_argument("--only-reusing", action="store_true", help="only requests that reused part of the prompt")
    a = ap.parse_args(argv)
    server, engine = read(a.logs)
    pairs = join(server, engine)
    client = []
    if a.replay:
        client = [json.loads(x) for x in open(a.replay) if x.strip().startswith("{")]
    rows = [row(s, e, client[i] if i < len(client) else None) for i, (s, e) in enumerate(pairs)]
    if a.only_reusing:
        rows = [r for r in rows if (r.get("reused") or 0) > 0]
    if a.json:
        for r in rows:
            print(json.dumps(r))
    else:
        print(f"{len(server)} server lines, {len(engine)} engine lines, {sum(1 for _, e in pairs if e is not None)} joined (milliseconds; - = not reached)")
        print(table(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
