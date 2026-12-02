"""Unit tests for req_timeline.py (the join of the server's and the engine's STRATA_REQ_TIMELINE lines).  The server line comes from the
server's own formatter; the engine line is written the way engine/include/strata/program/req_timeline.hpp formats it (its ctest checks that text).
Run: python -m pytest tools/pancake/test_req_timeline.py"""
import contextlib
import io
import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "terminal"))
import req_timeline as T  # noqa: E402
from serve import req_timeline as srv  # noqa: E402


def server_line(seq, ids, gen_written_wall):
    tl = srv.Timeline(seq, "/v1/chat/completions")
    tl.ids = ids
    base = 1_000_000.0
    for name, off in (("recv", 0), ("prepare0", 4), ("rendered", 9), ("encoded", 30), ("fifo", 31), ("gen0", 32), ("gen_built", 36), ("gen_written", 37),
                      ("e_first", 40), ("e_resume", 41), ("e_pp1", 900), ("e_reused", 2000), ("e_t1", 2040), ("w_t1", 2044), ("e_done", 2400), ("w_last", 2402),
                      ("end", 2403)):
        tl.marks[name] = (base + off, gen_written_wall - 37 + off)
    tl.writes = 12
    return srv.format_line(tl)


def engine_line(seq, prompt, reused, arrive_wall):
    return (f"strata timeline: engine req={seq} prompt={prompt} reused={reused} read={prompt - reused} generated=32 | prev_done_to_idle=8.0 idle_wait=300.0 "
            f"arrive_to_line=1.0 line_to_r0=2.0 | r0_to_prompt0=75.0 (adapt_drain=4.0 park=42.0 x1 restore=36.0) | prompt0_to_pp1=860.0 "
            f"prompt0_to_pdone=1900.0 (prompt_tail=0.0) | pdone_to_first_t=40.0 first_t_to_dec_end=360.0 dec_end_to_done=2.0 | "
            f"r0_to_first_t=2015.0 line_to_done=2379.0 | wall_ms arrive={arrive_wall:.0f} first_t={arrive_wall + 2000:.0f} done={arrive_wall + 2380:.0f}")


def test_parse_line():
    d = T.parse_line(server_line(3, 10345, 5_000_000.0))
    assert d["req"] == 3 and d["ids"] == 10345 and d["render"] == 5.0 and d["encode"] == 21.0 and d["gen_join"] == 4.0
    assert d["recv_to_t1_socket"] == 2044.0 and d["writes"] == 12
    e = T.parse_line(engine_line(3, 10345, 8820, 5_000_003.0))
    assert e["prompt"] == 10345 and e["park"] == 42.0 and e["restore"] == 36.0 and e["arrive"] == 5_000_003.0


def test_join_by_ids_and_wall_time_and_row():
    with tempfile.TemporaryDirectory() as tmp:
        log = Path(tmp) / "both.log"
        log.write_text("\n".join([
            server_line(1, 9000, 5_000_000.0), engine_line(1, 9000, 0, 5_000_002.0),
            server_line(2, 2500, 5_010_000.0), engine_line(2, 2500, 0, 5_010_001.0),
            server_line(3, 10345, 5_020_000.0), engine_line(3, 10345, 8820, 5_020_003.0),
            "[strata] done: 32 tokens"]) + "\n", encoding="utf-8")
        server, engine = T.read([str(log)])
        assert len(server) == 3 and len(engine) == 3
        pairs = T.join(server, engine)
        assert all(e is not None for _, e in pairs)
        assert [int(e["req"]) for _, e in pairs] == [1, 2, 3]
        r = T.row(*pairs[2])
        assert r["reused"] == 8820 and r["pipe"] == 3.0 and r["e_park"] == 42.0 and r["e_restore"] == 36.0
        assert r["outside_engine"] == 2044.0 - (2.0 + 2015.0)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            assert T.main([str(log), "--only-reusing"]) == 0
        out = buf.getvalue()
        assert "3 joined" in out and "10345" in out and "9000" not in out.split("\n", 2)[2]


def test_unmatched_engine_and_client_columns():
    with tempfile.TemporaryDirectory() as tmp:
        log = Path(tmp) / "s.log"
        log.write_text(server_line(1, 777, 5_000_000.0) + "\n", encoding="utf-8")
        rep = Path(tmp) / "replay.jsonl"
        rep.write_text(json.dumps({"ttft_s": 2.054, "prompt_ms": 2026.5}) + "\n", encoding="utf-8")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            T.main([str(log), "--replay", str(rep), "--json"])
        r = json.loads(buf.getvalue().strip())
        assert r["ids"] == 777 and "reused" not in r and r["client_ttft_ms"] == 2054.0


if __name__ == "__main__":
    import pytest
    sys.exit(pytest.main([__file__, "-q"]))
