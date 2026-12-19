"""Orchestrator: python -m bench.run --run-dir results/<id> [--phases P03,P05] [--skip P15] [--resume]

Stops production llama-swap (password-less sudo rule from the prep step), runs the phases in order, records
everything, and ALWAYS restores production at the end (also on Ctrl+C / SIGTERM / a crash in a phase).
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time

from . import common, engine as em, report
from .ctx import Ctx
from .phases_core import (p00_inventory, p01_starts, p02_official, p03_context_sweep, p04_output_length, p05_needles,
                          p06_thinking, p07_functional, p08_agent_session, p11_determinism)
from .phases_ext import (p09_config_matrix, p10_concurrency, p12_edge, p13_llama_swap, p14_soak, p15_llamacpp,
                         p16_diagnostics)
from .telemetry import Sampler

# (id, title, function, estimated minutes on the real machine)
PHASES = [
    ("P00", "inventory and provenance", p00_inventory, 5),
    ("P01", "cold and warm starts", p01_starts, 12),
    ("P02", "official Strata benchmark protocol (hipBLASLt table off/on)", p02_official, 35),
    ("P03", "context-length sweep 512..258K, 3 reps + follow-up cache reuse", p03_context_sweep, 45),
    ("P05", "needle retrieval 8K..250K x 5 positions + 4-needle", p05_needles, 40),
    ("P04", "output-length sweep at 0.3K / 32K / 128K context", p04_output_length, 25),
    ("P06", "thinking on/off, 20 known-answer items, sampling", p06_thinking, 30),
    ("P07", "functional: tools, JSON, vision, endpoints, Anthropic API, host header", p07_functional, 25),
    ("P08", "agent-session simulation (cache reuse, side requests, parallel 1 vs 2)", p08_agent_session, 60),
    ("P11", "determinism across reps and restarts", p11_determinism, 15),
    ("P10", "concurrency: parallel 1/2/4 x 1..16 clients, reader + writers", p10_concurrency, 40),
    ("P09", "configuration matrix (~30 engine variants x mini suite)", p09_config_matrix, 150),
    ("P12", "edge and failure scenarios", p12_edge, 75),
    ("P13", "llama-swap integration (swaps, TTL, key, backend death)", p13_llama_swap, 30),
    ("P14", "thermal soak 40 min", p14_soak, 45),
    ("P15", "llama.cpp Vulkan comparison (optional)", p15_llamacpp, 60),
    ("P16", "diagnostics: host-RAM growth and greedy repeatability vs conversation cache / MTP", p16_diagnostics, 35),
]


class Interrupted(Exception):
    pass


def _sig(signum, frame):
    raise Interrupted(f"signal {signum}")


def prod_stop(run: common.Run) -> dict:
    info = {"mock": common.MOCK}
    if common.MOCK:
        return info
    mode = common.sh(f"cat {common.GPU_MODE_FILE}").stdout.strip()
    info["gpu_mode"] = mode
    if mode and mode != "chat":
        raise SystemExit(f"gpu-mode is '{mode}', not 'chat': refusing to run (video mode must not be disturbed)")
    info["llama_swap_was"] = common.sh("systemctl is-active llama-swap").stdout.strip()
    r = common.sh("sudo -n /usr/bin/systemctl stop llama-swap", timeout=120)
    info["stop_rc"] = r.returncode
    if r.returncode != 0:
        raise SystemExit(f"cannot stop llama-swap without a password (prep step missing?): {r.stderr.strip()}")
    info["strays_killed"] = em.kill_strays()
    info["vram_after_gb"] = em.wait_vram_released(90)
    return info


def prod_restore(run: common.Run) -> dict:
    info = {"mock": common.MOCK}
    em.kill_strays()
    if common.MOCK:
        return info
    mode = common.sh(f"cat {common.GPU_MODE_FILE}").stdout.strip()
    if mode == "chat":
        r = common.sh("sudo -n /usr/bin/systemctl start llama-swap", timeout=120)
        info["start_rc"] = r.returncode
        time.sleep(3)
    info["llama_swap_now"] = common.sh("systemctl is-active llama-swap").stdout.strip()
    import http.client
    try:
        c = http.client.HTTPConnection("127.0.0.1", 8080, timeout=10)
        c.request("GET", "/v1/models")
        info["prod_8080_status_without_key"] = c.getresponse().status   # 401 = up and protected
    except OSError as e:
        info["prod_8080_status_without_key"] = repr(e)
    return info


def write_progress(run: common.Run, current: str | None, order: list, t_start: float) -> None:
    done = set(run.state["done"])
    remaining = sum(m for pid, _, _, m in PHASES if pid in order and pid not in done)
    prog = {"updated": common.iso(), "current": current, "done": run.state["done"], "failed": list(run.state["failed"]),
            "elapsed_min": round((time.time() - t_start) / 60, 1), "estimated_remaining_min": remaining,
            "eta": common.iso(time.time() + remaining * 60)}
    (run.dir / "progress.json").write_text(json.dumps(prog, indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--phases", help="comma list to run (default: all)")
    ap.add_argument("--skip", default="", help="comma list to skip")
    ap.add_argument("--rerun", action="store_true", help="run the listed --phases even if already done")
    ap.add_argument("--no-restore", action="store_true", help="leave production stopped at the end (debugging only)")
    ap.add_argument("--interval", type=float, default=0.5, help="telemetry interval s")
    a = ap.parse_args(argv)

    run = common.Run(a.run_dir)
    signal.signal(signal.SIGTERM, _sig)
    signal.signal(signal.SIGINT, _sig)
    order = [p[0] for p in PHASES]
    if a.phases:
        order = [p for p in order if p in a.phases.split(",")]
    order = [p for p in order if p not in a.skip.split(",")]
    t_start = time.time()
    run.record("run_start", argv=sys.argv, order=order, mock=common.MOCK, scale=common.SCALE,
               env={k: v for k, v in os.environ.items() if k.startswith(("BENCH_", "STRATA_"))})
    run.log(f"run start: {order} (mock={common.MOCK}, scale={common.SCALE})")

    sampler = Sampler(run, interval=a.interval)
    sampler.start()
    run.sampler = sampler
    restored = None
    try:
        run.phase = "setup"
        run.record("prod_stop", **prod_stop(run))
        ctx = Ctx(run)
        for pid, title, fn, est in PHASES:
            if pid not in order:
                continue
            if run.is_done(pid) and not a.rerun:
                run.log(f"{pid} already done - skipping")
                continue
            used = common.disk_usage_gb(run.dir)
            if used > common.MAX_BENCH_DISK_GB:
                run.log(f"run folder is {used:.1f} GB > limit, stopping")
                break
            n = run.begin_phase(pid)
            write_progress(run, pid, order, t_start)
            run.log(f"=== {pid} (attempt {n}): {title} - estimated {est} min")
            t0 = time.time()
            run.record("phase_start", title=title, estimate_min=est)
            try:
                fn(ctx)
                run.mark_done(pid, time.time() - t0)
                run.record("phase_end", ok=True, minutes=round((time.time() - t0) / 60, 1))
                run.log(f"=== {pid} done in {(time.time() - t0) / 60:.1f} min")
            except Interrupted:
                raise
            except Exception as ex:
                tb = run.exception(pid, ex)
                run.mark_failed(pid, tb)
                run.record("phase_end", ok=False, minutes=round((time.time() - t0) / 60, 1))
            finally:
                em.kill_strays()
                em.wait_vram_released(60)
                write_progress(run, None, order, t_start)
    except Interrupted as ex:
        run.log(f"interrupted: {ex}")
        run.record("interrupted", why=str(ex))
    except SystemExit as ex:
        run.log(f"aborted: {ex}")
        run.record("aborted", why=str(ex))
    finally:
        run.phase = "teardown"
        if not a.no_restore:
            restored = prod_restore(run)
            run.record("prod_restore", **restored)
            run.log(f"production restore: {restored}")
        sampler.stop()
        try:
            report.build(run.dir)
        except Exception as ex:
            run.exception("report", ex)
        run.record("run_end", minutes=round((time.time() - t_start) / 60, 1), done=run.state["done"],
                   failed=list(run.state["failed"]))
        write_progress(run, "FINISHED", order, t_start)
        run.log("run end")


if __name__ == "__main__":
    main()
