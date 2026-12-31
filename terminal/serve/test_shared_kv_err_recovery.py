"""serve/test_shared_kv_err_recovery.py: protocol tests for shared_kv_pool exhaustion recovery.

Drives a lightweight Python stub engine subprocess to verify the server.py <-> engine wire seam
without a GPU or model pack (native C++ allocator/planner invariants live in
engine/src/core/shared_kv_pool_test.cpp and generate.cpp lifecycle checks live in
tools/test_shared_kv_pool_contract.py):
  1. Reproduces the PR #9141 symptom: when an engine exits on `ERR shared_kv_pool: out of physical
     pages ...`, 3 hits within CRASH_LOOP_WINDOW_S trip server.py's 503 circuit breaker.
  2. Proves server.py in main already handles non-fatal per-request `ERR shared_kv_pool: ...`
     cleanly when the engine stays alive: 5 consecutive rejections cause 0 restarts, do not trip
     CRASH_LOOP_MAX, leave concurrently decoding batch slots uninterrupted, and keep subsequent
     requests in step.
  3. Proves ending a single victim slot with `BDONE <slot> <n> length <ms>` (instead of emitting a
     stray `ERR` outside a control exchange) preserves both surviving batch slots and the control
     queue.

    python -m pytest -q terminal/serve/test_shared_kv_err_recovery.py
"""

from __future__ import annotations

import queue
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from unittest import mock

TERMINAL = Path(__file__).resolve().parents[1]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

from serve import server  # noqa: E402

POOL_OOM_ERR = (
    "shared_kv_pool: out of physical pages "
    "(262014/262144 used, need 1024; increase STRATA_SHARED_KV_CELLS)"
)

FAKE_BATCH_ENGINE = r'''import queue, sys, threading, time

mode = sys.argv[sys.argv.index("--mode") + 1]
err_msg = sys.argv[sys.argv.index("--err") + 1]
cmds = queue.Queue()
stop_ev = threading.Event()
bstop_ev = {}

def reader():
    for line in sys.stdin:
        s = line.strip()
        if s == "STOP":
            stop_ev.set()
        elif s.startswith("BSTOP "):
            slot = int(s.split()[1])
            bstop_ev.setdefault(slot, threading.Event()).set()
        else:
            cmds.put(s)
    cmds.put("QUIT")

threading.Thread(target=reader, daemon=True).start()
print("INFO batch_slots=2", flush=True)
print("READY 4096 stop", flush=True)

active = {}
solo_promoted = set()

def pump_slot(slot, tokens, finish="stop", delay=0.04):
    ev = bstop_ev.setdefault(slot, threading.Event())
    sent = 0
    for tok in tokens:
        time.sleep(delay)
        if ev.is_set():
            print(f"BDONE {slot} {sent + 1} cancel 5.0", flush=True)
            return
        print(f"BT {slot} {tok}", flush=True)
        sent += 1
    print(f"BDONE {slot} {sent + 1} {finish} 5.0", flush=True)

while True:
    line = cmds.get()
    if line == "QUIT":
        break
    if line.startswith("GEN "):
        stop_ev.clear()
        parts = line.split()
        prompt_ids = [int(x) for x in parts[-1].split(",") if x]
        tag = prompt_ids[0] if prompt_ids else 0
        if mode == "live_err_while_slot_active" and tag == 10 and tag not in solo_promoted:
            solo_promoted.add(tag)
            # Solo leg: stream tokens while watching for server.py's STOP (triggered when another request arrives).
            emitted = []
            for tok in (101, 102, 103, 104):
                print(f"T {tok}", flush=True)
                emitted.append(tok)
                if stop_ev.wait(0.05):
                    print(f"DONE {len(emitted)} 4 1.0 1.0 cancel 0 0 0", flush=True)
                    break
            else:
                print(f"DONE {len(emitted)} 4 1.0 1.0 stop 0 0 0", flush=True)
        elif mode == "live_err_while_slot_active" and tag == 10:
            have = set(prompt_ids)
            rem = [t for t in (101, 102, 103, 104) if t not in have]
            for t in rem:
                print(f"T {t}", flush=True)
            print(f"DONE {len(rem)} {len(prompt_ids)} 1.0 1.0 stop 0 0 0", flush=True)
        elif mode == "victim_bdone" and tag == 10 and tag not in solo_promoted:
            solo_promoted.add(tag)
            emitted = []
            for tok in (110, 111, 112, 113):
                print(f"T {tok}", flush=True)
                emitted.append(tok)
                if stop_ev.wait(0.05):
                    print(f"DONE {len(emitted)} 4 1.0 1.0 cancel 0 0 0", flush=True)
                    break
            else:
                print(f"DONE {len(emitted)} 4 1.0 1.0 stop 0 0 0", flush=True)
        elif mode == "victim_bdone" and tag == 10:
            have = set(prompt_ids)
            rem = [t for t in (110, 111, 112, 113) if t not in have]
            for t in rem:
                print(f"T {t}", flush=True)
            print(f"DONE {len(rem)} {len(prompt_ids)} 1.0 1.0 stop 0 0 0", flush=True)
        elif mode == "live_err_while_slot_active" and tag == 99:
            print("PP 4096 8192 10 409.6", flush=True)
            print(f"ERR {err_msg}", flush=True)
        elif mode == "victim_bdone":
            tok = 300 + tag
            print(f"T {tok}", flush=True)
            print("DONE 1 4 1.0 1.0 stop 0 0 0", flush=True)
        else:
            tok = 200 + tag
            print(f"T {tok}", flush=True)
            print("DONE 1 4 1.0 1.0 stop 0 0 0", flush=True)
    elif line.startswith("BGEN "):
        parts = line.split()
        slot = int(parts[1])
        bstop_ev[slot] = threading.Event()
        prompt_ids = [int(x) for x in parts[-1].split(",") if x]
        tag = prompt_ids[0] if prompt_ids else 0

        if mode == "exit_on_oom":
            print("PP 4096 8192 10 409.6", flush=True)
            print(f"ERR {err_msg}", flush=True)
            sys.exit(1)

        if mode == "live_err_while_slot_active":
            if tag == 10:
                have = set(prompt_ids)
                rem = [t for t in (101, 102, 103, 104) if t not in have]
                if not rem:
                    print("DONE 0 5 1.0 1.0 stop 0 0 0", flush=True)
                    print(f"BADM {slot} 0", flush=True)
                else:
                    print(f"T {rem[0]}", flush=True)
                    cont = len(rem) > 1
                    print(f"DONE 1 {len(prompt_ids)} 1.0 1.0 {'length' if cont else 'stop'} 0 0 0", flush=True)
                    print(f"BADM {slot} {1 if cont else 0}", flush=True)
                    if cont:
                        t = threading.Thread(target=pump_slot, args=(slot, rem[1:], "stop", 0.08), daemon=True)
                        t.start()
                        active[slot] = t
            elif tag == 98:
                # Admission lost its pages after prefill. No T, LP, DONE or BADM follows.
                print("PP 124 124 10 12.4", flush=True)
                print("ERR shared_kv_pool: clone_prefix out of physical pages (34/64, need 31)", flush=True)
            elif tag == 99:
                # Per-request pool exhaustion: emit PP progress, then ERR, and STAY ALIVE.
                print("PP 4096 8192 10 409.6", flush=True)
                print(f"ERR {err_msg}", flush=True)
            else:
                tok = 200 + tag
                print(f"T {tok}", flush=True)
                print("DONE 1 4 1.0 1.0 stop 0 0 0", flush=True)
                print(f"BADM {slot} 0", flush=True)
        elif mode == "victim_bdone":
            if tag == 10:
                have = set(prompt_ids)
                rem = [t for t in (110, 111, 112, 113) if t not in have]
                if not rem:
                    print("DONE 0 5 1.0 1.0 stop 0 0 0", flush=True)
                    print(f"BADM {slot} 0", flush=True)
                else:
                    print(f"T {rem[0]}", flush=True)
                    cont = len(rem) > 1
                    print(f"DONE 1 {len(prompt_ids)} 1.0 1.0 {'length' if cont else 'stop'} 0 0 0", flush=True)
                    print(f"BADM {slot} {1 if cont else 0}", flush=True)
                    if cont:
                        t = threading.Thread(target=pump_slot, args=(slot, rem[1:], "stop", 0.05), daemon=True)
                        t.start()
                        active[slot] = t
            elif tag == 20:
                # Victim slot ends early with BDONE length (no stray ERR on stdout).
                print("T 220", flush=True)
                print("DONE 1 4 1.0 1.0 length 0 0 0", flush=True)
                print(f"BADM {slot} 1", flush=True)
                t = threading.Thread(target=pump_slot, args=(slot, [221], "length", 0.02), daemon=True)
                t.start()
                active[slot] = t
            else:
                tok = 300 + tag
                print(f"T {tok}", flush=True)
                print("DONE 1 4 1.0 1.0 stop 0 0 0", flush=True)
                print(f"BADM {slot} 0", flush=True)

for t in active.values():
    t.join(timeout=2.0)
'''


class SharedKvErrRecoveryTest(unittest.TestCase):
    def _spawn_engine(self, mode: str) -> server.StrataEngine:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        script = Path(tmp.name) / "fake_batch_engine.py"
        script.write_text(FAKE_BATCH_ENGINE, encoding="utf-8")
        real_popen = server.subprocess.Popen
        with mock.patch.object(
            server.subprocess,
            "Popen",
            lambda cmd, **kw: real_popen([sys.executable, str(script), *cmd[1:]], **kw),
        ):
            eng = server.StrataEngine("strata", ["--batch", "2", "--mode", mode, "--err", POOL_OOM_ERR])
        self.addCleanup(eng.close)
        return eng

    def _run_req(self, eng: server.StrataEngine, prompt: list[int], max_new: int = 8) -> tuple[list[int], str | None]:
        cancel = threading.Event()
        out: list[int] = []
        try:
            for tok in eng.generate(prompt, max_new, {}, cancel):
                if tok is not None:
                    out.append(tok)
        except (ValueError, server.EngineDied) as exc:
            return out, f"{type(exc).__name__}: {exc}"
        return out, None

    def test_exiting_on_pool_oom_trips_crash_loop_breaker(self) -> None:
        """Reproduces PR #9141: exiting on shared_kv_pool OOM trips CRASH_LOOP_MAX=3 -> 503."""
        class ExitingPoolOomEngine:
            def __init__(self) -> None:
                self.last_err = POOL_OOM_ERR
                self.log_path = None
                self.proc = types.SimpleNamespace(pid=4100)
                self.restarts = 0
                self.unloaded = False

            def exit_code(self) -> int:
                return 1

            def restart(self) -> None:
                self.restarts += 1
                self.proc = types.SimpleNamespace(pid=4100 + self.restarts)

            def _crash_tail(self) -> str:
                return self.last_err

        eng = ExitingPoolOomEngine()
        svc = types.SimpleNamespace(
            engine=eng,
            before_load=None,
            min_free_vram_mib=0,
            restore_after_load=None,
            vision=None,
            vram_reserve=None,
            loaded=lambda: False,
            _vision_down=lambda: False,
        )
        for name in ("FATAL_GPU_MAX", "FATAL_GPU_WINDOW_S", "CRASH_LOOP_MAX", "CRASH_LOOP_WINDOW_S", "LAYER0_WORDS"):
            setattr(svc, name, getattr(server.Service, name))
        for name in ("_note_fatal_gpu_exit", "_note_crash_loop", "_engine_last_words", "_crash_loop_text", "ensure_loaded"):
            setattr(svc, name, getattr(server.Service, name).__get__(svc))

        svc.ensure_loaded()
        svc.ensure_loaded()
        svc.ensure_loaded()
        with self.assertRaises(server.EngineDied) as ctx:
            svc.ensure_loaded()
        self.assertEqual(eng.restarts, 3)
        self.assertIn("The engine stopped 4 times in 10 minutes", str(ctx.exception))
        self.assertIn("shared_kv_pool: out of physical pages", str(ctx.exception))

    def test_per_request_pool_oom_err_keeps_engine_and_active_slot_alive(self) -> None:
        """Main's server.py survives 5 consecutive non-fatal pool OOM ERRs with an active batch slot."""
        eng = self._spawn_engine("live_err_while_slot_active")
        self.assertEqual(eng.batch, 2)
        orig_pid = eng.proc.pid
        orig_gen = eng.gen

        slot0_res: dict[str, object] = {}
        slot0_started = threading.Event()

        def run_slot0() -> None:
            cancel = threading.Event()
            out: list[int] = []
            try:
                for tok in eng.generate([10, 1, 2, 3], 8, {}, cancel):
                    if tok is not None:
                        out.append(tok)
                        if len(out) == 1:
                            slot0_started.set()
            except Exception as exc:  # noqa: BLE001
                slot0_res["err"] = repr(exc)
            slot0_res["out"] = out

        t0 = threading.Thread(target=run_slot0, daemon=True)
        t0.start()
        self.assertTrue(slot0_started.wait(timeout=5.0), "active slot 0 never emitted admission token")

        out, err = self._run_req(eng, [98] * 124, max_new=8)
        self.assertEqual(out, [])
        self.assertIn("ValueError: shared_kv_pool: clone_prefix out of physical pages", err or "")

        # Send 5 consecutive prompts that hit non-fatal shared_kv_pool OOM (exceeds CRASH_LOOP_MAX=3).
        for _ in range(5):
            out, err = self._run_req(eng, [99, 1, 2, 3], max_new=8)
            self.assertEqual(out, [])
            self.assertIsNotNone(err)
            self.assertIn("ValueError:", err)
            self.assertIn("shared_kv_pool: out of physical pages", err)
            self.assertTrue(eng.alive())
            self.assertEqual(eng.proc.pid, orig_pid)
            self.assertEqual(eng.gen, orig_gen)

        t0.join(timeout=5.0)
        self.assertFalse(t0.is_alive())
        self.assertNotIn("err", slot0_res)
        self.assertEqual(slot0_res.get("out"), [101, 102, 103, 104])

        # Control lines and slots remain completely in step afterwards.
        follow_out, follow_err = self._run_req(eng, [5, 1, 2, 3], max_new=4)
        self.assertIsNone(follow_err)
        self.assertEqual(follow_out, [205])
        self.assertEqual(eng.proc.pid, orig_pid)

    def test_victim_bdone_during_batch_decode_does_not_poison_control_queue(self) -> None:
        """Ending a victim slot via BDONE length keeps surviving slots and next control requests clean."""
        eng = self._spawn_engine("victim_bdone")
        self.assertEqual(eng.batch, 2)
        orig_pid = eng.proc.pid

        r0: dict[str, object] = {}
        r1: dict[str, object] = {}
        s0_admitted = threading.Event()

        def worker(prompt: list[int], box: dict[str, object], admitted: threading.Event | None = None) -> None:
            cancel = threading.Event()
            out: list[int] = []
            try:
                for tok in eng.generate(prompt, 8, {}, cancel):
                    if tok is not None:
                        out.append(tok)
                        if admitted is not None and len(out) == 1:
                            admitted.set()
            except Exception as exc:  # noqa: BLE001
                box["err"] = repr(exc)
            box["out"] = out

        t0 = threading.Thread(target=worker, args=([10, 1, 2, 3], r0, s0_admitted), daemon=True)
        t0.start()
        self.assertTrue(s0_admitted.wait(timeout=5.0))

        t1 = threading.Thread(target=worker, args=([20, 1, 2, 3], r1, None), daemon=True)
        t1.start()
        t0.join(timeout=5.0)
        t1.join(timeout=5.0)

        self.assertNotIn("err", r0)
        self.assertNotIn("err", r1)
        self.assertEqual(r0.get("out"), [110, 111, 112, 113])
        self.assertEqual(r1.get("out"), [220, 221])

        follow_out, follow_err = self._run_req(eng, [7, 1, 2, 3], max_new=4)
        self.assertIsNone(follow_err)
        self.assertEqual(follow_out, [307])
        self.assertEqual(eng.proc.pid, orig_pid)


if __name__ == "__main__":
    unittest.main()
