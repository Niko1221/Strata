"""strata_control/download_service.py: the queue, per-file progress, speed and time left, the Verifying phase, pause, resume, cancel.

The downloader child is replaced by a small script that behaves like setup.py's (jsonl progress events, a `.part` file while it works, a "Verifying <name>"
phase); the service itself, its state files and its worker loop are the real ones. No network, no model, no GPU.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from strata_control import download_service as svc, provenance      # noqa: E402

FAKE = r'''
import json, sys, time, os
from pathlib import Path
spec = json.loads(Path(sys.argv[1]).read_text())
steps = int(os.environ.get("FAKE_STEPS", "10")); nap = float(os.environ.get("FAKE_NAP", "0.12")); fail_on = os.environ.get("FAKE_FAIL", "")
def ev(**k): print(json.dumps({"schema_version": 1, **k}), flush=True)
for f in spec["files"]:
    to = Path(f["to"]); total = int(f["bytes"])
    if f.get("skip") or (to.is_file() and to.stat().st_size == total):
        ev(event="file", name=f["name"], state="done"); continue
    ev(event="file", name=f["name"], state="downloading")
    part = Path(str(to) + ".part"); part.parent.mkdir(parents=True, exist_ok=True)
    have = part.stat().st_size if part.is_file() else 0
    for i in range(1, steps + 1):
        n = total * i // steps
        if n <= have: continue
        part.write_bytes(b"x" * n); have = n
        ev(event="progress", label=f["name"], done_bytes=n, total_bytes=total)
        time.sleep(nap)
    if fail_on and fail_on in f["name"]:
        ev(event="error", message="disk full"); sys.exit(1)
    for i in range(1, 4):
        ev(event="progress", label="Verifying " + f["name"], done_bytes=total * i // 3, total_bytes=total); time.sleep(nap)
    os.replace(part, to)
    ev(event="file", name=f["name"], state="done")
'''


def wait_for(predicate, timeout=20.0, step=0.05):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        value = predicate()
        if value:
            return value
        time.sleep(step)
    raise AssertionError("timed out")


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.dest = self.root / "my files"
        self.dest.mkdir()
        state = self.root / "state"
        env = mock.patch.dict(os.environ, {"LOCALAPPDATA": str(state), "XDG_STATE_HOME": str(state), "FAKE_NAP": "0.12", "FAKE_STEPS": "10"})
        env.start()
        self.addCleanup(env.stop)
        noworker = mock.patch.object(svc, "ensure_worker", lambda owner_pid=None: False)      # the tests run the worker themselves
        noworker.start()
        self.addCleanup(noworker.stop)
        self.fake = self.root / "fake_child.py"
        self.fake.write_text(FAKE, encoding="utf-8")
        self.child = lambda item, spec: [sys.executable, str(self.fake), str(spec)]
        self.threads = []

    def files(self, *sizes):
        return [{"name": f"part-{i}.gguf", "to": str(self.dest / f"part-{i}.gguf"), "bytes": n, "sha256": "ab" * 32, "key": f"x|y|shard{i}|part-{i}.gguf"} for i, n in enumerate(sizes, 1)]

    def worker(self, **kw):
        t = threading.Thread(target=lambda: svc.worker_main(None, child=self.child, idle_exit=0.6, **kw), daemon=True)
        t.start()
        self.threads.append(t)
        return t

    def tearDown(self):
        for item in svc._load()["items"]:
            if item.get("child"):
                svc.kill_tree(item["child"]["pid"], item["child"]["token"])
        for t in self.threads:
            t.join(timeout=10)


class Flow(Base):
    def test_one_item_runs_to_done_with_progress_speed_verify_and_the_ledger(self):
        item = svc.add("Qwen4 UD-Q4_K_XL", self.files(3_000_000, 1_000_000), start=False)
        self.assertEqual(item["state"], "queued")
        self.worker()
        seen = {"phases": set(), "speed": 0, "verify": [], "files": set(), "eta": False}

        def poll():
            cur = svc.list_items()["items"][0]
            seen["phases"].add(cur["phase"])
            seen["speed"] = max(seen["speed"], cur["speed_bps"])
            seen["eta"] = seen["eta"] or cur["eta_s"] is not None
            if cur.get("verify_percent") is not None:
                seen["verify"].append(cur["verify_percent"])
            seen["files"].update(f["state"] for f in cur["files"])
            return cur if cur["state"] == "done" else None
        done = wait_for(poll)
        self.assertEqual(done["percent"], 100)
        self.assertEqual(done["done_bytes"], done["total_bytes"], 4_000_000)
        self.assertIn("downloading", seen["phases"])
        self.assertIn("verifying", seen["phases"])                          # "Verifying… N%" is its own phase
        self.assertTrue(seen["verify"] and max(seen["verify"]) > 0)
        self.assertGreater(seen["speed"], 0)
        self.assertTrue({"downloading", "verifying", "done"} <= seen["files"])
        for f in done["files"]:
            self.assertEqual(Path(f["to"]).stat().st_size, f["bytes"])
            self.assertTrue(provenance.is_downloaded(f["to"]), f["to"])      # Delete version may take these
            self.assertFalse(Path(f["to"] + ".part").exists())
        self.assertEqual(sorted(p.name for p in self.dest.iterdir()), ["part-1.gguf", "part-2.gguf"])     # nothing else was written in the folder

    def test_two_items_run_one_after_the_other(self):
        a = svc.add("first", self.files(500_000), start=False)
        b = svc.add("second", [{**f, "name": "b.gguf", "to": str(self.dest / "b.gguf")} for f in self.files(500_000)], start=False)
        self.worker()
        wait_for(lambda: all(i["state"] == "done" for i in svc.list_items()["items"]))
        items = {i["id"]: i for i in svc.list_items()["items"]}
        self.assertLessEqual(items[a["id"]]["ended"], items[b["id"]]["started"] + 0.5)

    def test_pause_keeps_the_pieces_and_resume_continues(self):
        item = svc.add("big", self.files(2_000_000, 2_000_000), start=False)
        t = self.worker()
        wait_for(lambda: svc.list_items()["items"][0]["done_bytes"] > 500_000)
        svc.pause(item["id"])
        paused = wait_for(lambda: svc.list_items()["items"][0]["state"] == "paused" and svc.list_items()["items"][0])
        self.assertEqual(paused["speed_bps"], 0)
        self.assertGreater(paused["done_bytes"], 0)
        part = Path(paused["files"][0]["to"] + ".part")
        kept = part.stat().st_size if part.exists() else Path(paused["files"][0]["to"]).stat().st_size
        self.assertGreater(kept, 0)                                         # what came in stays on the disk
        t.join(timeout=10)
        svc.resume(item["id"])
        self.worker()
        done = wait_for(lambda: svc.list_items()["items"][0]["state"] == "done" and svc.list_items()["items"][0])
        self.assertEqual(done["percent"], 100)
        self.assertTrue(all(Path(f["to"]).is_file() for f in done["files"]))

    def test_cancel_with_discard_removes_only_the_half_files(self):
        item = svc.add("cancel me", self.files(2_000_000, 500_000), start=False)
        self.worker()
        wait_for(lambda: svc.list_items()["items"][0]["done_bytes"] > 300_000)
        svc.cancel(item["id"], discard=True)
        gone = wait_for(lambda: svc.list_items()["items"][0]["state"] == "cancelled" and svc.list_items()["items"][0])
        wait_for(lambda: not any(p.name.endswith(".part") for p in self.dest.iterdir()))
        self.assertEqual(gone["state"], "cancelled")
        self.assertFalse(any(Path(f["to"]).exists() for f in gone["files"] if f["state"] != "done"))

    def test_a_failed_download_says_why_and_can_be_resumed(self):
        os.environ["FAKE_FAIL"] = "part-1"
        self.addCleanup(os.environ.pop, "FAKE_FAIL", None)
        item = svc.add("fails", self.files(300_000), start=False)
        self.worker()
        failed = wait_for(lambda: svc.list_items()["items"][0]["state"] == "failed" and svc.list_items()["items"][0])
        self.assertEqual(failed["error"], "disk full")
        os.environ.pop("FAKE_FAIL")
        svc.resume(item["id"])
        self.worker()
        wait_for(lambda: svc.list_items()["items"][0]["state"] == "done")

    def test_an_item_the_worker_died_on_is_shown_paused_not_running(self):
        item = svc.add("orphan", self.files(300_000), start=False)
        svc._mutate(item["id"], lambda i: i.update(state="running"))
        shown = svc.list_items()["items"][0]
        self.assertEqual(shown["state"], "paused")
        self.assertIn("Resume", shown["error"])

    def test_clear_removes_finished_items_only(self):
        svc.add("done soon", self.files(200_000), start=False)
        self.worker()
        wait_for(lambda: svc.list_items()["items"][0]["state"] == "done")
        svc.add("later", [{**self.files(10)[0], "name": "later.gguf", "to": str(self.dest / "later.gguf")}], start=False)
        self.assertEqual(svc.clear(), 1)
        self.assertEqual([i["title"] for i in svc.list_items()["items"]], ["later"])
        self.assertTrue((self.dest / "part-1.gguf").is_file())              # a file is never touched by clear

    def test_active_count_excludes_paused_and_includes_verifying(self):
        """ALL-14 (#9464): paused downloads are NOT active; queued, running, and verifying downloads ARE active."""
        a = svc.add("paused-one", self.files(100), start=False)
        svc.pause(a["id"])
        listed = svc.list_items()
        self.assertEqual(listed["items"][0]["state"], "paused")
        self.assertEqual(listed["active"], 0)
        self.assertFalse(svc.is_active(listed["items"][0]))

        # Verifying item with a live worker counts as active
        svc._mutate(a["id"], lambda i: i.update(state="verifying", phase="verifying"))
        with mock.patch.object(svc, "_worker_alive", return_value=True):
            listed = svc.list_items()
        self.assertEqual(listed["items"][0]["state"], "verifying")
        self.assertEqual(listed["active"], 1)
        self.assertTrue(svc.is_active(listed["items"][0]))

        # Running (both downloading and verifying phases) and queued count as active; finished states do not
        for st, expect_active in (("running", 1), ("queued", 1), ("verifying", 1),
                                  ("paused", 0), ("done", 0), ("failed", 0), ("cancelled", 0)):
            with self.subTest(state=st):
                svc._mutate(a["id"], lambda i, s=st: i.update(state=s))
                with mock.patch.object(svc, "_worker_alive", return_value=True):
                    listed = svc.list_items()
                self.assertEqual(listed["active"], expect_active)
                self.assertEqual(svc.is_active(listed["items"][0]), bool(expect_active))


class FromScan(Base):
    def test_the_items_files_are_what_the_scan_says_is_missing_and_where(self):
        scan = {"builds": [{"title": "Qwen4-35B-A3B UD-Q4_K_XL", "family": "qwen4-35b-a3b", "model": "UD-Q4_K_XL",
                            "missing": [{"name": "mmproj-BF16.gguf", "bytes": 900, "sha256": "cd" * 32, "role": "mmproj", "to": str(self.dest / "mmproj-BF16.gguf"), "key": "k"}],
                            "optional_missing": [{"name": "Loop.safetensors", "bytes": 10, "role": "loop", "to": str(self.dest / "Loop.safetensors"), "key": "l"}]}]}
        item = svc.add_from_scan(scan, 0, start=False)
        self.assertEqual([f["name"] for f in item["files"]], ["mmproj-BF16.gguf"])
        self.assertEqual(item["files"][0]["to"], str(self.dest / "mmproj-BF16.gguf"))
        both = svc.add_from_scan(scan, 0, include_optional=True, start=False)
        self.assertEqual(len(both["files"]), 2)
        with self.assertRaises(ValueError):
            svc.add_from_scan({"builds": [{"title": "x", "missing": []}]}, 0, start=False)


class Cli(Base):
    def test_list_json(self):
        import io
        from contextlib import redirect_stdout
        from strata_cli import cli
        svc.add("listed", self.files(100), start=False)
        buf = io.StringIO()
        with redirect_stdout(buf):
            self.assertEqual(cli.main(["downloads", "list", "--output", "json"]), 0)
        data = json.loads(buf.getvalue())
        self.assertEqual(data["items"][0]["title"], "listed")
        self.assertEqual(data["active"], 1)


class RealChild(Base):
    """strata_control/download_files.py with setup.py's real downloader (a file:// source), run as the service runs it."""

    def test_the_real_downloader_writes_the_file_and_nothing_beside_it_and_says_so(self):
        import hashlib
        import subprocess
        payload = b"model bytes " * 5000
        src = self.root / "source.gguf"
        src.write_bytes(payload)
        spec = {"files": [{"name": "mine.gguf", "to": str(self.dest / "mine.gguf"), "bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest(),
                           "key": "x|y|shard1|mine.gguf", "role": "shard1"}]}
        spec_file = self.root / "spec.json"
        spec_file.write_text(json.dumps(spec), encoding="utf-8")
        runner = self.root / "runner.py"
        runner.write_text(
            "import sys\nsys.path.insert(0, sys.argv[1])\n"
            "from strata_control import download_files\n"
            f"download_files.urls_for = lambda setup, spec, f: [{str(src)!r}]\n"
            "sys.exit(download_files.main(sys.argv[2]))\n", encoding="utf-8")
        done = subprocess.run([sys.executable, "-I", "-B", str(runner), str(ROOT), str(spec_file)], capture_output=True, text=True, timeout=120,
                              env=dict(os.environ, STRATA_HOME=str(self.root / "home")))
        events = [json.loads(line) for line in done.stdout.splitlines() if line.startswith("{")]
        self.assertEqual(done.returncode, 0, done.stderr[-800:])
        self.assertEqual((self.dest / "mine.gguf").read_bytes(), payload)
        self.assertEqual([(e["name"], e["state"]) for e in events if e.get("event") == "file"], [("mine.gguf", "downloading"), ("mine.gguf", "done")])
        self.assertEqual(sorted(p.name for p in self.dest.iterdir()), ["mine.gguf"])        # no .done mark, no .part beside the file

    def test_the_real_downloader_accepts_alt_sha256(self):
        import hashlib
        import subprocess
        payload = b"earlier unsloth bytes " * 500
        src = self.root / "source_old.gguf"
        src.write_bytes(payload)
        primary_sha = hashlib.sha256(b"new" + payload[3:]).hexdigest()
        alt_sha = hashlib.sha256(payload).hexdigest()
        spec = {"files": [{"name": "mine.gguf", "to": str(self.dest / "mine.gguf"), "bytes": len(payload),
                           "sha256": primary_sha, "alt_sha256": [alt_sha],
                           "key": "x|y|shard1|mine.gguf", "role": "shard1"}]}
        spec_file = self.root / "spec_alt.json"
        spec_file.write_text(json.dumps(spec), encoding="utf-8")
        runner = self.root / "runner_alt.py"
        runner.write_text(
            "import sys\nsys.path.insert(0, sys.argv[1])\n"
            "from strata_control import download_files\n"
            f"download_files.urls_for = lambda setup, spec, f: [{str(src)!r}]\n"
            "sys.exit(download_files.main(sys.argv[2]))\n", encoding="utf-8")
        done = subprocess.run([sys.executable, "-I", "-B", str(runner), str(ROOT), str(spec_file)], capture_output=True, text=True, timeout=120,
                              env=dict(os.environ, STRATA_HOME=str(self.root / "home")))
        self.assertEqual(done.returncode, 0, done.stderr[-800:])
        self.assertEqual((self.dest / "mine.gguf").read_bytes(), payload)

    def test_a_file_with_no_source_is_said_not_guessed(self):
        import subprocess
        spec = {"files": [{"name": "nowhere.gguf", "to": str(self.dest / "nowhere.gguf"), "bytes": 5, "key": "nobody|m|model|nowhere.gguf"}]}
        spec_file = self.root / "spec.json"
        spec_file.write_text(json.dumps(spec), encoding="utf-8")
        code = "import sys; sys.path.insert(0, sys.argv[1]); from strata_control import download_files as d; sys.exit(d.main(sys.argv[2]))"
        done = subprocess.run([sys.executable, "-I", "-B", "-c", code, str(ROOT), str(spec_file)], capture_output=True, text=True, timeout=120)
        self.assertEqual(done.returncode, 2)
        self.assertIn("No download source", done.stdout)


class Speed(unittest.TestCase):
    def test_the_speed_shows_early_and_the_time_left_waits_for_enough_samples(self):
        sp = svc._Speed()
        sp.add(0, now=0.0)
        self.assertEqual(sp.add(1_000_000, now=1.0), 1_000_000)          # a speed after one second
        self.assertLess(sp.span(), svc.ETA_AFTER_S)                      # but not yet a time left: a slow start reads like 26 hours
        for t in range(2, 10):
            sp.add(t * 1_000_000, now=float(t))
        self.assertGreaterEqual(sp.span(), svc.ETA_AFTER_S)
        self.assertEqual(svc._Speed().span(), 0.0)


class Events(unittest.TestCase):
    def item(self):
        return {"files": [{"name": "a.gguf", "state": "queued", "done_bytes": 0, "total_bytes": 100, "bytes": 100, "verify_done": 0}], "current": None}

    def test_the_downloaders_events_fold_into_the_item(self):
        item = self.item()
        svc._apply_event(item, {"event": "progress", "label": "a.gguf", "done_bytes": 40, "total_bytes": 100})
        self.assertEqual((item["files"][0]["state"], item["files"][0]["done_bytes"]), ("downloading", 40))
        svc._apply_event(item, {"event": "progress", "label": "Verifying a.gguf", "done_bytes": 50, "total_bytes": 100})
        self.assertEqual((item["files"][0]["state"], item["files"][0]["verify_done"]), ("verifying", 50))
        svc._apply_event(item, {"event": "file", "name": "a.gguf", "state": "done"})
        self.assertEqual(item["files"][0]["state"], "done")
        svc._summarize({**item, "state": "running"})
        self.assertFalse(svc._apply_event(item, {"event": "progress", "label": "something else", "done_bytes": 1, "total_bytes": 2}))


if __name__ == "__main__":
    unittest.main()
