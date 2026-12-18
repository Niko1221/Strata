"""bin/strata-prepare mtp-fetch against a local mirror, and setup's use of it: the files it writes, the lines setup and the app read, its exit
codes, the one fetch a folder takes at a time, the end with its parent, and the source setup reads the Qwen4 draft layer from.  The reader,
the pins, the watchdog and the network rule have their own tests in Rust (terminal/crates/strata-prepare, strata-net).

    python -m unittest tools.test_mtp_fetch
"""
from __future__ import annotations

import hashlib
import http.server
import json
import os
import re
import socket
import socketserver
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import setup  # noqa: E402
from strata_control import native_helpers, qwen4_family  # noqa: E402

A = bytes(range(256)) * 12                      # mtp.a.weight: 3072 bytes
B = bytes(reversed(range(256))) * 20            # mtp.b.weight: 5120 bytes
HF4 = f"https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/{qwen4_family.HF_REVISION}/"
MS4 = "https://www.modelscope.cn/models/Qwen/Qwen4-35B-A3B/resolve/master/"
LINE = re.compile(r"\s*(\S.*?): +([\d.]+) / ([\d.]+) GB \((\d+)%\)")     # the shape tools/strata_mcp.py install_progress reads


def shard(tensors: dict[str, bytes]) -> bytes:
    header, data = {"__metadata__": {"format": "pt"}}, b""
    for name, blob in tensors.items():
        header[name] = {"dtype": "BF16", "shape": [len(blob) // 2], "data_offsets": [len(data), len(data) + len(blob)]}
        data += blob
    text = json.dumps(header).encode()
    return struct.pack("<Q", len(text)) + text + data


FILES = {
    "/repo/model.safetensors.index.json": json.dumps({"weight_map": {"mtp.a.weight": "s1.safetensors", "mtp.b.weight": "s2.safetensors",
                                                                     "model.embed.weight": "s1.safetensors"}}).encode(),
    "/repo/s1.safetensors": shard({"model.embed.weight": b"\0" * 64, "mtp.a.weight": A}),
    "/repo/s2.safetensors": shard({"mtp.b.weight": B}),
}


class Mirror:
    """A local server of FILES that answers byte ranges with a 206 (or, `ignore_range`, the whole file)."""

    def __init__(self, files=FILES):
        self.files, self.asked = files, []
        mirror = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_HEAD(self):
                self.do_GET(head=True)

            def do_GET(self, head=False):
                mirror.asked.append((self.path, self.headers.get("Range")))
                data = mirror.files.get(self.path)
                if data is None:
                    self.send_response(404)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                span = self.headers.get("Range")
                if span:
                    start, end = map(int, span.split("=")[1].split("-"))
                    end = min(end, len(data) - 1)
                    body = data[start:end + 1]
                    self.send_response(206)
                    self.send_header("Content-Range", f"bytes {start}-{end}/{len(data)}")
                else:
                    body = data
                    self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                if not head:
                    self.wfile.write(body)

        class Server(socketserver.ThreadingMixIn, http.server.HTTPServer):
            daemon_threads = True

        self.server = Server(("127.0.0.1", 0), Handler)
        self.repo = f"http://127.0.0.1:{self.server.server_address[1]}/repo/"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def environment(home: Path, **more) -> dict:
    env = {k: v for k, v in os.environ.items() if k not in ("STRATA_EXIT_WITH_PARENT", "STRATA_SOURCE", "HF_ENDPOINT", "STRATA_MTP_REVISION")
           and "proxy" not in k.lower()}
    return {**env, "HOME": str(home), "XDG_STATE_HOME": str(home / "state"), "LOCALAPPDATA": str(home / "local"), "STRATA_DL_CONNECTIONS": "4",
            **more}


def fetch(*args, home: Path, **more) -> subprocess.CompletedProcess:
    return subprocess.run([str(native_helpers.program("prepare")), "mtp-fetch", *args], capture_output=True, text=True,
                          env=environment(home, **more), timeout=300)


class Fetch(unittest.TestCase):
    def setUp(self):
        self.mirror = Mirror()
        self.addCleanup(self.mirror.close)
        self.home = Path(tempfile.mkdtemp())
        self.out = self.home / "mtp"

    def run_fetch(self, *more):
        return fetch("fetch", "--out", str(self.out), "--repo", self.mirror.repo.rstrip("/"), *more, home=self.home)

    def test_the_tensors_their_inventory_and_manifest(self):
        done = self.run_fetch()
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual((self.out / "tensors" / "mtp.a.weight.bin").read_bytes(), A)
        self.assertEqual((self.out / "tensors" / "mtp.b.weight.bin").read_bytes(), B)
        listing = json.loads((self.out / "mtp-inventory.json").read_text(encoding="utf-8"))
        self.assertEqual((listing["repo"], listing["total_bytes"]), (self.mirror.repo, len(A) + len(B)))
        manifest = json.loads((self.out / "mtp-manifest.json").read_text(encoding="utf-8"))
        self.assertEqual([(m["name"], m["sha256"], m["file"]) for m in manifest],
                         [("mtp.a.weight", hashlib.sha256(A).hexdigest(), os.path.join("tensors", "mtp.a.weight.bin")),
                          ("mtp.b.weight", hashlib.sha256(B).hexdigest(), os.path.join("tensors", "mtp.b.weight.bin"))])
        self.assertIn("| `mtp.b.weight` | BF16 | 2560 | 0.0 |", done.stdout)
        self.assertIn("this revision has no pinned SHA-256 for its tensors", done.stderr)    # another repository: not checked against the pins
        self.assertIn("mtp.b.weight done", done.stderr)
        self.assertFalse(any("embed" in path for path, _ in self.mirror.asked if path.endswith("s1.safetensors") and _ and not _.startswith("bytes=0-")))

    def test_progress_lines_name_the_whole_download_and_end_at_100(self):
        done = self.run_fetch()
        lines = [x for x in done.stderr.splitlines() if "MTP draft layer:" in x]
        self.assertTrue(lines)
        self.assertIn("/ %.2f GB" % ((len(A) + len(B)) / 1e9), lines[-1])
        self.assertIn("(100%)", lines[-1])
        for line in lines:
            self.assertTrue(LINE.match(line), line)
        again = self.run_fetch()
        self.assertIn("(100%)", [x for x in again.stderr.splitlines() if "MTP draft layer:" in x][0])   # a resumed fetch starts from what is there

    def test_only_and_a_resumed_tensor(self):
        listed = fetch("inventory", "--out", str(self.out), "--repo", self.mirror.repo, home=self.home)
        self.assertEqual(listed.returncode, 0, listed.stderr)                          # a tensor is resumed only from the same address's inventory
        (self.out / "tensors").mkdir(parents=True)
        (self.out / "tensors" / "mtp.b.weight.bin").write_bytes(B[:1000])
        done = self.run_fetch("--only", "mtp.b")
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual((self.out / "tensors" / "mtp.b.weight.bin").read_bytes(), B)
        self.assertFalse((self.out / "tensors" / "mtp.a.weight.bin").exists())
        ranges = [r for p, r in self.mirror.asked if p.endswith("s2.safetensors") and r]
        self.assertIn(len(B) - 1000, [int(r.split("-")[1]) - int(r.split("=")[1].split("-")[0]) + 1 for r in ranges])

    @unittest.skipIf(os.name == "nt", "the lock is taken with flock here")
    def test_a_second_fetch_in_the_same_folder_waits_for_the_first(self):
        import fcntl
        self.out.mkdir(parents=True)
        with open(self.out / ".mtp_fetch.lock", "a+b") as held:
            fcntl.flock(held.fileno(), fcntl.LOCK_EX)
            proc = subprocess.Popen([str(native_helpers.program("prepare")), "mtp-fetch", "fetch", "--out", str(self.out), "--repo", self.mirror.repo],
                                    stderr=subprocess.PIPE, stdout=subprocess.DEVNULL, text=True, env=environment(self.home))
            first = proc.stderr.readline()
            self.assertIn("another MTP download is writing", first)
            self.assertIsNone(proc.poll())
        _, err = proc.communicate(timeout=60)
        self.assertEqual(proc.returncode, 0, err)
        self.assertEqual((self.out / "tensors" / "mtp.a.weight.bin").read_bytes(), A)


class Ends(unittest.TestCase):
    def test_an_offline_computer_ends_it_with_its_own_code_and_plain_words(self):
        home = Path(tempfile.mkdtemp())
        port = free_port()
        done = fetch("fetch", "--out", str(home / "mtp"), "--repo", f"http://127.0.0.1:{port}/repo/", home=home)
        self.assertEqual(done.returncode, 5, done.stderr)
        self.assertIn("  [X]  This computer could not connect to 127.0.0.1 (it looks offline), so the draft layer could not be downloaded.",
                      done.stderr)
        self.assertIn("       Check that this computer can open https://127.0.0.1, then run the same command again", done.stderr)
        note = json.loads((home / "state" / "strata" / "net" / "refused-hosts.json").read_text())
        self.assertEqual(list(note), [f"127.0.0.1:{port}"])                              # the network rule's note of refused hosts

    def test_verify_names_what_is_missing_only_for_the_pinned_revision(self):
        home = Path(tempfile.mkdtemp())
        (home / "mtp" / "tensors").mkdir(parents=True)
        done = fetch("verify", "--out", str(home / "mtp"), home=home)
        self.assertEqual(done.returncode, 3)
        self.assertEqual(len([x for x in done.stderr.splitlines() if x.startswith("MTP tensor missing or corrupt: mtp.")]), 31)
        other = fetch("verify", "--out", str(home / "mtp"), "--repo", "https://huggingface.co/someone/tune/resolve/main", home=home)
        self.assertEqual((other.returncode, other.stderr), (0, ""))

    @unittest.skipIf(os.name == "nt", "a black hole and a parent that ends hard, POSIX here")
    def test_a_fetch_ends_with_the_process_that_started_it(self):
        """#3257: setup killed, its child must not go on (setup passes its own id in STRATA_EXIT_WITH_PARENT)."""
        home = Path(tempfile.mkdtemp())
        with socket.socket() as hole:
            hole.bind(("127.0.0.1", 0))
            hole.listen()
            repo = "http://127.0.0.1:%d/repo/" % hole.getsockname()[1]
            child = [str(native_helpers.program("prepare")), "mtp-fetch", "inventory", "--out", str(home / "mtp"), "--repo", repo]
            parent = ("import os, subprocess, sys, time; env = dict(os.environ, STRATA_EXIT_WITH_PARENT=str(os.getpid())); "
                      "p = subprocess.Popen(%r, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL); print(p.pid, flush=True); "
                      "time.sleep(1); os._exit(0)" % (child,))
            run = subprocess.run([sys.executable, "-c", parent], capture_output=True, text=True, env=environment(home), timeout=60)
            pid = int(run.stdout.split()[0])
            end = time.time() + 15
            while time.time() < end:
                try:
                    os.kill(pid, 0)
                except ProcessLookupError:
                    break
                time.sleep(0.3)
            else:
                os.kill(pid, 9)
                self.fail("the fetch kept running after the process that started it ended")


class Setup(unittest.TestCase):
    def test_setup_rebuilds_a_corrupt_install(self):
        with tempfile.TemporaryDirectory() as d:
            mtp = Path(d)
            self.assertFalse(setup.mtp_corrupt(mtp))              # no tensors kept: nothing to check
            (mtp / "tensors").mkdir()
            for code, want in ((0, False), (3, True), (1, False)):
                with self.subTest(code=code), mock.patch.object(setup.subprocess, "run", return_value=mock.Mock(returncode=code)) as run:
                    self.assertEqual(setup.mtp_corrupt(mtp), want)
                    self.assertEqual(run.call_args[0][0][1:3], ["mtp-fetch", "verify"])

    def test_the_progress_figure_follows_the_job_in_strata_mcp(self):
        import strata_mcp as MCP
        got = MCP.install_progress(["=== Step 6: preparing the model for Strata ===", "  MTP draft layer:   1.23 / 5.04 GB (24%)"])
        self.assertEqual(got["download"], {"file": "MTP draft layer", "done_gb": 1.23, "total_gb": 5.04, "percent": 24})

    def test_the_pinned_revision_is_the_one_setup_installs(self):
        source = (ROOT / "crates" / "strata-prepare" / "src" / "mtp_fetch.rs").read_text(encoding="utf-8")
        self.assertIn(f'const QWEN4_REVISION: &str = "{qwen4_family.HF_REVISION}";', source)

    def test_the_draft_layer_follows_the_source(self):
        env = {k: v for k, v in os.environ.items() if k not in ("STRATA_SOURCE", "HF_ENDPOINT", "MODELSCOPE_ENDPOINT")}
        with mock.patch.dict(os.environ, env, clear=True):
            self.assertEqual(setup.qwen4_mtp_repo(), HF4)
        with mock.patch.dict(os.environ, {**env, "STRATA_SOURCE": "modelscope"}, clear=True):
            self.assertEqual(setup.qwen4_mtp_repo(), MS4)
        with mock.patch.dict(os.environ, {**env, "STRATA_SOURCE": "modelscope", "MODELSCOPE_ENDPOINT": "https://ms.example"}, clear=True):
            self.assertEqual(setup.qwen4_mtp_repo(), "https://ms.example/models/Qwen/Qwen4-35B-A3B/resolve/master/")
        with mock.patch.dict(os.environ, {**env, "HF_ENDPOINT": "https://hf-mirror.example/"}, clear=True):
            self.assertEqual(setup.qwen4_mtp_repo(), f"https://hf-mirror.example/Qwen/Qwen4-35B-A3B/resolve/{qwen4_family.HF_REVISION}/")

    def test_the_gguf_files_follow_the_source_too(self):
        env = {k: v for k, v in os.environ.items() if k not in ("STRATA_SOURCE", "HF_ENDPOINT", "MODELSCOPE_ENDPOINT")}
        with mock.patch.dict(os.environ, {**env, "STRATA_SOURCE": "modelscope"}, clear=True), mock.patch.object(qwen4_family, "sources", lambda: []):
            urls = setup.qwen4_gguf_urls("shard1", "UD-Q4_K_XL")
        self.assertEqual(len(urls), 2)
        self.assertTrue(urls[0].startswith("https://www.modelscope.cn/models/unsloth/Qwen4-35B-A3B-GGUF/resolve/master/UD-Q4_K_XL/"), urls)
        self.assertTrue(urls[1].startswith("https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/"), urls)         # Hugging Face stays as the fallback

    def test_a_slow_fetch_leaves_the_build_without_mtp_and_does_not_stop_the_install(self):
        with tempfile.TemporaryDirectory() as d:
            calls, warned = [], []

            def fake_run(cmd, **kw):
                calls.append(cmd[1])
                return mock.Mock(returncode=6)                                       # mtp-fetch SLOW
            with mock.patch.object(setup, "run", fake_run), mock.patch.object(setup, "warn", warned.append), mock.patch.object(setup, "say", lambda *a: None), \
                    mock.patch.object(setup, "qwen4_mtp_repos", lambda probe=True: [HF4]):
                self.assertIsNone(setup.qwen4_gguf_mtp_rt(Path(d)))
            self.assertEqual(calls, ["mtp-fetch"])                                  # nothing after it (pack, runtime): MTP is off for this build
            self.assertTrue(any("too slow" in w for w in warned), warned)


if __name__ == "__main__":
    unittest.main()
