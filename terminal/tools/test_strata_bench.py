"""Tests for tools/strata_bench.py with a fake engine behind a real HTTP server: the suite runner, the redaction, the report
writing and the comparison.  Light: no GPU, no Strata server, a few seconds."""
from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import tempfile
import threading
import types
import unittest
from unittest import mock
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path, PurePosixPath, PureWindowsPath

sys.path.insert(0, str(Path(__file__).resolve().parent))
import strata_bench as B  # noqa: E402


def text_of(messages) -> str:
    return "".join(m.get("content") or "" for m in messages)


class FakeStrata(ThreadingHTTPServer):
    """Speaks the parts of the Strata API the benchmark reads.  The conversation cache is the longest common prefix with the
    previous prompt (4 characters = 1 token)."""
    daemon_threads = True

    def __init__(self, ctx=32768, fail_after=None):
        super().__init__(("127.0.0.1", 0), Handler)
        self.ctx, self.prev, self.requests, self.fail_after = ctx, "", 0, fail_after
        self.lock = threading.Lock()
        threading.Thread(target=self.serve_forever, daemon=True).start()

    def stop(self):
        self.shutdown()
        self.server_close()

    @property
    def base(self):
        return f"http://127.0.0.1:{self.server_address[1]}"


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send_json(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        s = self.server
        if self.path == "/health":
            self.send_json({"status": "ok", "service": "strata", "loaded": True})
        elif self.path == "/v1/models":
            self.send_json({"object": "list", "data": [{"id": "fake", "meta": {"n_ctx": s.ctx}}]})
        elif self.path == "/props":
            self.send_json({"total_slots": 4, "model_alias": "fake-model", "build_info": "Strata 9.9.9"})
        elif self.path == "/v1/status":
            self.send_json({"machine": {"gpu": {"name": "NVIDIA GeForce RTX 9999", "total_mib": 12288}, "ram": {"total_gib": 64.0}},
                            "engine": "9.9.9", "vram": {"free_mib": 1000}})
        elif self.path == "/metrics":
            self.send_json({"engine": {"version": "9.9.9", "max_context": s.ctx, "model_path": r"C:\Users\Someone\models\x.gguf"},
                            "hardware_static": {"gpu_name": "NVIDIA GeForce RTX 9999", "cpu_name": "Fake CPU 9", "cores": 8, "threads": 16}})
        else:
            self.send_json({}, 404)

    def do_POST(self):
        s = self.server
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        text = text_of(req["messages"])
        with s.lock:
            s.requests += 1
            n = s.requests
            common = 0
            for x, y in zip(s.prev, text):
                if x != y:
                    break
                common += 1
            s.prev = text
        if s.fail_after is not None and n > s.fail_after:
            self.send_json({"error": "boom"}, 500)
            return
        prompt = max(1, len(text) // 4)
        cached = min(prompt, common // 4)
        gen = min(req.get("max_tokens", 16), 12)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()

        def chunk(delta, finish=None, **extra):
            d = {"id": "x", "choices": [{"index": 0, "delta": delta, "finish_reason": finish}], **extra}
            self.wfile.write(b"data: " + json.dumps(d).encode() + b"\n\n")
            self.wfile.flush()
        chunk({"role": "assistant"})
        for _ in range(gen):
            chunk({"content": "word "})
        chunk({}, "stop", usage={"prompt_tokens": prompt, "completion_tokens": gen, "total_tokens": prompt + gen,
                                 "prompt_tokens_details": {"cached_tokens": cached}},
              timings={"cache_n": cached, "prompt_n": prompt - cached, "prompt_ms": 100.0,
                       "prompt_per_second": 1000.0 + n, "predicted_n": gen, "predicted_ms": 200.0, "predicted_per_second": 60.0})
        self.wfile.write(b"data: [DONE]\n\n")


class SuiteTests(unittest.TestCase):
    def setUp(self):
        self.srv = FakeStrata()
        self.addCleanup(self.srv.stop)

    def suite(self, **kw):
        return B.Suite(self.srv.base, "", kw.pop("ctx", 32768), kw.pop("runs", 3), False, log=lambda *a: None, **kw)

    def test_full_suite_shapes_and_medians(self):
        out = self.suite(want_clients=3).run()
        self.assertEqual(out["failures"], [])
        self.assertEqual(out["chat"]["decode_tps"]["median"], 60.0)
        self.assertEqual(out["chat"]["decode_tps"]["n"], 9)                 # 3 questions x 3 runs
        self.assertEqual(set(out["prompts"]), {"4K", "16K"})
        for v in out["prompts"].values():
            self.assertEqual(v["prompt_tps"]["n"], 3)
            self.assertLess(v["reused_tokens"]["median"], v["prompt_tokens"]["median"] / 100)   # a fresh tag at the start: next to nothing reused
        p4, p16 = (out["prompts"][k]["prompt_tokens"]["median"] for k in ("4K", "16K"))
        self.assertAlmostEqual(p16 / p4, 4, delta=0.6)                      # the sizes are calibrated, not guessed
        self.assertEqual(out["clients"]["clients"], 3)
        self.assertEqual(out["clients"]["errors"], 0)
        self.assertEqual(out["clients"]["rounds"][0]["tokens"], 3 * 12)

    def test_agent_session_reuses_the_conversation(self):
        out = self.suite(runs=2).run()
        ag = out["agent"]
        self.assertEqual(len(ag["sessions"]), 2)
        turns = ag["sessions"][0]
        self.assertEqual([t["turn"] for t in turns], list(range(B.AGENT_TURNS + 1)))
        self.assertEqual(turns[0]["reused_tokens"], 0)
        for t in turns[1:]:
            self.assertGreater(t["reused_tokens"], 0)
            self.assertLess(t["read_tokens"], t["prompt_tokens"])
        self.assertGreater(ag["hit_pct"]["median"], 50)
        self.assertLess(ag["reread_tokens"]["median"], ag["new_tokens"]["median"])      # new file text dominates, not re-reading
        self.assertGreater(turns[-1]["prompt_tokens"], turns[1]["prompt_tokens"])    # the conversation grows

    def test_small_context_skips_the_long_prompts(self):
        self.srv.ctx = 8192
        out = self.suite(ctx=8192, runs=1, want_long=True).run()
        self.assertIn("4K", out["prompts"])
        self.assertEqual(set(out["skipped"]), {"16K", "32K", "agent"})
        self.assertIn("below ~10K", out["skipped"]["agent"])
        self.assertEqual(out["agent"], {})                                  # no request was sent for the agent session

    def test_agent_runs_when_the_context_fits_it(self):
        out = self.suite(ctx=16384, runs=1).run()
        self.assertNotIn("agent", out["skipped"])
        self.assertTrue(out["agent"]["sessions"])

    def test_failures_are_reported_not_hidden(self):
        self.srv.fail_after = 3                  # warm-up and calibration succeed, then every request fails
        out = self.suite(runs=1).run()
        self.assertTrue(out["failures"])
        self.assertTrue(all("HTTP 500" in f["error"] for f in out["failures"]))
        self.assertIsNone(out["chat"]["decode_tps"])


class RedactionTests(unittest.TestCase):
    def test_paths_names_ips_and_keys(self):
        red = B.redactor(extra=["Jane Roe Laptop"], key="sk-secret-123456")
        user = os.environ.get("USERNAME") or os.environ.get("USER") or "tester"
        cases = [r"C:\Users\someone_else\models\a.gguf", "/home/bob/strata/x.json", "/Users/alice/Library",
                 "peer 192.168.1.20 and 10.0.0.7 and 100.101.102.103", "Authorization: Bearer abcdefghijkl12345",
                 "key sk-secret-123456 here", "name Jane Roe Laptop"]
        text = red("\n".join(cases))
        for s in ("someone_else", "bob", "alice", "192.168.1.20", "10.0.0.7", "100.101.102.103", "abcdefghijkl12345",
                  "sk-secret-123456", "Jane Roe Laptop"):
            self.assertNotIn(s, text)
        self.assertIn("<user>", text)
        self.assertIn("<ip>", text)
        self.assertEqual(red("127.0.0.1:8080 and version 0.1.40.3 and driver 32.0.15.7"), "127.0.0.1:8080 and version 0.1.40.3 and driver 32.0.15.7")
        self.assertNotIn(str(B.ROOT), red(f"loading {B.ROOT / 'strata-x.json'}"))
        self.assertIn("<strata>", red(f"loading {B.ROOT / 'strata-x.json'}"))
        self.assertNotIn(str(Path.home()), red(f"in {Path.home() / 'data'}"))
        if len(user) >= 4 and user.lower() not in "<user><home><ip><strata>":     # a user called "user" is left in the <user> that replaces it
            self.assertNotIn(user, red(f"hello {user} world"))

    def test_a_folder_under_a_short_home_keeps_its_own_placeholder(self):
        # issue #3326 with a fixed machine (user name "dgbox", the repository directly under the home folder):
        # a name is wrapped in word bounds, which makes its pattern longer than the pattern of the folder
        # holding it, so the name won and the report kept the folder layout instead of <strata> and <home>.
        def red(root, home, user, host, tmp):
            with mock.patch.object(B, "ROOT", root), mock.patch.object(B.Path, "home", return_value=home), \
                 mock.patch.object(B.getpass, "getuser", return_value=user), \
                 mock.patch.object(B.socket, "gethostname", return_value=host), \
                 mock.patch.object(B.platform, "node", return_value=host), \
                 mock.patch.object(B.tempfile, "gettempdir", return_value=tmp):
                return B.redactor()

        linux = red(PurePosixPath("/home/dgbox/Strata"), PurePosixPath("/home/dgbox"), "dgbox", "dgbox-ubuntu-server", "/tmp")
        self.assertEqual(linux("loading /home/dgbox/Strata/strata-x.json"), "loading <strata>/strata-x.json")
        self.assertEqual(linux("dgbox-ubuntu-server wrote /home/dgbox/Strata/bench/results/run/results.json"),
                         "<host> wrote <strata>/bench/results/run/results.json")
        self.assertEqual(linux("in /home/dgbox/data"), "in <home>/data")
        self.assertEqual(linux("hello dgbox world"), "hello <user> world")
        self.assertEqual(linux("log /tmp/strata.log"), "log <tmp>/strata.log")
        win = red(PureWindowsPath(r"C:\Users\dgbox\Strata"), PureWindowsPath(r"C:\Users\dgbox"), "dgbox", "dgbox-pc",
                  r"C:\Users\dgbox\AppData\Local\Temp")
        self.assertEqual(win(r"in C:\Users\dgbox\data"), r"in <home>\data")
        self.assertEqual(win(r"loading C:\Users\dgbox\Strata\strata-x.json"), r"loading <strata>\strata-x.json")

    def test_objects_are_redacted_deeply(self):
        red = B.redactor()
        out = B.redact_obj({"a": [{"p": r"D:\Users\zed\x"}], "n": 3}, red)
        self.assertNotIn("zed", json.dumps(out))
        self.assertEqual(out["n"], 3)

    def test_config_view_drops_secrets_and_cuts_paths(self):
        cfg = {"exe": r"C:\Users\me\Strata\engine\strata.exe", "args": ["--native", "/home/me/models/m-IQ3_XXS.gguf", "--ctx", "65536"],
               "api_key": "hunter2", "model_name": "Fake Model", "log": "/tmp/x.log", "port": 8080,
               "env": {"STRATA_FOO": "/home/me/z", "PATH": "/usr/bin", "STRATA_TOKEN": "t"}}
        v = B.config_view(cfg)
        self.assertEqual(v["exe"], "strata.exe")
        self.assertEqual(v["args"], ["--native", "m-IQ3_XXS.gguf", "--ctx", "65536"])
        self.assertNotIn("api_key", v)
        self.assertNotIn("log", v)
        self.assertEqual(v["env"], {"STRATA_FOO": "z"})
        self.assertEqual(B.detect_quant(v), "IQ3_XXS")
        self.assertNotIn("hunter2", json.dumps(v))

    def test_config_view_scrubs_nested_mcp_servers_and_multi_key_redaction_all03(self):
        cfg = {
            "exe": "/opt/strata/strata",
            "api_key": ["sk-first-secret-alpha", "sk-second-secret-beta"],
            "api_keys": {"sk-third-secret-gamma": {"max_concurrent": 2}},
            "mcp_servers": {
                "github": {
                    "command": "/home/alice/bin/mcp-github",
                    "args": ["--config", "/home/alice/.secret/cfg.json"],
                    "headers": {"Authorization": "Bearer ghp_nested_secret_9999"},
                    "env": {
                        "GITHUB_PAT": "ghp_env_secret_8888",
                        "OPENAI_API_KEY": "sk-nested-openai-7777",
                        "STRATA_LOG_LEVEL": "info",
                        "STRATA_AUTH_TOKEN": "tok-must-drop",
                    },
                    "auth_token": "tok-direct-drop",
                },
            },
        }
        v = B.config_view(cfg)
        dumped = json.dumps(v)
        for leaked in (
            "sk-first-secret-alpha", "sk-second-secret-beta", "sk-third-secret-gamma",
            "ghp_nested_secret_9999", "ghp_env_secret_8888", "sk-nested-openai-7777",
            "tok-must-drop", "tok-direct-drop", "/home/alice",
        ):
            self.assertNotIn(leaked, dumped, leaked)
        self.assertEqual(v["mcp_servers"]["github"]["command"], "mcp-github")
        self.assertEqual(v["mcp_servers"]["github"]["args"], ["--config", "cfg.json"])
        self.assertEqual(v["mcp_servers"]["github"]["env"], {"STRATA_LOG_LEVEL": "info"})

        # Multi-key list, comma-separated string, and api_keys dict are ALL redacted (not just index 0)
        red = B.redactor(key=B.all_usable_keys(cfg["api_key"]) + B.all_usable_keys(cfg["api_keys"]))
        sample = "k1=sk-first-secret-alpha k2=sk-second-secret-beta k3=sk-third-secret-gamma"
        scrubbed = red(sample)
        for k in ("sk-first-secret-alpha", "sk-second-secret-beta", "sk-third-secret-gamma"):
            self.assertNotIn(k, scrubbed)
        self.assertEqual(scrubbed.count("<key>"), 3)
        red_csv = B.redactor(key="sk-csv-one, sk-csv-two")
        self.assertEqual(red_csv("a sk-csv-one b sk-csv-two"), "a <key> b <key>")


class ReportTests(unittest.TestCase):
    def setUp(self):
        p = mock.patch.object(B, "gpu_info_local", return_value={"gpus": []})     # the server's own GPU name, not this PC's
        p.start()
        self.addCleanup(p.stop)

    def run_main(self, srv, out_dir, *extra):
        argv = ["--url", srv.base, "--out", out_dir, "--runs", "2", "--quiet", *extra]
        return B.main(argv)

    def test_main_writes_a_redacted_report(self):
        srv = FakeStrata()
        self.addCleanup(srv.stop)
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(self.run_main(srv, d, "--clients", "2"), 0)
            dirs = list(Path(d).iterdir())
            self.assertEqual(len(dirs), 1)
            name = dirs[0].name
            self.assertRegex(name, r"^\d{4}-\d\d-\d\d-community-rtx-9999")
            readme = (dirs[0] / "README.md").read_text(encoding="utf-8")
            for part in ("# Community benchmark on NVIDIA GeForce RTX 9999", "## Hardware and software", "## Model and configuration",
                         "## Method", "## Results", "## Correctness and limitations", "### Agent session", "### Concurrency: 2 clients",
                         "| Configuration | Actual prompt tokens | Reused tokens |"):
                self.assertIn(part, readme)
            raw = json.loads((dirs[0] / "results.json").read_text(encoding="utf-8"))
            self.assertEqual(raw["schema"], B.SCHEMA)
            self.assertEqual(raw["machine"]["engine_version"], "9.9.9")
            self.assertEqual(raw["results"]["chat"]["decode_tps"]["median"], 60.0)
            blob = readme + json.dumps(raw)
            self.assertNotIn("Someone", blob)                    # the engine's model_path never reaches the report
            # a second run the same day does not overwrite the first
            self.assertEqual(self.run_main(srv, d), 0)
            self.assertEqual(len(list(Path(d).iterdir())), 2)

    def test_compare(self):
        srv = FakeStrata()
        self.addCleanup(srv.stop)
        with tempfile.TemporaryDirectory() as d:
            self.run_main(srv, d)
            old = next(Path(d).iterdir())
            data = json.loads((old / "results.json").read_text(encoding="utf-8"))
            data["results"]["chat"]["decode_tps"]["median"] = 30.0
            data["machine"]["engine_version"] = "1.0"
            (old / "results.json").write_text(json.dumps(data), encoding="utf-8")
            self.run_main(srv, d)
            new = max(Path(d).iterdir(), key=lambda p: p.name)
            table = B.compare_table(B.load_results(old), B.load_results(new))
            self.assertIn("chat decode tok/s", table)
            self.assertIn("+100.0%", table)
            self.assertIn("engine: 1.0 -> 9.9.9", table)

    def test_only_the_gpus_the_engine_uses_are_listed(self):
        """#1985: a PC with two cards, the engine on one: the report names that one, with its VRAM."""
        srv = FakeStrata()
        self.addCleanup(srv.stop)
        two = {"gpus": [{"name": "NVIDIA GeForce RTX 3060", "vram_mib": 12288, "driver": "560.1"},
                        {"name": "NVIDIA GeForce RTX 9999", "vram_mib": 16384, "driver": "560.1"}]}
        with mock.patch.object(B, "gpu_info_local", return_value=two):
            m = B.collect_machine(srv.base, "", {"gpu": 1})
            self.assertEqual((m["gpu"], m["gpu_vram_mib"]), (["NVIDIA GeForce RTX 9999"], 16384))
            m = B.collect_machine(srv.base, "", {"gpu": [0, 1]})
            self.assertEqual((m["gpu"], m["gpu_vram_mib"]), (["NVIDIA GeForce RTX 3060", "NVIDIA GeForce RTX 9999"], 28672))
            m = B.collect_machine(srv.base, "", {"gpu": "0"}, "1")            # the bench's own --gpu wins
            self.assertEqual(m["gpu"], ["NVIDIA GeForce RTX 9999"])
            m = B.collect_machine(srv.base, "", {"args": ["--gpu", "0"]})
            self.assertEqual(m["gpu"], ["NVIDIA GeForce RTX 3060"])
            # nothing selected: one card, the one the server reports (not every card of the PC)
            m = B.collect_machine(srv.base, "", {})
            self.assertEqual((m["gpu"], m["gpu_vram_mib"]), (["NVIDIA GeForce RTX 9999"], 16384))
        self.assertEqual(B.gpu_selection({"gpu": "0,2"}), [0, 2])
        self.assertEqual(B.gpu_selection({}, None), [])

    def test_the_slug_names_mixed_cards_one_by_one(self):
        """#2062: two different cards are not N copies of the first."""
        a, b = "NVIDIA GeForce RTX 5070 Ti", "NVIDIA RTX A4000"
        self.assertEqual(B.gpu_slug({"gpu": [a]}), "rtx-5070-ti")
        self.assertEqual(B.gpu_slug({"gpu": [a, b]}), "rtx-5070-ti-plus-rtx-a4000")
        self.assertEqual(B.gpu_slug({"gpu": [b, a]}), "rtx-a4000-plus-rtx-5070-ti")
        self.assertEqual(B.gpu_slug({"gpu": [b, b]}), "2x-rtx-a4000")
        self.assertEqual(B.gpu_slug({"gpu": [b, a, b]}), "2x-rtx-a4000-plus-rtx-5070-ti")

    def test_a_card_the_pc_s_nvidia_smi_does_not_list_is_the_servers_own(self):
        """#2001: the engine on an Intel Arc beside a GeForce: the report names the Arc (the name the server reads)."""
        srv = FakeStrata()
        self.addCleanup(srv.stop)
        nv = {"gpus": [{"name": "NVIDIA GeForce RTX 3080 Ti", "vram_mib": 12288, "driver": "560.1"}], "cuda": "12.6"}
        with mock.patch.object(B, "gpu_info_local", return_value=nv), mock.patch.object(
                B, "try_json", side_effect=lambda base, path, *a, **k: (
                    {"hardware_static": {"gpu_name": "Intel Arc Pro B70"}} if path == "/metrics" else {})):
            m = B.collect_machine(srv.base, "", {"backend": "sycl"})
        self.assertEqual((m["gpu"], m["cuda"]), (["Intel Arc Pro B70"], None))

    def test_the_report_labels_the_driver_s_cuda_and_the_engine_s_build(self):
        """#2111: the CUDA line was the driver's ceiling read as the engine's toolkit, and storage said "not measured"."""
        srv = FakeStrata()
        self.addCleanup(srv.stop)
        nv = {"gpus": [{"name": "NVIDIA GeForce RTX 9999", "vram_mib": 16384, "driver": "616.92",
                        "power_limit_w": "165.00", "power_draw_w": "20.25", "pcie": "gen4 x8",
                        "pstate": "P3", "temp_c": "45"}], "cuda": "13.4"}
        with mock.patch.object(B, "gpu_info_local", return_value=nv), mock.patch.object(
                B, "storage_info", return_value="Samsung SSD 990 EVO Plus 2TB SSD/NVMe"), mock.patch.object(
                B, "engine_build", return_value={"version": "0.1.43", "cuda": "13.0"}):
            with tempfile.TemporaryDirectory() as d:
                self.assertEqual(self.run_main(srv, d), 0)
                readme = next(Path(d).iterdir()).joinpath("README.md").read_text(encoding="utf-8")
        for part in ("CUDA (driver supports up to): 13.4; engine built for CUDA 13.0",
                     "storage: Samsung SSD 990 EVO Plus 2TB SSD/NVMe",
                     "GPU detail (after the run, near idle): power_limit_w=165.00, power_draw_w=20.25, "
                     "pcie=gen4 x8, pstate=P3, temp_c=45",
                     "Background workloads: not recorded (GPU power limit/draw read above)"):
            self.assertIn(part, readme)
        self.assertNotIn("storage: not measured", readme)

    def test_a_bench_server_never_saves_over_the_users_profile(self):
        """#2088: --expert-profile-save writes the profile at quit; the bench's own server runs without it."""
        cfg = {"args": ["--expert-profile", "p.bin", "--expert-profile-save", "p.bin", "--spec", "4"]}
        safe, removed = B.without_profile_save(cfg)
        self.assertTrue(removed)
        self.assertEqual(safe["args"], ["--expert-profile", "p.bin", "--spec", "4"])
        self.assertEqual(cfg["args"][3], "p.bin")                       # the input is not changed
        safe, removed = B.without_profile_save({"args": ["--expert-profile-save=p.bin", "--spec", "4"]})
        self.assertEqual((safe["args"], removed), (["--spec", "4"], True))
        same = {"args": ["--spec", "4"]}
        self.assertEqual(B.without_profile_save(same), (same, False))
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
            c = Path(d) / "strata-x.json"
            c.write_text(json.dumps(cfg))
            with mock.patch.object(B.subprocess, "Popen") as popen, contextlib.redirect_stderr(io.StringIO()):
                B.start_server(c, 8080, None, Path(d) / "run.log")
            used = Path(popen.call_args[0][0][popen.call_args[0][0].index("--config") + 1])
            self.assertNotIn("--expert-profile-save", json.loads(used.read_text())["args"])
            self.assertIn("--expert-profile-save", json.loads(c.read_text())["args"])   # the user's file is as it was

    def test_an_attached_server_is_not_stopped(self):
        """#2088: with --url the bench only reads; the server it did not start keeps running."""
        srv = FakeStrata()
        self.addCleanup(srv.stop)
        with tempfile.TemporaryDirectory() as d, mock.patch.object(B, "stop_server") as stop:
            self.assertEqual(self.run_main(srv, d), 0)
        stop.assert_not_called()

    def test_names(self):
        m = {"gpu": ["NVIDIA GeForce RTX 3060"], "model": "Qwen3.8 Flash-Next", "quant": "IQ3_XXS"}
        self.assertEqual(B.results_dir_name(m, "2026-10-10"), "2026-10-10-community-rtx-3060-qwen3-8-flash-next-iq3-xxs")
        m["model"] = "qwen-iq3_xxs"                                      # a quant already in the name is not added twice
        self.assertEqual(B.results_dir_name(m, "2026-10-10"), "2026-10-10-community-rtx-3060-qwen-iq3-xxs")
        self.assertEqual(B.gpu_slug({"gpu": ["A B 4090", "A B 4090"]}), "2x-a-b-4090")
        m["model"] = "qwen-iq3_xxs"                                      # a quant already in the name is not added twice
        self.assertEqual(B.results_dir_name(m, "2026-10-10"), "2026-10-10-community-rtx-3060-qwen-iq3-xxs")
        self.assertEqual(B.gpu_slug({"gpu": []}), "cpu")

    def test_no_server_is_an_error_not_a_crash(self):
        self.assertEqual(B.main(["--url", "http://127.0.0.1:9", "--quiet"]), 2)

    def test_project_version_does_not_use_the_locale_code_page(self):
        # #2792: on Windows a text file read without an encoding is decoded with the locale's code page, and CMakeLists.txt
        # is UTF-8 with non-ASCII text.  Path.read_text here defaults to each Windows ANSI code page in turn.
        original = Path.read_text
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "CMakeLists.txt").write_bytes(
                "cmake_minimum_required(VERSION 3.24)\n# notes — § €\nproject(strata VERSION 9.8.7 LANGUAGES CXX)\n"
                .encode("utf-8"))
            for code_page in ("cp874", "cp932", "cp936", "cp949", "cp950", "cp1250", "cp1251", "cp1252", "cp1253",
                              "cp1254", "cp1255", "cp1256", "cp1257", "cp1258"):
                def locale_default(self, encoding=None, errors=None, **kw):
                    return original(self, encoding=encoding or code_page, errors=errors, **kw)

                with self.subTest(code_page=code_page), mock.patch.object(B, "ROOT", root), \
                        mock.patch.object(Path, "read_text", locale_default):
                    self.assertEqual(B.project_version(), "9.8.7")


class MachineDetailTests(unittest.TestCase):
    """#2111: what the report reads straight from nvidia-smi on the PC."""

    ROW = "NVIDIA GeForce RTX 4060 Ti, 16380, 616.92, 165.00, 20.25, 4, 8, P3, 45"

    @staticmethod
    def queries(cmd) -> bool:
        return any(str(c).startswith("--query-gpu") for c in cmd)

    def test_cuda_header_in_both_forms(self):
        """Current drivers print "CUDA UMD Version: 13.4"; the old "CUDA Version:" line still has to be read."""
        for head, want in (("Some header\n\nCUDA UMD Version: 13.4\n", "13.4"),
                           ("Some header\n\nCUDA Version: 12.6\n", "12.6")):
            def fake(cmd, *a, _head=head, **k):
                return self.ROW if self.queries(cmd) else _head
            with mock.patch.object(B, "run_cmd", side_effect=fake), \
                 mock.patch.object(B, "hip_gpu_list", return_value=[]):   # an engine deployed beside the tool must not answer in a unit test
                info = B.gpu_info_local()
            self.assertEqual((info["cuda"], info["gpus"][0]["power_limit_w"]), (want, "165.00"))

    def test_power_pcie_pstate_and_temperature_are_read(self):
        with mock.patch.object(B, "run_cmd",
                               side_effect=lambda cmd, *a, **k: self.ROW if self.queries(cmd) else ""), \
             mock.patch.object(B, "hip_gpu_list", return_value=[]):       # an engine deployed beside the tool must not answer in a unit test
            g = B.gpu_info_local()["gpus"][0]
        self.assertEqual((g["name"], g["vram_mib"], g["driver"]), ("NVIDIA GeForce RTX 4060 Ti", 16380, "616.92"))
        self.assertEqual((g["power_limit_w"], g["pcie"], g["pstate"], g["temp_c"]), ("165.00", "gen4 x8", "P3", "45"))


class AgentCorpusLayoutTests(unittest.TestCase):
    """#6628: Quick Agent benchmark must resolve repo docs across the 0.2.16 terminal/ layout and record corpus identity."""

    def test_doc_root_finds_parent_repo_docs_and_records_corpus(self):
        # In this repository checkout (terminal/tools/strata_bench.py), README.md and docs/ live at repo root (ROOT.parent)
        self.assertTrue((B.doc_root() / "README.md").is_file())
        self.assertTrue((B.doc_root() / "docs").is_dir())
        suite = B.Suite("http://127.0.0.1:1", "", 32768, 1, False, log=lambda *a: None)
        files = suite.agent_files()
        self.assertEqual(len(files), B.AGENT_TURNS)
        # Must use real project docs rather than silently falling back to generated/part0..4.txt
        self.assertFalse(all(rel.startswith("generated/") for rel, _ in files), f"unexpected fallback: {[r for r, _ in files]}")
        info = B.agent_corpus_info(files)
        self.assertIn(info["corpus"], ("repo_docs", "mixed"))
        self.assertEqual(len(info["corpus_sha256"]), 12)

    def test_compare_table_warns_when_agent_corpus_differs(self):
        base = {
            "machine": {"gpu": ["RTX 4090"], "engine_version": "0.1.65", "model": "qwen", "quant": "IQ2_XS", "context": 32768},
            "results": {
                "chat": {"decode_tps": {"median": 80.0, "min": 79.0, "max": 81.0, "n": 3}},
                "prompts": {},
                "agent": {"corpus": "repo_docs", "corpus_sha256": "aaaa1111bbbb",
                          "hit_pct": {"median": 80.0, "min": 79.0, "max": 81.0, "n": 1}},
                "clients": {},
            },
        }
        other = json.loads(json.dumps(base))
        other["results"]["agent"]["corpus"] = "generated"
        other["results"]["agent"]["corpus_sha256"] = "cccc2222dddd"
        diff = B.compare_table(base, other)
        self.assertIn("agent corpus: repo_docs (aaaa1111bbbb) -> generated (cccc2222dddd)", diff)
        self.assertIn("not directly comparable", diff)


    def test_health_check_accepts_direct_strata_nemochonk_server(self):
        # PR #10401: direct strata-nemochonk /health returns {"status":"ok","arch":"nemochonk","model":"..."} without "service":"strata" or "loaded":true
        with mock.patch.object(B, "try_json", return_value={"status": "ok", "arch": "nemochonk", "model": "NemoChonk-Nano-95B-A7B-Ultra", "backend": "cuda"}):
            self.assertTrue(B.is_strata("http://127.0.0.1:8080", ""))
            self.assertTrue(B.wait_ready("http://127.0.0.1:8080", "", None, 5))
        with mock.patch.object(B, "try_json", return_value={"service": "strata", "loaded": True}):
            self.assertTrue(B.is_strata("http://127.0.0.1:8080", ""))
            self.assertTrue(B.wait_ready("http://127.0.0.1:8080", "", None, 5))
        for bad in (
            {"status": "loading", "arch": "nemochonk", "model": "name"},
            {"status": "ok", "arch": "nemochonk"},
            {"status": "ok", "arch": "nemochonk", "model": "   "},
            {"status": "ok", "arch": "nemochonk", "model": 123},
            {"status": "ok", "service": "other", "arch": "nemochonk", "model": "name"},
            {"status": "ok", "arch": "other", "model": "name"},
            {"status": "ok"},
            [],
        ):
            with mock.patch.object(B, "try_json", return_value=bad):
                self.assertFalse(B.is_strata("http://127.0.0.1:8080", ""), bad)


class HipOrdinalTests(unittest.TestCase):
    """Windows AMD has two card orders: the display-adapter list (Win32_VideoController) and the HIP runtime's
    numbering, which is what a config's "gpu" indexes (#325).  The bench labels runs from the HIP order."""

    DEV_OUT = ("device 0: AMD Radeon AI PRO R9700\n"
               " arch gfx1201, 31.9 GiB\n"
               "device 1: AMD Radeon RX 6800 XT\n"
               " arch gfx1030, 16.0 GiB\n")

    def test_hip_gpu_list_reads_both_engine_records_and_tolerates_a_bom(self):
        """A component install carries engine-component.json and no BUILD.json, and a hand-edited record can carry
        a UTF-8 BOM: both are still a HIP engine - the rule setup's hip_devices follows, now the bench's too."""
        import types as _t
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "engine").mkdir()
            (root / "engine" / ("strata-device.exe" if os.name == "nt" else "strata-device")).write_text("", encoding="utf-8")
            for name, body in (("BUILD.json", '{"backend": "hip"}'),                    # the checkout's build record
                               ("BUILD.json", '\ufeff{"backend": "hip"}'),              # the same record after a BOM editor
                               ("engine-component.json", '{"backend": "hip"}'),         # component install: no BUILD.json at all
                               ("engine-component.json", '\ufeff{"backend": "hip"}')):  # both gaps at once
                for other in ("BUILD.json", "engine-component.json"):
                    p = root / "engine" / other
                    if p.exists():
                        p.unlink()
                (root / "engine" / name).write_text(body, encoding="utf-8")
                with mock.patch.object(B, "ROOT", root), mock.patch.object(
                        B.subprocess, "run", return_value=_t.SimpleNamespace(returncode=0, stdout=self.DEV_OUT)):
                    gpus = B.hip_gpu_list()
                self.assertEqual([g["name"] for g in gpus],
                                 ["AMD Radeon AI PRO R9700", "AMD Radeon RX 6800 XT"], (name, body))     # HIP order kept
                self.assertEqual([g["vram_mib"] for g in gpus], [32665, 16384])                           # the GiB line parsed
            for other in ("BUILD.json", "engine-component.json"):                   # a CUDA build record alone: never probe
                p = root / "engine" / other
                if p.exists():
                    p.unlink()
            (root / "engine" / "BUILD.json").write_text('{"backend": "cuda"}', encoding="utf-8")
            with mock.patch.object(B, "ROOT", root), mock.patch.object(B.subprocess, "run") as run:
                self.assertEqual(B.hip_gpu_list(), [])
                run.assert_not_called()                                                                   # a CUDA engine is never probed
        with tempfile.TemporaryDirectory() as td:                                                         # no engine here at all
            with mock.patch.object(B, "ROOT", Path(td)):
                self.assertEqual(B.hip_gpu_list(), [])

    def test_gpu_info_local_orders_the_cards_as_hip_numbers_them(self):
        """The #325 PC reversed: the display list runs 6800 XT, R9700 while HIP numbers R9700=0, 6800 XT=1.
        The bench's list comes back in HIP order (a config's "gpu" indexes it), each card keeping the driver
        string the display list read for the card HIP names the same way."""
        hip = [{"name": "AMD Radeon AI PRO R9700", "vram_mib": 32665, "driver": None},
               {"name": "AMD Radeon RX 6800 XT", "vram_mib": 16384, "driver": None}]
        tel = types.ModuleType("serve.telemetry")
        tel.windows_amd_cards = lambda: [{"name": "AMD Radeon RX 6800 XT", "vram_bytes": 16384 << 20, "driver": "25.20"},
                                         {"name": "AMD Radeon AI PRO R9700", "vram_bytes": 32665 << 20, "driver": "26.1"}]
        serve_pkg = types.ModuleType("serve")
        serve_pkg.telemetry = tel
        with mock.patch.object(B, "run_cmd", return_value=""), \
             mock.patch.dict(sys.modules, {"serve": serve_pkg, "serve.telemetry": tel}), \
             mock.patch.object(B, "hip_gpu_list", return_value=hip):
            info = B.gpu_info_local()
        self.assertEqual([g["name"] for g in info["gpus"]], ["AMD Radeon AI PRO R9700", "AMD Radeon RX 6800 XT"])
        if os.name == "nt":   # the display list only exists on Windows: there the driver strings ride along re-ordered
            self.assertEqual([g["driver"] for g in info["gpus"]], ["26.1", "25.20"])

    def test_gpu_selection_follows_the_hip_ordinal(self):
        """The #325 config shape: display card 0 runs HIP card 1, recorded as "hip_ordinal"."""
        self.assertEqual(B.gpu_selection({"gpu": 0, "hip_ordinal": 1}), [1])
        self.assertEqual(B.gpu_selection({"gpu": 0, "hip_ordinal": 1}, "0"), [0])      # the bench's own --gpu wins
        self.assertEqual(B.gpu_selection({"gpu": [1, 0], "hip_ordinal": 1}), [1, 0])   # a split: "gpu" already numbers HIP


if __name__ == "__main__":
    unittest.main()
