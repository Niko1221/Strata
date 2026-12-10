"""RigBench end to end against a fake OpenAI-compatible server on this computer: no SSH, no GPU, no model."""
import json
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent / "rigbench"))

from rigbench import charts, cli, config, report, runner, suites  # noqa: E402
from rigbench.client import Client  # noqa: E402


def answer(messages, tools, body):
    last = messages[-1]["content"] or ""
    if messages[-1]["role"] == "tool":
        return "It is -7 degrees and snowing in Oslo.", None
    if tools and "Paris" in last:
        return "", {"name": "get_weather", "arguments": json.dumps({"city": "Paris", "unit": "celsius"})}
    if tools and "98765" in last:
        return "", {"name": "calculator", "arguments": json.dumps({"expression": "98765*4321"})}
    if "passcode" in last:
        import re
        return re.search(r"vault is (\d{6})", last).group(1), None
    if "17 * 23" in last:
        return "The answer is 403", None
    if "three lines" in last:
        return "- apple\n- pear\n- plum", None
    if "prime" in last:
        return "[2, 3, 5, 7, 11]", None
    if "is_palindrome" in last:
        return ("```python\nimport re\ndef is_palindrome(s):\n    t = re.sub(r'[^a-z0-9]', '', s.lower())\n"
                "    return t == t[::-1]\n```"), None
    return "word " * 20, None


class Fake(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        data = json.dumps({"data": [{"id": "fake-model", "max_model_len": 20000}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        text, call = answer(body["messages"], body.get("tools"), body)
        prompt_tokens = sum(len(m["content"] or "") for m in body["messages"]) // 4
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()

        def ev(obj):
            self.wfile.write(b"data: " + json.dumps(obj).encode() + b"\n\n")
            self.wfile.flush()

        time.sleep(0.01)
        ev({"choices": [{"delta": {"reasoning_content": "hm"}}]})
        pieces = [text[i:i + 4] for i in range(0, len(text), 4)]
        for p in pieces:
            ev({"choices": [{"delta": {"content": p}}]})
            time.sleep(0.001)
        if call:
            ev({"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"name": call["name"],
                                                                                 "arguments": call["arguments"]}}]}}]})
        ev({"choices": [{"delta": {}, "finish_reason": "tool_calls" if call else "stop"}]})
        ev({"choices": [], "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": len(pieces) + 1}})
        self.wfile.write(b"data: [DONE]\n\n")


def fake_server():
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd


def test_client_stream():
    httpd = fake_server()
    c = Client(f"http://127.0.0.1:{httpd.server_port}", model="fake-model")
    r = c.chat([{"role": "user", "content": "What is 17 * 23 + 144 / 12?"}])
    assert r["ok"] and r["content"] == "The answer is 403" and r["reasoning"] == "hm"
    assert r["ttft"] > 0 and r["prompt_tokens"] > 0 and r["decode_tps"] > 0
    r = c.chat([{"role": "user", "content": "weather in Paris"}], tools=[suites.WEATHER])
    assert r["tool_calls"][0]["name"] == "get_weather"
    httpd.shutdown()


def test_graders():
    assert suites.last_number("so 1,234.") == 1234
    assert suites.extract_json("```json\n{\"a\": 1}\n```") == {"a": 1}
    ok, _ = suites.run_code("def f():\n    return 2", "assert f() == 2")
    assert ok
    ok, _ = suites.run_code("while True: pass", "", timeout=1)
    assert not ok
    assert charts.nice_ticks(0, 97)[-1] >= 97


def test_full_run(tmp_path):
    httpd = fake_server()
    cfg = {"runs_dir": str(tmp_path), "profiles": {"here": {"ssh": None, "servers": {
        "fake": {"engine": "other", "port": httpd.server_port, "start": None, "stop": None}}}}}
    ns = cli.build_settings(type("A", (), dict(thinking="default", timeout=60, quick=False, allow_code_exec=True,
                                              cap_tokens=256, lengths="512,2k", repeats=1, gen=32, levels="1,3",
                                              needle_lengths="2k,32k", max_context=None))())
    lines = []
    out = runner.run(cfg, "here", "fake", ["speed", "concurrency", "needle", "capability"], ns, "test",
                     log=lines.append)
    run = json.loads((out / "run.json").read_text())
    assert not run["errors"], run["errors"]
    assert run["model"]["id"] == "fake-model"
    assert [r["target"] for r in run["suites"]["speed"]["summary"]] == [512, 2048]
    assert run["suites"]["concurrency"]["summary"][1]["ok"] == 3
    assert run["suites"]["needle"]["score"] == {"passed": 3, "total": 3}  # 32K skipped: context 20000
    caps = {r["id"]: r["passed"] for r in run["suites"]["capability"]["results"]}
    assert caps["tool-call"] and caps["tool-select"] and caps["tool-result"] and caps["math-2"]
    assert caps["json-2"] and caps["if-bullets"] and caps["code-palindrome"] and not caps["code-roman"]
    html = (out / "report.html").read_text()
    assert "<svg" in html and "Capability" in html and "fake-model" in html
    assert (out / "README.md").exists() and (out / "requests.csv").exists()
    cmp = report.compare([out, out], tmp_path / "c.html")
    assert "<svg" in cmp.read_text()
    httpd.shutdown()


def test_ui_guard(tmp_path):
    from rigbench import ui
    cfgp = tmp_path / "config.json"
    config.save({"runs_dir": str(tmp_path / "runs"), "profiles": {"x": {"ssh": None, "servers": {}}}}, cfgp)
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), ui.make_handler(cfgp, 0))
    port = httpd.server_port
    httpd.RequestHandlerClass = ui.make_handler(cfgp, port)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{port}"
    page = urllib.request.urlopen(base + "/").read().decode()
    assert ui.TOKEN in page and "__TOKEN__" not in page
    try:
        urllib.request.urlopen(base + "/api/state")
        raise AssertionError("no token accepted")
    except urllib.error.HTTPError as e:
        assert e.code == 403
    req = urllib.request.Request(base + "/api/state", headers={"X-Token": ui.TOKEN})
    assert "profiles" in json.loads(urllib.request.urlopen(req).read())["config"]
    req = urllib.request.Request(base + "/runs/../config.json", headers={})
    try:
        urllib.request.urlopen(req)
        raise AssertionError("path escaped")
    except urllib.error.HTTPError as e:
        assert e.code in (403, 404)
    httpd.shutdown()


@pytest.mark.skipif(not sys.platform.startswith("linux"),
                    reason="this computer stands in for the server, whose commands (du -sb, df -Pk, tar) are Linux's; "
                           "the Linux job runs it")
def test_models_scan_copy_and_run(tmp_path, monkeypatch):
    from rigbench import models
    monkeypatch.setattr(models, "LIBRARY", tmp_path / "library.json")
    share = tmp_path / "share"
    (share / "qwen").mkdir(parents=True)
    for i in (1, 2):
        (share / "qwen" / f"Qwen-Test-UD-Q4_K_XL-0000{i}-of-00002.gguf").write_bytes(b"x" * 5000)
    (share / "qwen" / "mmproj-F16.gguf").write_bytes(b"m" * 100)
    (share / "hf" / "Small-Model-FP8").mkdir(parents=True)
    (share / "hf" / "Small-Model-FP8" / "config.json").write_text("{}")
    (share / "hf" / "Small-Model-FP8" / "model.safetensors").write_bytes(b"s" * 3000)
    store = tmp_path / "server-models"
    httpd = fake_server()
    started = tmp_path / "started.txt"
    prof = {"ssh": None, "model_store": str(store),
            "model_sources": [{"name": "share", "where": "this", "path": str(share)}],
            "servers": {"fake": {"engine": "other", "port": httpd.server_port,
                                 "start": f"echo {{model}} > {started}", "stop": "true"}}}
    cfg = config.normalize({"runs_dir": str(tmp_path / "runs"), "profiles": {"here": prof}})
    entry = models.scan(cfg, prof, prof["model_sources"][0])
    assert entry["error"] is None
    byname = {m["name"]: m for m in models.library(prof)}
    gguf, hf = byname["Qwen-Test-UD-Q4_K_XL"], byname["Small-Model-FP8"]
    assert gguf["parts"] == 2 and gguf["vision"] and gguf["size"] == 10100 and gguf["quant"] == "UD-Q4_K_XL"
    assert hf["format"] == "Safetensors" and hf["quant"] == "FP8"
    assert models.on_server(cfg, prof, [gguf, hf]) == {}
    progress = []
    path = models.copy_to_server(cfg, prof, gguf, log=lambda m: None, progress=progress.append)
    assert path == f"{store}/Qwen-Test-UD-Q4_K_XL/Qwen-Test-UD-Q4_K_XL-00001-of-00002.gguf"
    assert sorted(p.name for p in (store / "Qwen-Test-UD-Q4_K_XL").iterdir()) == [
        "Qwen-Test-UD-Q4_K_XL-00001-of-00002.gguf", "Qwen-Test-UD-Q4_K_XL-00002-of-00002.gguf", "mmproj-F16.gguf"]
    assert not any(p.name.endswith(".partial") for p in store.iterdir())
    assert gguf["id"] in models.on_server(cfg, prof, [gguf, hf])
    # a run with a library model that is not on the server yet: copied, then the start command gets its path
    out = runner.run(cfg, "here", "fake", ["capability"], {"capability": {"max_tokens": 64}}, "lib", start=True,
                     model_id=hf["id"], log=lambda m: None)
    run = json.loads((out / "run.json").read_text())
    assert run["model_file"]["server_path"] == f"{store}/Small-Model-FP8"
    assert (store / "Small-Model-FP8" / "model.safetensors").stat().st_size == 3000
    assert started.read_text().strip() == f"{store}/Small-Model-FP8"
    httpd.shutdown()


def test_browse_and_static(tmp_path):
    from rigbench import models, ui
    (tmp_path / "a").mkdir()
    (tmp_path / "x.gguf").write_bytes(b"1")
    res = models.walker({}, {"ssh": None}, "this", "browse", str(tmp_path))
    assert res["dirs"] == ["a"] and res["model_files"] == 1
    assert models.walker({}, {"ssh": None}, "this", "roots", "")["roots"]
    cfgp = tmp_path / "config.json"
    config.save({"runs_dir": str(tmp_path / "runs"), "profiles": {"x": {"ssh": None, "servers": {}}}}, cfgp)
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), ui.make_handler(cfgp, 0))
    httpd.RequestHandlerClass = ui.make_handler(cfgp, httpd.server_port)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_port}"
    assert b"function renderLib" in urllib.request.urlopen(base + "/static/app.js").read()
    for bad in ("/static/../ui.py", "/static/%2e%2e/ui.py"):
        try:
            urllib.request.urlopen(base + bad)
            raise AssertionError("escaped the web folder")
        except urllib.error.HTTPError as e:
            assert e.code == 404
    httpd.shutdown()


def test_connect_parsing_and_programs():
    from rigbench import connect
    df = ["/dev/nvme0n1p2 1921724696 210000000 1613000000 12% /", "/dev/nvme1n1p1 3844000000 100 3800000000 1% /data",
          "/dev/nvme0n1p1 1000000 1000 999000 1% /boot/efi"]
    ds = connect.disks(df, "/home/sean")
    assert [d["mount"] for d in ds] == ["/data", "/"] and ds[0]["nvme"] and ds[1]["home"]
    assert connect.suggest_store(ds) == "/data/models"
    assert connect.suggest_store(ds[1:]) == "~/models"
    assert connect.explain("ssh: Could not resolve hostname x")[0] == "address"
    assert connect.explain("user@h: Permission denied (publickey,password).")[0] == "signin"
    info = {"gpus": [{"index": 0, "name": "NVIDIA GeForce RTX 5070 Ti"}, {"index": 1, "name": "NVIDIA GeForce RTX 5070 Ti"}],
            "cpu": "AMD Ryzen 5 9600X 6-Core Processor", "ram_gb": 62,
            "programs": {"vllm": "/home/s/venv/bin/vllm", "llama.cpp": None, "strata": "/home/s/.local/bin/strata"}}
    progs = connect.programs(info)
    assert "--tensor-parallel-size 2" in progs["vLLM"]["start"] and "{model}" in progs["vLLM"]["start"]
    assert "--gpu 0,1" in progs["Strata"]["start"] and "llama.cpp" not in progs
    assert connect.describe(info) == "2x RTX 5070 Ti, AMD Ryzen 5 9600X, 62 GB RAM"


def test_askpass_and_vault():
    import subprocess as sp
    from rigbench import remote, vault
    secret = "pa'ss $x\"!"
    p = sp.run([remote.askpass_program(), "Password:"], env=remote.askpass_env(secret), capture_output=True, text=True)
    assert p.stdout.rstrip("\r\n") == secret
    ssh = {"host": "h", "user": "u", "port": 22, "auth": "password"}
    assert remote.Remote(ssh).missing_secret
    vault.put(ssh, "pw", remember=False)
    r = remote.Remote(ssh)
    assert r.env["RIGBENCH_PW"] == "pw" and "BatchMode=no" in r._opts()
    assert "BatchMode=yes" in remote.Remote({"host": "h"})._opts()
    vault.forget(ssh)


def test_blank_settings_state(tmp_path):
    from rigbench import ui
    httpd, url = ui.make_server(tmp_path / "config.json", 0)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    req = urllib.request.Request(url + "api/state", headers={"X-Token": ui.TOKEN})
    state = json.loads(urllib.request.urlopen(req).read())
    assert state["config"]["profiles"] == {} and "vault" in state
    httpd.shutdown()
