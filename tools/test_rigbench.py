"""RigBench end to end against a fake OpenAI-compatible server on this computer: no SSH, no GPU, no model."""
import json
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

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
    assert ui.TOKEN in page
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
