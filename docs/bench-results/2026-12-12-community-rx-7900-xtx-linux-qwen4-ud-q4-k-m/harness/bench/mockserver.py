"""A fake Strata server for dry runs (BENCH_MOCK=1): same endpoints and response shapes, simulated timings,
needle answers, tool calls, context-limit refusals, host-header check. Lets every phase be exercised in minutes
without touching the GPU.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

CPT = 3.3   # chars per token


def ntok(text: str) -> int:
    return max(1, int(len(text) / CPT))


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    max_ctx = 262144
    port = 0
    lock = threading.Lock()

    def log_message(self, *a):
        pass

    def _send(self, code, obj, ctype="application/json"):
        body = (json.dumps(obj) if not isinstance(obj, str) else obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _host_ok(self):
        host = self.headers.get("Host", "")
        return host in (f"127.0.0.1:{self.port}", f"localhost:{self.port}")

    def do_GET(self):
        if self.path == "/health":
            return self._send(200, {"status": "ok", "loaded": True, "max_context": self.max_ctx, "model": "mock", "service": "strata"})
        if self.path == "/v1/models":
            return self._send(200, {"data": [{"id": "qwen4"}]})
        if self.path == "/metrics":
            return self._send(200, "strata_requests_total 1\n", "text/plain")
        if self.path == "/v1/status":
            return self._send(200, {"concurrency": {"serving": 1}})
        return self._send(404, {"error": {"message": "not found"}})

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(n) if n else b""
        if not self._host_ok():
            return self._send(403, {"error": {"message": f"Host '{self.headers.get('Host')}' is not allowed (DNS rebinding protection)"}})
        try:
            req = json.loads(raw)
            assert isinstance(req, dict)
        except Exception:
            return self._send(400, {"error": {"message": "invalid JSON"}})
        anthropic = self.path == "/v1/messages"
        msgs = req.get("messages")
        if not isinstance(msgs, list) or not msgs:
            return self._send(400, {"error": {"message": "messages must be a non-empty list"}})
        mt = req.get("max_tokens", 256)
        if not isinstance(mt, int) or mt < 1:
            return self._send(400, {"error": {"message": "max_tokens must be a positive integer"}})
        text = ""
        for m in msgs:
            c = m.get("content") if isinstance(m, dict) else None
            if isinstance(c, list):
                c = " ".join(p.get("text", "") for p in c if isinstance(p, dict))
            text += (c or "") + "\n"
        pt = ntok(text)
        if pt >= self.max_ctx:
            return self._send(400, {"error": {"type": "invalid_request_error",
                                              "message": f"request exceeds the context window: prompt ({pt} tokens)"}})
        if pt + mt > self.max_ctx:
            return self._send(400, {"error": {"type": "invalid_request_error", "message": "prompt leaves no room to answer"}})
        # answer
        ans = "OK. Mock answer about the text."
        m = re.search(r"vault (\d+)\?", text)
        if m:
            code = re.search(rf"vault {m.group(1)} is ([A-Z]+-[A-Z]+-\d+)", text)
            ans = code.group(1) if code else "unknown"
        if "vaults 11, 22, 33 and 44" in text:
            ans = "\n".join(re.findall(r"vault \d+ is ([A-Z]+-[A-Z]+-\d+)", text))
        tool_calls = None
        if req.get("tools") and any(w in text.lower() for w in ("weather", "disk", "contents", "calculator", "ticket", "gpu")):
            name = ("get_weather" if "weather" in text.lower() else "run_shell" if "disk" in text.lower() or "gpu" in text.lower()
                    else "read_file" if "contents" in text.lower() else "calculator" if "calculator" in text.lower() else "create_ticket")
            tool_calls = [{"id": "call_x", "type": "function", "function": {"name": name, "arguments": json.dumps({"city": "Bengaluru", "command": "df -h", "path": "/etc/hostname", "expression": "1234*5678", "title": "UPS battery test failed", "priority": "high"})}}]
        ct = min(mt, max(1, ntok(ans)) + 5)
        prefill_s = pt / 4_000_000
        decode_s = ct / 2000
        with self.lock:
            time.sleep(prefill_s)
        timings = {"cache_n": 0, "prompt_n": pt, "prompt_ms": prefill_s * 1000, "prompt_per_second": 4000.0,
                   "predicted_n": ct, "predicted_ms": decode_s * 1000, "predicted_per_second": 110.0, "draft_n": ct, "draft_n_accepted": ct // 2}
        usage = {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct,
                 "prompt_tokens_details": {"cached_tokens": 0}, "completion_tokens_details": {"reasoning_tokens": 0}}
        print(f"[strata] done: {ct} tokens in {decode_s:.1f} s (110.0 tok/s) (stop, cancel=False), expert cache 97.0% hit", flush=True)
        if anthropic:
            return self._send(200, {"type": "message", "role": "assistant", "content": [{"type": "text", "text": "READY " + ans}],
                                    "stop_reason": "end_turn", "usage": {"input_tokens": pt, "output_tokens": ct}})
        if req.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Connection", "close")
            self.end_headers()
            try:
                for w in ans.split(" "):
                    ch = {"choices": [{"index": 0, "delta": {"content": w + " "}}]}
                    self.wfile.write(f"data: {json.dumps(ch)}\n\n".encode())
                    self.wfile.flush()
                    time.sleep(0.002)
                if tool_calls:
                    ch = {"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "function": tool_calls[0]["function"]}]}}]}
                    self.wfile.write(f"data: {json.dumps(ch)}\n\n".encode())
                fin = {"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls" if tool_calls else "stop"}],
                       "usage": usage, "timings": timings}
                self.wfile.write(f"data: {json.dumps(fin)}\n\ndata: [DONE]\n\n".encode())
            except (BrokenPipeError, ConnectionResetError):
                pass
            self.close_connection = True
            return
        msg = {"role": "assistant", "content": None if tool_calls else ans, "reasoning_content": "mock thinking"}
        if tool_calls:
            msg["tool_calls"] = tool_calls
        return self._send(200, {"id": "chatcmpl-" + uuid.uuid4().hex[:8], "object": "chat.completion", "model": "mock",
                                "choices": [{"index": 0, "message": msg, "finish_reason": "tool_calls" if tool_calls else "stop"}],
                                "usage": usage, "timings": timings})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--port", type=int, required=True)
    a = ap.parse_args()
    cfg = json.load(open(a.config)) if a.config else {}
    args = cfg.get("args", [])
    if "--max-context" in args:
        H.max_ctx = int(args[args.index("--max-context") + 1])
    if cfg.get("tokenizer", "").startswith("/nonexistent") or "/nonexistent.gguf" in args:
        print("ERROR: the model's tokenizer/model file is missing", flush=True)
        sys.exit(2)
    H.port = a.port
    print("loading the model ...", flush=True)
    time.sleep(0.5)
    print(f"[kv] mock: K/V cache int8\nready: http://127.0.0.1:{a.port}/v1", flush=True)
    ThreadingHTTPServer(("127.0.0.1", a.port), H).serve_forever()


if __name__ == "__main__":
    main()
