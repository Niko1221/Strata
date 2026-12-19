"""Minimal HTTP client for the OpenAI / Anthropic endpoints of a Strata server (stdlib only).

chat() returns one flat dict with everything measurable from the client side: HTTP status, time to first byte,
time to first token (streaming), total wall time, the server's usage + timings, content, reasoning, tool calls.
"""
from __future__ import annotations

import http.client
import json
import socket
import threading
import time


class Client:
    def __init__(self, port: int, host: str = "127.0.0.1", api_key: str | None = None, timeout: float = 3600):
        self.host, self.port, self.api_key, self.timeout = host, port, api_key, timeout

    def _headers(self, extra: dict | None = None) -> dict:
        h = {"Content-Type": "application/json"}
        if self.api_key:
            h["Authorization"] = f"Bearer {self.api_key}"
        h.update(extra or {})
        return h

    def get(self, path: str, timeout: float = 30, headers: dict | None = None):
        t0 = time.time()
        try:
            c = http.client.HTTPConnection(self.host, self.port, timeout=timeout)
            c.request("GET", path, headers=self._headers(headers))
            r = c.getresponse()
            raw = r.read()
            c.close()
            try:
                body = json.loads(raw)
            except ValueError:
                body = raw.decode(errors="replace")
            return r.status, body, time.time() - t0
        except (OSError, http.client.HTTPException) as e:
            return None, repr(e), time.time() - t0

    def post_raw(self, path: str, body: bytes, headers: dict | None = None, timeout: float | None = None):
        """Send arbitrary bytes (malformed JSON tests). Returns (status, text, wall)."""
        t0 = time.time()
        try:
            c = http.client.HTTPConnection(self.host, self.port, timeout=timeout or self.timeout)
            c.request("POST", path, body=body, headers=self._headers(headers))
            r = c.getresponse()
            txt = r.read().decode(errors="replace")
            c.close()
            return r.status, txt, time.time() - t0
        except (OSError, http.client.HTTPException) as e:
            return None, repr(e), time.time() - t0

    def chat(self, messages: list | None = None, max_tokens: int = 256, temperature: float | None = 0.0,
             stream: bool = False, extra: dict | None = None, path: str = "/v1/chat/completions",
             timeout: float | None = None, cancel_after_tokens: int | None = None, cancel_after_s: float | None = None,
             body: dict | None = None, headers: dict | None = None, model: str = "qwen4") -> dict:
        if body is None:
            body = {"model": model, "messages": messages or [], "max_tokens": max_tokens}
            if temperature is not None:
                body["temperature"] = temperature
            if stream:
                body["stream"] = True
                body["stream_options"] = {"include_usage": True}
            body.update(extra or {})
        payload = json.dumps(body).encode()
        res = {"status": None, "ok": False, "error": None, "stream": bool(body.get("stream")), "request_bytes": len(payload)}
        t0 = time.time()
        conn = None
        timer = None
        try:
            conn = http.client.HTTPConnection(self.host, self.port, timeout=timeout or self.timeout)
            if cancel_after_s:
                # A timer, not a check inside the read loop: during a long prefill no line arrives to check on.
                def _cancel(c=conn):
                    res["cancelled"] = f"after {cancel_after_s}s (timer)"
                    res["cancel_at_s"] = round(time.time() - t0, 3)
                    try:
                        c.sock.shutdown(socket.SHUT_RDWR)
                    except Exception:
                        pass
                timer = threading.Timer(cancel_after_s, _cancel)
                timer.daemon = True
                timer.start()
            conn.request("POST", path, body=payload, headers=self._headers(headers))
            resp = conn.getresponse()
            res["status"] = resp.status
            res["ttfb_s"] = round(time.time() - t0, 4)
            if body.get("stream") and resp.status == 200:
                self._read_stream(resp, res, t0, cancel_after_tokens, cancel_after_s, conn)
            else:
                raw = resp.read()
                res["response_bytes"] = len(raw)
                try:
                    data = json.loads(raw)
                except ValueError:
                    data = {"_raw": raw.decode(errors="replace")[:4000]}
                self._absorb_full(data, res)
        except (socket.timeout, TimeoutError) as e:
            res["error"] = f"timeout: {e!r}"
        except (OSError, http.client.HTTPException) as e:
            res["error"] = f"{type(e).__name__}: {e}"
        finally:
            if timer:
                timer.cancel()
            if conn:
                try:
                    conn.close()
                except Exception:
                    pass
        res["wall_s"] = round(time.time() - t0, 4)
        res["ok"] = res["status"] == 200 and not res.get("error") and not res.get("api_error") and not res.get("cancelled")
        self._derive(res)
        return res

    # ---- response parsing ----------------------------------------------------------------------------------
    @staticmethod
    def _absorb_full(data: dict, res: dict) -> None:
        if not isinstance(data, dict):
            res["api_error"] = str(data)[:2000]
            return
        if "error" in data:
            res["api_error"] = data["error"]
        res["usage"] = data.get("usage")
        res["timings"] = data.get("timings")
        res["model"] = data.get("model")
        if "choices" in data and data["choices"]:
            ch = data["choices"][0]
            msg = ch.get("message") or {}
            res["finish_reason"] = ch.get("finish_reason")
            res["content"] = msg.get("content")
            res["reasoning"] = msg.get("reasoning_content")
            res["tool_calls"] = msg.get("tool_calls")
        elif data.get("type") == "message":   # Anthropic /v1/messages
            res["finish_reason"] = data.get("stop_reason")
            texts, thinking, tools = [], [], []
            for blk in data.get("content", []):
                if blk.get("type") == "text":
                    texts.append(blk.get("text", ""))
                elif blk.get("type") == "thinking":
                    thinking.append(blk.get("thinking", ""))
                elif blk.get("type") == "tool_use":
                    tools.append(blk)
            res["content"] = "".join(texts)
            res["reasoning"] = "".join(thinking) or None
            res["tool_calls"] = tools or None
        elif "_raw" in data:
            res["api_error"] = data["_raw"]

    @staticmethod
    def _read_stream(resp, res: dict, t0: float, cancel_tokens, cancel_s, conn) -> None:
        content, reasoning, tool_parts = [], [], {}
        n_chunks, n_tok_events = 0, 0
        res["ttft_s"] = None
        res["ttft_content_s"] = None
        token_times = []
        while True:
            line = resp.fp.readline()
            if not line:
                break
            line = line.strip()
            if not line or not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            n_chunks += 1
            try:
                obj = json.loads(data)
            except ValueError:
                continue
            if "error" in obj:
                res["api_error"] = obj["error"]
            if obj.get("usage"):
                res["usage"] = obj["usage"]
            if obj.get("timings"):
                res["timings"] = obj["timings"]
            for ch in obj.get("choices") or []:
                d = ch.get("delta") or {}
                got = False
                if d.get("content"):
                    content.append(d["content"])
                    got = True
                    if res["ttft_content_s"] is None:
                        res["ttft_content_s"] = round(time.time() - t0, 4)
                if d.get("reasoning_content"):
                    reasoning.append(d["reasoning_content"])
                    got = True
                for tc in d.get("tool_calls") or []:
                    idx = tc.get("index", 0)
                    part = tool_parts.setdefault(idx, {"name": "", "arguments": ""})
                    fn = tc.get("function") or {}
                    part["name"] += fn.get("name") or ""
                    part["arguments"] += fn.get("arguments") or ""
                    got = True
                if got:
                    n_tok_events += 1
                    tnow = time.time()
                    token_times.append(tnow)
                    if res["ttft_s"] is None:
                        res["ttft_s"] = round(tnow - t0, 4)
                if ch.get("finish_reason"):
                    res["finish_reason"] = ch["finish_reason"]
            if cancel_tokens and n_tok_events >= cancel_tokens:
                res["cancelled"] = f"after {n_tok_events} token events"
                break
        if res.get("cancelled"):
            try:
                conn.sock.shutdown(socket.SHUT_RDWR)
            except Exception:
                pass
        res["content"] = "".join(content)
        res["reasoning"] = "".join(reasoning) or None
        res["tool_calls"] = [{"function": v} for _, v in sorted(tool_parts.items())] or None
        res["stream_chunks"] = n_chunks
        res["stream_token_events"] = n_tok_events
        if len(token_times) >= 3:
            gaps = sorted(token_times[i] - token_times[i - 1] for i in range(1, len(token_times)))
            res["stream_gap_p50_ms"] = round(gaps[len(gaps) // 2] * 1000, 2)
            res["stream_gap_p95_ms"] = round(gaps[int(len(gaps) * 0.95) - 1] * 1000, 2)
            res["stream_gap_max_ms"] = round(gaps[-1] * 1000, 2)
            span = token_times[-1] - token_times[0]
            res["stream_events_per_s"] = round((len(token_times) - 1) / span, 2) if span > 0 else None

    @staticmethod
    def _derive(res: dict) -> None:
        u = res.get("usage") or {}
        t = res.get("timings") or {}
        res["prompt_tokens"] = u.get("prompt_tokens") or u.get("input_tokens")
        res["completion_tokens"] = u.get("completion_tokens") or u.get("output_tokens")
        res["reasoning_tokens"] = ((u.get("completion_tokens_details") or {}).get("reasoning_tokens"))
        res["cached_tokens"] = ((u.get("prompt_tokens_details") or {}).get("cached_tokens"))
        for k in ("cache_n", "prompt_n", "prompt_ms", "prompt_per_second", "predicted_n", "predicted_ms",
                  "predicted_per_second", "draft_n", "draft_n_accepted"):
            if k in t:
                res[f"t_{k}"] = t[k]
        if t.get("draft_n"):
            res["draft_accept_rate"] = round(t.get("draft_n_accepted", 0) / t["draft_n"], 4)
        if res.get("completion_tokens") and res.get("wall_s"):
            res["e2e_tok_s"] = round(res["completion_tokens"] / res["wall_s"], 2)
