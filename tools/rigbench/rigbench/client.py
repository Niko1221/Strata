"""A small OpenAI-compatible client (standard library only) that times every streamed token."""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.request


class Client:
    def __init__(self, base_url: str, api_key: str | None = None, model: str | None = None, timeout: float = 900):
        self.base = base_url.rstrip("/")
        self.key, self.model, self.timeout = api_key, model, timeout
        self.extra: dict = {}

    def _req(self, path: str, body: dict | None = None) -> urllib.request.Request:
        headers = {"Content-Type": "application/json"}
        if self.key:
            headers["Authorization"] = f"Bearer {self.key}"
        data = json.dumps(body).encode() if body is not None else None
        return urllib.request.Request(self.base + path, data=data, headers=headers, method="POST" if data else "GET")

    def models(self, timeout: float = 10) -> list[dict]:
        with urllib.request.urlopen(self._req("/v1/models"), timeout=timeout) as r:
            return json.loads(r.read()).get("data", [])

    def wait_ready(self, seconds: float, log=print) -> list[dict]:
        deadline, last = time.time() + seconds, ""
        while True:
            try:
                return self.models()
            except Exception as e:  # noqa: BLE001 - any failure means "not ready yet"
                msg = str(e)
                if msg != last:
                    log(f"  waiting for the server: {msg[:120]}")
                    last = msg
            if time.time() > deadline:
                raise TimeoutError(f"the server did not answer /v1/models within {seconds:.0f} s")
            time.sleep(3)

    def chat(self, messages: list[dict], max_tokens: int = 256, temperature: float = 0.0, tools: list | None = None,
             extra: dict | None = None) -> dict:
        """One streamed request. Returns timings, token counts, the text, any tool calls, or an error."""
        body = {"model": self.model, "messages": messages, "max_tokens": max_tokens, "temperature": temperature,
                "stream": True, "stream_options": {"include_usage": True}}
        if tools:
            body["tools"] = tools
        body.update(self.extra)
        body.update(extra or {})
        out = {"ok": False, "ttft": None, "total": None, "prompt_tokens": None, "completion_tokens": None,
               "cached_tokens": None, "content": "", "reasoning": "", "tool_calls": [], "finish_reason": None,
               "chunks": 0, "error": None}
        calls: dict[int, dict] = {}
        t0 = time.perf_counter()
        t_first = t_last = None
        try:
            with urllib.request.urlopen(self._req("/v1/chat/completions", body), timeout=self.timeout) as r:
                for raw in r:
                    line = raw.decode("utf-8", "replace").strip()
                    if not line.startswith("data:"):
                        continue
                    payload = line[5:].strip()
                    if payload == "[DONE]":
                        break
                    ev = json.loads(payload)
                    if ev.get("usage"):
                        u = ev["usage"]
                        out["prompt_tokens"] = u.get("prompt_tokens")
                        out["completion_tokens"] = u.get("completion_tokens")
                        out["cached_tokens"] = (u.get("prompt_tokens_details") or {}).get("cached_tokens")
                    for ch in ev.get("choices") or []:
                        d = ch.get("delta") or {}
                        piece = (d.get("content") or "") + (d.get("reasoning_content") or d.get("reasoning") or "")
                        if piece or d.get("tool_calls"):
                            now = time.perf_counter()
                            t_first = t_first or now
                            t_last = now
                            out["chunks"] += 1
                        out["content"] += d.get("content") or ""
                        out["reasoning"] += d.get("reasoning_content") or d.get("reasoning") or ""
                        for tc in d.get("tool_calls") or []:
                            c = calls.setdefault(tc.get("index", 0), {"name": "", "arguments": ""})
                            fn = tc.get("function") or {}
                            c["name"] += fn.get("name") or ""
                            c["arguments"] += fn.get("arguments") or ""
                        if ch.get("finish_reason"):
                            out["finish_reason"] = ch["finish_reason"]
            out["ok"] = True
        except urllib.error.HTTPError as e:
            out["error"] = f"HTTP {e.code}: {e.read().decode('utf-8', 'replace')[:300]}"
        except Exception as e:  # noqa: BLE001
            out["error"] = f"{type(e).__name__}: {e}"[:300]
        end = time.perf_counter()
        out["total"] = round(end - t0, 4)
        out["tool_calls"] = [calls[i] for i in sorted(calls)]
        if t_first is not None:
            out["ttft"] = round(t_first - t0, 4)
        n = out["completion_tokens"] or out["chunks"]
        if out["completion_tokens"] is None:
            out["completion_tokens_estimated"] = True
        if t_first is not None and t_last and t_last > t_first and n and n > 1:
            out["decode_tps"] = round((n - 1) / (t_last - t_first), 2)
        if out["ttft"] and out["prompt_tokens"]:
            fresh = out["prompt_tokens"] - (out["cached_tokens"] or 0)
            out["prefill_tps"] = round(fresh / out["ttft"], 1)
        return out
