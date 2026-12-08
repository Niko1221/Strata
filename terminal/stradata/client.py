"""The running server, asked over HTTP: /health, /status (what it does right now: reading the prompt, thinking,
answering, the tokens so far, the speed, the end of the text being streamed), /metrics (the recent requests with their
prompt and decode speeds) and /v1/models.  Standard library only; every call has a short timeout and returns None when
the server does not answer (it binds its port only once the model has loaded)."""
from __future__ import annotations

import json
import urllib.error
import urllib.request


class Client:
    def __init__(self, port: int = 8080, api_key: str = "", host: str = "127.0.0.1"):
        self.base = f"http://{host}:{int(port)}"
        self.api_key = api_key or ""

    def _get(self, path: str, timeout: float = 2.0):
        req = urllib.request.Request(self.base + path, headers={"Accept": "application/json", "User-Agent": "stradata"})
        if self.api_key:
            req.add_header("Authorization", f"Bearer {self.api_key}")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8", errors="replace") or "null")
        except (urllib.error.URLError, OSError, ValueError, TimeoutError):
            return None

    def health(self):
        return self._get("/health")

    def status(self):
        return self._get("/status")

    def metrics(self):
        return self._get("/metrics", timeout=3.0)

    def models(self):
        return self._get("/v1/models")

    def chat_stream(self, messages, *, model: str = "", max_tokens: int = 1024, extra: dict | None = None, timeout: float = 600.0):
        """Yield ("reasoning" | "content" | "usage" | "error", value) from a streamed chat completion."""
        body = {"model": model or "default", "messages": messages, "stream": True, "max_tokens": max_tokens,
                "stream_options": {"include_usage": True}, **(extra or {})}
        req = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(body).encode("utf-8"),
                                     headers={"Content-Type": "application/json", "Accept": "text/event-stream", "User-Agent": "stradata"})
        if self.api_key:
            req.add_header("Authorization", f"Bearer {self.api_key}")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                for raw in resp:
                    line = raw.decode("utf-8", errors="replace").strip()
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        return
                    try:
                        chunk = json.loads(data)
                    except ValueError:
                        continue
                    if chunk.get("usage"):
                        yield "usage", chunk["usage"]
                    for choice in chunk.get("choices") or []:
                        delta = choice.get("delta") or {}
                        if delta.get("reasoning_content"):
                            yield "reasoning", delta["reasoning_content"]
                        if delta.get("content"):
                            yield "content", delta["content"]
        except urllib.error.HTTPError as exc:
            try:
                detail = json.loads(exc.read().decode("utf-8", errors="replace")).get("error", {})
                msg = detail.get("message") if isinstance(detail, dict) else str(detail)
            except (ValueError, OSError):
                msg = str(exc)
            yield "error", f"HTTP {exc.code}: {msg}"
        except (urllib.error.URLError, OSError, TimeoutError) as exc:
            yield "error", str(exc)
