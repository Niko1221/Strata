"""serve/websearch.py - Anthropic's server-side web_search tool (web_search_20250305), executed here against a
SearXNG metasearch engine the same way serve/mcp.py runs MCP tools: the model writes a search call, the server runs
it against a local SearXNG, adds the call and its results to the conversation, and lets the model continue - up to a
bounded number of rounds.

Stdlib only. The engine is a plain SearXNG instance; its JSON API is `GET <base>/search?q=<query>&format=json`,
which answers {"query": ..., "results": [{"title", "url", "content", "engine", ...}, ...]}. A format the engine does
not have enabled, a query with no hits, or an engine that is down each becomes a result the model can read and react
to (an "error:" line, as serve/mcp.py turns a failed MCP call into), never a crash that breaks the reply.

The base URL comes from the argument, else $STRATA_WEBSEARCH_URL, else http://localhost:8890 (the usual SearXNG port).
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request

DEFAULT_URL = "http://localhost:8890"
TOOL_NAME = "web_search"


def tool_definition() -> dict:
    """The web_search tool offered to the model: a real schema, so the model writes a call the output parser can
    read (serve/toolformat.py). Anthropic's own web_search is a schema-less server tool the hosted model runs; here
    the local model runs it, so its query parameter has to be spelled out for the template."""
    return {
        "name": TOOL_NAME,
        "description": ("Search the web for current information - news, facts, documentation, versions, anything "
                        "that may have changed since training or that you are not certain of. Pass one focused "
                        "search query per call."),
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string", "description": "The web search query."}},
            "required": ["query"],
        },
    }


class WebSearch:
    """One SearXNG-backed search backend. A small, total surface: search(query) -> a result dict the caller turns
    into a tool result for the model and into Anthropic web_search blocks for the client."""

    def __init__(self, url: str | None = None, timeout: float = 12.0, max_results: int = 8,
                 max_content_chars: int = 600):
        self.base = (url or os.environ.get("STRATA_WEBSEARCH_URL") or DEFAULT_URL).rstrip("/")
        self.timeout = timeout
        self.max_results = max_results
        self.max_content_chars = max_content_chars

    def _search_url(self, params: dict) -> str:
        return self.base + "/search?" + urllib.parse.urlencode(params)

    def _fetch(self, params: dict) -> dict:
        req = urllib.request.Request(self._search_url(params),
                                     headers={"User-Agent": "strata-websearch (SearXNG client)",
                                              "Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.loads(r.read().decode("utf-8", "replace"))

    def search(self, query: str) -> dict:
        """One search. Returns {"ok", "results", "text", "chars", "ms", "error"}:
          - results: [{"title", "url", "content"}], capped at max_results, content capped at max_content_chars;
          - text: what reaches the model (a numbered list, or an "error:"/"no results" line);
          - ok/error: false + a reason when the engine failed, so the model can retry or answer without it."""
        query = (query or "").strip()
        if not query:
            return {"ok": False, "results": [], "text": "error: empty search query", "chars": 0, "ms": 0,
                    "error": "empty query"}
        t0 = time.time()
        try:
            data = self._fetch({"q": query, "format": "json"})
        except urllib.error.HTTPError as e:
            return {"ok": False, "results": [], "chars": 0, "ms": _ms(t0),
                    "text": f"error: the search engine answered HTTP {e.code} for: {query}", "error": str(e)}
        except Exception as e:                      # URLError (refused/down), timeout, bad JSON
            return {"ok": False, "results": [], "chars": 0, "ms": _ms(t0),
                    "text": f"error: the search failed ({type(e).__name__}): {e}", "error": str(e)}

        results = []
        for item in (data.get("results") if isinstance(data, dict) else None) or []:
            if not isinstance(item, dict):
                continue
            url = (item.get("url") or "").strip()
            if not url:
                continue
            content = " ".join((item.get("content") or "").split())
            if len(content) > self.max_content_chars:
                content = content[: self.max_content_chars].rstrip() + "…"
            results.append({"title": " ".join((item.get("title") or "").split()), "url": url, "content": content})
            if len(results) >= self.max_results:
                break

        if not results:
            return {"ok": True, "results": [], "chars": 0, "ms": _ms(t0),
                    "text": f"no results for: {query}", "error": None}
        lines = [f"{i + 1}. {r['title']}\n   {r['url']}\n   {r['content']}" for i, r in enumerate(results)]
        text = "\n".join(lines)
        return {"ok": True, "results": results, "text": text, "chars": len(text), "ms": _ms(t0), "error": None}


def _ms(t0: float) -> int:
    return int((time.time() - t0) * 1000)


def requested(req) -> dict | None:
    """The web_search tool a request declared as Anthropic's server tool - {"type": "web_search_...", ...} - or None
    when it declared none: the signal that this reply should run server-side search. The converted tool list has
    already lost the type, so this reads the request's own `tools`. Only the `type` marks it: a client tool may
    legally be named web_search too (agent toolsets carry one), and that one the client answers - running it here
    would steal the call and drop the client's own tool plumbing."""
    for t in req.get("tools") or []:
        if isinstance(t, dict) and str(t.get("type", "")).startswith("web_search"):
            return t
    return None