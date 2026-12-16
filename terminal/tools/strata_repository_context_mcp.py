#!/usr/bin/env python3
"""Opt-in stdio MCP server exposing bounded, redacted Trace Explorer context.

This server is intended for client-side agents such as Hermes and OpenCode.
It does not run inference and does not enable MCP inside the Strata engine.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Literal

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from strata_graph_agent import (  # noqa: E402
    GraphAgentError,
    call_repository_bridge,
    compact_context,
    validate_tool_args,
)

try:
    from mcp.server.fastmcp import FastMCP
except ImportError as exc:  # pragma: no cover - deployment guard
    sys.stderr.write("strata repository MCP requires the Hermes MCP SDK\n")
    raise SystemExit(2) from exc


mcp = FastMCP(
    "strata-repository-context",
    instructions=(
        "Read-only engineering evidence lookup backed by Trace Explorer on x1-370. "
        "Use exact file-path literals when historical trace context materially helps. "
        "The result is redacted discovery metadata, not proof of edits, dependencies, "
        "causality, historical identity, or archive completeness. Never claim otherwise."
    ),
    log_level="WARNING",
)


@mcp.tool()
def repository_context(
    literals: list[str],
    profile: Literal["discovery", "scope_only"] = "discovery",
    depth: int = 3,
    node_limit: int = 32,
    page_budget: int = 4,
) -> str:
    """Retrieve bounded, redacted trace context for exact repository file paths.

    Use for questions about prior engineering work, changes, tests, or investigations
    involving named source files. Provide one to eight exact path literals from the
    question. Returns native session/span anchors and observed repository context;
    it does not return file contents or prove that a file was changed.
    """
    if os.environ.get("STRATA_REPOSITORY_CONTEXT_ENABLE") != "1":
        return json.dumps({
            "schema": "strata-repository-context-error.v1",
            "error": "explicit opt-in missing; enable STRATA_REPOSITORY_CONTEXT_ENABLE=1",
        })
    try:
        args = validate_tool_args({
            "literals": literals,
            "profile": profile,
            "depth": depth,
            "node_limit": node_limit,
            "page_budget": page_budget,
        })
        result = call_repository_bridge(args)
        return compact_context(result)
    except (GraphAgentError, OSError, ValueError, TypeError):
        return json.dumps({
            "schema": "strata-repository-context-error.v1",
            "error": "repository context unavailable or arguments invalid",
        })


if __name__ == "__main__":
    if os.environ.get("STRATA_REPOSITORY_CONTEXT_ENABLE") != "1":
        sys.stderr.write(
            "Refusing to start: set STRATA_REPOSITORY_CONTEXT_ENABLE=1 in the agent config.\n"
        )
        raise SystemExit(2)
    mcp.run(transport="stdio")
