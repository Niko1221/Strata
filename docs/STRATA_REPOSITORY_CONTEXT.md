# Strata repository-context tool loop

This is an opt-in, client-side tool loop for the local Strata OpenAI-compatible
API. It does not change or restart the qualified Qwen4 service. The current
X-Wing service starts with the offline flag, which intentionally disables MCP
subprocesses; this harness supplies a normal OpenAI function-tool definition
in each chat-completions request and executes the returned call in the client.

## Run

From the Strata checkout on X-Wing:

    python3 terminal/tools/strata_graph_agent.py --enable-repository-context "Investigate recent trace references to terminal/serve/server.py"

The API must be on loopback at 127.0.0.1:1234. The model ID is discovered
from /v1/models unless --model is supplied. The only exposed tool is
repository_context; it accepts one to eight exact path literals, a
discovery profile, and bounded page/depth/node budgets.

## Data path

1. Qwen4 receives the tool schema through /v1/chat/completions.
2. If it calls repository_context, the client validates the arguments.
3. The client sends only those path literals and bounded options over SSH to
   x1-370, using the existing pinned x1-370 host-key alias and strict
   host-key checking.
4. The x1 bridge collects Git metadata from three explicitly allowlisted
   worktrees, creates a private single-request ledger, and queries the
   redacted OpenCode search index.
5. The bridge deletes the temporary ledger and returns bounded graph metadata.
6. The client adds the result as a tool message and asks Strata to finish.

No raw prompt is sent to x1. No source-file contents are returned. The
result contains session/span anchors, recorded project context, repository
observations, retrieval receipts and explicit evidence limitations. It
cannot prove file modifications, dependencies, execution causality,
historical repository identity or archive completeness.

## Authorization and safety

The enable-repository-context flag is required; without it the harness refuses
to run. The harness injects the fixed local acknowledgement only after
that explicit opt-in. SSH uses batch mode and strict host-key verification.
The remote bridge accepts a fixed JSON schema and fixed worktree allowlist.
It does not invoke a shell, perform Git network operations, or write the
production graph or search index. The temporary ledger is deleted after
each call. Tool results are capped at 16,000 characters and parallel calls
are rejected.

The existing production entity-mentions projection is not yet initialized,
so the current index uses a read-only legacy FTS fallback. Each retrieval
receipt reports its projection mode. The archive remains explicitly partial
from the tools perspective.

The harness performs a preflight against /v1/status and refuses to submit a
model request unless the model is loaded and the server reports exactly zero
in-flight requests. This is a point-in-time guard, not a reservation against
another client racing to use the endpoint. The standalone CLI is one execution path. A stdio MCP adapter exposes the same read-only tool to configured Hermes and OpenCode clients; it does not enable MCP inside the Strata engine or its web UI.

## Validation status

The command python3 -m unittest terminal.tools.test_strata_graph_agent now
exercises the tool schema, loopback restriction, mock tool-call/result round
trip, actual HTTP wire round trip against a local test server, explicit opt-in,
busy preflight, parallel-call rejection and pinned SSH invocation without
inference. The real SSH bridge has also been qualified separately from
X-Wing. A live Qwen4 tool-call benchmark is still pending; do not inject one
while the shared inference endpoint is busy.

## Hermes and OpenCode MCP clients

The same repository lookup is available as a stdio MCP server at
terminal/tools/strata_repository_context_mcp.py. It uses the Hermes MCP SDK
already installed in the Hermes virtual environment and delegates to the
same validated x1 bridge. It performs no model inference itself.

The X-Wing Hermes config now contains an enabled
strata-repository-context entry under mcp_servers. The OpenCode global
opencode.jsonc now contains mcp.servers.strata-repository-context with a
local command, explicit STRATA_REPOSITORY_CONTEXT_ENABLE=1 environment
setting, and codemode=false so the tool is exposed directly.

Both clients have been checked without an inference request:

- hermes mcp list reports the server enabled.
- hermes mcp test strata-repository-context connects and discovers one tool.
- opencode mcp list reports strata-repository-context connected.
- A direct MCP SDK stdio client invoked repository_context against the live
  x1 bridge and received one page, eight bounded graph nodes, and
  archive_complete=false.

Backups of both user config files were made before editing. The standalone
Strata graph-agent CLI remains available for direct OpenAI-compatible
tool-loop experiments. The OpenCode and Hermes MCP integrations let those
agent harnesses call the same graph tool when Strata Qwen4 is selected as
their model; they do not cause the Strata server itself to spawn MCP tools.

The Hermes primary model route is explicitly set to custom:strata-xwing
rather than the generic lmstudio provider alias. Runtime resolution was
checked and returned provider=custom with the expected loopback Strata
endpoint and the named strata-xwing provider identity. The default model
remains strata/qwen4-35b-a3b-compact at a 65,536-token context limit.

## Benchmark instrumentation

Programmatic calls to run_agent now return per-round model latency and
reported token usage, plus per-tool retrieval latency, requested literals,
page budget, projection mode, graph-node count, native trace-anchor count,
and remaining frontier. Aggregate prompt/completion/total tokens are summed
across the tool loop when the server reports usage. Missing usage stays null;
it is not estimated or fabricated. These fields support later fixed-context
versus graph-retrieval comparisons without retaining raw prompts or full
tool payloads.

OpenCode's live model catalog was queried after the config edit and lists
strata-xwing/strata/qwen4-35b-a3b-compact. No inference request was sent by
that catalog check. Hermes runtime resolution likewise confirms the named
custom provider and endpoint without submitting a completion.
