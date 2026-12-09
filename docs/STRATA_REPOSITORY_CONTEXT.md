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

## Controlled benchmark protocol

The benchmark dataset at benchmarks/strata_graph_eval_v1.jsonl contains seven
engineering-history cases across provider resolution, MCP tooling, gateway
session routing, delegation, model selection and a deliberately missing-path
negative control. Each case carries exact path literals and a human-review
rubric.

Run one case per process, so admission is checked for each inference and no
batch can flood a shared endpoint:

    python3 terminal/tools/strata_graph_benchmark.py --case-id provider-resolution --mode no_context --output /tmp/strata-eval.jsonl
    python3 terminal/tools/strata_graph_benchmark.py --case-id provider-resolution --mode fixed_context --enable-repository-context --output /tmp/strata-eval.jsonl
    python3 terminal/tools/strata_graph_benchmark.py --case-id provider-resolution --mode adaptive --enable-repository-context --output /tmp/strata-eval.jsonl

The three arms are:
- no_context: same prompt, no graph retrieval and no tools.
- fixed_context: one bounded retrieval is performed before inference and
  inserted as static context; no tools are exposed to the model.
- adaptive: Qwen4 receives the repository tool and decides when to retrieve
  context through the existing bounded tool loop.

The fixed-context arm rechecks /v1/status after retrieval and refuses to
submit if another request entered the endpoint. The adaptive arm retains its
existing zero-in-flight preflight. All arms use temperature zero and the
same completion budget by default. Results store the prompt hash, exact
literals, retrieval budget, answer, token usage, latency and tool metrics;
the prompt itself is not duplicated into the result ledger. A held admission or fixed-context retrieval is also recorded as a held case with no fabricated answer or inference metrics.

After collecting all arms, summarize measured cost and retrieval volume:

    python3 terminal/tools/summarize_strata_graph_benchmark.py /tmp/strata-eval.jsonl

The summary deliberately does not score answer quality. Use each case's
rubric for blinded human review of factual correctness, evidence precision,
source/session cardinality, uncertainty handling and hallucination control.
Do not interpret lower token count as better if correctness or evidence
coverage regresses.


## Live retrieval coverage probe — December 8

A read-only probe against the current x1-370 trace index established:

- hermes_cli/runtime_provider.py alone has no automatic native trace seed.
- hermes_cli/model_switch.py, tui_gateway/server.py, tools/mcp_tool.py and
  tools/delegate_tool.py each resolve at least one native trace anchor.
- Pairing model_switch.py first with runtime_provider.py second succeeds,
  but returns only one trace anchor across two retrieval pages. The model
  must not imply that both paths were independently observed.
- docs/deployment_runbook.md returned eight traversal nodes: six
  NativeTraceAnchor nodes, one ObservedGitWorktree and one ObservedGitStorage.
  The six anchors had six distinct session IDs but one repeated source_identity.
  This is six sessions, not six independent source identities.
- The projection is still read_only_legacy_fts_fallback; the page receipt is
  not authenticated, independent host attestation is false, and archive
  completeness remains false.

The provenance-cardinality case captures this distinction. These counts are
a dated observation, not hard-coded expected output; future runs must derive
them from the returned nodes and receipts.

## Structured no-anchor behavior

The x1 bridge now maps the specific Rust outcome
"no native trace anchor available for automatic seed" into a typed
repository-adaptive-context.v1 result with retrieval_status=no_native_trace_anchor.
The result carries the requested literals, zero returned traversal nodes,
unknown page counts, explicit archive/identity/causality limitations, and a
note that absence of a seed is not proof of absent history. Unknown page
counts remain null rather than being fabricated as zero.

The MCP adapter and Strata graph-agent compact result preserve this status
and note. Qwen4 can now distinguish an empty/held seed attempt from a broken
bridge or an unavailable service. The positive docs/deployment_runbook.md
retrieval remains unchanged: one page, eight nodes and six native trace
anchors. The negative runtime_provider.py path now returns the typed
no-anchor result instead of a generic tool failure.

The x1 bridge's focused tests pass 2/2. The combined Strata graph-agent and
benchmark suite passes 23/23. These are protocol and retrieval checks only;
no live Qwen4 inference benchmark has been run while X-Wing is busy.

## Benchmark evidence snapshots and blinded review

Each fixed/adaptive graph tool event now stores the exact compact, redacted
context string passed to Qwen4, together with its SHA-256 digest. This is
metadata only: it contains the allow-listed trace/worktree/storage properties,
not source file contents. The review exporter verifies both the prompt hash
against the canonical dataset and each context snapshot digest/schema.

Create a condition-label-blinded review packet after collecting results:

    python3 terminal/tools/prepare_strata_graph_review.py --results /tmp/strata-eval.jsonl --review-output /tmp/strata-review.jsonl --key-output /tmp/strata-review-key.json

Keep the key file separate from the reviewer. Packets omit mode and model
labels but include the evidence actually supplied; therefore the evidence
itself may reveal whether context was supplied. This is condition-label
blinding, not guaranteed reviewer blindness. Held runs are excluded rather
than presented as answers.

The summary now includes per-case/per-mode cost and retrieval statistics as
well as mode-wide totals. It still does not score answer quality; use the
review rubric for that.

## First live Qwen4 provenance-cardinality comparison — December 8

One run per arm on X-Wing's strata/qwen4-35b-a3b-compact, temperature zero,
768-token completion budget:

| Arm | Prompt tokens | Completion tokens | Total | Model latency | Result |
|---|---:|---:|---:|---:|---|
| No context | 139 | 538 | 677 | 14.23 s | Incorrect |
| Fixed context | 3,823 | 743 | 4,566 | 27.47 s | Correct |
| Adaptive | 4,893 | 822 | 5,715 | 31.61 s | Correct |

The no-context answer invented three sessions, three source identities, two
worktrees and two storage nodes. The live graph result contained six distinct
sessions, one repeated source identity, one observed worktree and one storage
node. Both graph-enabled arms returned the correct cardinalities and retained
the explicit provenance/archive caveats.

Adaptive used one tool round and one retrieval page. Fixed context used one
bounded retrieval page before inference. On this case, adaptive cost 1,149
more total tokens (25.2%) and about 4.1 seconds more model latency than fixed
context. This is one case and one trial per arm, not a general performance
conclusion. The next qualification step is the remaining six cases and
repeated trials, with human rubric review of all answers.

The adaptive agent now rechecks both endpoint idleness and the loaded model
catalog before every model round, including after a graph tool call. If another
request enters while graph retrieval is running, the agent holds instead of
overlapping that request.

For a resumable full corpus run, use the sequential suite runner:

    python3 terminal/tools/run_strata_graph_suite.py --output /tmp/strata-eval.jsonl --model strata/qwen4-35b-a3b-compact

It skips completed case/mode pairs for the selected model, rotates arm order
across cases, waits for zero in-flight requests, confirms the loaded model
identity and checks for other strata_bench.py processes before each run. This
prevents starting in the idle gap between requests from another benchmark. A
held attempt is retained in the ledger and retried;
a case that remains held stops the suite instead of silently marking the
benchmark complete.

## Per-literal attribution contract — December 8

The x1 Trace Explorer now returns three additional fields:
- requested_literals: the exact path literals submitted.
- resolved_seed_literal: the first literal page that supplied the automatic
  traversal seed. This identifies seed selection only; it does not prove the
  file was executed or modified.
- literal_resolution: one row per literal, with pages, returned records,
  exact scoped-file candidates, observed-worktree path matches, project
  context matches and the individual session/span anchors.

The statuses are intentionally distinct:
- no_anchor_match: a page was queried but returned no anchor records.
- session_anchor_match_without_path_attribution: one or more session/span
  records mention the literal, but no exact ScopedFileCandidate path was
  resolved.
- scoped_file_candidate_observed: an exact relative-path candidate was
  associated with the anchor. This remains discovery evidence, not execution
  or modification proof.
- not_queried_within_budget: the retrieval budget did not reach that literal.
- no_native_trace_anchor: the bounded lookup could not produce any automatic
  seed; page-level outcomes are unknown, not fabricated as zero.

Live x1 probes against the current index:

| Case | Literal | Returned records | Status |
|---|---|---:|---|
| Provider | hermes_cli/model_switch.py | 5 | session anchor, no path attribution |
| Provider | hermes_cli/runtime_provider.py | 0 | no anchor match |
| MCP | tools/mcp_tool.py | 8 | session anchor, no path attribution |
| MCP | hermes_cli/model_switch.py | 5 | session anchor, no path attribution |
| Gateway | tui_gateway/server.py | 2 | session anchor, no path attribution |
| Gateway | hermes_cli/runtime_provider.py | 0 | no anchor match |
| Delegation | tools/delegate_tool.py | 1 | session anchor, no path attribution |
| Delegation | hermes_cli/runtime_provider.py | 0 | no anchor match |

None of these records produced an exact scoped-file candidate or an
observed-worktree path match. Match fields (command, input, output, reasoning
or text) identify where a literal was mentioned in the indexed evidence;
they do not establish file execution. The resolved_seed_literal is never
promoted into a file-involvement claim.

The previous v1 live answers exposed the need for this contract: the adaptive
gateway and delegation answers incorrectly described both requested paths as
co-occurring, although only one literal had matching session records and
neither had path-level attribution. The new compact context and system
instructions explicitly prohibit that inference. The old v1 result ledger is
preserved as a pre-attribution baseline; re-run the full suite into a fresh
v2 ledger after the X-Wing service is restored.

The review exporter uses the rubric captured in each run record, not a
subsequently edited dataset rubric, so historical reviews remain reproducible.

## Deterministic provenance-claim verifier

A small rule-based guard now runs after each benchmark answer. It checks for
explicit unsupported path-resolution claims, positive anchor claims against
no-anchor statuses, unsupported execution/modification claims, cross-path
co-occurrence claims without path candidates, and provenance cardinality
assertions when no graph evidence was supplied. Flags are attached to each
benchmark result and aggregated by the summary. The review packet also carries
the verifier output.

The adaptive graph agent also returns verification and answer_accepted.
If a high-confidence guardrail fires, answer_accepted is false; the CLI
prints a verification hold and exits with status 2. Benchmark records retain
the answer, flags and acceptance state rather than silently dropping the run.
The summary and blinded review exporter can re-audit older result rows that
predate the verifier.

This is deliberately not a general truth scorer. A no-flags result is not a
correctness proof; semantic correctness, evidence sufficiency and uncertainty
still require rubric review. The verifier's purpose is to catch a narrow set
of high-confidence overclaims before a result is accepted.

## First verifier audit and v2 restart point — December 8

The legacy v1 ledger contains 16 rows: 15 completed and one held. The
deterministic verifier re-audited the stored answers using the original
per-run prompts and context snapshots:

| Arm | Completed | Unaccepted | Guardrail findings |
|---|---:|---:|---|
| No context | 5 | 3 | Unsupported anchor/absence claims, file existence, cardinality and invented provenance identifiers |
| Fixed context | 5 | 0 | None detected |
| Adaptive | 5 | 2 | Unsupported cross-path attribution |

This is not a correctness score. The fixed-context arm had no explicit
provenance guardrail violations in these five completed cases; blinded
rubric review is still required.

The v2 ledger adds per-literal attribution. Its first completed case,
provider-resolution, produced:

| Arm | Tokens | Model latency | Inference rounds | Verifier |
|---|---:|---:|---:|---|
| No context | 721 | 13.91 s | 1 | HOLD — fabricated path/anchor claims |
| Fixed context | 2,539 | 24.28 s | 1 | No flags |
| Adaptive | 3,697 | 24.60 s | 2 | HOLD — promoted session-level match into path representation |

On this one case, fixed context used 31% fewer tokens than adaptive while
taking nearly the same model time. This is an early observation, not a
general conclusion about adaptive retrieval.

The v2 ledger currently has four rows: three completed provider-resolution
arms and one held MCP fixed-context attempt. The qualified endpoint on port
1234 was stopped during a separate development-engine cutover. A different
Qwen4 development instance on port 19184 is currently loaded and has its own
four-client benchmark workload. Do not start the qualified engine alongside
it or mix its 0.1.77 development configuration into the v2 comparison.

Resume the v2 suite with the same output ledger after the development server
and its benchmark process exit and the qualified 1234 service is restored.
The runner now refuses to start while it sees a competing Strata server on
another port or another strata_bench.py process. Held attempts are retried;
completed case/mode pairs remain skipped.
