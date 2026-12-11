# Strata graph benchmark admission and repeatability

**Updated:** December 9, 2026  
**Scope:** terminal/tools/strata_graph_agent.py, strata_graph_benchmark.py,
run_strata_graph_suite.py, and strata_resource_admission.py.

## Dispatch admission

All real model dispatches require local X-Wing capacity. Workflows that use
the X1-370 repository bridge additionally require the independent X1-370
fleet guard.

### X-Wing local gate

- MemAvailable >= 12 GiB.
- Free swap >= max(2 GiB, 20% of configured swap).
- Full memory PSI avg10 and avg60 both below 1%.
- Full I/O PSI avg10 and avg60 both below 5%.

Missing or malformed metrics are a hold. The local check runs before the
remote check.

### X1-370 fleet gate

The pinned remote script
/home/scott/.local/libexec/fleet-launch-pressure-guard-v1.py additionally
requires:

- Boot uptime at least 600 seconds.
- MemAvailable >= 24 GiB.
- Free swap >= max(2 GiB, 20% of configured swap).
- Full memory PSI below 1%; full I/O PSI below 5%.
- Root filesystem free space at least 64 GiB.
- Secondary SSD free space at least 200 GiB.
- Verified filesystem UUID and mount identity for both disk measurements.

The graph agent checks the full fleet guard before every adaptive model
round. Static no-context runs check the local X-Wing gate before preflight
and again immediately before inference; they do not depend on X1-370 because
that control never calls the repository bridge. Fixed-context runs require
the full fleet guard before preflight, after graph retrieval, and before
inference. Test-injected model callbacks intentionally bypass live admission
because they do not dispatch to a real inference server.

## Benchmark-runner coordination

run_strata_graph_suite.py now reads /proc/<pid>/cmdline as NUL-delimited
arguments and detects unrelated strata_bench.py, graph benchmark, graph
suite, selective suite and compact semantic suite processes. It also detects
shell wrappers between cases and Strata servers on other ports. Parent
processes belonging to the same suite/child workflow are excluded.

This fixes two coordination holes: the prior scanner split on the literal
backslash-zero sequence rather than NUL, and it did not recognize
strata_graph_benchmark.py or its shell wrapper.

## Repeated runs

strata_graph_benchmark.py now honors STRATA_RUNS when --runs is absent.
--runs N overrides the environment variable; allowed range is 1–10.
Each JSONL result records repeat_index and repeat_count. The runner stops
repeating as soon as a case is held, rather than generating duplicate
resource holds.

run_strata_graph_suite.py explicitly passes --runs 1 to each child so an
ambient STRATA_RUNS value cannot change the suite's expected single-record
child contract.

## Evidence recovered on December 9

### No-context baseline on port 1234

The pre-existing dev/agent-bench-live-1234-runs3/results.jsonl contains
seven completed cases for model strata/qwen4-35b-a3b-compact:

| Measure | Result |
|---|---:|
| Completed cases | 7/7 |
| Verifier accepted | 0/7 |
| Verifier flagged | 7/7 |
| Prompt tokens | 1,579 |
| Completion tokens | 2,978 |
| Total tokens | 4,557 |

These are one observation per case, not three repetitions. The shell set
STRATA_RUNS=3, but the earlier runner ignored that variable. The new repeat
support corrects future runs. The run also predates the local 12 GiB admission
gate; subsequent X-Wing samples were below that floor. Treat it as an
exploratory no-context signal, not a resource-qualified benchmark. It does not
establish the quality of fixed-context or adaptive retrieval.

### Development endpoint attempts on port 19184

dev/agent-bench-dev-0177-19184-runs3/results.jsonl contains 21 held
records: seven cases, each retried three times by the suite. Every attempt
was held for local inference host RAM reserve low; no model calls or token
usage were recorded. These are retries, not completed benchmark repetitions.

The temporary 19184 development server used the Compact weights with two
parallel slots and 65,536 context. It later exited. At the latest observed
snapshot, the systemd-managed port 1234 service was active again with
strata/qwen4-35b-a3b-compact, four slots and 65,536 context. Do not combine
results across model IDs or endpoint configurations.

### Latest observed admission blockers

At the 08:33 EST X1-370 sample:

- Available RAM was approximately 29.7 GiB: pass.
- Free swap was approximately 276 KiB: fail.
- Root free space was approximately 74 GiB: pass.
- Secondary SSD free space was approximately 170 GiB: fail (200 GiB required).
- Full memory PSI was approximately 0.96%; I/O PSI approximately 2.56%:
  both below their thresholds at that sample.

At the 08:36 EST X-Wing sample:

- Available RAM was approximately 11.1 GiB: fail (12 GiB required).
- Free swap was approximately 29.7 GiB: pass.
- Memory and I/O PSI were below their local thresholds.

The previously audited 19 Cargo target-cache directories occupy about
32.9 GiB on the secondary SSD. Their removal would project free space to
about 203 GiB, but they remain untouched pending explicit authorization.
A separate 4 GiB root swapfile would fit within the observed root reserve
and would restore X1 swap headroom, but no swap file has been created.

## Qualification

The focused offline regression suite passed 70/70 tests across:

- Resource admission.
- Adaptive graph agent.
- Static graph benchmark.
- Provenance verifier.
- Graph suite scheduling and process coordination.

No service restart, model change, swap modification, cache deletion, or
benchmark inference was performed as part of the admission/repeatability
code changes. The seven no-context completions above were part of a
pre-existing benchmark process discovered during the investigation.

### Live CLI fail-closed check

A real one-case CLI invocation was run with STRATA_RUNS=3 against the
current port 1234 endpoint. The local RAM gate held before model preflight.
The runner wrote exactly one held result with repeat_index=1 and
repeat_count=3, then stopped. The result contained zero model rounds and
zero model calls. This verifies that repeat mode does not turn a resource
hold into three duplicate attempts. The hold was local X-Wing RAM, not the
remote X1 gate.

A second preserved development attempt,
dev/agent-bench-dev-0177-par2-runs3/results.jsonl, also contains 21 held
records (seven cases retried three times), this time all held by
x1-370 fleet pressure guard. No model calls or token usage were recorded.
That older no-context path used the full fleet gate unnecessarily. The
mode-aware guard now requires X1-370 only for fixed-context and adaptive
workflows that actually use the repository bridge. The suite also fails fast
on persistent local or remote resource-admission holds instead of spending
remaining retries on a gate that requires a resource change.

### 08:42 EST recheck

- X1-370: MemAvailable approximately 30.3 GiB; free swap 6,276 KiB;
  root free approximately 74 GiB; secondary SSD free approximately
  170 GiB. The remote guard still reports SWAP_RESERVE_LOW and
  SECONDARY_DISK_RESERVE_LOW.
- X-Wing: MemAvailable 11,659,852 kB (approximately 11.1 GiB); free swap
  31,150,432 kB (approximately 29.7 GiB). The local RAM gate remains held.
- The systemd-managed port 1234 service is active with
  strata/qwen4-35b-a3b-compact, 65,536 context, four serving/requested
  slots, zero in-flight requests and zero recorded completions in this
  invocation. The temporary port 19184 development server is no longer
  listening.
