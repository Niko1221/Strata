# Contributing to Strata

**AI assistance is welcome. The contributor is responsible for understanding the change and supplying real evidence.**

These rules apply to issues, pull requests, benchmark reports, and the agents helping prepare them.
You should be able to explain every changed line and answer review questions about it.

## Before starting

1. Search [issues](https://github.com/Niko1221/Strata/issues) and
   [pull requests](https://github.com/Niko1221/Strata/pulls), including closed discussions. Add new evidence to an
   existing thread when it covers your problem.
2. Read [AGENTS.md](../AGENTS.md) and the documentation for the component you want to change.
3. Get maintainer agreement on scope before substantial features, refactors, architecture changes, or changes to
   defaults. Describe the user problem, proposed behavior, and tradeoffs in an issue first. Agreement on scope
   does not guarantee a merge. Focused fixes and benchmark reports can go straight to a PR.
4. Keep one problem per PR. Update that PR after feedback; do not open competing attempts for the same change.

Do not resubmit a declined proposal under a different title or through another agent. If new evidence changes
the situation, bring it to the original discussion and let a maintainer decide whether to reopen it.

## Report a problem people can investigate

Use the matching [issue form](https://github.com/Niko1221/Strata/issues/new/choose). A bug report should include:

- The smallest steps or command that reproduce the problem, and the expected and actual behavior.
- Strata version or commit, operating system, GPU, VRAM, system RAM, and relevant model, quantization, and configuration.
- The exact error and relevant logs, with credentials and private content removed.
- Whether you reproduced it yourself. Label a finding based only on reading code or a scanner as
  **unconfirmed static analysis**, and explain the suspected path without presenting it as an observed failure.

If you file without the form, include the same details in prose. A heading named `What happened`
makes intake check the body against the bug form, so use all of that form's required headings
if you copy its structure. The bot adds `needs-format` and explains what is missing. Edit the
title or body to clear the label. The daily sweep closes issues that keep it for five days.

Do not invent reproduction steps, errors, affected hardware, or severity. If you cannot reproduce something,
say what you inspected and what would verify the hypothesis. Feature requests should explain a concrete user
need and the current workaround. Questions should say what you tried and where you got stuck.

Example structure, with placeholders to replace with actual observations:

```text
Problem: <one observed behavior>
Environment: <commit, OS, GPU/VRAM, model/quant, relevant settings>
Reproduce: <exact command or short sequence>
Expected: <documented or intended behavior>
Actual: <observed behavior and exact error>
Evidence: <sanitized log attachment>
Reproduction status: <reproduced locally OR unconfirmed static analysis>
```

## Titles

Every issue and pull request title starts with its area in square brackets, then a short description: `[Engine]`, `[GUI]`, `[TUI]`,
`[Benchmark]`, `[Docs]` or `[Other]`. For example `[Engine] fix decode stop on long prompts` or `[GUI] keep the model list after a tab
switch`. Use `[TUI]` for issues and changes in the Terminal, including `strata launch`, `connect`,
and `monitor`. The issue forms ask for the area, and a pull request with no valid prefix fails the
format check.

## Prepare a focused pull request

Lead with the problem and resulting behavior. Explain why the approach is needed, the important limits, and
any compatibility effects. Link the issue and scope agreement when applicable. A file-by-file narration or
an AI-generated summary of the diff is not a substitute for this explanation.

- Keep unrelated formatting, cleanup, dependency changes, and speculative abstractions out of the PR.
- Add documentation where it changes what a user or developer needs to know. Avoid repeated summaries,
  speculative roadmaps, and generated documentation with no actionable information.
- Preserve existing behavior outside the intended change. New features are opt-in; follow the default-path
  and performance requirements in [AGENTS.md](../AGENTS.md).
- Read the complete diff, including generated files, before submitting. Remove debugging output, secrets,
  private paths, and accidental files.
- Prefer a small relevant regression check over tests that only restate the implementation. Documentation-only
  changes need link, example, and consistency checks; they do not require GPU builds.

## Run the whole check before you merge

`python tools/check` runs what GitHub's **Checks** workflow runs (Linux, Windows and macOS), one step at a time, and prints one table of
passed, failed, skipped and not run. Run the **whole** step set, or at least every step your change can reach, on the platforms that differ:

| Step | What it runs |
|---|---|
| `py-tests` | `pytest terminal/tests` (without `snapshot`) |
| `py-serve` | `pytest terminal/serve` |
| `py-tools` | `pytest terminal/tools/test_*.py tools/test_*.py` |
| `host-typecheck`, `host-test`, `host-build` | `npm run typecheck`, `npm test`, `npm run build` in `app/host` |
| `cmake-cpu` | the CPU CMake preset (MSVC on Windows), build and CTest |
| `cmake-metal`, `cuda-compile`, `hip-compile` | the engine without the Qwen4 shape for Metal (macOS), CUDA and AMD: compile and link only; "not run" (with the reason) where the toolkit is missing |
| `snapshot`, `docs` | the config snapshot (needs Node 24) and the documentation checks |

- Running only the test folder next to the code you changed is not enough. A switch, a default, a model table or a data file
  (for example a model's release word) changes tests in `terminal/tools`, `terminal/serve` and `app/host` too. A red check on `main` that
  nobody looks at is worse than none: when a push goes red, fix the cause or the wrong test in the next change.
- A test that is wrong for one platform is fixed for that platform (a fixture that describes the Linux PC pins it, a Windows
  checkout reads its files with CRLF line ends). Never delete or skip a test to get green, and say in the commit why a test changed.
- Windows: use a checkout with `core.autocrlf=true` (GitHub's runner has it) and the MSVC compiler; `python tools/check --only py-tests --shard 1/4`
  runs a third of the test files for a machine that only allows short jobs. macOS: `py-tools` and the host steps (Chrome or Edge installed).
- Report what you ran: the command, the platform and the table it printed.

## Show the validation you actually performed

List exact commands, the revision and environment tested, and observed outcomes. Keep **passed**, **failed**,
and **not run** separate. Include relevant output or a log attachment. A command you suggest running is not
evidence that it passed; a CI run on a different revision is not validation of the submitted code.

Build every backend a code change touches, including CUDA, HIP, and SYCL where applicable, before requesting
review. For changes that need hardware execution, report that execution separately from compilation. A mock,
static check, or successful build does not establish hardware correctness. If you lack a required environment,
keep the PR as a draft, identify the missing checks, and ask for targeted help in the same thread. Do not claim
compatibility you have not tested.

Performance claims need before/after runs on the same hardware and workload, with every changed setting
identified. Preserve the individual runs, failures, and variability. Follow the
[community measurement guide](../docs/COMMUNITY_BENCHMARKS.md); standard submissions will use the
[benchmark protocol](../docs/BENCHMARK_PROTOCOL.md) once it is activated. One fast run does not justify changing a
default or claiming a speedup for other machines.

Example PR body; placeholders are not test results:

```text
Problem and result: <trigger; behavior before and after the change>
Related discussion: <issue URL and scope agreement, when required>
Approach: <why this fix; relevant compatibility effects>
Validation:
  Passed: <exact command, revision/environment, observed result, log>
  Failed: <exact command and failure, or none observed>
  Not run: <check, reason, and what remains unverified>
Limits: <known limitations or remaining work>
```

## Rules for AI-assisted work

Use agents to help investigate, implement, and explain work that you can review. Before submitting, verify
their claims against the source, actual command output, or a cited primary reference.

Never submit fabricated measurements, invented test results, fake logs, or copied claims you have not checked.
Do not turn a repository scan into a batch of speculative issues or PRs. Consolidate related findings, establish
their effect, and submit the useful evidence. Do not present an agent's confidence or another model's approval
as validation. Keep review replies concise and address the requested change or evidence directly.

Maintainers may request a smaller change, return a PR to draft, or close a submission that lacks evidence,
duplicates existing work, or ignores agreed scope. A smaller, understandable contribution with honest limits
is easier to review and maintain.

## Share a benchmark

A results-only PR should contain the human report, raw measurements, sanitized configuration, and supporting
logs. Keep it separate from engine changes and include poor results and failed requests.

The [current community benchmark guide](../docs/COMMUNITY_BENCHMARKS.md) remains available for measurements made
with today's tools. The [new protocol](../docs/BENCHMARK_PROTOCOL.md) defines the draft standard and future approval
workflow. Its draft status must remain visible: existing reports are not automatically standard or approved.
