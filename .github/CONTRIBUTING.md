# Contributing to Strata

**AI assistance is welcome only when a human contributor understands every changed line, ran the checks themselves, and supplies real evidence.**

These rules apply to issues, pull requests, benchmark reports, and any coding agents helping prepare them. You must be able to explain every changed line and answer review questions directly.

## Fast-Track Checklist

Small, well-evidenced PRs get reviewed and merged fast:

- [ ] **Title prefix:** Starts with `[Engine]`, `[GUI]`, `[TUI]`, `[Benchmark]`, `[Docs]`, or `[Other]`.
- [ ] **Focused scope:** One problem, one engine or component (`<= 15` files and `<= 600` lines, or linked to a maintainer-approved issue).
- [ ] **Cleanroom verified:** Zero `ggml`, `llama.cpp`, `MMQ`, copied codebooks, or non-commercial (`MITNC-1.0`) code (`tools/check_no_ggml.py`, `tools/check_no_mmq.py`).
- [ ] **Before/after proof:** Exact commands, commit SHAs, hardware/OS, and observed results (including both decode and prefill for performance changes, and Golden-36 KLD/parity for quant/numerics changes).
- [ ] **Full PR template:** [.github/pull_request_template.md](pull_request_template.md) filled in completely and in order — never deleted or replaced with a custom summary.

## Hard Scope and Architecture Guardrails

- **Single-Engine Fence:** One problem, one area or model engine per PR (`engine/src/<family>`). Never modify unrelated engines or regress their speed, memory behavior, or outputs.
- **100% Cleanroom:** Zero `ggml`, `llama.cpp`, `MMQ`, copied codebooks, or non-commercial (`MITNC-1.0`) code. Check sources with `python tools/check_no_ggml.py --sources`, and check built binaries with `python tools/check_no_ggml.py <binary>` and `python tools/check_no_mmq.py <binary>`.
- **No Unapproved Mega-Refactors or New Backends:** Multi-PR architectural rewrites, new model families, new GPU backends, or changes to defaults require maintainer scope approval in an issue **before** writing code. PRs touching more than **15 files** or **600 lines** without a linked, scope-approved issue will be flagged by the intake bot or closed without review.
- **One Clean Fast Path:** Keep one clear path per target architecture. No env-var tuning soup, dead code, speculative abstractions, or compatibility shims. Defaults change only with measured multi-run proof. Experimental or KLD-changing paths stay strictly opt-in.
- **Preserve older NVIDIA architectures and CUDA 12:** Pascal (`sm_60`, `sm_61`) and Volta (`sm_70`) remain supported through the CUDA 12 engine with `STRATA_EXPERIMENTAL_SM60=ON`; CUDA 13 cannot compile for them. Do not raise the floor to `sm_75+`, drop the older `__CUDA_ARCH__` guards, or break the CUDA 12 build while touching shared CUDA kernels or build files. Changes touching CUDA must compile against both `.github/workflows/backends.yml` presets (CUDA 12.9 with SM60 on, CUDA 13.0 with SM60 off); report real Pascal/Volta hardware execution separately and as **Not run** when unavailable. See [docs/OLDER_GPUS.md](../docs/OLDER_GPUS.md) and [docs/NVIDIA_V100.md](../docs/NVIDIA_V100.md).
- **Decode Comes First:** Every prefill or scheduling optimization must also report decode numbers on the same hardware so decode never silently regresses.

## Before starting

1. Search [issues](https://github.com/Niko1221/Strata/issues) and
   [pull requests](https://github.com/Niko1221/Strata/pulls), including closed discussions. Add new evidence to an
   existing thread when it covers your problem.
2. Read [AGENTS.md](../AGENTS.md) and the documentation for the component you want to change.
3. Get maintainer agreement on scope in an issue before substantial features, refactors, new backends, architecture
   changes, or changes to defaults. Describe the user problem, proposed behavior, and tradeoffs first. Agreement on
   scope does not guarantee a merge. Focused bug fixes and benchmark reports can go straight to a PR.
4. Keep one problem per PR. Update the existing PR after feedback — do not open competing attempts for the same change,
   and do not force-push or rewrite history after review begins.

Do not resubmit a declined proposal under a different title or through another agent. If new evidence changes
the situation, bring it to the original discussion and let a maintainer decide whether to reopen it.

## Report a problem people can investigate

Use the matching [issue form](https://github.com/Niko1221/Strata/issues/new/choose). A bug report should include:

- The affected area and model/engine family.
- The smallest steps or command that reproduce the problem, and the expected vs. actual behavior.
- Strata version or commit SHA, OS, GPU and VRAM, system RAM, and relevant model, quantization, and configuration.
- The exact error and sanitized logs (remove API keys, passwords, and private content).
- Honest reproduction status. Label a finding based only on reading code or running a scanner as
  **unconfirmed static analysis**, and explain the suspected path without presenting it as an observed failure.

Do not invent reproduction steps, errors, affected hardware, or severity. Do not file batch issue dumps from automated
repository scans. Consolidate related findings, confirm their real-world effect, and submit only useful, verified
evidence. Feature requests should explain a concrete user need and the current workaround. Questions should say what
you tried and where you got stuck.

Example structure, with placeholders replaced by actual observations:

```text
Problem: <one observed behavior>
Environment: <commit or Strata version, OS, GPU/VRAM, RAM, model/quant, relevant settings>
Reproduce: <exact command or short sequence>
Expected: <documented or intended behavior>
Actual: <observed behavior and exact error>
Evidence: <sanitized log attachment>
Reproduction status: <reproduced locally OR unconfirmed static analysis>
```

## Titles

Every issue and pull request title starts with its area in square brackets, then a short description: `[Engine]`, `[GUI]`, `[TUI]`,
`[Benchmark]`, `[Docs]` or `[Other]`. For example `[Engine] fix decode stop on long prompts` or `[GUI] keep the model list after a tab
switch`. The issue forms ask for the area and a CI check fails when the prefix is missing.

## Prepare a focused pull request

Fill out [pull_request_template.md](pull_request_template.md) **in full and in order**. Lead with the problem and resulting
behavior, not a file-by-file narration or an AI-generated diff summary. For sections that truly do not apply, keep the
heading and write `n/a — <reason>` (never bare `n/a` or deleted headings).

- Keep unrelated formatting, cleanup, dependency changes, and speculative helper scripts or abstractions out of the PR.
- Add documentation only where it changes what a user or developer needs to know. Avoid repeated summaries,
  speculative roadmaps, and generated documentation with no actionable information.
- Preserve existing behavior outside the intended change. New features are opt-in and must leave the default path
  unchanged unless explicitly approved and proven faster.
- Read the complete diff, including generated files, before submitting. Remove debugging output, secrets,
  private paths, and accidental files.
- Prefer a small, targeted regression check over tests that merely restate the implementation. Documentation-only
  changes need link, manifest, and consistency checks (`python tools/check --only docs`); they do not require GPU builds.

## Strict Evidence and Quality Standards

- **Exact validation records:** List exact commands, the commit SHA or Strata version, OS, GPU/VRAM, and observed
  outcomes. Keep **Passed**, **Failed**, and **Not run** separate. Include relevant output or a log attachment. A
  suggested command is not proof it passed, and a CI run on an earlier revision does not validate new commits.
- **Performance PRs (ABBA required):** Performance claims require same-hardware, same-day before/after (**ABBA**) runs
  naming the exact baseline commit SHA and candidate commit SHA, exact commands, GPU/VRAM/OS, **both decode and prefill
  numbers**, and raw output/logs. Sanity-check results against GPU memory bandwidth and report run-to-run variance and
  any failed runs. One fast run does not justify changing a default or claiming a speedup for other hardware. Follow
  [COMMUNITY_BENCHMARKS.md](../docs/COMMUNITY_BENCHMARKS.md) (and the draft
  [BENCHMARK_PROTOCOL.md](../docs/BENCHMARK_PROTOCOL.md) once activated).
- **Numerics and Quantization PRs (Public Quality Suites + Golden-36 + parity):** Any change affecting quantization,
  dequantization, kernels, sampling, or numerical precision requires quality and parity proof — smoke tests alone are
  not sufficient. Because Golden-36 is private to maintainers, contributors can and should run the three public quality
  suites directly (on NVIDIA cards `>= 22 GB`, pass `--env STRATA_VHEAD_BITPLANE=0` per `#9151`):
  - **Decode kernels:** `python terminal/tools/quant_quality.py run` (old and new engine on the same file with
    `--gpu-experts auto`, compared against the Q8_0 reference run; passes when top-1 is within `0.5` points and KL is
    within `10%` of baseline).
  - **Prompt kernels / switches:** `python terminal/tools/force_check.py gate` on neutral text written by neither arm
    (`"inconclusive"` is **not** a pass; for short prompts also `quant_quality.py prompt` + `pcompare`). For drafter
    changes, run `force_check.py gen` on both engines and `check --stock A B --cand C`.
  - **New builds or defaults:** The 454-question paired suite in
    `docs/bench-results/2026-12-06-community-rtx-4070-qwen4-35b-a3b-ud-q4-k-xl/quality` (not worse in a paired test at
    `p = 0.05`, at most `16` answers over `4,096` tokens).
  Maintainers run Golden-36 before merging changes to defaults. Anything that materially hurts KLD/top-1 vs. BF16 stays
  strictly opt-in.
- **Real Hardware vs. Compile:** Build every backend a code change touches (CUDA, HIP, SYCL, Metal) before asking for
  review. Report compilation separately from real-hardware execution. A mock, static check, or clean compile does not
  prove GPU correctness. If you cannot build every touched backend or run on real target GPU hardware, keep the PR as
  a **Draft**, list every missing build or hardware check under **Not run**, and ask for targeted testing in the thread.

Example PR body (replace every placeholder with real observations):

```text
## Problem and result
<trigger; exact behavior before and after the change>

## Related discussion
<issue URL or #number and scope agreement, or "n/a — standalone bug fix">

## Scope and cleanroom
<touched engine/area only; check_no_ggml.py --sources and check_no_mmq.py results; AI assistance and human review>

## Approach
<why this fix; compatibility effects; why no unrelated engines were touched>

## Validation
**Passed:** <exact command, commit SHA, GPU/VRAM/OS, observed result/log>
**Failed:** <exact command and failure, or "none observed">
**Not run:** <check, reason, and what remains unverified>

## Quality and parity
<Golden-36 KLD/top-1 and greedy/speculative parity results, or "n/a — docs only">

## Limits
<known limitations or remaining work, or "n/a — self-contained docs update">
```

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
| `snapshot`, `docs` | the config snapshot (needs Node 24) and the documentation checks (including `tools/check_no_ggml.py --sources`) |

- Running only the test folder next to the code you changed is not enough. A switch, a default, a model table or a data file
  (for example a model's release word) changes tests in `terminal/tools`, `terminal/serve` and `app/host` too. A red check on `main` that
  nobody looks at is worse than none: when a push goes red, fix the cause or the wrong test in the next change.
- A test that is wrong for one platform is fixed for that platform (a fixture that describes the Linux PC pins it, a Windows
  checkout reads its files with CRLF line ends). Never delete or skip a test to get green, and say in the commit why a test changed.
- Windows: use a checkout with `core.autocrlf=true` (GitHub's runner has it) and the MSVC compiler; `python tools/check --only py-tests --shard 1/4`
  runs a quarter of the test files for a machine that only allows short jobs. macOS: `py-tools` and the host steps (Chrome or Edge installed).
- Report what you ran: the command, the platform and the table it printed.

## AI-Assisted Work and Anti-Slop Policy

AI coding tools are welcome **only** when the human contributor:

1. Reads and understands every changed line in the diff.
2. Runs the build, test, and benchmark commands themselves on real hardware (or marks the PR **Draft** when hardware is unavailable).
3. Fills out [pull_request_template.md](pull_request_template.md) **in full and in order** (writing `n/a — <reason>` for untouched sections; never deleting headings or replacing the template with a custom AI summary).
4. Verifies every claim against source code, actual command output, or a cited primary reference.

The following are strictly prohibited and may be closed without review:

- **Unconfirmed batch static-analysis issue dumps** generated by scanning the repository and filing speculative issues one by one.
- **Fabricated logs, invented measurements, or unverified pass claims**, including presenting an agent's confidence or another model's approval as validation.
- **Unsolicited mega-PRs or speculative rewrites** touching many files/engines without prior scope agreement in an issue.
- **Resubmitting declined ideas** under new titles, new accounts, or another agent.

Maintainers may request a smaller change, convert a PR to draft, or close a submission that lacks evidence,
duplicates existing work, violates the single-engine fence, or ignores agreed scope. A small, understandable
contribution with honest limits is far easier to review and merge.

## Share a benchmark

A results-only PR should contain the human report, raw measurements, sanitized configuration, and supporting
logs. Keep it separate from engine changes and include poor results and failed requests. Before opening a benchmark
PR or attaching logs, strip API keys, bearer tokens, MCP server credentials, private hostnames/IPs, and personal
home directory paths.

## Tracker and comment safety

To protect users from social-engineering and malware-dropper spam on public issue threads:

- **Never post or execute arbitrary remote shell/PowerShell one-liners** (such as `irm ... | iex`, `curl ... | sh`,
  `powershell -enc ...`, or scripts fetched from third-party repositories/domains) in issue or PR comments.
- Official Strata downloads live **only** on [github.com/Niko1221/Strata/releases](https://github.com/Niko1221/Strata/releases),
  WinGet (`Niko1221.Strata`), and `ghcr.io/niko1221/strata` (see [Official download sources](../docs/SAFETY.md#official-download-sources)).
- Report suspicious comments or impersonation websites immediately using GitHub's report button or
  [private security reporting](SECURITY.md).

The [current community benchmark guide](../docs/COMMUNITY_BENCHMARKS.md) remains available for measurements made
with today's tools. The [new protocol](../docs/BENCHMARK_PROTOCOL.md) defines the draft standard and future approval
workflow. Its draft status must remain visible: existing reports are not automatically standard or approved.
