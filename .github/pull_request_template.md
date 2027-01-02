**The title must start with its area: [Engine], [GUI], [TUI], [Benchmark], [Docs] or [Other], for example "[Engine] fix decode stop on long prompts" or "[GUI] keep the model list after a tab switch".**

<!--
Read .github/CONTRIBUTING.md first.
Keep EVERY heading below verbatim and in order — do not delete headings or replace this template with a custom summary.
Replace placeholders with real observations. If a section truly does not apply, write "n/a — <reason>" (bare "n/a" or "none" is rejected).
PRs touching >15 files or >600 lines require a linked, scope-approved issue in "Related discussion".
-->

## Problem and result
<!-- What triggered this change, and how it behaves before and after. For perf PRs, summarize same-day ABBA decode + prefill results. -->

## Related discussion
<!-- Link the issue URL or #number and maintainer scope agreement (required for features, refactors, new backends, default changes, or PRs >15 files / >600 lines). Otherwise write "n/a — <reason>". -->

## Scope and cleanroom
<!-- State which single engine/area is touched (no unrelated engines), confirm cleanroom checks (python tools/check_no_ggml.py --sources; check_no_mmq.py on binaries; zero ggml/llama.cpp/MMQ/MITNC-1.0), and disclose any AI assistance + confirm you read every line and ran the checks yourself. -->

## Approach
<!-- Why this fix, compatibility effects, and confirmation that unrelated cleanup, env-var soup, and speculative abstractions were kept out. -->

## Validation
<!-- Exact commands, baseline/candidate commit SHAs or Strata version, GPU/VRAM/OS, and observed results/logs. Keep Passed, Failed, and Not run separate; keep compile checks separate from real-GPU runs. -->

**Passed:**
<!-- exact command, commit SHA / Strata version, GPU/VRAM/OS, observed result or log -->

**Failed:**
<!-- exact command and failure, or "none observed" -->

**Not run:**
<!-- check, why, and what stays unverified (for example CUDA, HIP, SYCL, or Metal builds/hardware you could not run; keep PR as Draft if touched backends/hardware were not verified) -->

## Quality and parity
<!-- Public quality proof (quant_quality.py run, force_check.py gate on neutral text — "inconclusive" is not a pass, or the 454-question paired suite; pass --env STRATA_VHEAD_BITPLANE=0 on >=22 GB NVIDIA cards) and greedy/speculative lossless parity (plus Golden-36 when run by maintainers), or "n/a — <reason>" if no model math/kernels changed. -->

## Limits
<!-- Known limitations, tradeoffs, or remaining work, or "n/a — <reason>". -->
