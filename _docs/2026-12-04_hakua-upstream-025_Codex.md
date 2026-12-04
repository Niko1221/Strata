# Strata 0.2.25 upstream integration

The integration branch is `codex/hakua-upstream-025`. The first parent is Hakua 0.10.4 at `a33f4f8012fcfe386093f91a85cc9eb1382e219a`. The second is [Strata upstream main at 781d7d55](https://github.com/Niko1221/Strata/commit/781d7d55abe30e99eb9394a8601f68536cf99f6c). Their Git merge base is `03bb4f48bad58361bd44a3a5b360fa20ab0de6a8`. The source was checked against the upstream default branch on 2026-12-04 JST.

## Reproduce the merge

From a clean checkout at the first parent, use the Python merge driver. Use the copy of the driver on the integration branch to get complete conflict paths in plan mode and pin the resolved commit in both execution modes. The driver previews with Git merge-tree and executes a native Git merge. Git leaves conflicted files for review. This merge had 63 conflicted paths.

```powershell
uv run --no-project python tools/merge_upstream_fork.py --plan --upstream-ref 781d7d55abe30e99eb9394a8601f68536cf99f6c --json
uv run --no-project python tools/merge_upstream_fork.py --execute --no-commit --upstream-ref 781d7d55abe30e99eb9394a8601f68536cf99f6c --json
```

The saved merge commit contains the reviewed resolutions. Future plans identify new conflicts against the new merge base.

## How the features fit together

- The official model and serving contract adds Ling-3.2-Air, its independent engine, memory tiers, picture reader, MTP choices, reasoning default and readiness timeout. The GUI displays the running engine's reported context and uses the same native picker for managed and API models. The picker retains Hakua's local model labels, direct GGUF loading and session selection.
- The common launch path keeps Hakua's DeepSeek adapter and dedicated executable trust check, explicit GPU roles, 12 GB Qwen3.6 settings and Inkling's adaptive placement, expert spool and CPU optimizations. Ling and Hy4 keep their dedicated engine arguments. Official array-based Qwen3.6 GGUF metadata validation coexists with Hakua's bounded reads and early truncated-file rejection.
- The shared chat transport adopts the official marker stream and context limit. Hakua retains workspace isolation and explicit per-turn memory access for its managed and native transports.
- Official engine archive validation, sandbox restrictions and dependency checks apply as integrated. The app and update-feed identities remain Hakua's. A signed fork engine component and an installer release are separate delivery steps.

## Verification on Windows

Evidence is under `H:/Strata/evidence/hakua-upstream-025`. Browser runs use disposable profiles, synthetic data and loopback-only Hosts.

- The Git driver was exercised on disposable repositories for multiple conflicts and a moved upstream ref in both execution modes.
- The Playwright regression suite covers model selection, local GGUF preview and preparation, GPU ownership, and load/cancel/retry and context transitions. The separate Hakua browser test covers memory consent, per-workspace isolation and the native transport handoff.
- The standalone production-bundle check in `app/host/tests/browser/production-gui.mjs` uses `STRATA_E2E_HOST` for a disposable Host and `STRATA_E2E_PREVIEW` for the existing native catalog fixture with `STRATA_UI_PREVIEW=1`. Use `STRATA_E2E_SCREENSHOT` to save the final page.
- Host and desktop npm audits reported zero advisories. The audit of pinned Python runtime dependencies reported zero known vulnerabilities. The upstream security page showed no published project advisories at the time of review. [Upstream security advisories](https://github.com/Niko1221/Strata/security/advisories)

Results included 48 Playwright regression cases, the standalone production GUI run and the Hakua memory browser run. Windows CPU tests passed 195 cases and skipped five hardware-specific cases. The Terminal and API tests passed 183 cases. All three Python Git-driver tests passed in their separate run. Ling and locale tests passed 25 cases. Host API and sandbox tests passed 30 with one skipped integration case.

No real model weights were used in the browser and API tests. Those tests do not measure inference, scheduling or model quality.

## Ergo from the active feature branch

The local worktree was on `feat/ergo-12gb-vram`. The sole feature-only commit `8bb89eee2` was carried on top of the upstream merge by cherry-pick `9a3aa17b2`. The Ergo sources match the original commit. The CMake switch `STRATA_BUILD_ERGO` stays off by default.

The integrated MSVC CPU target and standalone CUDA 13.5 SM120 target both built. The Ergo CPU test ran a synthetic small model against NumPy. It reported cosine 1.0000000, maximum absolute logit error 1.192093e-06, and the same top token. Its 12 GB test checks the planner's estimates. A real 1.1T model and physical 12 GB GPU were not exercised.

The Ling-3.2-Air CUDA 13.5 SM120 target also built and its binary reported its version. All five Ling CPU fixture and reader, codec and tier-planner checks passed. CUDA inference, other accelerator builds, installer assembly and publication were not exercised. The original worktree, fork main and public release were left in place.
