# Hakua 0.9.0 integration of Strata 0.2.24

## Sources and versioning

The Python driver `tools/merge_upstream_fork.py --execute --no-commit --upstream-ref 03bb4f48bad58361bd44a3a5b360fa20ab0de6a8` started a Git three-way merge from a clean Hakua 0.8.15 checkout. Its merge base was `4560d03793482ef367294cfbd86a4df8d5679e72`. The Hakua parent was `b69ba41c284f5034949b5c7f484110714d270cfd`. The second parent contains official release commit `70ac2f24647cbd6c645de9e8916ea30435aa9f86` and its follow-up for testing the minimal runtime without pytest. The merge preserves the histories of both projects. [Official release](https://github.com/Niko1221/Strata/releases/tag/v0.2.24) · [Integrated upstream commit](https://github.com/Niko1221/Strata/commit/03bb4f48bad58361bd44a3a5b360fa20ab0de6a8)

The new workspace, browser, memory and engine features warrant a minor version increase. Hakua desktop and Terminal are 0.9.0, Control is 0.7.0 and the Windows CUDA engine is 0.9.0. Official component versions, third-party package versions and historical measurements keep their original identifiers.

## Compatibility decisions

Agent memory uses the official SQLite and workspace-index paths. Hakua exposes its enable setting separately from browser access and retains its tool approval, skill learning, on-demand skill discovery and RustXNG settings. With automatic archive deletion disabled, chats stay archived until the user removes them. Enabling it gives existing archives seven days. The host recognizes a newer chat file format and preserves its contents during save and delete requests.

The native path incorporates upstream HY4-Flash GGUF support and updated Inkling KV-cache growth. Hakua retains custom model profiles, GPU-role selection, resource admission and cancellation, per-model context and the opt-in Inkling loop guard. Existing separately versioned backends use their own component contracts. Updated desktop and Terminal installers use the Hakua version manifest. [Model catalogue](../docs/MODELS.md) · [Windows installation](../docs/HAKUA_INSTALL.md)

The settings register reflects the Hakua engine. Its source reads 34 fork-specific settings and does not read 21 settings listed by the official register. Those 21 differences were already present at the 0.2.23 baseline. The optional paths should be selected using the fork’s [settings reference](../docs/SETTINGS.md).

## Tests and release scope

The native CPU-only suite passed 12 cases on Windows. Two groups using the real Harness runtime and scripted model responses passed 16 and 19 cases, including approvals, replay, concurrent sessions and skill rediscovery. Host regression tests covered archive retention, chat format protection, authenticated serving and cancellation. Desktop TypeScript and the production UI bundle built successfully. An isolated browser exercised file creation, renaming, editing, trash and restore, and verified that IME composition does not submit a search. The merged code initially missed several helpers used by Terminal and the model server. Package imports from outside the source tree, undefined-name checks and HTTP fixture tests exposed those errors, including missing image forwarding. The fixes restore the official interface and keep the fork’s runtime admission checks. These tests measure the named paths. Model answer quality, full-window generation and simultaneous GPU workloads require separate measurements.

The setup migration protects tracked engine sources in development checkouts. Nine migration cases passed, and the strict documentation check passed all seven checks. The Python merge tool resolves all 15 fork inventory paths in the current layout.

The GGML source inventory verified 127 native vendor files, 116 Python files and two stb files against their provenance records. The source notice check passed for 83 marked files.

The desktop and host npm lock audits returned zero reported vulnerabilities. The pinned Windows Python requirements had no OSV matches. The cross-platform Rust lock audit found an advisory on the Linux GTK dependency glib 0.18.5 and maintenance notices for five other crates. glib 0.18.5 was outside the resolved Windows release dependency graph. The Linux GTK stack needs a compatible upgrade to address the advisory. [RustSec advisory](https://rustsec.org/advisories/RUSTSEC-2024-0429.html)

The Windows CUDA 13.5 build produced the standard and Inkling 0.9.0 executables from native source `064e92b2d4fb3b4e2b63ffe76001dbede1ef5577`. Both returned their expected version using the DLLs in their own package with the developer SDK removed from the search path. The restored AVX2 single-token path matched 300 reference outputs bit for bit. A second dot-product check matched all 30,388 reference results. The Terminal configuration suite passed 38 tests and 192 subtests across simulated hardware and model routes.

GitHub rejected the workflow dispatches for this candidate and produced no hosted test results. Build provenance, installed payload verification and public byte verification have separate receipts. The Windows installer and CUDA components are unsigned. `releaseQualified=false` records the limits of validation for this release. [Release files and SHA-256 checksums](https://github.com/zapabob/Strata/releases/tag/v0.9.0)
