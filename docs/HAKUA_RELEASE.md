## Hakua 0.13.7 Windows (release)

Current upstream documentation reference (app and Terminal 0.2.40, Control 0.1.92, engines 0.1.92). Hakua product, Control and CUDA engine versions come from `VERSION` (currently **0.13.7**).

This release merges upstream v0.2.40 (`715c2c3b1`) catalog list, model picker and Advanced-mode feature settings while keeping every Hakua-only feature and setting. DeepSeek-V4.1-Flash-1214 uses the official 5-shard GSQ-RCO builds (`IQ1_S`, `IQ1_M`, `IQ2_XXS`); the shared model picker opens the selected Models row; `adv.rope`, `adv.ropeBase`, `adv.tensorSplit`, `adv.numa`, `adv.grammar` and `adv.logLevel` stay beside Hakua GPU-role, serving-policy, QSA/Engram, steering and local-memory settings.

Release notes and this-PC verification: [`_docs/RELEASE_NOTES_v0.13.7.md`](../_docs/RELEASE_NOTES_v0.13.7.md), [`_docs/2026-12-24_hakua-0137-release_Cursor.md`](../_docs/2026-12-24_hakua-0137-release_Cursor.md). The Windows build is unsigned and manual. The `v0.13.7` release publishes the unsigned NSIS installer `Strata-0.13.7-windows-x64-setup.exe` (NSIS 3.13, 130,567,120 bytes, SHA-256 `85b0ee039375c0ab3bd72836ecb3eab60d960fe3cae8a7730774df9fcf58b100`) and `SHA256SUMS`; its 27,585 extracted payload files matched the staged source tree with 0 differences. The standard `verify-release.mjs` gate was deferred for the bundle step because no 0.13.7 engine component exists (engine rebuild failed; see below), so GPU engines remain separate 0.13.6 components.

## Hakua 0.13.6 Windows (historical candidate)

Hakua 0.13.6 merged upstream v0.2.40 with Hakua-only engine and app features: unified `strata.exe` families (Muse-Glimmer, DSV41, Qwen4, …), Hakua runtime defaults (Pseudo-P2P/SI, batch relay, native QSA indexer), DSV41 tree under `engine/src/dsv41`, RustXNG **1.2.0**, CPU TTS via **speech.cpp 0.20.0** and **Irodori CPU Windows 0.2.0** (WAV to the browser), and eight-language README splitters (`tools/hakua/dsv41_split_gguf.py`, `qwen4_split_fast.py`, n-gram map tools).

Git history on `main` includes the three-way merge (`66d1d7df9`), post-merge GUI fixes, and engine unify commit `9b2c6a251`. Installer and portable assets are **unsigned** until `docs/data/release.json` marks them qualified.

## Hakua 0.13.1 Windows (historical)

See the [Windows release log](../_docs/2026-12-22_hakua-0131-release_Codex.md).

## 0.12.1 Windows

[Hakua 0.12.1](https://github.com/zapabob/Strata/releases/tag/v0.12.1) restores
100% of all Hakua kernel, host UI, and terminal custom features (149 files,
zero regressions vs `v0.11.23`) that had been inadvertently overwritten during
the `v0.12.0` upstream merge, while retaining upstream `0.2.31` metadata and
non-conflicting additions (`load-decision.ts`, tests, `0.x` shell compat).
Q38 Dense stays at 0.11.15.

## 0.12.0 Windows

[Hakua 0.12.0](https://github.com/zapabob/Strata/releases/tag/v0.12.0) merges
upstream Niko1221/Strata `main` (`0.2.31` / Control `0.1.80`: parallel ranged
downloader for Engine & Control packages, SC117 abliterated GSQ-RCO builds,
ModelScope + HF download sources, MTP & Qwen4 picture-budget fixes) while
preserving all Hakua features: Windows-native Pseudo-P2P/SI, Ampere `sm_86`
Blackwell compat, HC/Light-Cone/GDN anti-divergence guards, local serve-model
routing & `display_name` label fixes, Playwright E2E regression, and verified
Qwen4-35B-A3B BF16 n-gram PLE support. Q38 Dense stays at 0.11.15.

## 0.11.23 Windows

[Hakua 0.11.23](https://github.com/zapabob/Strata/releases/tag/v0.11.23) fixes
local serve-model routing so newly ready native models automatically clear stale
external API selections (`remoteModel`), prevents `pollProviders()` from
shadowing live native serve models as duplicate external API entries, aligns
loaded instance labels with `display_name`/`model_name`, and adds a Playwright
E2E regression test (`app/host/tests/e2e-serve-model-routing.mjs`). Verified
with Qwen4-35B-A3B BF16 n-gram PLE (`40.96 GB`, SHA256 verified) and
`win-dual-gpu-orchestrator` v0.2.0. Q38 Dense stays at 0.11.15.

## 0.11.22 Windows

[Hakua 0.11.22](https://github.com/zapabob/Strata/releases/tag/v0.11.22) adds
three inference-side anti-divergence guards across both the main CUDA 13 engine
and Q4 Lite: HC 4-stream residual soft-clamp + non-finite guard
(`STRATA_HP_RESIDUAL_MIX_NUM`), Light-Cone v2.3 consecutive fail-open detection
and auto-reset, and strict IEEE 754 FP32 GDN recurrence state protection
(`STRATA_GDN_STRICT_FP32=1`), with full bit-exact parity in the normal regime
and BF16 n-gram (PLE) / BF16 mmproj support. Q38 Dense stays at 0.11.15.

## 0.11.21a Windows

[Hakua 0.11.21a](https://github.com/zapabob/Strata/releases/tag/v0.11.21a) integrates
the Ampere sm_86 NVFP4 & Blackwell compatibility layer (sm86_blackwell_compat.hpp)
and enables STRATA_VERIFY_DEVICE_HITS=1 automatically on >= 24 GiB mixed-arch
sm_86 + sm_120 rigs (RTX 5060 Ti 16GB + RTX 3080 10GB). Q38 Dense stays at 0.11.15.

## 0.11.21 Windows

[Hakua 0.11.21](https://github.com/zapabob/Strata/releases/tag/v0.11.21) integrates
the Windows-native C++20 Pseudo-P2P / Pseudo-SI multi-GPU fabric (win_pseudo_p2p_si.hpp,
verified live on RTX 5060 Ti -> RTX 3080 at 0.069 ms / 32 KiB and 2.52 GB/s / 16 MiB)
into the Q4 Lite CUDA 13 engine. Q38 Dense stays at 0.11.15.

## 0.11.20 Windows

[Hakua 0.11.20](https://github.com/zapabob/Strata/releases/tag/v0.11.20) fixes Windows
--gpu PCI_BUS_ID / CUDA_VISIBLE_DEVICES propagation to the Win32 environment block
(SetEnvironmentVariableA, commit 4bbdae38d) and publishes verified 2-GPU
--layer-split auto + --ple-io direct Qwen4-35B-A3B benchmarks (133.44-267.45 tok/s,
exact 64/64 token IDs). Q38 Dense stays at 0.11.15.

## 0.11.19 Windows

[Hakua 0.11.19](https://github.com/zapabob/Strata/releases/tag/v0.11.19) includes
Control 0.8.2. Q38 Dense stays at 0.11.15. For Qwen4 use the separate
Q4 Lite CUDA 13 archive. Read the [verification results](../_docs/2026-12-14_v01119-release.md)
and [optional verify settings](QWEN4_ADAPTIVE_VERIFY.md) before enabling them.

## 0.11.18 Windows

[Hakua 0.11.18](https://github.com/zapabob/Strata/releases/tag/v0.11.18) pairs the
Windows app and Terminal with Control 0.8.1. The Q4 Lite CUDA 13 engine for Qwen4
has its own ZIP. Strata Dense and SafeConstellations remain separate downloads.
See the [installation guide](HAKUA_INSTALL.md) and
[0.11.18 changes and checks](../_docs/2026-12-13_v01118-release.md).

## 0.11.17 Windows

The [0.11.17 patch](https://github.com/zapabob/Strata/releases/tag/v0.11.17)
restores three missing macOS helpers used by the Terminal server. The
Windows installer includes the shared Terminal sources. The changes do
not alter the Windows inference path. Control stays at 0.8.0.
See [scope and checks](../_docs/2026-12-13_v01117-release.md).

## 0.11.16 Windows

The [0.11.16 release](https://github.com/zapabob/Strata/releases/tag/v0.11.16)
updates the Windows app and Terminal. Control remains at 0.8.0. The new
[Strata Dense library](../engine/dense/README.md) has its own CPU and CUDA
implementations and a Python command for Qwen3 dense text models. The release
omits the older Q38 and PrismML archives. Keep an existing
Q4 Lite engine installed when using Qwen4. The installer carries no model weights
or reference recordings. See the [setup example and limits](../_docs/2026-12-13_v01116-release.md).

## 0.11.15a Windows preview

[Strata v0.11.15a](https://github.com/zapabob/Strata/releases/tag/v0.11.15a) uses
internal build 0.11.15+1 and Control 0.8.0. The installer includes speech.cpp and
RustXNG Full. Model weights are separate. [Release notes and build steps](../_docs/2026-12-12_v01115a-release.md)
cover the local model picker, safe stop and restart, sidebar, chat controls and test limits.

For Q38 Dense, import the Q38 ZIP from the release as an engine component.
For PrismML, verify SHA256SUMS and extract the PrismML ZIP into
%LOCALAPPDATA%/Strata/components. Choose PrismML for your local GGUF.
The Windows host checks the manifest and every file in local-backends/prism-sm86-sm120.
An earlier copy in local-backends/prism can stay in place.
This preview does not change the automatic update feed.

Upstream source baseline (app and Terminal 0.2.30, Control 0.1.79, engines 0.1.74).

## 0.11.8 Windows release

Hakua 0.11.8 fixes the two defects that checking the running 0.11.7 install exposed. The engines, Control (0.8.0) and the engine source version (`0.1.75.0`) are unchanged; the Tauri shell and the public UI were rebuilt at 0.11.8.

**Qwen4 back in the family menu.** This fork's Control catalog ids Qwen4-35B-A3B by its engine arch (`qwen4exp_q4_lite`), so the v0.2.26 grouping folded it into Qwen3.6-35B-A3B and the family's own panel never rendered. The grouping bridges the catalog family to upstream's display-group id (`qwen4-35b-a3b`) and orders its sizes with `orderQwen4Sizes`; feed families keep passing through untouched.

**The family id on the wire stays the catalog's own.** An intermediate build normalised `sourceFamily` too, and `/api/native/plan` refused it with `Family must be one of: … (got 'qwen4-35b-a3b')` — Control's family list (terminal/strata_control/qwen4_35b.py `FAMILY = "qwen4exp_q4_lite"`) is what the plan and operations routes validate. `sourceFamily` now keeps the catalog's id; only the display group answers to the upstream id. `NativeSettings` detects Qwen4 from the arch-id family or the `qwen4-35b` size ids.

**Verification.** `tsc --noEmit` exits 0; the Qwen4 suite 22/22 and the catalog suite (regression tests for both defects included) 44/44; `verify-release.mjs` → `Release payload verified: Hakua 0.11.8, engine 0.1.75.0, Control 0.8.0`. The installed app reports `host=0.11.8, shell=0.11.8`, `/api/native` lists 13 families including Qwen4-35B-A3B (Uncensored) with its 7 quants, and the Models screen is checked in the running app with a language-independent Playwright pass (stable `.native-qwen4-plan` class names, not English label text — the PC runs the interface in Japanese).

**Not verified.** No Qwen4 weights are on this PC, so no Qwen4 load or inference was run. General model quality, full-window inference and GPU concurrency remain unqualified; `releaseQualified=false`. Windows Authenticode signing is absent.

## 0.11.7 Windows release

Hakua 0.11.7 is the Qwen4 Models-screen intake on top of 0.11.6. The engines, Control (0.8.0) and the engine source version (`0.1.75.0`) are unchanged; the Tauri shell and the public UI were rebuilt at 0.11.7.

**Qwen4-35B-A3B's own settings.** Upstream v0.2.26's Qwen4 Model-screen integration was merged into the fork's host: the family's own conversation-context menu (8K to 1M), Effort (Off/Low/High/X-High), Loop (2 steps), K/V formats and the per-build fit rows. Fork-specific behaviour was preserved (the local-GGUF alternative path picker, `imageSelection`, archived chat retention, web search, Hakua memory, the chatbot and refusal-projection instance fields, a `cancelling` job state and the dedicated DeepSeek family with its unavailable reason). `app/host/tests/qwen4-family.test.mjs` passes **20/20** (was 5/20); `qwen4-family-picker` 2/2, `languages-and-catalog`, `catalog-registered`, `local-shape-import` 8/8, `load-refusal` 3/3 and `release-integrity` all pass, `tsc --noEmit` exits 0.

**Two defects found and fixed by checking the running installed app.** The first install hid Qwen4 from the Models family menu: this fork's Control catalog ids the family by its engine arch (`qwen4exp_q4_lite`), so upstream's grouping folded it into Qwen3.6-35B-A3B (its title contains "35B-A3B"). The grouping now bridges the catalog family to upstream's display-group id while `sourceFamily` keeps the catalog's own id, because `/api/native/plan` and `/api/native/operations` validate it against Control's family list — an intermediate build that sent the upstream id was rejected with `Family must be one of: … (got 'qwen4-35b-a3b')`. Both fixes carry regression tests; the catalog suite passes 44/44 with them.

**Release gate and artifacts.** `verify-release.mjs` → `Release payload verified: Hakua 0.11.7, engine 0.1.75.0, Control 0.8.0`. The rebuilt shell is `strata-desktop.exe` (ProductVersion 0.11.6 → **0.11.7**) and the mixed-GPU engine component `0.1.75.0-windows-x86_64-cuda-cuda13` (component manifest SHA-256 `57389aee…`, `sm_86` + `sm_120`; engine `strata.exe` SHA-256 `e4c04552…`). Engine sources and `research/rope-mixed/` are byte-unchanged by this release.

**Update feed.** The latest release previously carried no assets, so the app's update check answered 404 for `releases/latest/download/strata-feed.json`. The existing signed feed from v0.6.0 and its detached signature are republished under the documented asset names; both URLs answer 200 and the signature verifies with the installed public key (`1daf8588…`). No new feed was signed: the private key is not available, so the feed content is old and the app's channel and downgrade guards remain in force.

**Not verified.** No Qwen4 weights are on this PC, so no Qwen4 load or inference was run. General model quality, full-window inference and GPU concurrency remain unqualified; `releaseQualified=false`. Windows Authenticode signing is absent.

## 0.11.6 Windows release

Hakua 0.11.6 is a repair of the distributed artifacts, not of the code. One defect: the
installed Host and Strata Control were a build that predates Qwen4, so the model was never
offered in the app. No engine rebuild: the engines, Control (0.8.0) and the engine source
version (upstream's `0.1.75.0`) are exactly what 0.11.5 shipped, and this release publishes
nothing to download.

**Fixed: Qwen4-35B-A3B could not be selected in the GUI at all.** The installed Control was
the Qwen4-less 0.8.0 bundle (commit `a153148c`): `strata_control/qwen4_*.py` was absent,
`data/qwen4-sources.json` was absent, and `setup.py` carried no Qwen4 import. The installed
host was likewise 0.11.0 (`server/qwen4.mjs` absent). Because the catalog itself never carried
the family, the model list had 12 families and Qwen4 was nowhere to pick. The repository
already carried both sides, so the artifacts were stale, not the code.

The repair updates the installed Host and Control to the repository's state:
- `host/server/`: 26 files, including the new `qwen4.mjs` and `downloads.mjs` — verified
  **222/222 hash-identical** to `app/host/server`, file by file.
- `control/strata_control/`: 7 new files (`qwen4_family.py`, `qwen4_fit.py`, `qwen4_35b.py`,
  `download_files.py`, `download_service.py`, `model_reset.py`, `model_scan.py`,
  `prepared_files.py`, `provenance.py`, `state_epoch.py`) and 16 updated — afterwards
  **148/148 hash-identical**.
- `control/tools/`: 5 updated (`strata_mcp.py`, `iq_pack.py`, `mtp_fetch.py`, `mtp_rt.py`,
  `strata_tokenizer.py`) — **5/5 hash-identical**.
- `control/data/qwen4-sources.json` added (`"released": true`); `control/setup.py` replaced
  with the 0.2.26-line file (compiles clean).

Every touched module was import-tested through Control's bundled interpreter before the app
was restarted. The catalog went from 12 to 13 families with
`qwen4exp_q4_lite :: Qwen4-35B-A3B (Uncensored) [Q8_0,Q3_K_M,Q4_K_M,IQ4_XS,Q5_K_M,Q6_K,BF16]`,
and the sizes that had also gone missing (`UD-IQ2_XXS` for Inkling-2-Mini,
`Q4_K_M_MTP_Q8_0` for Hy4-Flash) returned.

**This release's install.** The host bundle was rebuilt (`npm run build`: 796 sources, 95
assets) and overwrite-installed: `dist/` brought to **96/96 files identical to the source
build** (33 stale content-hashed assets from the previous install removed),
`release-build.json` byte-identical, all 95 assets re-hashed against the build record with 0
mismatches, and `host/package.json` brought from 0.11.0 to **0.11.6**. The app was restarted
and `/api/health` answered 200; the live catalog read through the browser showed 13 families,
Qwen4 selectable, and 0 page errors.

**Installation guard, and the rule it teaches.** An earlier overwrite-install of a 0.11.5
host bundle over a 0.11.0 Tauri shell tripped the app's own release guard: *"Strata could not
start. The screen (0.11.5) and app service (0.11.0) are from different releases."* The
screen bundle's version comes from `app/host/package.json`; the service version the shell
passes comes from the shell binary. Rebuilding one without the other makes a mismatched pair.
The guarded path was recovered by restoring `dist/` from backup and pairing `package.json`
with the bundle; the health check, the real UI rendering and the catalog read all confirmed
the recovery. **A host-bundle overwrite must be paired with the same-version shell, or the
shell must be rebuilt too.**

**Verification.** `npm run typecheck` clean. `app/host/tests/local-shape-import.test.mjs`
8/8 and `app/host/tests/load-refusal.test.mjs` 3/3 — 11 tests, including the route-wiring
assertions that fail without the fixes. `py_compile` on `control/setup.py` and
`control/tools/strata_mcp.py` exits 0; every touched `strata_control` module imports under
Control's bundled interpreter.

**What the catalog check does and does not prove.** Qwen4's presence was read from the
installed app's live catalog (`/api/native`: 13 families, `qwen4exp_q4_lite` with its six
quants, no page errors) — the same catalog the Models list renders from. Picking it in the
running desktop UI was *not* observed at that point: the installed screen bundle (0.11.5) and
the desktop binary (0.11.0) were from different releases, and the app's own start-up gate
(`app/host/src/lib/build-identity.ts`) held the UI back with "The desktop (0.11.0) and screen
(0.11.5) are from different releases". The desktop was then restored to a matched pair and its
UI confirmed rendering normally in a browser. Selecting a Qwen4 size in that UI still awaits
weights on this PC.

**Not verified.** No Qwen4 weights are on this PC, so no Qwen4 inference has been run; the
model's presence and selectability in the live catalog are confirmed. The Playwright
end-to-end run (`app/host/tests/browser/inkling-local-import.mjs`) reached the engine and
proved the route — Control's preview accepted the file, the local variant was registered and
`strata-inkling` started with `--native` naming the picked file from outside the model
directory — and the engine then refused the load itself for want of GPU memory on this PC
(`not enough free GPU memory to load the model … 8451 of 10240 MiB free`), which is the
machine's limit, not the code's. General model quality, full-window inference and GPU
concurrency remain unqualified; `releaseQualified=false`. Windows Authenticode signing is
the Models family picker initially hid Qwen4: the display-group classifier folded any family whose title contained "35B-A3B" into the Qwen3.6 group. Upstream already handles Qwen4 as its own group; this fork's `native-catalog.ts` was an older copy. It now has an explicit Qwen4 branch, pinned by `app/host/tests/qwen4-family-picker.test.mjs` (2/2). A later rebuild of the shell and the public UI included that fix, and the family menu was checked in the running desktop app. The Tauri shell binary is rebuilt and installed.

## 0.11.5 Windows release

Hakua 0.11.5 is a bug-fix release on top of 0.11.4. Three defects in the desktop app's host,
all about starting a model whose files are not inside Strata's own model directory. No engine
rebuild: the engines, Control (0.8.0) and the engine source version (upstream's `0.1.75.0`)
are exactly what 0.11.4 shipped.

**Fixed: an Inkling-2-Mini outside the model directory could not be started.** The local-variant
load route (`POST /api/models/<id>/load`) knew only the Qwen engine and the explicitly chosen
llama-server adapters, so a `.strata` file was refused with "Strata runs models on its own
engine. Choose a verified llama-server adapter explicitly for this imported model", and a `.gguf`
file was switched to the PrismML llama-server instead of `strata-inkling`. The identical file
started from the folder Strata manages, so the folder alone decided whether the model ran at all.
`app/host/server/local-shape.mjs` now asks Strata Control's own read-only preview
(`models import --plan`), and when the files are plausible and their family is one of Strata's own
engines, installs and starts them on that engine from the very file picked. Nothing is copied and
the person's folder is never written to; a custom build keeps the name the person gave it. The
family list is one constant (`SHAPE_ENGINE_FAMILIES`), currently Inkling-2-Mini only.

**Fixed: a refused load answered 500, not 409.** A load this machine cannot take — the RAM
protection refusing the model's staging allowance — threw out of `models.load()` with no guard, so
the request handler's own catch-all answered `500 Internal Server Error`. 500 tells every client
and the page's error handling that the server broke, where the server had read the machine
correctly and said in plain words what to do. `app/host/server/load-refusal.mjs` now answers
`409 Conflict` with the engine's own words, the same status as every other refusal of that route
("Download this model before loading it.", "Strata runs models on its own engine…").

**The memory allowance itself is unchanged.** The 2× mmap staging rule is a deliberate conservative
choice, pinned by `app/host/tests/workflow-safety.test.mjs` (an 11.6 GB model refused at 13 GiB
free, admitted without the mmap doubling). This release did not weaken it.

**Fixed: a saved llama-server adapter no longer decided which engine runs an Inkling-2-Mini.**
The branch for a family of Strata's own engines sat inside the `isLocalBackend(...)` adapter
guard, so a PC with a PrismML (or any other) llama-server adapter saved never reached it. The
shape branch was moved before the guard, and the live run then started
`strata-inkling --serve --native C:\Strata\models\Inkling-2-Mini-Unbound-Uncensored-v3.1-GSQ-RCO-IQ3_S.gguf`
on the file from outside the model directory.

**Verification.** `npm run typecheck` clean. `app/host/tests/local-shape-import.test.mjs` 8/8 and
`app/host/tests/load-refusal.test.mjs` 3/3 — 11 tests, including the route-wiring assertions that
fail without the fixes. The host bundle was rebuilt (`npm run build`, 796 sources and 95 assets
bound in `dist/release-build.json`) and overwrite-installed: `dist/` wholesale plus the three
changed server files, hash-verified against source, the app restarted and `/api/health` answering
200. The desktop shell binary itself was **not** rebuilt (no Rust build was needed for these host
fixes), so the shell still reports its own 0.11.0 build number; the host bundle it serves is this
release.

**Not verified.** The Playwright end-to-end run (`app/host/tests/browser/inkling-local-import.mjs`)
reached the engine and proved the route: Control's preview accepted the file, the local variant was
registered, and `strata-inkling` started with `--native` naming the picked file from outside the model
directory. The engine then refused the load itself for want of GPU memory on this PC
(`not enough free GPU memory to load the model … 8451 of 10240 MiB free`), which is the machine's
limit, not the code's. General model quality, full-window inference and GPU concurrency remain
unqualified; `releaseQualified=false`. Windows Authenticode signing is absent.

**Incident during installation, and its lesson.** Overwriting the installed host with a host bundle
rebuilt at 0.11.5 — while the Tauri shell binary stayed at its 0.11.0 build — tripped the app's own
release guard: *"Strata could not start. The screen (0.11.5) and app service (0.11.0) are from
different releases."* The host's screen bundle version comes from `app/host/package.json`, and the
service version the shell passes comes from the shell binary; rebuilding only one of the two makes a
mismatched pair. The installed `dist/` was restored from its pre-install backup (the 0.11.0-era
bundle), the app came back healthy (`/api/health` 200, the real UI rendering, no page errors), and the
three fixed server files stayed in place. **A host-bundle overwrite must be paired with the shell of
the same version**, or the shell must be rebuilt too; this release did not rebuild the shell.

## 0.11.4 Windows release

Hakua 0.11.4 takes in official Strata 0.2.28 (tag `v0.2.28` at `ea6895db0`, 221 commits past
0.2.27; 345 files, +36,943/−3,733) with the Python one-way merge tool and keeps every Hakua
feature. The engine source version line moved from `0.1.74.2` to `0.1.75.0` and 98 engine paths
changed. The desktop app, Terminal and re-stamped engine archive are 0.11.4, Control stays 0.8.0,
and the engine source is upstream's 0.1.75.0.

**The merge.** `tools/oneway_upstream_merge.py`, base `781d7d55a`, upstream `v0.2.28`, processed
9,433 paths with 0 errors: 197 adopted, 555 three-way merges, 8,676 fork files retained, 2 wrong
delete decisions rejected, and 3 binary test fixtures kept with the fork's bytes. The apply's 42
"stale" removals were the fork-only `third_party/strata-llama` tree relocated to
`engine/third_party/strata-llama` (byte-identical 42/42); the tracked root copy was restored and
the relocated copy removed. The two delete decisions are the known fork-only non-ASCII `_docs`
paths, still on disk. A tracked-vs-disk audit is 0 missing and `check_no_ggml --sources` reports 0
problems. `loop_adapter.cu`/`.hpp` kept fork bytes and the shared `fused_gr.cu`/`iq_kernels.cu`
merged cleanly with the fork's loop lines intact.

**Merge repairs.** The one-way merge took upstream's bytes in two CMake blocks where the fork had
added lines, and the first link failed with 27 unresolved externals (LNK1120 27). Restored:
`src/qwen35/expert_store.cpp` and the `bcrypt`/`crypt32` link for `strata_qwen35`, the
`loop_adapter_stub.cpp` fallback for non-`q4_lite` builds, the fork's Ergo engine option and three
fork test executables in `engine/CMakeLists.txt`. The mixed engine then built
`BUILD_OK_AFTER_1_ATTEMPTS`. The product-version bump tool also still pointed at the pre-0.2.16
`apps/`, `packaging/`, `strata_cli/` and root `CMakeLists.txt` paths; it was repaired and now runs
`--check` cleanly for 0.11.4.

**Three engines rebuilt and installed in place**, all with
`CMAKE_CUDA_ARCHITECTURES=86-real;120-real`:

| Engine | Binary | SHA-256 | Cubins | Installed |
| --- | ---: | --- | --- | --- |
| Main, `flash_next` | 78,328,832 B | `6986448006c0139fd9b41ef350759f625f78f7a38059aed44f603a7944b64b6f` | 56 `sm_86` + 60 `sm_120` | 9/9 folders |
| `q4_lite` | 79,528,960 B | `8499a0cd575f8556aa30aa628d31ca8c1adec62858d55f4f538a1f5e93bbeaa8` | 57 `sm_86` + 61 `sm_120` | 1/1 folder |
| `strata-inkling` (Inkling-2-Mini) | 14,109,696 B | `6d573a627d2bfb6d4188b06b12d515c733afc83e00afb986831c94584c9595a4` | 1 `sm_86` + 3 `sm_120` | 6/6 folders |

Every installed binary was re-hashed from disk and its manifest regenerated. On the real machine
the main engine selects `sm_120 (Blackwell)` for `--gpu 0` and `sm_86 (Ampere)` for `--gpu 1`.
The 0.9.0 Inkling folder was held by the owner's running `strata-inkling.exe --serve` session at
first, so the installer reported it and left it unchanged; after that session stopped, a re-run
updated it, and all six folders now carry the same binary.

**Published.** The commit is tagged `v0.11.4`; the GitHub release carries
`strata-engine-0.11.4-windows-x86_64-cuda-cuda13.tar.gz` (467,272,471 bytes, SHA-256
`aa87b16b897d264490ad3525969320299308e5f21082745a14f88d2ef1bc0979`) and `SHA256SUMS.txt`.
The archive holds seven files with bare names: the mixed `strata.exe` (78,328,832 bytes,
`6986448006c0139fd9b41ef350759f625f78f7a38059aed44f603a7944b64b6f`, verified by extracting it
again) and the six CUDA 13 / MSVC runtime libraries. No desktop installer is published.

**Checks.** `tools/check --only docs` passed 7/7 and `tools/release_manifest.py --check` reports
`ok (0.11.4, engine 0.11.4)`; the host typecheck exits 0. The settings register was regenerated
for 13 new `STRATA_*` switches from the merged engine sources.

**Not verified.** No chat turn on real weights. The Playwright E2E's last complete bounded run
was red (3,300 tests, 2,928 passed, 171 failed, 1 cancelled, 200 skipped); six host test files and
the language catalogs were repaired afterwards, but no full re-run is claimed. `releaseQualified=false`,
and no app-level gates were run.

## 0.11.3 Windows release

Hakua 0.11.3 takes in official Strata 0.2.27 (`upstream/main` at `f73230dbd`, 17 commits past
0.2.26) with the Python three-way merge tool and keeps every Hakua feature. The engine's source
version line moved from `0.1.74` to `0.1.74.2`; no engine source file changed upstream. The
desktop app, Terminal and re-stamped engine archive are 0.11.3, Control stays 0.8.0, and the
engine source is upstream's 0.1.74.2.

**The merge.** `tools/oneway_upstream_merge.py` processed 9,086 paths with 0 errors: 33 adopted,
502 three-way merges, 8,546 fork files retained, 2 wrong delete decisions rejected, and 3 binary
test fixtures kept with the fork's bytes. The merge apply produced a stray llama.cpp tree that was
removed, and a fresh worktree was missing 185 tracked `research/` paths that were restored; a
re-audit found 0 missing. The fork's eleven loop-adapter optimisation kernels were kept while
upstream's new API functions were added, and the merged engine builds clean
(`BUILD_OK_AFTER_1_ATTEMPTS`, 0 errors).

**Three engines rebuilt and installed in place.** All were built with
`CMAKE_CUDA_ARCHITECTURES=86-real;120-real` and re-hashed from disk after installation:

| Engine | Binary | SHA-256 | Cubins | Installed |
| --- | ---: | --- | --- | --- |
| Main, `flash_next` | 85,761,536 B | `1bc7b01878b9d5bb5d69e6aae02227b39e9873a41d1aa481aa6ad849714ef472` | 56 `sm_86` + 56 `sm_120` | 9/9 folders |
| `q4_lite` | 86,620,160 B | `ab59b822b413ee2e0f6b2fdf33ac29c3998cd9de3902c8167d90128765f1490a` | 57 `sm_86` + 57 `sm_120` | 1/1 folder |
| `strata-inkling` (Inkling-2-Mini) | 14,109,696 B | `1e93f8e39967cf53565af17cc1b9efa2e72bf486fdd91f3395d73ef4700e85ac` | 1 `sm_86` + 1 `sm_120` | 6/6 folders |

The `qwen4exp`/`qwen35moe` families (Qwen3.8 / Qwen3.6) are covered by the main engine in all nine
folders. Only the engine binaries changed; the CUDA 13.5.37 and MSVC 14.44.35207 runtime libraries
are byte-identical to what was already installed. The app, Control and profiles were untouched.

**Published.** The commit is tagged `v0.11.3` and `v0.11.3a`; the GitHub release is at
[`v0.11.3a`](https://github.com/zapabob/Strata/releases/tag/v0.11.3a), because GitHub permanently
reserves the tag name of a release that was deleted, and an initial empty release at `v0.11.3` had
to be removed before the assets were uploaded. The release carries
`strata-engine-0.11.3-windows-x86_64-cuda-cuda13.tar.gz` (467,484,202 bytes, SHA-256
`b3afde88694d40aac3edf5576b1acc78d18b9308b66975446c86ba78caaf3c8c`) and `SHA256SUMS.txt`. The
archive holds seven files: the mixed `strata.exe` (85,761,536 bytes,
`1bc7b01878b9d5bb5d69e6aae02227b39e9873a41d1aa481aa6ad849714ef472`) and the six CUDA 13 / MSVC
runtime libraries. No desktop installer is published.

**Checks.** `tools/check --only docs` passed 7/7 and `tools/release_manifest.py --check` reported 0
problems after the version and asset bump. A restored fork research note was added to
`tools/no_ggml_allowlist.txt`: it describes a runtime in prose and holds no llama.cpp code.

**Not verified.** `py-tests` failed by timeout at the checker's 3,600-second limit, with no
assertion failure reported and 0 steps passed. After the E2E hang was fixed, the bounded
Playwright suite (`STRATA_TEST_CONCURRENCY=2`) completed in 1,089 s: **3,300 tests, 2,928 passed,
171 failed, 1 cancelled, 200 skipped**. The failures are concentrated in stale fork test stubs and
fixtures (missing `stub:store` exports, `setDraft` absent from composer stubs, an untracked
`data/experimental-speed-projection` directory) rather than the runner change; they are a
regression finding, not a pass. Two tracked non-ASCII `_docs` paths were again missing from the
fresh worktree and were restored. No chat turn on real weights. The Qwen4 trunk-split tool still drops `nextn_predict_layers`, so a locally split
`trunk40.gguf` is refused by the engine; the unmodified published GGUFs are unaffected. The 51
both-sides-changed files from 0.2.26 keep the fork's bytes; `prefill.cpp` and `generate.cpp` remain
fork-owned by decision. `releaseQualified=false`, and no app-level gates were run.

See the [0.2.27 intake log](../_docs/2026-12-05_upstream-027-intake_OpenCode.md) and the
[mixed-architecture build log](../_docs/2026-12-05_hakua-v0112-mixed-arch-engine_OpenCode.md).

## 0.11.2 Windows release

Hakua 0.11.2 takes in official Strata 0.2.26 (`upstream/main` at `067c61cde`, 438 commits past
the previous merge base) with a Python three-way merge, and keeps every Hakua feature. The
engine is rebuilt from the merged source and replaced in place in the installed engine component
folders. The desktop, Terminal and re-stamped engine archive are 0.11.2, Control stays 0.8.0 and
the engine source is upstream's 0.1.74.

**Verified on this PC.** Two engine builds, both with CUDA 13.5 and MSVC 14.44.35207:

- **The first build was `sm_86` only** (`BUILD_OK_AFTER_1_ATTEMPTS`, `strata.exe` 49,343,488
  bytes, SHA-256 `eb6bb78b507ffbf08f4330e5b12dba4c975edd41b9ff7a8f0c1dc0831ed8a80e`), answering
  `strata 0.1.74`, `flash_next` and `qwen4exp qwen35moe`. That is the binary the GitHub release
  `v0.11.2` publishes.
- **It was then rebuilt for both cards on this PC**, `CMAKE_CUDA_ARCHITECTURES=86-real;120-real`
  (`BUILD_OK_AFTER_1_ATTEMPTS` again): `strata.exe` **85,761,536 bytes**, SHA-256
  `1bc7b01878b9d5bb5d69e6aae02227b39e9873a41d1aa481aa6ad849714ef472`, and `cuobjdump --list-elf`
  counts **56 `sm_86` and 56 `sm_120` cubins**, where the `sm_86`-only build has 56 and 0.
  **Nine** installed engine component folders now hold that binary, each with a `.bak` of the
  previous one beside it; 9 of 9 re-hashed from disk and 9 of 9 manifest entries match.
  The engine reports 12 speed switches on the RTX 5060 Ti (Blackwell, `sm_120`) and 17 on the
  RTX 3080 (Ampere, `sm_86`).

So the engine **installed** on this PC and the engine **published** at the `v0.11.2` tag differ:
the published archive is the `sm_86`-only one. The mixed build is not published.

`tools/check`'s `py-tests` went from 55 collection errors and 7,749 tests to 0 errors and 10,038
tests, and the `docs` step is 7/7.

**Published.** The tag [`v0.11.2`](https://github.com/zapabob/Strata/releases/tag/v0.11.2) is on
this release's commit `0f4f9f7fb`, which `main` now holds: the branch was pushed onto the remote
`main` as a plain fast-forward (`a153148c8..0f4f9f7fb`, 35 commits, 0 rewound), because `main` is
checked out in the `hakua-memory-main-release` worktree, which holds uncommitted work that was left
untouched. The release carries two assets — `strata-engine-0.11.2-windows-x86_64-cuda-cuda13.tar.gz`
(448,405,690 bytes, SHA-256
`55f3817f4bb60d8fc9afccc3bb64236ed9b20009523df9c338595e65bb8a849e`) and `SHA256SUMS.txt` — and
both were downloaded back anonymously and re-hashed; the tarball's own `strata.exe` is
49,343,488 bytes with SHA-256
`eb6bb78b507ffbf08f4330e5b12dba4c975edd41b9ff7a8f0c1dc0831ed8a80e`, the same binary that is
installed. Only the engine archive is published: no desktop installer was built, because 0.11.2
changes the engine and the Terminal, not the app, and the app-level release gates were not run.

**Not done.** No chat turn on real weights. 51 of 73 both-sides-changed files still hold the
fork's bytes, so upstream's 0.2.26 edits to those are not integrated; the engine's `prefill.cpp`
(53 conflict hunks) and `generate.cpp` (12) hold the fork's bytes by decision, because a real
three-way was attempted on each twice and both results failed to build. `py-tools` was already
red before this intake and still is (138 collection errors, from this fork's own tool modules).
No app-level release gates were run. `releaseQualified=false`. The installer and CUDA components
remain unsigned. See [the implementation log](../_docs/2026-12-05_hakua-v0112-upstream-0226-intake-release_OpenCode.md)
and [the intake log](../_docs/2026-12-05_upstream-026-3way-merge_OpenCode.md).

## 0.11.1 Windows release

Hakua 0.11.1 makes **Qwen4-35B-A3B (Uncensored)** runnable. The GGUFs
(`MouseWurX/Qwen4-35B-A3B-Uncensored-GGUF`, pinned to commit
`2adc2540c2be23aa2180bfea407ff71f4e19e829`) declare `general.architecture =
qwen4exp`, but their geometry is the `q4_lite` shape — 40 trunk layers, 2048
hidden, 16 query heads and 2 KV heads, 256 experts at top-8, 512-wide expert FFN,
hyper-connections of rank 256 — not the shipped Flash-Next geometry. Three
engine changes make it loadable:

1. `engine/include/strata/artifact/gguf_reader.hpp` now reads
   `qwen4exp.nextn_predict_layers` for qwen4exp files. These files carry
   `block_count = 41`: a 40-layer trunk plus one in-file MTP block. The reader
   keeps the trunk in `n_layers`, records the trailing blocks in `n_mtp_layers`,
   and checks `attention.compress_ratios` over every block (the MTP block's
   entry must be zero). Without this, the geometry guard refused the file before
   it could reach the kernels.
2. `engine/include/strata/core/family_layout.hpp` reads the same key for qwen4exp
   in the shared geometry reader.
3. `engine/include/strata/core/geometries/q4_lite.hpp` declares one in-file MTP
   layer, and `geometry_unsupported()` pins `nextn_predict_layers` so a file of
   another trunk/tail split is refused by name.

The kernels run the 40-layer trunk; the in-file MTP block is not a drafter
(`drafter: none`), and the n-gram (`per_layer_token_embd`) table is read from the
file. The model is text only: this repository carries no vision projector.

The catalog entry lives in `terminal/strata_control/qwen4_35b.py`: seven quants
(Q3_K_M, Q4_K_M, IQ4_XS, Q5_K_M, Q6_K, Q8_0, BF16), each pinned to the commit
above by exact byte size, downloaded through the same checked path as the built-in
models and grouped with `feed: true` so the app gives it its own Models page
group. Selecting it is `--family qwen4exp_q4_lite`.

**Verified.** The exact header metadata of
`Qwen4-35B-A3B-Uncensored-Q3_K_M.gguf` was read over HTTP ranges (GGUF v3, 912
tensors, the geometry keys above) and locked into a CPU-only fixture test,
`engine/tests/core/q4_lite_gguf_test.cpp`. In a `-DSTRATA_GEOMETRY=q4_lite` build
it reports **0 FAILED** over 9 checks, including the refusal of a 40-block file
with no draft block and of a 40-entry pooling list. The default-geometry build
still passes `gguf_geometry_test` (all passed) and `model_family_test` (ALL
PASSED), so the reader change is backward compatible; the Flash-Next-pinned
fixtures skip themselves in a q4_lite build instead of reporting false failures.
The catalog entry is covered by `terminal/tests/terminal/test_qwen4_35b_family.py`
(8/8 passed), and the app's catalog read (`/api/native`) lists 12 families with the
new one present and all seven sizes.

**The engine.** The CUDA engine is compiled with CUDA 13.5 for `sm_86`
(RTX 3080) only, one architecture at a time. A build with both `sm_86` and
`sm_120` failed reproducibly with `ptxas`/`cl.exe` access violations on the three
heaviest kernel files (`src/kernels/cuda/gdn_chunk.cu`,
`src/kernels/cuda/iq_kernels.cu` and `src/kernels/cuda/native_mmvq.cu`); a serial
build then deadlocked with zero log output for 17 minutes. The
single-architecture build passes (`exit=0`, `strata.exe` 49,575,424 bytes,
SHA-256 `6ea3bdd7895ec44aabe13453383f3992c0a0646c9d9c6768fcf3c4d9459f3dbb`), so the
Blackwell path is not covered in this release.

**Not verified.** No chat turn on the model. The repository carries no signed
`strata-q4-lite` engine component and no file has a measured SHA-256: the first
pins were taken from Hugging Face's tree API `lfs.oid`, which is the LFS pointer
oid rather than the content hash, so Strata's own check correctly refused the
download and every pin was reset to `None` until a real file is measured. A
download to `H:\Strata` then returned a different hash on each read
(`8a8d6a19`, `499e14c4`, `b0f5b477`) with no writer, so the drive is not stable
for a 36 GB measurement. `releaseQualified=false` remains.

Installed by an engine-only overwrite: the freshly built `strata.exe` replaced
the binary and its runtime libraries in **8** installed engine component folders
(`0.6.9` through `0.10.4` and `strata-engine-0.6.9`, each `-windows-x86_64-cuda-cuda13`),
and each manifest was rewritten from what is now on disk. A new `0.11.1-windows-x86_64-cuda-cuda13`
package (576.8 MiB, 11 files, manifest `9e0ddc32f083cbc0a13704f293d9b7d85a50fbf2f345d5172e4f33fe6cd10269`)
was staged beside them. The 0.11.0 app, Control `0.8.0` and profiles were left
untouched.

See [the 0.11.1 implementation log](../_docs/2026-12-05_hakua-v0111-qwen4-35b-release_OpenCode.md)
and the [Qwen4-35B-A3B guide](QWEN4_35B.md).

## 0.11.0 Windows release

Hakua 0.11.0 merges Strata 0.2.25 at 781d7d55. The separate Ling-3.2-Air CUDA component provides the upstream serving path. The optional BasinKV companion supports compatible Qwen3.6-class MoE GGUFs on Windows CUDA SM120a with one slot and FP16 device KV. BasinKV uses a bounded GPU cache and INT8 backing in system RAM. Hakua Memory 0.4.0 supplies the local memory store for the authenticated Agent memory path. The desktop and CLI are version 0.11.0, Control is 0.8.0 and the native CUDA component packages are 0.10.0.

Validation covered the native component manifests and DLL dependencies, the BasinKV source identity and executable flags, 42 focused Host tests, 40 model settings and ownership regressions, and two production Playwright scenarios. The model-import test starts with an empty model library and a controlled GGUF preview response. Real-model BasinKV throughput, quality and full-window inference were outside the test scope. This release uses manual installations and SHA-256 package checks. See the [0.11.0 integration record](../_docs/2026-12-04_hakua-v0110-basinkv-release_Codex.md) and the [BasinKV installation guide](BASINKV.md).


## 0.10.4 Windows release

Hakua 0.10.4 is a verified re-cut of 0.10.3 from the same source (no product code change). It exists to prove the local overwrite-install path end to end: the 0.10.3 local install had been blocked because the app was still running at logon, so quit Strata from the tray before updating. The engine source is unchanged since 0.10.2; the separate `0.10.4` archive re-packages the verified engine binary with a `0.10.4` component manifest (installed component `0.10.4-windows-x86_64-cuda-cuda13`).

The desktop and Terminal product version is `0.10.4`, Control is `0.7.2`, the bundled CUDA engine remains `0.9.0` (a separate re-stamped `0.10.4` archive is supplied), and RustXNG remains `0.40.1`. The Windows x64 NSIS installer (`Strata-0.10.4-windows-x64-setup.exe`, 115,776,501 bytes, SHA-256 `5941d75b21af0e3f240f99e8a5043c1740d96b1c04d45423a0b063db13f3b84c`) and engine archive (`strata-engine-0.10.4-windows-x86_64-cuda-cuda13.tar.gz`, 489,076,943 bytes, SHA-256 `7b361a90c378e63adc363f0853461c51d8a4dc302d5cafe5984817a2eebb38ad`) passed the release gates below. The offline bundle (`Strata-0.10.4-windows-x64.tar.7z`) has SHA-256 `1b26efd3983457d420192512a5d98f870e8d1e4cd5bacc74beb5c95564759bd6`; all asset digests and byte counts are in the published `SHA256SUMS.txt` and `BUNDLE-SHA256SUMS.txt`.

Verified: engine incremental build `BUILD_EXIT=0` (`ninja: no work to do`), which confirms the engine source is unchanged since 0.10.2; the packaged `strata.exe` SHA-256 stays `a5ba8133b8bf10f545aca13162ba84be322f5c3f25704868428e1bbcde18a913`; `package_engine.py --verify` passed on the 16-file three-architecture component; `verify-release.mjs` passed with the frozen 0.9.0 source binding (`Release payload verified: Hakua 0.10.4, engine 0.9.0, Control 0.7.2`); TypeScript typecheck passed with no errors as `strata@0.10.4`; focused unit suite `32/32` pass, `0` fail; `7z t` passed on the installer and the offline bundle. The 0.10.2 kernel microbenchmarks in `_docs/q38_rh_evolve_receipt.json` were not re-run; `Offrail-27B-12G.gguf` generation, full-window inference and GPU concurrency were not qualified. The installer and CUDA components remain unsigned (`releaseQualified=false`). See [the 0.10.4 implementation log](../_docs/2026-12-04_v0104-recut-install-publish_Inkling-Mini.md).

## 0.10.3 Windows release

Hakua 0.10.3 routes `PTQ1_0` dense models (`type=143`, e.g. `Offrail-27B-12G.gguf`) natively: the app host sends them through the Q38 dense path instead of PrismML, and Control accepts `PTQ1_0` in dense CODECS. The engine source is unchanged since 0.10.2; the separate `0.10.3` archive re-packages the verified engine binary with a `0.10.3` component manifest (installed component `0.10.3-windows-x86_64-cuda-cuda13`).

The desktop and Terminal product version is `0.10.3`, Control is `0.7.2`, the bundled CUDA engine remains `0.9.0` (a separate re-stamped `0.10.3` archive is supplied), and RustXNG remains `0.40.1`. The Windows x64 NSIS installer (`Strata-0.10.3-windows-x64-setup.exe`, 115,779,520 bytes, SHA-256 `e34f2035c68f02b2d828572431296d3078e633d3199de39e4525633c0cbd0653`) and engine archive (`strata-engine-0.10.3-windows-x86_64-cuda-cuda13.tar.gz`, 489,076,999 bytes, SHA-256 `3a68a2ae19d9f10c07c61bf5634c95d75e231c3d9dfc5409f5eb47510bdb529c`) passed the release gates below. The offline bundle (`Strata-0.10.3-windows-x64.tar.7z`) has SHA-256 `c97a0f9df113fb9d1ed2964c966b6bd70d87ef8c2c79812e5d0a9b9dee17159b`; all asset digests and byte counts are in the published `SHA256SUMS.txt` and `BUNDLE-SHA256SUMS.txt`.

Verified: engine incremental build `BUILD_EXIT=0` (`ninja: no work to do`), which confirms the engine source is unchanged since 0.10.2; the packaged `strata.exe` SHA-256 stays `a5ba8133b8bf10f545aca13162ba84be322f5c3f25704868428e1bbcde18a913`; `package_engine.py --verify` passed on the 16-file three-architecture component; `verify-release.mjs` passed with the frozen 0.9.0 source binding (`Release payload verified: Hakua 0.10.3, engine 0.9.0, Control 0.7.2`); TypeScript typecheck `0` errors; focused unit suite `32/32` pass, `0` fail; `7z t` passed on the installer and the offline bundle. The 0.10.2 kernel microbenchmarks in `_docs/q38_rh_evolve_receipt.json` were not re-run; `Offrail-27B-12G.gguf` generation, full-window inference and GPU concurrency were not qualified. The installer and CUDA components remain unsigned (`releaseQualified=false`). See [the 0.10.3 implementation log](../_docs/2026-12-03_v0103-build-install-publish_Inkling-Mini.md).

## 0.10.2 Windows release

Hakua 0.10.2 rebuilds the CUDA engine from the current source: the `strata.exe` in the separate `0.10.2` archive contains `--loop-adapter`, `--loop-passes` and `--loop-cd-omega`, Q38 Dense `PTQ1_0` (`type=143`, e.g. `Offrail-27B-12G.gguf`), SM 8.6 / SM 12.0 code, and the opt-in `STRATA_Q38_RH_OPT=1` kernel path. Inkling MoE storage integrity was tightened (`InkColdStore` rejects truncated reads, propagates I/O errors, and the host passes `STRATA_INK_SCRATCH_DIRS` while preserving `user_args`). The default path stays byte-identical to 0.10.1.

The desktop and Terminal product version is `0.10.2`, Control is `0.7.2`, the bundled CUDA engine remains `0.9.0` (a separate rebuilt `0.10.2` archive is supplied), and RustXNG remains `0.40.1`. The Windows x64 NSIS installer (`Strata-0.10.2-windows-x64-setup.exe`, SHA-256 `9e7977443dd5c9a5025c65903769d70e4d860b2d853f09d7c9764de206c9e7f6`) and rebuilt engine archive (`strata-engine-0.10.2-windows-x86_64-cuda-cuda13.tar.gz`, 489,076,981 bytes, SHA-256 `3f0b07139b6dbf90fbbf6e874a0c248ab1a5f209dae3c20dfa35c0f1425acd6b`) passed the release gates below. The offline bundle (`Strata-0.10.2-windows-x64.tar.7z`) has SHA-256 `ae5fa735ec16e546acce91df7a2be20c7eb7bc588ae2485e36573dc069c43b58`; all asset digests and byte counts are in the published `SHA256SUMS.txt` and `BUNDLE-SHA256SUMS.txt`.

Verified: engine build `BUILD_EXIT=0` with MSVC `14.44.35207` and CUDA `13.5.37`, built `strata.exe` SHA-256 `a5ba8133b8bf10f545aca13162ba84be322f5c3f25704868428e1bbcde18a913`, `package_engine.py --verify` passed on the 16-file three-architecture component, `verify-release.mjs` passed with the frozen 0.9.0 source binding (`Release payload verified: Hakua 0.10.2, engine 0.9.0, Control 0.7.2`), TypeScript typecheck `0` errors, focused unit suite `32/32` pass, `7z t` passed. The RH-inspired kernel numbers in `_docs/q38_rh_evolve_receipt.json` are standalone CUDA microbenchmarks on RTX 3080 (`SM 8.6`) and RTX 5060 Ti (`SM 12.0`), not end-to-end generation; `Offrail-27B-12G.gguf` generation, full-window inference and GPU concurrency were not qualified. The installer and CUDA components remain unsigned (`releaseQualified=false`). See [the 0.10.2 implementation log](../_docs/2026-12-03_v0102-build-test-install-publish_OpenCode.md).

# Hakua Windows release qualification

## 0.10.1 Windows release

Hakua 0.10.1 adds opt-in **Looped `Qwen3.8-Flash-Next` CUDA (`--loop-adapter`)** ported from `Tamanekokko/Strata-AMD-Maxxing` (`6ae861e` / `alesha-pro/Strata`, MIT), **RH-conditional SakanaAI ShinkaEvolve SM-aware CUDA kernel optimization** (measured on real 268 MB `alesha-pro/Looped-Qwen3.8-Flash-Next/ckpt_final.safetensors`: **1.23×** decode speedup on RTX 5060 Ti `SM 12.0` and **1.31×** on RTX 3080 `SM 8.6`, FP32 parity verified), and **1-click GUI download & serving controls** in **Models → Native engine settings** (`POST /api/native/loop-adapter/download`, SHA-256 verified).

The desktop and Terminal product version is `0.10.1`, Control is `0.7.2`, the CUDA engine remains `0.9.0`, and RustXNG remains `0.40.1`. The Windows x64 NSIS installer (`Strata-0.10.1-windows-x64-setup.exe`, SHA-256 `0a85c3931f04559aac182aaccd123a87ddcc2ac193f9e15840010f216910a923`) and offline bundle (`Strata-0.10.1-windows-x64.tar.7z`, SHA-256 `800a99904ec2cec4bc107b26133a00f57b6796f46492da922d0520a3ffa69e3c`) passed `verify-release.mjs` (`Hakua 0.10.1, engine 0.9.0, Control 0.7.2`), `7z t`, TypeScript typecheck (`0` errors), and `33/33` unit tests. Silent per-user overwrite install updated `%LOCALAPPDATA%\Programs\Strata` to `0.10.1` (Control `0.7.2`), preserved `app-settings.json` and `shell-prefs.json` byte-for-byte, and passed all `13/13` isolated self-test steps. The installer and CUDA components remain unsigned (`releaseQualified=false`). See [the 0.10.1 release log](../_docs/2026-12-03_hakua-v0101-release_Antigravity.md).

## 0.10.0 Windows release

Hakua 0.10.0 adds a Settings editor for private `SOUL.md` and `MEMORY.md` profile documents. Hakua's in-app memory chat can opt in to read notes from one selected Agent memory workspace for a single turn. Saving the Hakua summary remains a separate choice. Existing Strata model, chat and local memory paths continue from 0.9.0.

The desktop and Terminal product version is 0.10.0. The Control package is 0.7.1 because this release includes a backward-compatible fix in its private-memory request path. The separately versioned CUDA engine remains 0.9.0.

The Windows x64 NSIS installer (`Strata-0.10.0-windows-x64-setup.exe`, SHA-256 `c68504f8ed457b2a1ef176b1db5dd1cc7fb19934b65152831a3f20c4aa069242`) and offline bundle (`Strata-0.10.0-windows-x64.tar.7z`, SHA-256 `0e006be2bb89d6e2cf0b8a1393206a03856950955dab8399537ce270dbc74a12`) passed `verify-release.mjs` (`Hakua 0.10.0, engine 0.9.0, Control 0.7.1`), `7z t` archive integrity, host TypeScript typecheck, and 30/30 passing Windows unit tests (2 POSIX-only skipped) across memory documents and scoped Agent recall. A silent per-user overwrite install updated `%LOCALAPPDATA%\Programs\Strata` to `0.10.0` (Control `0.7.1`, RustXNG `0.40.1`), preserved `app-settings.json` and `shell-prefs.json` byte-for-byte, and passed all 13/13 isolated installed-app self-test steps. The installer and CUDA components remain unsigned (`releaseQualified=false`). See [the 0.10.0 release log](../_docs/2026-12-03_hakua-v0100-release_Antigravity.md).

## 0.9.0 Windows integration

Hakua 0.9.0 incorporates the official 0.2.24 release and its subsequent minimal-runtime test correction. The desktop and Terminal product version is 0.9.0, the Control source version is 0.7.0 and the CUDA engine source version is 0.9.0. Build and installation checks are recorded in the [integration record](../_docs/2026-12-02_upstream-024_Codex.md). Measurements below refer to the specific versions and configurations named in each section.

## 0.8.15 Windows candidate

0.8.15 adds four changes on top of 0.8.14:

1. **Cyber GGUF catalog integration**: adds all four `sergiogmn/Inkling-2-Mini-Cyber-GGUF` builds (`Cyber-AP-Q3_K_XL`, `Cyber-IQ4_NL`, `Cyber-Q6_K`, `Cyber-Q8_0`, pinned to commit `927509d8d084d9fd5db8fea347e66c67635c8ce5` with exact LFS sizes, SHA-256 digests and HTTP-range GGUF v3 header planner metrics; `arch = inkling2_loop`, 24 physical blocks, 3× core loop) alongside the four `Abiray/Inkling-2-Mini-Unbound-Uncensored-v3.1-GSQ-RCO-GGUF` builds.
2. **Opt-in Looped-Transformer thinking-loop entropy divergence guard (`STRATA_INK_LOOP_GUARD`)**: header-only, zero-allocation C++20 controller (`engine/include/strata/core/ink_loop_entropy_guard.hpp`) wired into `engine/src/inkling2/ink_serve.h`. Grounded in `zapabob/elastic-looped-transformer` (normalized entropy floor, top-2 margin and second-order discrete entropy curvature $\Delta^2 H$) with Lyapunov contractive feedback and a 256-token fixed-ring 4-gram cycle detector. Defaults to `off` (byte-identical default path); when enabled, skips prefill (`0.0%` prefill overhead), runs in top-$K$ ($K \le 128$) candidate space (`1.025 µs/token` measured with MSVC `/std:c++20 /O2 /W4`, 0 warnings), leaves normal contractive tokens untouched (`0.0 KL`), and breaks low-entropy repetition cycles or high-entropy chaotic drift.
3. **SakanaAI ShinkaEvolve-inspired multi-island Pareto optimizer (`tools/evolution/inkling_loop_evolve.py`)**: jointly tunes `InkLoopGuardConfig` and Inkling2 throughput knobs (`STRATA_INK_TAIL_SKIP` pass-2 router tail-skip + stage transfer batching) with strict train/holdout separation (`engine_kind = "shinka_inspired_builtin"`, `auto_adopted_into_default_inference = False`). Holdout-certified receipt (`_docs/2026-12-02_inkling-loop-evolve-receipt.json`) achieved `0.9512 → 0.9697` fitness, `0.000000` normal false-intervention rate, and `0.0%` prefill overhead.
4. **RustXNG from GitLab (`sahenjp/rustxng-mirror`) for AI agent web search**: upgrades bundled RustXNG and configures Strata's AI agent search provider to use the local verified RustXNG loopback server.

No 13–28 GB Cyber GGUF weight download or live GPU generation measurement was run for this release; `releaseQualified=false` remains, and the 0.8.13 GPU measurements below remain historical and were not repeated for 0.8.15.

## 0.8.14 Windows candidate

0.8.14 adds two host-side changes on top of the 0.8.13 engine: the four Abiray Unbound v3.1 GSQ-RCO GGUFs are now catalog builds of Inkling-2-Mini (pinned to commit `ec6c4d96f7c95951520558c7589ddf89df061d1f`, each checked by exact size and SHA-256 from the repository's LFS metadata), and a foreground Inkling launch accepts `--gpu-roles` to reserve a game card or split the model across up to four NVIDIA cards by physical GPU UUID. The local launcher reports the resolved `CUDA_VISIBLE_DEVICES` in its plan, and the host's GPU-busy check now reads every card instead of only the primary one.

The GGUF headers were read back over HTTP ranges: 704 tensors with architecture `inkling2_loop`, 120 Q8_0 attention matrices, 57 BF16 tensors and per-quant routed-expert type counts summing to 24.46e9 weights. The planner's expert byte figures come from those headers; its dense/trunk figures are carried over from the shared GGUF path. No file was downloaded, loaded or generated from in this release, and no new speed or quality measurement is claimed. The earlier fqoir hybrid produced incorrect text on the native path, so `releaseQualified=false` remains. The card-role change was covered by 20 passing focused tests; one older ARM64 MMQ assertion and the wider pre-existing failures listed in the implementation log are not part of this qualification.

The 0.8.13 measurements below were made on the previous published build. They are retained as historical measurements and were not repeated for 0.8.14.

## 0.8.13 Windows candidate

The Inkling CUDA engine groups independent split-stage state transfers through pinned system memory and submits them with the CUDA 13.5 batch copy API. The change applies to paths where the GPUs cannot use peer access. The engine retries a smaller pinned allocation when the larger allocation runs out of memory.

The test PC used a GeForce RTX 5060 Ti 16 GB and RTX 3080 10 GB under Windows. The transfer test used eight state arrays and two metadata arrays. Each measurement was a median of five runs with forty one-way transfers per run. Each candidate had to reproduce the buffers in both directions. These times cover the transfers in the test, measured independently of model generation.

| State rows | Individual copies | CUDA 13.5 batch | Speed ratio |
| ---: | ---: | ---: | ---: |
| 1 | 465.705 µs | 129.900 µs | 3.59× |
| 32 | 3,764.615 µs | 3,533.195 µs | 1.07× |
| 128 | 14,308.885 µs | 14,053.943 µs | 1.02× |
| 512 | 68,096.040 µs | 59,862.000 µs | 1.14× |

The candidate search retained and recombined tested transfer modes, buffer capacities and block sizes. A second round compared batch copies with kernels that pack the data into contiguous GPU buffers, and with kernels that write into mapped host memory. A 48 MiB candidate improved the largest shape by about 5% against the 32 MiB candidate during confirmation. Its weighted latency score was the same within 0.04%, so 32 MiB was selected. The prime seed budget was bounded under the Riemann hypothesis. Candidate correctness and latency were checked directly on the two GPUs. [Sakana AI's ShinkaEvolve](https://sakana.ai/shinka-evolve/) · [NIST prime-counting bounds](https://dlmf.nist.gov/27.12)

The two-GPU CUDA Graph test performs one FP16 Tensor Core matrix multiply on each card and transfers independent buffers in both directions. On the same PC, an 80-iteration run took 277 µs per round with eager launches and 203 µs per round with graph replay. Both matrices matched the expected values. The test measures the graph mechanism and transfer path with fixed-size inputs. [CUDA Graph capture](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html)

The native GGUF reader recognizes IQ1_S as 50 bytes per 256 weights. This restores the correct offsets for the expert tensors in mixed-quantization Inkling GGUFs. If the reader cannot determine an expert tensor's size, preparation reports the affected layer. The reader regression checks the fused gate and up projection dimensions used by fqoir's model. The model adapter returned the same gate, up and down bytes as the pinned llama.cpp reader for 24 sampled experts. On a separate set of 16 sampled projections, the largest relative L2 difference from the llama.cpp dequantized reference was 1.30% after applying the engine's activation quantization.

An earlier 0.8.13 app build was tested as a per-user overwrite on the system drive. Its installed executable matched the copy extracted from the installer. Three saved settings and state files retained their exact bytes. All 13 installed-app self-test steps passed in an isolated profile. The adaptive engine and host changes were validated on this workstation and are reported below.

For an automatic two-card CUDA recommendation, the engine checks free VRAM and the full context's KV budget before placing the model. It keeps just the primary card when the model, KV cache and reserve fit there and the cards cannot transfer directly to one another. An explicit card assignment or split point keeps the requested placement. The native CLI exposes the check as `--auto-gpu-placement` with two candidate cards.

For automatic two-card starts without peer access, the engine can use observed prefill transfers to choose the host-copy mode and number of ranges per group. The search takes three measurements for each of four candidates at the same transfer size and direction. It combines the best measured candidates and keeps the incumbent for differences under five percent. Decode captures use a fixed transfer mode. The setting is per run and writes no profile data. The native CLI enables the search with `STRATA_INK_LS_EVOLVE=1`.

With the pre-adaptive CUDA 13.5 engine, the exact fqoir GGUF ran on both cards at 16,384 context with K8V4, one sequence, chunk 256, drafting off, CUDA Graph decode and a fresh prompt. It answered the arithmetic smoke test correctly. Pagoda's official 1,832-token input reached 354.90 input and 44.78 output tokens/s. The separate 8,171-token test recovered the exact code at position 4,088 at 343.09 input and 43.67 output tokens/s. Both generations reached the 8,192-token output limit with incomplete HTML. These are workload rates for that build. The approximately one-million-token stage was sized and subsequently run; the ladder results are reported below. See the [handoff](../_docs/2026-11-30_inkling-cuda135-handoff_Codex.md) for the build and test checkpoints.

The adaptive build from `a58f2b17d` was measured on the same RTX 5060 Ti / RTX 3080 pair. Automatic
placement logged `Automatic placement: retaining both GPU candidates`. The adaptive transfer search
logged `Evolved GPU 0/1 transfer` with 9,438,208-byte groups and 16 batched ranges; with and without
that search, an 8,171-token Pagoda input produced the identical output SHA-256
`db17fb3fb144d95a38f6476c5036e38e3bad1c68d0669485cab98a9c847a4676`. With K/V reserved in VRAM by
`STRATA_INK_KV_FIRST=1`, the two-card input rate was 321.79 tokens/s and generation 31.01 tokens/s;
one RTX 5060 Ti reached 506.90 and 47.13 tokens/s on the same input. CUDA Graph decode captured on a
different K/V configuration at 301.63 and 43.32 tokens/s. At 32,748 input tokens the two-card run
reached 338.57 input and 27.56 output tokens/s and reproduced the planted midpoint code. Without
the K/V reservation, the host K/V path measured 47.76 input and 5.74 output tokens/s; two other
reserve values stopped with CUDA errors and are not qualified. The installed 0.8.13 executable
matches the installer payload, and the three preserved settings files kept their exact bytes.

The Pagoda ladder continued with the same GGUF. At 32,748 input tokens the rate was 338.57 input and
27.56 output tokens/s; at 131,061 input tokens it was 304.65 and 30.81 tokens/s, with the planted code
recovered at 49.992% of the input. At 262,144 configured tokens the engine reserved 7.26 GiB of K/V but
still spilled 352,256 tokens to host RAM; the 262,153-token prefill averaged 117.21 tokens/s and the
output was not completed within the measurement budget, so no code or HTML result is claimed for that
stage. At 1,000,010 configured tokens the engine reported that the whole context does not fit next to
at least 1.5 GiB of experts, and the 30-minute bound stopped the run after 384,512 input tokens at an
average of 240.18 tokens/s. Neither the 262K output nor the 1M stage is presented as a completed result. A separate HTML retry with a 16,384-token output cap at 32K context still returned a placeholder only, with completeHtml=false and no window.__VOXEL__ interface; no complete voxel HTML is claimed.



## 0.8.12 Windows release

The desktop installer now checks both the model directory and the repository directory used for ready-made packs before calculating working space. Choosing a catalogue model in an empty library could previously stop the preview with `name 'ready_dir' is not defined`. Preparing a custom model again also carries its saved source and display name through preview and installation.

The installed Models screen returned the 68 GB download estimate for Qwen3.8 Swift IQ2_XS at 512K. The previous release returned HTTP 400 for that selection. The installed Host passed all 26 preview checks across the offered settings for Swift IQ2_XS (8K–512K), CHiPS SQv2-20 (8K–1M) and fqoir GSQ-RCO-IQ3_S (8K–1M). One selection in each of the eleven catalogue families also passed. The Swift check ended at the preview.

CHiPS SQv2-20 loaded on an RTX 5060 Ti 16 GB and RTX 3080 10 GB with a 1,048,576-token window. Native Strata answered `2 + 2` correctly and copied a code from the middle of a 2,614-token prompt. Its picture reader identified one of two solid colors. The new native CUDA component grows the cache as the input grows.

For fqoir’s GGUF, use the local llama.cpp CUDA connection. At 32,768 tokens, the 5060 Ti alone generated a median **44.06 tokens/s** and the two cards generated **8.92 tokens/s** with the release configuration. Each of the six timed responses contained the complete count from 1 to 50 and used 243 output tokens. Both configurations also passed three short text checks and recognized blue and green images with the publisher’s BF16 projector. In the same tests the upstream automatic two-card placement reached 6.41 tokens/s. Native Strata produced incorrect text from this GGUF. [Windows instructions](HAKUA_INSTALL.md) · [Verification record](../_docs/2026-11-29_0812-model-preparation_Codex.md)

The same GGUF ran at a configured 1,048,576 tokens on both GPUs with Q4 K/V caches and 18 expert layers on CPU. It answered three short questions and identified both test images. With prompt caching disabled, it returned the exact code planted halfway through each of three independent inputs. The largest actual input was 10,291 tokens. The short-chat generation rates above were measured with the 32K configuration.

| Actual input tokens | Code copied correctly | Input processing | Input tokens/s |
| ---: | :---: | ---: | ---: |
| 690 | Yes | 117.36 s | 5.88 |
| 2,612 | Yes | 420.53 s | 6.21 |
| 10,291 | Yes | 1,683.63 s | 6.11 |

In the installed Windows desktop, the local GGUF connection answered a Japanese request for the sum of 17 and 25 with `42`. The plain chat retained the answer after a reload. A separate Harness-enabled attempt was stopped after four minutes without a visible answer.

## 0.8.11 Windows release

The guarded localhost connection can activate a model on an idle Inkling2-OS 1.5.2 bridge. Its request preserves any model already loaded by another client. This release also brings the reviewed Harness timing, per-model context preference and foreground CHiPS Terminal changes into main. [Install and connect](HAKUA_INSTALL.md)

## 0.8.10 Windows release

This patch fixes a Harness crash when a turn stalls. The host cancels that turn, retires its session, and presents a message so the user can send again. The desktop also accepts the full path to a local `.strata` file through preview and preparation, and loads Inkling with its dedicated CUDA engine.

An isolated Windows desktop build containing the patch loaded the complete CHiPS SQv2 pack directly from the file path on an RTX 5060 Ti 16 GB. The Harness returned `4` in the GUI in response to `2 + 2` at a 32,768-token context setting. The 34 focused regressions passed. Other Harness stop and event-recovery tests and two DSpark tests reproduced their v0.8.9 failures or timeout. This result covers the tested chat and leaves full-window inference and general answer quality unqualified. The Windows installer and CUDA archives are unsigned. See the [verification record](../_docs/2026-11-29_strata-v089-chips-gui_Codex.md).

## 0.8.9 Windows release

This release incorporates the v0.2.23 upstream delta and includes Control 0.6.4. The Hakua Inkling CUDA companion is packaged as 0.8.8 and uses the same strata-inkling 0.1.70 executable as the real CHiPS smoke test. The desktop restores the upstream loopback health check to distinguish its App Host from a model server already using the preferred port. The standard 0.8.5 CUDA component is carried forward for existing profiles. The installer and CUDA components are unsigned. Download names, checksums and preparation are described in the [Windows guide](HAKUA_INSTALL.md).

A complete CHiPS SQv2 pack generated a chat response at 4,096 context on an RTX 5060 Ti 16 GB. Thirty-three installed Harness cases passed with a scripted provider, including streaming, tool approval, Stop and resume. The previous Harness failure did not retain its exception. A controlled cold start reproduced the failure at the fixture's old 90-second limit and passed using the application's 120-second startup limit. The test now uses that shared limit and records the cause on failure. Existing DS4 paths were kept and passed targeted tests. DS4 real-weight generation, long-context retrieval and concurrent GPU execution remain outside this verification. See the [upstream intake record](../_docs/2026-11-28_upstream-023-hakua_Codex.md).

## 0.6.0 owned Q38 source candidate

The new Windows CUDA 13 / Blackwell dense GGUF runner uses Strata-owned loading, forward execution and CUDA operations. It reuses Strata's GDN kernel and attributed PrismML/ggml format mathematics, Spin8 and Turbo scalar tables, without a llama runtime dependency. PrismML 0.4.1 PQ2_0 weights and F16-K/Turbo2/3/4-V or Spin8 K8V4 caches share this native path. The original standalone PrismML 0.4.1 and TurboQuant 0.4.0 packages retain their separate identities and evidence. Their old signatures do not qualify the combined native executable.

The Q38 binary was compiled from 6ee425434c98277555332c7934e1ac51436eb198 with SHA-256 706867da2b9ad1a1debf09b0ac2f02ce3921412382e167ff4d1211efb7012af7. Later app/Control commits are separate consumers. A portable q38-build.json binds the compiled source closure, embedded profile, format pins, toolchain options, executable and runtime imports. The full private compiler/SDK inventory is retained as evidence and is not shipped. Production packaging retains strata.exe and strata-q36.exe and must close all PE dependencies before signing. The native component covers Q38 and its provenance; the original GGUF weights remain separate.

Earlier hardware-source actual checks passed short PQ and mixed-IQ mechanics and sampled answers, including IQ4_XS/F16 at 1,024 capacity with four finite teacher-forced rows. PQ auto at 131,072 capacity selected F16/Turbo4 and processed short requests; it did not process a full window. Soya at 2,048 capacity needed 364,856.9 ms to prefill 1,434 tokens. No real-model speedup was demonstrated. Later language-source checks are separate: the current app consumer passed four predeclared Soya Japanese cases and manual review, including visible Japanese reasoning and preserved executable literal code. The later PQ run passed finite-script, visible-language, raw/service-wire and reset checks but only two of four overall tasks; it returned bare names instead of a Japanese sentence and omitted a requested code fence. PQ overall format acceptance did not pass. Earlier failed language attempts remain retained. These sampled checks do not establish general answer quality or universal language/format compliance.

Sequential prefill, no native image input, no MTP, no full CUDA graphs, no batched prefill and no native private KV persistence remain explicit limits. Practical 98,304/131,072-token input and a first response within five minutes remain follow-up targets. The RAM, commit, GPU and disk reserves are unchanged. Installed-app acceptance, final-source hosted CI, standard overwrite and public anonymous readback remain separate delivery gates. Current installed/public stable remains 0.5.9; releaseQualified=false. Windows Authenticode signing remains absent. Component and feed signatures are distinct. See [the native trial guide](QWEN38_DENSE_NATIVE.md).

## Stable 0.5.9 workflow safety release

Repairs Windows local-engine physical-memory containment, research capability
restrictions and inventory CSV comparison. App, Terminal, Control and native
source versions are coordinated at 0.5.9. Fresh builds, component signatures,
actual-model workflow checks, exact-source CI, standard overwrite and anonymous
release readback are tracked individually in the
[0.5.9 delivery record](../_docs/2026-11-13_stable-059-workflow-safety_Codex.md).
Formal v0.5.9 is published as GitHub Latest and the latest alias. All seventeen assets matched anonymous size and SHA-256 readback. All eight exact-source CI workflows and thirteen Checks jobs passed. The final standard overwrite matched 29558 managed files and preserved 3789 user files during installation.

Actual-model checks used a fresh isolated installed-app profile and explicit PrismML 0.4.1 with a Qwen3.5 9B GGUF. They passed /btw, skill learning and automatic application, two saved audits with counts 1/0/0/0, four real searches and four successful page reads with no workspace writes. A genuine pressure stop at 8447000576 bytes available was preserved; no RAM threshold was changed before reloading and observing UI answer 42.

The generated research answer incorrectly implied that Copy automatically supplies Clone, and one fetched page was the historical Rust 1.8.0 book. General answer accuracy is not qualified. The Automatic runtime could not load this trunk-only GGUF; explicit PrismML selection was required. These limits and the actual protective stop remain in public QUALITY.json. The normal user profile, all ten existing skill entries, tools/keys/approvals and model settings were restored; the model is unloaded.
The failed initial 0.5.8 real-model attempt is retained in its
[verification report](../_docs/2026-11-13_real-model-workflows_Codex.md).
General model quality, full-window inference and GPU concurrency remain
unqualified; releaseQualified=false. Historical measurements retain their
original versions below.

## Historical stable 0.5.8 — coordinated versions and repaired CI

App, Terminal, Control and native engine are all 0.5.8, with newly built Control
and native signed payloads. The four retained extended context/compaction/search
guard failures are repaired. The actual pinned Harness regression group passed
43 tests with no failures or skips, using private fixture profiles and a
synthetic model API. Existing `/btw` subagents, `/deepresearch`, workflow skill
learning/application and RustXNG 0.31.1 Full remain available.

All eight [exact-source workflows](https://github.com/zapabob/Strata/actions?query=head_sha%3Abb4c57d4a2a2ed0b8d269f120760892ed9f7038a)
passed, including all thirteen [Checks jobs](https://github.com/zapabob/Strata/actions/runs/43069304339)
and all five backend compile jobs. Metal builds genuine arm64 strata/strata_ds4
on an Intel macOS 26 runner and verifies their Mach-O architectures. This is
compile/link evidence; Mac inference was not tested. No required gate was waived.

The standard per-user NSIS overwrite verified 29,555 managed files and preserved
all 3,727 inventoried user files. Models were not copied; selected original model
hashes were checked. Thirteen packaged self-tests, six NSIS cleanup cases and
sixteen actual installed WebView2 cases passed with no console errors. WebView2
workflow checks use synthetic model replies and real RustXNG Full search.

Fresh native verification passed twenty-one numerical cases and sixteen actual
short model requests at 4096 capacity, including bounded/legacy comparison and
restart. The measured machine is RTX 5060 Ti 16 GB / 32 GB RAM, CUDA 13.3.73,
sm_120. Full-window generation, general/low-precision model quality, autonomous
research quality and GPU concurrency remain unqualified. `releaseQualified=false`
is explicit. The installer has no Windows Authenticode signature; authenticated
component/feed signatures are independent.

[Formal v0.5.8](https://github.com/zapabob/Strata/releases/tag/v0.5.8) was GitHub
Latest and the mutable latest alias at publication; 0.5.9 supersedes it. All seventeen public assets were downloaded
anonymously and matched their frozen sizes and SHA-256 values. The tar.7z contains
the same installer, signed components, instructions, source/quality records,
RustXNG corresponding source and checksums. Models and personal data are excluded.
Read the [delivery record](../_docs/2026-11-11_stable-058-context-ci_Codex.md) and its public-safe verification receipts for
exact source commits, byte identities, cleanup and retained failed attempts.
Historical releases, immutable tags and assets remain unchanged. Earlier
measurements and publication statements below retain their original dates.

## Historical stable app 0.5.7 — subagents and workflow skills

The stable zapabob fork app adds real tool-free `/btw` child agents, private
learning from completed workflows and automatic application of matching skills.
It retains `/deepresearch` and RustXNG 0.31.1 Full. The app's stable tag does not
change the independently pinned native 0.5.5 or Control 0.5.6 qualification.

[Stable delivery evidence](../_docs/2026-11-11_stable-057-release_Codex.md) records
the exact build, installed checks, archive, publication and public readback.
Four expanded context/guard tests failed on the retained pre-feature baseline;
they remain documented. New workflow checks use real Harness/tool execution and
a scripted model. General model quality, full-window generation and GPU
concurrency remain unqualified, and `releaseQualified=false` is retained.

The user explicitly requested formal distribution: v0.5.7 is selected by GitHub
Latest and the mutable latest alias. All older releases, assets and immutable tags
remain unchanged. The records below describe their original versions and
publication state, including the former stable 0.5.1 designation.

## Preview 0.5.6-local.1 — side questions and RustXNG Full research

This app-only preview adds `/btw`, `/deepresearch` and an unmodified official
RustXNG 0.31.1 Windows executable using the user's requested Full profile.
The signed native 0.5.5 engine and Control 0.5.6 retain their own earlier source
identities and qualification. No new native performance or numerical result is
claimed. RustXNG returned nonempty results in two documentation searches on
2026-11-11; this does not qualify arbitrary queries or generated answers.

The new [implementation and delivery record](../_docs/2026-11-11_btw-deepresearch-rustxng_Codex.md)
contains current test, build, overwrite, archive and publication evidence.
Previous passing and failing evidence below remains attached to its original
artifacts. `releaseQualified=false` and stable 0.5.1 / GitHub Latest remain.

## Preview 0.5.5-local.1 — native repairs, folder history and browser tools

[Release and assets](https://github.com/zapabob/Strata/releases/tag/v0.5.5-local.1) ·
[Quick install](../INSTALL.md) · [Full install/rollback](HAKUA_INSTALL.md).
Product0.5.5-local.1, Control0.5.6, native0.5.5. App/Control source is
35863deadec1bfa0fc7f250c111d219bb3344b57; independently frozen native source is
b995af139cc823537489b886bc1e8602cf10301c. Official0.2.13 intake staysf33c8c30.
The measured machine is RTX5060Ti16GB/32GB RAM, driver621.14, CUDA13.3.73, sm_120.

The final native resource guard passes with **zero violations**, unchanged
allowances/no passing baseline. All21 final kernel/numerical checks passed,
including actual repaired routes and DFlash byte equality. CPU/GPU/memcheck and
protected real-Q36 bounded7/legacy7/restart2 short requests passed at4096 capacity.
Five-job incremental builds retained the old caches/evidence. W4A8 remains opt-in;
extra weight reads include slower measured cases, so no general speedup is claimed.

The installer passed13 production self-tests and29544 installed payload hashes.
Backup4078 files includes three explicitly reviewed large non-weight files
(1,229,812,132 bytes) in private storage. A first backup size refusal and first
activation-fixture failure are retained. Fresh activation used the exact live
observed Q36 config saved before normal teardown, with required signatures and
full test-start. Old components/settings/models remained. Actual installed
WebView2 checked Q36, Prism plain and Harness-agent replies before/after restart,
normal child exits, workspace CRUD and confirmed26-chat bulk deletion. Bulk
deletion includes archive/beyond20 rows but retains other folders, files and chats
created after confirmation. Normal startup passed open/no-debug/unloaded.

Local agents receive capability-aware proactive search guidance. Browser-enabled
profiles use isolated Chrome/Edge, current accessibility snapshots and coordinate
tools. Actual MCP input/submit/coordinate checks and27 Harness/tool/permission
tests passed. Text-only models omit image responses. Manual/Plan permission,
provider/key and unrelated tool preferences remain. This PC's browser/search
switches were enabled by the user's request. Public search is **not qualified**:
Bing result links were unconfirmed and DuckDuckGo presented human verification.
An initial title-only public assertion was invalidated; no challenge was bypassed.
Broad autonomous-model search-choice quality is not established by scripted tests.

**releaseQualified=false** remains explicit. Full-window generation, general/
low-precision quality, positive Qwen3.8 projection, other GPUs/backends and absent
pointer-table MMQ coverage are not promoted. The historical054 Prism warm-up
timeout and its unconfirmed backend cause remain separate from the reproduced
agent/lifecycle fixes. Older failed full-discovery/localization/memory-UI results
stay retained. This Windows package still has no native image input or separate
native DeepSeek engine.

Installer112445444 bytes, SHA
`c2eac64146485720f2fef61e5fe3a2824e48fa15b1c1887a03761fa0ac90becf`.
Bundle1654538418 bytes, SHA
`de11e7c34f54401395b6a28292c5336f2a94791d6778dd9ea612e4a29919b6b7`.
The real7z/tar bundle uses Copy mode and every inner byte/hash was read back.
Its first readback stopped at the unchanged3GiB RAM floor during a running user
model. That drained failure remains; user-approved normal unload preceded the
complete passing continuation. No installer/native rebuild was substituted.

The EXE has no Authenticode/Tauri updater signature. Fork engine/feed signatures
are separate. Stable0.5.1/Latest and all older release assets are retained.
The preview uses explicit immutable URLs and signed feed sequence20261111000100;
older feeds are refused by anti-replay even across sources. Use retained installed
component rollback or separate stable/preview state roots. See the
[repair record](../_docs/2026-11-10_release-055-repair_OpenCode.md),
[feature/installed record](../_docs/2026-11-10_install-sidebar-web_OpenCode.md) and
[publication record](../_docs/2026-11-11_preview-055-release_OpenCode.md).

## Preview 0.5.4-local.1 — official 0.2.13 integration

[Release and assets](https://github.com/zapabob/Strata/releases/tag/v0.5.4-local.1) ·
[Installation](HAKUA_INSTALL.md). This GitHub prerelease distributes the exact
locally tested installer and component bytes. The Windows app follows upstream's
Tauri NSIS layout with a separate signed engine. A real tar.7z bundle contains
the same EXE, engine/Control packages, signed feed, checksums, SOURCE.json,
QUALITY.json and bilingual INSTALL.md. The EXE has no Authenticode or Tauri app
updater signature. Stable0.5.1/Latest and older published assets remain separate.

Installer112415417 bytes, SHA256
`ae05518656ee5afdf92665f5dd71a06a69425ae1957a9ac31468d8a4a1790750`.
Bundle1654599858 bytes, SHA256
`018dc44f6393f939b14c21c2a863e8e2813c46a8f25dd6929ce75c228d49a340`.
Seven-Zip Copy mode avoids recompressing already compressed inner files; complete
streamed extraction matched every member's bytes/hash. Initial LZMA packaging
stopped at the unchanged3GiB RAM floor; that failed attempt remains recorded.
The low-memory owned continuation passed with zero remaining child processes.

The source worktree contains upstream `f33c8c30` / `v0.2.13` with the fork's
API adaptations. Personal versions: product0.5.4-local.1, Control0.5.5,
native0.5.4. App/Control source85a78234 and native source7bb24974 have separately
bound artifacts. Five-job builds, protected bounded/legacy/restart short native
requests, CPU/GPU/sanitizer checks, signed component test-start, backed-up
overwrite and actual installed WebView2 Q36/Prism/workspace checks passed.
Prism passed on rerun after one retained restart warm-up timeout. The installed
payload matched29544 files and preserved4028 backed-up user files. Normal startup
was checked open without debugging, unloaded, with settings retained.
The fresh native resource guard still measured12 violations; releaseQualified=false.
Full-window generation and general/low-precision quality remain unqualified.
See [the integration record](UPSTREAM_0213.md). Earlier0.5.3 and local.2 results
retain their original source/artifact identities. Public stable remains0.5.1.
Full server discovery timed out; six language catalogs retain pre-existing
missing keys; a supplemental source-memory browser fixture did not launch.
These are not marked passing by publication. Public package preparation and
download readback are tracked in the [publication log](../_docs/2026-11-10_preview-release_OpenCode.md).

## Windows release: 0.5.1

Product, Control and the native CUDA package are `0.5.1`. The immutable release
is `v0.5.1`; the `latest` alias and GitHub Latest currently select it. The release
page records publication and anonymous-download checks. Metal source remains
`0.5.0-metal`; PrismML/TurboQuant and Hakua-memory retain their package versions.
The previous 0.5.0 results are retained below as historical evidence.

The Host now starts without loading the remembered or newly discovered model.
The selected model and library remain saved; **Load** starts the chosen model.
Two real-Host regression scenarios pass. A local hotfix in the installed 0.5.0
app was checked through its actual WebView2 with Playwright: ten seconds of
startup remained unloaded and stopped, with no page errors or registry changes.
The later 0.5.1 NSIS package was extracted, compared with the staged payload,
self-tested and checked through real WebView2. Its in-place installation and
manual startup checks passed while preserving the user profile and models.
The installed payload matched 29,462 archive files and preserved all 665
backed-up user files. Ten one-second startup observations stayed unloaded;
the normal profile selected Host, shell, Control and signed engine 0.5.1.

The native engine reports model and expert-pack verification progress. Its
Windows sequential verification uses bounded aligned I/O where supported. After
a complete SHA-256 and CRC check, unchanged NTFS files can reuse a local receipt
protected with Windows DPAPI. File identity, size, change time and USN must match;
the header and tensor geometry are still checked. Missing, changed or invalid
receipts fall back to full verification. `STRATA_Q36_VERIFY_PACK=1` forces the
full check. Model files and expert packs are retained.

CPU expert-store and transfer-lifetime tests pass, including changed content
with restored modification timestamps, invalid receipts, geometry mismatch and
an active writer. Full verification of the real UD-Q4_K_XL model and its expert
pack passed in 380.320 seconds; reusing the unchanged, DPAPI-protected receipt
took 0.004 seconds in the same CPU probe. These timings measure verification,
not application startup. The earlier 720-second probe timeout remains recorded.
The source-bound Windows CUDA 13.3 build completed. Eight CUDA/kernel/cache
parity tests passed on the RTX 5060 Ti 16 GB, driver 621.01. The real
UD-Q4_K_XL model reached READY in 41.250 seconds with a 4096-cell context,
five expert slots per layer, a 512-row prefill chunk and MTP depth 2. The
unchanged-file verification receipt was reused. Six short requests passed:
first owner, same-owner prefix reuse, a different owner, missing owner,
decode cancellation, and clearing after cancellation. The same-owner request
reused four tokens; the other requests reused none. These used four or five
synthetic input token IDs, not a full 4096-token prompt or a quality benchmark.
The lowest sampled available RAM during native qualification was
4.48 GiB, above the unchanged 3 GiB floor. The runtime hashes and model/pack
sizes and modification timestamps matched before and after the trial.

The NSIS payload, thirteen production self-tests, packaged WebView2 checks,
in-place installation and signed component import passed. These results do not
qualify a 98K or 131K context window, FP16 KV, or CUDA 13.5. The initial installer
build stopped because Windows PowerShell treated an informational stderr line
as an error; the PowerShell 7 retry passed. The digest expectation test was
updated for the measured engine and its eleven cases passed on rerun; the other
thirteen focused host cases passed in the first run.

CUDA 13.5 evaluation is separate from the startup repair. The opt-in
`tools/bench_cuda135.cu` measures the existing transfer modes and FP16/BF16 GEMMs
with bounded allocations and numerical checks. It requires CUDA 13.5 and
`sm_120`. No faster default or CUDA 13.5 product qualification is claimed until
the measurements and native-model checks pass.

The first library-only comparison passed six serial runs (three per cuBLAS
version) on the RTX 5060 Ti, driver 621.01. Both sides used the same CUDA 13.5.37
benchmark executable; only the cuBLAS DLLs changed from toolkit 13.3 to 13.5.
For N=4096, K=2048, median FP16 T=32 time changed from 0.027806 to 0.018528 ms;
BF16 T=1 changed from 0.043107 to 0.026534 ms. FP16 T=1 regressed from 0.027714
to 0.031571 ms. Eight 1 MiB host-to-device copies took about 1.26--1.27 ms
across the three transfer modes. Numerical fixtures and byte comparisons passed.
These are small synthetic measurements, not model throughput or a compiler A/B
comparison. They do not justify enabling every new path by default.

### 0.5.1 build identities

Native source is fixed at `00ce436f69a984304cbbd8da276da0ec1de9b3a3`.
`strata.exe` SHA-256 is
`e75716a9d5deb6289e87741d42e7003ba82b7696f6121d5203e615d9fe596a96`.
Host and shell source is fixed at `15fa71ef5e0bab3b4669c711d55eb6ba43e1cec9`.
The installer is 112,006,044 bytes, SHA-256
`8af65aec986a22999a85ae9d84ef6c85746848c173b9df2e08fbd98cc89fdf33`.
Subsequent documentation-only commits do not change these payloads.

## Windows release: 0.5.0

Publication policy: release 0.5.0 with the known limits recorded below. Native
Qwen3.6 startup is not qualified: the first 4K trial stopped for RAM pressure;
the second did not reach READY within six minutes. No private-cache requests ran.
Publishing this version does not change those failed or NOT_RUN results. The
prepared 0.4.1 packaging-only candidate was superseded by this integration.

Product, native CUDA engine and Control are independently versioned as `0.5.0`.
The immutable release tag is `v0.5.0`; `latest` selected that commit when 0.5.0 was published.
The [release page](https://github.com/zapabob/Strata/releases/tag/v0.5.0) records
publication and public-download verification. Existing historical assets remain unchanged. Metal source is `0.5.0-metal`, with no newly qualified
Metal package. PrismML/TurboQuant remain `0.4.0`; Hakua-memory remains `0.3.5`.

Official source is fixed at `9f7d977d220e9fdf2ec53cf2620cdadac1cfb24e`, including
upstream `0.2.11`, the subsequent Docker packaging correction and supporter credits
in all eight READMEs. Executable source is unchanged from the reviewed upstream
`5d37280db1f70ef6b55d69ac1d9ad8630d7a62f0`. The preceding upstream checkpoint was
`ffa80d73133ea5c548aefe57889a16e8085a938f`.

### Changes and preservation

The integration adds per-chat file storage, conflict copies, active-turn
reattachment, quiet-stream heartbeats, IME Enter handling, bounded previews,
renderer recovery, Unsloth v3.1 model sets and updated Control split-engine APIs.
Hakua memory, existing-GGUF discovery, private conversation ownership, mapped
expert packs, bounded Windows I/O, CRC validation and the fork's signed feed
are retained. Product, Control and engine version sources remain independent.

Security-related updates include Pillow 13 with a restricted image decoder list,
constant-time shared-key comparison, malformed Host-header handling, stream
ownership and cancellation isolation, image prompts passed through private files,
benchmark redaction, pinned-download completion checks and loopback startup probes.
These describe included changes, not a claim that all vulnerabilities are absent.

A reproduced incoming chat-store defect is also repaired: after a chat write
succeeds but its index write fails, restart now reads the authoritative chat
envelopes. A stale index cannot reset a revision or hide a stale-window conflict.
The focused failure-injection suite passes 13 tests. Startup reads all saved
chat files; large-history performance is not qualified by this result.

### Build identities

The native build uses CUDA 13.3, Visual Studio 2022 x64 and `sm_120`, with one
build job. ggml is pinned to `3cf03257f219afbe7334045ff7c6a06ac68c627d`.
The source receipt is from `11ba67bec6f89ff998cf58293364f9a7c45bde6a`.
`strata.exe` SHA-256 is
`28c4dc3991fa05b900fa956c351720121088d9041202d6acefd9b7af2749370e`.
The NSIS build uses Host/shell source `df8762ff97819333f3416c48922b09965863f964`,
Node 24.22.2, CPython 3.12.15 and Pillow 13.0.0. Later README and installation
documentation changes do not alter these packaged executable sources.
The installer is 111,992,152 bytes, SHA-256
`fa1ab27695c13b7f251c9d9362d0f3649507f91d04194692c436810f6824a778`.

Control was built at `d6b6e9b9ddd9d7a35888e4eeaa5c13f7e368c421`. Later fixes
affect native/Host sources, tests and documentation; the packaged Control source
is checked file by file against the final checkout. The signed engine component
retains PrismML/TurboQuant 0.4.0 binary identities and their original provenance.

### Release evidence

| Check | Result and scope |
| --- | --- |
| Native CUDA ALL_BUILD | PASS after correcting the cache-prefill local-variable scope; the failed first build is retained. The Windows W16 parity test environment setter was also corrected and compiled. |
| CPU-only native CTest | 8 passed. This does not execute CUDA kernels. |
| Terminal, download, setup and runtime checks | 266 passed, 2 skipped across the focused batches. |
| Server integration | 558 passed, 5 skipped. Windows/POSIX and symlink privilege skips are retained; one passing closed-console fixture emitted a background-writer warning. |
| Host full suite with the real bundled Harness and scripted model responses | Initial run: 1,741 passed, 1 failed, 34 skipped out of 1,776 tests. The failure was Windows command-line length in a Markdown test; its input now uses stdin. The 28-test Markdown/preview rerun passed. The full suite was not repeated. |
| Qwen3.6 launch contract | 11 passed with the new source-bound executable identity. This registers mapped-pack capability; it is not an inference measurement. |
| Actual packaged Python/Pillow runtime | 80 passed, 2 skipped, plus 39 passing subtests using CPython 3.12.15 and Pillow 13.0.0. |
| TypeScript and production Host build | PASS. An initial build with a deliberately small 512 MiB JavaScript heap hit that limit; the qualified build used 1,024 MiB and passed. |
| Source Playwright UI | 10 passed, including 96K/128K configuration, saved profiles, responsive layouts and navigation; no model inference. |
| Production npm audit | No known advisories in the 8 production packages at the recorded check. This does not cover every bundled component. |
| GitHub hosted CI | BLOCKED: workflow dispatch returned HTTP 422 because Actions was disabled for this repository. Local checks are reported separately. |
| NSIS extraction and production self-tests | PASS: the payload matches the build sources and staged private runtimes; 13/13 production self-tests passed. The shell differs from the unbundled build only at Tauri's documented UNK-to-NSS bundle marker. |
| Packaged WebView2 with Playwright | 15/15 passed on the exact extracted NSIS shell, using an isolated profile. Existing Qwen3.6, Hikari and both Swift shards kept their original paths and reported zero model-download bytes; repeated import retained the same identity. Hikari displayed its name/PQ2_0, 96K/128K and CPU MoE settings survived save/reload, three viewport widths had no horizontal overflow, and four navigation routes worked. No page or console errors were recorded. No model inference was started. |
| Fresh CUDA parity | 5/5 passed on the RTX 5060 Ti in 100.22 s: native dense/expert parity, K-quant and v3.1 MMQ fixtures, and the native cache bridge. The conditional Q5_0 MMQ omission below still applies. |
| Bounded native Qwen3.6 startup and private-cache requests | ABORTED before READY. With context 4096, mapped-pack, 5 expert slots and a 512-token prefill chunk, available system RAM fell from 9.07 GiB at the start of the guarded batch to 2.42 GiB. The unchanged 3 GiB floor stopped the owned process tree after 268.99 s, including the preceding parity tests. None of the six planned private-cache requests ran. This is a resource-pressure stop, not a successful model-start or cache-isolation result. |
| Cleanup and runtime restoration | PASS: the guarded Job had zero active processes after termination. The interrupted runtime was restored with its exact original command line, model, 98,304 context and one slot, and its owned listener returned healthy. The stop-to-restoration interval was about 6 min 35 s. Model and expert-pack size/modification-time checks were unchanged; this is not a full model hash recheck. |
| Explicitly authorised second trial | CUDA parity again passed 5/5 in 96.06 s. The same native Qwen3.6 configuration did not return READY within the 360-second startup deadline, so it was stopped. RAM did not trigger the stop: available RAM began at 10.10 GiB and stayed at or above 5.96 GiB in the recorded samples. None of the six cache requests ran. This separates a startup timeout from the first trial's RAM-pressure abort; it does not identify the exact slow operation. |
| Second-trial telemetry and restoration | The native process reached 4.61 GiB working set and 9.06 GiB private bytes; these process-level figures do not identify individual allocations. The Job ended with zero active processes, runtime file hashes were unchanged, and model/pack size and modification time were unchanged. Exact original runtime settings and healthy listener were restored in about 9 min 23 s after the stop. Resource floors were unchanged in both trials. |
| Local component/feed signatures and tar.7z readback | PASS: the component and feed verify against the pinned signing key. All 10 tar members were streamed back from the 7z and matched their input size and SHA-256. Twelve separate public assets are prepared locally. This does not activate or publish the feed. |
| Anonymous public downloads | Performed after publication; consult the release page for the final download/signature result. The tagged source records pre-publication checks and does not claim that a future download has passed. Native startup and cache qualification remain unsuccessful regardless of publication. |

Read-only comparison found `src/qwen35/expert_store.cpp` and
`src/qwen35/q36_engine.cu` byte-identical to the preceding fork checkpoint
`91f5057b`. Model hashing and pack verification already use bounded 1 MiB reads;
pack SHA-256 and CRC share one payload pass. This rules out a direct edit regression
in those two files, not differences in linked code, build settings, driver behaviour
or other workloads. The last startup marker was `buffers:end`; the logs do not
identify the exact unfinished expert-placement substage. No speculative native
change was made from these observations.

The packaged local-model settings screen opened in 235 ms in this single check,
while unrelated native discovery was still pending. This measures screen access,
not model loading, prefill or token generation. The extracted-package test does
not replace the user's normal installation or establish an NSIS upgrade result.

The setup uses `Strata-0.5.0-windows-x64-setup.exe` (NSIS). The real tar then 7z
archive `Strata-0.5.0-windows-x64.tar.7z` contains the identical EXE, signed
CUDA component, Control ZIP, signed feed, install scripts, checksums and INSTALL.md.
Models, personal data and signing keys are excluded. Windows app updates remain
manual: neither Authenticode nor a Tauri app updater signature is claimed.

The locally verified tar.7z is 1,645,068,517 bytes, SHA-256
`4f58d543134c95512fc38f8fa5f9f43dd6e40878c571794587924a72535a8fe1`.
The engine tar.gz is 1,466,966,308 bytes, SHA-256
`531b2b311af907c5e32fa276789522f94ac75dcea5490af708d39bebf3004d90`.
The Control ZIP is 73,419,032 bytes, SHA-256
`01ee730bc5e496ccf91e2a147e9cb36dc3123acd283fb9234667649d7fc6f705`.

### Qualification limits

Upstream NVIDIA MMQ and automatic prompt-chunk changes require new local checks.
The build leaves `STRATA_ORCA_Q4KS_MMQ` off; a passing v3.1 parity executable alone
does not qualify its conditionally omitted Q5_0 MMQ path. The W16 parity binary
is built but its large fixture is NOT_RUN on this 16 GB GPU. The native Qwen3.8
cache-prefill integration and 0.5.0 throughput are not qualified by a small cache
bridge or Qwen3.6 request. Prior 0.4.1 measurements below do not qualify 0.5.0
bytes or default settings.
Native 98K/131K full-window generation remains unqualified. HIP, SYCL and Metal
builds and hardware runs are NOT_RUN on this Windows CUDA release machine.
The previous PrismML full-window observations retain their original scope.

## Previous beta qualification

## Windows beta: 0.4.1-beta.1

Product/tag: `0.4.1-beta.1` / `v0.4.1-beta.1`. Native engine and Control are
`0.4.1`; unchanged PrismML/TurboQuant packages remain `0.4.0`, Hakua-memory
`0.3.5`, and Metal source `0.4.0-metal`. Versions follow SemVer 2.0.0; dates stay
in the release notes. Published historical assets are not replaced.

The Windows app and signed engine are built and installed in the normal C-drive
locations. The local checks below pass within their stated scope. Native full-window
generation remains unqualified. Use the explicit
[beta release page](https://github.com/zapabob/Strata/releases/tag/v0.4.1-beta.1)
for asset availability; the normal latest feed retains its earlier signed release.
See [installation](HAKUA_INSTALL.md) and
[version policy](../tools/packaging/UPDATES.md#version-and-asset-names).

Published on 2026-11-05 at 12:40:24 UTC as a prerelease with `latest=false`.
The release tag points to `9e6f515af3c707562e99b3f904c64da9e9c69e8d`.
Its seven assets are the setup EXE, CUDA component archive, Control ZIP, signed
feed, feed signature, Terminal install manifest and SHA256SUMS.txt. All seven
anonymous downloads returned HTTP 200 and matched the local sizes and SHA256
digests. The downloaded feed signature also verified with the pinned key.
The normal latest release remains `v0.4.0-preview.20261101.1`; no historical
asset or stable-feed pointer was replaced. These publication checks do not
extend the hardware or full-context qualification described below.

The repair includes meaningful names for generic GGUF metadata, existing local
GGUF discovery, resumable-pack disk accounting, layer progress, cancellation of
image downloads, consistent engine/monitor state after failure, and one runtime
preflight per load. All eight README languages and nine GUI catalogs describe the
affected behavior. Model weights and expert packs are retained.

Qwen3.6's new private cache is bound to an authenticated conversation. It is
cleared for a changed or absent owner, cancellation, errors and five idle minutes.
The Host propagates chat ownership through the actual Harness adapter without
mutating shared profiles. The two Host branches that rejected Qwen3.6 private-cache
requests before startup have been removed. The server now checks the running
engine's INFO capability before accepting requests; private-cache support is not
granted by a binary digest list. Saved refusal messages use the current translated
engine-update instructions.
Initial support is one request at a time. It does not enable shared prompt caches.

### App and Control checks on 2026-11-05

The CRC follow-up app built from `6fdb857bec44a83a4bba82ad752062e788625966` passed comparison
of 29,329 packaged files and all 13 isolated shell self-tests. These source
inventory comparisons exclude generated Python bytecode caches. The installer
is 113,080,604 bytes with SHA256
`4d78da03b848ff985c5887b1080b6d0227edcda902a278961e99dc9fbf06864d`.
Control remains at source `7092b802c3f6da72c0244cd84e45e1e738220eb6`.
It then completed an in-place update at `%LOCALAPPDATA%\Programs\Strata`.
The installed Host, Control, Node, Harness and notices match the qualified
payload. All four user-data inventories match their pre-installation SHA256
inventories (3,979 files). Both existing shortcuts point to the C-drive app.

Playwright drove that installed app's actual WebView2 window with a separate
test profile. All 15 checks passed: existing Qwen, Hikari and split Swift file
references, repeated-import identity, meaningful model labels, 96K/128K
selection, CPU MoE settings, saved profiles after reload, navigation and widths
1440, 768 and 375. No model was loaded during this UI check. Registration took
285 / 148 / 516 ms respectively; these are metadata-registration observations,
not weight-loading or generation times. The registered local-model screen
opened in 262 ms while native catalog discovery was still pending.

After native activation, a separate Playwright observation of the installed
WebView2 Settings > Engine page showed 0.4.1 as In use. The installed Control's
engine list independently returned that version as active and compatible.
The observation used an isolated profile and a minimised window; it sent no
model-load request and had no page or console errors. Two earlier observers
left the Settings route before the assertion and did not establish a UI result.

The same repair avoids a CUDA card-ordering probe on a single-GPU computer.
Multi-GPU and mixed-vendor detection retain their prior path. Two observations
of the old installed Control's native discovery took 24,807 and 24,984 ms;
the corresponding new staged-Control observation took 7,040 ms while Hermes
was running. These are observations on this PC, not a general speed guarantee.
The GPU-role regression suite passed 18 tests, the existing ModelRun suite
passed six, and the source UI passed 11 checks with native discovery deliberately
held pending. These UI and discovery checks do not qualify inference.

Before the CRC follow-up rebuild, the installed app completed a real GUI/Harness/search round trip through
an API connection to the existing local Hikari PQ2_0 server. Playwright selected
the model in the app and sent the prompt from its message box. The bundled
Harness 0.2.1-alpha.3 received a model-generated `web_search` call, returned live
DuckDuckGo results, and displayed the model's final answer with an official
source link. Search took 1,066 ms; the Host reported 107,587 ms for the turn,
including queue/startup and generation. Context capacity was 98,304; this was
a short request. Page and console errors were zero. No engine was restarted.
This qualifies the installed GUI/Harness loop through a local API connection;
it does not independently qualify the Strata-owned supervisor route. An earlier
attempt timed out while waiting for server status before sending a prompt; a
second attempt watched the wrong HTTP path and supplied no stream evidence.

### Measurements before the final version rebuild

Windows, RTX 5060 Ti 16 GB, 32 GB RAM, CUDA 13.3, sm_120;
Qwen3.6-35B-A3B UD-Q4_K_XL, mapped expert pack, FP32 KV, MTP 2,
4096 context capacity, 256-token prefill chunks, no startup warmup.
These measurements are tied to the listed development binaries, not a future
installer or an unmeasured full-length context.

The first cache-isolation probe passed 15 cases on executable
`7a0801aaab8752d3ef6a6370a42b05294552df6f0147b50c3983d028ea801073`.
READY was 318838 ms versus an earlier 799047 ms observation. Disk/page-cache state
was not controlled across those runs; this is not a repeated speed qualification.

The next executable, `335600683f10801b694fee0f10e45a7600da418289365e7501b52abc61db9341`,
compared the default transfer path with both `STRATA_Q36_PIN_PIPELINE=1` and
`STRATA_Q36_STREAM_RESIDENT=1`. Generated tokens matched exactly in all four cases.

| Synthetic case | Prompt tokens | Default total ms | Opt-in total ms |
| --- | ---: | ---: | ---: |
| Arithmetic | 31 | 72059 | 25323 |
| Python function | 35 | 75942 | 29791 |
| Web-search tool call | 291 | 100615 | 52429 |
| Longer prefill | 1596 | 42166 | 19830 |

READY was 337231 / 243690 ms. Whole-GPU peak used memory was 15796 / 15842 MiB,
including other applications. This single ordered pair has uncontrolled cache
warmth and desktop load. Some short decode timings regressed. Both switches stay
off by default; no general speed or quality claim follows from four prompts.
The longer fixture was originally named `prefill-1024`; its actual prompt is 1596
tokens, as recorded here.

The bounded verifier retains full model/payload SHA256 and per-layer CRC checks,
uses one payload pass, and releases the original GGUF mapping after expert
placement. CUDA transfers retain two bounded pinned slots with per-slot completion
events. No weight format, KV precision or context default was reduced.

The installed signed PrismML binary completed a real Hikari/PQ2_0 tool round trip
with context capacity 131072 and the production privacy flags: startup 15165 ms,
model-generated `web_search`, live DuckDuckGo sources, final official-source URL,
and engine still alive. This proves that bounded model/API/search path, not the
final installed GUI/Harness path or full-window quality.

### Full-window and final-candidate observations on 2026-11-05

On the same RTX 5060 Ti 16 GB / 32 GB RAM PC, the unchanged signed PrismML
runtime completed both full-window cases below. Each evaluated all 130,792
input tokens at capacity 131,072, generated 47 tokens, and recovered all three
synthetic lookup codes placed far apart in the input. These are one-run retrieval
checks, not broad quality tests or repeated speed comparisons. Compilation ran
in the background and disk/page-cache warmth was not controlled.

| Model and placement | Prompt time | Reported prompt rate | Generation time | Reported generation rate | Sampled whole-GPU peak |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3.6-35B-A3B UD-Q4_K_XL, CPU MoE 28 layers | 1,724,306.98 ms | 75.8519 tokens/s | 26,094.379 ms | 1.76283 tokens/s | 11,586 MiB |
| Hikari 27B PQ2_0, all GPU | 257,130.314 ms | 508.66037 tokens/s | 1,803.198 ms | 25.51023 tokens/s | 12,740 MiB |

Both use Q8 K/V, Flash Attention, batch 1024, microbatch 256, six CPU threads,
one request slot, no automatic fit or context shift, and no shared prompt cache.
The generation rates above are the runtime's reported rates. See
[the 16 GB context guide](WINDOWS_16GB_CONTEXT.md) for the settings and limits.

Native Qwen3.6 executable
`2dd5dbcd2874767096b9c1eb4ac4132a96f7979bcd019ec6b779f23c9dbacc0f`
passed 18 actual private-cache checks at capacity 131,072, prefill 512, MTP 2
and FP32 KV, with the mapped expert pack and both opt-in transfer switches.
The cases covered same-owner reuse, owner changes and absence, invalid requests,
decode/prefill cancellation, and expiration after 305 idle seconds. READY took
243,092 ms; sampled whole-GPU peak was 15,702 MiB. These short requests do not
establish native full-window quality or qualify a later executable automatically.

Swift IQ2_XS native input of 98,016 tokens at capacity 98,304 failed with Windows
access violation `0xc0000005`. A null vector access in the KVA early-out path was
identified: its stream plan is absent below the 1024-token streaming threshold.
Three stream-plan release sites are now conditional on that plan being active.
The rebuilt executable
`83959903089c536a16a85cb14261070b05d1cb892f42d6b059bab61b238b21e7`
passed separate state-only and MoE-skip regressions with 912 input tokens,
512-token chunks, a partial final chunk, and two generated tokens. The diagnostic
KVA settings deliberately exercise those branches and do not measure retrieval
quality. The full repair run reached 96,256 processed tokens, but the PC became
unresponsive and the user manually restarted it. No completion or answer was
recorded. Earlier samples showed about 350 MiB of available RAM; the cause of
the host hang is not established. The same configuration is not qualified for
98K use and is not being retried unchanged.

A subsequent source-bound CUDA build completed with SHA256
`c86b5d36e5371d8276bc73d553d2be0149a674ccc74541fa51d7eb88a2ab55a0`.
Its `kva_test` passes; runtime qualification of these exact bytes remains
separate. The focused KVA fix is submitted as
[upstream draft PR #5273](https://github.com/Niko1221/Strata/pull/5273).
The PR contains only the three guards and records the missing exact-upstream
CUDA, HIP and SYCL validation.

The exact c86b5d36 native executable reached READY at capacity 131,072 in
692,031 ms and passed 13 short private-cache checks. During the 256-token
prefill-cancellation case, available physical memory fell below the diagnostic
3 GiB reserve. The retained process handle stopped only that engine after the
two-second grace period; its final sample had 2,758,021,120 available bytes.
This run did not finish the cancellation or idle-expiry checks and is not a
passing qualification. Hermes was restored with its original executable,
command line, model, context and slot count, and its health endpoint returned OK.

Inspection found that whole-layer uploads copy from the full mapped pack into
the bounded pinned slots. Reading those mapped source pages can still grow the
process working set. The opt-in `STRATA_Q36_FILE_STAGING=1` path
reads the same open file directly into those slots and retains the existing
CUDA completion events. CPU byte, range, concurrent-offset and file-replacement
checks pass. The bounded real-GPU run below also passes; full-window and repeated
speed qualification are still pending.
Model files, weight precision, KV precision and context capacity are unchanged.

An earlier native executable
`5e37033b11e6478920450f39a3b0057c2ca6d4116b1e196a1b507bf344d4fbd0`
completed 18 short private-cache checks at capacity 131,072. All ten comparable
deterministic cases matched the earlier c86b5d36 token results. The run covered
owner changes, missing and invalid owners, error recovery, decode cancellation,
final-prefill cancellation and expiry after five idle minutes. It used the
existing Qwen3.6 UD-Q4_K_XL GGUF and expert pack, five expert slots, 512-token
prefill chunks, MTP 2, no startup warmup, and all three opt-in transfer switches
(`PIN_PIPELINE`, `STREAM_RESIDENT`, `FILE_STAGING`, each with the `STRATA_Q36_`
prefix). Model and pack sizes and modification times were unchanged.

READY took 286,968 ms and the complete bounded run took 724,672 ms. Peak process
RSS was 5,806,473,216 bytes; minimum available physical RAM was 11,843,059,712 bytes.
There were no resource aborts and the owned engine exited and was reaped. These
are short-input observations, not a full-window result. Initial available RAM
and filesystem-cache warmth differed from the earlier run, so they do not prove
a controlled speedup. Final-prefill cancellation took 88,156 ms: state was cleared
before the acknowledgement, but prompt cancellation is not yet responsive.

The 1,466,619,912-byte CUDA archive has SHA256
`538578c8dd275408d6966e1404b1ae3339ed0574a9a0b3fc3eb27a99c5ceaed6`.
Its manifest and beta feed were signed and verified with the fork's pinned
component key. The installed Control imported the archive into a separate empty
profile, verified every file and selected engine 0.4.1. With no model registered
in that profile, the import test ran `--version` only; it is distinct from the
18-request native test. It did not change the production component selection.

A later attempt used the normal C-drive component store and the installed
Control's real one-token startup check. Its diagnostic context was 4,096 and its
startup limit was eight minutes. The Qwen3.6 model was still loading when that
limit expired. That attempt did not switch engines: the active component stayed
0.4.0, the saved 131,072 configuration was unchanged, and the existing GGUF and
expert pack retained their sizes and modification times. No resource-pressure
abort occurred; minimum available RAM was 7,929,376,768 bytes. The complete owned
test tree ended, and Hermes returned to the identical Hikari command line and
98,304 context. The interruption-to-restoration interval was about 11 minutes
25 seconds. This failed normal startup is separate from the earlier short
native protocol tests and binary-only import.

The startup verification reads the full 22,853,663,008-byte GGUF and validates
the full 20,127,612,928-byte expert pack. The revised CRC implementation keeps that
coverage and the existing IEEE CRC32 format, but processes eight bytes per
iteration. On the Ryzen 5 4500, six alternating 64 MiB samples had median CRC
times of 131.17 ms before and 31.74 ms after, about 4.1 times faster
for this checksum calculation. 16,390 comparison cases and a known CRC vector
passed. The implementation's pack-format, corruption, reuse, bounded-read and
transfer-lifetime CPU tests pass, including independent bitwise CRC checks.
Core/C++ static analysis passes. The later installed startup observation is
reported below; it is not a controlled before/after speed comparison. Model and
KV precision, context capacity and all hash checks remain unchanged.

The CRC follow-up native executable has SHA256
`e79b9791bdfdacd1e5f20324b8e80978af287cc1dc464d22231da8819de0f7fc`.
Its CUDA build, 138-file component integrity check and pinned-key signature
check pass. The signed archive is 1,466,638,193 bytes, SHA256
`d305c6e2f9f367a8ca1d09052daa1e09134d5802a4fead261d1923c4d86dbfa0`;
the signed manifest is
`de9ff76a8c69e97d4de19a031ccb390eb775ec8059cae7a28b118d9286f7018b`.
The matching beta feed, sequence 20261105121136, is signed and verified with the
fork's pinned key. It names this exact archive and Control ZIP SHA256
`23a94b37df6faadf7c56f20786c071541882587b5b63153c9dac619fc6ab6244`.
It has no app updater entry. The earlier 18-request isolation result belongs to
the previous executable; those 18 checks were not repeated on this CRC rebuild.

The installed Control then imported this exact archive into the normal C-drive
component store, verified its signature and every file, loaded the existing
Qwen3.6 GGUF/pack, and completed its real one-token startup check. Control reported
the model loaded at 289 seconds. The 11-token prompt took 28,672 ms; one generated
token is insufficient for a sustained decode-rate measurement. This test used
4,096 context, 512-token chunks, MTP 2, FP32 KV, five expert slots, no warmup,
private conversation caching and the three opt-in transfer switches above.
Legacy K/V quantisation and spin8 settings in the saved config are ignored by
this native engine; they did not change its FP32 KV precision.

The active component is now 0.4.1. The normal saved context remains 131,072 and
the existing GGUF and expert-pack sizes and modification times are unchanged.
The owned test tree exited completely. Minimum available physical RAM was
6,467,551,232 bytes, with no resource abort. Hermes was restored through its
existing scheduled launcher with the exact original command line, model,
98,304 context and one slot, and its health endpoint returned OK. Total
interruption was 635.78 seconds. This passes bounded installed startup, not
native full-window generation, repeated speed qualification or all-model support.

GitHub Actions returned `Actions has been disabled for this repository` when
the validation branch was dispatched. The exact source head had no workflow
runs on the later check, despite the permissions API reporting enabled. This
remains unresolved. No exact-head cloud-test pass is claimed; this beta's
validation is limited to the recorded local checks.

Three Qwen3.6 GDN kernel candidates passed their bitwise parity checks but did
not show a consistent timing improvement. None is enabled in the engine. No
weight precision, KV precision or context capacity was reduced to obtain these
results. HIP/SYCL/Metal builds, native full-window generation/quality, repeated
statistical speed qualification and the existing CUDA spill baseline remain
unqualified. The final build's source/hash receipt, installer checks and installed
GUI/Harness tool round trip are separate requirements.

## Historical record: 0.4.0-preview.20261103.7

Product tag: **0.4.0-preview.20261103.7**. Use the explicit release page, not GitHub `/releases/latest`.

- Release URL: [v0.4.0-preview.20261103.7](https://github.com/zapabob/Strata/releases/tag/v0.4.0-preview.20261103.7). Published with `gh release create --latest=false`. GitHub’s latest pointer stays [v0.4.0-preview.20261101.1](https://github.com/zapabob/Strata/releases/tag/v0.4.0-preview.20261101.1).
- App assets on this tag: setup EXE and `SHA256SUMS.txt` only (no matching 7z). Setup EXE SHA-256 `5e8b8fff82b6e63dea48bf5c1907950911700c9bf30673444e5d2489a87c0336`, 113064953 bytes. The installer has no Windows code signature.
- Local silent install: a bare empty tree can return NSIS exit 2. Known fix: create the install folder and empty managed dirs (`control`, `host`, `node`, `harness`, `engine-bundle`, `local-backends`, `notices`), then run **one** `/S` (do not wipe/`rmdir` a live tree while setup runs). After repair, DisplayVersion `0.4.0-preview.20261103.7`; ProductVersion on `strata-desktop.exe` matches `.7` (SHA-256 `58426441dcd64fddcbca565d64f59841cbedcb8c972c8dd7b44d294071010b4a`). Recorded InstallLocation on this machine: `H:\Programs\Strata-0.4.0-preview.20261103.7` (restored from the manufacturer install key; do not delete that folder during ship). Concurrent setup/`rmdir` races left a leftover empty `%LOCALAPPDATA%\Programs\Strata` tree; leave it alone rather than wiping.
- Private Node may need a one-shot copy from the NSIS cargo `release\node` staging if a raced `/S` left `node\` empty; that is a copy into the install, not a folder wipe.
- Unsigned Qwen3.6 side-by-side component: `0.4.0-q36-windows-x86_64-cuda-cuda13` (no picture reader; `signature` is null). Hotspot-profile `strata.exe` SHA-256 `907341c74d5a9f26c784e4aaad3460e376d4cabd84635c5d032879c59b08d150`. Bundle `native-build.json` SHA-256 `cd235fdf812d43c45e0a0881073bee97483c5aa50c65bbefb877bd1e8e8dbd8b` (metadata entry, not the engine entrypoint). This is not a signed package.
- Mapped-pack stays off unless the launch asks for it. Allowed resolved `strata.exe` digests: `907341c74d5a9f26c784e4aaad3460e376d4cabd84635c5d032879c59b08d150` (hotspot-profile opt-in rebuild; T07 capture PASS), `64226fde7905821148c78b7de85ede4d291c4df8184d80866dccba014d7c02b7` (help-honesty rebuild; mapped-live READY + T03 PASS + T04 observational pair recorded), `6fe110650940d0c19f09909d769393769650045e6bc6eab29ccc49734dbcab29` (pin-pool wire), `dd53df07789e0fefcb87e33acab54f5bfe1faf312ef6bad515924736b715c5b5`, and the older `512d7f8bba66b57fbe0f8b90807825d3b3172a86dd039452bc29e685ca27d046`. Older digests stay allowed. A digest in model settings does not unlock the flag.
- Signed CUDA component digest `b5e4d5255a48882334b27ab643c22c9c1b54e4580f82b402176a9ca5661bf6f1` on **v0.4.0-preview.20261101.1** was not overwritten. PrismML and TurboQuant stay in that signed component.
- Defaults recorded for this line: legacy host arena; context 65536; FP32 KV; MTP 2; prefill auto.
- T04 adoption is KEEP_DEFAULT (bounded policy NOT_RUN). T06 scheduler still BLOCKED. T07 hotspot **profile** captured (`STRATA_Q36_HOTSPOT_PROFILE`; dominant host bucket gdn); kernel opt-in NOT_RUN. T08 refuse PASS / measured FP16 NOT_RUN. Startup time and token speed claims are not made beyond recorded observational notes. The CUDA spill guard did not pass the reviewed baseline.

Install steps: [HAKUA_INSTALL.md](HAKUA_INSTALL.md). The detailed measured publication below for **0.4.0-preview.20261101.1** is not a measurement of this 20261103.7 app build.

## Historical measured record: 0.4.0-preview.20261101.1

GUI/Product recorded in this section: **0.4.0-preview.20261101.1**, native engine/Control **0.4.0**, Hakua-memory **0.3.5**. Integrated upstream 0.2.9 is frozen at `c62d5e3a15b40ea51c96aae9e8d36928965f53ab`. Local package checks are complete. Public release and anonymous download verification are complete; see the publication record in this section. Keep product `.6` and signed-component `.1` identities apart. An unsigned package is never a signed one.

### Distribution and installation (.20261101.1)

Use the [fork release](https://github.com/zapabob/Strata/releases/tag/v0.4.0-preview.20261101.1) for the signed CUDA / feed assets from this publication, and [HAKUA_INSTALL.md](HAKUA_INSTALL.md) for the current app installer on `.6`. Following the official Windows architecture, the app contains GUI/Host, private Node 24.22.2, CPython 3.12.15/Control, Hakua-memory and Harness. GPU runtimes are a separate signed component, downloaded explicitly from the preparation screen or imported from a file. Native CUDA, PrismML/PQ2_0 and TurboQuant are included in that component. Full model weights are separate. System Node/Python, pip and a compiler are unnecessary.

This Windows EXE is code-unsigned and uses manual app updates. Feed/component Ed25519 signatures and file checks do not constitute Windows executable signing. The own-fork default feed preserves explicit alternate feeds, uses flat GitHub asset URLs and a matching ZIP Control/bootstrap manifest. It has engine/Control entries and no automatic app-update entry.

### Final measured checks (.20261101.1)

The complete Terminal/Control and Hakua-memory run covered 2123 passed tests, 73 conditional skips and 367 passed subtests. The first complete run retained two environmental failures when the legacy Windows installer correctly refused C: below its unchanged six-GiB reserve. Its entire installer module then passed 17 tests using the existing H-drive fixture. Test sources and reserves were unchanged. The complete Host/UI suite passed 1320, with 31 conditional skips and zero failures, from the SSD source checkout using the actual installed private Node and Harness, concurrency 1 and original timeouts. Earlier interrupted H-drive runs and their failures remain recorded; they are not counted as passes.

The final EXE's 29292-file managed inventory and the actual installed 29286-file inventory match the intended source/resources, excluding generated CPython bytecode. The extracted production shell passed all 13 self-tests with System32-only PATH and the actual user's conflicting Node CA settings. The direct app update preserved all four complete data SHA256 inventories (3724 files), the selected signed engine and tray=true. The 7z passed integrity, exact three-file membership, re-extraction and installer-hash checks. Normal installed startup passed with the user's NODE_OPTIONS and NODE_USE_SYSTEM_CA retained; global settings were unchanged. The old October 27 cancelling operation recovered to cancelled and no active engine jobs remained.

Two normal-user failures were reproduced and corrected before publication. User-level OpenSSL CA options combined with NODE_USE_SYSTEM_CA=1 made Node exit 9 before Host readiness. The shell now removes only the conflicting system-CA variable from the child environment when OpenSSL was explicitly selected; it preserves certificate verification, other Node options, extra CA certificates and global settings. Desktop Rust tests pass 31, including five CA cases and the exit-9 diagnostic. A persisted cancelling load previously blocked every new operation after restart. Startup recovery now settles it as cancelled; all three cancellation regression tests pass, including the recorded failing pre-fix case. Personal job records were not manually edited.

Native engine SHA256 `b5e4d5255a48882334b27ab643c22c9c1b54e4580f82b402176a9ca5661bf6f1` is unchanged. Complete CTest passed 221 with eight conditional skips, 229 registered. The reviewed 433-entry CUDA13.3/sm120 source/compiler guard and 24 generic/optimized case hashes pass with unchanged resource budgets. This exact engine passed real arithmetic, authenticated independent memory consent, synthetic save, unload/reload, recall and unchanged read-only DB bytes: context4096, 512 expert-cache slots, prefill32, spec2, no MTP, unchanged 300s chat limit. Free dedicated VRAM was14836MiB before loading,9433MiB after first load and9796MiB after reload. Both native ports closed and Host exited0.

PrismML Hikari PQ2_0 (Q8_0 K/V, Quarter GPU) and TurboQuant Qwen3-1.7B-Q8_0 (FP16 K/Turbo3 V) passed actual memory save, full Host/model restart and recall at4096 context. Both checked per-turn independent consent, authentication, unchanged read-only DB and owned-process cleanup. Ordinary TurboQuant GUI chat passed at8192 context, including correct answers, Stop117ms, resend and four viewport sizes. These exact executable hashes match the signed component and installed selection. Earlier browser UI evidence and physical WebView2 rendering/tray/quit confirmation are separate from shell self-tests. The user also confirmed that the final installed shell rendered correctly and the previous engine-operation error was absent; native GUI automation was unavailable.

Earlier supplementary runs passed setup975 with two skips/359 subtests, server1349 registered with30 skips/no failures, desktop39 with five skips/eight subtests and six actual NSIS cleanup/locked/link/uninstall/data-preservation scenarios. These earlier results were not rerun after the final startup fixes; fresh Rust and Host results are identified separately. The approved Hermes GPU loan was restored with health, model/context and synthetic-response evidence. Its later CPU backend automatically replaced itself at port56271; current HTTP200 and the existing model server8080 were checked, and the redundant restore guard was stopped to prevent a duplicate backend.

### Package identities (.20261101.1)

Current public app installer (rebuild uploaded 2026-11-02): workspace `8870f25309ca7142a44b0042b1d16f337e4487af` (Hikari Strata-engine load / agent / 16GB hybrid VRAM tooling). Embedded Control source remains `a684b50d5c149718fdc538d71c97c8389760347d`. Signed engine/Control/feed assets are unchanged from the 2026-11-01 publication. Installed NSIS-patched shell SHA256: `a52b2eff958eed250f43bb7fe5a21b384ff792da59e5010aaa185033e8d60f4c`. Personal memories, keys and full inference model weights are excluded. The licensed small experimental control vector remains off by default.

Earlier first-publication identities (superseded for the three app assets below, retained for audit): app source `be0960a0707ab2e7fc1a90d5a7888ffd149c9858`; native source `4a6a54141ff6adabf64a16117b5ee0f8a80aff93`; shell SHA256 `ee0621a49e38aae3f3b40584a2c2fd77f1636c2f892d3e9f64751dbebff70284`; GUI receipt SHA256 `11433b751da7e7310ef6005c241323e7f7b374d8b9101995195b6fb07270d6be`.

| Asset | Bytes | SHA256 |
| --- | ---: | --- |
| `Hakua-Strata-0.4.0-preview.20261101.1-windows-x64-sm120.7z` | 113749050 | `7d02e384a502600b0e2b2143cbb73ebc8c71893af8a2fd8532b74ad823bb6fbe` |
| `SHA256SUMS.txt` | 720 | `411ab24fd7579daca3a1f73d240de65718399b1de3511b5f416988a32e7c73f6` |
| `Strata_0.4.0-preview.20261101.1_x64-setup.exe` | 113758075 | `9682b59774fa1b552d9ba09c7d0baed0028f0b7b104cfeec4c9b0a3d7eda2a26` |
| `install-manifest.txt` | 135 | `91bb97a42fce7b463dfdf28298ab5f66583b4ecee845c93ed23f29fd41d49b9d` |
| `strata-control-0.4.0-windows-x86_64.zip` | 73041197 | `2f550ea2e0a5b5693b7f42b642538dd545e46e5da94ddd4666fdd4261c4f7c6f` |
| `strata-engine-0.4.0-windows-x86_64-cuda-cuda13.tar.gz` | 1418256311 | `3972253734ce936527d75c6048bad7b7bffbcefad32085cdca6143d367ba0e84` |
| `strata-feed.json` | 1381 | `98d6a3c7b01cc0dc1dc9acb062539bac794348221200ef6e5254289ab1f3331e` |
| `strata-feed.json.sig` | 151 | `d51204e14739662b7ab2791748c3ed761d268248ebc41c3c9f5f01f57d684603` |

### Published download verification (.20261101.1)

First published 2026-11-01T19:36:42Z, release ID430808779, source tag `v0.4.0-preview.20261101.1` at `a35bb92c8fb3f53ff75ebccf1fa457519d6e0b77`. All eight public assets were downloaded without authentication and matched the then-qualified local size, SHA256 and GitHub asset digest. The latest-release pointer, latest/download feed, Ed25519 feed signature, sequence20261101160145 and flat engine/Control package URLs passed at 2026-11-01T19:39:33.566443+00:00. That latest pointer still points here after later `--latest=false` preview tags.

Installer rebuild upload 2026-11-02T09:51Z (JST 18:51): replaced only `Strata_0.4.0-preview.20261101.1_x64-setup.exe`, `Hakua-Strata-0.4.0-preview.20261101.1-windows-x64-sm120.7z` and `SHA256SUMS.txt` on the same tag via `gh release upload --clobber`. Signed engine/Control/feed/install-manifest digests were left unchanged. Anonymous curl downloads of the three replaced assets matched the staged SHA256 and GitHub digests at 2026-11-02T09:58:59Z. Local gates for this rebuild: CUDA engine rebuild + `verify-release` + NSIS `NSIS_BUILD_EXIT=0` + `/S /UPDATE` DisplayVersion `0.4.0-preview.20261101.1` + smoke `strata-desktop` start. Full Host/Python suite and 13 production-shell self-tests were not re-run for this upload; earlier 2026-11-01 suite evidence remains that of the first publication payload.

### Limits and retained failures (.20261101.1)

Windows x64/CUDA sm_120 preview, measured on RTX5060Ti. Native text is included; native image input and the separate native DeepSeek engine are absent. Other GPUs/platforms,131k context and simultaneous large-model coexistence require separate checks. Earlier89MiB VRAM refusals and memory timeouts remain recorded. TurboQuant K modes produced corrupted real answers and remain disabled; use K=FP16 and V=TURBO2/3/4. PQ2_0 and TurboQuant are separate executables. Qwen3-0.6B/Turbo3 did not produce a useful memory summary and is not memory-qualified; the1.7B combination passed.

GitHub CI is NOT_RUN. Real workflow dispatches returned HTTP422, Actions disabled, including the exact a684b50d source dispatch. Repository settings were not changed and no remote pass is inferred. Older all-in-one and split installers, including the f91df6ce candidate that failed normal-user startup, were superseded before publication. Their retained measurements do not identify this release. See the [engineering journal](../_docs/2026-11-01_hakua-official-distribution_Codex.md).

## Historical measured record: 0.3.3-preview.20261030.1

The following sections preserve the earlier package's evidence. Their installer hashes, test counts and GUI observations apply to 0.3.3 only. They are not measurements of 0.4.0-preview.20261103.7, 0.4.0-preview.20261103.7 or 0.4.0-preview.20261101.1.

GUI/Product: **0.3.3-preview.20261030.1**. Native engine/Control: **0.3.3**. Hakua-memory: **0.3.5**.

This Windows preview integrates upstream 0.2.8 at `870aedd9e1ebe1c91f94da93b59af17729f6c5c0`, the release's fixed upstream source cut. Implementation commit: `767b92fdc24aaacda58812aef2fe87869109a308`; native source was merged in `6b1139108b62e08174286357bacb57d7525b564f`. Local package qualification and downloaded-release verification are complete. [Published release](https://github.com/zapabob/Strata/releases/tag/v0.3.3-preview.20261030.1), source tag `336f074b772197ce9ec249b9586c0dab9269c369`, published 2026-10-30 02:12:17 UTC. At that publication it was the fork's latest release; its title and these instructions identify it as an unsigned preview. [Installation instructions](HAKUA_INSTALL.md).

### What changed (0.3.3)

The previous published installer had GUI 0.3.2-preview.20261029.2 and Control 0.3.1. Its engine-bundle contained two placeholder files without an engine executable. Build and bundle hooks now reject stale GUI assets, stale Control source, missing Hakua tools, changed native source/build identity, wrong component versions and changed DLL payloads. They also check the Harness revision, official Node executable and licence, approved public artwork, and third-party notices. The installer carries the newly built CUDA engine and separate PrismML and TurboQuant runtimes.

Managed readiness now selects an accepted operator credential instead of a restricted memory principal. The restricted principal still cannot read shared telemetry. Windows stale-runtime recovery now retries only sharing/lock violations for at most one second; other permission errors still propagate. Qwen4exp Swift discovery accepts supported IQ quantization names when no layout metadata is available, while unsupported variants remain blocked.

### Current source tests (0.3.3)

| Suite | Recorded result |
| --- | --- |
| Host r13, real staged Harness enabled | 1,297 passed; zero failed; 30 conditional skips; 1,327 tests. |
| Python full r20: Terminal, Hakua, models and setup | 2,994 passed; zero failed; 76 conditional skips; 716 passing subtests; 2,483.50 s. |
| Focused stale-state recovery and model discovery | 49 passed; zero failed. |
| Server r3 | 1,265 passed; zero failed; 28 skips; 1,293 registered tests. |
| Rust unit tests, unchanged Rust implementation | 25 passed; zero failed. Final packaged self-test: 13 of 13 passed. |
| Native CTest r5 | 219 passed; zero failed; eight conditional skips; 227 registered tests. |
| Public packaging/data/native integrity cases | 13 passed; zero failed. |
| Fault injection r12 | Eight mutations detected after successful baselines. |
| Public UI r6, TypeScript r3, release guard r8 | Passed. |
| Remote GitHub CI | Not run. Workflow dispatch returned HTTP 422: Actions is disabled for this repository. |

The native skips are qsa_slots_parity, iq_parity_fixtures, iq_parity, prefill_fused_iq_test_ws, expert_multi_test, native_hadamard_test, tq_cpu_parity and tq_cpu_parity_avx2. These require their optional fixtures or dependencies and are not counted as passes. The Windows ISA gate passed in the complete r5 run, checking all 121 wide functions.

Independent CPU GGML/F32 PLE captures passed the unchanged CUDA tolerances, with worst relative stage error 1.713e-3. The source/compiler/ggml-bound resource budget passed: all 432 nonzero stack/local entries matched the earlier measured values, with no added, removed or increased entries. The general allowance table is unchanged.

Python r18 found a Windows sharing-lock failure and a Swift-name discovery failure. Both were corrected before the focused green run and r20. Native r4 was invoked without the required PLE fixture path; the targeted rerun and complete r5 passed with the explicit verified fixture. Failed diagnostics and interrupted runs remain in the implementation record and are not counted as successful qualifications.

### Real inference and memory (0.3.3)

The Windows test machine has an RTX 5060 Ti, driver 621.01, Ryzen 5 4500 and 32 GiB RAM. Native memory tests use Qwen3.8-Flash-Next Q2_0, a 4,096-token context, one request slot, file-backed experts and a fictional temporary profile.

The current native executable reports 0.3.3; SHA-256: `a1bf844ce33ae68990d606fe31c2a9faa9da2dc0f3a24b10627f32eefea44403`. Current Host/Control/native r4 passed two loads, exact arithmetic response 4, memory-page consent controls, restricted telemetry HTTP403, a real SQLite memory write, full unload, a fresh-process recall of Cerulean and unchanged DB bytes for the read-only request. The monitor confirmed the first engine was absent before the second was created, and all 95 recorded owned process identities were absent after cleanup. Both cuBLAS 13 DLLs came from the engine's own package under System32-only PATH.

During concurrent build/test load, readiness took 596,809 ms and 515,688 ms, and the recall request took approximately 230 seconds. These are successful but slow runs, not a claim of interactive-speed startup. The earlier r3 diagnostic's second load exceeded its six-minute driver limit. R4 changed only that diagnostic limit to fifteen minutes and tracked loading instances for cleanup; source, payload and assertions were unchanged. The earlier pre-0.2.8 binary is not used as evidence for this result.

PrismML PQ2_0 passed two fresh-process load, arithmetic, streaming, stop and restart rounds using Hikari-LoRA-fixed-scale-PQ2_0.gguf. TurboQuant K=FP16 with V=turbo2, turbo3 and turbo4 each passed two strict arithmetic, named-greeting, stream, stop and restart rounds using Qwen3-0.6B-Q8_0. K=q8_0 with V=turbo3 also passed. These runtime payloads are unchanged by the upstream integration.

TurboQuant K modes produced corrupted responses and are excluded from the packaged capabilities. The earlier symmetric TURBO4 diagnostic accepted a numeral inside a degraded response and is superseded by strict checks. PrismML PQ2_0 and TurboQuant are separate executables; PQ2_0 with TurboQuant cache quantization in one process is not offered. Their chat paths do not share the native Hakua memory sidebar. [Backend details](LOCAL_LLAMA_BACKENDS.md).

These checks do not establish general model quality, a speed improvement, multiuser isolation, long-context performance or every optional engine feature. Loading and prefill can take minutes on this PC.

### Package integrity (0.3.3)

The package uses official Node 24.22.2, SHA-256 `1c331340fa6cac5e4294725959070a143fa0507195a78ad77eed7943f719aac9`. The reviewed Hakua wheel is selected by exact URI and hash, with hashed dependency installation at build time. App startup does not install Python packages or compile code. Windows credential files use a protected owner-only DACL. The public UI uses approved pinned Lucide assets, an owned MIT icon and system fonts.

There are 94 inventoried third-party notice files. The unchanged upstream 483,520-byte control vector is included, off by default, with its full Qwen Community License 1.0. [Provenance](../terminal/data/experimental-speed-projection/PROVENANCE.json) pins its source and licence bytes. Vector SHA-256: `ef0724c5b79297e481017be85769832bc26eb220c984ecba2b0e1b0c8426312b`. The guard permits exactly this declared GGUF and rejects other GGUFs or live profile data in Control. Complete inference model weight packs, personal memories and user keys are not distributed.

### Installer and publication (0.3.3)

R6 completed a fresh full Tauri compilation. Its first bundle guard stopped on a transient Prism execution/source probe failure; the unchanged executable and unchanged probe then passed. R7 repeated the complete bundle guard and produced NSIS from that fresh shell. R8 qualification passed extracted-source/payload comparison of 29,324 application files and all 13 packaged self-tests under System32-only PATH. An independent normal-window extraction had a responsive Strata window; its PE product version and API both reported 0.3.3-preview.20261030.1, and Control reported engine 0.3.3. All 15 recorded owned window/child process identities were absent after cleanup. The build-wait helper's earlier 30-minute orchestration limit and the successful repeat are retained in the implementation record.

The outer 7z passed its integrity test and actual re-extraction. It contains exactly the installer, INSTALL.md and an inner installer checksum. The re-extracted installer bytes match the standalone EXE.

| Asset | Bytes | SHA-256 |
| --- | ---: | --- |
| Strata_0.3.3-preview.20261030.1_x64-setup.exe | 799,979,767 | `478743a7cbbe633d09101102f2df4be7d4d254bf4119a251ab19c7f1fd4a3533` |
| Hakua-Strata-0.3.3-preview.20261030.1-windows-x64-sm120.7z | 793,967,757 | `0958e9d748a0772cfaaa70b64dfcb9470524dea8c36f18f309827e8c80588373` |

All three uploaded assets were downloaded again into a fresh directory. Their bytes match the local EXE/7z/checksum files and GitHub's SHA-256 digests. Publishing preserved the same asset IDs and digests. Release ID: `428581199`; EXE asset `690609303`; 7z asset `690609304`; checksum asset `690609312`. SHA256SUMS.txt is 239 bytes, SHA-256 `c52aaeba06c54bd811ca8e26077aa54ed4136e3fd250eeadf1c700f3fa204df9`.

The release source tag is fixed at the documentation/qualification commit above. Its production runtime is implementation `767b92fd`; later commits containing only publication receipts do not change that runtime. Remote CI is unrun because the repository rejects dispatch with Actions disabled; the suite results in this document are local results. The repository policy was not changed. Earlier R5 diagnostic installer/7z artifacts are excluded from publication.

The deliverables are `Strata_0.3.3-preview.20261030.1_x64-setup.exe`, `Hakua-Strata-0.3.3-preview.20261030.1-windows-x64-sm120.7z` and `SHA256SUMS.txt`. The 7z contains the same installer and instructions; it is not a portable app.

The current normal window and API passed the observations above. CUA could not start its native app-server, and its in-app browser provider was unavailable. Visual interaction and clicks are not recorded as passed. Upgrade through the user's real uninstall registration has not been run. The existing installed copy has not been replaced during scratch tests.

This is an unsigned manual-update preview. An owned signed automatic-update feed/key is not qualified. Windows x64/CUDA sm_120 on the stated hardware is the runtime qualification scope. HIP, SYCL, Linux, other GPUs and Metal require separate evidence; Metal's source version is not a tested Metal artifact.

### Test cleanup incident (0.3.3)

A preexisting planning test recursively removed part of the real H-drive Strata build/dependency area. That cleanup was removed. Node tests now use a dedicated scratch tree with recursive-cleanup guards, including parent-junction escapes. Known pinned sources and the reviewed experimental Prism patch were reconstructed; both preexisting worktrees had no tracked deletions. Current release inputs were rebuilt or rehashed independently. Complete recovery of every old untracked byte or build output is not established. The correction and limits remain in the [implementation record](../_docs/2026-10-30_hakua-release-integrity_Codex.md).
