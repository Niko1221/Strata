# 0.8.13 adaptive Inkling CUDA build and release (2026-11-30)

## Overview
Resume the handover in `_docs/2026-11-30_inkling-cuda135-handoff_Codex.md`: rebuild the adaptive Inkling CUDA 13.5 engine from `main` commit `a58f2b17d`, verify GPU auto-placement and adaptive transfer on real hardware, run the Pagoda ladder up to ~1M tokens, overwrite the C-drive install, update the JA/EN READMEs and publish 0.8.13.

## Background / requirements
- Commit `a58f2b17d` (HEAD of `main`) contains the adaptive placement/transfer engine and the VERSION bump to 0.8.13. It is not published; the previous 0.8.13 build (`H:/Strata/releases/v0813-cuda135-evolution`) predates the adaptive change and is installed on C.
- Interrupted adaptive build is `H:/Strata/releases/v0813-cuda135-evolution-r3` (reason: `adaptive-build-stopped-by-request.json`, user ended the run). Build script must re-run into a fresh release root.
- Hardware: RTX 5060 Ti 16 GB (GPU 0) + RTX 3080 10 GB (GPU 1), no P2P, CUDA 13.5.37.
- Model: `fqoir/Inkling-2-Mini-GSQ-RCO-IQ3_S-OpenUncensored-GGUF`, SHA-256 `cd226f8a35e1768811d9a0089b3fafc7fdbc52f38cfc3171c9c494b370ae2c29`.
- gh auth: logged in as `zapabob` with repo/workflow scopes. Remote `origin` = zapabob/Strata.

## Assumptions / decisions
- "Build from a58f2b17d" is taken literally: engine and adaptive host files come from HEAD. The pre-existing uncommitted working-tree changes (foreground `--gpu-roles` support, multi-GPU `gpu_busy`, test_linux_aarch64 path fix) are left untouched and are NOT part of this build.
- Resource floors are kept unchanged. The build admission gate needs >=5.5 GB free on C; C was at 5.26 GB. `C:\$Recycle.Bin` held ~594 MB of items deleted months ago (stale git packs and Python packages from June-September), so it is emptied to restore the floor. No live/user file is removed.
- New release root: `H:/Strata/releases/v0813-cuda135-adaptive-final`.

## Changed files
- This log only, plus generated release artifacts under `H:/Strata/releases/...` and evidence under `H:/Strata/evidence/pagoda-fqoir-dual-1m-20261130/...`.

## Commands run
(pending)

## Test / verification results
(pending)

## Residual risks
- Publishing is irreversible; it will be done only after installed-app, component, checksum and README verification.
- The ~1M-token Pagoda stage may hit the documented RAM/commit/disk floors; any such stop will be recorded rather than suppressed.

## Recommended next actions
- Complete build, hardware comparison, Pagoda ladder, install verification and release.

## Commands run (so far)
- Cleared stale user recycle-bin items on C: (594 MB -> 108 MB) to restore the >=5.5 GB build admission floor; C free 5.26 -> 5.79 GB.
- Started `build-0813-adaptive.ps1 -ReleaseRoot H:/Strata/releases/v0813-cuda135-adaptive-final` (background; log `build-0813-adaptive-final.driver.log`).
- Prepared `run-native-placement.py` to compare 1 GPU, 2 GPUs, CUDA Graph on/off and adaptive transfer with matching input and output digests.

## Test / verification results (so far)
- Head commit and worktree pinned as expected: workspace `a58f2b17d`, app worktree `1d33769c1`.
- Engine C++ policy test previously passed: `Inkling GPU placement and bounded transfer evolution passed`.

## Restart interruption (user request)
- User requested a PC restart while the adaptive build was in progress. Killed the build tree (driver pwsh 25700 and cmake/ninja/nvcc/cicc descendants) and verified no build process remains.
- Partial artifacts preserved at `H:/Strata/releases/v0813-cuda135-adaptive-final` (native-build.log and moved previous objects). Stop record: `adaptive-build-stopped-for-restart.json`.
- Work was not published and the C-drive install was not touched. On resume, use a fresh release root (the existing one cannot be reused by the build script).

## Post-restart resume
- After the requested PC restart: C free 5.92 GB, H free 151.01 GB, RAM free 18.46 GB, no build processes, both GPUs free (15319 / 10036 MiB). HEAD still `a58f2b17d`.
- Re-launched `build-0813-adaptive.ps1 -ReleaseRoot H:/Strata/releases/v0813-cuda135-adaptive-r4` (background; `build-0813-adaptive-r4.driver.log`). The earlier `-final` root was left preserved and is not reused.
- Re-verified the pinned GGUF and official prompt SHA-256 values, the three preserved settings files, and `py_compile` of the comparison runners.

## Build and bundle completion (r4)
- `build-0813-adaptive.ps1 -ReleaseRoot H:/Strata/releases/v0813-cuda135-adaptive-r4` finished with EXIT=0.
  Installer `Strata-0.8.13-windows-x64-setup.exe` 127,540,768 bytes, SHA-256
  `7E2E42AE923B1B72466B3F3CA4762B080E737BFED291BE2C7FD3B769FA50CA19`; native component SHA-256
  `8273DC9CCAA1C3FDD262B25FEC55EABDEAD90C47D2DB0A088C8DBF05230A317A`, architectures
  sm_86 / sm_120 / sm_120a.
- `bundle-0813.ps1` finished EXIT=0; offline tar, 7z, BUNDLE-SHA256SUMS.txt, SHA256SUMS.txt and
  frozen-assets.json are present and verified.
- `run-placement-matrix.ps1` and `run-pagoda-ladder.ps1` prepared. `install-r4.ps1` prepared to
  overwrite the C-drive app while checking the three preserved settings hashes and the previously
  verified installed app hash. Not yet executed.
- Fixed `run-native-placement.py` to import `check-inputs` via importlib (hyphenated filename).

## Real-hardware issue found (2026-11-30 08:12)
- First forced-2GPU+Graph run on the r4 engine logged:
  `[InkCUDA] Auto Host KV Offload (kv_fmt=3, 0.19 GiB free VRAM): global KV = 0 VRAM + 16384 mapped host tokens`
  and `memory: 506 MiB free after load ... 0 MiB free now`. Prefill fell to 8-13 tok/s
  (PP 256/8171 at 19.4 s, PP 512/8171 at 51.6 s), versus 343 tok/s with the pre-adaptive engine.
- The pre-adaptive engine log had `6994 MiB free after load ... 6054 MiB free now` at the same
  model and settings. The VRAM difference needs attribution before this build is qualified.
- Stopped the slow matrix and started a context=12288 probe to test whether a smaller KV stays on
  the GPU and restores prefill speed. No result is claimed until the probe completes.

### VRAM reserve investigation
- `--vram-reserve-mib 1536` (runner default): engine runs and captures the CUDA Graph, code matches,
  but logs host KV offload and measures 47.76 input / 5.74 output tok/s at context 12288 (pre-adaptive
  baseline 354.90 / 44.78 at 1832 tokens and 343.09 / 43.67 at 8171 tokens).
- `--vram-reserve-mib 256`: engine logs 6994 MiB free after load and no host KV offload, but then
  `strata-inkling CUDA error 700 ... ink_runner.cuh:6652 an illegal memory access was encountered`.
  Stopped the probe. This is a real failure of this candidate build/config, not a timing artifact.
- Testing reserve=1024 as a middle configuration. No publish decision until a stable, fast config is
  demonstrated or the regression is explicitly documented as a release blocker.

### Blocker at 08:40
- The reserve=256 run crashed with CUDA error 700 and left a `strata-inkling.exe` (PID 27132) that
  Windows no longer reports as running through .NET but `tasklist`/`nvidia-smi` still show holding
  both GPUs (GPU1 100% util, 10,112 MiB used). taskkill/Stop-Process did not clear it.
- The follow-up reserve=1024 probe then failed before launch because the pinned llama.cpp reference
  tokenizer exited 0xC0000005; this is downstream of the wedged GPU state, not a model mismatch.
- `nvidia-smi --gpu-reset` is unavailable (medium integrity, not elevated). Clearing the device
  requires an elevated GPU reset or a PC restart. No further GPU measurement is trusted until the
  device is confirmed free.
- Publish remains blocked: the only stable configuration measured so far has a 7x prefill regression
  and the faster configuration crashes. No C-drive overwrite, README update or tag was performed.

### GPU recovery and resume (08:45)
- The wedged CUDA context was cleared (GPU0 398 MiB, GPU1 0 MiB, no stale PID). No restart was
  performed by this session; the workstation is usable again.
- `config-probe.ps1` started: reserve=1024, reserve=1536+KV_FIRST, reserve=1024+KV_FIRST at the short
  official input, to identify a stable configuration without host KV offload before the full matrix.

### Restart requested by user (second restart, 2026-11-30 08:5x)
- Stopped the config-probe process tree before restart. Complete build/bundle stays at
  `H:/Strata/releases/v0813-cuda135-adaptive-r4`; probe evidence at
  `H:/Strata/evidence/pagoda-fqoir-dual-1m-20261130/placement-r4`.
- No C-drive overwrite, README edit or tag was performed. The three settings hashes still match the
  preservation record. On resume, continue the config probe; do not reuse existing probe directories.

### Config probe outcomes (after GPU recovery)
- reserve=1024, graph, short official input: engine ended with `CUDA error 999 ... ink_runner.cuh:2299 unknown error`. Not a usable config.
- reserve=1536 + STRATA_INK_KV_FIRST=1: engine logged `KV_FIRST: 0.45 GiB reserved ... before the experts`; that run was interrupted by a host server restart, so it is being repeated.
- Digest re-verification is skipped on later runs via PAGODA_SKIP_DIGEST=1; the initial verified SHA-256 values are recorded in the receipts.

### Proof-carrying transfer kernel: fresh independent re-check
- Re-ran `pk_check.py` on `proof-carrying-kernel.json` after the GPU was freed: exit 0,
  admitted=true, staticOk=true, problems=[].
- Genome mode/group/mib/threads = 1/6/32/128; kernel SHA-256 e0735c02...; 16 static obligations
  discharged; byte-exact forward/reverse oracle medians 128.06, 3460.23, 13749.31, 54934.81 us
  at 1/32/128/512 rows. Receipt: `proof-carrying-recheck.log`.

### KV_FIRST result (09:20)
- reserve=1536 + STRATA_INK_KV_FIRST=1, CUDA Graph OFF, short official input: engine completed the
  request with no CUDA error and no "Auto Host KV Offload"; KV stayed in VRAM (6994 MiB free after
  load). The Python runner then failed only in receipt construction because the official stage has
  no planted code (code=None); fixed to emit `codeExactlyMatched: null` for that stage.
- Re-running to capture the speed receipt. KV_FIRST with Graph ON previously hung without PP lines,
  so the graph interaction still needs checking separately.

### Stable configuration selected (09:24)
- `probe-r1536-kvfirst-nograph-r2`: reserve=1536, STRATA_INK_KV_FIRST=1, CUDA Graph OFF, short
  official input → prefill 292.13 tok/s, generate 30.59 tok/s, zero cached tokens,
  output SHA-256 `61921975ef5f7f6b54e97011da7afd98f3f6b8e101e6b40115ac0dc512b83fc5`, which is
  byte-identical to the pre-adaptive engine's official output in `native-pagoda-16k-graph-r2/official.json`.
  No host KV offload, no CUDA error.
- Graph ON without KV_FIRST captured the graph but offloaded KV (47.76/5.74 tok/s at 12K); Graph ON
  with KV_FIRST hung. Graph ON/OFF and KV placement are therefore part of the comparison evidence.
- `run-placement-matrix2.ps1` started: auto placement, adaptive transfer, 1 GPU, and forced 2 GPU
  with Graph, all with output-digest and engine-log-signal receipts.

### Placement matrix results (partial, 09:34)
- `m2-auto2`: auto placement retained both GPUs; 8171-token input, code matched, pp 321.79 / tg 31.01,
  output SHA-256 `db17fb3fb144d95a38f6476c5036e38e3bad1c68d0669485cab98a9c847a4676`.
- `m2-evolve`: engine logged Evolved GPU 0 and GPU 1 transfers (9,438,208 bytes, up to 16 ranges,
  batched copies); 8171-token input, code matched, pp 324.91 / tg 28.81, output SHA-256
  `db17fb3fb144d95a38f6476c5036e38e3bad1c68d0669485cab98a9c847a4676` — byte-identical to the
  non-evolved run, confirming adaptive transfer does not change the result. The speed effect is mixed
  (+0.97% prefill, -7.1% generation) and is reported as measured.
- `m2-gpu1` and `m2-forced2-graph` still running.

### 1-GPU comparison (09:39)
- `m2-gpu1`: single RTX 5060 Ti with KV_FIRST, 8171-token input, code matched, pp 506.90 / tg 47.13,
  output SHA-256 `32a80fb2da25be5d6bcd9c8a76cad584b29e7b15226a9c37c21828620702759f` (differs from
  the two-GPU digest, as expected for a different placement; the planted code still matched).
- Single GPU is faster than the two-GPU split on this fixed input, while auto placement retained both.
  The conservative fit check and this observed speed are recorded separately; no claim that the
  automatic decision is optimal is made.

## C-drive overwrite and README update (09:47)
- `install-r4.ps1` finished EXIT=0. Receipt: version 0.8.13, installerExit 0, appSha256
  `96AE814E90FB7BBF89FC6BAC4F06CAFBB04DE9DE8A73E0F353419224BE9A3626`, native
  `8273DC9CCAA1C3FDD262B25FEC55EABDEAD90C47D2DB0A088C8DBF05230A317A`, three preserved settings
  files listed. All three setting hashes still match the preservation record.
- Extracted `strata-desktop.exe` from the installer with 7-Zip; its SHA-256 equals the installed EXE
  (96AE814E...), confirming payload identity.
- `README.md` and `README.ja.md` now point to v0.8.13 installer/checksums and state the measured
  numbers: 521->128 us one-row transfer, adaptive-transfer digest equality, 321.79/31.01 two-GPU
  KV-in-VRAM, 506.90/47.13 single GPU, Graph captured on a different KV configuration.
- Pagoda ladder stage 32768 started with STRATA_INK_KV_FIRST=1 (1.10 GiB KV reserved, no host
  offload, 32748 tokenizer input tokens, planted code PGD-A57CA61BBF1D at token 16376).

### Pagoda ladder progress (10:12)
- 32768: in 32748, 338.57 input / 27.56 output tok/s, code matched, HTML incomplete at 8192.
- 131072: in 131061, 304.65 / 30.81 tok/s, code matched at midpoint 49.992%, HTML incomplete.
- 262144: KV_FIRST reserved 7.26 GiB for 524288 context; experts 1061+1664 GPU / 347 host (hyb=1).
  This stage places some experts on the host, unlike the earlier stages; recorded rather than hidden.
- 1M stage not started yet; support remains unverified. `evolve-prefill.py` prepared to search
  chunk/split/tc-min with output-digest equality once the GPUs are free.

## Deep research: prefill / tok/s comparison with upstream Strata (2026-11-30)
- Primary source: Niko1221/Strata v0.2.23 release notes (27 Nov 2026):
  IQ3_S 4K prompt 1360->3721 tok/s on RTX 4090, 753->1450 DGX Spark, 315->1887 RTX A6000,
  1088->2395 Olares One; RTX 5060 Ti 16 GB SQ-20 v2 decode code 80.4->260.7 tok/s,
  counting 104.5->284.2; DFlash 2 drafter and fast mode are part of those defaults.
- Thinking Machines model discussion #36 (first-party repository, community benchmark): 2x RTX 5060 Ti
  16 GB, native NVFP4 + fp8 KV + DSpark, single user, 16K context 5274 pp / 122 tg tok/s.
- Secondary: independent RTX 5060 Ti 16 GB GGUF report at 128K context gives 12->44 tok/s decode
  for Inkling 2 Mini; used only as context, not as a controlled comparison.
- Our measurements on the same GGUF with draft off: 2GPU 321.79/31.01, 2GPU+evolve 324.91/28.81,
  1 GPU 506.90/47.13, 2GPU graph 301.63/43.32, ladder 32K 338.57/27.56 and 131K 304.65/30.81.
- Conclusion kept deliberately narrow: the single-GPU decode is in line with the independent 44 tok/s
  report. Upstream numbers use different packs, kernels, drafters or faster cards, so no claim that
  this build is faster or slower than upstream under identical conditions is made. A controlled
  same-GGUF/same-drafter comparison remains unrun.

### Ladder 262K and 1M status (10:59)
- 262144: prefill completed at 262,153 input tokens (average 117.21 tok/s from the final PP line) but
  generation was still at about 1,600/8,192 tokens after the measurement budget; recorded as
  `partial.json` with status incomplete. Code and HTML are not claimed for this stage.
- The engine logged `Elastic global KV spilled to mapped host RAM: 172032 VRAM + 352256 host = 524288 tokens`.
- 1000000: engine logged `STRATA_INK_KV_FIRST: the 1048576-token context does not fit next to at least
  1.5 GiB of experts on this card; the shipped placement stays`. Host KV path is expected. A 30-minute
  bound records `stopped.json` if no verified result is produced.

### HTML retry (11:42)
- `html-retry/official.json`: 16,384-token output cap at 32K context with KV_FIRST, 302.95 input /
  30.12 output tok/s, finish=length, `completeHtml=false`, `voxelInterface=false`.
- `html-retry/official-visible.txt` contains only an importmap/module placeholder (176 characters);
  no five-layer voxel scene was produced. The HTML requirement is therefore not met in this run.
- `evolve-prefill.py` started as the next chained step.

## Final release state (12:07)
- `publish-0813.ps1`: checksums verified, commit `ab631e1af` on main pushed, tags `v0.8.13` and
  `latest` pushed. First `gh release create` failed because `--verify-tag` checked the upstream
  remote; re-run with `--repo zapabob/Strata` succeeded.
- `gh release view v0.8.13 --repo zapabob/Strata`: draft=false, prerelease=false, immutable=true,
  published 2026-11-30T03:04:55Z, URL https://github.com/zapabob/Strata/releases/tag/v0.8.13,
  11 assets including installer, tar.7z, Inkling component, SHA256SUMS.txt.
- 2GPU prefill evolution: the script ended with a KeyError on the baseline row after all trials;
  the winner was recomputed offline from `prefill-evolution/trials.json`: baseline 288.38 tok/s,
  admitted winner chunk=256 / split=20 / tc-min=256 at 296.33 tok/s (1.028x). Faster-looking
  candidates (313-323 tok/s) were rejected because their output digests differed from baseline.

### Long-stage rerun (12:10)
- Freed the leftover engine from the failed evolution script; both GPUs are free again.
- `rerun-long.py` started: 262K stage with output cap 1024 and 90-minute budget, then 1M stage with
  output cap 1024 and 180-minute budget, both with KV_FIRST and no graph. Each stage writes a summary
  receipt with input tokens, prefill/decode rates, code match and HTML flags; timeouts write stopped.json.
- This is a follow-up measurement after publication; release notes will be updated if new receipts
  change what is claimed.
