# Hakua merge goal audit (2026-12-23)

Snapshot after `85f5c810e` on `zapabob/Strata` `main`. Evidence-based; not a completion claim.

| Requirement | Evidence | Status |
|-------------|----------|--------|
| 3-way merge with `Niko1221/Strata` main, keep Hakua-only | `git rev-list --count main..upstream/main` = 0; `upstream/main..main` = 1311 Hakua commits | **Fork ahead; no new upstream commits to ingest** |
| RustXNG 1.2.0 | `rustxng-runtime.mjs` + `tests/web-search-rustxng.test.mjs` (8-case host suite, 2026-12-24) | **Wired; tests pass on dev host** |
| CPU TTS speechcpp + irodori OGG read-aloud | `speech.mjs` + `tests/read-aloud.test.mjs` (Ogg/WAVE, v0.13.6a host) | **Wired; tests pass on dev host** |
| GUI advanced panel official + Hakua extras | `app/host/server/catalog.mjs` Advanced group (`adv.*`) | **Present** (full UX parity vs upstream not re-diffed this session) |
| Qwen4/DSV41 splitters + ngram | `tools/hakua/dsv41_split_gguf.py`, `tools/ds4_to_qwen4_engram/`, `pack_gguf` `--engram-extra` @ `be185ec9e` | **Pack + splitter in tree; judge bridge separate** |
| README rewrite | `a40f3c3a5` EN/JA fork table + DSV41 quick start + HTML fix; locale installer names `0.13.6a` | **Partial; full narrative pass still open** |
| Build + overwrite install | Stage97: `npm run build` + robocopy `host/dist`+`server` @ `1d67d6cac`; Control @ `85f5c8` | **Stage host `package.json` 0.13.6a; installer/nsis rebuild not run** |
| commit+push main | `origin/main` @ `d97879423` | **Done** |
| tag + GitHub release for latest fixes | Tag `v0.13.6b`; published release https://github.com/zapabob/Strata/releases/tag/v0.13.6b | **Done for Control-focused 0.13.6b** |

## Local-only / uncommitted

- `engine/src/universal_gguf/universal_gpu.cu` (+22/-5) — oracle work; **out of `be185ec` scope**
- Stray binaries under `terminal/engine/*.exe` — **do not commit**

## Recommended next (goal order)

1. Host/installer rebuild if About or bundled `control/` must ship `d97879423` (else stage sync + published **v0.13.6b** is enough for prepare/memory).
2. README end-to-end pass (install funnel, model matrix, upstream parity callouts).
3. `python tools/check` on CI-like Linux or narrowed Windows subset; fix feed-model flakes if chasing py-tools green.
4. Decide `[Engine]` commit for `universal_gpu.cu` oracle phase or keep local until Golden-36 gate.