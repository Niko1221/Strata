# Hakua merge goal audit (2026-12-23)

Snapshot after `be185ec9e` on `zapabob/Strata` `main`. Evidence-based; not a completion claim.

| Requirement | Evidence | Status |
|-------------|----------|--------|
| 3-way merge with `Niko1221/Strata` main, keep Hakua-only | `git rev-list --count main..upstream/main` = 0; `upstream/main..main` = 1309 Hakua commits | **Fork ahead; no new upstream commits to ingest** |
| RustXNG 1.2.0 | `app/host/server/rustxng-runtime.mjs` `RUSTXNG_VERSION = '1.2.0'` + host tests | **Wired in tree** (bundled exe SHA gate) |
| CPU TTS speechcpp + irodori OGG read-aloud | `app/host/server/speech.mjs`, `irodori-pdd.mjs`, `read-aloud.test.mjs` | **Wired in tree** (stage harness separate) |
| GUI advanced panel official + Hakua extras | `app/host/server/catalog.mjs` Advanced group (`adv.*`) | **Present** (full UX parity vs upstream not re-diffed this session) |
| Qwen4/DSV41 splitters + ngram | `tools/hakua/dsv41_split_gguf.py`, `tools/ds4_to_qwen4_engram/`, `pack_gguf` `--engram-extra` @ `be185ec9e` | **Pack + splitter in tree; judge bridge separate** |
| README rewrite | `README.md` / `README.ja.md` Hakua banners exist | **Not rewritten end-to-end this sprint** |
| Build + overwrite install | Stage `C:\Strata\Apps\Strata-app-0.13.1-stage97`; Control synced @ `be185ec` | **Control synced; Host still 0.13.6a build on stage** |
| commit+push main | `origin/main` @ `be185ec9e` | **Done** |
| tag + GitHub release for latest fixes | Latest tags `v0.13.6` / `v0.13.6a` per `_docs/RELEASE_NOTES_*` | **`be185ec` not tagged yet** |

## Local-only / uncommitted

- `engine/src/universal_gguf/universal_gpu.cu` (+22/-5) — oracle work; **out of `be185ec` scope**
- Stray binaries under `terminal/engine/*.exe` — **do not commit**

## Recommended next (goal order)

1. Tag `v0.13.6b` + short release notes (DSV41 split Engram pack, MCP `deepseek41`, Hakua memory epistemic).
2. Optional Host patch bump if UI strings change; else document Control-only release.
3. README.ja merge narrative + upstream diff policy (one doc pass).
4. `python tools/check` on CI-like Linux or narrowed Windows subset before installer.