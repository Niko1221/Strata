# Implementation Log: upstream Strata 0.2.27 intake (OpenCode)

- **Date**: 2026-12-05 (JST)
- **Worktree**: `H:\Strata\worktrees\hakua-0112-build` (detached at the pre-merge `main`, `567f6aa65`)
- **Goal** (user instruction): "公式の0.2.27" — take in official Strata 0.2.27 after the 0.2.26 intake,
  keeping the fork's features, with the Python 3-way merge tool.

## 1. What 0.2.27 is

`upstream/main` = `f73230dbd` (tag `v0.2.27`), 17 commits past the 0.2.26 the fork already took
(`067c61cde`). Its engine change is one line: `engine/CMakeLists.txt` project version
`0.1.74` → `0.1.74.2`. **No engine source file changed** — the loop adapter, verify, prefill and
generate are untouched, so this intake neither fixes nor worsens the `LoopVisit` gap recorded in
`_docs/2026-12-05_hakua-v0112-mixed-arch-engine_OpenCode.md`.

What it does bring (80 files, +851/−782): the Qwen4 GGUF install fixes (a draft-layer build no
longer stops a Qwen4 install in the desktop app; a person's own Qwen4 GGUF folder takes its shard 2
under its own names; a Qwen4 UD-IQ4_XS / UD-IQ3_XXS install is ready without the Q4_K_XL shard;
`strata-q4-lite` starts with `--vram-reserve 1536` on a Windows display card), picture-reader
tolerance in setup (a missing or unfetchable reader no longer stops a Qwen3.6 / own-path / Hy4 /
Inkling install, and a model without picture support installs with pictures off), `strata_install`
accepting every Context memory format the app offers, the Terminal's Qwen4/Ling display names and
Models-page rows, the settings register's Loop sentence, `strata_mcp` fixes, docker publish for
shape engines, and new tests (`test_setup_own_qwen4_shards.py`, `test_setup_control_argv.py`,
`test_inkling_vision_optional.py`, `test_harness_display_names.py`, `test_docker_*`).

## 2. The merge

`tools/oneway_upstream_merge.py`, base `781d7d55a`, fork `567f6aa65` (main), upstream `upstream/main`.
Dry run first, then apply; both 9,086 paths, 0 errors:

| decision | count |
|---|---|
| retain fork | 8,546 |
| three-way merge | 502 |
| adopt upstream | 33 |
| delete | 2 |
| binary_conflict | 3 |

The three binary conflicts are test fixtures the fork already carries (`golden_codec.bin`,
`pic_448.png`, `qwen4_35b_ud_q4_k_xl.json.gz`); the tool keeps the fork's bytes and they are
recorded here. The 51 both-sides-changed files from the 0.2.26 intake were not re-opened: upstream
did not touch engine sources in 0.2.27, so they retain the fork's bytes as before.

## 3. Two defects found and handled, both in the tool and both the same class as the first intake's

**The two `delete` decisions were wrong.** They name `_docs/2026-10-25_HermesAgent_StrataPlugin統合_Antigravity.md` and
`_docs/2026-10-25_最新上流統合_DeepSeek派生_任意GGUF統合_Antigravity.md` — fork-only files that
exist at neither the merge base (`781d7d55a`) nor upstream, and are tracked and on disk in the
fork. A one-way merge has no basis for deleting them; the paths are non-ASCII and this is the same
defect class the 0.2.26 intake hit (185 tracked paths wrongly deleted, the audit there found by
comparing tracked-before against disk). Both files survived this time: measured after the apply,
`tracked=True on_disk=True` for both.

**The apply left a stray untracked llama.cpp tree** at `engine/third_party/strata-llama/` (42
files, written at the minute the apply finished, untracked in git, and byte-different from the
fork's tracked root `third_party/strata-llama/` in 41 of 42 files). It tripped
`tools/check_no_ggml.py --sources`, whose rule is an unconditional failure for "a llama.cpp tree
inside the repo (engine/third_party/strata-llama, third_party/llama.cpp)". Removed as an apply
artifact; the tracked root copy (the one `tools/vision/CMakeLists.txt` points at) is intact with
its 42 files.

## 4. The fresh worktree was itself incomplete, and 185 files were restored again

The 0.2.27 work happened in a worktree created fresh with `git worktree add` from `origin/main`.
An audit against the tracked list (14,188 paths) found **185 tracked files absent from disk** — the
`research/` corpus and its neighbours, i.e. exactly the set the 0.2.26 intake had restored into the
previous worktree and committed. The cause is the fresh checkout, not this merge: the apply's own
decision list deletes only 2 paths. Restored with
`git checkout --pathspec-from-file` over the 185 paths; re-audit: **0 missing**.

Consequence worth recording: a fresh `git worktree add` on this fork cannot be trusted to have
materialised every tracked file. The tracked-list-vs-disk audit is now a standing step after any
new worktree, not only after a merge.

## 5. Checks after the intake

| check | result |
|---|---|
| `tools/settings_register.py --check` | **exit 0** (upstream's Loop sentence merged cleanly) |
| `tools/release_manifest.py --check` | **ok (0.11.2, engine 0.11.2)** |
| `tools/check --only docs` | **7/7 passed** after two fixes, below |
| `tools/check --only py-tests` | interrupted at peak memory pressure (free RAM 0.02 GiB) while the Playwright E2E suite ran concurrently; **re-run owed** |

The docs step's two failures after the intake, both fixed:

1. **links** — three broken local links in upstream's own `tools/research/{hy4-bonsai2,nkat-urt-cik}/REPORT.md`
   (`../../_docs/…`, `../../docs/…`). Upstream has **no `_docs/` directory at all**, so those links
   are dead in upstream too; in this fork `_docs/` is at the repository root, so from
   `tools/research/<name>/` the correct climb is `../../../`. Fixed the three link targets the same
   way as the 0.2.26 intake's link fixes; 639 pages, all resolving.
2. **check_no_ggml** — the stray tree in §3; removing it returned the check to **0 problems**.

## 6. Not verified

- `py-tests` was interrupted (see the table) and is owed a clean run on a machine not simultaneously
  running the Playwright suite.
- The three model artefacts the intake's model work depends on (`pack-trunk40`,
  `expert-profile-40x256.bin`, `mtp-rt`) were built from the pre-intake tools; 0.2.27 changed none
  of `terminal/tools/{iq_pack,make_profile,mtp_qwen4_rt,qwen4_split_gguf}.py`, measured before the
  apply, so they remain valid.
- No chat turn on real weights yet.
