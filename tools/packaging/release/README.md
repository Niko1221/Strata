# Release tools

The scripts that assemble, check and publish a release, moved into the repository after Strata 0.2.25, where they lived outside it and were copied and
renamed for every release. Nothing here has a version in its name. Every value that changes from release to release is in one JSON file, the **release plan**,
and every script takes `--plan`. Standard library only, plus the release tree's own `strata_control` and `feed_tool.py`. Run with `python -I`.

Nothing here signs by default, and no key location is built in. A key is a path on the command line, is read only by `feed_tool`, and is never printed.
`assemble_release.py` and `mac_intake.py` sign: a test run needs a test key, `--real` needs the plan's `release_key_id`, and each says which key it signs with
before it signs. `publish_github.py` is the only script that writes to GitHub, and each writing stage needs `--confirm-stage <name>`.

## The order of a release

| Step | Script | What it does |
| --- | --- | --- |
| 0 | `release_plan.py plan.json --manifest docs/data/release.json` | validates the plan against the manifest (versions, tag, planned families) |
| 0 | `python tools/release_manifest.py --check --families ling32` | the release switch of every planned family is `true` (also done by `check_release.py`) |
| 1 | `stage_src.py` | `git archive` of the release commit as one tgz for every builder, plus its whole-tree hash |
| 2 | `gate_src.py` | on every builder, right after extraction and before any build step: GATE-SRC-OK or no build |
| 2 | `python tools/release/app_mode_install_gate.py` (CI: `python tools/check --only app-gate`) | **the app-mode install gate, every release.** setup.py in the desktop app's install mode for every family, source and machine profile with the app's own settings: every install argv through the app's guard, `install_plan` and setup's argument parser for every setting the app can send, a Qwen4 GGUF run config "ready" with its own files, a person's own Unsloth folder, the install tests under the guard. APP-MODE-INSTALL-GATE-OK or no release. Run it again on the built Control with its bundled Python: `<bundled python> -I tools/release/app_mode_install_gate.py --root <Control folder> --skip-tests` |
| 3 | `mac/mac_term_build.sh`, `mac/mac_dmgcheck.sh` | on the Mac: the unsigned Terminal archive and Control preview; the mounted dmg check (the owner then signs with `tools/packaging/mac/sign-and-notarize.sh`) |
| 4 | `verify_pkg_manifest.py`, `scan_tar_abi.py` | every package folder against its own manifest and the glibc floor; the ABI floor of a Control archive |
| 5 | `mac_verify_only.py` | the owner's signed zip, read-only: notary logs, Developer ID on every Mach-O, versions, byte identity with the unsigned kit |
| 6 | `mac_intake.py` | Mac Control from the signed Terminal, the Metal engines taken apart, signed for the feed, packed; Tauri `.sig` files for the installers |
| 7 | `assemble_release.py` | signs the packages, builds both feeds, `install-manifest.txt`, `SHA256SUMS.txt` into a new `UPLOAD` folder |
| 8 | `check_release.py` (and `check_harness.py`) | the folder against its own feeds, the live feeds and the plan; every installer ships the pinned Harness |
| 9 | `verify_control_keys.py`, `verify_embedded_keys.py` | which public keys Control and the desktop binary embed (the release key, not a test key) |
| 10 | `finalize_assets.py`, `fill_body.py` | `ASSETS.txt`, `UPLOAD-ORDER.txt`; the Downloads table of the release body |
| 11 | `publish_github.py --stage check`, then `git`, `draft`, `upload`, `flip`, `verify` | one stage per call; each is safe to re-run |
| 12 | `.github/workflows/winget-release.yml` (or `winget_manifest.py`) | publishes `Niko1221.Strata` to `microsoft/winget-pkgs` automatically on release publish when `WINGET_TOKEN` is set, or generates + validates manifests locally with `winget validate` |

A private release candidate goes through the same steps with a test key (no `--real`, `check_release.py --pub <test feed-key.pub.json>`), then through the
release grid (`docs/RELEASE_GRID.md`, `grid.py stage-feed`).

## The release plan

`release-plan.example.json` is a documented example filled with the values of Strata 0.2.25. Copy it and change every value.

| Field | Meaning |
| --- | --- |
| `app_version`, `terminal_version` | app and Terminal version (the installer names follow from it); `terminal_version` defaults to `app_version` |
| `control_version`, `engine_version` | version of the Control archives, and of the strata-engine / strata-inkling / strata-ling32 packages built for this release |
| `commit`, `tree_hash` | the full release commit and its whole-tree hash (`gate_src.py`, 64 hex) |
| `repo`, `tag` | GitHub `owner/name`; the tag (`v` + `app_version`, derived when absent) |
| `previous` | `tag` of the live release this one follows and `feeds_dir`, a folder (relative to the plan) with copies of its two live feeds; carried entries must equal them |
| `feed_sequence_min` | the lowest sequence of each feed (live + 1; Control ignores a feed that does not go up). `assemble_release.py` uses exactly these |
| `carried` | rules `{prefix, tag, version}` for packages that are not rebuilt and stay at an absolute url in an earlier release; the longest prefix wins. Entries must equal the live feed's |
| `carried_expect` | optional: the number of carried entries over both feeds |
| `retained_assets` | files an attach leaves on the release that no feed points at (it never deletes): they may sit in the complete folder |
| `held_install_lines` | an attach that ships no Control for a platform (0.1.76: no Mac update): that platform's `install-manifest.txt` line of the live release, kept word for word; its archive must be in `retained_assets` with the line's sha256 and size. A package row held the same way stays flat: a `carried` rule with the release's own tag covers it, and it must equal the live row |
| `required_packages` | packages that must be in the feeds, with `{engine_version}` and friends filled in (e.g. the Windows SYCL packages) |
| `planned_families` | model families the release ships; each `terminal/data/<family>-sources.json` must not say `"released": false` |
| `shipped_families` | optional: model families whose `data/<family>-sources.json` must say `"released": true` INSIDE every Control (all feeds), and the Mac app archive `Strata.app.tar.gz`: the release switch of the shipped build, not of the source tree (what Control reads at run time); `check_release.py` fails an archive that hides a family or lacks the file |
| `release_key_id` | the feed key id a real release is signed with; a test run must not use it |
| `without` | parts this run leaves out: `installers` (all installers, `latest.json`, the app member), `appimage`, `dmg`, `aarch64` |
| `forbidden_name_parts` | file name parts no release file may have |
| `body_forbidden_words` | words the release body may not contain |
| `glibc_floor` | highest GLIBC symbol version per Linux platform |
| `mac_engines`, `engine_base`, `extra_build_ids` | the Metal engine folders the owner signs next to the app; the 12-hex commit the engines were built from when it differs from the release commit (`engine/` must be identical; `mac_intake.py` proves it with git); build ids a lane names by release |
| `expected_main` | commits `origin/main` may be at when the release is pushed (a fast-forward) |
| `docker_flavors` | lists of flavours for the `docker` stage |

## Inputs the scripts do not make

The built installers and Terminal archives, the engine package folders from the build boxes, the signed Mac zip and its unsigned kit zip, the live feeds of the
previous release (download them anonymously into `previous.feeds_dir`), the release body, and the key files (by path). The AppImage chain is in
`tools/packaging/appimage/` (the Harness gate for the AppImage is read through `--appimage-log` on a PC without `unsquashfs`).

## Deliberately not here

Left in the lane notes because they are specific to one release or one machine: the per-release fix gates and grid cell makers, the A/B and final tables, the Vast
and box cleanup scripts, the fingerprint matrix, the one-off ports between release scripts, and the Mac kit scripts that depend on one Mac's folder layout and locks
(app build, hand-over zip, Tauri tool set-up). The earlier all-in-one real-signing chain with fixed package waves is replaced by `assemble_release.py`
(`feed_tool` already compresses in parallel).

## Tests

`python tools/packaging/release/test_release_tools.py` (offline). It assembles a synthetic release with a throw-away test key, checks it, breaks one thing at a time
(a sha256, a file, a carried entry, a sequence, a required package, a planned family), and runs the git stages of `publish_github.py` against a local bare
repository and a fake `gh`. The end-to-end tests assemble from the checkout's git HEAD and skip themselves when tracked files have uncommitted changes.
