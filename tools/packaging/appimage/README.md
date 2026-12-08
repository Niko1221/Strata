# Linux AppImage build (one script)

`build_appimage.sh` builds `Strata-<app version>-linux-x86_64.AppImage` from a release commit on a Linux build host. It replaces the
hand-run chain of the 0.2.25 release (a warm-up script, a final script, three repair scripts and five resume scripts that lived outside the
repo, about 3 hours from the hash to the AppImage). It is resumable, re-runnable, and works on a fresh Ubuntu 22.04 or 24.04 rented box (root, internet, 16+
cores, 40 GB free). Where the owner PC has to send something, it sends compressed files with retries (the uplink to a rented box is about
0.7 MB/s); everything public the builder fetches itself.

## Why a chroot

The AppImage must run on glibc 2.35 (Ubuntu 22.04), so it is built in an Ubuntu 22.04 (jammy) debootstrap chroot. A rented box is a container: the
chroot has no `/proc` (mount is refused). That has four consequences the script handles: Rust is installed from the host into the chroot tree
(rustup-init needs `/proc`), rustc links with GNU ld (`-fuse-ld=bfd`, rustc 1.90+ uses an lld wrapper that reads `/proc/self/exe`), the two linuxdeploy
AppImages that tauri downloads are extracted on the host and replaced by wrapper scripts, and the last step (packing the AppDir into an AppImage)
and all later checks run on the host.

## Use

On the build host, root:

```
bash build_appimage.sh --commit <40 hex> --tree-hash <64 hex whole-tree hash> [--state DIR] [--terminal-archive FILE] [--src-tgz FILE]
```

From the owner PC, to a rented box (`vast_rent.py` rents; `drive_builder.py` uploads, starts, polls and fetches):

```
python tools/packaging/appimage/drive_builder.py all --host root@IP --port N --inputs <folder with harness-stage.tar.gz and runtime-x86_64> \
     --commit <40 hex> --tree-hash <64 hex> --out <local folder>
```

In Git Bash on Windows set `MSYS_NO_PATHCONV=1` first, or a `--state /root/...` argument is rewritten into a Windows path. Rented-box tips: check the
real IP of the instance (the listing's location was wrong once), test one 3 MB `scp` before anything else (a host that resets connections is replaced, not repaired),
and destroy the box when `fetch` is done.

`all` = `up` (the kit and the inputs, skipping files whose sha256 is already there) + `start` (detached with setsid; refuses a second run) + `poll` (prints
`<state>/status` lines until `BUILD-APPIMAGE-DONE` or `BUILD-APPIMAGE-FAIL <stage>`) + `fetch` (AppImage, REPORT.txt, file list, logs). Each can be run alone, so a
dropped connection costs nothing.

Resume: run the same command again; stages that are done (`<state>/done/<stage>`) are skipped. `--from STAGE` starts there, `--only STAGE` runs one,
`--force STAGE` redoes one (and invalidates every later stage), `--list` shows the state. A state dir remembers its commit and refuses another.
Logs: `<state>/log/<stage>.log`.

## Stages

1. `preflight`: host OS, free disk, tools (installs debootstrap, git, squashfs-tools, ...), state dir.
2. `jammy`: debootstrap of Ubuntu 22.04 (probes the manifest's mirror candidates, accepting one only if its `dists/jammy/InRelease` answers 200 and says `Codename: jammy`, takes the fastest; the host's apt files are never read; `--mirror URL` is probed the same way and used alone; `--base-tarball` skips debootstrap), `/s` -> `bin/bash` link (the wrappers start with `#!/s`).
3. `chroot-pkgs`: build tools and the webkit2gtk-4.1 / gtk-3 / appindicator / soup-3 / ssl / xdo development packages.
4. `rust`: rustup-init (sha256 from the same release server) run on the host into `/opt/jammy/opt/rust`; toolchain from `--rust-toolchain` or the manifest.
5. `node`: node 24.12.0 from nodejs.org, archive sha256 pinned (same value as `app/desktop/scripts/fetch-node.sh`); `bin/node` is both the npm toolchain and the private runtime the app bundles (its sha256 is pinned too).
6. `inputs`: the Harness stage archive (sha256, then after unpacking file count, bytes and tree digest via `tree_digest.py`) and the AppImage runtime (sha256) from `--inputs` (default `<state>/upload`), verified against `inputs.manifest.json`.
7. `source`: `git fetch` of the commit from `--git-url` (default the public repo) or `--src-tgz` (embedded commit id checked); `GATE-SRC` (whole-tree hash, `gate_src.py`) before anything is written into the tree; BUILD_ID.
8. `terminal`: the Terminal linux-x86_64 archive: `--terminal-archive`, or built here with `tools/packaging/package_terminal.py` (pinned CPython and hash-locked wheels, fetched and verified by it).
9. `control`: Control staged on the host by `stage-control.py --archive`, run with the CPython that is inside the Terminal archive (jammy's 3.10 refuses a symlink that 3.12 accepts); `COMMIT` is checked. The app version comes from `Cargo.toml`, the Control version from the staged `VERSION`; `--app-version` / `--control-version` only assert them.
10. `prep` (chroot): `stage-control.py --check`, `npm ci` + host build, Harness and node copied into the resources, `check_harness_bundle.py` on the Harness, engine-bundle emptied.
11. `build1` (chroot): `tauri build --bundles appimage`. It downloads linuxdeploy and stops there (no `/proc`); the downloads are the point.
12. `ldwrap`: **first** the cached downloads are copied to `<state>/orig/` (never overwritten, never left as `*.orig` next to the wrappers: linuxdeploy scans its own folder for plugins), then both are extracted on the host into `/opt/jammy/opt/ld1`, `ld2` and replaced by the wrappers (`ldwrap-*.sh.tmpl`; the main one patches tauri's gtk / gstreamer plugin scripts with `patch_gtk.py` before each run). A cached file that already is a wrapper without a saved original is refused (delete it and run `build1`). appimagetool, mksquashfs, desktop-file-validate and zsyncmake are linked into the chroot's `/usr/local/bin`.
13. `build2` (chroot): tauri again; the AppDir is made, the pack step stops (needs `/proc`).
14. `pack`: the AppDir packed on the host with the original appimage plugin and the pinned runtime.
15. `finish`: `repack-appimage.sh` (puts the staged control / harness / node bytes back), `--check`, `test_appimage_elf.py`, Harness gate (`check_harness_bundle.py --platform linux <AppImage>`).
16. `selftest`: the app's own headless `--self-test` (host, bundled Control and App Host, `/api/health`, Control status); the JSON report must say `"ok": true`.
17. `report`: `GATE-BIN appimage <sha256> <bytes> <name>`, versions, rustc, payload digests of control / harness / node / host, the file list; AppImage copied to `<state>/out/`.

## Inputs (inputs.manifest.json)

| input | where it comes from |
|---|---|
| node 24.12.0 linux-x64 | nodejs.org, fetched by the builder, sha256 pinned |
| Rust | static.rust-lang.org, fetched by the builder (toolchain pinned in the manifest to the version of the last green build, 1.100.1) |
| apt packages, jammy base | the Ubuntu mirrors |
| source | the public repo (or a `git archive` upload) |
| Terminal archive | built on the builder (or uploaded) |
| Harness stage | uploaded: the staged Linux Harness (`pnpm deploy --prod` of the pinned Harness commit plus the three Strata patches). Make the archive and the manifest numbers with `pack_inputs.sh` on the box that has the stage; `check_harness_bundle.py` proves it is the pinned one |
| AppImage runtime | uploaded (944,632 B, not on the public type2-runtime releases any more) |

To change an input, change the manifest in the same commit as the product pin it belongs to.

## Tests

`python -m unittest tools.test_appimage_build` (offline): bash syntax, manifest against `harness-pin.json` and `fetch-node.sh`, stage order, ldwrap never overwriting the cached downloads, wrapper header, digests, `patch_gtk.py`, no release-specific constants in the scripts.

## Observed (v0.2.25 commit, 16-thread Ryzen host, Tokyo, Ubuntu 24.04 host, two cold runs)

preflight to report in 15.5 min (jammy 3 min, chroot packages 4 min, rust + node + inputs + source 30 s, Terminal archive 1 min, build1 2 min, build2 3 min, pack + finish 1.5 min), first try, on a box that cost 0.108 USD/h.
Both runs: GATE-SRC OK (8456 files), Harness gate OK, `repack --check` 0 files differ, ELF test OK (16 tests), `--self-test` ok. Size 289,147,384 B both times; sha256 differs
between the two runs (the Control payload is not byte-reproducible: pip writes build-path hashes into the entry-point lines of the wheels' `RECORD` files); the Harness, node and host payload digests are identical.

## Not done / limits

- **Known limit: the Control payload in the AppImage is not byte-reproducible.** Two builds of the same commit give AppImages with different sha256. The differences are in `control/`: the wheels' `RECORD` files (pip writes build-path hashes into the entry-point lines) and `BUNDLE.json` (it records the hash-locked file, the wheel versions and the digest of the Terminal archive it was staged from; the 0.2.25 AppImage was built from a wheelhouse and recorded none of them). The Harness, host and node payloads are identical. Compare two AppImages by payload digests, not by file hash.
- `gate_src.py` is not in this folder: the one copy is `tools/packaging/release/gate_src.py`, and `drive_builder.py up` puts it into the kit it uploads.

- The chroot path is the only path. A host that has `/proc` in a chroot (a VM) could build natively; it was not needed and is not implemented.
- The Harness stage is not rebuilt here (pnpm, the Harness repo, patches): it is an input.
