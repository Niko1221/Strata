# Releasing The Strats

How the macOS app is staged, built, and (once a signing identity exists)
published. Written for The Strats (`app/desktop`, product name **The Strats**,
bundle id `ai.strats.desktop`, own port 47837, own settings — it never writes
old Strata's files).

## Current state

- The `.app` builds and launches; the DMG builds and mounts.
- **Signing/notarization is blocked on a certificate, not on code:**
  `security find-identity -v -p codesigning` returns **0 valid identities**
  on the release Mac, so the app is ad-hoc signed only. Users must
  right-click → Open the first time (or run
  `xattr -dr com.apple.quarantine "The Strats.app"`).
- Builds are arm64-only (Apple Silicon). Node, Control's Python and the
  harness resources are arm64 Mach-O, so a universal shell binary alone
  would still not run on Intel — staging per-arch resources is the remaining
  work for Intel support, together with the `x86_64-apple-darwin` Rust target.
- English-only UI.
- **Auto-update is configured for the fork**: `plugins.updater` checks this
  fork's `latest.json` first and upstream Strata's second, verified against
  the fork's own updater pubkey (in `tauri.conf.json`). The private key
  lives **outside the repo** at `~/.tauri/strats-updater.key` (no password)
  — back it up somewhere safe; losing it means no signed update can ever be
  published for this pubkey. Caveat, honestly: upstream's releases are
  signed with upstream's key, which this pubkey cannot verify, so in
  practice updates install from this fork; the upstream endpoint is listed
  second and simply yields no verified update. Accepting upstream-signed
  updates would require upstream's pubkey instead — the two cannot both
  verify under one key.

## Staging the bundled components (reproducible, verified 2026-12-05)

All under `app/desktop/src-tauri/resources/`. Each step was re-run from
scratch on the M5 release Mac; backups (`.bak`) were used and removed.

1. **Node** — digest-pinned official build:
   `bash app/desktop/scripts/fetch-node.sh` (v24.12.0, SHA-256 verified;
   `--check` verifies an existing install without downloading).
2. **Control** — stage with the *bundled* Python 3.12 (system Python 3.13
   fails the terminal build):
   `app/desktop/src-tauri/resources/control/python/bin/python3.12 app/desktop/scripts/stage-control.py`
   then `--check` ("installer ok"). On a truly clean machine, first stage
   once with any Python ≥3.12 that can build it, then use the bundled
   interpreter for restages.
3. **Harness** — built from the pinned upstream checkout, not copied:
   clone `https://github.com/deepseek-ai/deepseek-harness`, check out the
   commit pinned in the installed app's `BUNDLE.json`
   (`571902028a75c64c1d767f4ae5fd099485f0ddf0`, 0.2.1-alpha.3),
   `pnpm install --frozen-lockfile`, `pnpm run build:artifacts`, then
   `node app/desktop/scripts/stage-harness.mjs --src <clone>` (it boots the
   staged copy once as proof) and
   `node app/desktop/scripts/prepare-harness-bundle.mjs` (verifies the
   `strata-pi-ai-context-safety-v2` patch). System pnpm works; corepack's
   network fetch is broken on the release Mac, so a `corepack` shim that
   delegates `pnpm` to the installed pnpm is used for the staging script.
4. **Engine bundle** — staged by Control into the install folder at runtime
   ("engine bundle: kept in the install folder"), nothing to stage by hand.

## Build

```sh
cd app/thestats && npm run build           # UI
rsync -a --delete dist/ ../host/dist/      # stage UI where the host serves it
cd ../desktop && CARGO_PROFILE_RELEASE_STRIP=none npm run build:app
```

Version source of truth is `app/desktop/src-tauri/Cargo.toml` (bump it and
`app/desktop/package.json` together; 0.1.0 was the first fork release).

For a release with updater artifacts signed by the fork key:

```sh
TAURI_SIGNING_PRIVATE_KEY=$HOME/.tauri/strats-updater.key \
CARGO_PROFILE_RELEASE_STRIP=none npx tauri build --bundles app,dmg \
  --config '{"bundle":{"createUpdaterArtifacts":true}}'
```

This emits `The Strats.app.tar.gz` + `.sig` beside the `.app`. Tauri does
not write `latest.json` in this setup — generate it for the release
(binary search path `download/v<version>/The%20Strats.app.tar.gz`, the
`.sig` file's contents as `signature`, platform key `darwin-aarch64`).

`CARGO_PROFILE_RELEASE_STRIP=none` is required on this toolchain (stripping
breaks the proc-macro dylibs, E0463).

## DMG

Interactive/GUI build (Finder available):

```sh
cd app/desktop && CARGO_PROFILE_RELEASE_STRIP=none npx tauri build --bundles dmg
```

Headless build (no Finder session): after any one dmg-target build has
vendored `bundle/dmg/bundle_dmg.sh`,

```sh
bash app/desktop/scripts/make-dmg.sh       # -> bundle/dmg/Strats_<version>_aarch64.dmg
```

`make-dmg.sh` also runs `tools/packaging/binary_deps.py --mac-min-os` so no
bundled Mach-O can require a newer macOS than the app's 15.0 floor.
Checksums: `shasum -a 256 <dmg>` into `SHA256SUMS.txt` beside the DMG
(release-relative filename only).

## Once a Developer ID exists (the remaining release steps)

1. Install the "Developer ID Application" certificate into the login
   keychain; confirm with `security find-identity -v -p codesigning`.
2. Sign: set the identity for the bundler (Tauri: `bundle.macOS.signingIdentity`
   in `tauri.conf.json`, or the `APPLE_SIGNING_IDENTITY` env var), rebuild
   `.app` + DMG. Every bundled Mach-O (Node, Python, engine) must be signed
   before the outer signature or notarization rejects the bundle.
3. Notarize:
   `xcrun notarytool submit <dmg> --apple-id <id> --team-id <team> --password <app-specific-password> --wait`
   then `xcrun stapler staple <dmg>` and verify with `spctl -a -t open --context context:primary-signature <dmg>`.
4. Publish: `gh release create v<version> <dmg> SHA256SUMS.txt <tar.gz>
   <tar.gz.sig> latest.json` on the fork with release notes. The updater
   keypair is separate from the Developer ID and already configured (see
   "Current state"); notarization (step 3) only removes the Gatekeeper
   warning for DMG downloads — updater installs are signature-checked by
   the app itself either way.

## Verification done for 0.2.23 (2026-12-05)

- `tsc --noEmit`, `vite build`, host tests (`machine-guard.test.mjs` 7/7),
  Rust guard tests 7/7.
- Browser smoke against the packaged app on 47837: exit 0, no console
  errors, no overflow (desktop + 390×844), setup-import isolation with
  byte-identical old files.
- Real button clicks: model Unload empties the instance list; Sport+
  countdown disables Enable for 5 s, then enables; mode persists as `sport`
  with the thermal guard off.
- DMG mounts read-only and contains `The Strats.app` + Applications link.
