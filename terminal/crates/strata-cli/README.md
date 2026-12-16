# strata-cli (Rust front end)

The `strata` command's native Rust entry point. It is a drop-in replacement for `bin/strata` and
`terminal/strata.py` arguments: each command that has been ported runs natively, and every other
command is handed to the Python CLI with exactly the same arguments, so the feature set is never
reduced during the migration.

Native today: `--version`, `--native-status`, `complete` (bash/zsh/fish from `grammar.json`), `install`
(a source checkout's setup.py launcher), `connection list|show|create|set` and `config show` (the saved monitor connections on POSIX), `status --json`, `monitor --once --json`, `logs --json` (one-shot) and `models list --served --json` (version 1 telemetry, with an explicit address or saved connection), `topo` (when the engine program is named by `--exe`, `$STRATA_TOPO_EXE` or a source checkout), `presets list|show|apply|rename|delete|undo|export` (the saved tuning presets), and
`hub` — the Hugging Face model and harness-adapter browser and downloader (`hub list`, `hub files`, `hub download`,
`hub use`), and the `connect` harness list (the app-specific config generators keep the Python path).

```sh
cd terminal/crates/strata-cli
cargo build --release
./target/release/strata --version
./target/release/strata --native-status
./target/release/strata hub list --org openbmb --gguf
./target/release/strata hub list --tag harness-adapter --tag pi
./target/release/strata hub files openbmb/MiniCPM5-15B-A2.5B-GGUF
./target/release/strata hub download harness-hub/Inkling-2-Mini-pi-adapted-GGUF --merged --file '*Q8_0.gguf'
./target/release/strata doctor --help      # falls back to the Python CLI today
```

`./build.sh` builds the release binary and copies it to `terminal/bin/strata-native` (the filename
the launchers and the terminal archive look for). The launchers (`terminal/bin/strata`, `strata.cmd`,
`strata-direct.ps1`) prefer `bin/strata-native`, then a cargo build in the source checkout.
`STRATA_RUST_CLI_BIN` names a binary directly; `STRATA_PYTHON_CLI=1` forces the Python entry point.
When the native binary is not built, `hub` has a Python reference implementation (`strata_cli/hub.py`) with the same
interface, so the feature is available from a plain checkout.

`--native-status` prints the native commands, the application root and the interpreter the fallback
uses. `STRATA_CLI_PYTHON=off` refuses the fallback, which is how a test proves a command is really
native. `STRATA_CLI_TRACE=1` writes the chosen path to stderr. `STRATA_PYTHON` selects the
interpreter, as in the shell launcher.

`hub` lists repositories by organisation, search text or tag (`harness-adapter`, `abliterated`, ...),
shows their files with size and SHA-256, downloads selected files resumably with a size and SHA-256
check, and hands a download to `strata launch --model-path`. The strategy and the migration rules
are in `docs/RUST_CLI.md`; `cargo test` runs the crate's tests.
