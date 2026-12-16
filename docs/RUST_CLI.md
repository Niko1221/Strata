# The Rust command line

The `strata` command has a native Rust front end under `terminal/crates/strata-cli`. It is the
entry point the launchers now prefer when a build is present. The Python CLI is still the
reference implementation and the **exact fallback** for every command that has not been ported yet,
so the feature set does not shrink while the migration is in progress.

## What is native today

| Command | Status |
| --- | --- |
| `strata --version` | Native: the line names the Rust front end. |
| `strata --native-status` | Native: what is ported, the application folder and the interpreter the fallback uses. |
| `strata hub list` | Native: Hugging Face search by organisation, tag, search text or GGUF, with `--json`. |
| `strata hub files REPO` | Native: the files of a repository with size and SHA-256. |
| `strata hub download REPO` | Native: resumable, size- and SHA-256-checked download of model or adapter files; `--merged` leaves LoRA adapter files out so a merged harness-adapter GGUF can be picked with `--file`. |
| `strata hub use PATH` | Native entry: starts the existing launch path with `--model-path PATH`. |
| `strata complete --shell bash\|zsh\|fish` | Native: generated from the checked-in CLI grammar (`grammar.json`). |
| `strata install [setup.py options]` | Native in a source checkout: the setup arguments and environment are handed to `setup.py`; bundle layouts, help and Windows use the Python path. |
| `strata connection list\|show\|create\|set` | Native on POSIX: reads and edits owner-only connection records with the same validation, bytes and revision as Python. |
| `strata config show` | Native on POSIX: resolves URL, connection, credential reference, timeout and their origins as Python does. |
| `strata topo` | Native when `--exe`, `$STRATA_TOPO_EXE` or a source checkout names `strata-topo`: same probe arguments, timeout, crash-quiet environment, output and error codes as Python. Choosing an installed engine component by hardware uses the Python resolver until that part is ported. |
| `strata status --json` | Native for a `/v1/telemetry` server with an explicit URL/connection or `STRATA_URL`/`STRATA_CONNECTION`: same request, bearer token, 2 MiB limit, error codes and field-by-field sanitized snapshot as Python. Human status, the running-launch lookup and older servers without `/v1/telemetry` keep the Python path. |
| `strata monitor --once --output json` | Native when JSON output is requested and the address is explicit or in the environment: the same one-shot snapshot as status, with the interval/requests checks and the JSON-requires-`--once` error. Human output, the interactive monitor and the running-launch lookup keep the Python path. |
| `strata logs --output json` (one-shot) | Native for the same server shape: same activity feed and JSON/human-rule errors. `--follow`, JSONL streaming, the human formatter and the running-launch lookup keep the Python path. |
| `strata models list --served --output json` | Native for the same server shape, including the `--install-dir` refusal and the empty-model row rule. Local installed-model listing and human output keep the Python path. |
| `strata connect` (no harness) | Native: the app/harness table in its human and `--output json` forms. A named harness, `--check`, `--write` and the connection flags keep the Python path. |
| `strata presets list\|show` | Native: reads the saved tuning presets, filters by model, and prints the same summaries, notices and JSON as Python. |
| `strata presets apply\|rename\|delete\|undo\|export` | Native on POSIX: the same preset edits, history, atomic files and JSON/human messages as Python; the remaining presets subcommands keep the Python path. |

Every other command (launch, connect, monitor, doctor, serve, models, downloads, bench, ...) is
handed to `terminal/strata.py` with exactly the same arguments, environment and working directory.
The new `hub` command has a Python reference implementation in `strata_cli/hub.py` as well, so a
checkout whose native binary has not been built still lists and downloads from Hugging Face; the
native path is used once it exists. Set `STRATA_CLI_TRACE=1` to see which path ran;
`STRATA_CLI_PYTHON=off` makes a non-native command fail instead of falling back, which is how a
test proves a command is native. Set `STRATA_PYTHON_CLI=1` to start the Python entry point from the
launcher.

## Build and run

```sh
cd terminal/crates/strata-cli
cargo build --release
./target/release/strata --version
./target/release/strata --native-status
./target/release/strata hub list --org openbmb --gguf
```

The launcher (`terminal/bin/strata`, `strata.cmd`, `strata-direct.ps1`) prefers, in this order:
`$STRATA_RUST_CLI_BIN`, `bin/strata-native(.exe)`, `bin/strata-native(.exe)` under the root, then
`crates/strata-cli/target/release/strata(.exe)` and the debug build in a source checkout. A release
archive should build the crate and place the binary as `bin/strata-native`; `cargo build --release`
followed by `terminal/crates/strata-cli/build.sh` does exactly that, and `package_terminal.py`
includes the file when it is there. The launcher then uses it with no environment change.
`bin/strata-native` is the long-term replacement for the shell and script launchers.

## Browse models and harness adapters

The native `hub` command is the CLI window onto Hugging Face for models that are not in Strata's
built-in catalogue:

```sh
strata hub list --org openbmb --gguf
strata hub list --org AtomicChat --gguf --tag harness-adapter
strata hub list --tag harness-adapter --tag pi
strata hub list --tag abliterated --search MiniCPM5
strata hub files openbmb/MiniCPM5-15B-A2.5B-GGUF
strata hub download openbmb/MiniCPM5-15B-A2.5B-GGUF --file '*Q4_K_M.gguf'
strata hub download harness-hub/Inkling-2-Mini-pi-adapted-GGUF --merged --file '*Q8_0.gguf'
strata hub use strata-hub/MiniCPM5-15B-A2.5B-GGUF
```

`hub list` filters by repository owner (`--org`, repeated), tags (`--tag`, repeated), a search
string, GGUF files (`--gguf`) and the abliterated tag (`--abliterated`). `hub files` shows every
file's size and LFS SHA-256. `hub download` selects every `.gguf` plus a LoRA adapter stored beside
it; a repository without GGUFs selects its safetensors/config/tokenizer files. `--file GLOB` can be
repeated and matches the repository path or the file name. Files are written beside a `.part` while
they come, resumed on the next run, and checked against the Hub's size and SHA-256. `--dry-run`
shows the plan without writing, and `--json` gives the machine-readable answer.

`hub use PATH` hands the folder or file to `strata launch --model-path PATH`. That launch checks
the architecture and the engine as it always does; a model the engine cannot run is refused there
with the same sentence it always used. Listing and downloading a model never claims engine support.
Harness adapters are PEFT/LoRA repositories or their merged GGUF releases: a merged GGUF is an
ordinary model file for the launch path; a LoRA repository is fetched for a runtime that can apply
it (keep the `adapter/` files and the adapter config next to the model).

## Migration contract

A command is ported when it is listed in `NATIVE` in `terminal/crates/strata-cli/src/main.rs` and
the Rust code handles its whole grammar. Each port follows these rules:

1. **Same contract.** The same arguments, exit codes, standard output and standard error for the
   same inputs. Python's exit codes are part of the interface: 0 success, 2 usage/refusal, 5 a
   component that is not installed, 6 a file/OS failure. Tests for the Python path are the
   acceptance tests for the Rust path.
2. **Native first, fallback exact.** A command that cannot parse an argument it does not know yet
   must fall back before doing anything, never print a partial native result. The fallback passes
   the original argument vector through without rewriting it.
3. **No hidden environment.** The native path uses the same per-user folders, environment
   variables, files (mode and owner on POSIX) and HTTP rules as the Python path. It never adds a
   new network destination or a new store.
4. **Prove it.** A new native command gets a test that runs it with `STRATA_CLI_PYTHON=off`, and a
   test of any failure it can produce. The fallback stays tested by the existing Python suite.
5. **Document the move.** Update the table above and `--native-status` in the same change.

`cargo test` in `terminal/crates/strata-cli` runs the Rust tests. The Python tests that drive the
CLI live in `terminal/tests/terminal` and must keep passing; the launcher must still work when no
`strata-native` binary is present (installed archives without one use the Python launcher).

The completion grammar is exported by `python terminal/tools/cli_grammar.py` to
`terminal/crates/strata-cli/grammar.json`; regenerate it with every grammar change.
`terminal/tests/terminal/test_rust_cli_grammar.py` fails when the checked-in document is stale and,
when a native binary is built, checks that its three scripts are byte-identical to the Python ones.

## Remaining work

The interactive part (`launch`, the monitor TUI, `connect`) and the large read-only commands
(`doctor`, `status`, `models`, `scan`, `downloads`) are not ported yet. Their logic is in
`strata_cli` and `strata_control`; porting them is the next milestone and does not need a change
to the Python server or the engine. The Python source stays in the archive until the last command
is ported; the launcher prefers the native binary at every step, so a ported command is used even
when the fallback is still present for the others.
