# The Terminal's Rust programs

One Cargo workspace. The Python Terminal stays the reference: each program here either does a job the scripts did, or answers
one question for Python through a versioned contract, with Python's own code as the fallback.

| Crate | Program | What it does |
|---|---|---|
| `strata-launcher` | `strata` | Finds the Python that runs the Terminal and hands it the command line unchanged. It is `bin/strata` (`bin/strata.exe`) in every Terminal archive, built by `tools/packaging/package_terminal.py`. |
| `strata-gguf-preflight` | `strata-gguf-preflight` | Reads a GGUF shard's metadata and tensor directory in bounded memory. A native helper of `strata_control/native_helpers.py`: off unless `STRATA_NATIVE_HELPERS` names it. |

## The launcher

`strata` looks for `strata.py` in its own folder, then in the parent folder (`<root>/bin/strata`). It follows a link on PATH into
the installation. It takes the first usable Python in this order:

1. `STRATA_PYTHON`. It always wins. It must be a file that can run, or the launcher stops.
2. The private runtime of the installation: `<root>/python/bin/python3` (Windows: `<root>\python\python.exe`). The launcher sets
   `PYTHONNOUSERSITE=1` and removes `PYTHONHOME` and `PYTHONPATH` for it.
3. The virtual environment of a source checkout: `<root>/.venv` (setup.sh, START-HERE.bat).
4. A Python 3.10 or newer: `python3` or `python` on PATH and the usual macOS places (Windows: `py -3`, then `python`).

On Windows it also sets `PYTHONUTF8=1`. On Unix Python replaces the launcher (exec). On Windows the launcher waits for Python,
ignores Ctrl+C itself and returns Python's exit code. Every failure of the launcher itself is exit code 5 with one line on stderr.

What changed from the scripts that archives up to 0.2.31 carried (`bin/strata`, `bin/strata.cmd`, `bin/strata-direct.ps1`):

- The arguments reach Python exactly as typed on Windows too. `strata.cmd` let cmd.exe re-read `& | < > ^`.
- On Linux and macOS a source checkout's `.venv` is used, as on Windows.
- The launcher does not check the API server's packages before `serve` and `bench`. `strata.py` already does it, and its message
  names the missing package.

An installation made before keeps its scripts: `strata update` changes Control, not the install's `bin` folder. Both start the
same `strata.py`.

In a source checkout, run `python terminal/strata.py`: the checkout has no `bin` folder.

## Rules

- Edition 2024, Rust 1.85 or newer.
- No unsafe code and no unused code: `unsafe_code` is forbidden and `unused` is an error for every crate (`Cargo.toml`).
- Clippy with warnings as errors, and `cargo fmt`.
- Code, comments and messages in English.

## Build and check

```sh
cd terminal/crates
cargo build --release            # target/release/strata, target/release/strata-gguf-preflight
python ../../tools/check --only rust
```

A Terminal archive builds the launcher itself (`package_terminal.py`, `LAUNCHER_TARGETS`): static musl on Linux, so it needs no
glibc. A Linux builder adds that target once: `rustup target add x86_64-unknown-linux-musl`.

The `rust` step of `tools/check` runs `cargo fmt --check`, clippy and `cargo test`; GitHub's Checks workflow runs it on Linux,
Windows and macOS. The launcher's end-to-end tests (`strata-launcher/tests`) start the built program against fake installations
and run on Linux and macOS. Its search order is tested on every system.
