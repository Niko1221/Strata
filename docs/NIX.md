# Nix: the reproducible build

This repository has a Nix flake. It builds Strata (the Terminal, the engine and the model) from pinned sources,
so the same inputs give the same program on every machine. It also has the development environment the engine's
source build needs, and the commands that run the checks and the benchmark.

## What you need

Nix with flakes enabled. Nothing else: the compiler, the Python packages, ROCm and the tools the engine's build
needs all come from the flake.

```sh
nix --extra-experimental-features 'nix-command flakes' build .#strata
```

## The package

| What | Command |
| --- | --- |
| The whole thing (Terminal, engine, model) | `nix build .#strata` |
| The server, ready to run | `nix run .` |
| Just the engine (the AMD card, from source) | `nix build .#strata-engine` |
| The Terminal's code and its Python packages | `nix build .#strata-terminal` |
| The model's tokenizer | `nix build .#strata-tokenizer` |
| The model file | `nix build .#strata-model` |

`nix run .` starts the server on 127.0.0.1:8080 with the pinned model (the Inkling-2-Mini GSQ-RCO IQ3_S GGUF)
and the engine compiled from source for the AMD card (gfx803: the RX 570 / 580 / 590) against ROCm 5.7. The
package's `strata` command takes any other command of the Terminal as well:

```sh
nix run . -- serve --port 8090
```

The first build takes a while: the engine is compiled (10-20 minutes) and the model (11.4 GB) is downloaded.

## The model

The model is a flake input: its address and its hash are in `flake.lock`, so the same bytes are used everywhere.
Another model file (another Inkling-2-Mini GGUF):

```sh
nix build .#strata --override-input model /path/to/other.gguf
```

A folder works too, and keeps the name of the file inside it (`--override-input model /path/to/folder`).

The picture reader (the Vision shard) is an input of its own (`vision`), pinned the same way.

The run config in the store names the model and the Vision shard by their own names (the store calls a single-file
input "source"). The Terminal reads a model by its header, so the placement plan is right whatever the file is
called.

## The development environment

```sh
nix develop
```

It has: the ROCm 5.7 the AMD engine is compiled against (`ROCM_PATH`), cmake and ninja, the Python packages the
Terminal needs and the ones the checks need (pytest, textual), Node 24 for the app's checks, and the Vulkan tools.
The Python and the Node are on the PATH, so the checks and the app's own tests find them as they are. The Python
carries its packages with it (they are in the interpreter's own environment, not in `PYTHONPATH`), so a program that
starts Python in isolated mode still finds them.

A compiler runtime in an inherited `LD_LIBRARY_PATH` is dropped from the shell. The engine's CPU build (this
shell's compiler) would then load a newer libstdc++ than it was built with, and its tests would stop with a glibc
error. Every program in the shell finds its own runtime through its RPATH.

## The commands

| What | Command |
| --- | --- |
| The repository's checks | `nix run .#test` |
| One step of them | `nix run .#test -- --only py-tools` |
| The setup (the engine from source, the model, the run config) | `nix run .#setup --backend hip --family inkling-2-mini --model GSQ-RCO-IQ3_S --yes --no-start` |
| The benchmark (Strata against llama.cpp CPU and Vulkan) | `nix run .#bench` |
| The report of that benchmark | `nix run .#bench-report` |
| llama.cpp's server (CPU) | `nix run .#llama-cpu -- -m model.gguf -ngl 0` |
| llama.cpp's server (Vulkan) | `nix run .#llama-vulkan -- -m model.gguf` |

## The benchmark and its report

`nix run .#bench` measures the engine the flake built (the same one `nix run .` serves) against the two llama.cpp
servers the flake builds. Every engine reads the same model file, with the same context, the same prompt text and
the same sampler, one request at a time. The run's files go to `bench-results/inkling-vs-llamacpp` (outside `docs/`),
because they hold paths and logs that are the machine's own.

The run's settings (the context, the threads, the llama.cpp flags and the notes about this machine) are in
`tools/bench/machine-rx570.json`. `STRATA_BENCH_SHORT_ROUNDS` (3), `STRATA_BENCH_LONG_ROUNDS` (1),
`STRATA_BENCH_OUT` and `STRATA_MACHINE` change what is run and where it goes. The cells run in phases: the
short questions three times (the decode comparison), then the 4k prompt once and the 16k prompt once (a long
prompt takes llama.cpp's CPU backend over two hours on a small card). `STRATA_BENCH_TIMEOUT` (3600 s) is how
long a server may stay silent during a request; the 16k cell gets its own limit, `STRATA_BENCH_LONG_TIMEOUT`
(10800 s), because the server says nothing while it reads the prompt.

`nix run .#bench-report` turns that run into a page in `docs/bench-results/`, with the shape of the other reports
there, and rebuilds the index of that folder. The page names no machine, no user and no address: the paths, the
login, the host name and the private addresses are replaced before the page is written.

The run this flake made on an RX 570 is published:
[2026-12-05-community-rx-570-gfx803-inkling-vs-llamacpp](bench-results/2026-12-05-community-rx-570-gfx803-inkling-vs-llamacpp/).
Strata decoded at 7.10 tok/s, llama.cpp's CPU backend at 1.90 tok/s and its Vulkan backend at 1.89 tok/s on the
same model file, the same settings and the same prompt.

The run takes hours on a small card (the 16k prompt alone is about three hours on an RX 570), because every arm
starts fresh and reads the whole prompt.

## What is pinned, and where

- nixpkgs 24.11: the ROCm 5.7 packages the AMD engine is compiled against. It is the last nixpkgs with them.
- A newer nixpkgs: the llama.cpp builds (the machine's own Vulkan driver needs a newer glibc) and the Python
  packages (the ones `terminal/requirements.txt` pins).
- llama.cpp b12939: the comparison's other two engines.
- The model: the `model` input (the Inkling-2-Mini GSQ-RCO IQ3_S GGUF at a pinned Hugging Face commit).
- The Vision shard: the `vision` input.

## Notes

- The Nix engine is built with the release engine's baseline, so an AVX2 CPU of any kind runs it. The setup's
  engine is built for the machine it is built on.
- The package serves the model from the store and never writes there. The engine's log and its working folder are
  in `$XDG_STATE_HOME/strata`.
- The package reads the card and the RAM and adds the Terminal's own placement plan to the engine's arguments
  (how much of the model goes to the card, how much to the RAM). Without it the engine plans for itself and keeps
  a tiny expert arena in the card's memory: 0.9 tok/s against 7.5 tok/s with the plan's caps on an RX 570.
- The package is for Linux on the AMD card (x86_64). The llama.cpp builds and the development environment are
  there for every system the flake lists.
- The setup still works the way it always did (`./setup.sh --backend hip`). The flake only adds a second way to
  get the same engine, with every input pinned.
