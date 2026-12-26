# Neutrino-2 on Strata

Neutrino-2 is a model family in the FV51 format. Strata runs it on the Inkling engine (`strata-inkling`, the same engine as Inkling-2-Mini): the trunk sits on your graphics card, the MoE experts run in system memory (RAM), and the key/value cache can spill into RAM too. That keeps it working on small cards and on machines with no card at all.

Neutrino-2 has no picture reading (vision) and no drafter. One chat at a time (`--parallel 1`), one card by default.

## The files you need

One `.weights` file, with up to three sidecar files beside it:

```
neutrino-2-server.weights              the model itself (required)
neutrino-2-server-rotations.f16        rotation weights (optional)
neutrino-2-server-codebooks.f32        codebooks (optional)
neutrino-2-server-vocab.bf16           vocabulary (optional)
```

The sidecars are optional: when one is missing the engine uses its own defaults for that part and says so. A `tokenizer.json` and `chat_template.jinja` beside the model give you the chat pack; without them the engine reads the vocabulary from the `-vocab.bf16` sidecar.

Put the files in Strata's models folder:

```
<data>/models/neutrino-2/
```

(`<data>` is your Strata data folder — the place `strata launch` puts models, e.g. `%LOCALAPPDATA%\Strata\models` on Windows or `~/.local/share/Strata/models` on Linux.) Or keep them anywhere and point Strata at the folder with `--model-path`.

## Run it from the Terminal

```
strata launch --family neutrino-2 --model fv51 --model-path "G:\stratamodels\neutrino-2" --context 32k
```

Setup checks the files, installs what it needs, writes the start script and starts the server. It picks a context length that fits your machine (16K, 32K, 64K or 128K; on the machine measured below it chose 128K). `--context 32k` forces 32K, the size measured below. With `--yes` it takes the defaults and starts without questions. Add `--no-tui` for a plain log.

If the files are already in `<data>/models/neutrino-2/`, you can leave `--model-path` out:

```
strata launch --family neutrino-2 --model fv51 --yes --no-tui
```

When it is running, the API is at `http://127.0.0.1:8080/v1` (OpenAI style) and `http://127.0.0.1:8080/v1/messages` (Anthropic style). `strata launch --status` shows it, `strata launch --stop` stops it.

## Run it from the app

The app's Models page lists Neutrino-2 as a family. Choose it, then use local model files: point it at the folder (or the `.weights` file) that holds your FV51 build. Strata checks the files, prepares the model and loads it. Nothing is downloaded and nothing is copied.

You can also add the model as a custom build: the app accepts a `.weights` file, names it Neutrino-2, and keeps your files where they are.

## What it measured like

One machine, RTX 3050 Laptop (4 GB), 16 GB RAM, Windows, driver 621.47. The engine is this repository's `strata-inkling` built with the FV51 adapter on; the FV51 path was on with `STRATA_INK_EXPERIMENTAL_FV51=1`, which `strata launch` sets for you. Experts S2_K, context 32768, one 42-token prompt, 32 tokens generated:

| Run | Prefill | Decode | KV cache |
|---|---|---|---|
| GPU (the card + RAM hybrid) | 12.4 ppts (5.16 s) | 8.2 tps | fp8 |
| CPU only (`--cpu`) | 5.5 ppts (11.64 s) | 2.1 tps | fp16 |

On this machine the GPU run is about 3.9× faster at decoding and about 2.3× faster at prefill than the CPU-only run the same day. Both runs completed; the GPU run left about 78 MiB of card memory free after loading.

Memory on the GPU run: the trunk took 3.29 GB of card memory; the experts ran in system RAM; the fp8 key/value cache spilled into RAM (2112 MiB for the full 131072-token context the engine chose). Repeat runs reuse the expert disk cache.

On the same machine, `strata launch --family neutrino-2 --model fv51 --model-path <folder> --context 32k --yes --no-tui` loaded the model (about 5 minutes, cold) and answered a chat request over the API: a 41-token prompt came back with a 152-token answer. That is one prompt on one machine, not a quality test.

These are one-run numbers from one machine, not a benchmark suite. Your card and your model file will differ.

## Building the engine from source

The FV51 adapter is compiled in by default (the CMake option `STRATA_INK_EXPERIMENTAL_FV51` is ON). The feature itself is opt-in at run time: the engine only uses the FV51 path when `STRATA_INK_EXPERIMENTAL_FV51=1` is in its environment. `strata launch` puts that in the run config for you. If you start `strata-inkling.exe` by hand, set the variable yourself:

```
set STRATA_INK_EXPERIMENTAL_FV51=1
strata-inkling.exe --native "G:\stratamodels\neutrino-2\neutrino-2-server.weights" --bench --prompt-ids 42 --gen 32
```

The default Inkling-2-Mini path is unchanged whether or not the variable is set.

`strata launch` uses the newest `strata-inkling` engine installed under your Strata components folder. A build you place there — in a folder named `<version>-<platform>-<backend>-<variant>` with its `engine-component.json` — is picked up automatically; `strata components` shows and installs engines.