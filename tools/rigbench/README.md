# RigBench

RigBench runs speed and capability tests against an LLM server on another machine and turns the results into
charts and reports you can share. It runs on your Mac or Windows laptop and reaches the server over SSH. It works
with any server that speaks the OpenAI chat API: Strata, vLLM, llama.cpp, SGLang and others.


## What it measures

| Test | What it does | What you get |
|---|---|---|
| speed | Prompts of set lengths (default 512 to 32K tokens), 3 runs each | Decode tok/s, prefill tok/s and time to first token, by prompt length |
| concurrency | 1, 2, 4, 8 requests at once (you can change the list) | Total tok/s, tok/s per request, first-token time p50 and p95 |
| needle | A six-digit code hidden at 10%, 50% and 90% of a long prompt | Found or not, per length and depth |
| capability | 21 fixed tasks: math, reasoning, following instructions, JSON, tool calls, code | Pass rate by area. Every answer is graded by a rule, not by another model |
| standard | Runs Strata's own `strata bench run` on the server and copies `results.json` back | The result other Strata users can compare with ([protocol](../../docs/BENCHMARK_PROTOCOL.md)) |

While the tests run, RigBench samples `nvidia-smi` and `vmstat` on the server once a second: use, memory, power and
temperature of each GPU, the PCIe link each card actually runs at, CPU load and disk reads.

Every prompt starts with a unique line, so no prefix or conversation cache can make a run look faster than it is.

## Get the app

RigBench is a desktop app for macOS (Apple silicon) and Windows. It opens in its own window; no browser.

- **Download** (once these changes are on `main`): the
  [rigbench-latest](https://github.com/ReckingBallResearch/Strata/releases/tag/rigbench-latest) release has
  `RigBench-macos-arm64.zip` and `RigBench-windows-x64.zip`. Unzip, then:
  - macOS: move `RigBench.app` to Applications. The app is not signed by Apple, so the first time, right-click it
    and choose **Open**, then **Open** again (or System Settings, Privacy & Security, **Open Anyway**).
  - Windows: open the `RigBench` folder and run `RigBench.exe`. If SmartScreen warns, choose **More info**, **Run anyway**.
- **From this folder** (needs Python 3.9 or newer): double-click `RigBench.command` (macOS) or `RigBench.bat`
  (Windows). The first start sets up a private Python environment in `~/RigBench/venv` with the window component
  (pywebview) and Keychain support (keyring), which takes about a minute.

`python3 -m rigbench ui` opens the same pages in the browser instead, and `python3 -m rigbench` alone lists the
terminal commands.

## Connect your server

The first start opens the **Server** page. Enter the server's address (for example `192.168.1.50` or
`rb-home.local`) and your user name on it, choose how to sign in, and press **Connect**:

- **Password**: the server's password. Tick *Remember the password* to keep it in the macOS Keychain or Windows
  Credential Manager; otherwise RigBench keeps it only while it is open. It is never written to a file.
- **Key file**: choose your private key (for example `~/.ssh/id_ed25519`) and give its passphrase if it has one.
- **This computer's SSH settings**: uses your keys and `~/.ssh/config`, the same as `ssh` in Terminal.

RigBench signs in, then shows what it found: the graphics cards, the CPU and memory, the drives with their free
space, and which programs that serve models are installed (vLLM, llama.cpp, Strata, also inside a Python
environment in your home folder). Give the server a name, check where copied models should go (RigBench suggests a
folder on the drive with the most free space, NVMe first), and press **Add this server**.

With a password, **Sign in with a key from now on** is on by default: RigBench makes a key for this computer
(`~/.ssh/rigbench_ed25519`), adds it to the server's `~/.ssh/authorized_keys` with your password once, and from
then on signs in with the key. No password is kept.

Later, the **Server** page shows the connection, where copied models go, and the programs RigBench can start. **Look
for programs again** finds programs installed since. **Edit** on a program shows its start command, where `{model}`
becomes the model's path on the server and `{port}` the port. **Add another server** adds a second machine; the
sidebar switches between them.

RigBench keeps one SSH connection open per server (macOS and Linux) and reuses it, so the live GPU panel and the
tests do not sign in again for every command. A new server's identity is added to `~/.ssh/known_hosts` on the first
connection; a changed identity is refused.

## Models

The **Models** page links the folders that hold models. A folder can be:

- **on the server**: models there are used where they are. Nothing is copied.
- **on this computer**, including a network share you have mounted (in Finder: Go, Connect to Server, then
  `smb://nas/models`; it appears under `/Volumes`).
- **on another computer** you reach over SSH (macOS or Linux): choose **Another computer** in the folder window and
  enter its address. For a Windows PC, share the folder and connect to the share from this computer instead.

**Add a folder** opens a folder browser for the chosen place, so you can find the folder without typing its path.
RigBench searches it up to five levels deep for GGUF files (split files are joined, a vision projector `mmproj` file
is kept with its model), `.strata` files and Hugging Face folders (`config.json` with `.safetensors`).

When you test a model that is not on the server, RigBench first copies it into the server's model storage, into
a folder named after the model. The copy goes over SSH, shows its progress, checks the free space first, and is
written under a temporary name that is renamed only when it is complete, so a stopped copy never looks finished.
The next test finds the copy and does not copy again. A model on another machine passes through this computer on
its way to the server. **Copy to server** on the Models page copies a model without testing it.

From a terminal: `python3 -m rigbench models scan`, `models list`, `models copy ID`, and
`run --model-file ID --start`.

## Run tests

In the app, on **Test a model**: pick a model, a server program and the tests, name the run and press **Start test**.
RigBench copies the model if it has to, stops what the server program was serving, starts it with the model, waits until
the model has loaded and runs the tests. A bar shows each step. Turn on **Stop the server afterwards** to free the GPUs
at the end. To test a server you started yourself, pick **What the server is serving now**.

From a terminal:

```bash
python3 -m rigbench check
```

```bash
python3 -m rigbench run --server vllm-tp2 --model-file ID --start --stop-after --label "vllm tp2" --open
```

```bash
python3 -m rigbench run --quick
```

Useful options of `run`: `--lengths 512,4k,16k,64k`, `--levels 1,2,4,8,16`, `--needle-lengths 8k,32k,128k`,
`--repeats 5`, `--thinking on|off`, `--model ID`, `--suites speed,capability`. `python3 -m rigbench run --help`
lists them all.

Each run gets its own folder in `~/RigBench/runs/`:

- `report.html`: the charts and tables, light and dark mode, hover for values
- `README.md`: the same results as Markdown, in the shape of a [community report](../../docs/COMMUNITY_BENCHMARKS.md)
- `run.json`: everything, including every request
- `requests.csv`, `gpu-telemetry.csv`: for a spreadsheet
- `log.txt`

To put runs side by side (different models, quants, engines, one GPU against two), tick them in the app and press
**Compare selected**, or:

```bash
python3 -m rigbench compare ~/RigBench/runs/RUN_A ~/RigBench/runs/RUN_B
```

## Two GPUs

Test each way you can serve the model, and compare the runs:

- vLLM across both cards: `--tensor-parallel-size 2`; across one card: `CUDA_VISIBLE_DEVICES=0` and size 1.
- Strata: `--gpu 0,1` or `--gpu 0`. See [MULTI_GPU.md](../../docs/MULTI_GPU.md).

The telemetry table shows the PCIe generation and width each card reached under load, so a report states whether the
cards ran at x8/x8 as the board was set up.

## Good to know

- **Code tests are off by default.** With **run model code here** (`--allow-code-exec`), the code the model writes
  runs on your laptop in a separate Python process, in an empty temporary folder, with a 10-second limit. That is
  not a sandbox. Leave it off if you do not trust the model.
- Prefill tok/s is prompt tokens divided by the time to the first token, so it includes the request overhead and
  the SSH tunnel. On short prompts that overhead is a large share.
- Thinking models spend tokens on reasoning before they answer. Capability answers get up to 4,096 new tokens
  (`--cap-tokens`). A FAIL with `finish_reason` `length` means the model ran out of tokens, not that it was wrong.
- `json-schema` asks for `response_format` with a JSON schema. A server that does not support it fails that test.
- The reports contain no host names, user names or addresses. Read a report before you share it all the same.
- Before you post results, read [COMMUNITY_BENCHMARKS.md](../../docs/COMMUNITY_BENCHMARKS.md): RigBench numbers are not
  the Strata standard benchmark, so label them as RigBench runs. Tick **standard** to add the standard benchmark.
