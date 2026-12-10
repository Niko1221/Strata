# RigBench

RigBench runs speed and capability tests against an LLM server on another machine and turns the results into
charts and reports you can share. It runs on your Mac or Windows laptop and reaches the server over SSH. It works
with any server that speaks the OpenAI chat API: Strata, vLLM, llama.cpp, SGLang and others.

It needs Python 3.9 or newer and nothing else. No packages to install.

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

## Set up once

1. **An SSH key**, so RigBench can log in without a password.

   Mac (Terminal):

   ```bash
   ssh-keygen -t ed25519
   ```

   ```bash
   ssh-copy-id you@server-address
   ```

   Windows (PowerShell; OpenSSH is part of Windows 10 and 11):

   ```powershell
   ssh-keygen -t ed25519
   type $env:USERPROFILE\.ssh\id_ed25519.pub | ssh you@server-address "cat >> ~/.ssh/authorized_keys"
   ```

   Then `ssh you@server-address` should log in without asking for a password.

2. **Get RigBench**: copy this `tools/rigbench` folder to the laptop, or clone the repository.

3. **Open it.** Mac: double-click `RigBench.command`. Windows: double-click `RigBench.bat`. The app opens in your
   browser at `http://127.0.0.1:8765`. It only listens on your own computer.

   Or from a terminal in this folder:

   ```bash
   python3 -m rigbench ui
   ```

4. **Machines page**: fill in the server's address and your user name, the folder on the server where copied
   models go (put it on the fast M.2 drive, for example `~/models`), and the start and stop command of each
   server program. In a start command, `{model}` becomes the model's path on the server and `{port}` the port:

   ```text
   vllm serve {model} --tensor-parallel-size 2 --port {port} --max-model-len 32768
   llama-server -m {model} --port {port} -ngl 999 --split-mode layer
   strata launch --model-path {model} --gpu 0,1 --port {port} --yes --no-tui
   ```

   The settings live in `~/RigBench/config.json`, and the page can edit that file directly too.

5. Press **Test connection** on the **Test a model** page. The sidebar shows each GPU live: memory, load,
   temperature, power and the PCIe link.

## Models

The **Models** page links the folders that hold models. A folder can be:

- **on the server**: models there are used where they are. Nothing is copied.
- **on this computer**, including a network share you have mounted (in Finder: Go, Connect to Server, then
  `smb://nas/models`; it appears under `/Volumes`).
- **on another machine** you reach over SSH (macOS or Linux), added under *Other machines on your network* on the
  Machines page.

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
