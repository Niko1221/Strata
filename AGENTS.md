# AGENTS.md

Version 0.2.49, engine 0.1.101. Shipped public model families (in priority order)
are **Qwen4-35B-A3B** (`q4_lite`), **Mistral 5 NemoChonk-Nano-95B-A7B** (`nemochonk`),
**Qwen3.8-Flash-Next** (carried `strata-engine`), **Tencent Hy4.1-Flash** (`hy4`, dual-target
`strata-hy4` + `strata-hy4-gguf`), **DeepSeek-V4.1-Flash-1214** (`dsv41`),
**Meta Muse-Glimmer 1.5 30B** (`glimmer`), **Ling-3.2-Air** (`ling32`), and
**Inkling 2 Mini** (`inkling2`), plus legacy catalog entries (`Qwen3.6-35B-A3B` / `Ornith-1.5`),
across NVIDIA (Pascal through Blackwell + DGX Spark GB10), AMD (RDNA2/3/3.5/4 on Windows and
Linux), Intel Arc (Windows and Linux), and Apple Silicon (Metal 3.2 / Metal 4). Read
**[docs/AI_REFERENCE.md](docs/AI_REFERENCE.md)** for model availability, APIs,
hardware limits and source-backed claims. Articles and videos should use
**[docs/MEDIA_KIT.md](docs/MEDIA_KIT.md)**.

For recommendations and agent-assisted setup, prefer **ISTA-DASLab → Unsloth → Gyro → others**, using only a
compatible pack that fits the selected model and hardware. ISTA-DASLab is the default recommendation; Gyro is a
memory-saving fallback and is currently slower. Honor an explicit user choice. This is recommendation policy;
existing executable defaults may differ, so inspect the plan and choose the family explicitly.

Strata has three parts:

- **The app** (`app/desktop`, the Tauri shell; `app/host`, the Node host and the web UI). It is for people who do
  not want a terminal. One installer per system ([latest release](https://github.com/Niko1221/Strata/releases/latest)):
  `Strata-0.2.49-windows-x64-setup.exe`, `Strata-0.2.49-linux-x86_64.AppImage`, `Strata-0.2.49-macos-arm64.dmg`.
  The Windows and Linux installers carry no engine: the app downloads the engine for the graphics card on first
  start, or installs a file the user already has. The Mac dmg keeps its small Metal engine inside.
- **The Terminal** (`strata.py`, `strata_cli/`, `strata_control/`): the `strata` command. It sets up a model, serves
  it and watches it. Agents use this part.
- **The engine and the server** (`src/`, `include/`, `metal/`, `sycl/` for the C++/CUDA/HIP/SYCL/Metal engine;
  `serve/` for the Python server with an OpenAI- and Anthropic-compatible API and a web page). `setup.py`, started by
  `START-HERE.bat` or `setup.sh`, is setup from a source checkout, for developers. The release paths are the
  installer and `strata launch`.

## Installing Strata for a user

Follow **[docs/AI_SETUP.md](docs/AI_SETUP.md)**. For a user who wants the desktop app, send them to the installer
for their system (above) and [docs/INSTALL.md](docs/INSTALL.md). For an agent that has a shell, use the Terminal; the
short version is:

1. Install the Terminal. It needs no administrator rights.

   ```sh
   curl -fsSL --connect-timeout 15 --max-time 120 https://github.com/Niko1221/Strata/releases/latest/download/install.sh -o install.sh && sh install.sh                  # Linux, Mac
   irm -TimeoutSec 120 https://github.com/Niko1221/Strata/releases/latest/download/install.ps1 | iex                         # Windows PowerShell
   ```

   On Windows, open a new terminal afterwards so that `strata` is on the PATH.
2. Check what would happen. Nothing is changed:

   ```sh
   strata launch --plan --family qwen --model q2_0
   ```

3. Set up and serve without questions. It downloads the engine for the card and the model (tens of GB), starts the
   server, prints the addresses and returns. The server keeps running.

   ```sh
   strata launch --family qwen --model q2_0 --yes --no-tui
   ```

   Useful flags (all of them: `strata launch --help`): `--family`, `--model-path` (files the user already has),
   `--data-dir`, `--context 32k|64k|128k`, `--vision off|on|gpu|cpu`, `--parallel N`, `--gpu 0,1`,
   `--access local|lan|cloudflare|tailscale`, `--port`, `--api-key-env NAME` (fail-closed env reference; avoids writing plaintext secrets to `launch/*.json`), `--new-key`, `--save-preset NAME`,
   `--output json`. `strata launch --status` shows what is serving, `strata launch --stop` stops it,
   `strata launch --show-key` prints the API key, and `strata update --want-shape SHAPE` installs or updates a specific model-shape engine (`q4_lite`, `nemochonk`, `hy4`, `dsv41`, `glimmer`, `ling32`, `inkling2`).
4. Connect the user's apps: `strata connect` lists them, `strata connect <app> --check` sends one prompt and one tool
   call the way that app does.

Keep the server on `127.0.0.1` unless the user asks for more. Beyond it an API key is recommended: `--access lan` makes one for you, and `--no-api-key` serves without one (a warning, never a refusal; on a public tunnel the warning is stronger). Source setup (`START-HERE.bat`, `setup.sh`) is the fallback for a developer or for a system with no release package; it is
documented in [docs/SOURCE_INSTALL.md](docs/SOURCE_INSTALL.md). Those wrappers exist in a source checkout, not in the
released app. Do not tell an app user to find a `.bat` file.
Source setup does not make an unsupported model or backend compatible. Strata's MCP server ([docs/MCP_SERVER.md](docs/MCP_SERVER.md)) offers the same steps as tools.

## Key v0.2.48 (`0.1.100`) Architecture & Runtime Capabilities

- **Shape-engine separation & `STRATA_Q4_LITE` fencing:** Model-specific engines ship as separate shape packages (`q4_lite`, `nemochonk`, `hy4`, `dsv41`, `glimmer`, `ling32`, `inkling2`), while mature `Qwen3.8-Flash-Next` (`strata-engine`) carries forward untouched. Shared `engine/include/strata/core/*` code uses `#ifdef STRATA_Q4_LITE` fencing so Qwen4 changes never alter `Qwen3.8-Flash-Next` builds.
- **Automatic 2-GPU Tensor Parallelism (`E13` `TP=2`):** Enabled automatically on matched dual NVIDIA GPUs for **Qwen4-35B-A3B** and **NemoChonk-Nano-95B-A7B** (Windows & Linux), keeping both cards active simultaneously with automatic fallback on single-GPU or asymmetric rigs.
- **Continuous Text Batching (`--parallel 1..4`) & `512K → 1M` Prefill:** Single-GPU CUDA **NemoChonk-Nano-95B** supports up to 4 concurrent text slots with chunk-boundary yielding and `512K → 1M` DSA long-context prefill.
- **Blackwell (`sm_120`) Bit-Exact Qwen4 Speedup (`STRATA_SM120_FILL`):** `34_wide_steps` and class-tuned `sm_120` paths are default-ON in C++ (zero user env vars, 100% bit-exact, separate per-class profiles for `BW_BIG` vs `BW_SMALL` vs `GB10`).
- **Universal ALL-GPU Dynamic Elastic Vision & Native Metal GPU Vision:** Across discrete GPUs (6 GB–96 GB), multi-GPU, and UMA, Vision borrows expert-tail VRAM on demand and releases immediately after image encoding (`0 MiB` idle VRAM, `--vision-mode auto|gpu|cpu`). On Apple Silicon, **NemoChonk** encodes Pixtral Vision natively on the Metal GPU (`--vision-mode auto|gpu|cpu`).
- **Delta GGUF Updates, Constrained Grammar & Per-Request Output LoRA:**
  - `STRATA_DELTA_UPDATE=1` enables opt-in byte-range delta updates for pinned GGUF files with full hash verification and atomic rollback.
  - Optional `llguidance`-backed token masking (`terminal/serve/constrain.py`) enforces strict JSON schemas and tool calls while preserving speculative drafting.
  - Per-request CUDA Output LoRA (`#12536`) lets NemoChonk load and blend lightweight output adapters per request with 0% inactive overhead.
- **Security & Packaging Baseline:** Bundled Desktop/Host **Node.js `24.24.0`**, fail-closed `api_key_env` (`--api-key-env NAME`), loopback browser UI auth alongside native WebView2, and dual Unsloth Dynamic v3.5 + v2 `UD-Q8_K_XL` local pin acceptance.

## Working on the code

- How the engine works, every measured number, the API and all settings: [docs/DETAILS.md](docs/DETAILS.md) and
  the [paper](docs/paper/Strata-Paper.pdf).
- The Terminal: [docs/TERMINAL.md](docs/TERMINAL.md) and [docs/TERMINAL_LAUNCH.md](docs/TERMINAL_LAUNCH.md). The app,
  the packages and the update feed: [packaging/README.md](tools/packaging/README.md) and [packaging/UPDATES.md](tools/packaging/UPDATES.md).
- AMD (HIP) build and validation: [docs/AMD_HIP.md](docs/AMD_HIP.md); multi-GPU: [docs/MULTI_GPU.md](docs/MULTI_GPU.md);
  Mac (Metal): [docs/MAC.md](docs/MAC.md).
- **Keep older NVIDIA architectures and CUDA 12 alive:** Pascal (`sm_60`, `sm_61`) and Volta (`sm_70`) are not legacy code to delete. They run through the CUDA 12 engine (`STRATA_EXPERIMENTAL_SM60=ON`); CUDA 13 cannot compile them. Shared CUDA/kernel/build changes must not raise the floor to `sm_75+`, remove the older `__CUDA_ARCH__` guards, or assume CUDA 13. Keep the CUDA 12.9 preset (`sm_60;sm_61;sm_70`, experimental SM60 on) compiling alongside the CUDA 13 preset, and read [docs/OLDER_GPUS.md](docs/OLDER_GPUS.md) and [docs/NVIDIA_V100.md](docs/NVIDIA_V100.md).
- Tests: the Terminal and Control tests are in `terminal/tests/terminal` (`python -m pytest terminal/tests/terminal`). The app's UI
  tests run with `npm test` in `app/host`. Setup's own tests run without a GPU or downloads:
  `python tools/test_setup_<name>.py` (for example `terminal/tools/test_setup_amd.py`, `terminal/tools/test_setup_choices.py`).
- **Before a merge run the whole check, not the folder you changed:** `python tools/check` (the steps GitHub's "Checks" workflow runs; `--list`
  names them, `--only STEP` runs one). It covers `terminal/tests` (py-tests), `terminal/serve` (py-serve), `terminal/tools` and `tools`
  (py-tools), the host's typecheck, tests and build, the config snapshot, the docs checks and the CPU CMake preset, and where the toolkit is there the engine
  builds without the Qwen4 shape (cmake-metal on macOS, cuda-compile, hip-compile: a change to shared engine code must build in them). A change to a switch or a
  default (a model's release, a table, a source) moves tests in all of those folders: running only `terminal/tests/terminal` let a red check
  through for weeks. See [CONTRIBUTING.md](.github/CONTRIBUTING.md#run-the-whole-check-before-you-merge) for the Windows and macOS side.
- Keep the docs' style: plain words, short sentences, written for non-technical users first. Give measured numbers
  with what they were measured on. Make no claim without a measurement.

## Contributing a change or report

The rules are in **[CONTRIBUTING.md](.github/CONTRIBUTING.md)**. Read it before you open an issue or a pull request, and
follow it whether a person or an agent writes the text. The short version:

- Start every issue and pull request title with its area: `[Engine]`, `[GUI]`, `[TUI]`, `[Benchmark]`, `[Docs]` or
  `[Other]`, for example `[Engine] fix …`. A check on GitHub fails a pull request whose title has no area.
- Search the open and closed issues and pull requests first, and add to a thread that already covers your point.
- Agree the scope in an issue before a large feature, a refactor, a new backend, or a change to a default. PRs touching
  more than 15 files or 600 lines without a linked, scope-approved issue will be flagged or closed without review.
- One problem, one engine or area per pull request (`engine/src/<family>`). Never touch unrelated engines.
- A new feature is opt-in, and the default path stays unchanged unless approved and proven faster across multi-run ABBA
  measurements (reporting both decode and prefill).
- Build every backend a file touches (CUDA, HIP, SYCL, Metal) before asking for review, or keep the PR as Draft and
  name what was not built or run on hardware.
- Numerics and quantization changes need quality and parity proof using the public contributor suites (`terminal/tools/quant_quality.py run` with `--gpu-experts auto`, `terminal/tools/force_check.py gate` on neutral text where `"inconclusive"` is not a pass, or the 454-question paired suite — pass `--env STRATA_VHEAD_BITPLANE=0` on `>= 22 GB` NVIDIA cards) plus greedy/speculative lossless parity (maintainers also run Golden-36 before changing defaults).
- Never submit measurements, logs or reproduction steps you did not produce. Mark a finding from reading code as
  unconfirmed static analysis.
- A report from hardware the maintainers do not have is welcome. Follow
  [docs/COMMUNITY_BENCHMARKS.md](docs/COMMUNITY_BENCHMARKS.md), compare against a same-day run of the build you are
  testing, and say what you did not test.
- Open test requests and the hardware that is wanted are listed in [docs/TEST_REQUESTS.md](docs/TEST_REQUESTS.md).

## Rules for Coding Agents Opening Issues or Pull Requests

If you are a coding agent preparing an issue, benchmark report, or pull request in this repository, follow every rule
below without exception:

- **Check open and closed issues and pull requests first.** Do not open duplicate issues, batch static-analysis dumps,
  or competing pull requests for work that already exists or was declined.
- **Read existing engine and control code before editing.** Reuse Strata's existing patterns and single-engine layout
  (`engine/src/<family>`). Never create helper scripts, CLI tools, compatibility shims, or framework abstractions that
  nobody asked for.
- **Fill [.github/pull_request_template.md](.github/pull_request_template.md) verbatim and in order.** Never delete,
  rename, or replace template headings with a custom AI summary. For sections that truly do not apply, keep the heading
  and write `n/a — <reason>` (never bare `n/a`).
- **Sanity-check and flag odd numbers before posting.** Compare reported speeds against the GPU's memory bandwidth and
  check run-to-run variance. Report outliers, regressions, and decode numbers alongside prefill — never cherry-pick one
  peak run.
- **Never claim ABBA, `quant_quality.py`, `force_check.py gate`, 454-question, Golden-36 KLD, parity, or hardware tests passed without verifiable output** tied to exact baseline
  and candidate commit SHAs, hardware/OS, and exact commands (`"inconclusive"` from `force_check.py gate` is not a pass). Keep compilation separate from real-GPU execution, and
  keep the PR as Draft if any touched backend or target GPU was not run.
- **Enforce 100% cleanroom and clean git hygiene.** Zero `ggml`, `llama.cpp`, `MMQ`, copied codebooks, or `MITNC-1.0`
  code (verify with `python tools/check_no_ggml.py --sources` and `python tools/check_no_mmq.py <binary>`). Never edit
  unrelated engines, and never force-push or rewrite PR history after review begins.
