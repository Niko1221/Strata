# Strata guides

**New here? Start with [Install Strata](INSTALL.md).** Download the one installer for your system (Windows, Linux or Mac), or install the Terminal with one line. Both use released engine packages. This documentation is for version 0.2.35.

## Use Strata

| I want to… | Guide |
| --- | --- |
| Install or update | [Desktop app and Terminal](INSTALL.md) |
| Choose a model and check memory | [Models and quantizations](MODELS.md) |
| See which model runs on which hardware | [Model and hardware table](CAPABILITIES.md) |
| Start from the command line | [Terminal launch](TERMINAL_LAUNCH.md) |
| Browse and download Hugging Face models or harness adapters | [The Rust command line](RUST_CLI.md) |
| Connect a coding tool | [Tool connections](TERMINAL_LAUNCH.md#connect-your-apps-strata-connect) |
| Fix an install or startup problem | [Troubleshooting](TROUBLESHOOTING.md) |
| Check privacy, downloads and network access | [Safety and privacy](SAFETY.md) |

## Hardware

Use the guide for your GPU and operating system. Model and feature support can differ between backends.

| Hardware | Guide |
| --- | --- |
| NVIDIA RTX 20 / 30 / 40 / 50 | [Install](INSTALL.md#what-you-need) |
| AMD Radeon (RX and AI PRO R9700) | [AMD / HIP](AMD_HIP.md) |
| AMD Ryzen AI Max / Strix Halo | [Strix Halo](STRIX_HALO.md), [on Windows](STRIX_HALO_WINDOWS.md) |
| Intel Arc on Linux | [Intel Arc](INTEL_ARC.md) |
| Apple Silicon | [Mac / Metal](MAC.md) |
| More than one GPU | [Multiple GPUs](MULTI_GPU.md) |
| Two cards: one reads the prompt, one makes the answer (opt-in) | [Split serving](SPLIT_SERVE.md) |
| Older GPUs | [Experimental hardware](OLDER_GPUS.md) |

## Developers and contributors

- [Build or run from a source checkout](SOURCE_INSTALL.md)
- [The Rust command line and its migration from Python](RUST_CLI.md)
- [Docker](DOCKER.md)
- [Contribution rules](../.github/CONTRIBUTING.md)
- [Community benchmarks](COMMUNITY_BENCHMARKS.md) and the [standard benchmark protocol](BENCHMARK_PROTOCOL.md)
- [How the engine works](HOW_IT_WORKS.md), [technical reference](DETAILS.md) and [Terminal reference](TERMINAL.md)
- [KVA: approximate prompt processing for the late layers (experimental, opt-in)](KVA.md)
- [App development](../app/host/README.md) and [packaging](../tools/packaging/README.md)

## AI tools and media

- [Install for a user](AI_SETUP.md)
- [Verified facts, model availability and API reference](AI_REFERENCE.md)
- [Articles and videos](MEDIA_KIT.md)
- [Repository instructions for agents](../AGENTS.md)

## Which instructions apply?

`strata launch` belongs to the installed Terminal. `START-HERE.bat`, `SETUP.bat`, `UPDATE.bat` and `setup.sh`
belong to a **source checkout**. Raw engine commands are a third interface. Their flags are not interchangeable:
Terminal launch uses `--gpu` and `--vision on|off`; source setup uses `--gpus` and `--vision yes|no`.

Release notes, design proposals and benchmark reports describe their named versions and machines. They remain
available as historical evidence; use the guides above for a new installation. A published result on one GPU
does not establish support or speed on every GPU.


## All guides and notes

This is the index for the whole folder.  Add a new page here with a one-line description when you add it; keep the guides
above short and put measurements and design history in the pages below or in the archive.

### Start, install and connect

[INSTALL.md](INSTALL.md), [SOURCE_INSTALL.md](SOURCE_INSTALL.md), [TERMINAL_QUICKSTART.md](TERMINAL_QUICKSTART.md),
[TERMINAL_LAUNCH.md](TERMINAL_LAUNCH.md), [TERMINAL.md](TERMINAL.md), [TROUBLESHOOTING.md](TROUBLESHOOTING.md),
[SAFETY.md](SAFETY.md), [CLOSING.md](CLOSING.md), [DOCKER.md](DOCKER.md), [LLAMA_SWAP.md](LLAMA_SWAP.md),
[MCP_SERVER.md](MCP_SERVER.md), [IMAGES.md](IMAGES.md), [MCP_IMAGES.md](MCP_IMAGES.md).

### Models and their features

[MODELS.md](MODELS.md), [CAPABILITIES.md](CAPABILITIES.md), [QUANTS.md](QUANTS.md), [GYRO.md](GYRO.md),
[QWEN36.md](QWEN36.md), [QWEN4_35B.md](QWEN4_35B.md), [UNSLOTH_Q4.md](UNSLOTH_Q4.md), [UNSLOTH_Q6.md](UNSLOTH_Q6.md),
[INKLING_TURBO.md](INKLING_TURBO.md), [INKLING_KV.md](INKLING_KV.md), [INKLING_SM120.md](INKLING_SM120.md),
[LOOPED_ADAPTER.md](LOOPED_ADAPTER.md), [ORCA.md](ORCA.md), [ORCA_Q4_K_S.md](ORCA_Q4_K_S.md), [DEEPSEEK41.md](DEEPSEEK41.md),
[DEEPSEEK_MAC.md](DEEPSEEK_MAC.md), [LOGIT_BIAS.md](LOGIT_BIAS.md).

### Hardware

[AMD_HIP.md](AMD_HIP.md), [AMD_HIP_PERFORMANCE.md](AMD_HIP_PERFORMANCE.md), [INTEL.md](INTEL.md),
[INTEL_ARC.md](INTEL_ARC.md), [INTEL_INT8_EXPERTS.md](INTEL_INT8_EXPERTS.md), [MAC.md](MAC.md),
[MULTI_GPU.md](MULTI_GPU.md), [SECOND_GPU.md](SECOND_GPU.md), [SPLIT_ENGINE.md](SPLIT_ENGINE.md),
[SPLIT_SERVE.md](SPLIT_SERVE.md), [STRIX_HALO.md](STRIX_HALO.md), [STRIX_HALO_WINDOWS.md](STRIX_HALO_WINDOWS.md),
[RADEON_780M.md](RADEON_780M.md), [DGX_SPARK_LINUX.md](DGX_SPARK_LINUX.md), [NVIDIA_V100.md](NVIDIA_V100.md),
[OLDER_GPUS.md](OLDER_GPUS.md), [A770_SPEED_SPEC.md](A770_SPEED_SPEC.md).

### Engine and server reference

[HOW_IT_WORKS.md](HOW_IT_WORKS.md), [DETAILS.md](DETAILS.md), [SETTINGS.md](SETTINGS.md),
[MESSAGE_BOUNDARY_CACHE.md](MESSAGE_BOUNDARY_CACHE.md), [DETERMINISTIC.md](DETERMINISTIC.md),
[BATCHING.md](BATCHING.md), [BATCHED_DMA.md](BATCHED_DMA.md), [KV_PREFETCH.md](KV_PREFETCH.md), [KVA.md](KVA.md),
[DISJOINT_EXPERT_CACHE.md](DISJOINT_EXPERT_CACHE.md), [EXCHANGE_ROTATION.md](EXCHANGE_ROTATION.md),
[EXPERTDEC.md](EXPERTDEC.md), [GDN_CONTRACT.md](GDN_CONTRACT.md), [MMVQ_IL_TABLE.md](MMVQ_IL_TABLE.md),
[NVFP4.md](NVFP4.md), [PREFILL_HEAD_ALIAS.md](PREFILL_HEAD_ALIAS.md), [PROMPT_CACHE_TAIL.md](PROMPT_CACHE_TAIL.md),
[QSAROWS.md](QSAROWS.md), [VRAM_ELASTIC.md](VRAM_ELASTIC.md), [RESEARCH_RUNS.md](RESEARCH_RUNS.md),
[MANAGEMENT_PROTOCOL.md](MANAGEMENT_PROTOCOL.md), [DEVELOPER_INTEGRATION_HANDOFF.md](DEVELOPER_INTEGRATION_HANDOFF.md).

### Terminal, CLI and automation

[TERMINAL.md](TERMINAL.md), [TERMINAL_LAUNCH.md](TERMINAL_LAUNCH.md), [TERMINAL_QUICKSTART.md](TERMINAL_QUICKSTART.md),
[RUST_CLI.md](RUST_CLI.md), [TERMINAL_IMPLEMENTATION_STATUS.md](TERMINAL_IMPLEMENTATION_STATUS.md),
[TERMINAL_QUALIFICATION.md](TERMINAL_QUALIFICATION.md), [TERMINAL_TELEMETRY_FIELDS.md](TERMINAL_TELEMETRY_FIELDS.md),
[AI_SETUP.md](AI_SETUP.md), [AI_REFERENCE.md](AI_REFERENCE.md), [MCP_SERVER.md](MCP_SERVER.md).

### Benchmarks, tests and release work

[BENCHMARK_PROTOCOL.md](BENCHMARK_PROTOCOL.md), [COMMUNITY_BENCHMARKS.md](COMMUNITY_BENCHMARKS.md),
[RELEASE_GRID.md](RELEASE_GRID.md), [TEST_REQUESTS.md](TEST_REQUESTS.md), [TERMINAL_QUALIFICATION.md](TERMINAL_QUALIFICATION.md),
[benchmarks/](benchmarks/), [bench-results/](bench-results/), [monitoring/](monitoring/), [work/](work/).

### Media

[MEDIA_KIT.md](MEDIA_KIT.md), [terminal-previews/](terminal-previews/), [paper/](paper/), [lang/](lang/), [media/](media/).

### History and archived material

Release notes, dated measurements and finished campaigns keep the versions and links they had when they were written:
[release-notes-0.2.0.md](release-notes-0.2.0.md), [release-notes-0.2.1.md](release-notes-0.2.1.md),
[release-notes-0.2.2.md](release-notes-0.2.2.md), [release-notes-0.2.3.md](release-notes-0.2.3.md),
[release-notes-0.2.3.1.md](release-notes-0.2.3.1.md), [release-notes-0.2.4.md](release-notes-0.2.4.md),
[release-notes-0.2.4.1.md](release-notes-0.2.4.1.md), [release-notes-0.2.4.2.md](release-notes-0.2.4.2.md),
[release-notes-0.2.7.md](release-notes-0.2.7.md), [history/](history/), [hy4-flash/](hy4-flash/).

## Writing a guide page

- Installation steps live in [INSTALL.md](INSTALL.md), source steps in [SOURCE_INSTALL.md](SOURCE_INSTALL.md). The public READMEs stay short.
- Check command examples against the parser and filenames against the release assets.
- A guide describes the current release. Version history, fixed bugs and superseded settings go in a closing
  **History / older measurements** section, in `docs/bench-results`, or in the release notes. Do not mix them into instructions.

Every guide page has this shape:

| Part | Content |
| --- | --- |
| Title | `# Name of the task or topic` |
| Purpose | One to three lines: what the page is for and who it is for |
| Quick start or Steps | The shortest working path, commands in code blocks |
| Details | `##` sections; option and flag lists as tables; short paragraphs |
| History / older measurements | Optional, last. Dated numbers only |

Label every measurement the same way, directly above the number or table:

> **Measured on:** hardware (GPU, CPU, RAM), model or set, Strata version, workload.
