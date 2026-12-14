# Qwen4-35B-A3B on two CUDA GPUs in Windows

Tensor parallelism is opt-in. It can reduce peak VRAM on each card. In the
[comparison below](#measured-results), one stream generated slightly faster.
Layer split was faster for prompt processing and concurrent requests.

## Build the engine

Start with a working Qwen4-35B-A3B GGUF run config, its prepared expert pack,
native output head, PLE weights, tokenizer and draft files. The commands use
the Terminal and engine from the **same source checkout**. A wrapper that
starts an installed Terminal or selects `component:strata-q4-lite` can still
run the installed code after you build.

Use an x64 Developer PowerShell with CMake, Ninja, CUDA and the Python
environment for the [source installation](SOURCE_INSTALL.md). Run from the
checkout root. The test build used Visual Studio 2022 (MSVC 19.44), CUDA
13.3 and two RTX 3090s. Architecture `86` is for these cards.

```powershell
cmake -S engine -B build/qwen4-tp -G Ninja -DCMAKE_BUILD_TYPE=Release `
  -DSTRATA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 `
  -DSTRATA_GEOMETRY=q4_lite -DSTRATA_BUILD_SPLIT=OFF -DSTRATA_BUILD_TESTS=ON
if ($LASTEXITCODE) { throw "Configuration failed" }
cmake --build build/qwen4-tp --target strata
if ($LASTEXITCODE) { throw "Build failed" }
(Resolve-Path .\build\qwen4-tp\strata.exe).Path
```

Keep the matching CUDA runtime DLLs on the server process PATH. The test
harness used the `bin\x64` subdirectory of `CUDA_PATH` for CUDA 13.3.
The regular `strata` target includes this mode. The separate `strata-split`
program serves a different model family.

## Start from a profile

1. Stop any server using the two GPUs. Make a private copy of a working
   **run config JSON** alongside the original. Keep its data directory,
   working directory and paths to prepared files. Keep the original for
   rollback. Never publish a run config or a complete log.
2. Set `exe` in the copy to the absolute path printed above. Use forward slashes
   or escape each backslash in JSON. Keep `arch` set to `qwen4exp_q4_lite`
   so the Terminal recognizes the model with the new executable name.
3. Merge these fields into the copy. Preserve the other entries in `env`.

```json
{
  "backend": "cuda",
  "gpu": [0, 1],
  "env": { "STRATA_EP2": "1" }
}
```

The first GPU is rank 0 and hosts the drafter. If you set
`CUDA_VISIBLE_DEVICES`, it must match the two distinct GPU IDs in order.
The saved `layer_split` field can stay. Remove any explicit
`--layer-split`, `--split-skip-if-fits`, `--peer-device`,
`--pipeline-windows` or `--kv-grow` from the copied arguments. Replicas,
split serving, loop adapters and `.strata` model files are unsupported here.

In the same shell, enter the path to the copy without quotes. Choose an
unused local port. The first command with `--plan` checks the launch
arguments. Only the second starts the foreground server.

```powershell
$runConfig = (Resolve-Path -LiteralPath (Read-Host "Copied run config JSON")).Path
$serveArgs = @("serve", "--profile", $runConfig, "--host", "127.0.0.1", "--port", "9932", "--offline")
python .\terminal\strata.py @serveArgs --plan
if ($LASTEXITCODE) { throw "Check the profile before starting" }
python .\terminal\strata.py @serveArgs
```

For a temporary override you can set `$env:STRATA_EP2 = "1"` in a dedicated
PowerShell session instead of editing `env`. A profile value takes precedence,
including `"0"`. Avoid a system-wide override since other profiles may be
incompatible.

## Slots, drafts and memory

The measured **UD-Q5_K_S** profiles used `--kv int8`, `--expert-cache auto`,
`--vision` and `--conversation-cache-mib 16384`. Keep the profile's
`parallel` count and any explicit `--batch` count consistent.

| parallel | --max-context per slot | --batch-groups | --kv-resident | --prefill | --ple-io | --vram-reserve-mib |
| ---: | ---: | ---: | ---: | ---: | --- | ---: |
| 1 | 524288 | omitted | 0 | 2048 | ram | 1280 |
| 4 | 524288 | 2 | 196608 | 256 | direct | 128 |
| 8 | 262144 | 2 | 131072 | 512 | direct | 256 |

The 512K profiles used `--rope-scaling yarn --rope-scale 2 --yarn-orig-ctx 262144`.
Grouped profiles also used `--mmap-experts --no-prefill-borrow`.
A zero KV resident limit keeps all cells on the cards. A positive limit
below the context size streams older cells through host RAM. Budget host
memory as well as VRAM. The engine's `VRAM (serve-ready)` lines reported
26,400 MiB of host KV for four slots and 23,760 MiB for eight, in addition
to other allocations. These profiles are examples for a specific machine.

Use **one** drafter on rank 0. More than one slot requires a batch drafter,
up to eight slots.

- **MTP** uses the prepared `qwen4_mtp` sidecar and `qwen4_mtp_mode` set to
  `"on"`. Set `"qwen4_mtp_spec": 2` at the top level of the run config.
  Omit `mtp` or set it to `true`. Setting `"mtp": false` disables the draft layer.
  For GGUF, the Terminal replaces the draft flags in `args` with
  `--spec 2 --spec-min-p 0.5` using that setting. Without it, the default
  is `--spec 3`. Grouped runs used
  `drafting` set to `"mtp"`, `--batch-mtp`, `STRATA_PIPED_MTP=1`,
  `STRATA_BATCH_MTP=0` and `STRATA_FILE_RELEASE=1`. Leave
  `STRATA_SPEC_PROB` off.
- **DFlash2** needs its own Qwen4 pack and draft vocabulary. Set `drafting`
  to `"dflash2"` in a separate copy. Remove `--batch-mtp` and the two MTP
  environment overrides. The explicit configuration uses `--spec 6`,
  `--draft-model` with the compatible Qwen4 pack, `--draft-tap block-input`
  and `--mtp-draft-vocab` with the vocabulary file. Check for
  `--draft dflash2` without `--mtp` or an MTP fallback. A missing drafter
  or incompatible pack must be resolved before proceeding.

## Check the running engine

Both ranks work on each layer. Each holds part of the attention and
recurrent state, KV cache and output projection. Routed experts are
distributed between the cards. An all-reduce sums the partial results so
both GPUs can start the next operation with the same values.

The engine checks CUDA peer access in both directions and tests the
exchange. With no usable peer path it uses a buffer in mapped host memory
that both GPUs can access. This worked under Windows WDDM without changing
driver modes. The transport can affect speed.

- Look for `TP=2 + EP=2 active` and `transport=mapped-host` or
  `transport=p2p` in the engine log. A launch plan alone cannot confirm this.
  The Terminal checks the engine's `INFO` fields `tp_size=2` and
  `tp_transport`, the requested context, slots and groups at startup.
  With lazy loading, make a request first.
- Check the active drafter, `VRAM (serve-ready)` and expert coverage
  (`union=10240/10240` in these runs). Watch both cards with
  `nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv -l 1`
  in another shell. Watch available system RAM too. Stop the monitor with
  Ctrl+C.
- If startup fails, check the executable path, GPU order, draft files and
  available memory. To revert, stop the foreground server with Ctrl+C,
  close the temporary shell and restart the original layer profile without
  the override. To compare on the same binary set `"STRATA_EP2": "0"`
  in the copy and keep the original `layer_split` value.

## Measured results

Windows WDDM, two GeForce RTX 3090 24 GiB cards, mapped host transport,
MTP, same Release executable for both modes. The layer split began the
second card at layer 23 for one slot and 22 for four or eight. Values are
**layer / tensor**. The source is the `SMT5d` run series for `5d66d17bf`
(`SMT5d-report.log`, executable SHA-256 prefix `8b7a1e9e0cf9`).

| Slots | Prompt tokens each | Prompt tok/s | Decode tok/s | End-to-end output tok/s | GPU 0 peak MiB | GPU 1 peak MiB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 2048 | 2588.15 / 1885.30 | 195.89 / 198.31 | 121.23 / 106.09 | 17988 / 17482 | 17558 / 16810 |
| 4 | 256 | 1040.41 / 713.72 | 302.55 / 248.64 | 244.02 / 217.90 | 21870 / 21144 | 22312 / 21678 |
| 8 | 256 | 1193.47 / 749.07 | 334.41 / 244.16 | 294.40 / 227.24 | 22640 / 22350 | 23242 / 22586 |

One cold batch per mode and profile, one request per slot, 256 output
tokens each. Sampling used temperature 1, top-p 0.95, top-k 20 and seed
123. Outputs differed. Prompt speed is the mean per-request read rate.
Decode counts all output tokens after each first token over the span from
the earliest first token to the latest last token. End-to-end includes
prompt processing and counts all output tokens across the batch. The
harness drove the engine through Python. GPU peaks are whole-card samples
every 200 ms across the run, including the single-slot repeat.

The single-slot repeat reused 2,044 prompt tokens and decoded at
197.88 / 195.39 tok/s. The small cold single-stream gain needs repeated
measurements. These short tests confirm the configured limits at startup.
They do not establish full-context speed, long-context quality, image
handling, DFlash2 performance or a guaranteed memory saving.
