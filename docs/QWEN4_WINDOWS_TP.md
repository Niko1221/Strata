# Qwen4-35B-A3B on two CUDA GPUs in Windows

Layer Split is the default. Add `--tensor-parallel` or `--tp` to try tensor parallelism
(TP) on two CUDA cards. Use the [measurements](#measured-results) for
your draft mode and number of requests. The best choice depends on both.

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
3. Merge these fields into the copy. Keep the other profile settings.

```json
{
  "backend": "cuda",
  "gpu": [0, 1]
}
```

The first GPU is rank 0 and hosts the solo TP drafter. If you set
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
$serveArgs = @("serve", "--profile", $runConfig, "--host", "127.0.0.1", "--port", "9932", "--offline", "--tensor-parallel")
python .\terminal\strata.py @serveArgs --plan
if ($LASTEXITCODE) { throw "Check the profile before starting" }
python .\terminal\strata.py @serveArgs
```

The same flag works with `strata.exe`, `server.py --engine strata` and
`strata serve`. Both `--tensor-parallel` and `--tp` take no value. Either
overrides `STRATA_EP2=0`. Without a flag, `STRATA_EP2=1` still enables TP
for compatibility. The profile's `env` value takes precedence over the shell.
With neither selector active, the two cards use Layer Split.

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

Choose at most one drafter. For more than one slot, enable the
corresponding batch mode if you want drafts.

- **Undrafted** uses `--spec 2 --suffix-draft 0` without `--mtp`,
  `--batch-mtp` or `--draft`. This native pack rejects `--spec 0`.
  The harness removes the MTP options after the Terminal builds the command.
  Check for `drafting=off`, `mtp_max=0` and zero proposals.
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
  omit both TP flags and keep the original `layer_split` value. If the
  shell or profile enables the compatibility alias, set `"STRATA_EP2": "0"`
  in the copied profile's `env`.


## How work is split

[tp_partition](../engine/include/strata/core/tp_partition.hpp) defines
the slices on each rank. [tp_transport](../engine/include/strata/core/tp_transport.hpp)
separates the transfer policy from the math.
[split_kv_ops](../engine/include/strata/core/split_kv_ops.hpp) handles
operations on the two parts of the cache.

- [Split prefill](../engine/src/prefill/split_prompt_attention.hpp) (P1 and P2)
  can return partial weighted sums to cut host traffic. It delays waiting
  for copies until the buffers are needed again. The order of additions can change.
- [Decode](../engine/src/core/ep2_decode.cpp) uses side streams
  (`STRATA_EP2_SIDE_MIXER`) to overlap independent work. Ownership of the
  sparse attention (QSA) index alternates between ranks. The ranks share
  rotary position (RoPE) data. Eligible sampling paths select the top 64
  candidates inside the graph. Direct PLE reads can run in the background.
  Grouped requests can commit accepted state asynchronously.
- With `STRATA_EP2_EXPERT_TP=auto`, eligible grouped runs split the
  512-wide routed experts into two 256-wide parts when both budgets allow.
  Otherwise the cards divide whole experts. Look for `expert width` in the log.
- [Generation](../engine/src/program/generate.cpp) can put MTP on rank 1
  when it has more room in a grouped run. `STRATA_EP2_MTP_RANK=auto`
  lets the engine choose. Deferred MTP work can overlap the next group.
  Check the slot drafter device at startup.
- FP32 is the default for all-reduce. `STRATA_EP2_AR_BF16=1` opts into
  lower precision. Compare the output distribution as well as speed.

### How TP packs a window

T counts rows in a verifier replay. A row can hold the current token
or a draft proposal. The scheduler can combine slots across groups.
At four and eight active slots, undrafted requests use four and eight
rows. They commit recurrent state, KV and PLE in the same replay.
MTP uses eight and sixteen rows. DFlash2 uses eight rows at four slots.
At eight slots it shares one extra proposal row for a total of nine.
As requests finish, more rows become available for drafts.
Setting `STRATA_BATCH_DF2_DEFER=0` disables deferral and the extra row.

Only the TP verifier extends to 16 rows. Layer Split keeps its compiled
eight-row limit. The [layout key](../engine/include/strata/core/ep2_policy.hpp)
(`Ep2LayoutKey`) keeps slot order and the identity flag separate so
different layouts cannot collide. Four warps scan up to 128 routes.
All-reduce uses stripes of two, four or eight blocks. Rank 1 can fuse
MTP drafting across eight slots. `PleTable::prefetch_rows` starts reading
the anchor token's PLE rows before the packed window needs them.

With every expert present (`missing == 0`), TP skips placement updates
by default. `STRATA_EP2_ADAPT=1` can force them for whole experts.
Width splitting keeps them off.

### How TP reads a long prompt

When older KV cells move to RAM, each rank stages its own pages with
`kv_stage_from_host`. This lets attention keep working on up to 256
queries at once across all five cache formats. Resident prefill reuses
the shared pooled index for eligible peer layers. It waits for remote
appends when attention needs them. Where the selection fits below
65,536 cells, it can send indices as `uint16`. On this Windows pair
of sm_86 cards, eligible single-request runs with full expert coverage
use a 96-slot expert ring.

## Reproduce the comparison

Use the three original MTP profiles with absolute paths. Run from the
checkout root. Set the paths to your own trusted files. Both modes use
the same executable. The harness changes the arguments in memory.
Omit `--run` to check just the workload.

```powershell
$exe = (Resolve-Path .local_build\qwen4-tp\strata.exe).Path
$profiles = 'C:\models\strata\runtime\profiles'
$pack = Read-Host 'Full path of qwen4-35b-a3b-dflash2.q4_0-selq4.pack'
foreach ($size in '512k','4x512k','8x256k') {
  $profile = Join-Path $profiles "qwen4-35b-a3b-q5-k-s-mtp-$size.json"
  foreach ($draft in 'none','mtp','dflash2') {
    $extra = @()
    if ($draft -eq 'dflash2') { $extra = @('--pack', $pack) }
    python terminal/tools/qwen4_pair.py --profile $profile --exe $exe `
      --draft $draft @extra --sampling profile --rounds 3 `
      --prompt-tokens 2048 --tokens 256 --run
    if ($LASTEXITCODE) { throw "Check $size $draft" }
  }
}
```

The harness clears `STRATA_EP2` for both runs and passes `--tensor-parallel`
only to the tensor run.

For greedy solo runs use `--sampling greedy --rounds 1` with the 512k
profile. For the long prompt set `--kv-resident 8192` in a private copy
of that profile and use `--prompt-tokens 32768`. The option sets the
single-stream length. The concurrent phase uses 256 input tokens per slot.

## Measured results

Windows 11 build 26300, two GeForce RTX 3090 cards (24 GiB each),
driver 616.56, CUDA 13.3, mapped host transport. Qwen4-35B-A3B
UD-Q5_K_S, prepared 40-layer trunk, all 10,240 experts resident.
Engine revision `d169df352c507ebd63340eeefc029f13ff361bd6`.
Stage 7B benchmark executable SHA-256 `1b0b2e39aa39a0c8a9717dc0b66caf3b569de0b491fa7909ec5fbbbe66b8c217`.
The Stage 8 build with the CLI selector has SHA-256
`159292b984e8ca4cab2a7dd441531abb5c38b1e1bf0339ece778a2138529aa90`.
The tables below retain the Stage 7B measurements.
Layer Split starts GPU 1 at layer 23 for solo and 22 for grouped runs.

The tables give **Layer Split / TP** in tokens per second. Each sampled
cell gives the median [minimum to maximum] of three rounds. Temperature
1, top-p 0.95, top-k 20, seed 123. Each request generated 256 tokens.
Each solo round read a fresh 2,048-token prompt and then repeated it.
The repeat read only four new tokens, so its prompt rate is sensitive
to timing noise. Four and eight slots used distinct concurrent prompts.
These short runs measure the stated workload at the configured capacity.
They do not fill every slot to its context limit.

PP divides newly read tokens by summed engine read time. TG counts all
tokens after each stream's first over the span from earliest first to
latest last. E2E counts all output tokens over wall time including input.
Draft counts sum accepted and offered tokens across the displayed rounds.
The nine sampled pairs and greedy references used no diagnostic stamps
or logit dumps. One slot means 512K, four means 512K per slot and eight
means 256K per slot. Each concurrent prompt had 256 tokens. The local
Stage 7B evidence is under `.local_bench/stage7b/`. Each `matched`
folder holds the pair report and both engine logs.

TP generated tokens faster in eight of nine sampled configurations.
The exception was eight undrafted slots. Layer Split can pipeline two
groups across its two stages. TP trailed by 8.3%. For a cold
solo request, Layer Split finished sooner in all three draft modes.
TP had lower peaks on both cards in all nine pairs. The smallest
difference was 24 MiB, so other desktop activity could change that result.

### Sampled throughput

| Run | PP | TG | E2E | Accepted/offered |
| --- | --- | --- | --- | --- |
| 1x none cold | 3608.8 [2983.7-3623.5] / 2644.3 [2625.0-2685.2] | 151.4 [151.3-151.4] / 162.8 [162.3-162.9] | 113.3 [107.5-113.4] / 107.9 [107.9-108.2] | - |
| 1x none repeat | 171.7 [170.9-173.2] / 119.4 [119.0-119.8] | 151.3 [151.2-151.4] / 162.6 [162.6-162.9] | 149.2 [149.1-149.3] / 157.3 [156.9-157.5] | - |
| 1x MTP cold | 3254.9 [2677.5-3272.1] / 2608.3 [2597.0-2669.1] | 196.0 [189.6-199.2] / 200.5 [196.2-209.4] | 129.0 [122.7-133.6] / 123.0 [121.1-125.8] | 313/365 / 298/357 |
| 1x MTP repeat | 216.2 [216.2-217.4] / 119.0 [117.0-119.0] | 197.5 [189.8-199.1] / 205.3 [195.0-209.4] | 194.0 [186.6-195.5] / 196.0 [186.8-199.9] | 313/364 / 299/357 |
| 1x DFlash2 cold | 3509.9 [3015.8-3532.3] / 2330.7 [2321.5-2390.3] | 200.7 [191.8-208.9] / 213.5 [206.9-228.5] | 133.3 [133.2-137.3] / 120.8 [118.9-125.2] | 413/725 / 410/685 |
| 1x DFlash2 repeat | 199.0 [195.1-200.0] / 26.7 [26.7-26.7] | 202.8 [191.5-217.7] / 215.7 [215.4-228.8] | 198.7 [187.9-212.8] / 185.7 [185.5-195.4] | 420/739 / 411/679 |
| 4x none | 1371.6 [1316.9-1372.8] / 1419.1 [1378.6-1431.2] | 306.8 [293.1-311.3] / 319.9 [313.0-320.7] | 291.1 [276.4-295.3] / 303.1 [295.2-303.6] | - |
| 4x MTP | 1342.6 [1250.2-1347.9] / 1295.4 [1260.6-1299.7] | 321.5 [318.9-327.5] / 325.1 [317.7-326.4] | 301.5 [299.0-308.7] / 305.4 [297.6-306.9] | 1290/1759 / 1281/1776 |
| 4x DFlash2 | 1379.7 [1325.1-1383.4] / 974.9 [953.5-977.6] | 220.1 [217.1-220.4] / 254.1 [251.2-256.7] | 212.0 [208.0-212.5] / 237.2 [235.7-240.5] | 1189/1685 / 1221/1704 |
| 8x none | 1380.3 [1355.5-1384.3] / 1442.5 [1417.7-1445.3] | 389.1 [388.4-389.3] / 356.7 [350.6-357.4] | 377.0 [374.2-377.0] / 346.6 [339.9-347.3] | - |
| 8x MTP | 1349.5 [1327.4-1355.8] / 1349.9 [1332.7-1351.3] | 347.0 [346.7-354.8] / 352.1 [352.0-355.3] | 336.7 [335.3-344.2] / 341.5 [340.6-344.5] | 2521/3587 / 2525/3592 |
| 8x DFlash2 | 1394.1 [1367.6-1397.2] / 982.4 [971.2-984.9] | 273.8 [268.7-275.3] / 283.4 [276.8-285.8] | 268.0 [262.1-269.4] / 273.8 [267.0-276.1] | 106/143 / 726/1051 |

Changes compare TP with Layer Split on the frozen build. The last two columns compare TP generation with the Stage 4 medians on the same workload (build `53bb2a4f`).

| Run | PP | TG | E2E | Stage 4 to final TG | TG change |
| --- | --- | --- | --- | --- | --- |
| 1x none cold | -26.7% | +7.6% | -4.8% | 152.4 to 162.8 | +6.8% |
| 1x none repeat | -30.4% | +7.5% | +5.4% | 152.4 to 162.6 | +6.7% |
| 1x MTP cold | -19.9% | +2.3% | -4.7% | 197.7 to 200.5 | +1.4% |
| 1x MTP repeat | -44.9% | +3.9% | +1.0% | 196.5 to 205.3 | +4.5% |
| 1x DFlash2 cold | -33.6% | +6.4% | -9.4% | 217.1 to 213.5 | -1.7% |
| 1x DFlash2 repeat | -86.6% | +6.4% | -6.5% | 211.0 to 215.7 | +2.2% |
| 4x none | +3.5% | +4.3% | +4.1% | 230.4 to 319.9 | +38.9% |
| 4x MTP | -3.5% | +1.1% | +1.3% | 324.5 to 325.1 | +0.2% |
| 4x DFlash2 | -29.3% | +15.5% | +11.9% | 197.5 to 254.1 | +28.7% |
| 8x none | +4.5% | -8.3% | -8.1% | 306.1 to 356.7 | +16.5% |
| 8x MTP | +0.0% | +1.5% | +1.4% | 310.8 to 352.1 | +13.3% |
| 8x DFlash2 | -29.5% | +3.5% | +2.1% | 239.7 to 283.4 | +18.2% |

### Peak memory and replay

Both grouped MTP runs on TP used rank 1. Each pair of MiB values lists GPU 0, then GPU 1. Delta is TP minus Layer Split. Whole-card samples every 100 ms include startup and solo probes. Width and maximum captured T come from the TP log. Groups and logged CUDA or nonfinite errors follow Layer Split / TP order.

| Run | Layer MiB | TP MiB | Delta MiB | Groups | Width | Max T | Errors |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1x none | 17958, 16210 | 16194, 16186 | -1764, -24 | 1 / 1 | 512 | 3 | 0 / 0 |
| 1x MTP | 17976, 17720 | 17214, 16694 | -762, -1026 | 1 / 1 | 512 | 4 | 0 / 0 |
| 1x DFlash2 | 18020, 16872 | 16614, 16382 | -1406, -490 | 1 / 1 | 512 | 6 | 0 / 0 |
| 4x none | 21800, 21278 | 21054, 19710 | -746, -1568 | 2 / 2 | 256 | 4 | 0 / 0 |
| 4x MTP | 21894, 22510 | 21096, 21572 | -798, -938 | 2 / 2 | 256 | 8 | 0 / 0 |
| 4x DFlash2 | 22138, 22330 | 21846, 19800 | -292, -2530 | 1 / 2 | 256 | 8 | 0 / 0 |
| 8x none | 22510, 21940 | 22238, 20672 | -272, -1268 | 2 / 2 | 256 | 8 | 0 / 0 |
| 8x MTP | 22720, 23494 | 22310, 22766 | -410, -728 | 2 / 2 | 256 | 16 | 0 / 0 |
| 8x DFlash2 | 22774, 23036 | 21702, 22228 | -1072, -808 | 1 / 2 | 512 | 9 | 0 / 0 |

### Greedy solo

One round per mode. The three digest flags compare cold with repeat on Layer Split, cold with repeat on TP, then both outputs across modes. Peaks cover both requests.

| Run | PP | TG | E2E | Accepted/offered | Peak MiB | Exact L / TP / across |
| --- | --- | --- | --- | --- | --- | --- |
| 1x none cold | 2837.7 / 2702.2 | 152.9 / 165.8 | 106.4 / 109.4 | - | 17958, 16210 / 16194, 16186 | yes / yes / no |
| 1x none repeat | 168.1 / 116.6 | 153.0 / 166.0 | 150.8 / 160.4 | - | 17958, 16210 / 16194, 16186 | yes / yes / no |
| 1x MTP cold | 2684.1 / 2668.8 | 205.3 / 213.8 | 126.4 / 127.9 | 113/123 / 109/125 | 17976, 17720 / 17214, 16694 | yes / yes / no |
| 1x MTP repeat | 216.2 / 116.3 | 207.6 / 217.4 | 203.7 / 206.9 | 113/121 / 110/127 | 17976, 17720 / 17214, 16694 | yes / yes / no |
| 1x DFlash2 cold | 2945.5 / 2397.0 | 203.7 / 241.5 | 130.1 / 129.9 | 138/224 / 154/223 | 18024, 16876 / 16622, 16388 | yes / yes / no |
| 1x DFlash2 repeat | 198.0 / 26.7 | 211.4 / 251.0 | 206.9 / 211.2 | 140/216 / 154/223 | 18024, 16876 / 16622, 16388 | yes / yes / no |

### Streamed 32K MTP

One sampled round with 32,768 input tokens, 8,192 resident cells and 256 output tokens. The repeat reused 32,764 tokens.

| Run | PP | TG | E2E | Accepted/offered | Peak MiB |
| --- | --- | --- | --- | --- | --- |
| 1x MTP cold | 5971.9 / 2803.4 | 167.2 / 175.6 | 36.4 / 19.4 | 90/112 / 94/121 | 15914, 15098 / 14330, 13866 |
| 1x MTP repeat | 173.9 / 135.6 | 168.2 / 177.8 | 164.4 / 172.2 | 90/115 / 94/122 | 15914, 15098 / 14330, 13866 |

The four first-logit dumps each contained 248,320 finite values.
All four continuations outlined a concurrent benchmark and tests.
There were no logged CUDA or nonfinite errors. This tests generation
through refills. It does not establish long-range retrieval accuracy.

### Prefill scaling

PP columns give Layer Split / TP in tokens per second. One MTP request per length and mode generated 16 tokens with the recipe sampler. Each read the full prompt. Extra seconds subtract resident prompt time from streamed prompt time. The first two prompts fit inside the 8,192-cell window. Small differences can include startup and timing noise.

| Input | Streamed PP | Resident PP | Layer extra s | TP extra s |
| --- | --- | --- | --- | --- |
| 2K | 2791.3 / 2472.2 | 2797.8 / 2531.5 | +0.002 | +0.019 |
| 8K | 5202.6 / 2579.8 | 5208.5 / 2699.2 | +0.002 | +0.140 |
| 16K | 5722.9 / 2672.4 | 5790.0 / 2731.8 | +0.033 | +0.133 |
| 32K | 5944.4 / 2683.6 | 6057.4 / 2723.0 | +0.103 | +0.177 |

The earlier Stage 6 baseline took 30.609 s streamed and 12.865 s
resident for 32K. TP streamed PP rose from 1,070.5 to 2,683.6 tok/s.
The extra prompt time fell from 17.744 s to 0.177 s. Those earlier
runs generated 64 tokens, so this comparison covers prompt time only.
Dense prefill still runs on the primary GPU. Layer Split read the
streamed 32K prompt 2.22 times as fast in this sweep.

### Crossing the cache boundary

TP used MTP, 10,240 input tokens, 4,096 resident cells and 64 sampled output tokens. The last two columns count finite first logits and logged errors.

| KV | PP | Peak MiB | Finite | Errors |
| --- | --- | --- | --- | --- |
| fp16 | 2369.0 | 14360, 13864 | 248,320 | 0 |
| int8 | 2666.7 | 14300, 13836 | 248,320 | 0 |
| q4_0 | 2552.7 | 14278, 13828 | 248,320 | 0 |
| k8v4 | 2514.1 | 14298, 13832 | 248,320 | 0 |
| fp8 | 2311.9 | 14300, 13836 | 248,320 | 0 |

All five continuations recognized the benchmark request and discussed
how to implement it. These short samples check that generation continued
across the boundary. Only the first logits were checked for finiteness.

### Vision and state checks

The CPU encoder used 16 threads and `mmproj-BF16.gguf`. It turned a
448 by 448 image into 196 image tokens. Both native embedding runs
had 248,320 finite first logits and zero logged errors. This test
did not use the HTTP API.

| Mode | Answer | GPU 0, 1 MiB |
| --- | --- | --- |
| Layer Split | The image shows a large **red circle** on a white background. | 17964, 17716 |
| TP | The image features a large **red circle** centered on a white background. | 17188, 16678 |

The Stage 7B audit checked the Stage 7A captures against the frozen
binary hash. Layer Split's cold and repeat first logits each differed
from Stage 1 in **0 of 993,280 bytes**. All four files had SHA-256
`1671af2107673a08b964e885633aefd4e9595094972d995ade90f82c5c217ac5`.

The ordered rank-1 MTP tests used fixed card costs and snapshot
verification. Each ran five waves of four 2,051-token requests.
With the ring and with `--mtp-window 0`, all 12 restored requests
per test reused 2,047 tokens and matched their earlier 64-token
outputs. The separate synchronous controls used a different binary.

### Experiments kept out of the defaults

The early estimate of an 18 to 20 percent slowdown with
`STRATA_EP2_HC_SPLIT=1` came from different builds and output lengths
(167.6 tok/s over 128 tokens with a diagnostic guard versus 204.6 over
256 tokens). The frozen build's three-round solo MTP comparison
measured a 19.7% drop in cold TG (200.5 to 160.9 tok/s) and a 21.5%
drop on repeat (205.3 to 161.2). The split remains opt-in and requires
a verifier capacity of eight rows or fewer.

Earlier nine-prompt checks compared the distribution from FP32
all-reduce with lower precision on the wire. The maximum KL divergence
was 0.598 nats with FP16 and 0.626 with BF16. Both exceeded the 0.005
limit. The FP16 trial was dropped. BF16 remains opt-in. These are
historical comparisons recalculated from the Stage 5 and Stage 2 dumps.

The local evidence includes `audit.log` for the earlier captures,
`sweep` and `boundary` for the cache runs, `large_text.json` for the
long outputs, `vision_layer.json` and `vision_tensor.json` for vision,
and `hc` for the split test.

## Repository validation on Windows

The Stage 7B policy executable passed. The server TP and pair harness
unit tests passed (18 total). The settings register passed all 17
tests, docs passed all seven checks and the app gate passed all seven.
`git diff --check` passed. The gate needed the installed user site on
`PYTHONPATH` so its isolated process could import pytest. The local
logs are named `check_*.log`.

The full `python tools/check` run from Stage 4 remains unresolved.
Stage 7B ran the targeted checks above. The earlier CPU build hit
MSVC C3312 in `nv8211_rule_test.cpp`. Server and Terminal failures
remained after dependency fixes. Two Arc A750 snapshots still differed.
The tools suite stopped without a summary. npm could not fetch the host
dependencies. The optional fixture needs separate lab files. A clean
upstream comparison has yet to establish which failures predate this
branch. Native HIP, Metal and SYCL toolchains were unavailable on this
Windows CUDA host.
