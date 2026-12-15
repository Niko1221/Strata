# Qwen4-35B-A3B on two CUDA GPUs in Windows

Layer Split is the default. Set `STRATA_EP2=1` to try tensor parallelism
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
3. Merge these fields into the copy. Preserve the other entries in `env`.

```json
{
  "backend": "cuda",
  "gpu": [0, 1],
  "env": { "STRATA_EP2": "1" }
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
  close the temporary shell and restart the original layer profile without
  the override. To compare on the same binary set `"STRATA_EP2": "0"`
  in the copy and keep the original `layer_split` value.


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

For greedy solo runs use `--sampling greedy --rounds 1` with the 512k
profile. For the long prompt set `--kv-resident 8192` in a private copy
of that profile and use `--prompt-tokens 32768`. The option sets the
single-stream length. The concurrent phase uses 256 input tokens per slot.

## Measured results

Windows 11 build 26300, two GeForce RTX 3090 cards (24 GiB each),
driver 616.56, CUDA 13.3, mapped host transport. Qwen4-35B-A3B
UD-Q5_K_S, prepared 40-layer trunk, all 10,240 experts resident.
Engine revision `d060113c910e08f8cad50ae0a96e4aeca0f827e4`.
Executable SHA-256 `53bb2a4f9bd47342d20e694b2ed7bc3b13f9aa1540e40b53ef4f2570922d9e15`.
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
Throughput runs used no diagnostic stamps or logit dumps.

| Draft and slots | PP | TG | E2E | Accepted/offered |
| --- | --- | --- | --- | --- |
| none 1x cold | 3597.4 [2838.5-3634.4] / 2649.1 [2625.0-2697.9] | 151.6 [150.8-151.8] / 152.4 [152.2-152.5] | 113.4 [105.4-113.8] / 103.5 [103.1-103.8] | - |
| none 1x repeat | 173.2 [168.8-174.7] / 119.4 [115.9-119.4] | 151.6 [151.5-151.8] / 152.4 [152.1-152.4] | 149.5 [149.4-149.7] / 147.6 [147.2-147.7] | - |
| none 4x | 1368.6 [1317.9-1377.8] / 1426.0 [1381.9-1431.6] | 306.0 [304.4-312.2] / 230.4 [229.2-232.3] | 290.3 [286.4-296.1] / 221.7 [219.7-223.4] | - |
| none 8x | 1380.3 [1354.1-1385.8] / 1438.9 [1415.4-1441.6] | 392.9 [391.4-393.5] / 306.1 [303.6-308.5] | 380.3 [376.9-380.9] / 298.8 [295.6-301.1] | - |
| none 1x greedy cold | 2742.7 / 2695.4 | 153.5 / 155.7 | 105.8 / 105.1 | - |
| none 1x greedy repeat | 172.4 / 115.9 | 153.3 / 155.5 | 151.1 / 150.5 | - |
| none 1x bf16 cold | 3030.5 / 2706.5 | 151.3 / 152.9 | 107.8 / 104.0 | - |
| none 1x bf16 repeat | 173.9 / 118.0 | 151.2 / 153.1 | 149.1 / 148.2 | - |
| mtp 1x cold | 3254.9 [2886.5-3262.2] / 2608.3 [2582.6-2649.4] | 195.6 [189.6-200.2] / 197.7 [191.2-199.5] | 129.0 [125.9-133.9] / 121.7 [118.6-122.3] | 314/365 / 295/365 |
| mtp 1x repeat | 217.4 [215.1-218.6] / 113.3 [110.8-114.0] | 197.4 [189.8-198.9] / 196.5 [192.0-203.4] | 193.8 [186.6-195.3] / 187.9 [183.7-193.9] | 313/363 / 293/351 |
| mtp 4x | 1345.2 [1291.6-1350.2] / 1295.4 [1257.1-1296.9] | 323.9 [319.1-329.1] / 324.5 [315.1-327.3] | 302.7 [301.8-310.3] / 305.0 [295.2-307.6] | 1277/1772 / 1282/1776 |
| mtp 8x | 1354.4 [1328.7-1359.8] / 1302.0 [1285.1-1306.0] | 350.3 [347.6-356.3] / 310.8 [310.4-313.2] | 338.5 [337.6-345.9] / 302.0 [301.5-304.6] | 2520/3589 / 2539/3579 |
| mtp 1x greedy cold | 2612.6 / 2653.2 | 204.7 / 215.1 | 125.0 / 128.0 | 113/123 / 113/126 |
| mtp 1x greedy repeat | 216.2 / 111.1 | 207.0 / 215.9 | 203.1 / 205.3 | 113/122 / 111/124 |
| mtp 1x bf16 cold | 2789.4 / 2661.5 | 195.8 / 204.4 | 124.4 / 124.5 | 106/119 / 106/126 |
| mtp 1x bf16 repeat | 217.4 / 110.5 | 197.7 / 203.4 | 194.2 / 193.9 | 106/118 / 102/119 |
| dflash2 1x cold | 3518.3 [2648.7-3535.3] / 2331.2 [2321.7-2360.3] | 200.8 [192.4-209.4] / 217.1 [208.5-227.1] | 133.6 [127.4-137.4] / 121.8 [119.1-124.8] | 413/724 / 430/747 |
| dflash2 1x repeat | 203.0 [198.0-203.0] / 26.7 [26.5-26.9] | 203.0 [190.2-217.8] / 211.0 [207.2-214.4] | 199.0 [186.7-213.0] / 182.4 [179.1-184.4] | 419/740 / 404/727 |
| dflash2 4x | 1388.1 [1325.7-1389.4] / 970.1 [949.2-970.3] | 215.8 [215.7-218.7] / 197.5 [197.1-204.1] | 208.1 [206.6-210.7] / 187.8 [187.4-193.2] | 1193/1702 / 1590/2745 |
| dflash2 8x | 1393.5 [1367.2-1396.3] / 985.3 [977.8-987.8] | 267.6 [264.4-271.4] / 239.7 [235.0-245.9] | 262.0 [258.0-265.8] / 232.8 [228.0-238.7] | 83/115 / 2387/3336 |
| dflash2 1x greedy cold | 3006.0 / 2388.9 | 202.7 / 249.2 | 130.6 / 131.8 | 138/224 / 160/220 |
| dflash2 1x greedy repeat | 198.0 / 26.7 | 212.4 / 274.5 | 207.8 / 227.4 | 140/216 / 168/236 |

### Whole-card memory

Peaks in MiB on GPU 0, GPU 1 across the entire run, including startup,
single-stream probes and repeats. Sampling used nvidia-smi every 100 ms.
Delta is TP minus Layer Split per card. Groups, MTP device and logged
CUDA or nonfinite errors use Layer Split / TP order. Width is for TP.
Solo MTP device follows the default placement in the source. Grouped
placement comes from the slot drafter log.

| Run | Layer | TP | Delta | Groups | Width | MTP device | Errors |
| --- | --- | --- | --- | --- | --- | --- | --- |
| none 1x | 17958, 16181 | 16194, 16157 | -1764, -24 | 1 / 1 | 512 | - / - | 0 / 0 |
| none 4x | 21800, 21243 | 21054, 19675 | -746, -1568 | 2 / 2 | 256 | - / - | 0 / 0 |
| none 8x | 22492, 21891 | 22236, 20635 | -256, -1256 | 2 / 2 | 256 | - / - | 0 / 0 |
| none 1x greedy | 17958, 16175 | 16194, 16151 | -1764, -24 | 1 / 1 | 512 | - / - | 0 / 0 |
| none 1x bf16 | 17958, 16175 | 16194, 16151 | -1764, -24 | 1 / 1 | 512 | - / - | 0 / 0 |
| mtp 1x | 17976, 17691 | 17214, 16665 | -762, -1026 | 1 / 1 | 512 | 1 / 0 | 0 / 0 |
| mtp 4x | 21876, 22463 | 21086, 21519 | -790, -944 | 2 / 2 | 256 | 1 / 1 | 0 / 0 |
| mtp 8x | 22716, 23449 | 22254, 22651 | -462, -798 | 2 / 2 | 256 | 1 / 1 | 0 / 0 |
| mtp 1x greedy | 17976, 17685 | 17214, 16659 | -762, -1026 | 1 / 1 | 512 | 1 / 0 | 0 / 0 |
| mtp 1x bf16 | 17976, 17685 | 17214, 16659 | -762, -1026 | 1 / 1 | 512 | 1 / 0 | 0 / 0 |
| dflash2 1x | 18020, 16843 | 16622, 16359 | -1398, -484 | 1 / 1 | 512 | - / - | 0 / 0 |
| dflash2 4x | 22292, 22441 | 21842, 19763 | -450, -2678 | 1 / 2 | 256 | - / - | 0 / 0 |
| dflash2 8x | 22840, 23057 | 21656, 22149 | -1184, -908 | 1 / 2 | 512 | - / - | 0 / 0 |
| dflash2 1x greedy | 18024, 16841 | 16622, 16353 | -1402, -488 | 1 / 1 | 512 | - / - | 0 / 0 |

The greedy and BF16 rows are single runs. Greedy sets temperature to zero.
The BF16 rows use profile sampling and change only the TP reduction setting.
The other TP runs in these tables use FP32. The DFlash2 pack was
`qwen4-35b-a3b-dflash2.q4_0-selq4.pack` with the shipped vocabulary.
Grouped DFlash2 used one group for Layer Split because two groups turn off
per-slot drafts there. TP used two groups.

Cold solo TP decoded faster in all three sampled comparisons. Layer Split
finished each cold workload faster. At four slots MTP decode was close
(323.9 / 324.5 tok/s). At eight slots MTP fell from 350.3 to 310.8 tok/s
with TP. Eight-slot DFlash2 had at least 5.334 / 5.544 seconds per round
when all eight streams were generating. Layer Split offered just 115
drafts across the three rounds. TP offered 3,336. On TP the width split
needed 10,528 MiB per card. GPU 0 had a budget of 10,488 MiB, so the
engine used whole experts.

Both card peaks were lower with TP in all nine sampled pairs. The smallest
saving was 24 MiB. Other processes and sampling intervals affect these
numbers. They do not guarantee a saving on another run.

### Correctness checks

- The default Layer Split cold and repeat first-logit files each matched
  their Stage 1 counterpart byte for byte (0 differences in 993,280 bytes
  each). The comparison used the frozen build's Stage 3 captures.
- Greedy output hashes matched cold to repeat on Layer Split for all three
  draft modes. They differed on TP for all three. No pair passed exact
  cross-mode agreement. The throughput checks require completed streams,
  valid reuse and draft counts, without requiring identical output.
- The frozen build's four-slot rank-1 MTP snapshot verification used five
  waves of four 2,051-token requests. The last three waves reused 2,047
  tokens in every slot, both with the MTP ring and with `--mtp-window 0`.
  These separate checks used forced rank 1 and fixed card costs.

### Streamed KV and vision

On the 512K solo profile with MTP, a greedy 32,768-token input and
256-token continuation crossed the 8,192-cell resident limit. Layer
Split reported 173.5 MiB read from RAM on the reporting stage. TP logged
86,825 / 86,784 misses on GPU 0 / 1 (174.9 / 174.8 MiB transferred)
and zero overflows. Both outputs recognized the repeated source excerpt
and outlined a benchmark and tests. This checks that generation continued
through refills. It does not measure retrieval accuracy.

The CPU vision reader used the recipe's BF16 projector, 16 threads and
the same trunk. It encoded a 448 by 448 test image into 196 tokens.
With `--vision`, both engines answered "The image shows a large **red
circle** on a white background." This tests one image through the native
embedding path. It does not cover the HTTP API.

| Diagnostic | Layer GPU 0, 1 MiB | TP GPU 0, 1 MiB | Delta MiB | CUDA or nonfinite errors |
| --- | --- | --- | --- | --- |
| 32K input | 15914, 15063 | 14304, 13813 | -1610, -1250 | 0 / 0 |
| Vision | 17960, 17681 | 17192, 16643 | -768, -1038 | 0 / 0 |

A separate profile-sampled run used the same 32K input and resident limit
without a logit dump. One round, 256 output tokens. The repeat reused
32,764 tokens. Both runs had the same peaks as the 32K diagnostic and
zero logged errors. The cold prefill slowdown outweighed faster decode.

| 32K MTP | PP | TG | E2E | Accepted/offered |
| --- | --- | --- | --- | --- |
| Cold | 5960.0 / 1093.3 | 167.5 / 178.2 | 36.3 / 8.1 | 90/112 / 94/121 |
| Repeat | 174.7 / 131.6 | 168.8 / 183.8 | 165.5 / 177.9 | 90/115 / 96/112 |

### Cache formats and precision

Each solo TP smoke test used MTP with a 2,048-token input, greedy
decoding and 64 generated tokens. All 248,320 first-token logits were
finite in every test here and in both diagnostic pairs above. Subsequent
tokens were checked through output and error logs.

| KV | TP peak GPU 0, 1 MiB | Tokens | CUDA or nonfinite errors |
| --- | --- | --- | --- |
| fp16 | 19862, 19467 | 64 | 0 |
| int8 | 17214, 16659 | 64 | 0 |
| q4_0 | 15944, 15297 | 64 | 0 |
| k8v4 | 16616, 16061 | 64 | 0 |
| fp8 | 17214, 16659 | 64 | 0 |

With int8 KV the first-token KL divergence from FP32 to BF16
all-reduce was 0.001094 nats. Both chose token 760. This compares
one prompt across two starts with automatic placement. It cannot
isolate rounding from placement changes or establish model quality.

## Repository validation on Windows

The full check was red. The following results include targeted reruns.
The engine and server suites cover more than this feature.

| Result | Checks | Evidence and limits |
| --- | --- | --- |
| Passed | TP policy, server TP tests, paired harness | Native policy test passed. Both Python suites passed nine tests each. |
| Passed | Docs, settings register, app gate | All seven docs checks passed after registering five TP switches and archiving drafts. All 17 register tests and seven app gate checks passed. |
| Failed | CPU build | MSVC C3312 at `nv8211_rule_test.cpp` line 27 on a braced range. CTest could not run. |
| Failed | Server | 2,666 passed and 68 skipped initially. Restoring Jinja2 fixed 111 of 114 failures. The child process record was missing, Ultra file detection returned false and a catalog default was 1 instead of 9. |
| Failed | Terminal | After resolving collection dependencies, 5,859 passed, 169 skipped and 337 failed. Retrying those failures without inaccessible search paths gave 287 passes, five skips and 45 failures. They include Windows privilege errors, feed and UI failures. |
| Failed | Snapshot | The suite exceeded its timeout. Four missing-dependency cases passed on retry. Two Arc A750 snapshots still differed on the SYCL backend argument. |
| Failed | Python tools | The process stopped at 43% without a test summary. The cause is unresolved. The paired harness and feed-model tests passed together (46 tests). |
| Not run | Host typecheck, tests and build | npm could not fetch dependencies (EACCES). |
| Not run | Optional Python, native HIP, Metal and SYCL | The optional fixture needs separate lab files. Native backend builds were outside this frozen Windows CUDA run. |

The failing CPU test and the server, Terminal and snapshot test sources
were unchanged across the three engine commits. No clean upstream rerun
established that every remaining failure predates the branch.
