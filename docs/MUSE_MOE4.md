# Muse-Glimmer 1.5 30B on Windows

See [CUDA 13.5 measurements](CUDA_MUSE_135.md) for the two-card prefill, decode, graph and QSA tests.

> The original copies failed a repeat check. Keep those files out of use.
> The recovered pair passed separate whole-file SHA-256 checks on 21 December.
> [See the resident run](CUDA_MUSE_135.md#resident-30b-on-21-december). [Diagnostic results](MUSE_RESEARCH.ja.md)

This source build supports a resident text chat in the desktop app and Terminal. Each turn reuses the loaded weights and reprocesses the supplied history. The short benchmark loads the model separately. An early build failed the Japanese arithmetic check. The corrected installed
engine and the CUDA candidate both returned 2 followed by the end-of-turn
token on the recovered 30B pair.

## DeepSeek V4.1 Flash 1214 packs

Set `STRATA_MUSE_DSV41_1214` to the absolute directory of a prepared pack. The host uses the installed Python, `strata_cli/muse_bench.py` and the unified CUDA engine configured with `STRATA_MUSE_PYTHON`, `STRATA_MUSE_SCRIPT` and `STRATA_MUSE_ENGINE`. From a checkout, set the Python path to your Terminal environment's interpreter and the script path to `terminal/strata_cli/muse_bench.py`. Start the app from that environment, or set these variables in the user profile and restart the app. Paths remain local. The UI sends only a preset name and validated GPU selections.

A pack has `ds4.txt`, `tensors.txt`, `engram.bin` and a `tokenizer` folder. `model_dir` in the descriptor must still point to the correct files after a drive change. The CLI also accepts `--model-path` with the descriptor or an indexed 1214 GGUF shard. Select the exact pack directory if there are several matches. It will not convert or download a large checkpoint during model selection.

```powershell
python terminal/strata.py muse info --preset dsv41-1214
python terminal/strata.py muse chat --preset dsv41-1214 --gpus 0,1
python terminal/strata.py muse serve --preset dsv41-1214 --gpus 0,1
python terminal/strata.py bench muse --preset dsv41-1214 --gpus 0,1 --prompt "What is a binary tree?"
```

Run one command at a time. Quit interactive chat with `/quit` and close standard input to end JSON Lines service. GPU selectors accept CUDA ordinals or PCI bus IDs. This route uses the DeepSeek token IDs, chat template and expert layout. It serves text with a total context limit of 8,224 tokens. Chat defaults to 128 output tokens. The optional visual and DSpark paths are off for this route.

The CLI and Host inspected a local GSQ-RCO IQ2_XXS pack with four referenced files. The check reported zero missing or short files. It reads the pack metadata and checks tensor bounds, tokenizer files and the Engram header. It does not verify every weight byte, allocate the whole model, test generation or predict a throughput. The DSE1 history lookup used by the Muse benchmark is a different operation.

## Resident text chat

Set the engine and model paths shown below. In the app, select Muse and the GPU roles before starting a chat. For an interactive Terminal session use the following command.

```powershell
python terminal/strata.py muse chat --engine $env:STRATA_MUSE_ENGINE --model-path $env:STRATA_MUSE_MOE4 --gpus 0,1
```

Use `/status` to see the process and cards, `/new` to clear the history and `/quit` to release the model. The 8,224-token limit includes history and the requested output. Use `--qsa-index off` to disable automatic discovery of an adjacent index. GPU numbers in this command are CUDA ordinals. PCI bus IDs also work. The desktop app uses the JSON Lines mode `muse serve` over standard input and output.

## Choose a file

| Local GGUF | Bytes | FFN | Active experts |
|---|---:|---|---|
| Original INT4 | 15,686,273,440 | Q4_K | Dense |
| Mechanical MoE-4 | 45,496,213,376 | F16 | 4 of 4 |
| Compact MoE-4 | 15,990,857,600 | Q4_K | 4 of 4 |

The compact GGUF splits each FFN into groups of 20, 20, 19 and 19 Q4_K blocks. The final two groups have zero padding. The F16 variant uses four groups of 4,992 channels and requantizes them to Q8_0 on CUDA. The mechanical router weights are 0.25. The compact CUDA path folds these weights into the down projection on the GPU.

## Q8_0 on four experts

The local conversion reads the [pinned isichan-ai Q8_0 file](https://huggingface.co/isichan-ai/Muse-Glimmer-1.5-30B-Uncensored-GGUF/blob/fe4f449dd3bbea04b5823d2e17442c7d35a8abff/Muse-Glimmer-1.5-30B-Uncensored-Q8_0.gguf).
Each of 52 layers splits 19,968 FFN channels into four equal sets of
4,992. Each set has 156 blocks of 32 values. There is no padding. The
four down projections carry a factor of four to cancel their uniform
one-quarter coefficients. The converter checks the original SHA-256
and reconstructs that byte stream from the new GGUF before committing
the output. Keep the small header and receipt with the model.

Use a new, uncompressed output directory on Windows. Budget 29,618,511,808
bytes for the GGUF plus the sidecars and free working space. Leave
room for the OS. A name ending in `.pending` marks an incomplete file.
Run these commands in order from the source tree. The Xet command needs
`hf-xet==1.8.2`. The number is the requested transfer concurrency.
The router trainer needs the CUDA build of Julietta 0.2.0.

```powershell
$env:STRATA_MUSE_MOE4_Q8_0 = 'D:\Models\Muse-Q8-MoE4.gguf'
$env:STRATA_MUSE_JULIETTA_Q8_LAYER0 = 'D:\Models\Muse-Q8.mgjq'
python tools/evolution/muse_q8_experts.py $env:STRATA_MUSE_MOE4_Q8_0 --xet 512
python tools/evolution/muse_julietta_q8_router.py $env:STRATA_MUSE_MOE4_Q8_0 $env:STRATA_MUSE_JULIETTA_Q8_LAYER0 --samples 512 --steps 96
```

The Q8 trainer learns a ranking on single tokens at position zero.
Its target is the centered log norm of each expert's contribution.
The `MGJQ8001` coefficients assign four GPU warps to experts in layer
zero. All four warps can execute concurrently. The final sum still
follows expert ID order. Q4_K uses a separate `MGJT0001` projection.
Never interchange the two files.

On SM86 and SM120 the grouped down projection packs four inputs once,
uses signed DP4A and reduces four expert results within a single CUDA
block. The reference run uses `STRATA_MUSE_SEPARATE_DOWN=1` without a
router. Compare identical input IDs and full logits on each card.
The two cards together have 26 GiB of VRAM. Allow host memory for
this Q8 model. Strict VRAM-only mode is unsuitable on this pair.

### Token proposals

The full checkout uses the [Qwen4 C bridge](../tools/ds4_to_qwen4_engram/d4q4_qwen4_ngram.h)
and its `d4q4_hash_dse1_at` function. The DSE1 coefficients come
from DeepSeek V4.1 Flash 1214 layers 1 and 14, head zero of each
order. Two trigram row IDs select a local cache bucket. Muse keeps
its own vocabulary. No DeepSeek embeddings are read and no foreign
token ID is emitted. Engine-only exports without the bridge use the
scalar suffix scan.

If Julietta declines a greedy proposal, a per-request n-gram index
looks up a matching suffix of 3 to 32 committed tokens in the last
8,192 positions. Every hash hit is checked against the token IDs.
The index has bounded memory, accepts overlapping repetitions and
is discarded at the next request. Set `STRATA_MUSE_LOOKUP=0` to turn
off this fallback. Without a neural draft, `STRATA_MUSE_LOOKUP=1`
enables history lookup on supported resident runners. Both sources
pass through the same target verification step. The n-gram index
does not replace any of the four FFN contributions.


An optional `STRATA_MUSE_VERIFY_PIPELINE=1` lets a resident CUDA pair overlap up to four eight-row groups for a long exact suffix match. The target verifies each ID and restores the open QSA page on a rejected suffix. See the [measurement notes](../_docs/2026-12-22_muse-qsa-engram-integration_Codex.md) for the workload and limits.

Before sharing a draft trained on a different GGUF, run the vocabulary
check below. It compares the original tokenizer metadata, including the
ordered token and merge tables. Set the draft path only after a match.

```powershell
python tools/evolution/muse_julietta_vocab.py $env:STRATA_MUSE_DENSE $env:STRATA_MUSE_MOE4_Q8_0
if ($LASTEXITCODE -ne 0) { throw 'Tokenizer mismatch' }
$env:STRATA_MUSE_JULIETTA_Q8_DRAFT = 'D:\Models\proposal.mgd'
python terminal/strata.py muse chat --engine $env:STRATA_MUSE_ENGINE --preset moe4-q8_0-julietta-draft --gpus 0,1 --ram-budget-mib 24576
```

In the GUI choose Q8_0 and the Julietta 4/4 option, then enable token
proposals under advanced settings. The CLI also accepts
`moe4-q8_0`, `moe4-q8_0-julietta` and `moe4-q8_0-draft`.
QSA is on by default for Q4 and Q8. Use the shared `STRATA_MUSE_QSA_INDEX` or place `muse.qsa` beside the weights. Use greedy sampling without penalties. With one
target row the GPU proposes up to seven IDs, the target checks one at
a time and discards the suffix on a mismatch. This mode measures
agreement and still runs the target for every emitted ID. Eight-row
resident verification remains available for eligible Q4_K targets.

## Julietta top-3

Julietta 0.2.0 trained a sparse router and the output projection for layer zero. The CUDA runner reads only the selected three experts during that layer's forward pass. The other 51 layers keep all four experts. This experiment requires a separate full-model evaluation. It is excluded from the baseline upload.

With Python, NumPy, requests, gguf and julietta==0.2.0 installed, use a new data directory on healthy storage. Training uses host memory. Run training on a suitable machine.

```powershell
python tools/evolution/muse_julietta_layer0.py data pilot.npy --fetch
python tools/evolution/muse_julietta_router.py data routed.npz
python tools/evolution/muse_julietta_router.py data routed.npz --check
python tools/evolution/export_muse_julietta.py routed.npz layer0.mgjt
python tools/evolution/muse_julietta_reference.py data/layer.bin layer0.mgjt reference
```

Pass `--julietta-layer0 layer0.mgjt` to the native runner or Terminal benchmark with a verified compact MoE-4. Set `STRATA_MUSE_JULIETTA_LAYER0` to its absolute sidecar path to show the separate Julietta button in Expert mode. Dense and mechanical MoE-4 ignore this desktop setting. The sidecar adds about 532 MB of FP32 parameters. It requires VRAM for the layer-zero gate and up matrices. For one GPU, pass `--print-placement --julietta-layer0 layer0.mgjt` to the native runner to estimate residency before loading. The estimate replaces the first router and down projection with 531,734,528 bytes of trained parameters and reserves the layer-zero gate and up matrices on the same device. This estimate does not validate the sidecar contents. Confirm that the runner logs `Julietta top-3 active on layer 0`.

Use the original GGUF or one complete converted GGUF. The unfinished part00, part01 and part02 byte ranges are not independently loadable GGUF shards.

## Run from the source directory

Use Python with the Terminal dependencies. Build the common CUDA target `strata` with `STRATA_BUILD_MUSE_GLIMMER=ON`. Check that `--families` includes `muse-glimmer`. The separate `strata-muse-glimmer` target remains available for diagnostics. Set the paths to existing files. Check device order with the runner before choosing a GPU.

```powershell
$env:STRATA_MUSE_PYTHON = (Get-Command python.exe).Source
$env:STRATA_MUSE_SCRIPT = (Resolve-Path terminal/strata_cli/muse_bench.py).Path
$env:STRATA_MUSE_ENGINE = 'C:\verified\strata.exe'
$env:STRATA_MUSE_DENSE = 'C:\verified\dense\Muse-Glimmer-1.5-30B-INT4-Q4_K-uncensored.gguf'
$env:STRATA_MUSE_MOE4 = 'C:\verified\moe4\Muse-Glimmer-1.5-30B-MoE4-Q4_K.gguf'
& $env:STRATA_MUSE_ENGINE --list-devices
```

The GUI and Terminal select the first two CUDA devices when both are visible. Use a runner built from this branch. A legacy runner can silently ignore the second device. Check the layer ranges on stderr. Set STRATA_MUSE_DEVICE instead of STRATA_MUSE_GPUS for a single card. The RAM budget is shared equally. Each card keeps its own reserve and KV cache. Intermediate states cross the host once per token. This uses different layer ranges on the cards. The Qwen-specific strata-split engine distributes each layer across cards and has separate eligibility rules.

```powershell
$env:STRATA_MUSE_GPUS = '0,1'
$env:STRATA_MUSE_RAM_BUDGET_MIB = '12288'
$env:STRATA_MUSE_NVME_DIR = 'C:\Strata'
$opts = @('--engine', $env:STRATA_MUSE_ENGINE, '--gpus', $env:STRATA_MUSE_GPUS,
          '--ram-budget-mib', $env:STRATA_MUSE_RAM_BUDGET_MIB,
          '--nvme-dir', $env:STRATA_MUSE_NVME_DIR)
python terminal/strata.py bench muse @opts --model-path $env:STRATA_MUSE_DENSE
python terminal/strata.py bench muse @opts --model-path $env:STRATA_MUSE_MOE4
python terminal/strata.py bench muse @opts --model-path $env:STRATA_MUSE_DENSE --prompt '東京は'
```

Start the source app from that same shell. Open Models and choose Expert mode. The Muse-Glimmer panel lists configured presets. Enter up to 8192 tokens for raw text completion, or leave the input blank to benchmark. Completion stops after at most 32 new tokens.

The benchmark feeds token IDs 15 and 198, uses greedy sampling and returns four IDs. Prefill produces the first ID. Decode speed counts the remaining three steps and excludes loading time. Compare token IDs as well as timings. A single short run cannot establish general quality or throughput.

## Compare two GPUs

Run the following command with a new output directory. It records the native protocol, checks the two layer ranges and excludes one warmup. The median uses three runs with eight output tokens each. The first comes from prefill, leaving seven timed decode steps.

```powershell
python tools/evolution/compare_muse.py --engine $env:STRATA_MUSE_ENGINE --dense $env:STRATA_MUSE_DENSE --moe4 $env:STRATA_MUSE_MOE4 --out muse-comparison
```

### Measured on 20 December 2026

The local CUDA 13.5 test runner split layers 0–19 onto an RTX 3080 and 20–51 onto an RTX 5060 Ti. QSA was off. This was a development build linked with existing CUDA libraries. The native command used --gpus 0,1 --ctx 128 --serve --reserve-mib 1536 --ram-budget-mib 12288. No NVMe spill directory was supplied. [Raw timings and token IDs](muse-dual-20261220.json) include the discarded warmup.

| Model | Startup to READY | Median prefill, 2 tokens | Median decode |
|---|---:|---:|---:|
| Dense | 154.188 s | 92.9 ms | 21.420 tok/s |
| MoE-4 | 1009.203 s | 4720.2 ms | 0.424 tok/s |

All three measured runs of both models emitted the same eight IDs. Dense decoded about 50.5 times faster in this test. A separate single-card trial used an older executable and diverged at token three. Cross-device parity is unresolved. The two-card test used compressed local files and ran alongside other checks. The memory guard trimmed the MoE process working set during loading. Startup is a single observation per model.

## QSA indexer

Use [tamanekokoro's indexer](https://huggingface.co/tamanekokoro/Muse-Glimmer-1.5-30B-QSA-Indexer/tree/fc97aa68ff2d75d56dc8699d5e116ee38484d62c). It supplies 39 BF16 tensors for 13 full-attention layers. The FFN conversion leaves these projections alone. Pack the sidecar once and place a copy beside each GGUF.

```powershell
python tools/evolution/pack_muse_qsa.py model-qsa-indexer.safetensors muse.qsa
```

CUDA discovers the adjacent muse.qsa automatically. The Terminal accepts --qsa-index off for a control run. The GUI reads STRATA_MUSE_QSA_INDEX. CUDA computes projections, scores four-token pages and selects pages on the device. It keeps up to 512 complete pages and the unfinished page. Short inputs exercise the projection but cannot demonstrate sparse attention speed. Long-context accuracy and compatibility with the original Shelf implementation are unverified.

## Reproduce and validate the conversion

Create a new output on a volume with enough space. Keep the original intact.

```powershell
python tools/evolution/muse_q4_experts.py $env:STRATA_MUSE_DENSE new-moe4.gguf
python tools/evolution/publish_muse_moe4.py new-moe4.gguf --dense $env:STRATA_MUSE_DENSE --engine $env:STRATA_MUSE_ENGINE --device 1 --evidence baseline
python tools/evolution/muse_compare.py $env:STRATA_MUSE_DENSE new-moe4.gguf --engine $env:STRATA_MUSE_ENGINE --device 1 --evidence routed --julietta-layer0 layer0.mgjt
```

Choose the device using `--list-devices`. Use fresh evidence directories. The checks use the configured QSA index or look for an adjacent `muse.qsa`. The diagnostic `--qsa-index off` disables it. The upload tool without `--publish-sha256` is local only. Publication additionally needs a reviewed model digest, successful validation, bit-identical full-vocabulary logits on matched prefixes, matching generated tokens and median prefill/decode of at least 2,000/150 tokens per second without regression against Dense. Tests use a 512-token prompt and 32 generated tokens, one warmup and three timed runs. These checks cover the measured examples only.

Confirm redistribution terms for the exact input before publishing. The target is [the existing model repository](https://huggingface.co/zapabobouj/Muse-Glimmer-1.5-30B-MoE4-GGUF). The uploader checks the remote size and LFS digest and refuses to replace a different file.

## Local model provenance

The table below covers the **original copies on 20 December**. Use the
[verification commands](#windows-model-reads) for the recovered pair.
Only the first read matched [joaoalvarenga's INT4 Q4_K GGUF](https://huggingface.co/joaoalvarenga/Muse-Glimmer-1.5-30B-GGUF-uncensored/tree/6f336a8c48a080c430df90e3987da1d4f4e41495). SHA-256 values measured on the test machine follow.

| File | SHA-256 |
|---|---|
| Dense | `24ae7b3e9eee2b13932d996ede469c20011618a8e29ca7e631757fc34ea0c3e7` |
| MoE-4 | `4ecc0619ef71805ed3185b7e7a791327b0591a5863cc5555189eeb4aaf794c11` |
| Packed QSA | `6a02b82f7358457c283e3f8273013644b3778cf10bc0aac7bcfe85774287abba` |

## Research controls

The CUDA runner enables temporal light-cone pruning when QSA has more than 512 complete pages. It uses the previous cutoff and the change in the four queries to rule out losing pages. It recomputes stale scores on the next step and ranks ties by ascending page ID. Set STRATA_HP_LIGHTCONE=0 to score every page. This Muse implementation uses its own bound and page mask. It does not call the Qwen v2.3 bridge.

With the Julietta sidecar, the router mixes the four scores before choosing three experts. The matrix is 255/256 times the identity plus 1/1024 in every entry. Its rows and columns each sum to one. Muse has one residual stream. This is a router experiment, separate from four-stream mHC. Set STRATA_MUSE_ROUTER_MIX=0 in both the training and inference shells to reproduce the earlier router. Existing weights predate this change.

For a mechanical Q4_K model with resident matrices and verified down padding, CUDA packs the two projections into one matrix with 39,936 rows. Set STRATA_MUSE_SEPARATE_GATE_UP=1 to compare with separate launches.

## Prompt processing

The CUDA runner updates the final layer’s keys and values for intermediate prompt tokens. It skips that layer’s attention output, FFN and vocabulary projection until the last prompt token. Generation still computes the full vocabulary at every step. Set STRATA_MUSE_FULL_PROMPT_HEAD=1 to run the full path for comparison. The hidden-state and expert probes also use the full path.

The comparison tool streams each runner’s output into its .protocol file. A partial trace can show where a run stopped. Only a completed comparison produces result.json.

## Check the desktop host and Terminal together

Use the CUDA test binary and runner from the same build. Choose a new directory. The test uses synthetic eight-layer weights, a byte tokenizer and two CUDA devices. It checks the desktop server function and the public Terminal command. It does not open the desktop window.

```powershell
python tools/evolution/muse_compact_fixture.py .\muse_glimmer_test.exe .\strata-muse-glimmer.exe .\host-check --host-fixture
node app/host/scripts/check-muse-host.mjs (Get-Command python.exe).Source .\strata-muse-glimmer.exe .\host-check 0,1
```

The four benchmark IDs and 32 completion IDs must match between interfaces and across Dense and MoE-4. Random weights produce arbitrary bytes. Use this check for routing and token parity only.

## QSA rerun on December 22

We compared the recovered Q4_K pair on Windows using a Ryzen 5 5500F, 64 GiB RAM, a 10 GiB RTX 3080 and a 16 GiB RTX 5060 Ti. The first card ran layers 0 through 18 and the second ran the remaining 33 layers. QSA loaded on 13 layers. Both cards started pruning at position 2,051 in both visual tasks. We ran one request at a time. The engine used a two-slot pinned host buffer between cards and checked n-gram proposals against the model. CUDA Graph replay was off.

The [paired results](bench-results/muse-20261222/verification.json) include the last-prompt logit comparison. All five rows of 202,048 scores matched bit for bit. This gives KL 0 for those predictions. All [12,181 generated IDs](bench-results/muse-20261222/generated-ids.json) matched, including stop tokens and the two-token startup check. Each ID digest covers consecutive little-endian signed 32-bit integers. On a separate [64-position test](muse-ppl-20261222.json) with a [Japanese passage](muse-ppl-ja-20261222.txt), both models had perplexity 6.5572, maximum KL 0 and minimum logit cosine similarity 1. These tests did not store full-vocabulary scores at every generation step.

[Pagoda](bench-results/muse-20261222/pagoda.png) completed in 8,984 output tokens under the revised cap of 16,384. The page reported fewer than 15,000 voxels and imported two passes outside the permitted list. [The pelican](bench-results/muse-20261222/pelican.png) completed in 2,293 tokens. The [render record](bench-results/muse-20261222/render.json) covers local captures. There is no official score. The [Japanese proof](bench-results/muse-20261222/pi-proof.txt) uses a regular dodecagon inscribed in a unit circle. The [Python answer](bench-results/muse-20261222/python-response.txt) passed 22 boundary tests in a restricted evaluator. None of these tasks met the 2,000 prefill and 150 decode tokens/s targets. A 2.2× speedup over other engines remains unverified.

### Reproduce the comparison

Run these commands from the project root using PowerShell 7.4 or newer. Set STRATA_MUSE_ENGINE to the CUDA runner, STRATA_MUSE_DENSE and STRATA_MUSE_MOE4 to the two GGUF files and STRATA_MUSE_QSA_INDEX to the [packed sidecar](../README.md#qsa-indexer). Save the [Pagoda prompt](https://artificialanalysis.ai/microevals/pagoda-bench-1788018029907) to pagoda.txt. The checker expects SHA-256 0221b0589379ba83a6c0b9d5ed9f1de2e129c78ba26b6d289414d6bcb4324dc1. Replace the PCI IDs below with your cards in the desired order.

```powershell
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$dir = (New-Item -ItemType Directory -Path .\muse-pair).FullName
$tools = '.\tools\evolution'
$gpus = '0000:04:00.0,0000:07:00.0'
$engine = $env:STRATA_MUSE_ENGINE
$hash = (Get-FileHash -LiteralPath $engine -Algorithm SHA256).Hash.ToLowerInvariant()
$dense = $env:STRATA_MUSE_DENSE
$moe = $env:STRATA_MUSE_MOE4
python "$tools\muse_release_check.py" dense $dense "$dir\dense-integrity.json" --mib-per-s 32
python "$tools\muse_release_check.py" moe $moe "$dir\moe-integrity.json" --reference "$dir\dense-integrity.json" --mib-per-s 32
$env:STRATA_MUSE_DIRECT_LOAD = '1'
$env:STRATA_MUSE_LOOKUP = '1'
$env:STRATA_MUSE_VERIFY_PIPELINE = '1'
$env:STRATA_MUSE_GRAPH = '0'
$env:STRATA_MUSE_GRAPH_INPUT = '0'
$env:STRATA_MUSE_ROOFLINE = '0'
$env:STRATA_MUSE_PREFILL_ROWS = '32'
$env:STRATA_MUSE_PP_TAIL = '1'
$env:STRATA_MUSE_Q4_85_SM86 = 'rows2direct'
$env:STRATA_MUSE_Q4_85_SM120 = 'rows2'
foreach ($arm in 'moe','dense') {
    $file = if ($arm -eq 'moe') { $moe } else { $dense }
    $jobArgs = @("$tools\muse_release_bench.py", $arm, $file, "$dir\$arm-integrity.json", $engine,
                 $env:STRATA_MUSE_QSA_INDEX, '.\pagoda.txt', $dir,
                 '--gpus', $gpus, '--engine-sha256', $hash, '--limit', '16384')
    python @jobArgs
    python @jobArgs --proof
}
```

Use a [64-position quality record](../_docs/2026-12-22_muse-qsa-engram-integration_Codex.md) for the exact engine you ran. The following command uses the published record, so it will refuse a different binary. The check writes files for review. It does not execute the HTML, assign an image score or publish to the Hub. Inspect generated JavaScript in isolation.

```powershell
python "$tools\muse_release_gate.py" $dir $dense $moe .\pagoda.txt .\docs\muse-ppl-20261222.json "$dir\comparison"
```

## Practical generation tasks

[21 December 2026 results](muse-practical-20261221.json) used a 10 GiB
RTX 3080 and 16 GiB RTX 5060 Ti, with 19 and 33 layers and QSA enabled.
The four last-prompt logit rows matched bit for bit across 202,048 tokens
per row (KL = 0). These rows cover the first prediction of each task.

Dense and MoE-4 both returned 2 and passed 22 Python cases. Both produced
the same 76-element SVG. The first scorer rejected a normal XML comment.
We checked the two saved files again with comments allowed and declarations
blocked. The 2,401 generated IDs across those three tasks were identical.

Pagoda failed. Dense hit 8,192 tokens before closing the HTML. Windows
stopped with bugcheck 0x4E/2 during MoE generation. All 3,969 saved MoE
IDs matched the Dense prefix. This interrupted trial has no final MoE
time and cannot qualify the upload.

The first task asks for the single digit answer to 1+1 in Japanese. Dense and MoE can agree on an incorrect answer, so the script checks correctness separately. It also evaluates a Python parking fee function on 22 cases, parses the pelican SVG and checks the Pagoda HTML structure. Inspect the rendered graphics separately.

For compact publication, pass the practical results directory to `publish_muse_moe4.py` with `--practical-evidence results`. Use the same two GPUs, index, engine and model files as the matched speed run. The tool checks both output files per task and compares the first-token logits. A failure prevents upload.

Use the UTF-8 user prompt from [Pagoda Bench](https://artificialanalysis.ai/microevals/pagoda-bench-1788018029907). Save the exact plain text as pagoda.txt without a trailing newline. The script checks its SHA-256 against the repository protocol. Install Jinja2 and the Terminal dependencies. Use verified local files and a fresh output directory.

```powershell
python tools/evolution/muse_practical.py $env:STRATA_MUSE_ENGINE $env:STRATA_MUSE_DENSE $env:STRATA_MUSE_MOE4 pagoda.txt results --gpus 0,1 --qsa-index muse.qsa
```

Use --prepare to save and inspect the prompt IDs without running inference. Use --julietta layer0.mgjt to add a third arm. The runner applies the Muse template with low reasoning effort and opens the user-facing response directly. Each arm runs one greedy generation per task. The limits are 512 tokens for a Python parking tariff, 3,072 for an SVG of a pelican riding a bicycle and 8,192 for Pagoda. The runner stops at EOS or EOT. The benchmark saves generated text, token IDs, timing and comparisons with Dense.

Python scoring uses a restricted arithmetic interpreter and 22 boundary cases. Unsupported syntax is reported separately. SVG parsing and HTML structure are preliminary checks. Review the rendered bicycle, bird and pagoda separately before drawing visual conclusions. The script does not run generated JavaScript or report an official Pagoda score. Before inference, the runner checks the Dense, compact MoE and optional QSA digests. Both models use the same QSA file. The report includes the first-token KL for each task across the full vocabulary and a separate token sequence match. A zero first-token KL does not cover later steps. Use the teacher-forced comparison for additional matched prefixes.

## Host memory policy

On ordinary installations, the Terminal retains its existing 12,288 MiB RAM budget when CUDA is selected without an explicit RAM budget. Two GPUs can relay hidden states through host memory. The desktop preset uses the same Terminal code.

Set STRATA_MUSE_VRAM_ONLY=1 for a local user or pass --vram-only to the Terminal or native runner to disallow host weight streaming and hidden-state relay after loading. Restart the launching app or shell after changing its environment. Leave the variable unset on other machines. This switch only applies to Muse inference. It does not change the OS, other models or Julietta training.

This mode requires CUDA and enough VRAM. Two cards need direct peer access. Unsupported pairs fail before the layers load. An adjacent QSA index runs on CUDA. Positive RAM budgets, NVMe spill and dynamic CPU routing are incompatible with this mode. File mapping, initial weight upload, token input and final logits still involve host memory. This is not direct storage-to-GPU I/O.

## Build one Windows CUDA engine

From the repository root, use a CUDA 13.5 developer shell. This example targets the RTX 3080 and RTX 5060 Ti.

```powershell
cmake -S engine -B build-hakua -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON '-DCMAKE_CUDA_ARCHITECTURES=86;120' -DSTRATA_ENABLE_Q38=ON -DSTRATA_BUILD_MUSE_GLIMMER=ON -DSTRATA_BUILD_NEMOCHONK=ON -DSTRATA_BUILD_HY4_FLASH=ON -DSTRATA_BUILD_DSV41=ON
cmake --build build-hakua --target strata --parallel 5
& .\build-hakua\strata.exe --families
$env:STRATA_DSV41_EXE = (Resolve-Path .\build-hakua\strata.exe).Path
& $env:STRATA_DSV41_EXE --dsv41 --version
python terminal/strata.py launch --family deepseek41 --model IQ2_XXS-1214 --plan
```

Check that `--families` includes both `muse-glimmer` and `deepseek41`. Use this same executable for `STRATA_MUSE_ENGINE` and `STRATA_DSV41_EXE`. DeepSeek-V4.1-Flash-1214 uses local files. Check the metadata with `strata.exe --dsv41 --pack <directory> --pack-info`. Existing Control calls that supply a pack containing `ds4.txt` select the same built-in runner. The optional `strata-dsv41` target remains available for older packages.

## Windows model reads

Windows CUDA now stages Q4_K matrix data in one reusable 4 MiB
unbuffered window per loader. Other types, metadata and CPU inference
retain their existing readers. The loader rejects short reads and invalid
ranges. Set STRATA_MUSE_DIRECT_LOAD=0 before startup for the old mapped
reader on filesystems without unbuffered access. The KV cache and the
chosen VRAM, RAM and NVMe placement remain separate.

To verify one file at a time before loading it, use a known SHA-256
from the source or the conversion record. For the recovered Q4_K pair
the commands below use the same digests as the practical test. The
historical MoE hash from the earlier conversion is different.

```powershell
python tools/evolution/muse_digest.py $env:STRATA_MUSE_DENSE --expected 24ae7b3e9eee2b13932d996ede469c20011618a8e29ca7e631757fc34ea0c3e7
if ($LASTEXITCODE) { throw 'Dense verification failed' }
python tools/evolution/muse_digest.py $env:STRATA_MUSE_MOE4 --expected 1b0eab75402a573023e402fba294f933d89f4032950377987d74ab2260816dd2
if ($LASTEXITCODE) { throw 'MoE verification failed' }
```

Windows checks take the two mutexes first and open a single file
exclusively. They reject existing views and read in aligned 1 MiB
requests with `FILE_FLAG_NO_BUFFERING`. The last request hashes only
the file bytes. The default cap is 128 MiB/s. Use `--mib-per-s` to
adjust it. The command checks RAM and commit headroom while it runs.
It never falls back to a shared reader. The same reader is used for
standalone GGUF, QSA and MGJT digests in the comparison tool. A
matching digest verifies the bytes read during that pass. It cannot
establish RAM health or guarantee a later read.

The desktop and Terminal launchers hold the Windows mutex
`Global\Strata.Muse.Launch.v1` while reading the tokenizer and running
the engine. The native Muse runner holds `Global\Strata.Muse.GgufIO.v1`
through teardown. Conversion, splitting, verification, training and
publication tools acquire both in that order. A busy native runner exits
with status 75. Python weight tools raise MuseBusyError. Close the active
session before retrying. A launcher must release both locks before
starting a benchmark that needs its own native process, or hold only
the launch lock. Unmodified tools and direct calls to older executables
may bypass these checks. The mutex cannot prevent memory faults.

On a small eight-layer Q4_K test, an RTX 3080 and an RTX 5060 Ti ran
three and five layers respectively. Switching readers preserved the three
output IDs and every final logit byte within each model. The synthetic
Dense and generic MoE variants had the same IDs and a maximum absolute
logit difference of 1.20e-7. This fixture has four equal-width experts.
It does not establish KL parity on the 30B model. The Windows test
muse_direct_read_test checks misaligned starts, multiple windows, a
partial final sector and out-of-range reads.

The Windows runner opens every shard and the configured Dense/MoE
pair without sharing. It checks for an existing mapped view. If this
check is unavailable or a competing reader exists, startup fails. The
metadata view and the unbuffered tensor reader use duplicates of the
same open file handle. The legacy research executables on the test
machine are retired. Use the current engine.

## Two GPUs on Windows

With two selected CUDA devices the Windows runner uses Pseudo-SI for
the layer boundary and a two-slot pinned ring for FP32 hidden states
when native peer access is unavailable. The layer plan uses free memory
after the per-device reserve and VRAM budget. It preserves the caller's
PCI order. The log reports the split and the transport. This keeps two
independent allocations. Neither SLI nor an NVLink bridge is required.
The runner honors STRATA_PSEUDO_SI=0 for the old layer plan and
STRATA_PSEUDO_P2P=0 for the pageable relay. STRATA_HAKUA_EVOLVE=0
disables both choices. An explicit --vram-only still requires CUDA P2P.

Run the optional muse_transfer_test target on two visible GPUs to check
both directions. It uses small synthetic buffers, checks every transfer
and tests reuse of both ring slots before synchronization. On Windows
with driver 610.88, CUDA Toolkit 13.5 and runtime 13.3, neither direction
reported hardware peer access or native atomics. Median wall times in
microseconds include waiting for completion. Each sample used five
copies, with two warmups and nine timed rounds.

| PCI direction | Bytes | Pageable | Pinned ring |
| --- | ---: | ---: | ---: |
| 3080 (04) to 5060 Ti (01) | 26,624 | 58.88 | 53.30 |
| 3080 (04) to 5060 Ti (01) | 212,992 | 276.48 | 222.18 |
| 5060 Ti (01) to 3080 (04) | 26,624 | 53.76 | 52.22 |
| 5060 Ti (01) to 3080 (04) | 212,992 | 278.86 | 235.28 |

In a four-layer synthetic Q4_K test with hidden width 256, FFN width
19,968 and vocabulary 256, nine requests at each device order gave
identical prompt logits and token IDs across Dense, packed MoE-4 and
both relay modes. Reversing the device order changed some logits by
up to 1.20e-7. Timing with these small hidden states varied. The ring
was slower on some short requests. These checks do not qualify 30B.
