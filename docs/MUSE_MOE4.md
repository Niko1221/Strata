# Muse-Glimmer 1.5 30B on Windows

This source build runs a short benchmark or completes a piece of text. It loads the model once per request. It does not add a persistent chat service to the installed app.

## Choose a file

| Local GGUF | Bytes | FFN | Active experts |
|---|---:|---|---|
| Original INT4 | 15,686,273,440 | Q4_K | Dense |
| Mechanical MoE-4 | 45,496,213,376 | F16 | 4 of 4 |

Each of the 52 layers splits 19,968 intermediate channels into four groups of 4,992. All four router weights are 0.25. Multiplying each down projection by four cancels the averaging in exact arithmetic. Converting Q4_K to F16 and changing the reduction order can change logits. This is a placement experiment. It does not train a sparse router or promise faster generation.

Use the original GGUF or one complete converted GGUF. The unfinished part00, part01 and part02 byte ranges are not independently loadable GGUF shards.

## Run from the source directory

Use Python with the Terminal dependencies and a CUDA build of the Muse runner. Set the paths to existing files. Check device order with the runner before choosing a GPU.

```powershell
$env:STRATA_MUSE_PYTHON = (Get-Command python.exe).Source
$env:STRATA_MUSE_SCRIPT = (Resolve-Path terminal/strata_cli/muse_bench.py).Path
$env:STRATA_MUSE_ENGINE = 'C:\Strata\muse-glimmer-build\strata-muse-glimmer.exe'
$env:STRATA_MUSE_DENSE = 'C:\Strata\models\muse-glimmer-q4k\Muse-Glimmer-1.5-30B-INT4-Q4_K-uncensored.gguf'
$env:STRATA_MUSE_MOE4 = 'C:\Strata\models\muse-glimmer-q4k-moe4\Muse-Glimmer-1.5-30B-INT4-Q4_K-uncensored-moe4.gguf'
& $env:STRATA_MUSE_ENGINE --list-devices
```

These example budgets are for the 16 GB test card. Choose an existing spill directory with space for the overflow and the system reserve.

```powershell
$env:STRATA_MUSE_DEVICE = '1'
$env:STRATA_MUSE_VRAM_BUDGET_MIB = '12800'
$env:STRATA_MUSE_RAM_BUDGET_MIB = '12288'
$env:STRATA_MUSE_NVME_DIR = 'C:\Strata'
$opts = @('--engine', $env:STRATA_MUSE_ENGINE, '--device', $env:STRATA_MUSE_DEVICE,
          '--vram-budget-mib', $env:STRATA_MUSE_VRAM_BUDGET_MIB,
          '--ram-budget-mib', $env:STRATA_MUSE_RAM_BUDGET_MIB,
          '--nvme-dir', $env:STRATA_MUSE_NVME_DIR)
python terminal/strata.py bench muse @opts --model-path $env:STRATA_MUSE_DENSE
python terminal/strata.py bench muse @opts --model-path $env:STRATA_MUSE_MOE4
python terminal/strata.py bench muse @opts --model-path $env:STRATA_MUSE_DENSE --prompt '東京は'
```

Start the source app from that same shell. Open Models and choose Expert mode. The Muse-Glimmer panel lists configured presets. Enter up to 96 tokens for raw text completion, or leave the input blank to benchmark. Completion stops after at most 32 new tokens.

The benchmark feeds token IDs 15 and 198, uses greedy sampling and returns four IDs. Prefill produces the first ID. Decode speed counts the remaining three steps and excludes loading time. Compare token IDs as well as timings. A single short run cannot establish general quality or throughput.

## Reproduce and validate the conversion

Create a new output on a volume with enough space. Keep the original intact.

```powershell
python tools/evolution/dense_to_moe_gguf.py $env:STRATA_MUSE_DENSE --experts 4 --ffn-type f16 --out new-moe4.gguf
python tools/evolution/publish_muse_moe4.py new-moe4.gguf
```

The validator checks the tensor directory, all expert shapes and all router values. It only uploads with an explicit reviewed SHA-256 supplied to `--publish-sha256`. Confirm redistribution terms for the exact input before publishing. The target is [the existing model repository](https://huggingface.co/zapabobouj/Muse-Glimmer-1.5-30B-MoE4-GGUF). The uploader checks the remote size and LFS digest and refuses to replace a different file.
