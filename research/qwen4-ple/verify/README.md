# Qwen4 Lite verifier pilot

[run.py](run.py) compares native generation on three synthetic prompts.
The prose, math and copy prompts have 59, 89 and 120 input tokens. Each
request asks for 64 output tokens with `GEN 64 ckpt=0`. Each configuration
runs in a fresh process on idle hardware. The script sends all three prompts
six times, reversing their order on alternate trials, then sends `QUIT`.

## Run locally

Use Python 3.12 and a compatible Q4 Lite CUDA executable, pack directory,
IQ3_S trunk, IQ4_NL n-gram table and expert profile. Keep those files local.
Run in PowerShell from this directory. Replace the example paths with your
own. Each output directory must be new and its parent must exist.

```powershell
$inputs = @(
    "--exe", ".\engine\strata.exe",
    "--pack", ".\model\pack",
    "--native", ".\model\trunk.gguf",
    "--ple-gguf", ".\model\ngram.gguf",
    "--expert-profile", ".\model\placement.bin"
)
```

The default is one card at CUDA ordinal 0. Ordinals follow PCI bus order.
The Windows pilot used the RTX 5060 Ti first and the RTX 3080 second.
Check the order and available memory on your system. The script does not
stop other workloads.

### Repeat the final Windows comparison in recorded order

Run the following commands in sequence. The two-card comparison used
`d3base` then `d3ada`. The single-card comparison used `s6ada` then
`s6base`, so it needs two separate calls. Using `--arm both` on the
single card would put the baseline first.

```powershell
py -3.12 -B run.py @inputs --out .\d3 --arm both --layer-split 25 --gpu 0,1 --min-match 16
py -3.12 -B run.py @inputs --out .\s6ada --arm adaptive --cache-slots 7800 --min-match 16
py -3.12 -B run.py @inputs --out .\s6base --arm base --cache-slots 7800 --min-match 16
```

The two-card report includes `matches_base`. Separate calls compare IDs
only within each arm. Check that both single-card reports are valid and
that the first output hashes match for each prompt. The stability check
covers all six trials. Use the same script version for both calls.

```powershell
$candidate = Get-Content -Raw .\s6ada\summary.json | ConvertFrom-Json
$control = Get-Content -Raw .\s6base\summary.json | ConvertFrom-Json
if (-not ($candidate.valid -and $control.valid)) { throw "Check both reports" }
foreach ($case in "prose", "math", "copy") {
    $a = $candidate.arms.adaptive.metrics.$case
    $b = $control.arms.base.metrics.$case
    if (-not ($a.stable -and $b.stable -and $a.output_hash -eq $b.output_hash)) {
        throw "Output mismatch on $case"
    }
}
```

This reproduces the order and settings. CPU tests ran concurrently during
the recorded final comparison. The harness does not recreate that load.

### Explore other settings

These optional sweeps use all four configurations. To try two cards, add
`--layer-split 25 --gpu 0,1` and choose fresh output directories.

```powershell
py -3.12 -B run.py @inputs --out .\auto3 --arm all
py -3.12 -B run.py @inputs --out .\slots7800-3 --arm all --cache-slots 7800 --min-match 3
py -3.12 -B run.py @inputs --out .\slots7800-8 --arm all --cache-slots 7800 --min-match 8
```

## Compare configurations

| `--arm` | Compact IQ4_NL transfer | Graph precapture | `--suffix-draft` | Adaptive verification |
| --- | --- | --- | --- | --- |
| `base` | Off | Off | 0 | Off |
| `plain` | On | On | 0 | Off |
| `fixed` | On | On | 3, 8 or 16 | Off |
| `adaptive` | On | On | 3, 8 or 16 | On |

The default `--arm both` runs `base` and `adaptive`. Use `--arm all` for all
four in table order. The comparison of `plain` with `base` changes compact
transfer and precapture together. Compare `adaptive` with `fixed` to isolate
the adaptive policy.

Every configuration uses `--spec 2 --deterministic --adapt-every 0 --adapt-swaps 0`.
`--min-match` sets the minimum suffix match length, default 3. The native
suffix policy can extend the two-row request to four rows.
`--cache-slots` supplies the native
`--expert-cache` value for every configuration, default `auto`. The launcher
leaves the PCIe fraction to the engine.

## Read the results

Open `summary.json`. Each arm has its own requested `settings`, numeric
`passes`, `diagnostics` and per-prompt `metrics`. Check `profile_filled` for the
number of expert slots populated from the profile on each stage. A missing
reading is `null`. Compare those readings before attributing a difference to
the verify policy.

`diagnostics.linear` lists the linear widths requested for graph preparation.
It is `null` if the engine did not report a list. Check `fallback` separately
to see whether preparation ran out of memory. `diagnostics.max_T` records
one ceiling per active adaptive request in log order, with `null` for a
missing ceiling and an empty list if no active requests were reported.
The verifier can use fewer rows than this ceiling.

The medians exclude trial zero. `stable` compares all six token sequences
within an arm. `matches_base` checks the corresponding trials against the
current base when available. `matches_old` checks the copy task against
the [historical reference](../evidence/pilot.json). The script compares
the IDs in memory and retains a hash of each first output.

`valid` covers stability, agreement with a current base when present, and
the requested instrumentation. Check performance, historical agreement,
graph `fallback` and `zero_decode_graphs` separately. The latter is `null`
unless all 18 requests reported a graph count. A completed run that fails
the validity checks still writes its report and exits with code 1.

### Changes since the v0.11.19 tag

The tagged runner hashed the Python list representation of the first output,
including brackets and spaces. This revision computes `output_hash` using
the comma-separated ASCII format of `id_sha256` in
[windows-01119.json](windows-01119.json). Old runner hashes cannot be compared
directly with the published digests. This revision also retains `linear` and
`max_T` from native diagnostics. The changes affect the research runner,
its tests and this guide only. The tagged engine, published observations,
prompt IDs, timing rules and in-memory ID comparisons are unchanged.

### Limits of the follow-up runs

Automatic placement gave different cache counts in the pilot, 8,035 and
8,043 slots. Requesting 7,800 gave 8,314 filled slots in both arms on this
machine. A token-ID mismatch at three prompted an additional check at
eight. One dual-GPU result still differed at eight. We then tried sixteen,
above the longest observed math or prose match (nine). This suppresses
drafting on both of these prompts. These are post hoc exploratory comparisons.
Agreement on these prompts cannot guarantee matching IDs for other inputs,
models, builds or hardware.

## Inspect the Windows runs

From this directory, run `python analyze.py` to recompute the ratios and
exploratory sign tests from [the reduced observations](windows-01119.json).
The file includes the earlier mismatches. Each arm names its sequential
reference. The prefix `s` means one GPU and `d` means two. In the final
comparison `d3base` preceded `d3ada` and `s6ada` preceded `s6base`.
The order was fixed. Each prompt has six runs. The first warms the engine
and all six count toward ID agreement. Each output digest is SHA-256 of
the 64 decimal token IDs joined by commas in ASCII without a newline.
The digest represents a single repeated output per arm and prompt.

Each `decode_graphs` entry counts new verifier graphs in one request.
Each controller row records observations, the Q12 average, pauses, probes
and next width, in that order. Empty lists indicate missing instrumentation
or an inactive setting. The three prompts supply the three paired medians
in each test. Holm adjustment covers all eight comparisons. These fixed
inputs and post hoc settings cannot establish a general speedup.

The post-release analyzer also reports `min_repeat_ratio`. It divides
baseline time by candidate time for the same prompt and repeat index,
excluding warm-up, and takes the minimum. Both runs emitted 64 IDs.
This is a descriptive check on the slowest repeat. It does not add
independent samples to the sign test. In the final comparisons the
lowest ratio of prompt medians was 0.9823. The lowest individual ratio
was 0.9031, below 0.95. Neither threshold was tested on a final arm
with a nonzero, low acceptance rate on prose or math.

## CPU-only protocol tests

Run `py -3.12 -B -m unittest discover -v` in this directory. The tests use
a simulated line protocol and need no GPU or model files.
