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
py -3.12 -B run.py @inputs --out .\auto3 --arm all
py -3.12 -B run.py @inputs --out .\slots7800-3 --arm all --cache-slots 7800 --min-match 3
py -3.12 -B run.py @inputs --out .\slots7800-8 --arm all --cache-slots 7800 --min-match 8
py -3.12 -B run.py @inputs --out .\slots7800-16 --cache-slots 7800 --min-match 16
py -3.12 -B run.py @inputs --out .\split16 --layer-split 25 --gpu 0,1 --min-match 16
```

The default is one card at CUDA ordinal 0. For two cards, add
`--layer-split 25 --gpu 0,1` to each command and use new output directories.
Ordinals follow PCI bus order. Check that the requested cache fits the
selected hardware. The script does not stop other workloads.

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
suffix policy can extend the two-row request to four rows. Read the actual
graph widths and adaptive ceiling on stderr. `--cache-slots` supplies the native
`--expert-cache` value for every configuration, default `auto`. The launcher
leaves the PCIe fraction to the engine.

## Read the results

Open `summary.json`. Each arm has its own requested `settings`, numeric
`passes`, `diagnostics` and per-prompt `metrics`. Check `profile_filled` for the
number of expert slots populated from the profile on each stage. A missing
reading is `null`. Compare those readings before attributing a difference to
the verify policy.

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

## CPU-only protocol tests

Run `py -3.12 -B -m unittest discover -v` in this directory. The tests use
a simulated line protocol and need no GPU or model files.
