# Fixed-placement Qwen4 pilot

The question is whether a change of routed experts improves exact answers
and wall time on the same 18 short tasks. This folder provides the
collection code. It contains no model results. Run the
[original evaluator](../assessment/README.md) on the 54 measured records.

## What was fixed before measurement

The [protocol](protocol.json) preserves the task digest, template token IDs,
three arms, seed, one trial per task and arm, greedy generation, 96 emitted
tokens, 120 seconds per GEN, and the original grading and decision rules.
The template disables thinking. Both lookups and draft proposals must be
off. Each trial starts a fresh process. It receives a warmup capped at two
tokens, then the measured GEN, then QUIT. Wall time runs from sending the
measured GEN to receiving DONE. The per-step denominator includes any
emitted EOS. A response reaching the cap without EOS is truncated.

These changes from the earlier local runner are part of this exploratory
protocol and must be disclosed alongside results.

| Change | Reason and check |
| --- | --- |
| Target 6,944 physical expert slots in place of automatic capacity | Available VRAM could otherwise change the number placed on the GPU across trials. Check allocated and prefilled slot counts after READY. |
| Select one GPU using its full UUID | The engine's GPU flag overrides the environment. Resolve the requested index before launch, pass the same UUID to both, and verify the process reports logical device 0 with the configured model and compute capability. |
| Increase only the startup deadline from 160 to 300 seconds | Loading and filling the expert cache occurs before timing. The warmup and measured GEN still have separate 120-second deadlines. QUIT keeps its 25-second deadline. |
| Retain stderr and read DONE counters | The [driver patch](driver.patch) adds a startup check and records hits, lookups and RAM and file read counts when available. The runner checks the original source, patch and result by SHA-256 and applies the patch in a temporary directory. |
| Add a separate compatibility probe | A different input capped at one output token checks each executable once. A real EOS or a one-token length completion is allowed in this probe. No probe contributes to a score. |

### Why the cache argument is 6,436

The [pinned engine](https://github.com/Niko1221/Strata/blob/68d642db54d4e41054f74ff09d9d173dbcaa446d/engine/src/program/generate.cpp#L10359-L10393)
interprets an explicit count in units of the largest expert blob.
For this native pack, round each layer's blob size up to a multiple
of 256 bytes. Multiply the largest rounded size by 6,436. Walk the
ranked layer and expert pairs of the supplied STRP profile in order.
The projected capacity is the longest prefix whose rounded bytes fit
in that budget. [The checker](placement.py) requires this calculation
to yield 6,944 for the chosen inputs. It assumes no additional slot
guard or transcoding. The live engine can further limit the budget.

The startup check occurs before the warmup. It verifies the physical
capacity and profile fill, checks the normalization prefix banner in
each experimental executable and rejects the experimental banner for
the stock arm. Stable initial capacity and a common profile do not
guarantee identical expert accesses or later cache contents. The
runtime can borrow slots for prompts or adapt its cache. A banner
alone cannot establish the numerical correctness of a kernel.
Keep the [independent checks](../design-device/README.md) separate.

## Run

Use Python 3.12, Git and a trusted local checkout of the Terminal with
its tokenizer and template dependencies. Real collection also requires
psutil, nvidia-smi, a compatible CUDA runtime, the two GSQ model inputs,
a native 40-layer pack, a complete 40-by-256 STRP profile and the
[three matched builds](../design-host/README.md). Review the source,
build flags and executable digests independently. The runner records the
digests of the provided files and cannot determine their build history.

Copy [example.json](example.json) outside the checkout. Replace every
placeholder. Supply the Terminal directory containing `tools` and `serve`,
the CUDA `bin` directory, the pack, the trunk GGUF, the PLE GGUF, the profile
and all three executables by absolute path. Use exact device names and
compute capabilities. Set local benchmark environment values once and
list any local inference ports that must be idle. The script makes no
service changes. Keep this configuration and all run directories private.
These machine-specific inputs are required for an exact local replay.

From the repository root, set `$cfg` to your private JSON path and
`$probe` and `$study` to two separate, unused directories outside this
checkout. Their parents must already exist. The first two commands
do not query or run the GPU. The second reads your local inputs.

```powershell
py -3.12 -I -B -X utf8 research/moe-routing/fixed/test_fixed.py -v
py -3.12 -I -B -X utf8 research/moe-routing/fixed/run.py check --config "$cfg"
```

For the next two commands, use a quiet machine and an external resource
guard. The runner checks 16,384 MiB available RAM and 14,000 MiB free
GPU memory before each launch. It does not continuously monitor system
commit or free disk space. Run the compatibility check first and inspect
the three receipts. Keep the thermal and workload conditions stable.

```powershell
py -3.12 -I -B -X utf8 research/moe-routing/fixed/run.py preflight --config "$cfg" --results "$probe"
py -3.12 -I -B -X utf8 research/moe-routing/fixed/run.py run --config "$cfg" --results "$study"
```

The probe writes `compatibility.json` and `compatibility.jsonl`. Before
collection the study writes `plan.json`, including the frozen assignments
and local input digests. It appends to `runs.jsonl` once per attempted
trial. Both modes create a separate `private-stderr` directory. Preserve
any partial record and avoid rerunning cells. An error or timeout stops
the runner. Missing trials preclude analysis. With all 54 trials present,
a failure, truncation or empty output scores as incorrect and suppresses
all six timing tests. Use only the measured files for analysis.

```powershell
py -3.12 -I -B -X utf8 research/moe-routing/statistics/paired_pilot.py --plan "$study/plan.json" --runs "$study/runs.jsonl"
```

The [paired analysis](../statistics/README.md) distinguishes the primary
decision from supplementary randomization checks. Conditioning on the
original three six-task blocks and the third arm's slot leaves nine
binary swaps. Global sign reversal pairs each assignment with its
complement, so the two-sided absolute-statistic tail is at least
$2/512=1/256$. Ties can raise that minimum. The supplementary checks
do not change the frozen decision.
