# Qwen4 routed experts on Strata

Can selecting sixteen experts per token, with a correction for the extra
probability mass, improve both the answer and the time to deliver it?
The [upstream discussion](https://github.com/Niko1221/Strata/issues/9554)
tracks this question. The experiment is opt-in. None of the patches here
modify the installed engine, the checkpoint or the sampling top-k setting.

## What to compare

The stock router takes eight experts and divides by their probability sum.
The plain variant takes sixteen and divides by their sum. The corrected
variant takes sixteen and divides by the sum of the first eight. The
shared expert stays unchanged. See the [host patch](design-host/README.md)
and [CUDA checks](design-device/README.md) for the pinned source and flags.
The isolated router passed on an RTX 3080 (SM 86) and an RTX 5060 Ti
(SM 120a). [Separate CUDA checks](design-device/COMBINE.md) verified
synthetic sums including rank 16 on both cards. Each child process has
a [recorded response](design-device/probe-results.json).
The [analysis of the public totals](public-audit/REPORT-ja.md)
explains why paired answers, token counts and times are needed.

The [rank-16 counterexamples](rank16/README.md) keep the selected
experts and the denominator fixed when one contribution is muted.
The [paired analysis](statistics/README.md) distinguishes the synthetic
CUDA checks from the 18-task pilot and gives exact detection thresholds.

## Reproduce the checks

Use Python 3.12, Git and CMake. From the repository root run the first
command. Then run the remaining checks in the directories shown.

```sh
python -I -B research/moe-routing/design-host/validate.py .
cd research/moe-routing
python -B -S -X utf8 -m unittest test_plan
python -I -B statistics/test_paired_pilot.py
python -I -B statistics/paired_pilot.py
cd rank16
python -B -S -m unittest test_audit
cd ..
cd assessment
python -B -S -X utf8 -m unittest discover
cd ../oracle
python -B -S -X utf8 -m unittest discover
cd ../public-audit
python -B -S -X utf8 -m unittest discover
```

## Freeze a pilot

[The 18 tasks](tasks.json) probe short answers in Japanese, English and
Chinese. The plan uses one randomized block of three variants per task,
a 96-token cap and a shared seed. This small pilot does not measure general
reasoning quality or long-context accuracy. Use the same greedy decoder,
prompt template, disabled thinking, disabled lookup, placement and cache
settings throughout. Record the exact hardware and settings before
collecting answers. From this directory, substitute the five real paths
and both descriptions in the following command.

```sh
python -B make_plan.py --k8 STOCK --k16 PLAIN --k16_alpha CORRECTED --trunk TRUNK --ple PLE --hardware "hardware description" --settings "shared settings" --output plan.json
```

The command hashes the inputs and writes a new plan. It does not launch
the engine. See the [driver](assessment/driver/README.md) and
[grading protocol](assessment/README.md) for time boundaries, failure
handling and the paired tests. Synthetic records exercise the evaluator
only. No speedup or improvement in model quality follows from these tests.
