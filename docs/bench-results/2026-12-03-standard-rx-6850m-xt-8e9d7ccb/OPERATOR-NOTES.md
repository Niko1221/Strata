# Operator notes for run `20261203T213147Z-8e9d7ccb`

Facts the runner could not record (`missing` in results.json), checked on the machine by the operator.
The generated `README.md`, `results.json`, `outputs.jsonl` and `engine-log-excerpt.txt` are unedited.

## Hardware

- GPU: AMD Radeon RX 6850M XT 12 GB (Navi 22, mobile, gfx1031). The runner reports only "AMD Radeon"; `lspci` at
  `0000:03:00.0` says `Navi 22 [Radeon RX 6700/6700 XT/6750 XT / 6800M/6850M XT] (rev c2)` and the engine start-up
  log prints `GPU 0: AMD Radeon RX 6800M (gfx1031)`: the mobile 6800M and 6850M XT share PCI ID `73df`, so no name
  rule tells them apart. The card's hwmon power cap is 140 W (`power1_cap`).
- The iGPU Radeon 680M (Rembrandt, gfx1036) is present and was not used.
- CPU: AMD Ryzen 9 6900HX, 16 threads. RAM: 60 GiB (the runner reports 61.0 GiB), shared with the iGPU.
- Model storage: Samsung Portable SSD T5 over USB. The engine reads the expert arena and the weights through the
  file cache from that disk, so expert streaming is bounded by the USB link, not by an internal NVMe.
- PCIe: 16.0 GT/s x16 in sysfs; the engine's own probe measured 14.1 GB/s host->device and set `pcie_frac 0.39`
  (default 0.55).

## Software

- Ubuntu 26.04.1 LTS, kernel 7.0.0-44-generic, in-kernel `amdgpu`.
- Source checkout of Strata, run as `python terminal/strata.py`, commit
  `03bb4f48bad58361bd44a3a5b360fa20ab0de6a8`. Engine 0.1.72, HIP, `archs=[gfx1031]`, source
  `bd0449482be607d7` (`terminal/engine/BUILD.json`).
- No system ROCm (`/opt/rocm` is absent). The engine runs on the `gfx103X-all` wheels `7.13.0a20260515` inside the
  terminal virtual environment (`rocm-sdk-libraries-gfx103X-all`); that is why the generated README says
  "runtime: not measured" and "drivers: not measured".

## How this run was made

- Command: `python terminal/strata.py bench run --profile <abs path>/terminal/strata-iq3_s.json`
  (the runner started the engine itself, from a freshly loaded model), with `--track-notes`, `--build-options`
  and `--background` as quoted in the generated README.
- Setup selected gfx1031 by itself: no architecture pinning and no name-mapping workaround were used.
- Engine log: `engine-log-excerpt.txt` in this folder (the runner started the engine and captured the whole log;
  it is named .txt because the repository ignores `*.log`).

## Two labels the runner got wrong for this checkout

- **Strata commit:** the runner reads the commit from `<package root>/.git` or `<package root>/COMMIT`
  (`terminal/strata_cli/bench_facts.py`, `git_commit`). In a source checkout `.git` is at the repository root, one
  level above the `terminal/` package, so the first attempt was marked `nonconforming` ("the Strata commit is
  unknown"). For this run a `COMMIT` file carrying the real `git rev-parse HEAD` was placed in `terminal/` and
  removed afterwards, as a release archive carries it. The commit above is verifiable with `git log`.
- **Build kind:** the same rule makes `build_kind` say "release build" although this is a source build; the engine's
  `BUILD.json` records `"source": "local-hip"`.

The first attempt (`20261203T211629Z-1dfdd78a`) produced the same numbers and is not part of this report; it was
marked `nonconforming` only for the commit reason above.

## Limits

- One card, one model, one quantization, one OS; no Windows run, no second machine, no repeat on another day.
- This is a laptop: the power cap above is the card's cap as exposed by hwmon; the actual running profile and clock
  behaviour were not recorded.
- Vision was enabled but ran on the CPU; GPU vision was not exercised.
- Performance requests reached the 512-token output cap while still reasoning (thinking on, the model card's
  sampling), so `first_answer_s` is absent for most of them; this is the protocol's behaviour, not a failure.
- The 4K and 16K prompts reuse the shared template prefix only; the expert cache stays warm between requests (see
  the generated README's limitations). A cold-cache number was not measured.
