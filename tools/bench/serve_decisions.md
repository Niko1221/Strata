# Which serving decisions changed?

Run the comparison on two existing TSV files, or generate them with the
optional serving probe as shown below. That example requires the probe
source and its adapter headers in the checkouts.

Use two local checkouts that contain the same serving adapters. Build the same
host fixture against both, so only the headers change. Run these commands from
the candidate checkout. Set `BASE` to the other checkout first.

```sh
run_dir=$(mktemp -d)
base_tree=$(git -C "$BASE" rev-parse 'HEAD^{tree}')
cand_tree=$(git rev-parse 'HEAD^{tree}')
c++ -std=c++20 -O0 -I"$BASE/engine/include" -I"$BASE/engine/src" \
  engine/tests/core/serve_decision_probe.cpp -o "$run_dir/before"
c++ -std=c++20 -O0 -Iengine/include -Iengine/src \
  engine/tests/core/serve_decision_probe.cpp -o "$run_dir/after"
"$run_dir/before" --git-tree "$base_tree" > "$run_dir/before.tsv"
"$run_dir/after" --git-tree "$cand_tree" > "$run_dir/after.tsv"
git diff --name-only "$base_tree" "$cand_tree" > "$run_dir/diff-files.txt"
python3 tools/bench/serve_decisions.py "$run_dir/before.tsv" "$run_dir/after.tsv" \
  --diff-list "$run_dir/diff-files.txt"
```

Each probe TSV starts with a versioned fail-closed header
(`# schema=strata-decision-table-v1\tgit_tree=<sha>\tprofile=<multi|stock>\taxes=path,requested`).
The multi profile exercises the available adapters and builder checks.
Use the stock profile to compare the basic serving paths. Compare matching
sets of path names, request counts and profiles. The probe uses synthetic
inputs without loading model weights or running GPU kernels.

`serve_decisions.py` fails closed on missing or mismatched headers, mismatched
axes/profiles, ragged rows, duplicate keys, or unaligned baseline/candidate
tables. It ALWAYS runs the exhaustive CPU comparison first and uses `requests`
only to focus expensive follow-up GPU runs:

- **Automatic exhaustive fallback (`selection_mode = "exhaustive_fallback"`):**
  Triggered automatically when exact witness search exceeds its budget (`>65,536`
  combinations), when `--diff-file` / `--diff-list` touches unmodeled kernel,
  numerical, or runtime files (`.cu`, `.hip`, `.metal`, `.dp.cpp`, `quant/`,
  `kernels/`, `prefill/`), when executable code changes produce zero L2 planning
  differences (flagging `cpu_unsettleable = true`, e.g., kernel-only changes),
  or when a touched domain is marked invalidated via `--invalidated-domain`.
- **Deterministic audit sampling and negative control:** When compressed
  selection is trusted (`selection_mode = "exact"`), `audit_requests` adds a
  deterministic SHA-256 keyed sample of `max(2, ceil(10%))` cases from `U \ S`
  to measure false negatives, and `negative_control` pins an unchanged case.

## Check PCIe eligibility on CPU

Run this example from a clean checkout that contains the optional PCIe
count test. Set `ROUTE_LOG` to a single-device `STRATA_ROUTE_DUMP` file.
The test writes only the rows. Record the tree used to compile them so the
replay tool can check the file format without accepting legacy inputs.

```sh
(
  set -eu
  : "${run_dir:?Create a temporary directory as shown above}"
  : "${ROUTE_LOG:?Set ROUTE_LOG to the route log}"
  test -z "$(git status --porcelain)" || { echo 'Use a clean checkout' >&2; exit 1; }
  tree=$(git rev-parse 'HEAD^{tree}')
  c++ -std=c++20 -O2 -Iengine/include engine/tests/core/pcie_decision_test.cpp \
    -o "$run_dir/pcie"
  "$run_dir/pcie" --dump > "$run_dir/rows"
  printf '# schema=strata-pcie-counts-v1\tgit_tree=%s\n' "$tree" > "$run_dir/counts"
  cat "$run_dir/rows" >> "$run_dir/counts"
  python3 tools/bench/decision_replay.py "$run_dir/counts" "$ROUTE_LOG"
)
```

The count test checks the fixed-share rule with and without the minimum-one option.
It does not predict adaptive choices. Here the selector keeps every pair of
settings with a different count on any observed input distinguishable.
It rejects missing inputs and falls back to all inputs automatically if exact
search exceeds its budget. Identical counts do not prove the same placement.

For separate diagnostic runs, set `STRATA_DISPATCH_DUMP` to a fresh file per
process. Each line holds the layer, token count and experts per token, followed
by a vertical bar and the expert ID and lane for each entry in token order.
Lane -2 means skipped, -1 CPU, 0 a device hit, 1 PCIe, and 2 peer or helper.
This records host assignments after staging checks. It cannot establish
device completion. Keep both dumps off for performance measurements.

## Replay the Flash-Next diagnostic

This reader is specific to the four-conversation, 48-layer calibration
experiment. It requires NumPy and the original local receipts. No scores,
weights or prompts are included in the checkout.

```sh
python3 tools/bench/flash_replay.py "$run_dir/counts" "$RECEIPTS"
```

The reader expects diagnostic folders 11 through 19, stock controls 22 and 23
and `capture.sha256`. Each diagnostic contains `route.log`, `windows.csv`,
`case.json`, `args.json`, `verified.json`, a trial JSONL and `capture.lgb`.
A matching `dispatch.log` is optional. A missing lane trace is reported explicitly.

The first changed position uses a zero-based score row. Prompt admissions
are separate. Four simultaneous decodes share a window. The reader compares
the eligible counts up to the first change or a mismatch in the observed
routing inputs. Later token and vector counts describe the outputs and carry
no attribution. The maximum ULP and absolute differences cover the first
changed vector only. Signed zeros compare at zero numerical distance while
their bytes differ. This diagnostic cannot qualify a numerical contract.

## Run the small tests

```sh
python3 -m unittest -v tools/test_decision_replay.py tools/test_serve_decisions.py tools/test_flash_replay.py
```
