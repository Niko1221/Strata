"""Verify the frozen run without measuring anything or writing to the archive."""

import hashlib
import json
from pathlib import Path
import runpy
import tempfile


ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT / "replication"
RAW_SHA256 = "f5b82d4ad4785dfc752c2c145fa75f0a95932be332f7c66e630010c1eaa979df"


def main():
    if not __debug__:
        raise RuntimeError("Do not use -O. The trajectory oracle uses assertions.")
    raw = ARCHIVE / "paired_raw.csv"
    if hashlib.sha256(raw.read_bytes()).hexdigest() != RAW_SHA256:
        raise ValueError("Frozen raw CSV digest mismatch. Preserve the original LF endings.")
    trajectory = runpy.run_path(str(ROOT / "recgen_replay.py"))
    for k in (1, 2, 4, 8, 16, 32):
        m = 255 // k
        full = trajectory["run"](k, check=True)
        partial = trajectory["run"](k, check=True, last_only=True)
        assert full[1:] == (k, 0, k * m * (m + 1) // 2, m), k
        assert partial[2:] == (m * (k - 1), m, m), k
    check = runpy.run_path(str(ROOT / "check_bounds.py"))
    result = check["run"]()
    assert result["trajectories"] == 28431 and result["updates"] == 85293
    # The per-period keys are integers in Python and strings in JSON.
    assert json.loads(json.dumps(result)) == json.loads((ARCHIVE / "bounds.json").read_bytes())
    replay = runpy.run_path(str(ROOT / "paired_replay.py"))
    replay["self_test"]()
    tables = replay["analyze"](replay["read_csv"](raw))
    with tempfile.TemporaryDirectory() as work:
        for name, rows in zip(("paired_results.csv", "period_results.csv"), tables, strict=True):
            target = Path(work) / name
            replay["write"](target, rows)
            if target.read_bytes() != (ARCHIVE / name).read_bytes():
                raise ValueError(f"Different analysis for {name}")
    print("Verified six periods, both negative controls, 85,293 updates and both tables.")


if __name__ == "__main__":
    main()
