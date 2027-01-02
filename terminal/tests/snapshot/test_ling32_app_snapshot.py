"""The config snapshot of Ling-3.2-Air in the app: for every machine class, what the app's Load (the host's own createNativeControl, in Node: tests/snapshot/app_driver.mjs) hands
to Control as the run config for the installed Ling model, plain and from the Models screen.  Own golden files (golden_ling32/<machine>.json): the Qwen golden files are not touched.

Only the host's side is recorded.  The engine's own argument list is not (serve asks the engine program itself what it can do, and the snapshot's engine is a text stub).
Write the golden files after an intended change with STRATA_SNAPSHOT_UPDATE=1 and review the diff.  STRATA_SNAPSHOT_SKIP_APP=1 skips these by name when Node is not installed."""

from __future__ import annotations

import difflib
import json
import os
import shutil
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.snapshot.driver import drive_app  # noqa: E402
from tests.snapshot.generate import dump  # noqa: E402
from tests.snapshot.matrix import MACHINES, ModelSet, machine as get_machine  # noqa: E402
from tests.snapshot.normalize import normalize  # noqa: E402
from tests.snapshot.world import World  # noqa: E402

GOLDEN = Path(__file__).resolve().parent / "golden_ling32"
LING = ModelSet("ling_sq96", "ling-3.2-air", "SQ-96", "ling-3.2-air-sq-96", ("Ling-3.2-Air-SQ-96.strata", "Ling-3.2-Air-Vision.strata", "Ling-3.2-Air-MTP.strata"))
UPDATE = os.environ.get("STRATA_SNAPSHOT_UPDATE") == "1"
SKIP_APP = os.environ.get("STRATA_SNAPSHOT_SKIP_APP") == "1"


#: entry -> the extra words of the Load (what the Models screen would pass): a plain Load, and one with the Draft layer (MTP) switched off in the settings
ENTRIES = {"app_plain": None, "app_mtp_off": {"values": {"mtp": False}}}


def drive(machine_key: str, entry: str) -> dict:
    world = World(get_machine(machine_key), LING).build()
    try:
        extra = ENTRIES[entry]
        with mock.patch.dict(os.environ, {"STRATA_SNAPSHOT_APP_ARGS": json.dumps(extra)} if extra else {}):
            rec = drive_app(world, "plain", engine=False)
        if entry != "app_plain":
            rec["entry"] = entry
        return normalize(rec, world)
    finally:
        world.close()


class LingAppSnapshot(unittest.TestCase):
    maxDiff = None

    def check(self, machine_key: str) -> None:
        if SKIP_APP:
            print(f"SKIPPED (STRATA_SNAPSHOT_SKIP_APP=1): ling32/{machine_key}")
            return
        if not shutil.which(os.environ.get("STRATA_SNAPSHOT_NODE") or "node"):
            self.fail("node is not installed (install Node 24, or set STRATA_SNAPSHOT_SKIP_APP=1 to skip by name)")
        path = GOLDEN / f"{machine_key}.json"
        got = {"machine": machine_key, "set": LING.key, "entries": {e: drive(machine_key, e) for e in ENTRIES}}
        for entry, rec in got["entries"].items():
            self.assertNotIn("failed", rec, f"{machine_key}/{entry} could not be driven: {rec.get('failed')}")
            self.assertIsNotNone(rec.get("config_file"), f"{machine_key}/{entry}: the Load saved no run config")
        if UPDATE:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(dump(got), encoding="utf-8", newline="\n")
            return
        self.assertTrue(path.is_file(), f"no golden file {path}: run with STRATA_SNAPSHOT_UPDATE=1 and review the new file")
        want = json.loads(path.read_text(encoding="utf-8"))
        if want != got:
            a, b = json.dumps(want, indent=1, ensure_ascii=False).splitlines(), json.dumps(got, indent=1, ensure_ascii=False).splitlines()
            self.fail(f"\n{machine_key}: what the app's Load hands over for Ling changed.\n" + "\n".join(list(difflib.unified_diff(a, b, "golden", "now", lineterm="", n=2))[:120]))

    def test_every_golden_file_belongs_to_a_machine_class(self):
        have = {p.stem for p in GOLDEN.glob("*.json")}
        self.assertEqual(sorted(have - {m.key for m in MACHINES}), [])

    def test_ling_run_config_keeps_its_own_keys_and_none_of_the_flash_next_options(self):
        # the property behind every golden file, checked on one machine without Node's help: the stand-in is what setup writes, and the host must not add to it
        world = World(get_machine("nv_resident"), LING).build()
        try:
            cfg = world.base_config()
        finally:
            world.close()
        self.assertEqual((cfg["arch"], cfg["thinking"], cfg["drafting"]), ("ling32", "off", "off"))
        self.assertIn("ling32_mtp", cfg)
        for flag in ("--vram-reserve-mib", "--pool-workers", "--resident-budget-gib", "--batch", "--kv", "--pack"):
            self.assertNotIn(flag, cfg["args"])


def _add(machine_key: str) -> None:
    def test(self):
        self.check(machine_key)
    test.__name__ = f"test_ling32_{machine_key}"
    setattr(LingAppSnapshot, test.__name__, test)


for _m in MACHINES:
    _add(_m.key)

if __name__ == "__main__":
    unittest.main()
