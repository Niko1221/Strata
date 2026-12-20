"""0.2.34 (GFX1150 / R9700-DEC): a start drops the STRATA_ATTN_LANECELL=1 an older setup wrote with its Radeon 780M / 890M switch set."""
from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import server  # noqa: E402

MARKS = dict(server.SETUP_IGPU_SWITCH_MARKS)


class LaneCellRetired(unittest.TestCase):
    def test_an_old_setup_set_starts_without_it(self):
        cfg = {"backend": "hip", "env": {**MARKS, "STRATA_ATTN_LANECELL": "1", "STRATA_IGPU_PROMPT_SET": "1"}}
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("STRATA_ATTN_LANECELL", None)
            env = server.child_env(cfg)
        self.assertNotIn("STRATA_ATTN_LANECELL", env)
        self.assertEqual(env["STRATA_IGPU_PROMPT_SET"], "1")            # the rest of the config's env is passed on
        self.assertEqual(env["STRATA_GDN_PP"], "2")

    def test_what_is_kept(self):
        env = {"STRATA_ATTN_LANECELL": "1"}
        self.assertFalse(server.setup_lanecell_dropped({"backend": "cuda", "env": {**MARKS, "STRATA_ATTN_LANECELL": "1"}}, dict(env), environ={}))   # another backend
        self.assertFalse(server.setup_lanecell_dropped({"backend": "hip", "env": {"STRATA_ATTN_LANECELL": "1"}}, dict(env), environ={}))            # the person's own entry (no setup set)
        self.assertFalse(server.setup_lanecell_dropped({"backend": "hip", "env": {**MARKS, "STRATA_ATTN_LANECELL": "0"}}, dict(env), environ={}))  # not a 1
        e = dict(env)
        self.assertFalse(server.setup_lanecell_dropped({"backend": "hip", "env": {**MARKS, "STRATA_ATTN_LANECELL": "1"}}, e, environ={"STRATA_ATTN_LANECELL": "1"}))
        self.assertEqual(e["STRATA_ATTN_LANECELL"], "1")                # the person's shell wins
        e = dict(env)
        self.assertTrue(server.setup_lanecell_dropped({"backend": "hip", "env": {**MARKS, "STRATA_ATTN_LANECELL": "1"}}, e, environ={}))
        self.assertNotIn("STRATA_ATTN_LANECELL", e)

    def test_the_marks_are_setups_set(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        import setup  # noqa: E402
        for table in (setup.GFX1103_SWITCHES, setup.GFX1150_SWITCHES):
            for k, v in MARKS.items():
                self.assertEqual(table.get(k), v, k)


if __name__ == "__main__":
    unittest.main()
