"""rc0235 QA: title_of() gave nothing for NemoChonk, so a line about its engine (strata components, doctor, update) read the geometry key `nemochonk`.  It is the model's own name now, from the one table
(shape_engine.PROGRAM_TITLES) that every lookup uses: title_of, label, shown, needs_newer_words, engine_component's plain name."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from strata_control import engine_component, nemochonk_family, shape_engine


class Title(unittest.TestCase):
    def test_the_name_is_the_familys(self):
        self.assertEqual(shape_engine.PROGRAM_TITLES[shape_engine.NEMOCHONK_SHAPE], nemochonk_family.MODEL_NAME)
        self.assertEqual(nemochonk_family.MODEL_NAME, "NemoChonk-Nano-95B-A7B")

    def test_title_of(self):
        self.assertEqual(shape_engine.title_of("nemochonk"), "NemoChonk-Nano-95B-A7B")
        self.assertEqual(shape_engine.title_of("q4_lite"), "Qwen4-35B-A3B")                 # unchanged
        self.assertIsNone(shape_engine.title_of("some_new_shape"))

    def test_every_lookup_agrees(self):
        self.assertEqual(shape_engine.label("nemochonk"), "NemoChonk-Nano-95B-A7B")
        self.assertEqual(shape_engine.shown("nemochonk", shape_engine.title_of("nemochonk")), "NemoChonk-Nano-95B-A7B")
        self.assertIn("NemoChonk-Nano-95B-A7B needs a newer engine", shape_engine.needs_newer_words("nemochonk"))
        self.assertEqual(shape_engine.label("nemochonk", "Mistral 5 Nano NemoChonk-Nano-95B-A7B"), "Mistral 5 Nano NemoChonk-Nano-95B-A7B")     # a feed title still wins
        for name in ("plain_name", "shape_label", "label"):
            fn = getattr(engine_component, name, None)
            if callable(fn):
                try:
                    self.assertEqual(fn("nemochonk"), "NemoChonk-Nano-95B-A7B")
                except TypeError:
                    pass


if __name__ == "__main__":
    unittest.main()
