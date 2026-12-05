"""tools/test_nix_plan_placement.py: nix/plan_placement.py (the plan the packaged Strata starts with)."""
import importlib.util
import json
import os
import pathlib
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
PLAN = ROOT / "nix" / "plan_placement.py"
TERMINAL = ROOT / "terminal"

# The model file the plan reads.  It is 11 GB and it is not in the repository: the tests that need it are
# skipped when it is not here (STRATA_MODEL_FILE says where it is).
MODEL_CANDIDATES = [
    os.environ.get("STRATA_MODEL_FILE", ""),
    "/home/x/Strata-data/models/inkling-2-mini/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf",
]
MODEL = next((pathlib.Path(one) for one in MODEL_CANDIDATES if one and pathlib.Path(one).is_file()),
             pathlib.Path(""))
needs_model = unittest.skipUnless(MODEL.is_file(), "the model file is not here")


def load():
    spec = importlib.util.spec_from_file_location("plan_placement", PLAN)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Config(unittest.TestCase):
    def setUp(self):
        self.plan = load()
        self.config = {"exe": "/nix/store/aaa-strata-inkling",
                       "args": ["--native", "/nix/store/bbb-source", "--max-context", "32768"],
                       "cwd": "__STATE__", "log": "__STATE__/strata.log", "port": 8080}

    def test_the_caps_go_into_the_arguments(self):
        planned = self.plan.with_plan(self.config, ["--vram-experts-gb", "0.00", "--ram-experts-gb", "12.69"],
                                      pathlib.Path("/state"))
        self.assertIn("--vram-experts-gb", planned["args"])
        self.assertEqual(planned["args"][planned["args"].index("--ram-experts-gb") + 1], "12.69")

    def test_the_state_folder_is_filled_in(self):
        planned = self.plan.with_plan(self.config, [], pathlib.Path("/state"))
        self.assertEqual(planned["cwd"], "/state")
        self.assertEqual(planned["log"], "/state/strata.log")

    def test_the_rest_of_the_config_is_kept(self):
        planned = self.plan.with_plan(self.config, [], pathlib.Path("/state"))
        self.assertEqual(planned["exe"], self.config["exe"])
        self.assertEqual(planned["port"], 8080)

    def test_the_model_of_the_config_is_found(self):
        self.assertEqual(self.plan.model_path(self.config), pathlib.Path("/nix/store/bbb-source"))

    def test_a_config_without_a_model_has_none(self):
        self.assertEqual(self.plan.model_path({"args": []}), pathlib.Path())


class Build(unittest.TestCase):
    def setUp(self):
        self.plan = load()

    @needs_model
    def test_a_known_file_names_its_build(self):
        self.assertEqual(self.plan.model_build(TERMINAL, MODEL), "GSQ-RCO-IQ3_S")

    def test_a_file_that_is_not_there_has_no_build(self):
        self.assertEqual(self.plan.model_build(TERMINAL, pathlib.Path("/models/does-not-exist.gguf")), "")

    @needs_model
    def test_a_renamed_file_is_still_recognized(self):
        with tempfile.TemporaryDirectory(prefix="plan-placement-") as folder:
            renamed = pathlib.Path(folder) / "some-other-name.gguf"
            renamed.symlink_to(MODEL)
            self.assertTrue(self.plan.model_build(TERMINAL, renamed))


class Flags(unittest.TestCase):
    def setUp(self):
        self.plan = load()

    @needs_model
    def test_the_plan_of_this_machine(self):
        flags = self.plan.plan_flags(TERMINAL, MODEL, 32768)
        self.assertEqual(flags[:2], ["--vram-experts-gb", "0.00"])
        self.assertEqual(flags[2], "--ram-experts-gb")

    def test_a_model_that_is_not_there_has_no_caps(self):
        self.assertEqual(self.plan.plan_flags(TERMINAL, pathlib.Path("/models/does-not-exist.gguf"), 32768), [])


class File(unittest.TestCase):
    def test_the_config_is_written(self):
        plan = load()
        with tempfile.TemporaryDirectory(prefix="plan-placement-") as folder:
            root = pathlib.Path(folder)
            template = root / "strata.json"
            template.write_text(json.dumps({"exe": "/nix/store/aaa", "args": ["--native", "/models/x.gguf"],
                                             "cwd": "__STATE__", "log": "__STATE__/strata.log"}), encoding="utf-8")
            out = root / "state" / "strata.json"
            self.assertEqual(plan.main([str(TERMINAL), str(template), str(out), str(root / "state")]), 0)
            written = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(written["cwd"], str(root / "state"))


if __name__ == "__main__":
    unittest.main()
