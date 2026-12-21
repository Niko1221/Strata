"""Keep Hakua's local GGUF plans separate from ncx packs. All engine and download calls are mocked."""

import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from strata_cli.launch import modelstate, runner as R, settings as S
from strata_control import nemochonk_family as F


class HakuaNemoRoutes(unittest.TestCase):
    def runner(self, model, path=None, **choices):
        s = S.LaunchSettings(family="nemochonk", model=model, model_path=path, port=8123,
                             context=32768, **choices)
        return R.Runner(s, catalog=SimpleNamespace(src=ROOT))

    def test_saved_model_controls_placement_even_if_the_preset_changed(self):
        local = self.runner("local", "shard-directory").s
        pack = self.runner("Ultra", "model.strata").s
        self.assertTrue(S.is_nemochonk_gguf(local))
        self.assertFalse(S.is_nemochonk_gguf(pack))
        self.assertTrue(S.is_nemochonk_gguf(pack, {"args": ["--native", "mine.GGUF"]}))
        self.assertFalse(S.is_nemochonk_gguf(local, {"args": ["--model", "mine.strata", "--mmproj", "aux.gguf"]}))
        self.assertFalse(S.is_nemochonk_gguf(S.LaunchSettings(family="qwen38_dense", model="local")))

    def test_pack_checks_the_shape_component_and_gguf_checks_the_local_engine(self):
        with mock.patch.object(R.Runner, "warn_wsl_amd"), mock.patch.object(R.Runner, "multi_file", return_value=False), \
                mock.patch.object(R.Runner, "ensure_shape_engine") as shape, \
                mock.patch.object(F, "local_engine", return_value=ROOT / "engine" / "strata.exe") as local:
            self.runner("Compact", "mine.strata").ensure_engine()
            shape.assert_called_once_with(F.SHAPE)
            local.assert_not_called()
            self.runner("local", "shard-directory").ensure_engine()
            shape.assert_called_once_with(F.SHAPE)
            local.assert_called_once_with(ROOT / "engine")

    def test_gguf_does_not_inherit_pack_drafting_or_downloads(self):
        r = self.runner("local", "mine.gguf", mtp="on")
        self.assertEqual(r.drafting_plan_line(), "Drafting: off")
        with mock.patch.object(modelstate, "data_places", return_value=[]), \
                mock.patch.object(modelstate, "nemochonk_tokenizer_part", return_value=modelstate.Part("tokenizer", "files", 0.06)) as tok:
            state = modelstate.assess(r.catalog, "nemochonk", "local", rows=[], vision="gpu", model_path="mine.gguf")
            self.assertTrue(state.own_files)
            self.assertEqual(state.parts, [])
            tok.assert_not_called()
            state = modelstate.assess(r.catalog, "nemochonk", "Compact", rows=[], model_path="mine.strata")
            self.assertEqual([p.kind for p in state.parts], ["tokenizer"])
            tok.assert_called_once()

    def test_saved_gguf_preserves_placement_and_never_uses_pack_derivation(self):
        r = self.runner("local", "mine.gguf", extra={"--vram-experts": "12", "--print-placement": "on"})
        base = {"arch": "nemochonk", "exe": "strata.exe", "args": ["--model", "mine.gguf", "--ctx", "32768"]}
        with mock.patch.object(R, "read_config", side_effect=lambda p: base if p == Path("base.json") else None), \
                mock.patch.object(R, "launch_dir", return_value=Path("launch")), mock.patch.object(R, "write_private") as write, \
                mock.patch.object(r, "repair_hip_card"), mock.patch.object(R, "derive_config") as derive:
            r.build_config(Path("base.json"))
            derive.assert_not_called()
            words = write.call_args.args[1]["args"]
            self.assertEqual(words[:4], ["--model", "mine.gguf", "--ctx", "32768"])
            self.assertEqual(words[words.index("--vram-experts") + 1], "12")
            self.assertIn("--print-placement", words)

    def test_only_an_explicit_integrated_engine_can_preview_its_own_gguf(self):
        from strata_control import models
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {F.EXE_ENV: ""}):
            p = Path(tmp).resolve() / "mine.gguf"
            p.touch()
            with mock.patch.object(models, "nemochonk_files", return_value=[p]) as probe:
                for engine in ("", "strata-nemochonk.exe"):
                    if engine:
                        (p.parent / engine).touch()
                    os.environ[F.EXE_ENV] = str(p.parent / engine) if engine else ""
                    self.assertIsNone(models.plan_import(str(p))["candidate_selection"])
                    probe.assert_not_called()
                local = p.parent / "strata.exe"
                local.touch()
                os.environ[F.EXE_ENV] = str(local)
                plan = models.plan_import(str(p))
                self.assertEqual(plan["candidate_selection"]["model"], "local")
                self.assertEqual(plan["execution_compatibility"], "unverified")
                self.assertFalse(plan["would_write"])
                self.assertNotIn("setup_args_hint", plan["candidate_selection"])

    def test_pack_reaches_dmtp5_derivation(self):
        r = self.runner("Compact", "mine.strata", mtp="on")
        r._catalog = mock.Mock()
        base = {"arch": "nemochonk", "exe": "component:strata-nemochonk", "args": ["--model", "mine.strata"]}
        with mock.patch.object(R, "read_config", side_effect=lambda p: base if p == Path("base.json") else None), \
                mock.patch.object(R, "launch_dir", return_value=Path("launch")), mock.patch.object(R, "write_private") as write, \
                mock.patch.object(r, "repair_hip_card"), mock.patch.object(R, "read_user_defaults", return_value=({}, [])), \
                mock.patch.object(R, "cards_for_launch", return_value=[0]), mock.patch.object(S, "expert_skip_applies", return_value=False), \
                mock.patch.object(r, "nemochonk_dmtp5_default", return_value=False), \
                mock.patch.object(r, "nemochonk_drafts_here", return_value=False), \
                mock.patch.object(R, "derive_config", side_effect=StopIteration) as derive:
            with self.assertRaises(StopIteration):
                r.build_config(Path("base.json"))
            write.assert_not_called()
            self.assertFalse(derive.call_args.kwargs["dmtp5_allowed"])
            self.assertFalse(derive.call_args.kwargs["dmtp5_default"])


if __name__ == "__main__":
    unittest.main()
