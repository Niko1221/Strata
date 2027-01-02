"""serve/test_has_vision.py: /health's "images" (Service.has_vision) follows the engine's own start arguments.

A Qwen4 GGUF start whose model name the start rules did not know took `--vision` out of the engine's arguments after the
picture reader had been made from the config's "vision" section: /health said images were on and every picture got
"this engine was started without --vision".  CPU only, no engine: has_vision runs on stand-ins."""
import sys
import types
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import server as S  # noqa: E402


def svc(engine, vision=object()):
    return types.SimpleNamespace(vision=vision, engine=engine, hy4=None, inkling=None, ling32=False)


def strata_engine(args):
    return types.SimpleNamespace(spawn=("/opt/strata/strata", list(args), None, None, {}, False, None))


class HasVision(unittest.TestCase):
    def test_reader_and_engine_with_vision(self):
        self.assertTrue(S.Service.has_vision(svc(strata_engine(["--serve", "--native", "m.gguf", "--vision"]))))

    def test_reader_but_engine_started_without_vision(self):
        self.assertFalse(S.Service.has_vision(svc(strata_engine(["--serve", "--native", "m.gguf"]))))

    def test_engine_without_start_arguments_keeps_the_config_word(self):
        self.assertTrue(S.Service.has_vision(svc(types.SimpleNamespace())))

    def test_no_reader(self):
        self.assertFalse(S.Service.has_vision(svc(strata_engine(["--serve", "--vision"]), vision=None)))

    def test_hy4_flash_pictures_accepts_vision_shard(self):
        reader = S.Hy4FlashPictures()
        self.assertTrue(S.Service.has_vision(svc(strata_engine(["--serve", "--vision-shard", "v.strata"]), vision=reader)))
        self.assertTrue(S.Service.has_vision(svc(strata_engine(["--serve", "--vision"]), vision=reader)))
        self.assertFalse(S.Service.has_vision(svc(strata_engine(["--serve", "--native", "m.gguf"]), vision=reader)))
        self.assertFalse(S.Service.has_vision(svc(strata_engine(["--serve", "--vision-shard", "v.strata"]))))


if __name__ == "__main__":
    unittest.main()
