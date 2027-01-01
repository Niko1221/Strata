import tempfile
import unittest
from pathlib import Path

from serve.spill_identity import KEY, configure


class Identity(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root = Path(root.name)
        self.template = self.root / "fallback"
        for name in ("vocab.json", "merges.txt", "token_type.json", "fallback"):
            (self.root / name).write_text(name)
        self.cfg = {"tokenizer": root.name, "args": ["--conversation-spill-dir", "dir"]}

    def identity(self, **extra):
        env = {KEY: "f" * 64, **extra}
        configure(self.cfg, env, self.template)
        return env.get(KEY)

    def test_content_not_paths_or_budget(self):
        first = self.identity()
        self.assertRegex(first, "^[0-9a-f]{64}$")
        self.assertNotEqual(first, "f" * 64)
        self.cfg["user_args"] = ["--conversation-spill-mib", "512", "--conversation-spill-dir", "elsewhere"]
        self.assertEqual(first, self.identity())
        self.assertNotEqual(first, self.identity(STRATA_QSA_SPLIT_ATTN="1"))
        for name in ("vocab.json", "merges.txt", "token_type.json", "fallback"):
            f = self.root / name
            f.write_text("different")
            self.assertNotEqual(first, self.identity(), name)
            f.write_text(name)
        (self.root / "chat_template.jinja").write_text("override")
        self.assertNotEqual(first, self.identity())

    def test_disabled_and_missing_inputs(self):
        self.cfg["user_args"] = ["--conversation-spill-mib", "0"]
        self.assertIsNone(self.identity())
        self.cfg.pop("user_args")
        (self.root / "vocab.json").unlink()
        self.assertIsNone(self.identity())

    def test_projector(self):
        p = self.root / "test-projection"
        self.cfg["vision"] = {"mmproj": str(p)}
        self.assertIsNone(self.identity())
        p.write_bytes(b"first")
        first = self.identity()
        p.write_bytes(b"other")
        self.assertNotEqual(first, self.identity())

    def test_inferred_directory_and_zero_budgets(self):
        self.cfg["args"] = ["--pack", "data/packs/one/"]
        self.assertIsNotNone(self.identity())
        for name in ("cache", "spill"):
            self.cfg["user_args"] = [f"--conversation-{name}-mib", "0"]
            self.assertIsNone(self.identity())
        self.cfg["user_args"] = []
        self.cfg["args"] = ["--pack", "nonstandard/one"]
        self.assertIsNone(self.identity())

    def test_reader_uses_model_working_directory_and_preprocessing(self):
        self.cfg["cwd"] = str(self.root)
        self.cfg["vision"] = {"mmproj": "projector", "max_tokens": 384}
        (self.root / "projector").write_bytes(b"projection")
        identity = self.identity()
        self.assertIsNotNone(identity)
        self.cfg["vision"]["max_tokens"] = 768
        self.assertNotEqual(identity, self.identity())

    def test_child_uses_the_merged_split_and_drops_an_inherited_identity(self):
        from serve.server import child_env, engine_args

        split = ["--layer-split", "24", "--split-device", "0"]
        self.cfg.update(gpu=[0], env={KEY: "f" * 64})
        self.assertIsNone(child_env(self.cfg).get(KEY))
        self.cfg["user_args"] = split
        self.assertIn("--layer-split", engine_args(self.cfg, announce=False))
        digest = child_env(self.cfg)[KEY]
        self.assertNotEqual(digest, "f" * 64)
        self.cfg["args"].extend(split)
        self.cfg["user_args"] = []
        self.assertEqual(child_env(self.cfg)[KEY], digest)
        self.cfg["user_args"] = ["--conversation-spill-mib", "0"]
        self.assertIsNone(child_env(self.cfg).get(KEY))
        self.cfg.update(gpu=[0, 1], args=["--pack", "data/packs/local"], user_args=[])
        self.assertEqual(child_env(self.cfg)[KEY], digest)
