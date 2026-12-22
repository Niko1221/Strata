"""serve can start for a NemoChonk model folder that has ONLY Mistral's native tekken.json (the original safetensors folder: params.json + tekken.json): tools/nemochonk_tokenizer.convert_tekken
derives the directory serve reads (vocab.json, merges.txt, token_type.json, tokenizer.json, chat_template.jinja) from the ranks alone, and serve/server._ensure_shape_tokenizer builds it.

The merges are recovered with our own code from tiktoken's ranks: for each token the two pieces its bytes fall into when only tokens of LOWER rank are merged.  With the real files this is the
pack's own tokenizer.json, merge for merge (260,888 of them, same order) and the same ids as mistral_common on 5,457 strings (2,259,778 tokens, 0 mismatches: checked by hand, and again here
over the corpus of test_nemochonk_tokenizer.py when the real files are there).  A synthetic tekken.json in the real layout stands in everywhere else.  merges.txt never has a blank line, and the
readers skip one."""
from __future__ import annotations

import base64
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

TERMINAL = Path(__file__).resolve().parents[1]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))
if str(TERMINAL / "tools") not in sys.path:
    sys.path.insert(0, str(TERMINAL / "tools"))

import nemochonk_tokenizer as NT
import strata_tokenizer as ST
from serve import test_nemochonk_tokenizer as TT

REAL_TEKKEN = TT.TEKKEN
REAL_HF = TT.HF_JSON
BUNDLED = TERMINAL / "data" / "nemochonk-chat_template.jinja"
PINNED = "e4e23e1b23855c04f60e1b70371cf91e6d1f925e7e720b816a5df4ec5bcbf093"
WORDS = [b"he", b"ll", b"hell", b"hello", b" w", b"or", b" wor", b"ld", b" world", b"in", b"ing", b"ing ", b"\xc3\xa9", b"\xe4\xbd", b"\xe4\xbd\xa0"]


def synthetic_tekken() -> dict:
    """tekken.json in the real layout with 256 byte tokens and a few merges (every multi-byte token splits into two earlier ones), 1000 control tokens, the real split pattern."""
    toks = [bytes([b]) for b in range(256)] + WORDS
    names = {0: "<unk>", 1: "<s>", 2: "</s>", 3: "[INST]", 4: "[/INST]", 9: "[TOOL_CALLS]", 32: "[ARGS]", 34: "[THINK]", 35: "[/THINK]"}
    return {"config": {"pattern": ST.NEMOCHONK_PATTERN, "num_vocab_tokens": 1000 + len(toks), "default_vocab_size": 1000 + len(toks), "default_num_special_tokens": 1000, "version": "v15"},
            "vocab": [{"rank": r, "token_bytes": base64.b64encode(b).decode(), "token_str": b.decode("utf-8", "replace")} for r, b in enumerate(toks)],
            "special_tokens": [{"rank": r, "token_str": n, "is_control": True} for r, n in sorted(names.items())]}


def tiktoken_of(d: dict):
    try:
        import tiktoken
    except ImportError:                                  # the Linux runners' venv has no tiktoken: the reference is optional
        raise unittest.SkipTest("tiktoken is not installed") from None
    ranks = {base64.b64decode(v["token_bytes"]): v["rank"] for v in d["vocab"]}
    enc = tiktoken.Encoding("tekken-test", pat_str=d["config"]["pattern"], mergeable_ranks=ranks, special_tokens={})
    return lambda s: [1000 + r for r in enc.encode_ordinary(s)]


SAMPLES = ["hello world", " the world in the world", "hell", "hello hello hello", "he llo", "café 你好", "ing the ring", "x = 12345\n\n  y", "[INST]hi[/INST]", ""]


class SyntheticTekken(unittest.TestCase):
    def test_tables_ids_names_types_and_merges(self):
        d = synthetic_tekken()
        tokens, merges, types = NT.tekken_tables(d)
        self.assertEqual(len(tokens), 1000 + 256 + len(WORDS))
        self.assertEqual((tokens[0], tokens[1], tokens[2], tokens[34], tokens[35], tokens[999], tokens[20]), ("<unk>", "<s>", "</s>", "[THINK]", "[/THINK]", "<SPECIAL_999>", "<SPECIAL_20>"))
        self.assertEqual((types[1], types[34], types[20], types[1000]), (3, 3, 1, 1))       # control tokens 3, the unused slots and the vocabulary 1
        b2u = ST.BYTE_TO_UNICODE
        self.assertEqual(tokens[1000 + ord("h")], b2u[ord("h")])
        self.assertEqual(len(merges), len(WORDS))                                            # one merge per multi-byte token
        self.assertEqual(merges[WORDS.index(b"hello")], f"{b2u[ord('h')]}{b2u[ord('e')]}{b2u[ord('l')]}{b2u[ord('l')]} {b2u[ord('o')]}")      # hello = hell + o
        self.assertFalse([m for m in merges if not m or m.startswith(" ")])

    def test_the_converted_directory_encodes_like_tiktoken_and_has_no_blank_merge(self):
        d = synthetic_tekken()
        ref = tiktoken_of(d)
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            cfg = NT.convert_tekken(d, td)
            self.assertEqual((cfg["pre"], cfg["vocab_size"], cfg["special_ids"]), ("nemochonk", 1000 + 256 + len(WORDS), {"bos": 1, "eos": 2, "pad": 11}))
            text = (Path(td) / "merges.txt").read_text(encoding="utf-8")
            self.assertNotIn("\n\n", text)
            self.assertFalse(text.startswith("\n") or text.endswith("\n"))
            self.assertTrue(all(line for line in text.split("\n")))
            self.assertEqual(hashlib.sha256((Path(td) / "chat_template.jinja").read_bytes()).hexdigest(), PINNED)          # no template given: the pack's own, bundled
            tok = NT.load_dir(td)
            for s in SAMPLES:
                self.assertEqual(tok.encode(s, parse_special=False), ref(s), s)
            self.assertEqual(tok.encode("[INST]hi[/INST]", parse_special=True)[0], 3)

    def test_a_template_beside_the_tekken_is_used(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            NT.convert_tekken(synthetic_tekken(), td, "{{ bos_token }}custom")
            self.assertEqual((Path(td) / "chat_template.jinja").read_text(encoding="utf-8"), "{{ bos_token }}custom")

    def test_a_tekken_with_another_split_or_a_hole_is_refused(self):
        d = synthetic_tekken()
        d["config"]["pattern"] = ST.QWEN35_PATTERN
        with self.assertRaises(NT.NotNemochonkTokenizer):
            NT.tekken_tables(d)
        d = synthetic_tekken()
        del d["vocab"][5]
        with self.assertRaises(NT.NotNemochonkTokenizer):
            NT.tekken_tables(d)
        d = synthetic_tekken()
        d["vocab"].append({"rank": len(d["vocab"]), "token_bytes": base64.b64encode(b"\xff\xfe\xfd").decode(), "token_str": "?"})      # cannot be made from lower tokens
        d["vocab"][-1]["token_bytes"] = base64.b64encode(bytes([0xfa, 0xfb])).decode()
        NT.tekken_tables(d)                                                                 # two single bytes: fine
        d["vocab"].append({"rank": len(d["vocab"]), "token_bytes": base64.b64encode(b"he" + b"\xfa\xfb\xfa").decode(), "token_str": "?"})
        with self.assertRaises(NT.NotNemochonkTokenizer):
            NT.tekken_tables(d)

    def test_never_over_the_packs_own_hugging_face_file(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            (Path(td) / "tokenizer.json").write_text(json.dumps({"model": {"type": "BPE"}}), encoding="utf-8")
            with self.assertRaises(NT.NotNemochonkTokenizer):
                NT.convert_tekken(synthetic_tekken(), td)

    def test_the_reader_skips_a_blank_line(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            NT.convert_tekken(synthetic_tekken(), td)
            m = Path(td) / "merges.txt"
            m.write_text("\n" + m.read_text(encoding="utf-8").replace("\n", "\n\n") + "\n", encoding="utf-8")
            tok = NT.load_dir(td)
            self.assertEqual(tok.encode("hello", parse_special=False), tiktoken_of(synthetic_tekken())("hello"))


class ServeBuildsIt(unittest.TestCase):
    """_ensure_shape_tokenizer for a NemoChonk config whose model is the original folder."""

    def run_ensure(self, folder: Path, tpath: Path, model: Path | None = None):
        from serve import server
        cfg = {"arch": "nemochonk", "exe": "component:strata-nemochonk", "args": ["--model", str(model or folder)], "cwd": str(folder.parent)}
        return server._ensure_shape_tokenizer(cfg, tpath)

    def test_a_folder_with_only_tekken_json(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            folder = Path(td) / "NemoChonk-Nano-95B-A7B-Preview"
            folder.mkdir()
            (folder / "params.json").write_text("{}", encoding="utf-8")
            (folder / "tekken.json").write_text(json.dumps(synthetic_tekken()), encoding="utf-8")
            tpath = Path(td) / "tok"
            self.assertTrue(self.run_ensure(folder, tpath))
            self.assertTrue((tpath / "vocab.json").is_file())
            self.assertTrue(all(line for line in (tpath / "merges.txt").read_text(encoding="utf-8").split("\n")))
            self.assertEqual(hashlib.sha256((tpath / "chat_template.jinja").read_bytes()).hexdigest(), PINNED)
            self.assertEqual(NT.load_dir(tpath).encode("hello world", parse_special=False), tiktoken_of(synthetic_tekken())("hello world"))

    def test_the_tekken_in_a_tokenizer_subfolder_and_the_folders_own_template(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            folder = Path(td) / "NemoChonk-Nano-95B-A7B-Preview"
            (folder / "tokenizer").mkdir(parents=True)
            (folder / "tokenizer" / "tekken.json").write_text(json.dumps(synthetic_tekken()), encoding="utf-8")
            (folder / "tokenizer" / "chat_template.jinja").write_text("{{ bos_token }}mine", encoding="utf-8")
            tpath = Path(td) / "tok"
            self.assertTrue(self.run_ensure(folder, tpath))
            self.assertEqual((tpath / "chat_template.jinja").read_text(encoding="utf-8"), "{{ bos_token }}mine")

    def test_an_own_pack_folder_and_strata_s_tokenizer_beside_serve_s_folder(self):
        # --model-path: the pack sits in the person's folder (no tokenizer there); setup fetched tokenizer/ into Strata's own models/nemochonk, and serve's folder is its sibling tokenizer-serve
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            own = Path(td) / "predl"
            own.mkdir()
            pack = own / "NemoChonk-Nano-95B-A7B-Compact.strata"
            pack.write_bytes(b"STRATA\x00\x01")
            store = Path(td) / "models" / "nemochonk"
            (store / "tokenizer").mkdir(parents=True)
            (store / "tokenizer" / "tekken.json").write_text(json.dumps(synthetic_tekken()), encoding="utf-8")
            tpath = store / "tokenizer-serve"
            self.assertTrue(self.run_ensure(own, tpath, model=pack))
            self.assertTrue((tpath / "vocab.json").is_file())

    def test_a_pack_next_to_a_tekken_json(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            folder = Path(td) / "models"
            folder.mkdir()
            pack = folder / "NemoChonk-Nano-95B-A7B-Ultra.strata"
            pack.write_bytes(b"STRATA\x00\x01")
            (folder / "tekken.json").write_text(json.dumps(synthetic_tekken()), encoding="utf-8")
            tpath = Path(td) / "tok"
            self.assertTrue(self.run_ensure(folder, tpath, model=pack))
            self.assertTrue((tpath / "vocab.json").is_file())

    def test_the_packs_hugging_face_tokenizer_is_preferred_when_it_is_there(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            folder = Path(td) / "NemoChonk-Nano-95B-A7B-Preview"
            (folder / "tokenizer").mkdir(parents=True)
            (folder / "tokenizer" / "tokenizer.json").write_text(json.dumps(TT.ConvertTest().tiny()), encoding="utf-8")
            (folder / "tokenizer" / "chat_template.jinja").write_text("{{ bos_token }}hf", encoding="utf-8")
            (folder / "tekken.json").write_text(json.dumps(synthetic_tekken()), encoding="utf-8")
            tpath = Path(td) / "tok"
            self.assertTrue(self.run_ensure(folder, tpath))
            self.assertIn("tokenizer/tokenizer.json", json.loads((tpath / "tokenizer.json").read_text(encoding="utf-8"))["source"])
            self.assertEqual((tpath / "chat_template.jinja").read_text(encoding="utf-8"), "{{ bos_token }}hf")

    def test_a_folder_with_no_tokenizer_at_all_is_not_made_up(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            folder = Path(td) / "NemoChonk-Nano-95B-A7B-Preview"
            folder.mkdir()
            self.assertFalse(self.run_ensure(folder, Path(td) / "tok"))


@unittest.skipUnless(REAL_TEKKEN, "the model's real tekken.json is not here (set NEMOCHONK_TEKKEN)")
class RealTekken(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import tiktoken  # noqa: F401
        except ImportError:
            raise unittest.SkipTest("tiktoken is not installed")
        cls.tokens, cls.merges, cls.types = NT.tekken_tables(REAL_TEKKEN)

    def test_the_sizes(self):
        self.assertEqual((len(self.tokens), len(self.merges)), (262144, 260888))

    @unittest.skipUnless(REAL_HF, "the pack's tokenizer.json is not here")
    def test_the_packs_own_tokenizer_json_merge_for_merge(self):
        hf_tokens, hf_merges, hf_types = NT._tables(json.loads(REAL_HF.read_text(encoding="utf-8")))
        self.assertEqual(self.tokens, hf_tokens)
        self.assertEqual(self.types, hf_types)
        self.assertEqual(self.merges, hf_merges)                                           # the same list, in the same order

    def test_ids_equal_tiktoken_over_the_corpus(self):
        tok = ST.Tokenizer(self.tokens, self.merges, self.types, "nemochonk", {"bos": 1, "eos": 2, "pad": 11})
        ref = TT.tiktoken_reference()
        bad = [s[:60] for s in TT.CORPUS + TT._more_texts() if tok.encode(s, parse_special=False) != ref(s)]
        self.assertEqual(bad, [])

    def test_the_whole_folder_route(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            folder = Path(td) / "NemoChonk-Nano-95B-A7B-Preview"
            folder.mkdir()
            (folder / "tekken.json").write_bytes(Path(REAL_TEKKEN).read_bytes())
            self.assertTrue(ServeBuildsIt().run_ensure(folder, Path(td) / "tok"))
            tok = NT.load_dir(Path(td) / "tok")
            ref = TT.tiktoken_reference()
            for s in TT.CORPUS[:15]:
                self.assertEqual(tok.encode(s, parse_special=False), ref(s))
            text = (Path(td) / "tok" / "merges.txt").read_text(encoding="utf-8")
            self.assertEqual(len(text.split("\n")), 260888)
            self.assertNotIn("\n\n", text)


if __name__ == "__main__":
    unittest.main()
