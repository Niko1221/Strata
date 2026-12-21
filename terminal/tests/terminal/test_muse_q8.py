"""Muse Q8_0 routing checks. No model contents, CUDA, real tokenizer or child processes."""
import argparse
from contextlib import redirect_stdout, redirect_stderr
from io import StringIO
import json
import os
from pathlib import Path
import sys
import struct
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from strata_cli import muse_bench as bench, muse_chat as chat


KEY = "moe4-q8_0"
# The test source itself stands in for a renamed path. GGUFFile is always mocked.
NAME = str(Path(__file__).absolute())
BUS = "0000:04:00.0,0000:01:00.0"
ENV = {
    "STRATA_MUSE_ENGINE": NAME, "STRATA_MUSE_MOE4_Q8_0": NAME,
    "STRATA_MUSE_MOE4": str(Path(NAME).with_name("ordinary-q4.gguf")),
    "STRATA_MUSE_QSA_INDEX": "shared-muse.qsa", "STRATA_MUSE_GPUS": BUS,
    "STRATA_MUSE_RAM_BUDGET_MIB": "16384", "STRATA_MUSE_VRAM_BUDGET_MIB": "8192",
}
SAMPLE = "READY 128 stop\nT 27\nT 157938\nT 1165\nT 82\nDONE 4 2 1594.4 2179.9 length\n"


def header(code=8):
    return SimpleNamespace(
        metadata={"tokenizer.chat_template": "template", "tokenizer.ggml.bos_token_id": 42},
        tensors=[SimpleNamespace(name=f"blk.0.ffn_{part}_exps.weight", type_id=code) for part in ("gate", "up")])


def args(module, *extra):
    return module.configure(argparse.ArgumentParser()).parse_args(list(extra))


class MuseQ8Tests(unittest.TestCase):
    def setUp(self):
        # Preserve the caller's temporary-directory and Windows runtime setup.
        clean = {k:v for k,v in os.environ.items() if not k.startswith("STRATA_MUSE_")}
        env = patch.dict(os.environ, {**clean, **ENV}, clear=True)
        env.start()
        self.addCleanup(env.stop)

    def flag(self, command, name):
        self.assertEqual(command.count(name), 1, name)
        return command[command.index(name) + 1]

    def check_common(self, command):
        self.assertEqual(self.flag(command, "--model"), str(Path(NAME).resolve()))
        self.assertEqual(self.flag(command, "--gpus"), BUS)
        self.assertEqual(self.flag(command, "--ram-budget-mib"), "16384")
        self.assertEqual(self.flag(command, "--vram-budget-mib"), "8192")
        self.assertEqual(self.flag(command, "--qsa-index"), ENV["STRATA_MUSE_QSA_INDEX"])
        self.assertNotIn("--julietta-layer0", command)
        self.assertNotIn("--julietta-draft", command)

    def test_benchmark_raw_path_and_preset_keep_order_and_share_qsa(self):
        reader = SimpleNamespace(GGUFFile=Mock(return_value=header()))
        with patch.dict(sys.modules, {"gguf_reader": reader}), patch.object(bench.subprocess, "run") as launch:
            launch.return_value.stdout = SAMPLE
            for flag, value in [("--model-path", NAME), ("--preset", KEY)]:
                with redirect_stdout(StringIO()):
                    self.assertEqual(bench._run(args(bench, flag, value)), 0)
                self.check_common(launch.call_args.args[0])
                self.assertEqual(launch.call_args.kwargs["input"], "GEN 4 temperature=0 15,198\n")
            self.assertEqual(launch.call_count, 2)

    def test_chat_and_serve_build_the_same_resident_command(self):
        fake_gguf = SimpleNamespace(GGUFFile=Mock(return_value=header()))
        template = SimpleNamespace(from_string=lambda _: None)
        tokenizer = SimpleNamespace(special_tokens={"<|begin_of_text|>": 42})
        modules = {
            "gguf_reader": fake_gguf,
            "strata_tokenizer": SimpleNamespace(Tokenizer=SimpleNamespace(from_gguf=lambda _: tokenizer)),
            "jinja2.sandbox": SimpleNamespace(ImmutableSandboxedEnvironment=lambda: template),
        }
        cards = [{"bus": item} for item in BUS.split(",")]
        for mode in ("chat", "serve"):
            child = Mock(pid=123, stdin=StringIO(), stdout=StringIO("READY 8224 stop\n"))
            transcript = StringIO()
            with patch.dict(sys.modules, modules), patch.object(sys, "path", list(sys.path)), \
                    patch.object(sys, "stdin", StringIO()), redirect_stdout(transcript), \
                    patch.object(chat, "cards", return_value=cards) as inspect, \
                    patch.object(chat, "sensors", return_value=cards), \
                    patch.object(chat.subprocess, "Popen", return_value=child) as launch:
                self.assertEqual(chat._run(args(chat, mode, "--preset", KEY)), 0)
            self.assertEqual(inspect.call_args.args[1], BUS)
            self.check_common(launch.call_args.args[0])
            self.assertEqual(json.loads(transcript.getvalue().splitlines()[0])["cards"], cards)

    def test_choices_are_explicit_and_do_not_change_the_q4_default(self):
        regular = args(chat, "chat")
        bench.prepare_target(regular, chat=True)
        self.assertEqual(regular.model_path, Path(ENV["STRATA_MUSE_MOE4"]))
        self.assertEqual(bench.qsa_value(regular, regular.model_path), "shared-muse.qsa")
        for module, prefix in ((bench, []), (chat, ["serve"])):
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                args(module, *prefix, "--model-path", NAME, "--preset", KEY)
            for value in ("", "relative.gguf"):
                with patch.dict(os.environ, {"STRATA_MUSE_MOE4_Q8_0": value}):
                    with self.assertRaisesRegex(ValueError, "STRATA_MUSE_MOE4_Q8_0"):
                        bench.prepare_target(args(module, *prefix, "--preset", KEY))

    def test_manual_qsa_and_budget_overrides_and_strict_mode(self):
        for index, expected in (("auto", None), ("chosen.qsa", "chosen.qsa"), ("off", "off")):
            selected = args(chat, "serve", "--preset", KEY, "--qsa-index", index, "--ram-budget-mib", "6144",
                            "--vram-budget-mib", "4096", "--gpus", "0,1")
            bench.prepare_target(selected, chat=True)
            self.assertEqual(selected.gpus, "0,1")
            cards = [{"bus": b} for b in reversed(BUS.split(","))]
            cmd = chat.engine_command(selected, "engine", NAME, cards)
            self.assertEqual(self.flag(cmd, "--gpus"), ",".join(reversed(BUS.split(","))))
            self.assertEqual(self.flag(cmd, "--ram-budget-mib"), "6144")
            self.assertEqual(self.flag(cmd, "--vram-budget-mib"), "4096")
            if expected is None:
                self.assertNotIn("--qsa-index", cmd)
            else:
                self.assertEqual(self.flag(cmd, "--qsa-index"), expected)
            selected.vram_only = True
            selected.nvme_dir = "spill"
            strict = chat.engine_command(selected, "engine", NAME, cards)
            self.assertIn("--vram-only", strict)
            self.assertNotIn("--ram-budget-mib", strict)
            self.assertNotIn("--nvme-dir", strict)

    def test_invalid_budget_and_sidecars_fail_before_device_or_metadata_access(self):
        reader = SimpleNamespace(GGUFFile=Mock())
        with patch.dict(sys.modules, {"gguf_reader": reader}), patch.object(bench.subprocess, "run") as run, \
                patch.object(chat.subprocess, "Popen") as launch:
            for option in ("--julietta-layer0", "--julietta-draft", "--ram-budget-mib", "--vram-budget-mib"):
                value = "-1" if "budget" in option else "unused"
                with self.assertRaises((ValueError, FileNotFoundError)):
                    chat._run(args(chat, "serve", "--preset", KEY, option, value))
                with redirect_stderr(StringIO()):
                    self.assertEqual(bench._run(args(bench, "--model-path", NAME, option, value)), 1)
            reader.GGUFFile.assert_not_called()
            launch.assert_not_called()
            run.assert_not_called()

    def test_tensor_types_refuse_renamed_q8_for_top3_and_mislabeled_q4_for_q8(self):
        ordinary = args(chat, "serve", "--model-path", "renamed.gguf", "--julietta-layer0", "x")
        with self.assertRaisesRegex(ValueError, "Q4_K"):
            bench.check_experts(ordinary, ordinary.model_path, header(8))
        bench.check_experts(ordinary, ordinary.model_path, header(12))
        q8 = args(bench, "--preset", KEY)
        with self.assertRaisesRegex(ValueError, "Q8_0"):
            bench.check_experts(q8, NAME, header(12))
        missing = header()
        missing.tensors[0].name = missing.tensors[1].name
        with self.assertRaisesRegex(ValueError, "Q8_0"):
            bench.check_experts(q8, NAME, missing)

    def test_q8_specific_router_and_proposals_are_independent_for_bench_and_resident(self):
        reader = SimpleNamespace(GGUFFile=Mock(return_value=header()))
        with TemporaryDirectory() as tmp, patch.dict(sys.modules, {"gguf_reader": reader}), \
                patch.object(bench.subprocess, "run") as launch, redirect_stdout(StringIO()):
            route, draft = Path(tmp) / "q8 router.bin", Path(tmp) / "verified draft.bin"
            route.write_bytes(b"MGJQ8001" + bytes(4 * 6656 * 4))
            draft.write_bytes(b"MGDRAFT1" + bytes(134276))
            os.environ.update(STRATA_MUSE_JULIETTA_Q8_LAYER0=str(route), STRATA_MUSE_JULIETTA_Q8_DRAFT=str(draft))
            launch.return_value.stdout = SAMPLE
            for suffix, flag, file, other in (("-julietta", "--julietta-layer0", route, "--julietta-draft"),
                                               ("-draft", "--julietta-draft", draft, "--julietta-layer0")):
                for argv in (["--preset", KEY + suffix], ["--preset", KEY, flag, str(file)],
                             ["--model-path", NAME, flag, str(file)]):
                    self.assertEqual(bench._run(args(bench, *argv)), 0)
                    command = launch.call_args.args[0]
                    self.assertEqual(self.flag(command, flag), str(file.resolve()))
                    self.assertNotIn(other, command)
                    self.assertEqual(self.flag(command, "--qsa-index"), ENV["STRATA_MUSE_QSA_INDEX"])
                    self.assertEqual(self.flag(command, "--gpus"), BUS)
                    for mode in ("chat", "serve"):
                        picked = args(chat, mode, *argv)
                        bench.prepare_target(picked, chat=True)
                        if picked.julietta_draft is not None:
                            picked.julietta_draft = bench.validate_julietta_draft(picked)
                        cmd = chat.engine_command(picked, "engine", NAME, [{"bus": b} for b in BUS.split(",")])
                        self.assertEqual(self.flag(cmd, flag), str(file.resolve()))
                        self.assertNotIn(other, cmd)
                        self.assertEqual(self.flag(cmd, "--qsa-index"), ENV["STRATA_MUSE_QSA_INDEX"])
            both = KEY + "-julietta-draft"
            for argv in (["--preset", both],
                         ["--preset", KEY + "-julietta", "--julietta-draft", str(draft)],
                         ["--preset", KEY + "-draft", "--julietta-layer0", str(route)],
                         ["--model-path", NAME, "--julietta-layer0", str(route), "--julietta-draft", str(draft)],
                         ["--julietta-draft", str(draft), "--julietta-layer0", str(route), "--model-path", NAME]):
                self.assertEqual(bench._run(args(bench, *argv)), 0)
                commands = [launch.call_args.args[0]]
                for mode in ("chat", "serve"):
                    picked = args(chat, mode, *argv)
                    bench.prepare_target(picked, chat=True)
                    picked.julietta_draft = bench.validate_julietta_draft(picked)
                    commands.append(chat.engine_command(picked, "engine", NAME, [{"bus": b} for b in BUS.split(",")]))
                for cmd in commands:
                    self.assertEqual(self.flag(cmd, "--julietta-layer0"), str(route.resolve()))
                    self.assertEqual(self.flag(cmd, "--julietta-draft"), str(draft.resolve()))
                    self.assertEqual(self.flag(cmd, "--qsa-index"), ENV["STRATA_MUSE_QSA_INDEX"])
                    self.assertEqual(self.flag(cmd, "--gpus"), BUS)
            del os.environ["STRATA_MUSE_JULIETTA_Q8_DRAFT"]
            with self.assertRaisesRegex(ValueError, "Q8_DRAFT"):
                bench.prepare_target(args(bench, "--preset", both))

    def test_wrong_order_malformed_and_nonfinite_router_rejected_before_any_gguf(self):
        reader = SimpleNamespace(GGUFFile=Mock())
        with TemporaryDirectory() as tmp, patch.dict(sys.modules, {"gguf_reader": reader}), \
                patch.object(bench.subprocess, "run") as launch, redirect_stderr(StringIO()):
            path = Path(tmp) / "router"
            body = bytes(4 * 6656 * 4)
            for invalid in (b"MGJQ8001", body + b"MGJT0001", body + b"MGJQ8001", b"MGJT0001" + body,
                            b"MGJQ8001" + body + b"x", b"MGJQ8001" + struct.pack("<f", float("nan")) + body[4:]):
                path.write_bytes(invalid)
                with self.assertRaisesRegex(ValueError, "MGJQ8001"):
                    bench.prepare_target(args(chat, "chat", "--preset", KEY, "--julietta-layer0", str(path)))
                self.assertEqual(bench._run(args(bench, "--preset", KEY, "--julietta-layer0", str(path))), 1)
            path.write_bytes(b"MGJQ8001" + body)
            with self.assertRaisesRegex(ValueError, "MGJT0001"):
                bench.prepare_target(args(chat, "chat", "--preset", "moe4", "--julietta-layer0", str(path)))
            with self.assertRaisesRegex(ValueError, "MGDRAFT1"):
                bench.validate_julietta_draft(args(bench, "--preset", KEY, "--julietta-draft", str(path)))
            reader.GGUFFile.assert_not_called()
            launch.assert_not_called()

    def test_q4_settings_are_never_implicit_q8_sidecars(self):
        os.environ.update(STRATA_MUSE_JULIETTA_LAYER0=NAME, STRATA_MUSE_JULIETTA_DRAFT=NAME)
        for suffix, missing in (("-julietta", "Q8_LAYER0"), ("-draft", "Q8_DRAFT")):
            with self.assertRaisesRegex(ValueError, missing):
                bench.prepare_target(args(bench, "--preset", KEY + suffix))
        plain = args(chat, "serve", "--preset", KEY)
        bench.prepare_target(plain, chat=True)
        self.assertIsNone(plain.julietta_layer0)
        self.assertIsNone(plain.julietta_draft)
