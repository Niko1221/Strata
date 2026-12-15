"""Qwen4 two-rank tensor profiles, including the readiness contract with the native engine."""
from __future__ import annotations

import io
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import qwen4_kind, server  # noqa: E402
from strata_control import drafting, qwen4_family, split_engine  # noqa: E402


def profile(n=1):
    ctx = "262144" if n == 8 else "524288"
    resident = {1: "0", 4: "196608", 8: "131072"}[n]
    args = ["--native", "trunk40.gguf", "--pack", "q5/pack", "--native-dense-gguf", "trunk40.gguf",
            "--ple-gguf", "shard2.gguf", "--ple-io", "ram" if n == 1 else "direct", "--kv", "int8",
            "--kv-resident", resident, "--max-context", ctx, "--conversation-cache-mib", "16384",
            "--vision", "--spec", "2", "--prefill", {1: "2048", 4: "256", 8: "512"}[n]]
    if n != 8:
        args += ["--rope-scaling", "yarn", "--rope-scale", "2", "--yarn-orig-ctx", "262144"]
    cfg = dict(exe=qwen4_kind.REFERENCE, arch=qwen4_kind.ARCH, model_name="qwen4-35b-a3b-ud-q5_k_xl",
               backend="cuda", gpu=[1, 0], gpu_order="as_given", parallel=n, layer_split="23" if n == 1 else "22",
               drafting="off", qwen4_mtp="mtp-rt", qwen4_mtp_mode="on", qwen4_mtp_spec=2, args=args,
               env={"STRATA_EP2": "1"})
    if n > 1:
        args += ["--batch-groups", "2", "--batch-mtp", "--mmap-experts", "--no-prefill-borrow"]
        cfg.update(mtp=True, drafting="mtp", user_args=["--kv-resident", resident])
        cfg["env"].update(STRATA_BATCH_MTP="0", STRATA_PIPED_MTP="1", STRATA_FILE_RELEASE="1")
    return cfg


class TensorProfiles(unittest.TestCase):
    def setUp(self):
        for p in (mock.patch.dict(os.environ, STRATA_EP2="0"),
                  mock.patch.object(drafting, "hardware_for", return_value=("cuda", ["sm_86"])),
                  mock.patch.object(server, "drafting_vram_mib", return_value=None),
                  mock.patch.object(qwen4_kind, "memory_guard_on", return_value=False),
                  mock.patch.object(qwen4_family, "mtp_files_missing", return_value=[]),
                  mock.patch.object(qwen4_kind, "probe", return_value={"images": "1", "mtp": "1"})):
            p.start()
            self.addCleanup(p.stop)

    def test_flag_selects_main_engine_and_serve_forwards_it(self):
        from strata_cli import cli

        for flag in ("--tensor-parallel", "--tp"):
            with self.subTest(flag=flag):
                cfg = profile()
                cfg.pop("env")
                with mock.patch.dict(os.environ):
                    os.environ.pop("STRATA_EP2", None)
                    layer = server.engine_args(cfg, announce=False)
                    self.assertIn("--layer-split", layer)
                a = cli.parser().parse_args(["serve", "--profile", "run.json", flag])
                with mock.patch.object(cli, "_source", return_value=(Path("run.json"), None, None, cfg)):
                    plan, argv = cli._launch_plan("run.json", a)
                self.assertEqual(argv.count("--tensor-parallel"), 1)
                self.assertIn("--tensor-parallel", plan["engine_argv"])
                self.assertNotIn("--layer-split", plan["engine_argv"])
                with mock.patch.object(server.lifeline, "install_stop_handlers"), \
                        mock.patch.object(Path, "read_bytes", return_value=b"{}"), \
                        mock.patch.object(server, "parse_config_text", return_value=cfg), \
                        mock.patch.object(server, "apply_saved_tuning", return_value=cfg), \
                        mock.patch.object(server, "check_tensor_profile", side_effect=StopIteration), \
                        self.assertRaises(StopIteration):
                    server.main(["--engine", "strata", "--config", "run.json", flag])
                self.assertEqual(split_engine.mode(cfg), "off")
                self.assertFalse(split_engine.apply_to_config(cfg, exe_for_cards=None, mode_="on").use_split)
                args = server.engine_args(cfg, announce=False)
                self.assertEqual(args.count("--tensor-parallel"), 1)
                self.assertNotIn("--layer-split", args)
                cut = layer.index("--layer-split")
                self.assertEqual([a for a in args if a != "--tensor-parallel"], layer[:cut] + layer[cut + 2:])
                for option in ("--peer-device", "--layer-split", "--pipeline-windows", "--kv-grow"):
                    with self.assertRaisesRegex(ValueError, option):
                        server.engine_args(dict(cfg, user_args=[option, "1"]), announce=False)

    def test_profiles_keep_their_slot_context_draft_and_memory_settings(self):
        for n in (1, 4, 8):
            with self.subTest(n=n):
                cfg = profile(n)
                layer = server.engine_args({**cfg, "env": {**cfg["env"], "STRATA_EP2": "0"}}, announce=False)
                cut = layer.index("--layer-split")
                self.assertEqual(layer[cut + 1], cfg["layer_split"])
                args = server.engine_args(cfg, announce=False)
                self.assertEqual(args, layer[:cut] + layer[cut + 2:])
                self.assertEqual(args[args.index("--mtp") + 1], "mtp-rt")
                self.assertEqual(args[args.index("--spec") + 1], "2")
                self.assertIn("--vision", args)
                if n > 1:
                    self.assertEqual(args[args.index("--batch") + 1], str(n))
                    self.assertEqual(args[args.index("--batch-groups") + 1], "2")
                    self.assertIn("--batch-mtp", args)
                child = server.child_env(cfg)
                self.assertEqual(child["CUDA_VISIBLE_DEVICES"], "1,0")
                self.assertEqual({k: child[k] for k in cfg["env"]}, cfg["env"])

    def test_inherited_setting_and_explicit_profile_override(self):
        cfg = profile()
        cfg.pop("env")
        self.assertTrue(server.layer_split_of(cfg))
        with mock.patch.dict(os.environ, STRATA_EP2="1"):
            self.assertFalse(server.layer_split_of(cfg))
            self.assertEqual(split_engine.mode(cfg), "off")
            self.assertFalse(split_engine.apply_to_config(cfg, exe_for_cards=None, mode_="on").use_split)
            self.assertNotIn("--layer-split", server.engine_args(cfg, announce=False))
            cfg["env"] = {"STRATA_EP2": "0"}
            self.assertTrue(server.layer_split_of(cfg))
            self.assertIn("--layer-split", server.engine_args(cfg, announce=False))

    def test_reject_incompatible_profiles_before_start(self):
        for change in (dict(gpu=[0, 0]), dict(gpu=[0]), dict(gpu=[0, 1, 2]), dict(backend="hip"),
                       dict(arch="other", exe="other"), dict(replicas=[[0], [1]]), dict(split_fallback={"exe": "old"}),
                       dict(split_serve={"prefill_gpu": 0, "decode_gpu": 1}),
                       dict(user_args=["--peer-device", "1"]), dict(user_args=["--layer-split", "22"]),
                       dict(args=["--native", "file.strata"]), dict(user_args=["--batch", "2"])):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "STRATA_EP2"):
                server.engine_args({**profile(), **change}, announce=False)

    def test_rank_order_does_not_use_layer_pipeline_placement(self):
        cfg = {**profile(), "gpu_order": "auto", "layer_split": "auto"}
        self.assertEqual(server.ordered_gpus(cfg, scores={0: 1, 1: 100}), [1, 0])
        cfg["env"]["CUDA_VISIBLE_DEVICES"] = "0"
        with self.assertRaisesRegex(ValueError, "CUDA visibility"):
            server.child_env(cfg)

    def test_explicit_dflash2_takes_priority_over_mtp_sidecar(self):
        cfg = {**profile(4), "drafting": "dflash2"}
        with mock.patch.object(drafting, "engine_form", return_value=drafting.FORM_FILE), \
                mock.patch.object(drafting, "qwen4_pack_ready", return_value=True), \
                mock.patch.object(drafting, "vocab_path", return_value=Path("vocab.bin")), \
                mock.patch.object(drafting, "auto_vocab", return_value=(Path("vocab.bin"), "")), \
                mock.patch.object(drafting, "qwen4_pack_path", return_value=Path("qwen4.pack")):
            args = server.engine_args(cfg, announce=False)
            self.assertEqual(args[args.index("--draft") + 1], "dflash2")
            self.assertEqual(args[args.index("--draft-tap") + 1], "block-input")
            self.assertNotIn("--mtp", args)
            self.assertNotIn("--layer-split", args)
            self.assertNotIn("--batch-mtp", args)
            self.assertEqual(args[args.index("--batch") + 1], "4")

    def test_no_retry_with_different_drafter_after_failed_start(self):
        cfg = profile(8)
        with mock.patch.object(server, "StrataEngine", side_effect=server.EngineDied("startup failed")) as start:
            with self.assertRaisesRegex(server.EngineDied, "startup failed"):
                server.start_engine_or_fallback(cfg, "strata.exe", [], server.child_env(cfg), False, None)
            start.assert_called_once()
            self.assertIsNone(start.call_args.kwargs["retry_args"])
            self.assertIsNone(start.call_args.kwargs["retry_vram_args"])

    def test_explicit_drafter_cannot_fall_back(self):
        with mock.patch.object(qwen4_family, "mtp_files_missing", return_value=["dense.bin"]), \
                self.assertRaisesRegex(ValueError, "MTP"):
            server.engine_args(profile(), announce=False)
        with mock.patch.object(drafting, "decide", return_value=drafting.Decision("dflash2", "mtp")), \
                self.assertRaisesRegex(ValueError, "DFlash2"):
            server.engine_args({**profile(), "drafting": "dflash2"}, announce=False)

    def test_ready_requires_matching_engine_and_all_slots(self):
        args = server.engine_args(profile(8), announce=False)
        info = dict(tp_size=2, tp_transport="mapped-host", batch_slots=8, batch_groups=2)
        self.assertIsNone(server.tensor_start_mismatch(args, info, 262144))
        self.assertIsNone(server.tensor_start_mismatch(args, {**info, "tp_transport": "p2p"}, 262144))
        for change in (dict(tp_size=1), dict(tp_transport=""), dict(batch_slots=4), dict(batch_groups=1)):
            self.assertTrue(server.tensor_start_mismatch(args, {**info, **change}, 262144))
        self.assertTrue(server.tensor_start_mismatch(args, info, 131072))

    def test_legacy_ready_is_closed_and_rejected_even_on_lazy_load(self):
        for args, env in (([], {"STRATA_EP2": "1"}), (["--tensor-parallel"], {"STRATA_EP2": "0"})):
            with self.subTest(args=args):
                self.check_legacy_ready(args, env)

    def check_legacy_ready(self, args, env):
        proc = mock.Mock(stdin=io.StringIO(), stdout=io.StringIO("INFO context=524288\nREADY 524288 stop\n"))
        proc.poll.side_effect = [None, 0]
        with mock.patch.object(server, "popen", return_value=proc), mock.patch.object(server, "end_leftover_engines"), \
                mock.patch.object(server.oomd_pacer, "make_room"), mock.patch.object(server.oomd_pacer, "start"):
            engine = server.StrataEngine("strata", args, env=env, lazy=True)
            with self.assertRaisesRegex(server.EngineDied, "two active tensor ranks"):
                engine.restart()
            self.assertTrue(proc.stdin.closed)
            self.assertTrue(proc.stdout.closed)
