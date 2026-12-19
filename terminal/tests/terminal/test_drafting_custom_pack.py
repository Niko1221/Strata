"""A run config that names its own DFlash2 drafter (task: the RadixArk Qwen4-35B-A3B checkpoint through the normal server path).

``"draft_model": "<path>"`` or ``"dflash2": {"pack": "<path>", "family": "qwen4", "tap": "block-input"}`` beside ``"drafting"``: the pack is the person's own
file, the model-family gate does not apply (supported_model), the exact file is what is checked (pack_ready / custom_pack_ok: whole, unchanged), nothing is
fetched for it, and ``tap`` passes the engine's ``--draft-tap block-input`` (the next layer's input after its hyper-connection mix and norm: the Qwen4 tap)
only when the config says so.  A config without those keys keeps the pinned Flash-Next flow byte for byte.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from strata_control import drafting, user_args
from tests.terminal.strata_fixtures import df2p_pack

Q4 = "qwen4-35b-a3b"
V31 = "qwen3.8-flash-next-unsloth-ud-iq4_xs-v31"
BYTES = df2p_pack()


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.data = self.root / "data"
        for sub in ("dflash2", "mtp/rt", "packs/tag"):
            (self.data / sub).mkdir(parents=True)
        (self.data / "dflash2" / drafting.VOCAB_NAME).write_bytes(b"v" * 100)
        (self.data / "mtp" / "rt" / "experts.bin").write_bytes(b"e" * 100)
        (self.data / "mtp" / "rt" / drafting.VOCAB_NAME).write_bytes(b"v" * 100)
        self.exe = self.root / "strata"
        self.exe.write_bytes(b"--mtp-draft-vocab FILE (or --mtp DIR ... --draft-fallback ... --draft-tap ... selector codebooks: Q4_0 rows")
        self.args = ["--native", "m.gguf", "--pack", str(self.data / "packs" / "tag"), "--mtp", str(self.data / "mtp" / "rt"),
                     "--spec", "2", "--max-context", "65536"]
        patcher = mock.patch.object(drafting, "ENGINE_SERVES_DFLASH2", True)
        patcher.start()
        self.addCleanup(patcher.stop)

    def pack(self, name="qwen4-35b.df2p", body=None):
        path = self.root / name
        path.write_bytes(BYTES if body is None else body)
        return path

    def cfg(self, name=Q4, **extra):
        return {"model_name": name, "args": list(self.args), **extra}

    def apply(self, cfg, backend="cuda", archs=("sm_70",), **kw):
        return drafting.apply(cfg, data_dir=self.data, backend=backend, archs=list(archs), engine=self.exe, **kw)

    @staticmethod
    def flag(args, name):
        return args[args.index(name) + 1] if name in args and args.index(name) + 1 < len(args) else None


class TheConfigsOwnPack(Base):
    def test_the_family_gate_is_lifted_only_by_a_named_pack(self):
        self.assertFalse(drafting.supported_model(Q4))
        self.assertFalse(drafting.supported_model(None, "qwen4"))
        self.assertFalse(drafting.supported_model(Q4, "", named=True))
        path = self.pack()
        self.assertTrue(drafting.supported_model(Q4, pack=path))
        self.assertTrue(drafting.supported_model(None, "qwen4", pack=path))
        self.assertTrue(drafting.supported_model("qwen3.8-flash-next-swift-iq3_s", pack=path), "the pack is the person's own word, even under an excluded name")

    def test_the_config_keys_are_read_in_both_forms(self):
        self.assertIsNone(drafting.custom_pack({}))
        self.assertIsNone(drafting.custom_pack(None))
        self.assertEqual(drafting.custom_pack({"draft_model": "/a.pack"}), Path("/a.pack"))
        self.assertEqual(drafting.custom_pack({"dflash2": {"pack": "/b.pack", "family": "qwen4"}}), Path("/b.pack"))
        self.assertEqual(drafting.custom_pack({"dflash2": "/c.pack"}), Path("/c.pack"), "the block's short form")
        self.assertEqual(drafting.custom_pack({"dflash2": {"pack": "/b.pack"}, "draft_model": "/a.pack"}), Path("/b.pack"), "the block wins")
        self.assertIsNone(drafting.custom_pack({"dflash2": {"family": "qwen4"}}))
        self.assertEqual(drafting.custom_family({"dflash2": {"pack": "/b.pack", "family": "qwen4"}}), "qwen4")
        self.assertIsNone(drafting.custom_family({"draft_model": "/a.pack"}))
        self.assertEqual(drafting.custom_tap({"dflash2": {"tap": "block-input"}}), "block-input")
        self.assertEqual(drafting.custom_tap({"draft_tap": "BLOCK-INPUT"}), "block-input")
        self.assertIsNone(drafting.custom_tap({"dflash2": {"tap": "pooled"}}), "an unknown word is not passed to the engine")
        self.assertIsNone(drafting.custom_tap({}))

    def test_pack_ready_takes_that_exact_file(self):
        path = self.pack()
        self.assertTrue(drafting.pack_ready(None, path))
        self.assertTrue(drafting.drafter_ready(None, Q4, "cuda", pack=path))
        self.assertFalse(drafting.pack_ready(self.data), "the pinned pack is not here in this test")
        self.assertFalse(drafting.pack_ready(None, self.root / "missing.pack"))
        self.assertFalse(drafting.pack_ready(None, self.pack("cut.pack", df2p_pack(truncate=4096))), "a file shorter than its index says")
        self.assertFalse(drafting.pack_ready(None, self.pack("nomagic.pack", df2p_pack(magic=b"DF2Q"))))
        self.assertFalse(drafting.pack_ready(None, self.pack("v2.pack", df2p_pack(version=2))))
        self.assertFalse(drafting.pack_ready(None, self.root / "tiny.pack"), "a file of 1 MiB or less")

    def test_the_packs_own_vocabulary_is_what_the_shipped_subset_is_checked_against(self):
        path = self.pack()
        self.assertEqual(drafting.pack_target(self.data, path)["hidden"], 2048)
        self.assertEqual(drafting.pack_target(self.data, path)["taps"], (19, 23, 27, 31, 35))
        self.assertEqual(drafting.pack_target(self.data)["hidden"], drafting.PACK_TARGET["hidden"], "no pack of the pinned names: the Flash-Next geometry")

    def test_an_unknown_model_starts_dflash2_with_the_configs_pack(self):
        path = self.pack()
        cfg = self.cfg(drafting="dflash2", draft_model=str(path))
        decision = self.apply(cfg)
        self.assertEqual((decision.drafter, decision.note), ("dflash2", ""))
        self.assertEqual(self.flag(cfg["args"], "--draft-model"), str(path))
        self.assertEqual(self.flag(cfg["args"], "--draft-fallback"), "none")
        self.assertNotIn("--mtp", cfg["args"])
        self.assertNotIn("--draft-tap", cfg["args"], "the default tap (the pinned packs' layer output) adds no flag")

    def test_auto_also_takes_the_configs_pack(self):
        self.exe.write_bytes(self.exe.read_bytes() + b" --draft-tap 512-wide GEMM tiles")
        path = self.pack()
        cfg = self.cfg(draft_model=str(path))                      # no "drafting": Auto
        decision = self.apply(cfg)
        self.assertEqual(decision.drafter, "dflash2")
        self.assertEqual(self.flag(cfg["args"], "--draft-model"), str(path))

    def test_custom_qwen4_pack_needs_a_capable_engine_only_for_auto(self):
        inputs = dict(model_name=Q4, backend="cuda", archs=["sm_86"], pack=self.pack())
        self.assertEqual(drafting.decide("auto", **inputs, engine=self.exe, mtp_here=False).drafter, "off")
        self.assertEqual(drafting.decide("auto", **inputs, engine=self.exe, mtp_here=True).drafter, "mtp")
        self.assertEqual(drafting.decide("auto", **inputs).drafter, "dflash2")
        self.assertEqual(drafting.decide("dflash2", **inputs, engine=self.exe).drafter, "dflash2")

    def test_auto_skips_a_custom_qwen4_pack_on_a_flash_next_only_engine(self):
        from serve import server
        from strata_control import qwen4_family

        cfg = self.cfg(name="qwen4-35b-a3b-custom-q4-k-s", arch=qwen4_family.ARCH, backend="cuda", drafting="auto",
                       dflash2={"pack": str(self.pack()), "family": "qwen4", "tap": "block-input"})
        cfg["args"] = qwen4_family.gguf_engine_args("trunk.gguf", "ple.gguf", pack=self.data / "packs" / "tag", backend="cuda") + ["--draft-cap", "4"]
        with mock.patch.object(drafting, "hardware_for", return_value=("cuda", ["sm_86"])), \
             mock.patch.object(server, "drafting_vram_mib", return_value=12288):
            with mock.patch("builtins.print") as log:
                args = server.engine_args(cfg, str(self.exe))
            self.assertNotIn("Drafting: MTP", str(log.call_args_list))
            self.assertFalse(set(args).intersection(drafting.DRAFT_FLAGS), args)
            self.assertNotIn("--mtp", args)
            self.assertEqual(self.flag(args, "--spec"), "2")

            # Even where Auto normally drafts in two slots, the config's arch alone identifies a renamed Qwen4.
            renamed = {**cfg, "model_name": "my-copy"}
            self.assertNotEqual(self.apply(renamed, archs=("sm_120",), slots=2, vram_mib=73728).drafter, "dflash2")

            mtp = self.data / "mtp" / "rt"
            (mtp / "dense.bin").write_bytes(b"stub")
            cfg.update(model_name="qwen4-35b-a3b-ud-q4_k_xl", qwen4_mtp=str(mtp))
            args = server.engine_args(cfg, str(self.exe), announce=False)
            self.assertNotIn("--draft", args)
            self.assertEqual(self.flag(args, "--mtp"), str(mtp))

    def test_a_missing_pack_starts_the_mtp_with_the_reason(self):
        cfg = self.cfg(drafting="dflash2", dflash2={"pack": str(self.root / "not-copied.pack"), "family": "qwen4"})
        decision = self.apply(cfg)
        self.assertEqual((decision.drafter, decision.note), ("mtp", drafting.NOT_DOWNLOADED))
        self.assertNotIn("--draft-model", cfg["args"])

    def test_nothing_is_fetched_or_converted_for_a_named_pack(self):
        path = self.pack()
        for missing in (path, self.root / "not-copied.pack"):
            self.assertFalse(drafting.needs_pack("dflash2", model_name=Q4, data_dir=self.data, backend="cuda", archs=["sm_70"], pack=missing))
            self.assertFalse(drafting.needs_tuned("dflash2", model_name=Q4, data_dir=self.data, backend="cuda", archs=["sm_70"], pack=missing))
            self.assertFalse(drafting.needs_conversion("dflash2", model_name=Q4, data_dir=self.data, backend="cuda", archs=["sm_70"], pack=missing))

    def test_the_block_input_tap_is_a_flag_when_the_config_names_it(self):
        path = self.pack()
        for extra in ({"dflash2": {"pack": str(path), "family": "qwen4", "tap": "block-input"}},
                      {"draft_model": str(path), "draft_tap": "block-input"}):
            with self.subTest(extra=sorted(extra)):
                cfg = self.cfg(drafting="dflash2", **extra)
                decision = self.apply(cfg)
                self.assertEqual(decision.drafter, "dflash2")
                self.assertEqual(self.flag(cfg["args"], "--draft-tap"), "block-input")
                self.assertIn("--draft-tap", decision.flags)
        cfg = self.cfg(drafting="dflash2", dflash2={"pack": str(path), "tap": "output"})
        self.apply(cfg)
        self.assertEqual(self.flag(cfg["args"], "--draft-tap"), "output", "an explicit output tap holds: the engine would pick block-input for a Qwen4 pack (#8806)")

    def test_an_explicit_output_tap_is_passed_through(self):
        path = self.pack()
        for extra in ({"dflash2": {"pack": str(path), "family": "qwen4", "tap": "output"}},
                      {"draft_model": str(path), "draft_tap": "output"}):
            with self.subTest(extra=sorted(extra)):
                cfg = self.cfg(drafting="dflash2", **extra)
                decision = self.apply(cfg)
                self.assertEqual(decision.drafter, "dflash2")
                self.assertEqual(self.flag(cfg["args"], "--draft-tap"), "output")
        cfg = self.cfg(drafting="dflash2", draft_model=str(path), user_args=["--draft-tap", "output"])
        user_args.apply(cfg)
        self.apply(cfg)
        self.assertEqual(self.flag(cfg["args"], "--draft-tap"), "output", "the person's own --draft-tap output holds")
        cfg = self.cfg(drafting="dflash2", draft_model=str(path))
        self.apply(cfg)
        self.assertNotIn("--draft-tap", cfg["args"], "no tap named: no flag, the engine chooses")

    def test_an_engine_without_the_tap_option_gets_no_output_flag(self):
        old = self.root / "strata-old"
        old.write_bytes(b"\x7fELF old engine --draft-model --draft-fallback")
        new = self.root / "strata-new"
        new.write_bytes(b"\x7fELF new engine --draft-model --draft-fallback --draft-tap")
        self.assertEqual(drafting.engine_flags("/p", tap="output", engine=old)[-2:], ("--draft-conf", f"{drafting.DRAFT_CONF:g}"))
        self.assertEqual(drafting.engine_flags("/p", tap="output", engine=new)[-2:], ("--draft-tap", "output"))
        self.assertEqual(drafting.engine_flags("/p", tap="block-input", engine=old)[-2:], ("--draft-tap", "block-input"), "block-input is asked for: the engine says if it cannot")
        self.assertEqual(drafting.engine_flags("/p", tap="output")[-2:], ("--draft-tap", "output"), "unknown engine: the flag goes")

    def test_a_user_args_tap_is_kept(self):
        path = self.pack()
        cfg = self.cfg(drafting="dflash2", draft_model=str(path), user_args=["--draft-tap", "block-input"])
        user_args.apply(cfg)
        self.apply(cfg)
        self.assertEqual(self.flag(cfg["args"], "--draft-tap"), "block-input")

    def test_the_tap_flag_goes_with_the_dflash2_flags_only(self):
        path = self.pack()
        cfg = self.cfg(drafting="mtp", dflash2={"pack": str(path), "tap": "block-input"})
        self.apply(cfg)
        self.assertNotIn("--draft-tap", cfg["args"], "no DFlash2 option with the MTP")
        self.assertIn("--mtp", cfg["args"])

    def test_user_args_draft_model_is_the_same_assertion(self):
        path = self.pack("own.pack")
        cfg = self.cfg(drafting="dflash2")
        cfg["user_args"] = ["--draft-model", str(path)]
        user_args.apply(cfg)
        decision = self.apply(cfg)
        self.assertEqual(decision.drafter, "dflash2")
        self.assertEqual(self.flag(cfg["args"], "--draft-model"), str(path))


class ThePinnedFlowIsUnchanged(Base):
    def put_stock(self):
        (self.data / "dflash2" / drafting.PACK_NAME).write_bytes(b"s" * (2 << 20))

    def test_a_config_without_the_keys_gets_the_pinned_flags_byte_for_byte(self):
        self.put_stock()
        cfg = self.cfg(V31, drafting="dflash2")
        decision = self.apply(cfg, archs=("sm_70",))
        self.assertEqual(decision.drafter, "dflash2")
        pack = (self.data / "dflash2" / drafting.PACK_NAME)
        self.assertEqual(cfg["args"],
                         ["--native", "m.gguf", "--pack", str(self.data / "packs" / "tag"), "--max-context", "65536",
                          "--draft", "dflash2", "--draft-model", str(pack), "--draft-fallback", "none",
                          "--mtp-draft-vocab", str(self.data / "mtp" / "rt" / drafting.VOCAB_NAME),
                          "--spec", "6", "--draft-conf", "0.35"])
        self.assertNotIn("--draft-tap", cfg["args"])

    def test_no_config_key_changes_the_pinned_gate(self):
        for name in ("qwen3.8-flash-next-iq3_s", V31):
            self.assertTrue(drafting.supported_model(name))
        self.assertFalse(drafting.supported_model(Q4))
        self.assertEqual(drafting.choice_of("auto", model_name=Q4, backend="cuda", archs=["sm_70"]), "mtp")
        self.assertEqual(drafting.choice_of("auto", model_name=Q4, backend="cuda", archs=["sm_70"], pack=self.pack()), "dflash2")


if __name__ == "__main__":
    unittest.main()
