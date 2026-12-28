"""A user-pinned drafter must reach the engine instead of the automatic pack."""
from strata_control import drafting, user_args
from tests.terminal.strata_fixtures import df2p_pack
from tests.terminal.test_drafting_tuned import Base, V31, flag


class PinnedDrafter(Base):
    def config(self, path, mode="dflash2", **extra):
        cfg = self.cfg(V31, drafting=mode,
                       user_args=["--draft-model", str(path), "--spec", "6", "--draft-conf", "0.7"], **extra)
        user_args.apply(cfg)
        return cfg

    def pinned(self):
        path = self.root / "measured-drafter.pack"
        path.write_bytes(df2p_pack())            # a whole DF2P v1 pack (the server checks the file it hands the engine: custom_pack_ok)
        return path

    def apply_cuda(self, cfg):
        return drafting.apply(cfg, data_dir=self.data, backend="cuda", archs=["sm_120"],
                              engine=self.exe, vram_mib=32768)

    def test_pin_wins_over_automatic_stock_and_tuned_selection(self):
        self.put_stock()
        self.put_tuned()
        path = self.pinned()
        cfg = self.config(path)
        decision = self.apply_cuda(cfg)
        self.assertEqual(decision.drafter, "dflash2")
        self.assertEqual(flag(cfg["args"], "--draft-model"), str(path))
        self.assertEqual(flag(cfg["args"], "--spec"), "6")
        self.assertEqual(flag(cfg["args"], "--draft-conf"), "0.7")
        self.assertEqual(flag(cfg["args"], "--draft-fallback"), "none")
        self.assertNotIn("--mtp", cfg["args"])

    def test_pin_runs_without_a_default_pack(self):
        path = self.pinned()
        cfg = self.config(path)
        decision = self.apply_cuda(cfg)
        self.assertEqual((decision.drafter, decision.note), ("dflash2", ""))
        self.assertEqual(flag(cfg["args"], "--draft-model"), str(path))

    def test_missing_pin_does_not_silently_load_a_different_pack(self):
        self.put_stock()
        cfg = self.config(self.root / "missing.pack")
        decision = self.apply_cuda(cfg)
        self.assertEqual((decision.drafter, decision.note), ("mtp", drafting.NOT_DOWNLOADED))
        self.assertNotIn("--draft-model", cfg["args"])

    def test_mtp_choice_keeps_the_mtp_even_with_an_old_pin(self):
        cfg = self.config(self.pinned(), mode="mtp")
        decision = self.apply_cuda(cfg)
        self.assertEqual(decision.drafter, "mtp")
        self.assertIn("--mtp", cfg["args"])
        self.assertNotIn("--draft-model", cfg["args"])

    def test_pin_does_not_enable_an_unsupported_backend(self):
        cfg = self.config(self.pinned())
        decision = drafting.apply(cfg, data_dir=self.data, backend="cpu", engine=self.exe)
        self.assertEqual(decision.drafter, "mtp")
        self.assertNotIn("--draft-model", cfg["args"])

    def test_auto_slots_use_the_pin_and_keep_the_other_slot_counts_unchanged(self):
        path = self.pinned()
        for slots, expected in ((2, ("dflash2", "")), (3, ("mtp", drafting.NONE_IN_SLOTS))):
            with self.subTest(slots=slots):
                cfg = self.config(path, mode="auto")
                cfg["args"] += ["--expert-cache", "auto"]
                decision = drafting.apply(cfg, data_dir=self.data, backend="cuda", archs=["sm_120"],
                                          engine=self.exe, vram_mib=73728, slots=slots)
                self.assertEqual((decision.drafter, decision.note), expected)
                if slots == 2:
                    self.assertEqual(flag(cfg["args"], "--draft-model"), str(path))
                else:
                    self.assertNotIn("--draft-model", cfg["args"])

    def test_missing_pin_keeps_the_parallel_slots_explanation_with_a_stock_pack(self):
        self.put_stock()
        cfg = self.config(self.root / "missing.pack", mode="auto")
        cfg["args"] += ["--expert-cache", "auto"]
        decision = drafting.apply(cfg, data_dir=self.data, backend="cuda", archs=["sm_120"],
                                  engine=self.exe, vram_mib=73728, slots=2)
        self.assertEqual((decision.drafter, decision.note), ("mtp", drafting.NONE_IN_SLOTS))
        self.assertNotIn("--draft-model", cfg["args"])

    def test_renamed_model_keeps_its_file_recognition_with_a_pin(self):
        from tests.terminal.test_drafting_file_fit import gguf_header

        path = self.pinned()
        model = self.root / "my-copy.gguf"
        model.write_bytes(gguf_header())
        cfg = self.config(path)
        cfg["model_name"] = "my-copy"
        cfg["args"][cfg["args"].index("--native") + 1] = str(model)
        decision = self.apply_cuda(cfg)
        self.assertEqual((decision.drafter, decision.note), ("dflash2", ""))
        self.assertEqual(flag(cfg["args"], "--draft-model"), str(path))

    def test_11127_user_args_spec_pin_without_spec_in_args_is_applied(self):
        """#11127: standalone drafting.apply() with user_args=['--spec', '8'] and no --spec in args must emit --spec 8."""
        self.put_stock()
        cfg = self.cfg(V31, drafting="dflash2", user_args=["--spec", "8"])
        # Remove any --spec from base args (mirrors a run config where only user_args carries the pin).
        cfg["args"] = drafting._without_flag(cfg["args"], "--spec")
        decision = self.apply_cuda(cfg)
        self.assertEqual(decision.drafter, "dflash2")
        self.assertEqual(flag(cfg["args"], "--spec"), "8")
        self.assertEqual(cfg["args"].count("--spec"), 1)

        # Stale --spec in args is replaced cleanly by the user_args pin with no duplicates.
        cfg_stale = self.cfg(V31, drafting="dflash2", user_args=["--spec", "8"])
        cfg_stale["args"] = drafting._without_flag(cfg_stale["args"], "--spec") + ["--spec", "2"]
        decision_stale = self.apply_cuda(cfg_stale)
        self.assertEqual(decision_stale.drafter, "dflash2")
        self.assertEqual(flag(cfg_stale["args"], "--spec"), "8")
        self.assertEqual(cfg_stale["args"].count("--spec"), 1)

    def test_11127_qwen4_dflash2_user_args_spec_pin_without_spec_in_args_is_applied(self):
        """#11127: Qwen4 DFlash2 branch also applies user_args=['--spec', '8'] when args has no --spec."""
        from tests.terminal.test_drafting_qwen4 import _seed_qwen4_selq4_pack, _write_fake_gguf_exe

        _seed_qwen4_selq4_pack(self.data)
        q4_exe = _write_fake_gguf_exe(self.root / "q4-bin", with_qwen4_df2=True)
        cfg = {
            "model_name": "qwen4-35b-a3b-ud-q4_k_xl",
            "drafting": "dflash2",
            "args": ["--native", str(self.root / "Qwen4-35B-A3B-UD-Q4_K_XL.gguf"), "--max-context", "32768"],
            "user_args": ["--spec", "8"],
        }
        decision = drafting.apply(
            cfg,
            klass="qwen4",
            family="qwen4",
            data_dir=self.data,
            backend="cuda",
            archs=["sm_120"],
            vram_mib=16384,
            slots=1,
            engine=q4_exe,
        )
        self.assertEqual(decision.drafter, "dflash2")
        self.assertEqual(flag(cfg["args"], "--spec"), "8")
        self.assertEqual(cfg["args"].count("--spec"), 1)
