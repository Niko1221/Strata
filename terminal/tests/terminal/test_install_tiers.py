"""strata_control/install_tiers.py: the settings a tier writes into a run config.  No GPU, engine or model."""
import unittest

from strata_control import install_tiers as T


def cfg(**kw):
    return {"model_name": "qwen4-35b-a3b-compact", "backend": "hip", "env": {}, "args": ["--prefill", "4096"], **kw}


class Tiers(unittest.TestCase):
    def test_exact_writes_its_settings_and_the_table(self):
        c = cfg()
        self.assertIn("exact", T.apply(c, "exact", "gfx1100", "/t.txt"))
        self.assertEqual(c["env"], {"STRATA_SH_STREAM": "1", "STRATA_SIDE_MIXER": "2", "STRATA_HIPBLASLT_TUNING": "/t.txt"})
        self.assertEqual(c["args"], ["--prefill", "8192"])

    def test_nothing_without_the_flag(self):
        c = cfg()
        self.assertIsNone(T.apply(c, None, "gfx1100", "/t.txt"))
        self.assertEqual(c, cfg())

    def test_another_card_model_backend_or_split_is_untouched(self):
        for other, arch in ((cfg(), "gfx1201"), (cfg(backend="cuda"), None), (cfg(model_name="qwen36-35b"), "gfx1100"),
                            (cfg(layer_split=[1]), "gfx1100")):
            before = dict(other)
            T.apply(other, "max", arch, "/t.txt")
            self.assertEqual(other, before)

    def test_the_persons_values_win(self):
        c = cfg(env={"STRATA_SIDE_MIXER": "0"}, args=["--prefill", "2048"])
        T.apply(c, "balanced", "gfx1100", None, ["--prefill", "2048"])
        self.assertEqual(c["env"]["STRATA_SIDE_MIXER"], "0")
        self.assertEqual(c["args"], ["--prefill", "2048"])

    def test_a_table_of_their_own_is_kept_and_setups_is_replaced(self):
        for had, want in (("/home/me/mine.txt", "/home/me/mine.txt"),
                          ("/s/tools/hip/gfx1100-hipblaslt-100500.txt", "/t.txt")):
            c = cfg(env={T.TABLE_ENV: had})
            T.apply(c, "exact", "gfx1100", "/t.txt")
            self.assertEqual(c["env"][T.TABLE_ENV], want)
        c = cfg(env={T.TABLE_ENV: "/home/me/mine.txt"})
        T.apply(c, "exact", "gfx1100", "/t.txt")
        T.apply(c, "none", "gfx1100", None)
        self.assertEqual(c["env"], {T.TABLE_ENV: "/home/me/mine.txt"})

    def test_remembered_changed_and_removed(self):
        c = cfg()
        T.apply(c, "max", "gfx1100", None)
        c["args"] = ["--prefill", "4096"]                       # setup writes its args anew on every run
        T.apply(c, None, "gfx1100", None)
        self.assertEqual((c[T.KEY]["tier"], c["args"][1]), ("max", "8192"))
        T.apply(c, "exact", "gfx1100", None)
        self.assertNotIn("STRATA_GDN_CHUNKED", c["env"])
        c["env"]["STRATA_SH_STREAM"] = "0"                      # changed by hand: it stays
        T.apply(c, "none", "gfx1100", None)
        self.assertEqual(c["env"], {"STRATA_SH_STREAM": "0"})
        self.assertNotIn(T.KEY, c)


if __name__ == "__main__":
    unittest.main()
