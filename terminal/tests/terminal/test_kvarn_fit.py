"""Qwen4 CUDA cache allocation checks, independent of GPU and model files."""

import json
import os
import unittest
from pathlib import Path
from unittest import mock

from strata_cli.launch import settings
from strata_control import qwen4_fit as fit


class KvarnFitTest(unittest.TestCase):
    def test_streamed_payload_by_width(self):
        # 127 sealed groups, 1024 four-token pages, 512 exact rows.
        for bits in range(2, 9):
            kv = f"kvarn{bits}"
            body = 127 * 8 * (2048 * bits + 768)
            cache = 4096 * 128 * bits + 127 * 6148 + 32
            self.assertEqual(fit.kv_cache_bytes(16384, kv), 10 * (body + 1048576))
            self.assertEqual(fit.kv_cache_bytes(16384, kv, resident=4096), 10 * (cache + 1048576))
            self.assertEqual(fit.kvarn_stage_bytes(16384, kv, resident=4096)["backing"], 10 * body)

    def test_ordered_widths_streaming_and_draft(self):
        for k in range(2, 9):
            for v in range(2, 9):
                with self.subTest(k=k, v=v):
                    kv = f"kvarn{k}/kvarn{v}"
                    group = 4 * ((2048 * k + 768) + (2048 * v + 768))
                    page = 4 * 512 * (k + v) // 8
                    stage = fit.kvarn_stage_bytes(65536, kv, tail=256, resident=4096, batch=4,
                                                  layer_lo=22, draft_rows=(4,) * 5, prefill_rows=129)
                    self.assertEqual(stage["backing"], 25 * 510 * group)
                    self.assertEqual(stage["staging"], 2 * group + 8192 * (page + 4) + 512)
                    self.assertEqual(stage["draft_backing"], 5 * (65536 * (576 if k <= 4 else 1056) + 1024))
                    self.assertEqual(fit.kv_cache_bytes(65536, kv, 256), 10 * (510 * group + 1048576))
                    self.assertEqual(fit.kv_cache_bytes(65536, kv, 256, resident=4096),
                                     10 * (1024 * page + 510 * 6148 + 32 + 1048576))

    def test_floor_rounding_and_full_coverage(self):
        def window(ctx, resident, **env):
            return fit.kvarn_stage_bytes(ctx, "kvarn4", resident=resident, env=env)["resident"]

        self.assertEqual(window(8192, 1), 4096)
        self.assertEqual(window(8192, 1, STRATA_KV_RESIDENT_MIN="1025"), 1028)
        self.assertEqual(window(8192, 1, STRATA_KV_RESIDENT_MIN="1023"), 4096)
        self.assertEqual(window(8192, 4097), 4100)
        self.assertEqual(window(8192, 4097, STRATA_KV_MAIN_OFF="0"), 0)
        self.assertEqual(window(4096, 1), 0)
        self.assertEqual(window(8192, 8189), 0)
        self.assertEqual(window(8193, 8192), 8192)
        self.assertEqual(window(8193, 8193), 0)
        self.assertEqual(window(8193, 0), 0)

    def test_session_sizing_and_stage_split(self):
        args = dict(ctx=524288, kv="kvarn4", resident=196608, batch=4, prefill_rows=256,
                    batch_groups=2, batch_max_t=4, piped_group_rows=4)
        first = fit.kvarn_stage_bytes(**args, layer_hi=22)
        last = fit.kvarn_stage_bytes(**args, layer_lo=22, draft_rows=(4,) * 5)
        self.assertEqual(first["sessions"], 5)
        self.assertEqual(first["qsa_layers"], last["qsa_layers"])
        self.assertEqual(first["qsa_layers"], 5)
        self.assertEqual(first["backing"], 25 * 4095 * 71680)
        self.assertEqual(first["qsa"], last["qsa"])
        self.assertEqual(first["recurrent"] - last["recurrent"], 5 * 4 * (524288 + 24576) * 4)
        self.assertEqual(first["identity"], 524288)
        self.assertEqual(first["staging"], 2 * 71680 + 8192 * 2052 + 512)
        self.assertEqual(first["draft"], 0)
        self.assertEqual(last["draft_backing"], 5 * (524288 * 576 + 1024))
        self.assertEqual(first["ple_shadow"], 4 * 294912)
        self.assertEqual(last["ple_shadow"], 0)
        for stage in (first, last):
            self.assertEqual(stage["slot_buffers"], 61696)
            self.assertEqual(stage["deferred"], 18190592)
            self.assertEqual(stage["batch_mapped"], 224)
            self.assertEqual(stage["device"], sum(stage[k] for k in (
                "qsa", "recurrent", "draft", "staging", "identity", "slot_buffers", "ple_shadow", "deferred")))
        self.assertEqual(last["pinned"], last["backing"] + last["draft_backing"] + 30 * 84 + 224)
        solo = fit.kvarn_stage_bytes(524288, "kvarn4", resident=196608, layer_hi=22, prefill_rows=256)
        self.assertEqual(first["qsa"], 5 * solo["qsa"])
        self.assertEqual(first["staging"], solo["staging"])
        self.assertEqual(first["session_work"], 5 * solo["session_work"])
        self.assertEqual(first["session_bytes"], solo["session_bytes"])
        self.assertEqual(first["session_bytes"], solo["session_work"] + solo["qsa"] + solo["recurrent"])
        self.assertEqual(first["known_device"], first["device"] + first["session_work"])
        self.assertEqual(first["draft_work"], 0)
        self.assertEqual(last["known_device"], last["device"] + last["session_work"] + last["draft_work"])
        self.assertEqual(last["draft_work"], 53274368)
        self.assertEqual(last["draft_residual_bytes"], 4 * 4 * 8192 * 4)
        self.assertEqual(last["backing_bytes"] * 5, last["backing"])
        self.assertEqual(last["known_pinned"], last["pinned"] + 5 * (6 * 64 + 43 * 4 * 4))
        for name in ("slot_buffers", "ple_shadow", "deferred", "batch_mapped"):
            self.assertEqual(solo[name], 0)

    def test_batch_history_follows_layer_one(self):
        args = dict(ctx=16384, kv="kvarn4", batch=4, batch_max_t=4)
        first = fit.kvarn_stage_bytes(**args, layer_hi=1)
        second = fit.kvarn_stage_bytes(**args, layer_lo=1)
        without_ple = fit.kvarn_stage_bytes(**args, layer_lo=1, ple_ready=False)
        self.assertEqual(first["ple_shadow"], 0)
        self.assertEqual(first["deferred"], 0)
        self.assertEqual(first["batch_mapped"], 112)
        self.assertEqual(second["device"] - without_ple["device"], 4 * 294912)
        self.assertEqual(second["pinned"], without_ple["pinned"])

    def test_split_deferred_commit_rows(self):
        args = dict(ctx=16384, kv="kvarn4", layer_lo=22, batch=12, batch_max_t=8)
        serial = fit.kvarn_stage_bytes(**args)
        piped = fit.kvarn_stage_bytes(**args, batch_groups=2)
        self.assertEqual(piped["slot_buffers"], 512 + 12 * 15360)
        self.assertEqual(piped["device"] - serial["device"], 27286016)
        self.assertEqual(piped["pinned"] - serial["pinned"], 496)
        # Four slots still need at least eight saved rows without MTP.
        small = dict(ctx=16384, kv="kvarn4", layer_lo=22, batch=4, batch_groups=2)
        self.assertEqual(fit.kvarn_stage_bytes(**small)["deferred"], 18190592)
        self.assertEqual(fit.kvarn_stage_bytes(**small, piped_group_rows=8)["deferred"], 36380928)

    def test_prompt_tile_rounding_and_ownership(self):
        def estimate(rows, **env):
            return fit.kvarn_stage_bytes(16384, "kvarn8", resident=4096, prefill_rows=rows, env=env)

        tile = 8192 * 4100 + 512
        group = 8 * (8 * 2048 + 768)
        self.assertEqual(estimate(0)["staging"], 0)
        self.assertEqual(estimate(0)["identity"], 0)
        self.assertEqual(estimate(1)["staging"], tile + group)
        self.assertEqual(estimate(128)["staging"], tile + group)
        self.assertEqual(estimate(129)["staging"], tile + 2 * group)
        self.assertEqual(estimate(129)["staging_owned"], 0)
        owned = estimate(129, STRATA_KV_STAGE_OWN="1")
        self.assertEqual(owned["staging_owned"], owned["staging"])
        self.assertEqual(owned["device"], estimate(129)["device"])
        self.assertEqual(fit.kvarn_stage_bytes(16384, "kvarn8")["staging"], 0)

    def test_no_owned_qsa_uses_placeholder(self):
        stage = fit.kvarn_stage_bytes(16384, "kvarn8", layer_lo=0, layer_hi=3, resident=4096)
        self.assertEqual(stage["qsa_layers"], 0)
        self.assertEqual(stage["backing"], 16384 * 1056 + 1024)
        self.assertGreater(stage["qsa"], 16384 * 256)

    def test_draft_ring_independent_of_target(self):
        args = dict(ctx=65536, kv="kvarn5", resident=4096, draft_rows=(4,))
        ordinary = fit.kvarn_stage_bytes(**args)
        main_off = fit.kvarn_stage_bytes(**args, env={"STRATA_KV_MAIN_OFF": "1"})
        ring_off = fit.kvarn_stage_bytes(**args, env={"STRATA_KV_RING_OFF": "1"})
        self.assertEqual(main_off["resident"], 0)
        self.assertEqual(main_off["backing"], 0)
        self.assertEqual(main_off["draft_backing"], 65536 * 1056 + 1024)
        self.assertEqual(main_off["draft"], ordinary["draft"])
        self.assertEqual(ring_off["draft_backing"], 0)
        self.assertGreater(ring_off["draft"], ordinary["draft"])
        self.assertEqual(ring_off["draft"], fit.kvarn_stage_bytes(**args, mtp_window=65536)["draft"])
        self.assertEqual(ring_off["draft"], fit.kvarn_stage_bytes(**args, mtp_window=65535)["draft"])

    def test_exact_only_and_validation(self):
        stage = fit.kvarn_stage_bytes(8192, "kvarn4", tail=8192, resident=4096)
        self.assertEqual(stage["backing"], 10 * 256)
        self.assertEqual(stage["staging"], 32 * 71680 + 8192 * 2052 + 512)
        for kw in (dict(tail=129), dict(tail=8320), dict(resident=-1), dict(layer_lo=40),
                   dict(batch=-1), dict(draft_rows=(4, 4)), dict(verify_max_t=3), dict(prefill_rows=-1),
                   dict(batch=4, batch_groups=2), dict(layer_hi=22, batch=3, batch_groups=2),
                   dict(batch_max_t=0), dict(piped_group_rows=4)):
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                fit.kvarn_stage_bytes(8192, "kvarn4", **kw)
        with self.assertRaises(ValueError):
            fit.kv_cache_bytes(8192, "int8", resident=4096)

    def test_deferred_gdn_only_charges_slot_layers(self):
        args = dict(ctx=16384, kv="kvarn4", layer_hi=22, batch=4)
        off = fit.kvarn_stage_bytes(**args, env={"STRATA_GDN_DEFERRED": "0"})
        on = fit.kvarn_stage_bytes(**args, env={"STRATA_GDN_DEFERRED": "1"})
        self.assertEqual(on["known_device"] - off["known_device"], 4 * 17 * 32 * 8228)
        self.assertEqual(on["pinned"], off["pinned"])


class KvarnLaunchMemoryTest(unittest.TestCase):
    def setUp(self):
        self.s = settings.LaunchSettings(
            family=settings.QWEN4_FAMILY, model="UD-IQ4_XS", kv="kvarn4", context=524288,
            parallel=4, mtp="on", kv_resident=196608, gpus=[0, 1],
            extra={"--batch-groups": "2", "--batch-mtp": "on", "--layer-split": "22",
                   "--prefill": "256", "--spec": "2", "STRATA_BATCH_MTP": "0", "STRATA_PIPED_MTP": "1"})

    @mock.patch.dict(os.environ, {}, clear=True)
    def test_explicit_budget_and_presence_switches(self):
        text = settings.kvarn_memory(self.s)
        for part in ("13,996.58 MiB", "5 requested MTP drafters", "1,440.00 MiB", "16.17 MiB per stage",
                     "5,561.9 MiB", "5,662.4 MiB", "runtime peak measurements"):
            self.assertIn(part, text)
        with mock.patch.dict(os.environ, STRATA_KV_RING_OFF="0", STRATA_KV_STAGE_OWN="0"):
            text = settings.kvarn_memory(self.s)
            self.assertIn("allocated separately", text)
            self.assertIn("0.00 MiB of pinned backing", text)
            self.assertNotIn("1,440.00 MiB", text)
        with mock.patch.dict(os.environ, STRATA_KV_MAIN_OFF="0"):
            text = settings.kvarn_memory(self.s)
            self.assertIn("fully resident", text)
            self.assertIn("1,440.00 MiB", text)
            self.assertNotIn("Staging uses", text)

    @mock.patch.dict(os.environ, {}, clear=True)
    def test_automatic_layout_and_draft_selection(self):
        text = settings.kvarn_memory(self.s.copy(extra={}, mtp="auto"))
        self.assertIn("Automatic placement", text)
        self.assertIn("Automatic drafting", text)
        self.assertNotIn("Layers ", text)
        self.assertNotIn("requested MTP", settings.kvarn_memory(self.s.copy(mtp="off")))
        serial = self.s.copy(extra={"--layer-split": "22", "--batch-groups": "1"})
        self.assertIn("288.00 MiB of pinned backing", settings.kvarn_memory(serial))

    def test_profile_summary_uses_config_and_user_args(self):
        from strata_cli.launch import runner
        from tests.terminal.launch_support import Home, catalog
        from tests.terminal.test_qwen4_parallel_backend import HW_NVIDIA
        with Home() as home:
            events = []
            launch = runner.Runner(self.s.copy(extra={}, mtp=None), catalog=catalog(HW_NVIDIA), emit=events.append)
            cfg = Path(home.base) / "cfg.json"
            cfg.write_text(json.dumps(dict(
                exe="component:strata-q4-lite", arch="qwen4exp_q4_lite", model_name="qwen4-35b-a3b-ud-iq4_xs",
                tokenizer="tokenizer", gpu=[0, 1], layer_split="22", qwen4_mtp="sidecar", qwen4_mtp_spec=2,
                args=["--native", "trunk.gguf", "--batch-mtp", "--batch-groups", "2", "--prefill", "4096"],
                user_args=["--prefill", "256"], env={"STRATA_PIPED_MTP": "1"})), encoding="utf-8")
            launch.ensure_profile(cfg)
            self.assertIn("5 requested MTP drafters", events[-1].text)
            self.assertIn("16.17 MiB per stage", events[-1].text)
