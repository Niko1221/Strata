"""serve/hip_graph_env.py: an engine on an RX 6000 card (gfx103x) runs with DEBUG_HIP_GRAPH_SEGMENT_SCHEDULING=0; nothing elsewhere."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

TERMINAL = Path(__file__).resolve().parents[1]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

from serve import hip_graph_env as G  # noqa: E402

RX6000 = ["gfx1030", "gfx1031", "gfx1032"]
RX7000 = ["gfx1100", "gfx1101", "gfx1102", "gfx1151"]
RX9000 = ["gfx1200", "gfx1201"]
HIP = {"exe": "component:strata", "backend": "hip", "parallel": 2}
HIP_SINGLE = {"exe": "component:strata", "backend": "hip"}


def run(cfg, env=None, *, cards=None, built=None, platform="linux"):
    env = {} if env is None else dict(env)
    return G.with_gfx103_graph_env(cfg, env, cards=cards, built=built, platform=platform, announce=False)


class Gfx103(unittest.TestCase):
    def test_rx6000_package_gets_it(self):
        self.assertEqual(run(HIP, built=RX6000, cards={}).get(G.GRAPH_SEGMENT_ENV), "0")

    def test_gfx1030_card_gets_it(self):
        self.assertEqual(run(HIP, built=[], cards={0: "gfx1030"}).get(G.GRAPH_SEGMENT_ENV), "0")

    def test_gfx1031_card_gets_it(self):
        self.assertEqual(run(HIP, built=[], cards={0: "gfx1031:xnack-"}).get(G.GRAPH_SEGMENT_ENV), "0")

    def test_single_chat_and_windows_stay_off(self):
        # A11 (#10357): single-chat and Windows never set DEBUG_HIP_GRAPH_SEGMENT_SCHEDULING=0
        self.assertNotIn(G.GRAPH_SEGMENT_ENV, run(HIP_SINGLE, built=RX6000, cards={0: "gfx1030"}, platform="linux"))
        self.assertNotIn(G.GRAPH_SEGMENT_ENV, run(HIP, built=RX6000, cards={0: "gfx1030"}, platform="win32"))

    def test_person_value_wins(self):
        env = run(HIP, {G.GRAPH_SEGMENT_ENV: "1"}, built=RX6000, cards={0: "gfx1031"})
        self.assertEqual(env[G.GRAPH_SEGMENT_ENV], "1")

    def test_mixed_pc_follows_the_visible_card(self):
        cards = {0: "gfx1100", 1: "gfx1031"}                       # BOXIA: RX 7900 XT + RX 6700 XT
        self.assertEqual(run(HIP, {"HIP_VISIBLE_DEVICES": "1"}, built=[], cards=cards).get(G.GRAPH_SEGMENT_ENV), "0")
        self.assertNotIn(G.GRAPH_SEGMENT_ENV, run(HIP, {"HIP_VISIBLE_DEVICES": "0"}, built=[], cards=cards))


class Elsewhere(unittest.TestCase):
    def test_rdna3_absent(self):
        self.assertNotIn(G.GRAPH_SEGMENT_ENV, run(HIP, built=RX7000, cards={0: "gfx1100"}))

    def test_strix_halo_absent(self):
        self.assertNotIn(G.GRAPH_SEGMENT_ENV, run(HIP, built=RX7000, cards={0: "gfx1151"}))

    def test_rdna4_absent(self):
        self.assertNotIn(G.GRAPH_SEGMENT_ENV, run(HIP, built=RX9000, cards={0: "gfx1201"}))

    def test_cuda_absent(self):
        self.assertNotIn(G.GRAPH_SEGMENT_ENV, run({"exe": "component:strata", "backend": "cuda"}, built=RX6000, cards={0: "gfx1031"}))

    def test_metal_and_sycl_absent(self):
        for be in ("metal", "sycl"):
            self.assertNotIn(G.GRAPH_SEGMENT_ENV, run({"backend": be}, built=RX6000, cards={0: "gfx1031"}))

    def test_nothing_readable_absent(self):
        self.assertNotIn(G.GRAPH_SEGMENT_ENV, run(HIP, built=[], cards={}))


class ChildEnv(unittest.TestCase):
    """serve.server.child_env passes it on for a HIP config on an RX 6000 card (hip_graph_env hooked after the config's env)."""

    def test_child_env_hook(self):
        import os
        from unittest import mock
        from serve import server
        cfg = {"exe": "component:strata", "backend": "hip", "gpu": 0, "env": {}}
        clean = {k: v for k, v in os.environ.items() if k != G.GRAPH_SEGMENT_ENV}
        with mock.patch.dict(os.environ, clean, clear=True):
            with mock.patch.object(G, "wants_env", return_value=True):
                self.assertEqual(server.child_env(cfg).get(G.GRAPH_SEGMENT_ENV), "0")
            with mock.patch.object(G, "wants_env", return_value=False):
                self.assertNotIn(G.GRAPH_SEGMENT_ENV, server.child_env(cfg))


if __name__ == "__main__":
    unittest.main()
