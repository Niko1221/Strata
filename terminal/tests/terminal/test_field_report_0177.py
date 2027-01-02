"""Three things a field report found (Control 0.1.75.2, RTX 5060 Ti 16 GB, Windows 11, Qwen4 UD-IQ3_XXS GGUF).

R1  `strata launch --tune thorough` said nothing and tuned nothing for a Qwen4 GGUF build, then reported success; `strata tune auto` works on the same profile.
R2  `strata tune auto ... --allow-small-differences` died with an unhandled http.client.BadStatusLine "GET /health HTTP/1.1": a probe of a port nothing listens on can connect a socket to itself
    (Windows, ephemeral range) and read its own request back. A health probe treats that as "not ready yet", and the tuner's engines use ports outside the ephemeral range.
R3  `strata launch --stop` said "server_stop_failed" for a server that went down seconds later.

    python -m pytest tests/terminal/test_field_report_0177.py
"""

from __future__ import annotations

import socket
import threading
import unittest
import urllib.error
from unittest import mock

from strata_cli.launch import settings as S
from strata_cli.launch.runner import Runner
from strata_control import loopback, runtime, tune_knobs
from strata_control import tune_session
from tests.terminal.launch_support import HW_12, Home, catalog

EXTRA_HW = {**HW_12, "ram_gb": 64.0, "disk_free_gb": 900.0}


class FakeProc:
    returncode = 0
    class stdout:                                           # noqa: N801 - a file-like of the tuner's one answer line
        @staticmethod
        def readlines():
            return ['{"result": {"outcome": "default_confirmed", "preset": {}}}\n']

    def poll(self):
        return 0


class LaunchTuneR1(unittest.TestCase):
    def setUp(self):
        self.home = Home().__enter__()
        self.addCleanup(self.home.__exit__, None, None, None)

    def runner(self, model, tune="thorough"):
        s = S.LaunchSettings(family="qwen4-35b-a3b", model=model, context=262144, tune=tune)
        self.lines = []
        r = Runner(s, catalog=catalog(EXTRA_HW), emit=lambda ev: self.lines.append(ev))
        return r

    def texts(self):
        return [ev.text for ev in self.lines]

    def test_a_qwen4_gguf_build_is_tuned_by_the_same_tune_as_tune_auto(self):
        for model in ("UD-IQ3_XXS", "GSQ-RCO-IQ3_XXS"):
            with self.subTest(model=model):
                r = self.runner(model)
                self.assertTrue(r.tuning_applies())
                spawned = []
                with mock.patch.object(Runner, "_spawn", lambda self, argv, **kw: spawned.append(argv) or FakeProc()), \
                        mock.patch.object(Runner, "stop_own_server_for_tuning"), mock.patch.object(Runner, "_cli", lambda self, *a: list(a)):
                    r.tune()
                self.assertEqual(len(spawned), 1, "the launch ran the tune")
                self.assertEqual(spawned[0][:2], ["tune", "auto"])
                self.assertIn("thorough", spawned[0])
                self.assertIsNotNone(r.tune_word, "the launch has a result of the tune to report")
                self.assertFalse([t for t in self.texts() if "Tuning skipped" in t])

    def test_a_model_with_no_tuning_settings_says_so_in_one_line_and_never_says_tuned(self):
        for model in ("Compact", "Balanced", "Ultra"):                              # the .strata builds
            r = self.runner(model)
            self.assertFalse(r.tuning_applies(), model)
            with mock.patch.object(Runner, "_spawn", side_effect=AssertionError("no tune may start")):
                r.tune()
            self.assertEqual([t for t in self.texts() if "Tuning" in t], ["Tuning skipped: this model has no tuning settings."], model)
            self.assertIsNone(r.tune_word, model)
            self.assertIsNone(r.s.tuned_at)

    def test_a_person_who_did_not_ask_for_tuning_hears_nothing(self):
        r = self.runner("Compact", tune="skip")
        r.tune()
        self.assertEqual(self.texts(), [])

    def test_the_plan_does_not_claim_tuning_for_a_model_that_has_none(self):
        self.assertFalse(self.runner("Compact").tuning_applies())
        self.assertTrue(self.runner("UD-Q4_K_XL").tuning_applies())


class SelfConnectR2(unittest.TestCase):
    def test_a_peer_that_is_not_http_is_not_ready_yet_not_a_crash(self):
        server = socket.socket()
        server.bind(("127.0.0.1", 0))
        server.listen(1)
        port = server.getsockname()[1]

        def answer():
            conn, _ = server.accept()
            conn.recv(4096)
            conn.sendall(b"GET /health HTTP/1.1\r\n\r\n")          # what a self-connected socket reads back: its own request
            conn.close()
        threading.Thread(target=answer, daemon=True).start()
        self.addCleanup(server.close)
        with self.assertRaises(urllib.error.URLError) as cm:
            loopback.urlopen(f"http://127.0.0.1:{port}/health", timeout=3)
        self.assertIsInstance(cm.exception, OSError, "every probe loop already retries on OSError")

    def test_the_tuners_engines_never_get_a_port_from_the_ephemeral_range(self):
        ports = {tune_session._free_port() for _ in range(40)}
        self.assertTrue(all(tune_session.PORT_LOW <= p <= tune_session.PORT_HIGH for p in ports), ports)
        self.assertLess(tune_session.PORT_HIGH, 32768, "Linux's ephemeral range starts at 32768, Windows and macOS at 49152")

    def test_the_small_differences_flag_reaches_the_plan(self):
        """The expert-cache knobs were under "Left out" in a run with --allow-small-differences: with the flag they are tried, without it they say why not."""
        def ctx(allow):
            c = tune_knobs.Context(backend="cuda", family="flash-next", gpu_count=1, vram_mib=12000, ram_gib=64, model_gib=60.0, context_tokens=131072,
                                   base_args=["--pack", "P", "--native", "m.gguf", "--expert-cache", "auto"], logical_threads=12, allow_placement=allow)
            c.facts = {"workers": 6, "slots": 3000}
            return c
        placement = {a.id for a in tune_knobs.ARMS if a.answer == "placement"}
        planned_on = {p.arm.id for p in tune_knobs.plan_arms(ctx(True), mode="thorough")[0]}
        planned_off = {p.arm.id for p in tune_knobs.plan_arms(ctx(False), mode="thorough")[0]}
        left_off = [s for s in tune_knobs.plan_arms(ctx(False), mode="thorough")[1] if s["id"] in placement]
        left_on = [s for s in tune_knobs.plan_arms(ctx(True), mode="thorough")[1] if s["id"] in placement and "allow small answer differences" in s["reason"]]
        self.assertTrue(planned_on & placement, "with the flag at least one placement knob is tried")
        self.assertFalse(planned_off & placement)
        self.assertTrue(left_off and all("allow small answer differences" in s["reason"] for s in left_off))
        self.assertEqual(left_on, [], "with the flag no knob is left out for lack of it")


class StopR3(unittest.TestCase):
    """Host._stop_child: a server that ends with a non-zero code but lets go of its port within the settle time is stopped, not failed."""

    class Child:
        pid = 4242
        returncode = None

        def __init__(self, code):
            self.code = code

        def poll(self):
            return None if self.returncode is None else self.returncode

        def send_signal(self, *a):
            pass

        def wait(self, timeout=None):
            self.returncode = self.code
            return self.code

    def host(self, code, port):
        host = runtime.Host.__new__(runtime.Host)
        host.child = self.Child(code)
        host.ready_path = None
        host.owner_write_fd = None
        host.owner_write = None
        host.shutdown_timeout = 1.0
        host.args = ["--host", "127.0.0.1", "--port", str(port)]
        host.last_teardown_s = None
        return host

    def test_exit_code_one_with_the_port_going_free_is_a_stop(self):
        probe = socket.socket()
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
        probe.listen(64)                                          # a roomy backlog: Windows answers a connect to a full one with a refusal after 2 s, as it does to a closed port
        threading.Timer(1.0, probe.close).start()                 # the engine under the server lets go of its port a second later
        out = self.host(1, port)._stop_child()
        self.assertTrue(out["ok"], out)
        self.assertEqual((out["state"], out["exit_code"], out["server_exit_code"]), ("stopped", 0, 1))
        self.assertNotIn("error", out)

    def test_exit_code_one_with_the_port_still_held_is_still_a_failed_stop(self):
        held = socket.socket()
        held.bind(("127.0.0.1", 0))
        held.listen(64)                                           # (never accepted, but the kernel completes the connects: something holds the port)
        self.addCleanup(held.close)
        with mock.patch.object(runtime, "STOP_SETTLE", 0.5):
            out = self.host(1, held.getsockname()[1])._stop_child()
        self.assertFalse(out["ok"])
        self.assertEqual((out["state"], out["error"], out["exit_code"]), ("failed", "server_stop_failed", 1))

    def test_a_clean_exit_is_unchanged(self):
        out = self.host(0, 1)._stop_child()
        self.assertEqual((out["ok"], out["state"], out["exit_code"]), (True, "stopped", 0))


if __name__ == "__main__":
    unittest.main()
