"""The classic Windows console and the launch screens: Cascadia Mono is switched on once when it is installed, never elsewhere."""

from __future__ import annotations

import contextlib
import os
import unittest
from unittest import mock

from strata_cli import consoleinfo
from strata_cli.launch import widgets


class CascadiaLook(unittest.TestCase):
    def setUp(self):
        consoleinfo.forget()
        self.addCleanup(consoleinfo.forget)

    def classic(self, *, installed: bool, switched: bool, fonts) -> mock.Mock:
        """The classic console with the given facts for the rest of the test; the switch_font mock."""
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        for patch in (mock.patch.object(consoleinfo, "legacy_console", return_value=True), mock.patch.object(consoleinfo.os, "name", "nt"),
                      mock.patch.dict(os.environ, {"STRATA_GLYPHS": ""}),
                      mock.patch.object(consoleinfo, "cascadia_installed", return_value=installed),
                      mock.patch.object(consoleinfo, "console_font", side_effect=fonts)):
            stack.enter_context(patch)
        return stack.enter_context(mock.patch.object(consoleinfo, "switch_font", return_value=switched))

    def test_the_font_is_switched_once_when_cascadia_is_installed(self):
        switch = self.classic(installed=True, switched=True, fonts=["Consolas"])
        self.assertTrue(consoleinfo.cascadia_look())
        switch.assert_called_once_with("Cascadia Mono")
        self.assertTrue(consoleinfo.cascadia_look())
        switch.assert_called_once()

    def test_a_window_already_in_cascadia_is_left_as_it_is(self):
        switch = self.classic(installed=True, switched=True, fonts=["Cascadia Mono"])
        self.assertTrue(consoleinfo.cascadia_look())
        switch.assert_not_called()

    def test_without_cascadia_or_when_the_switch_fails_the_screens_draw_ascii(self):
        for installed, switched in ((False, False), (True, False)):
            with self.subTest(installed=installed):
                consoleinfo.forget()
                self.classic(installed=installed, switched=switched, fonts=["Lucida Console"])
                self.assertFalse(consoleinfo.cascadia_look())
                with mock.patch.dict(os.environ, {"TERM": "xterm"}):
                    self.assertFalse(widgets.unicode_ok())

    def test_never_in_windows_terminal_linux_or_mac(self):
        with mock.patch.object(consoleinfo, "legacy_console", return_value=False), mock.patch.object(consoleinfo, "switch_font") as switch:
            self.assertFalse(consoleinfo.cascadia_look())
            switch.assert_not_called()
        env = {k: v for k, v in os.environ.items() if k not in ("WT_SESSION", "TERM_PROGRAM", "STRATA_GLYPHS")}
        env["WT_SESSION"] = "x"
        with mock.patch.dict(os.environ, env, clear=True), mock.patch.object(consoleinfo.os, "name", "nt"), \
                mock.patch.object(consoleinfo.sys, "platform", "win32"):
            self.assertFalse(consoleinfo.legacy_console())
        with mock.patch.dict(os.environ, {}, clear=True), mock.patch.object(consoleinfo.os, "name", "posix"), \
                mock.patch.object(consoleinfo.sys, "platform", "linux"):
            self.assertFalse(consoleinfo.legacy_console())
        with mock.patch.object(consoleinfo.os, "name", "posix"):
            self.assertIsNone(consoleinfo.console_font())
            self.assertFalse(consoleinfo.switch_font())
            self.assertFalse(consoleinfo.cascadia_installed())

    def test_a_forced_look_is_never_switched(self):
        with mock.patch.object(consoleinfo.os, "name", "nt"), mock.patch.dict(os.environ, {"STRATA_GLYPHS": "solid"}), \
                mock.patch.object(consoleinfo, "switch_font") as switch:
            self.assertFalse(consoleinfo.cascadia_look())
            switch.assert_not_called()


if __name__ == "__main__":
    unittest.main()
