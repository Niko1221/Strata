"""#5948: a masked key ("sk-strata-********") copied as it is fails with "wrong or invalid API key", and a local launch that has a key on
said the key was "not needed on this computer" although the server checks it there too. The Access step says that apps on this computer
must send a key that is on (coordinator-approved wording, 11-16). (`strata connect` saying how to print the key it hid is tested in
terminal/crates/strata-launcher.)"""

from __future__ import annotations

import unittest

from tests.terminal.test_launch_tui import Base, press, text_of

KEY = "sk-strata-0123456789abcdef"


class AccessStepWords(Base):
    def reach_access(self):
        return ("enter",) * 7 + ("n",)

    def test_a_local_launch_with_a_key_says_apps_must_send_it(self):
        async def case(app, pilot, ctx):
            await press(pilot, *self.reach_access())
            self.assertEqual(app.current, "access")
            ctx.settings.access, ctx.settings.api_key = "local", KEY
            app.screen.paint()
            await press(pilot)
            text = text_of(app)
            self.assertIn("(apps on this computer must send it too; t = no key)", text)
            self.assertNotIn("(not needed on this computer)", text)
        self.run_app(case)

    def test_a_local_launch_without_a_key_keeps_its_words(self):
        async def case(app, pilot, ctx):
            await press(pilot, *self.reach_access())
            ctx.settings.access, ctx.settings.api_key = "local", None
            app.screen.paint()
            await press(pilot)
            self.assertIn("(not needed on this computer)", text_of(app))
        self.run_app(case)


if __name__ == "__main__":
    unittest.main()
