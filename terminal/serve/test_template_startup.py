"""Invalid model chat templates fail before the engine starts, with a source-free diagnostic."""
from __future__ import annotations

import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from serve import frontend, server


class TemplateStartup(unittest.TestCase):
    def test_bad_pack_template_is_diagnosed_before_mock_engine_starts(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            tokenizer = root / "tokenizer"
            tokenizer.mkdir()
            template = tokenizer / "chat_template.jinja"
            template.write_text("{# PRIVATE TEMPLATE CONTENT #}\n{% definitely_unknown %}", encoding="utf-8")
            config = root / "run.json"
            config.write_text(json.dumps({"tokenizer": str(tokenizer), "model_name": "fixture"}), encoding="utf-8")
            output, error = io.StringIO(), io.StringIO()
            with mock.patch.dict(os.environ, {"STRATA_BLOCKING_CONSOLE": "1"}), \
                    mock.patch("strata_control.runtime.acquire_activity_lease", return_value=None), \
                    mock.patch.object(server, "Server", lambda *a, **k: mock.Mock()), \
                    mock.patch.object(server.lifeline, "install_stop_handlers"), \
                    mock.patch.object(server, "MockEngine") as engine_start, \
                    contextlib.redirect_stdout(output), contextlib.redirect_stderr(error):
                result = server.main(["--engine", "mock", "--config", str(config), "--port", "0"])

            self.assertEqual(result, 2)
            self.assertIn("chat template could not be compiled", error.getvalue())
            self.assertIn("TemplateSyntaxError", error.getvalue())
            self.assertIn("line 2", error.getvalue())
            self.assertNotIn("definitely_unknown", error.getvalue())
            self.assertNotIn("PRIVATE TEMPLATE CONTENT", error.getvalue())
            self.assertNotIn("PRIVATE TEMPLATE CONTENT", output.getvalue())
            engine_start.assert_not_called()

    def test_huggingface_generation_extension_still_compiles(self):
        with tempfile.TemporaryDirectory() as td:
            template_path = Path(td) / "chat_template.jinja"
            template_path.write_text("{% generation %}answer{% endgeneration %}", encoding="utf-8")
            template = frontend.ChatTemplate(template_path)
            self.assertEqual(template.template.render(), "answer")


if __name__ == "__main__":
    unittest.main()
