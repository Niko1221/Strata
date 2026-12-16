"""The checked-in grammar for the native Rust `strata complete`, and (when the binary is built) its parity with Python.

`terminal/tools/cli_grammar.py` exports the argparse grammar of `strata_cli.cli.parser()` to
`terminal/crates/strata-cli/grammar.json`.  The native front end generates the bash/zsh/fish completion scripts from that
document without importing Python.  The grammar must be regenerated with every change to the CLI grammar.
"""

from __future__ import annotations

import os
import subprocess
import sys
import unittest
from pathlib import Path

from strata_cli import cli, completion

ROOT = Path(__file__).resolve().parents[2]
CRATE = ROOT / "crates" / "strata-cli"
GRAMMAR = CRATE / "grammar.json"


class Grammar(unittest.TestCase):
    def test_the_checked_in_grammar_matches_the_parser(self):
        tool = ROOT / "tools" / "cli_grammar.py"
        done = subprocess.run([sys.executable, str(tool), "--stdout"], cwd=str(ROOT), capture_output=True, text=True, timeout=120)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(GRAMMAR.read_text(encoding="utf-8"), done.stdout,
                         "regenerate: python terminal/tools/cli_grammar.py")


class NativeParity(unittest.TestCase):
    def binary(self) -> Path | None:
        explicit = os.environ.get("STRATA_RUST_CLI_BIN")
        candidates = [Path(explicit)] if explicit else []
        candidates += [CRATE / "target" / "release" / ("strata.exe" if os.name == "nt" else "strata"),
                       CRATE / "target" / "debug" / ("strata.exe" if os.name == "nt" else "strata")]
        for candidate in candidates:
            if candidate.is_file():
                return candidate
        return None

    def test_the_native_scripts_are_the_python_scripts(self):
        binary = self.binary()
        if binary is None:
            self.skipTest("the Rust front end is not built in this checkout")
        parser = cli.parser()
        for shell in completion.SHELLS:
            native = subprocess.run([str(binary), "complete", "--shell", shell], capture_output=True, text=True, timeout=60)
            self.assertEqual(native.returncode, 0, native.stderr)
            self.assertEqual(native.stdout, completion.script(parser, shell), shell)

    def test_an_unknown_shell_still_uses_the_python_error(self):
        binary = self.binary()
        if binary is None:
            self.skipTest("the Rust front end is not built in this checkout")
        native = subprocess.run([str(binary), "complete", "--shell", "powershell"], capture_output=True, text=True, timeout=60)
        self.assertEqual(native.returncode, 2)


if __name__ == "__main__":
    unittest.main()
