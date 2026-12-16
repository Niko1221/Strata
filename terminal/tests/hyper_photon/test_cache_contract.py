"""Check spatial generation and temporal reuse on the CPU (MSVC x64)."""

from pathlib import Path
import os
import subprocess
import tempfile
import unittest

HERE = Path(__file__).resolve().parent


class CacheContract(unittest.TestCase):
    def test_repeated_updates(self) -> None:
        with tempfile.TemporaryDirectory(dir=HERE) as folder:
            subprocess.run(
                [
                    "cl", "/nologo", "/std:c++17", "/EHsc", "/fp:strict", "/utf-8",
                    "/I" + str(HERE.parents[2] / "engine/include"),
                    str(HERE / "cache_contract.cpp"),
                ],
                cwd=folder,
                env=dict(os.environ, TMP=folder, TEMP=folder),
                check=True,
            )
            subprocess.run([str(Path(folder) / "cache_contract.exe")], check=True)
