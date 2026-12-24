"""Check spatial generation and temporal reuse on the CPU."""

from pathlib import Path
import os
import subprocess
import tempfile
import unittest

HERE = Path(__file__).resolve().parent


class CacheContract(unittest.TestCase):
    def test_repeated_updates(self) -> None:
        with tempfile.TemporaryDirectory(dir=HERE) as folder:
            include = str(HERE.parents[2] / "engine/include")
            source = str(HERE / "cache_contract.cpp")
            exe = Path(folder) / ("cache_contract.exe" if os.name == "nt" else "cache_contract")
            if os.name == "nt":
                command = ["cl", "/nologo", "/std:c++17", "/EHsc", "/fp:strict", "/utf-8", "/I" + include, source]
            else:
                command = [os.environ.get("CXX", "c++"), "-std=c++17", "-fno-fast-math", "-frounding-math",
                           "-ffp-contract=off", "-I" + include, source, "-o", str(exe)]
            subprocess.run(
                command,
                cwd=folder,
                env=dict(os.environ, TMP=folder, TEMP=folder),
                check=True,
            )
            subprocess.run([str(exe)], check=True)
