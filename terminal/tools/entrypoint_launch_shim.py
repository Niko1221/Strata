"""The `strata` command of the Docker entry-point scenario tests (test_docker_entrypoint.py): the real `strata launch` argument handling and preset store, with the
computer faked and nothing started (Runner.run answers at once). Not a product file."""
from __future__ import annotations

import sys
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from strata_cli.cli import main                      # noqa: E402
from strata_cli.launch.catalog import Catalog        # noqa: E402
from strata_cli.launch.runner import Result, Runner  # noqa: E402

HW = {"ram_gb": 64.0, "os": "Test OS", "disk_free_gb": 5000.0, "cpu": {"avx2": True, "name": "test cpu"},
      "gpus": [{"index": 0, "name": "NVIDIA GeForce RTX 5070", "vram_gb": 12.0, "usable": True, "vendor": "nvidia"}]}
RESULT = Result(profile="launch-docker", urls=["http://127.0.0.1:8080"], key=None, tune_word=None, notices=[], config="/x")

if __name__ == "__main__":
    with mock.patch.object(Catalog, "hardware", lambda self, fresh=False: dict(HW)), mock.patch.object(Runner, "run", return_value=RESULT):
        sys.exit(main(sys.argv[1:]))
