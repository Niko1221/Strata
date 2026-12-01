"""tools/pancake/spec_trace_report.py: the trace statistics and the hybrid headroom on synthetic traces.  python -m pytest tools/pancake/test_spec_trace_report.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import spec_trace_report as R  # noqa: E402


def test_selftest():
    assert R.selftest() == 0
