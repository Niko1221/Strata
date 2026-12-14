"""Check a single Q4 Lite process's stderr without a GPU.

    python -I -B q4_precapture.py selftest
    python -I -B q4_precapture.py path/to/stderr.log

This checks graph preparation and the measured interval. Compare generated IDs
and accepted prefixes against the baseline separately.
"""

from collections import Counter
import re
import sys
from pathlib import Path


SELECTED = re.compile(r"STRATA_Q4_PRECAPTURE=1 linear=([0-9,]+) \(capture only\)")
WINDOW = re.compile(r"strata verify: captured the (\d+)-token window ")
PHASE = re.compile(
    r"Q4 precapture phase=(serve-ready|serve-after-prefill|cli-after-prefill) "
    r"stages=(\d+) tree_max=(\d+) prepare_ms=(\d+\.\d+) prepare_instantiations=(\d+) status=ready"
)
DECODE = re.compile(r"Q4 precapture decode_instantiations=(\d+) fallback=(\d+)")


def check(log):
    selections = SELECTED.findall(log)
    if len(selections) != 1 or "strata serve: window warm-up:" in log:
        raise ValueError("expected one capture-only process and no dummy warm-up")
    widths = [int(t) for t in selections[0].split(",")]
    if not widths or widths[0] != 1 or widths != sorted(set(widths)):
        raise ValueError("invalid linear width list")
    windows = Counter()
    initial = None
    deferred = False
    waiting_for_decode = False
    decoded = 0
    for line in log.splitlines():
        if "Q4 precapture deferred until head restore" in line:
            if deferred or initial is not None:
                raise ValueError("unexpected deferred head restore")
            deferred = True
        if "Q4 precapture skipped" in line:
            raise ValueError("unsupported capture configuration")
        if window := WINDOW.search(line):
            if waiting_for_decode:
                raise ValueError("a verify window was captured during decode")
            windows[int(window[1])] += 1
        if "Q4 precapture phase=" in line:
            phase = PHASE.search(line)
            if not phase or waiting_for_decode:
                raise ValueError("failed, incomplete or fallback preparation")
            name, stages, tree = phase[1], int(phase[2]), int(phase[3])
            if initial is None:
                if ((name == "serve-after-prefill") != deferred or (deferred and stages != 1)
                        or stages < 1 or tree > 8 or (tree and stages != 1)):
                    raise ValueError("unexpected initial graph plan")
                initial = name
                expected = Counter(widths) + Counter(range(2, tree + 1))
                # Long-context QSA can add a second set of window graphs.
                counts = [Counter({t: n * stages * variants for t, n in expected.items()}) for variants in (1, 2)]
                commits = stages * (1 + int(tree >= 2))
                if windows not in counts or int(phase[5]) != sum(windows.values()) + commits:
                    raise ValueError("missing or unexpected linear, tree or commit graphs")
            elif initial == "cli-after-prefill" or name != "serve-after-prefill":
                raise ValueError("unexpected repeated preparation")
            windows.clear()
            waiting_for_decode = name != "serve-ready"
        if "Q4 precapture decode_instantiations=" in line:
            decode = DECODE.search(line)
            if not waiting_for_decode or not decode or decode.groups() != ("0", "0"):
                raise ValueError("dynamic decode graph, fallback or missing preparation")
            decoded += 1
            waiting_for_decode = False
    if not decoded or waiting_for_decode or windows:
        raise ValueError("incomplete measurement")
    return decoded


def selftest():
    start = "strata verify: STRATA_Q4_PRECAPTURE=1 linear=1,2 (capture only)\n"
    windows = "".join(f"strata verify: captured the {t}-token window (upload no error)\n" for t in (1, 2))
    base = "strata verify: Q4 precapture "
    serve = base + "phase=serve-ready stages=2 tree_max=0 prepare_ms=1.250 prepare_instantiations=6 status=ready\n"
    cli = base + "phase=cli-after-prefill stages=1 tree_max=2 prepare_ms=1.250 prepare_instantiations=5 status=ready\n"
    after = base + "phase=serve-after-prefill stages=2 tree_max=0 prepare_ms=0.010 prepare_instantiations=0 status=ready\n"
    done = base + "decode_instantiations=0 fallback=0\n"
    good = start + windows * 2 + serve + (after + done) * 2
    assert check(good) == 2
    assert check(start + windows + windows.splitlines(keepends=True)[1] + cli + done) == 1
    alias = (start + base + "deferred until head restore\n" + windows
             + after.replace("stages=2", "stages=1").replace("instantiations=0", "instantiations=3") + done)
    assert check(alias) == 1
    for bad in (good.replace(windows, "", 1), good.replace("=6 status", "=5 status"),
                alias.replace("deferred until head restore", "unexpected"), good + base + "skipped (bit-plane head)",
                good.replace("decode_instantiations=0", "decode_instantiations=1"),
                good.replace("status=ready", "status=fallback"), good + after,
                good.replace(done, windows + done), good + "strata serve: window warm-up: unexpected"):
        try:
            check(bad)
        except ValueError:
            continue
        raise AssertionError("bad capture log accepted")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: q4_precapture.py selftest | stderr.log")
    if sys.argv[1] == "selftest":
        selftest()
        print("Q4 precapture synthetic log checks passed")
    else:
        try:
            n = check(Path(sys.argv[1]).read_text(encoding="utf-8", errors="replace"))
        except (OSError, ValueError) as exc:
            sys.exit(f"Q4 precapture check failed: {exc}")
        print(f"Q4 precapture passed for {n} decode interval(s)")
