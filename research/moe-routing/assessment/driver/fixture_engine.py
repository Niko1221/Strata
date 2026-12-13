"""Tiny stdin/stdout fixture. No network access, files, models or GPU."""
import os
import sys
import time


def emit(line):
    print(line, flush=True)


def expect(value):
    if input() != value:
        emit("ERR wrong_wire_request")
        sys.exit(9)


if __name__ == "__main__":
    if sys.argv[1:] != ["--serve", "--fixture"] or not os.environ.get("SCENARIO"):
        sys.exit(8)
    case = os.environ["SCENARIO"]
    if case == "before_ready":
        time.sleep(1.4)
    if case == "early_exit":
        sys.exit(14)
    emit("fixture banner")
    emit("READY 4096 stop hold holdb")
    if case == "blocked_write":
        time.sleep(1.4)
    expect("GEN 2 1,2")
    if case == "warm_timeout":
        time.sleep(1.4)
    if case == "reused_signal":
        emit("REUSED 1")
    emit("REUSED 0")
    emit("T 11")
    emit("T 12")
    emit("DONE 2 2 1.0 0.1 length 0 0 " + ("1" if case == "warm_reuse" else "0"))
    expect("GEN 8 7,8,9")
    if case == "gen_timeout":
        for _ in range(14):
            emit("PP 0 3 0.0 0.0")
            time.sleep(0.1)
    if case == "err":
        emit("ERR private details should never be copied")
        sys.exit(7)
    if case == "resume_signal":
        emit("RESUME 1")
    emit("RESUME 0")
    emit("PP 3 3 1.0 3000")
    emit("REUSED 0 extra" if case == "reused_extra" else "REUSED 0")
    time.sleep(0.007)
    eos = 248044 if case == "other_eos" else 248046
    ids = [11, 22, eos]
    if case == "truncate":
        ids = list(range(8))
    if case == "missing_eos":
        ids[-1] = 33
    if case == "after_eos":
        ids = [11, eos, 22]
    for i in ids:
        emit("T " + str(i))
    if case == "eof":
        sys.exit(0)
    fields = [str(len(ids)), "3", "1.0", "2.345679", "stop", "0", "0", "0"]
    replacements = {
        "count": (0, "4"), "prompt": (1, "9"), "nan": (3, "NaN"),
        "invalid_ms": (2, "5000.0"), "invalid_decode": (3, "0.0"),
        "cancelled": (4, "cancel"), "accepted": (5, "1"),
        "offered": (6, "2"), "resume": (7, "1"), "truncate": (4, "length")}
    if case in replacements:
        i, value = replacements[case]
        fields[i] = value
    if case == "short":
        emit("DONE 3 3 1.0 2.0 stop")
    else:
        emit("DONE " + " ".join(fields) + " 0 0 0 0 0.0 3 0 chunk=2 experts_streamed=0")
    expect("QUIT")
    if case == "hang_quit":
        time.sleep(1.4)
    if case == "bad_exit":
        sys.exit(15)
