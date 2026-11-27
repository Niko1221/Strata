"""Exercise failure cancellation with real NCCL, then verify host exchanges.

FNX_RCCL_LIB may name the installed libnccl.so.2. No model or serving process.
Each case has its own process and an external timeout, so a regression fails CTest.
"""
import ctypes.util
import os
import subprocess
import sys
import time

binary, proxy = sys.argv[1:]
real = os.environ.get("FNX_RCCL_LIB") or ctypes.util.find_library("nccl")
if not real:
    print("SKIP: no runtime NCCL library")
    sys.exit(77)
env = dict(os.environ, FNX_TEST_NCCL_REAL=real, CUDA_MODULE_LOADING="EAGER")
for mode in ["control", "missing-library", "blocking-config", "init-error", "missing-rank", "rank-error", "async-error", "wrong-sum"]:
    env["FNX_TEST_NCCL_FAULT"] = mode
    env["NCCL_COMM_BLOCKING"] = "1" if mode == "blocking-config" else "0"
    env["FNX_RCCL_LIB"] = real if mode in ("control", "blocking-config") else ("/nonexistent/split-test-nccl.so" if mode == "missing-library" else proxy)
    started = time.monotonic()
    result = subprocess.run([binary, "--nccl" if mode == "control" else "--nccl-fallback"], env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=45)
    print(mode, f"{time.monotonic() - started:.3f}s", result.stdout, flush=True)
    if result.returncode == 77:
        sys.exit(77)
    if result.returncode:
        sys.exit(result.returncode)
    if mode not in ("control", "missing-library", "blocking-config") and "abort communicator" not in result.stdout:
        raise RuntimeError("failed run did not cancel its communicators")
    expected = {"blocking-config": "prevents bounded startup", "init-error": "internal error", "missing-rank": "timeout",
                "rank-error": "internal error", "async-error": "asynchronous error",
                "wrong-sum": "sum was wrong"}
    if mode in expected and expected[mode] not in result.stdout:
        raise RuntimeError("failure did not reach the intended path: " + mode)
