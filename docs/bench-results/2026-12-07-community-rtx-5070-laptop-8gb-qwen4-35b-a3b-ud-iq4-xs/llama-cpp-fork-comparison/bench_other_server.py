"""Run Strata's own tools/strata_bench.py suite against a server that is NOT Strata (here: a patched llama.cpp
llama-server), for a same-machine, same-day, same-workload comparison.

The only change: strata_bench refuses a --url whose /health does not say service=strata. This wrapper replaces that
one check and nothing else; prompts, runs, timing fields (llama.cpp's own timings.prompt_per_second /
predicted_per_second) and the results format are the tool's. The README the tool writes still says "Strata server";
the submitter relabels it by hand.

    python bench_other_server.py C:\\Strata\\terminal\\current\\tools --url http://127.0.0.1:8080 --out DIR
"""
import sys

sys.path.insert(0, sys.argv.pop(1))
import strata_bench  # noqa: E402

strata_bench.is_strata = lambda base, key: True
sys.exit(strata_bench.main())
