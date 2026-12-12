# Engine log status

No separate engine log excerpt was retained for this run.

The benchmark used a server that was already running, so the runner did not start the server or capture its startup log. No historical log lines have been reconstructed or invented.

The per-request `results.json` contains structured engine timing fields (`prompt_ms`, `decode_ms`, `prompt_tps`, and `decode_tps`) and client timing fields (`ttft_s`, `total_s`). These are the retained measurement evidence, but they are not a substitute for raw engine log lines.

This is a known limitation of the report.
