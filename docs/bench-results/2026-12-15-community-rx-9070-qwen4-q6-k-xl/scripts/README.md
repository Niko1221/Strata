# Supporting scripts

- `bench.py`: the short and long speed benchmark used for the `suffix-draft` and `kv-resident` A/B tests. It talks to `http://127.0.0.1:8080` and prints engine-reported decode/prefill rates. The default sampling is `temperature 0.6` with no seed; see the README's sampling note. Short runs do one warm-up request, then four measured repeats. Long runs generate a fresh random report ID on every request and repeat twice per invocation.
- `quality_v2.py`: the 41-item quality battery described in the README (8 code-execution tasks, 18 exact/constraint tasks, 15 retrieval tasks at 4K/16K/32K). It uses greedy decoding. The contact-data item uses synthetic example values, not a real person's details.

The copy-style benchmark script (`lookup_bench.py`) is intentionally omitted: it reads a local 120-line C++ source excerpt and includes a task prompt describing a private project. Its numeric results for the suffix-draft A/B are preserved in `../results.json`.

Run the scripts from this directory or adjust their `--port` / endpoint; no credentials or absolute local paths are required. The engine settings they assume are in `../config-sanitized.json`.
