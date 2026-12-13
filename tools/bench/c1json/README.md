# C1 structured-output benchmark (one request at a time, greedy)

Seven kinds, two prompt sizes (about 1K and 8K tokens): `toolcall` (tool call with a JSON schema), `extract` (document to schema JSON), `array` (a 200-record JSON array, cut at max_new), `table` (copy a numeric table to JSON), `count` (1..600), `csv` (computed columns: n, n*n, n*n*n, fib mod 997 - the hard case), `free` (free-text control).

- `prompts/` : the generated prompts (committed), `manifest.json` lists sizes. Regenerate: `python mk_prompts.py OUT --tokenizer tokenizer.json` (seeded; sized with the Qwen4 `tokenizer-compat/tokenizer.json`).
- `c1json_run.py` : drives an engine over its line protocol (`<engine> --serve ...`), per run: decode tok/s, tokens per verify, forced tokens per verify, mean window width, verify ms, and identity of the greedy ids against a plain run (`--ref plain.json`).
- `summarize.py` : side-by-side table of result files.
- `dump_sim.py` + `engine/src/q4lite/q4_draft_sim.cpp` : replay of the host draft sources over recorded outputs without a GPU (what a window policy would accept, and the tok/s a verify-cost curve predicts).

Example (strata-q4-lite, Ultra, MTP + host drafts):

    python c1json_run.py --prompts prompts --tokenizer tokenizer.json --template chat_template.jinja --label ultra_mtp --out ultra_mtp.json --ref ultra_plain.json \
      -- strata-q4-lite --serve --model Qwen4-35B-A3B-Ultra.strata --ple-gguf Qwen4-35B-A3B-PLE-Q4.gguf --max-ctx 16384 --mtp Qwen4-35B-A3B-MTP.strata --spec 2 \
         --lookup 3 --lookup-cons 12 --lookup-max-t 8 --num-draft 15 --mtp-tail 3
