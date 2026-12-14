# Qwen4 35B on Quadro RTX 5000 and RTX 4000

Community experiment, December 13, 2026. See the [build, hardware, matched results and failed runs](../../../engine/bench/quadro-p2p/README.md) for the pinned Strata revision and the optional CUDA patch. The standard engine and its defaults are unchanged.

## Sustained generation on NVIDIA 615.78.08

The patched engine processed 130,015 fresh tokens of source code at 1,606.0 tokens/s and generated 4,000 tokens at **37.9 tokens/s**. First output arrived at 81.172 s. Generation took 105.485 s and the request took 186.628 s excluding model loading. The model accepted 2,510 of 3,153 draft tokens.

The prompt asked for a Python inventory audit tool and tests, targeting 3,200 tokens. All five inserted ID/value pairs appeared correctly in the output dictionary. The response reached the 4,000-token limit mid-test. The generated program was incomplete and was never executed. The check measures retrieval only.

The matched archive task on stock returned just 102 tokens at 87.6 tokens/s. Its prompt took 473.345 s versus 80.954 s here. The OS read 3,598.6 versus 1,836.6 MB from storage and logged 161 versus 5 major page faults (memory accesses requiring disk reads). Cache state was uncontrolled. The question, context allocation and output length also changed. Each observation is a single run. There is no corresponding sustained nvdriver trial.

## Reproduction

Use a fresh local server for each task with the [experimental build](../../../engine/bench/quadro-p2p/README.md#rebuild-the-experiment) on port 18087. The [settings and response metrics](sustained.json) use placeholders for model paths. Use 131,072 context tokens for repeated and archive, then 135,168 for sustained to allow room for the answer. Keep the tokenizer, model and layer split fixed. Use the src directory from llama.cpp revision 2ed8d0971bdc7b488dd58d21fd6ce1a0dc2b5737. The script sends local source excerpts to the loopback server.

Run from this directory, setting LLAMA_SRC to that src directory. Restart the server between commands.

```sh
python3 run_long.py repeated
python3 run_long.py archive --src "$LLAMA_SRC"
python3 run_long.py sustained --src "$LLAMA_SRC"
```

The script uses the existing Strata chat client with temperature zero and thinking disabled. It sizes prompts to within 100 tokens of 130,000. The chat endpoint counted one more token than the sizing endpoint for sustained. The sustained check looks for literal quoted pairs and can miss equivalent formatting. Check the reported output length before comparing results.

For the [short suite](../../../engine/bench/quadro-p2p/requests.csv), use terminal/tools/strata_bench.py on the Python import path with a fresh server for each configuration.

```python
from strata_bench import Suite, summary_metrics

suite = Suite("http://127.0.0.1:18087", "", 131072, 5, False)
suite.warm_up()
suite.run_chat()
suite.run_prompt(4096, "4K")
suite.run_prompt(16384, "16K")
print(summary_metrics(suite.out))
```

[Transfer log excerpts](transfers.txt) include the first matching line of each kind per phase. Short phases include warm-up. Transfers and generation timings can refer to different requests in those phases. [Raw summaries](../../../engine/bench/quadro-p2p/results.json) and the CSV use seconds for times ending in _s, milliseconds for _ms and tokens per second for _tps. Run and chat prompt numbers start at zero.
