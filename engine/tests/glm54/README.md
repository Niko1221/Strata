# glm54 engine tests

* `gen_fixture.py` — builds the tiny `glm-loop` fixture GGUF (structurally identical to
  GLM-5.4: absorbed MLA, DSA indexer, two-cycle loop region with gates, sigmoid-MoE with a
  shared expert) and the NumPy reference. The engine's greedy continuation must match the
  reference token-for-token:

      python gen_fixture.py
      strata-universal --model glm54_tiny.gguf --tokens 5,11,23,3 --n 6 --temp 0 --gpus 0
      # expect: gen: 12 30 4 43 15 15          (expected.json)
      # with --ngram-table glm54_ple_table.gguf:
      # expect: gen: 4 54 54 20 54 0           (expected_ple.json)

* `run_benchmarks.py` — real-model reasoning/structured-output benchmarks (π > 3.05 proof
  without assuming 3.14159, pelican-on-a-bicycle SVG, pagoda SVG). Requires the 185 GB
  AtomicChat IQ1_M shard set; tokenize → engine → detokenize with the glm4 tokenizer.

`STRATA_GLM54_TRACE=1` prints per-visit checksums (embedding, q path, KV row, attention
out, block end, MoE expert choices) to localize any divergence.
