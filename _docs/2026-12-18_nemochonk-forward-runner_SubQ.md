# NemoChonk compute runner (CPU forward) - 2026-12-18 - SubQ

## Overview

Adds the first compute path for the NemoChonk-Nano-95B-A7B family (GGUF architecture `nemochonk`):
a GPU-free, header-only CPU forward in the unified `strata` engine, a reference runner that loads
the family's GGUF and speaks the engine's serve protocol, and the `strata` dispatch to it behind an
opt-in build option. The synthetic forward test covers every layer kind and the GDP / MQA /
latent-MoE / wide-residual math; no real weights were run yet (the IQ1_S download is incomplete).

## Background and requirements

- The earlier integration (2026-12-18, same day) added the family's metadata layer only:
  recognition, architecture guard, geometry, the complete layout table, and the CLI/GUI catalog
  entries marked unavailable. Nothing computed the model.
- This task: implement the first compute runner for the family in the unified engine, following the
  single-engine dispatch style (as `qwen35` and `hy4-flash` are dispatched from `generate.cpp`),
  keeping other families byte-identical.
- The owner's later priorities: run the IQ1_S GGUF being downloaded to
  `H:\Strata\models\nemochonk-iq1s`, then make it serveable on a loopback port for
  `tools/hakua/hakua_1m_pagoda_bench.py`.

## Assumptions and decisions

- No weights were on disk (the download holds a 22.4 GB `.incomplete` of ~23.9 GB), so the work is
  the code and a synthetic test, per the task's own instruction.
- The compute semantics are not documented in this repository. They were implemented from the
  tensor shapes in `family_layout.hpp` and the public NemoChonk reference implementations
  (llama.cpp's `src/models/nemochonk.cpp`, read for the graph structure only):
  - wide residual: `read(w, norm) = rms(sum_s w[s] X[s], norm)`, `write(mix, w, y)`:
    `X[s] = sum_t mix[s][t] X[t] + w[s] y`; the MoE's router and routed experts read the streams
    from before the mixer ("shortcut"), the shared expert the FFN input;
  - GDP: `silu(conv1d4([Wq x | Wk x | Wv x]))`, l2-normalized q/k, `beta = sigmoid(Wb x)`,
    `g = softplus(Wa x + dt) * A`, three delta-rule updates with decay on the first and the read on
    the last, Mamba-2 output gate, per-v-head RMS norm, output projection;
  - attention: MQA, no positional encoding, DeepSeek-style sparse indexer when the context exceeds
    `indexer.top_k`;
  - FFN: clamped squared ReLU `(16 tanh(relu(x)/16))^2`, latent shortcut MoE with normalized
    sigmoid routing, score-space router bias, one shared expert.
  These are documented in `forward.hpp`'s header and marked as the shape-derived reading; a golden
  comparison against the reference implementation has not been run.
- The runner is opt-in (`STRATA_BUILD_NEMOCHONK=OFF` by default): a new feature is opt-in and the
  default `strata` binary stays byte-identical.
- The catalog (`nemochonk-sources.json` `released: false`) and the refusal sentence were NOT
  changed: the runner has not loaded the real model end to end yet. Only a synthetic file was run.
- The forward refuses anything that does not match the shapes it needs (a tensor is checked by name,
  rows and columns), so a file of a different variant fails with a precise message instead of being
  mis-read.

## Files changed

Engine:

- `engine/include/strata/nemochonk/forward.hpp` (new) - the CPU forward: `Mat` / `WeightSource` /
  `Config` / `Model` (one decode step at a time, recurrent state in the model).
- `engine/include/strata/nemochonk/engine.hpp` (new) - `config_from_gguf` (geometry + the numeric
  keys) and the `run` declaration.
- `engine/src/nemochonk/nemochonk_main.cpp` (new) - the GGUF-backed `WeightSource` (rows
  dequantized on demand through the quant layer), the sampler, the serve protocol, the CLI.
- `engine/src/nemochonk/nemochonk_cli.cpp` (new) - `strata-nemochonk`'s main.
- `engine/src/program/generate.cpp` - the include, the dispatch
  (`if (family == NemoChonk) return strata::nemochonk::run(argc, argv);`) under
  `STRATA_HAVE_NEMOCHONK`, and `nemochonk` in `--families` under the same macro.
- `engine/CMakeLists.txt` - `nemochonk_forward_test`; the `STRATA_BUILD_NEMOCHONK` option and the
  `strata_nemochonk` / `strata-nemochonk` targets linked into `strata` when it is on.
- `engine/tests/core/nemochonk_fixture.hpp` (new) - the NemoChonk metadata fixture, moved out of
  `model_family_test.cpp` so both tests share it.
- `engine/tests/core/nemochonk_forward_test.cpp` (new) - the forward test.
- `engine/tests/core/model_family_test.cpp` - uses the shared fixture (no behavior change).
- `engine/tests/core/gguf_fixture.hpp` - an optional explicit payload for a tensor (needed to write
  a tiny GGUF of real F32 values for the runner).

## Implementation details

- The forward runs one token per `Model::step`: embedding repeated over the streams, per-layer
  mixer (GDP or sparse MQA by the geometry's explicit mask), the wide-residual write, then the dense
  FFN or the latent shortcut MoE on the layers whose masks say so, and finally the head read, the
  output norm and the output projection.
- State: three-stream residual (per token, reset from the embedding), KV per attention layer,
  indexer keys per attention layer, GDP state `[h][d][d]` and conv state per GDP layer.
- The sparse indexer keeps the top `indexer_top_k` causal positions by
  `sum_h w[h] * relu(q_h . k_p)` when the context is longer than that; the attention then reads only
  those.
- The MoE router is `sigmoid`, with the bias added in score space (the Nano file's
  `router_bias_space = score`), the selected weights renormalized and scaled; the routed experts run
  on the 768-wide latent, the shared expert on the FFN input.
- Serve protocol (the same lines `strata-q36` speaks): `READY <ctx> stop`, `GEN <max_new>
  [key=value ...] <ids>` answered with `PP`, `T <id>` and a final `DONE ...`, `STOP` cancels.
  Sampling keys are temperature, top_p, top_k, min_p, the three penalties, their window and seed;
  session reuse is always 0 (the model resets per request).

## Commands run

```text
cmake -S engine -B H:\Strata\nemochonk-build -G Ninja -DCMAKE_BUILD_TYPE=Release
      -DSTRATA_BUILD_TESTS=ON -DSTRATA_NATIVE_EXPERTS=OFF -DSTRATA_ENABLE_CUDA=ON
      "-DCMAKE_CUDA_ARCHITECTURES=86;120"
      -DCMAKE_CUDA_COMPILER="C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.5/bin/nvcc.exe"
cmake --build H:\Strata\nemochonk-build --target nemochonk_forward_test
H:\Strata\nemochonk-build\nemochonk_forward_test.exe
cmake --build H:\Strata\nemochonk-build --target model_family_test
H:\Strata\nemochonk-build\model_family_test.exe
cmake --build H:\Strata\nemochonk-build --target strata-nemochonk      (with -DSTRATA_BUILD_NEMOCHONK=ON)
H:\Strata\nemochonk-build\nemochonk_forward_test.exe --emit-model H:\Strata\nemochonk-build\tiny-nemochonk.gguf
("GEN 2 1,2" and "GEN 3 temperature=0.5 top_k=2 seed=7 3,4" piped into)
H:\Strata\nemochonk-build\strata-nemochonk.exe --model H:\Strata\nemochonk-build\tiny-nemochonk.gguf --serve --ctx 64
cmake --build H:\Strata\nemochonk-build --target CMakeFiles/strata.dir/src/program/generate.cpp.obj   (background)
```

## Test and verification results

- `nemochonk_forward_test`: **ALL PASSED** - the full stack over all four layer kinds, finite
  logits, determinism, causality, a missing tensor refused by name, and the wide residual, dense
  FFN, latent shortcut MoE, GDP and indexer top-k each against a hand-computed value.
- `model_family_test`: **ALL PASSED** after the fixture move (the NemoChonk guard / geometry /
  layout cases included).
- `strata-nemochonk` built (CUDA 13.5 build, sm_86;120 configured) and loaded a synthetic F32
  `nemochonk` GGUF end to end; the serve protocol answered `READY 64 stop`, `PP`, `T` and `DONE`
  lines for piped `GEN` requests.
- Not run: the real IQ1_S weights (the download is incomplete: 22.4 of ~23.9 GB in the Hugging Face
  cache), the full `strata` binary's link (its `generate.cpp` object compile was started), and any
  golden comparison against the reference implementation.

## Residual risks

- The forward's semantics are shape-derived. The delta-rule variant (Householder steps), the exact
  l2-normalization epsilon and the indexer's scaling are the most likely to differ from the
  reference; a real-weights comparison is the only proof.
- The reference path is scalar and one token at a time: at 95B it will be very slow (seconds per
  token at best); it is not the engine for the 1M-context benchmark.
- The MoE reads every selected expert row through the quant layer per token; IQ1_S rows dequantize
  correctly through `strata_quant`, but no real file was read.
- The Python serve layer (`terminal/serve`) has no NemoChonk family registration yet, so
  `strata serve` cannot start this engine; that, and the catalog switch, wait on the real-weight
  end-to-end run.
- A concurrent process in the shared worktree committed the `engine/CMakeLists.txt` change
  (`fff184815`); the files this task touched are otherwise uncommitted.

## Next recommended actions

1. When `H:\Strata\models\nemochonk-iq1s` holds the complete IQ1_S file, run
   `strata-nemochonk --model <file> --tokens <ids> --n 1` and compare logits with the reference
   implementation; fix the semantics where they diverge.
2. Then register the family in `terminal/serve` (a `nemochonk_kind` module, the engine binary
   selection and sampling keys) so the server can start `strata-nemochonk --serve`, flip
   `terminal/data/nemochonk-sources.json` to `released: true`, and update the refusal sentence.
3. Only after that, run the pagoda / pelican benchmark against the loopback server.
