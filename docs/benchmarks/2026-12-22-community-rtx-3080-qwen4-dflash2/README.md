# Qwen4-35B-A3B with DFlash2 on one RTX 3080 20 GiB

[Read the decode report](qwen4-optimize.md) for the coding and general results,
the repeat measurements and the limits of this local CUDA build.

## Workload

Each completed pass used one client and one server. The client sent the [warm-up prompt](prompts.json)
once with a 128-token cap, then ran the four coding prompts five times, followed by
the three general prompts five times. Each group started in file order and reversed
order every round. Each request contained one user message. The database prompt was
in Chinese. The other six measured prompts were in English.

To repeat the workload, send each prompt to `POST /v1/chat/completions` with the model
ID from `GET /v1/models`, `temperature=0`, `stream=false` and `max_tokens=2048` for code
or `512` for general questions. Keep the server running between requests. Exclude
loading and the warm-up from the totals. Preserve any early stops and record failures.

## Measurement record

The local client and modified engine are outside this report. The following commands
record the December 23 run from the repository root. The client path refers to the
local checkout. The [configuration](decode.json) replaces absolute paths with
`<DATA>`, `<REPO>` and `<RUN>` for the data directory, checkout and temporary run
directory. It omits duplicate arguments and UI metadata.

```sh
.venv/bin/python terminal/serve/server.py --engine strata --config "$RUN/decode.json" --host 127.0.0.1 --port 18082
```

In a second terminal, with the same run directory, the client ran twice in sequence.

```sh
for pass in A B; do
  .venv/bin/python terminal/tools/qwen4_decode_bench.py --port 18082 --tokens 2048 --repeat 5 --output "$RUN/$pass"
done
```

[Request timings](requests.csv) follow collection order. Each row includes the round,
task, input tokens, cached tokens, output tokens, draft counts and finish reason.
The client recorded the server's `prompt_ms` as `prefill_ms` and `predicted_ms` as
`decode_ms`. It measured `wall_ms` through reading the response. [Engine excerpts](engine.txt) show
the cache allocation, warm-ups and timing lines. Generated text is omitted.

## Build and model identifiers

The local Release build used CUDA 13.0.88, `86-real`, `STRATA_GEOMETRY=q4_lite`,
`STRATA_ENABLE_CUDA=ON`, `STRATA_Q6K_EXPERTS=ON`, `STRATA_WINDOW_MAX_T=8` and
`STRATA_BUILD_TESTS=OFF`. The local changes affect GPU expert planning and CPU
handling of cache misses. The binary hash identifies the tested build. Building
the upstream commit alone will omit those changes.

The local download records match the Strata catalog for
`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`. The Q4_K_S first shard corresponds to
`fb2076cf859b596140ca665b2f51b4d5ed91568d` and the BF16 ngram file to
`57c1c9fe6aeb68330d48cbe970f17e514896ba88`. The prepared trunk and pack paths
are in the configuration.

| Local file | SHA-256 |
| --- | --- |
| CUDA engine | `3c6dae89d0680798d4d32c43eeb93cd5d8714b24bef5374c155d4db6bd05ab1b` |
| expert-profile-40x256.bin | `0e0001755c0483faeab341816dbc47e98e0cfc465b4e1d64530f6e43b8b5a628` |
| qwen4-35b-a3b-dflash2.q4_0-selq4.pack | `5998c27230a728413d0011a3f9522ea9f856b1ccd8d7f078c4a3335b62ff008b` |
| qwen4-300-800c727368.bin | `800c72736881b21ed789103758f04341eee918d4f1cc0799cf6923be7c1e8783` |
| qwen4_decode_bench.py | `bd38bbf48fa075237a46788f087fc32f81439379286af73d776a58b05e76751c` |
