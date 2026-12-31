# src/nemotron layout

One subdirectory = one feature. Every part of that feature lives in its directory, one file per part.
The engine entry stays at the root: `nemotron_engine.hpp` — `src/program/generate.cpp` includes it and
dispatches `strata::nemotron::run(argc, argv)`.

| directory | feature | files | what is inside |
|---|---|---|---|
| `geometry/` | model geometry | `geometry.hpp`, `geometry.cpp` | the Nemotron 3.5 Lightning geometry read from GGUF metadata: Mamba-2 hybrid layers, MoE, the nextn (MTP) block |
| `tensor/` | GGUF matrix view | `tensor.hpp`, `tensor.cpp` | a GGUF matrix as the CPU reference reads it: dim 0 is the row, the rest flatten into n_out rows, dequantized on the fly |
| `weights/` | weight binding | `weights.hpp`, `weights.cpp` | trunk tensors bound by name; every layer is exactly one of Mamba-2 mixer, attention (NoPE GQA), MoE |
| `forward/` | CPU reference | `forward.hpp`, `forward.cpp` | one token at a time: Mamba-2 conv/ssm state per mamba layer, K/V pool per attention layer |
| `tokenizer/` | tokenizer | `tokenizer.hpp`, `tokenizer.cpp` | GPT-2 byte-level BPE of the GGUF (pixtral pre-split, ignore_merges) |
| `serve/` | line protocol | `serve.hpp`, `serve.cpp` | the engine stdin/stdout protocol: READY, GEN, T, DONE, QUIT |
| `http/` | HTTP server | `http.hpp`, `server.cpp`, `seq_batch.hpp`, `seq_batch.cpp`, `json.hpp`, `json.cpp`, `chat.hpp`, `chat.cpp` | minimal OpenAI-compatible server: GET /health, GET /v1/models, POST /v1/chat/completions; `server.cpp` (sockets, request parsing, endpoints), `json.*` (the tiny JSON value/parser/escaper), `chat.*` (ChatML rendering, UTF-8 sanitation), `seq_batch.*` (STRATA_NEMOTRON_SEQS: continuous batching over the decode slots) |
| `cli/` | entry dispatch | `main.cpp` | argument parsing and the CPU reference / CUDA (`--gpu`) dispatch |
| `gpu/` | CUDA path | `gpu.hpp`, `init.cu`, `state.cu`, `stage.cu`, `decode.cu`, `moe_decode.cu`, `batch_decode.cu`, `verify_rows.cu`, `cpu_lane.cu`, `cpu_lane.hpp`, `prefill_layers.cu`, `prefill_moe.cu`, `prefill.cu`, `bench.cu`, `fa.cuh`, `internal.hpp`, `env.hpp`, `prof.hpp`, `feature_map.cuh`, `kernels_attn.cuh`, `kernels_moe.cuh`, `kernels_mamba.cuh`, `kernels_dynk.cuh` | the CUDA path as twelve compilation units: `init.cu` (construction, `init`, batch buffers, resize), `state.cu` (batch cap, prefix snapshot/resume, vram report), `stage.cu` (expert slot LRU, H2D staging publish), `decode.cu` (layer mamba/attn, `reset`, `step`, `step_many`, `hidden`), `moe_decode.cu` (`moe_row`/`moe`: the router read-back, the VRAM slot round, the CPU lane and the dynamic-k accumulate), `batch_decode.cu` (sequence slots: `set_seq`, `decode_rows`, `prefill_seq`, `step_batch`), `verify_rows.cu` (`verify_rows`, `verify_moe`: the drafter verify window over the decode kernels, bitwise a run of single steps), `cpu_lane.cu`/`cpu_lane.hpp` (`cpu_lane_*`: miss experts computed by the CPU pool, STRATA_NEMO_CPU_LANE, and their width-truncated rank of STRATA_NEMO_LANE_TRUNC), `prefill_layers.cu` (`mamba_batch`, `attn_batch`), `prefill_moe.cu` (`moe_batch_old`, `moe_batch`), `prefill.cu` (`prefill`, `prefill_band`), `bench.cu` (`gpu_microbench`); `fa.cuh` is the TC flash-attention kernel, `kernels_attn.cuh`/`kernels_moe.cuh`/`kernels_mamba.cuh` are the device kernels, `kernels_dynk.cuh` is the dynamic-k router and accumulate of the decode path (`STRATA_NEMO_DYNK`), `internal.hpp`/`env.hpp`/`prof.hpp` are catalog-private (Impl, lazy flags, profiler) |

Rules:

- a feature has one public face, `<feature>/<feature>.hpp`; internals (`internal.hpp`, `*.cuh`, `*.inc`)
  never leave their directory;
- dependencies point down this table only, no cycles;
- a file header is one line: `// <feature>: <part>` (rolled out by the normalization commits);
- parts stay at or below 600 lines; a file without a row here is a violation.