# DOC_IMPL DIVERGENCE-TRACE — #68

- math: FNV-1a использует прежний offset basis `1469598103934665603` и prime `1099511628211`; float hash берёт те же bytes, что и существующий text trace. JSON hash — 16-символьная hex-строка или `null`; serializer возвращает полный JSON object с фиксированным порядком полей. Non-finite floats сериализуются как JSON strings `"nan"`, `"inf"`, `"-inf"`.
- code_map:
  - `engine/src/qwen35/q36_divergence_trace.cuh:1` — pure FNV/JSON/TraceRecord emitter; не знает Engine/CUDA/buffers/dispatch.
  - `engine/src/qwen35/q36_engine.cu:93` — FNV wrappers и immediate JSONL flush.
  - `engine/src/qwen35/q36_engine.cu:1782` — effective env trace, monotonic sequence, floats/layer semantics.
  - `engine/src/qwen35/q36_engine.cu:3120` — canonical traced-layer predicate и input/ids collection.
  - `engine/src/qwen35/q36_engine.cu:3383` — JSONL `input/himage/routed`, metadata hash и unavailable records.
  - `engine/src/qwen35/q36_engine.cu:3514` — JSONL `shared`.
  - `engine/src/qwen35/q36_engine.cu:3430` — существующий text `out` и additive JSONL `out`; `head` остаётся отдельным.
  - `engine/src/qwen35/q36_engine.cu:5420` — CLI carrier `--trace-divergence`; effective trace отключает graph.
  - `tools/q36_divergence_trace.py:1` — AB lifecycle, streaming comparator, early-stop и raw bundle.
  - `engine/tests/prefill/q36_divergence_trace_test.cpp:1` — host-only emitter tests; `tools/test_q36_divergence_trace.py:1` — synthetic/process/sabotage tests.
- algorithm_argumentation: collection остаётся в core, потому что ему нужны `Layer`, device buffers, route_id, stream sync и metadata. Header получает только plain record. Unavailable stages не пропускаются и не получают zero hash, поэтому wrapper видит стабильную canonical sequence для любого route.
- wrapper_argumentation: baseline индексируется после завершения, candidate читается потоково. Route/layout/exe/path/side исключены из payload equality; hash и canonical metadata остаются строгими. Availability transition — diagnostic, а не numerical mismatch. Fatal mismatch останавливает candidate process tree и проверяет orphans с 10-секундным grace. Non-empty partial tail запрещает PASS. Process inventory декодируется с `errors="replace"`; empty/malformed output, nonzero rc, отсутствующий stdout или root PID дают `RuntimeError`, а не ложное «process gone». POSIX dummy запускается в новой session; killpg применяется только к group leader, иначе завершаются подтверждённые descendants. Оба config содержат `STRATA_PF_FUSED_I8_PARITY=1` и `STRATA_PF_FUSED_I8_DP4A=0` для точного #63/Stage C parity профиля. Baseline emitter-only build не получает `--trace-divergence`; trace включается только env, candidate получает CLI flag.
- algorithm_diagram: algorithm-flow.mmd
- verification: A повторил H verifier, скомпилировал и исполнил C++ emitter test, запустил 21 Python test и wrapper self-test — PASS; `verify_68.py` добавляет проверки JSON object/non-finite, partial tail, parity env, strict process inventory, POSIX group safety, layout-ignore и self-test regression. Runtime AB-pair/default regression выполняет A отдельно.
