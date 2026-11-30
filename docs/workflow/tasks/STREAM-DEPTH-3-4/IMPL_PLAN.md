# IMPL_PLAN STREAM-DEPTH-3-4 — #64

- base: `5bf71e8e627bcf2cf007a89983fe521e6af7f3a0`; worktree `E:/tmp/workflow-stream-depth`; branch `task/STREAM-DEPTH-3-4`.
- architecture: `q36_stream_depth.cuh` остаётся pure helper для parse/pool/prefetch/ring/schedule/warm. Новый `q36_stream_plan.cuh` строит depth plan поверх прежнего `strata::qwen35::hybrid_plan_with`. Новый `q36_stream_ring.cuh` содержит substantive `begin/kick/take/done`, reader threads, event lifetime и allocation fallback.
- old_planner: `engine/include/strata/qwen35/hybrid_fit.hpp` и `engine/tests/program/q36_hybrid_fit_test.cpp` полностью откачены к base. Новый planner не меняет старый API и не расширяет его поля.
- core_residue: в `q36_engine.cu` остаются только include трёх новых headers, поля/массивы ring state, graph-safe `hy_rows` guard, три call-site `stream_begin`, тонкие обёртки `stream_*`, вызов `plan_ring`, две assignments effective depth/prefetch, вызов `allocate_ring` и прежняя реакция на `dropped_staging`.
- implementation_algorithm: default `pool=2/prefetch=2`; `STRATA_Q36_STREAM_DEPTH=1` — диагностический `pool=2/prefetch=1`; `3|4` — кольцевой пул глубины D; `STRATA_Q36_STAGING_ONE` — `pool=1/prefetch=1`. `plan_ring` пробует запрошенный pool, затем depth=2, затем нулевой staging. `allocate_ring` освобождает частично выделенные extras и оставляет два рабочих буфера при отказе дополнительного staging/event/pinned-host буфера.
- schedule: `begin` прогревает `max(pool, prefetch)` буферов и запускает `prefetch` первых слоёв; `kick(i)` использует `i % pool` и reader lookahead `i + prefetch`; `take(pos)` ждёт `ev_copy[pos % pool]`; `done` записывает `ev_used[pos % pool]` и запускает `pos + prefetch`.
- lifetime: `ev_used` завершается до повторного kick буфера; `ev_copy` — до take; `ev_mread` — до перезаписи pinned host буфера. Reader threads join-ятся перед перезаписью и в деструкторе через adapter.
- graph_safety: adapter `begin` не выполняет CUDA streaming операции при `graph_mode`; core выбирает eager `hy_rows`. `main_hybrid` по-прежнему отключает graphs при инициализации.
- resources: VRAM staging = `D * (max_layer + kMmqTail)`; pinned prefetch — тот же объём при включённом expert cache. Adapter печатает фактически эффективную глубину и объёмы для opt-in режима.
- code_parts: `engine/src/qwen35/q36_stream_depth.cuh`, `q36_stream_plan.cuh`, `q36_stream_ring.cuh`, `q36_engine.cu`, `engine/tests/prefill/q36_stream_depth_test.cpp`, `q36_stream_plan_test.cpp`, `engine/CMakeLists.txt`.
- tests: pure helper tests покрывают parse 2/3/4/invalid, depth=1, ring index, schedule, warm и fallback helper. Новый planner test сравнивает depth=2 с прежним `hybrid_plan` и проверяет 4→2→0, depth=1 и staging-one. Ring adapter проверяется static-proof; runtime остаётся за A.
- excluded: kernels/math, route selection, KV/ownership, старый `hybrid_fit.hpp`, workflow `state.json`/`events.jsonl`, commits, push, merge.
- delegation: H готовит только некоммиченный package; A выполняет build/CTest/runtime acceptance; N выполняет независимый review.
- risks: случайный возврат substantive copy/schedule/allocation в core, изменение default planner, обход event guards, частично выделенные extras после OOM. Проверяются статические якоря, PATCH scope и последующая runtime-приёмка A.
- not_run: H не запускал tests, build, GPU, commits, push, merge и не изменял workflow state/events.
