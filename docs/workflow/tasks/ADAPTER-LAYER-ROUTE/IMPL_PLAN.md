# IMPL_PLAN ADAPTER-LAYER-ROUTE — Stage C

- implementation_algorithm: добавить в `q36_route_adapter.cuh` host-only `PromptRoute`, `PromptRouteContext`, `PromptRouteSupport` и pure `select_prompt_route`; Stage B функции и `Mode` сохранить побайтно. В `Engine::layer` внутри `grp_prompt` вычислить `fused_layer_selected` один раз с guard `li < 64`, сохранить baseline short-circuit support calls, заполнить context/support plain values и заменить только `if/else if/else` dispatch на `switch` по `PromptRoute`.
- algorithm_spec: algorithm.json
- algorithm_diagram: algorithm-flow.mmd
- code_parts: только `engine/src/qwen35/q36_route_adapter.cuh` и `engine/src/qwen35/q36_engine.cu`; `PATCH.diff` и `DOC_IMPL.md` являются workflow artifacts.
- support_order: fused support только для выбранного `Fused` с `fused_ready` либо `Default` с `p4_on`/`fused_ready`; int8 support для `Int8` при `i8_ready`, для `Default` при `i8_ready`, для невыбранного `Fused` при `i8_ready`, для `Grouped` не вызывается. После true int8 support вызывается `q36_i8_chunk_takes` только для `Int8` либо `native_expert_i8_prompt` только для `Default`/невыбранного `Fused`.
- default_invariant: в `Default` int8 support/prompt вычисляются даже при `fused_ok=true`; adapter выбирает первый применимый `Fused → Int8 → Grouped`.
- dispatch_invariants: тела Fused/Int8/Grouped, `route_id=0/1/2`, banner `said_fused`, launch arguments, `prow`, route stats и divergence buffers сохраняются; код после dispatch не меняется.
- excluded: `grp_prompt`, `hy_rows`, `mmq_rows`, MMQ/hybrid dispatch, `STRATA_Q36_P4` и его function-local static, support functions, ownership, KV/layout, stream/graph lifecycle и #68 divergence trace.
- delegation: H готовит production diff и workflow artifacts; A выполняет build/CTest/runtime acceptance; N выполняет независимый review. Commits/tests/build/GPU/merge/push H не выполняет.
- risks: изменение support call order, вычисление int8 только для выбранного route, снятие guard перед shift, перенос launch bodies или Stage B функций. Проверяются normalized full-file transform, header additions-only, executable truth table и support call counters/order.
- verification: `glm/2026-11-29_session/adapter-extraction/verify_stage_c.py` сравнивает baseline и Stage C selection для всех Mode, layer 0/63/64/>64, mask, p4_on, readiness и support outcomes; отдельно проверяет Default с `fused_ok=true` и выполненным int8 support/prompt. Также проверяются route_id/banner/launch/stats/divergence anchors и `git diff --check`.
- acceptance: behavior-pure parity/no-regression; speed gate не применяется. Runtime matrix и CUDA/CTest выполняет A отдельно.
