# DOC_IMPL ADAPTER-LAYER-ROUTE — Stage C

- math: арифметика kernels не меняется. Выбор route — чистое приоритетное правило `support.fused → support.i8 → Grouped`; `route_id` сохраняет значения `0/1/2`.
- code_map:
  - `engine/src/qwen35/q36_route_adapter.cuh:57` — `PromptRoute`, `PromptRouteContext`, `PromptRouteSupport`, `select_prompt_route`; Stage B функции выше не изменены.
  - `engine/src/qwen35/q36_engine.cu:3187` — единый `fused_layer_selected` с guard перед shift.
  - `engine/src/qwen35/q36_engine.cu:3188-3218` — baseline support evaluation, context/support и adapter call.
  - `engine/src/qwen35/q36_engine.cu:3219-3254` — switch dispatch с прежними телами, `route_id`, banner и launch arguments.
  - `engine/src/qwen35/q36_engine.cu:3255` и далее — stream finalization, route stats и divergence trace без изменений.
- algorithm_argumentation: support остаётся в core, потому что зависит от `Layer`, `Geometry`, MMQ и native expert возможностей. Adapter получает только plain values и готовые bool, поэтому не переносит support logic и не вводит callback/template/CUDA/Engine зависимости. В `Default` int8 support/prompt вычисляется безусловно после fused support, даже если fused route применим; это сохраняет baseline call order и warning/side-effect semantics.
- dispatch_argumentation: switch меняет только форму управления; тела Fused/Int8/Grouped, `said_fused`, `prow`, launch arguments и `route_id` сохранены. Топ-level `grp_prompt`/MMQ/hybrid и код после dispatch не входят в diff.
- algorithm_diagram: algorithm-flow.mmd
- verification: `verify_stage_c.py` предоставляет executable truth table и support call-order comparison; runtime CUDA/CTest/fast/full acceptance выполняется A.
