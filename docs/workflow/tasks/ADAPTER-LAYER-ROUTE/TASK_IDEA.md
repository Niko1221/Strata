# TASK_IDEA ADAPTER-LAYER-ROUTE — Stage C

- goal: вынести выбор `Fused/Int8/Grouped` внутри `grp_prompt` из `Engine::layer` в host-only adapter с явным контекстом; ядро оставляет support checks, launches и узкий dispatch по результату.
- idea_algorithm: добавить в `q36_route_adapter.cuh` `PromptRoute`, `PromptRouteContext`, `PromptRouteSupport` и `select_prompt_route`; сохранить прежние короткие замыкания support-предикатов и порядок `Fused → Int8 → Grouped`.
- idea_diagram: idea-flow.mmd
- constraints: не менять `grp_prompt`, `hy_rows`, `mmq_rows`, MMQ/hybrid dispatch, `STRATA_Q36_P4` и его function-local static, support checks, launch geometry, route stats, divergence trace, ownership, KV/graph/lifecycle; не добавлять callback/template/private engine types в adapter.
- expected_effect: уменьшить конфликтную поверхность route selection в `q36_engine.cu` при behavior-pure переносе.
- evidence: `glm/2026-11-29_session/adapter-extraction/stage-c-readiness-2026-11-29.md`; Stage B уже в main `f0a03d64c`, cleanup metadata `78de93b76`.
- base_sha: `78de93b766a486dede9e4c4c744c38a64d2a8839`
- branch: `task/ADAPTER-ROUTE`
