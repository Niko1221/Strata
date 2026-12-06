# TASK_IDEA ADAPTER-ROUTE — Stage B

- goal: вынести настройки маршрута из `q36_engine.cu` в отдельный adapter header; ядро оставляет только alias поля и support callback.
- idea_algorithm: новый `q36_route_adapter.cuh` с `Mode`, `requested_mode_from_env`, `fused_mask_from_env`, `trace_enabled`, `select_mode` и `mode_name`; support checks остаются в core, а header получает готовый `bool supported`.
- idea_diagram: idea-flow.mmd
- constraints: не менять env-семантику, warning/fallback тексты, defaults, support checks, dispatch, ownership, KV/graph/lifecycle; divergence trace оставить #68; `Engine::layer` route selection оставить Stage C.
- expected_effect: уменьшить conflict surface настроек маршрута в `q36_engine.cu`, сохранить behavior-pure contract.
- evidence: `glm/2026-11-29_session/adapter-extraction/inventory-2026-11-29.md`, N `INVENTORY_APPROVED`; Stage A уже в main `a0c8d17b5`.
- base_sha: `a0c8d17b559274c2a8ec876e7a6800b2f05e919f`
- branch: `task/ADAPTER-ROUTE`
