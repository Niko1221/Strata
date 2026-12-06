# H-report STREAM-DEPTH-3-4 — #64 follow-up

Статус: `READY_FOR_A`.

## Identity

- Worktree: `E:/tmp/workflow-stream-depth`
- Branch: `task/STREAM-DEPTH-3-4`
- Base/HEAD: `5bf71e8e627bcf2cf007a89983fe521e6af7f3a0`
- `engine/include/strata/qwen35/hybrid_fit.hpp` и `engine/tests/program/q36_hybrid_fit_test.cpp` полностью откачены к base.

## Core diff

- `q36_engine.cu`: `+33/-132`.
- В ядре остались только include новых headers, поля/массивы ring state, graph-safe `hy_rows` guard, call-site `stream_begin`, тонкие обёртки `stream_*`, вызовы `plan_ring`/`allocate_ring` и две assignments effective depth/prefetch.
- Substantive copy/schedule/reader/event алгоритмы находятся в `q36_stream_ring.cuh`; depth planner/fallback — в `q36_stream_plan.cuh`.

## Файлы и SHA-256

- `engine/src/qwen35/q36_stream_depth.cuh`: `03bfe34a9aad2daf327db4bdebf308fbdb0b7a6b9754f7047813cc1fc070f2b0`
- `engine/src/qwen35/q36_stream_plan.cuh`: `02fa2f23a1e6decac924121c0f69517d4bffc3e4657ab53bc8607d2008f88bb9`
- `engine/src/qwen35/q36_stream_ring.cuh`: `e3457743577ab5b2d6bb1840bcdb927035830a71b1ce1dc484d7d905c5c85858`
- `engine/src/qwen35/q36_engine.cu`: `5989c733a61bc17952e173b6ee936984cfc02c145b0ef8125be3fb6b85387f31`
- `engine/tests/prefill/q36_stream_depth_test.cpp`: `8b782fbed856d26301f006f73612d13fddc73aefd2381f1321966d79c8d4037b`
- `engine/tests/prefill/q36_stream_plan_test.cpp`: `2cadae1d49a37e6608359e591585e86cb5ada85d33bf4320af48265e4eb92e3a`
- `engine/CMakeLists.txt`: `68e2a68cc2baf24f8a674a8747be9fc347d59b7849b89080d3e9fd983c74de36`
- `docs/workflow/tasks/STREAM-DEPTH-3-4/IMPL_PLAN.md`: `6222c0df050da7f191d44edeba696e4ed31f38efbb20029ecf4ace0a7d445968`
- `docs/workflow/tasks/STREAM-DEPTH-3-4/PATCH.diff`: `f0ea45637bef708e1f9fb14cf6aa3800ad8e5815ec32a5c70ed01f9de58b8592`
- `docs/workflow/tasks/STREAM-DEPTH-3-4/DOC_IMPL.md`: `b4cec5ab972541aef9c692707ab93f3a4c578a2bbec77028198c228bc5665727`
- `docs/workflow/tasks/STREAM-DEPTH-3-4/algorithm.json`: `95b31f401f64ea7c00a1ccca1ec95676fd9331d01103d95be55aeb2e169ae187`
- `docs/workflow/tasks/STREAM-DEPTH-3-4/algorithm-flow.mmd`: `64df7a850204a75bf2c191b69211d3241c3a189dd8e73f0b1e2777cd329b6807`

## Diff и proof

- Code/test numstat: `+528/-132`.
- `q36_stream_plan.cuh`: zero-staging fallback явно устанавливает `plan.dropped_staging = true`.
- `q36_stream_depth_test.cpp`: `check_schedule` возвращает `int`, завершается `return 0`; вызовы depth=1/2/3/4/staging-one обёрнуты в `CHECK`.
- `PATCH.diff` содержит полный production/test diff относительно base и только семь code/test путей.
- Static-proof: `39/39 PASS`; `git diff --check` PASS; PATCH byte-match и scope PASS.
- Evidence: `glm/2026-11-29_session/stream-depth/verify_64.py`, `proof-64.json`, `file-sha256.json`, `static-check.log`.

## Not run

H не запускал tests, build, GPU, commits, push или merge. `docs/workflow/state.json` и `docs/workflow/events.jsonl` были изменены при подготовке задачи; H их не редактировал и не включал в PATCH. Runtime exact parity, quality, MTP2, cancellation, session copy, resource peaks и speed gate остаются за A.
