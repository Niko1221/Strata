# H-report ADAPTIVE-EXPERT-REBALANCE — #65 prompt-cap follow-up

Статус: `READY_FOR_A`.

## Identity

- Worktree: `E:/tmp/workflow-adaptive-rebalance`
- Branch: `task/ADAPTIVE-EXPERT-REBALANCE`
- Base: `4be1261acaf7dae1734c4c90f0036f04db7d01ab`
- HEAD: `3cc3f72a350e1518c0132f942525af8cc5eb346e`
- `engine/include/strata/qwen35/hybrid_fit.hpp` не изменён.

## Core diff

- `q36_engine.cu`: `+38/-8`; core-файл в этом follow-up не менялся.
- Placement algorithm, kernels, host cache и graph lifecycle не менялись.
- Prompt boundary теперь использует прежний `engine.hybrid_swaps_after_prompt` (2048); decode boundaries сохраняют adaptive policy cap.

## Файлы и SHA-256

- `engine/src/qwen35/q36_rebalance_policy.cuh`: `5b2d818d2a33994bdb94763e77a7d726a16220d754b376687f80f08829e7d209`
- `engine/src/qwen35/q36_rebalance_schedule.cuh`: `d7cbe3b358eaca9b857d360520b9f65e5ecd11aee5003235b563a201fd420b48`
- `engine/src/qwen35/q36_rebalance_adapter.cuh`: `5a642e8f0959a591bad2c1b17330d8e1ff8f63793bb1f043267f6dd24f64ac02`
- `engine/src/qwen35/q36_engine.cu`: `6473bd4ed1ac74c0ea5f4f429d0d8fd997555b125042a51ce477187038991d3f`
- `engine/tests/prefill/q36_rebalance_policy_test.cpp`: `e91801459a792d4b0ead45a822097ff51ebb0ae6aa01b90b5dabe741442d1d59`
- `engine/tests/prefill/q36_rebalance_schedule_test.cpp`: `d899010b929335c2998d04fb8a8886a96567311076d7a078c61dc1adca72b66d`
- `engine/CMakeLists.txt`: `965c8c3a091ad8efa3f623348781a7d0e258461a5fa26c40b72b33b5a5b62c87`
- `docs/workflow/tasks/ADAPTIVE-EXPERT-REBALANCE/IMPL_PLAN.md`: `cc6c7e0cd0434eb03532511a09444bfb1523160b90a76bd62994f96c29739e59`
- `docs/workflow/tasks/ADAPTIVE-EXPERT-REBALANCE/PATCH.diff`: `47a96cd3c634d32606394d5c939bfaf02887c6cd02c2e1ff22aadd004321c850`
- `docs/workflow/tasks/ADAPTIVE-EXPERT-REBALANCE/DOC_IMPL.md`: `ad1f2dd4d24a186d78951172371826118bb3e8582d9dd6c6ac431b17f5ed9fa9`
- `docs/workflow/tasks/ADAPTIVE-EXPERT-REBALANCE/algorithm.json`: `098cf5d9e6eedcf2ae1be093c51adc9e24acc65635ee2bb5a6e1195bb032ba4b`
- `docs/workflow/tasks/ADAPTIVE-EXPERT-REBALANCE/algorithm-flow.mmd`: `ef7990b907c8f8e9d1e55e91eccd66dd2f205a4b8daef4ac8b0a3d4fe50f56cd`
- `docs/workflow/tasks/ADAPTIVE-EXPERT-REBALANCE/.gitattributes`: `177eadf5865bc38636712d6cfcd83cc10f3db3711a97527330da88401dc717e6`

## Diff и proof

- Code/test numstat относительно base: `+723/-8`.
- Prompt fix: `selected_cap` возвращает `engine.hybrid_swaps_after_prompt` для `Boundary::Prompt`; adapter вызывает `rebalance(apply_cap)`. Policy `decision.max_swaps` остаётся diagnostic на prompt.
- Scheduler test с fake engine проверяет prompt cap 2048 и отдельный decode policy cap.
- Diagnostics печатают policy `cap` и фактический `apply_cap`; planned/estimated отделены от фактических swaps/H2D.
- `PATCH.diff` содержит полный production/test diff относительно base и только семь code/test путей.
- Static-proof: `46/46 PASS`; `git diff --check` PASS; PATCH byte-match и scope PASS.
- Evidence: `glm/2026-11-30_session/adaptive-rebalance/verify_65.py`, `proof-65.json`, `file-sha256-65.json`, `static-check-65.log`.

## Not run / external note

H не запускал tests, build, GPU, commits, push или merge. `docs/workflow/state.json` и `docs/workflow/events.jsonl` не редактировались.

Внешний `glm/2026-11-30_session/adaptive-rebalance/build-tests-65.cmd` перечисляет targets, которых в этом worktree нет. Для #65 нужны `q36_rebalance_policy_test` и `q36_rebalance_schedule_test`; A следует обновить список сборки перед запуском.
