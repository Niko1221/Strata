# INTEGRATION_REPORT DIT-STREAM-Q8

Сервер форка (fork_setup --images on): POST /v1/images/generations → PNG через strata-image (runner "strata").

- `[strata] image done in 36.1 s (unload)` — картинка 512×512 (Q8 streamed, TE4 streamed), текстовый
  движок выгружен на время задания (`gpu_policy: auto` на 8 ГиБ) и восстановлен после.
- `[strata] the engine is running again` → «привет»: `done: 41 tokens (stop)` — чат после картинки работает.
- Прямой прогон того же конфига без сервера: 16.6 с (36.1 с = unload/восстановление текстовика + старт job).

Веб/API: `health.image_generation` включён; PNG отдаётся как `b64_json`/`url`; метрики из `--report`
попадают в ответ (`strata.dit_streamed/dit_slots/dit_bytes_copied`).

Артефакты: `glm/2026-12-11_session/evidence/fork_images.log`, `scripts/test_fork_images_e2e_2026-12-11.sh`.
