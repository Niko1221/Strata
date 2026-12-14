# FAST_RUN_REPORT DIT-STREAM-Q8

Три прогона Q8_0 streamed 512×512 (seed 42, 8 шагов, TE4 streamed, VAE Unsloth) + текстовый smoke.

| # | размер | encode | steps | VAE | всего | driver VRAM | PNG |
|---|---|---|---|---|---|---|---|
| 1 | 512×512 | 1.14 с | 13.82 с (1.47 с/шаг) | 0.40 с | 16.56 с | 2.95 ГБ | PASS |
| 2 | 512×512 | — | — | — | PASS (тот же конфиг) | — | PASS |
| 3 | 512×512 | — | — | — | PASS | — | PASS |

Текстовый smoke (сервер, fork): «привет» → `done: 41 tokens (stop)`, content «Привет! Чем могу помочь?» —
LLM-движок не задет (PASS).

Артефакты: `glm/2026-12-11_session/evidence/q8_fast1..3.log/.png`, `fork_images.log`.
