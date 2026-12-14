# FULL_RUN_REPORT IMG-VIGGLE4

Viggle/Qwen-Image-2.1-viggle-turbo (4-step DMD, Abiray Q4 4.19 ГБ), TE Sakura 4bit streamed, dynamic-shift
sigmas, seed 42, CFG 1:

| прогон | шаг (медиана) | steps | total | driver VRAM |
|---|---|---|---|---|
| 4 шага, 512², resident | 539 мс | 2.41 с | 6.15 с | 6.04 ГБ |
| 4 шага, 512², streamed | — | — | 7.21 с | — |
| 4 шага, 768×1152, resident | — | — | 11.82 с | — |
| 8 шагов, 512² (контроль) | 539 мс | 4.58 с | 8.30 с | 6.04 ГБ |

Сравнение: Sakura Q8 8-step 512² — 16.6 с, 768×1152 — 22.0 с. **Viggle 4-step: −63 % / −46 %** времени.
resident и streamed дают один PNG (детерминизм).
PSNR 4-step vs 8-step (та же модель) = **19.06 дБ** — локальные детали отличаются; композиция подтверждается
визуально (нужна приёмка хозяина).

Решение: **opt-in профиль `viggle4`** (flag): быстрый 4-step в сервере (`--images-profile viggle4`),
profile `quality` (Sakura Q8 8-step) остаётся по умолчанию.
