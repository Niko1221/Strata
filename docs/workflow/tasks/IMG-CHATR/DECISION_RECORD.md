# DECISION_RECORD IMG-CHATR

- Решение: **принято как opt-in профиль `chatr_bf16`** (BF16 14.23 ГБ, streamed, 35 шагов, CFG 5.0,
  dynamic sigmas, negative « »).
- Факт: BF16-веса 14.2 ГБ работают на 8 ГиБ (driver 3.88 ГБ, host 14.9 ГБ) — только стримингом;
  512² за 220.6 с (GPU 96.8 с; остальное — PCIe/декант BF16 по 70 проходов).
- Код: CFG (два prefix-кэша), `--cfg-scale/--negative`, профиль в sakura.py, прокидка в images.py.
- Файл модели остаётся по слову хозяина (14.2 ГБ) в `D:/Strata/models/webmp3/chatr/`.
