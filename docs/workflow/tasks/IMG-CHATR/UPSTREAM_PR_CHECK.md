# UPSTREAM_PR_CHECK IMG-CHATR

- Область: CFG в пайплайне (`--cfg-scale`, `--negative`, два прохода), два prefix-кэша в `qi21_dit`
  (`qi21_dit_step_slot`), профиль chatr_bf16 в `sakura.py`, прокидка в `images.py`.
- Нейтральность: CFG/prefix — общий механизм для любых base-моделей Qwen-Image 2.1; профиль — только пути.
- Доказательства: BF16 14.2 ГБ на 8 ГиБ (driver 3.88 ГБ), 512² за 220.6 с (35 шагов × CFG), сервер API 200.
- status: pass (PR — по решению хозяина)
