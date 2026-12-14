# UPSTREAM_PR_CHECK IMG-ANIM

- Область: новый `terminal/tools/image/animate.py` + строка в `docs/IMAGES.md`; ядро/сервер не менялись.
- Нейтральность: профиль берётся из `sakura.section` (любой из quality/viggle4/chatr_bf16); зависимости —
  Pillow (уже в requirements) и существующий strata-image.
- Доказательства: APNG/GIF 8/4 кадров, fps 4/2; время 23.8/26.9 с.
- status: pass (PR — по решению хозяина)
