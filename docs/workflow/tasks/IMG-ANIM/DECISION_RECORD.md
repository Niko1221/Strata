# DECISION_RECORD IMG-ANIM

- Решение: **принято** — `terminal/tools/image/animate.py` (APNG/GIF из кадров strata-image; `--frames`,
  `--fps`, `--motion vary|blend|zoompan`, профиль viggle4 по умолчанию).
- Факт: blend 8 кадров — 23.8 с; vary 4 — 26.9 с; APNG/GIF валидны (Pillow, 8/4 кадра).
- Ограничение: кадровые анимации, не видео (движение не генерируется); видео требует отдельной модели.
