# TASK_IDEA IMG-ANIM

- goal: «аниматор» в форке: N кадров viggle4 и сборка APNG/GIF с `--frames`/`--fps`
  (без видео-модели; когерентность — вариацией seed, кросс-фейдом двух кадров или zoom-pan одного).
- idea_algorithm: `terminal/tools/image/animate.py` вызывает strata-image для кадров (профиль viggle4),
  затем собирает APNG (Pillow, save_all) и GIF (Pillow); режимы `vary` (seed+i), `blend` (2 кадра,
  кросс-фейд), `zoompan` (1 кадр, нарастающий кроп).
- idea_diagram: idea-flow.mmd
- constraints: без новых моделей; кадры 512–768; N ≤ 32; время ~6 с/кадр viggle4; Pillow уже в venv.
- expected_effect: `animate.py --frames 8 --fps 4 -o out.apng` → APNG+GIF, PASS.
- base_sha: `4aacdcc85`
- branch: `task/IMG-ANIM`
