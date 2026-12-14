# DOC_IMPL IMG-ANIM (H)

- Новый `terminal/tools/image/animate.py`: argparse (`--prompt`, `--frames 2..32`, `--fps 1..30`, `--size`,
  `--seed`, `--motion vary|blend|zoompan`, `--profile viggle4|quality|chatr_bf16`, `-o out.apng`, `--gif`,
  `--loop`, `--keep-frames`, `--work`); кадр = один запуск strata-image (профиль из `sakura.section`),
  PATH с CUDA/engine-image; APNG — Pillow `save_all` с `disposal=2`, GIF — палитра 8-бит.
- `docs/IMAGES.md`: строка про аниматор.
- Тест: 8 кадров blend и 4 vary — APNG/GIF по 8/4 кадров, fps соблюдён; время генерации 6.6–11.6 с/кадр.
