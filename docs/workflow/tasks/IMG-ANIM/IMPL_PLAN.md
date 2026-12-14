# IMPL_PLAN IMG-ANIM (H)

1. Новый `terminal/tools/image/animate.py` (SRP): argparse (`--prompt`, `--frames` 2..32, `--fps` 1..30,
   `--width/--height`, `--seed`, `--motion vary|blend|zoompan`, `--profile viggle4|quality|chatr_bf16`,
   `-o out.apng`, `--gif`, `--keep-frames`, `--work DIR`); путь к strata-image и моделям из sakura.py.
   Вызов strata-image по одному кадру; кадры в temp; APNG через Pillow save_all, GIF — palette 8-bit.
2. `docs/IMAGES.md`: строка про аниматор.
3. Тест: 8 кадров 512² viggle4, fps 4 — APNG/GIF создаются, кадры различаются (sha), время.
