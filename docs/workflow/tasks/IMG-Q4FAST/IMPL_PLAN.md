# IMPL_PLAN IMG-Q4FAST (H)

1. Замеры Q4 resident: strata-image `--dit Q4 --dit-mode resident --te-mode streamed --plan te-released`
   512/768×1152/1024²; PASS, driver VRAM, время шага.
2. `terminal/tools/image/sakura.py`: `PROFILES = {"quality": ("Q8_0","streamed",2048),
   "fast": ("Q4_K_M","resident",768)}`; `section(..., profile=...)`; путь/размеры Q4 уже в FILES.
3. `terminal/fork_setup.py`: `--images-fast` (синоним профиля fast), `images_ready(profile)`;
   вывод профиля в `--list/--check`.
4. `docs/IMAGES.md`: строка про два профиля и ограничение fast (≤768).
5. Тест: сервер с fast-профилем (если Q4 PASS на 512/768), PNG через API.
