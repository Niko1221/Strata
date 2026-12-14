# UPSTREAM_PR_CHECK DIT-STREAM-Q8

Проверка пригодности патча для апстрима (PR пока не открыт: push/PR — по слову хозяина).

- Область: `engine/src/image/dit/qi21_dit_stream.{hpp,cu}` (новое), подключение в `qi21_dit.cu/.hpp`,
  `qi21_image_main.cpp`, `terminal/serve/images.py` (runner "strata"), `terminal/tools/image/sakura.py`,
  `terminal/fork_setup.py`, `docs/IMAGES.md`. LLM-ядро не изменено.
- Нейтральность: имена/пути моделей — только в `sakura.py` (профиль форка); ядро читает любые
  Qwen-Image-2.1 GGUF (265/297) и Wan-раскладку VAE.
- Доказательства: resident==streamed бит-в-бит (vel и PNG), Q8 7.59 ГБ на 8 ГиБ (driver ≤4.82 ГБ),
  серверный e2e (image + чат).
- Совместимость с апстрим-сборкой: `strata-image` не входит в default CMake (как и раньше) — PR должен
  добавить отдельный таргет или документировать nvcc-команду; в форке бинарь собирается скриптом.
- Риски для апстрима: деквант-оверхед streamed (5× к resident на синтетике), VAE-раскладки
  (Wan vs diffusers), 297/265 MLP — все покрыты кодом/документацией.

status: pass (проверка пройдена; PR — по решению хозяина)
