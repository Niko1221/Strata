# UPSTREAM_PR_CHECK IMG-VIGGLE4

- Область: `qi21_image_main.cpp` (`--steps`, `--sigmas dynamic`, отчёт), `qi21_dit.cu` (автоопределение
  namespace-префикса тензоров), профили `sakura.py` + `fork_setup --images-profile`, `images.py` (`--sigmas`).
- Нейтральность: ядро читает любые Qwen-Image-2.1 GGUF (265/297, с префиксом и без); динамические сигмы —
  общий рецепт FlowMatchEuler (base_shift 0.5 / max_shift 0.9), не привязан к Viggle.
- Доказательства: 4-step 512 6.15 с / 768 11.82 с; сервер API 200 (28.5 с, unload); resident==streamed PNG.
- status: pass (проверка пройдена; PR — по решению хозяина)
