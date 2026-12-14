# DOC_IMPL IMG-PROFILE

- math: профиль = (dit, steps, sigmas, te, режимы); cfg_for склеивает серверную секцию с выбранной, поля
  выбранной важнее; шаги берутся из job (parse_* берёт их из cfg — для выбранного профиля надо
  пересчитать: см. ниже).
- steps: parse_request/parse_animation берут значение по умолчанию из profiles[name].steps (явный steps
  в запросе приоритетнее); cfg_for склеивает остальные поля профиля поверх серверной секции.
- code_map: terminal/serve/images.py, terminal/fork_setup.py, engine/src/image/qi21_image_main.cpp,
  terminal/serve/web/index.html/app.js, terminal/tools/image/sakura.py (lib_dirs).
- algorithm_diagram: algorithm-flow.mmd
