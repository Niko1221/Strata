# DOC_IMPL IMG-ANIMUI

- math: animate.py сам зовёт strata-image --frames N (один open/encode) и пакует APNG/GIF; сервер лишь
  валидирует поля, держит GPU-turn и отдаёт файл по url.
- code_map: terminal/serve/images.py (parse_animation, run_animation, store), terminal/serve/server.py
  (маршрут, Content-Type), terminal/serve/web/index.html + app.js (блок Animate), docs/FORK-GUIDE.*.
- argumentation: CLI-аниматор существует и ускорен (--frames), не хватало только UI-входа; профиль берём
  серверный, чтобы не плодить настройки.
- algorithm_diagram: algorithm-flow.mmd
