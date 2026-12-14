# FAST_RUN_REPORT IMG-ANIMUI

- parse_animation: валидный запрос -> job (frames/fps/motion/format/seed); пустой prompt отклоняется.
- direct run_animation (профиль viggle4): APNG 2 кадра 512² — 407 228 B, сигнатура PNG, чанк acTL есть;
  GIF 2 кадра — 244 201 B, GIF89a; store(...)/file(...) для .gif работает.
- живой сервер отдаёт обновлённую статику: `/` содержит блок img-anim (2 вхождения), `/web/app.js` —
  `v1/images/animations` (2). Backend-маршрут требует рестарта сервера.
