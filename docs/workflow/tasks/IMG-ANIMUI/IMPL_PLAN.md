# IMPL_PLAN IMG-ANIMUI (H)

1. images.py: parse_animation (frames 2..64, fps 1..30, motion, format), run_animation (animate.py как
   subprocess, timeout/cancel), store(ext), FILE_NAME/prune для gif.
2. server.py: маршрут /v1/images/animations в gpu_turn; Content-Type по расширению в files.
3. index.html/app.js: строки Frames/FPS/Motion/Format + кнопка Animate; результат — <img src=url>.
4. Гейты: direct run_animation APNG и GIF; статика отдаётся; оба гайда дополнены.
