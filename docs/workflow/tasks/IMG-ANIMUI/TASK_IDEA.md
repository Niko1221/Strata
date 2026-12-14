# TASK_IDEA IMG-ANIMUI

- goal: анимация из веб-морды Images: блок Animate (Frames/FPS/Motion/APNG-GIF) → POST /v1/images/animations.
- constraints: один GPU-turn на задачу (gpu_turn), серверный профиль из конфига, APNG/GIF отдаются по url.
- expected: запрос в UI даёт анимированный файл; CLI-поведение не меняется.
- base_sha: 081d5b3e4; branch: task/IMG-ANIMUI
