# FAST_RUN_REPORT IMG-PROFILE

- parse_animation frames=120 fps=24 profile=viggle4 — принят; неизвестный профиль — 400 со списком
  (chatr_bf16, quality, viggle4, viggle4_q8); parse_request profile=chatr_bf16 — принят.
- cfg_for('viggle4') → dit qwen_image_2.1_turbo_Q8_0.gguf, steps 4, profile viggle4; для серверного
  профиля возвращается исходный cfg.
- exe собран (RC=0), clamp кадров 1..1024; UI: / содержит img-profile, max="512"; /web/app.js передаёт
  profile в Generate и Animate.

- e2e через ImageGen.run(): profile=viggle4, 512² — PNG 183 262 B (сигнатура PNG), figures profile=viggle4,
  steps 4; холодный запуск 68 с (веса с SSD после сборки).
- steps по умолчанию из профиля: quality 8, viggle4 4, chatr_bf16 35; явный steps=6 приоритетнее.
- lib_dirs секции профиля: engine-image + F:/CUDA/cuda-13.3/bin (сервер без PATH START-HERE).
