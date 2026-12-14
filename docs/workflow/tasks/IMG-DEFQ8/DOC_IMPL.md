# DOC_IMPL IMG-DEFQ8

- math: профиль = (DiT-файл, режим, max_side, steps, sigmas, TE). Дефолты: quality=(Q8_0, streamed,
  2048, 8, -, TE8); viggle4/q8=(VIGGLE4_Q8, streamed, 2048, 4, dynamic, TE8); chatr_bf16=(CHATR_BF16,
  streamed, 1152, 35, dynamic, TE8).
- code_map: terminal/tools/image/sakura.py, terminal/fork_setup.py, terminal/tools/image/animate.py,
  docs/IMAGES.md.
- argumentation: TE8 — ближайший к официальному энкодер (8.11 ГБ, streamed 0.635 ГБ driver); низшие
  кванты оставлены в FILES как поддержка, но не рекомендуются (PSNR/SSIM против Q4-пробы 19–20 дБ/0.83–0.85).
- algorithm_diagram: algorithm-flow.mmd
