# TASK_IDEA IMG-VIGGLE4

- goal: 4-шаговая DMD-модель (Viggle/Qwen-Image-2.1-viggle-turbo, GGUF) на нашем раннере:
  4 прохода DiT вместо 8 (~2×), с uncensored-энкодером Sakura (TE4) и официальным VAE.
- idea_algorithm: `strata-image` принимает `--steps N` и `--sigmas`; 4 шага — равномерные flow-match
  сигмы (карточка: scheduler simple, CFG 1, euler); 8 без `--sigmas` — Turbo-сигмы (прежнее поведение).
- idea_diagram: idea-flow.mmd
- constraints: DiT-ядро не меняется; результат сравнивается с 8-шаговым Sakura по времени; качество —
  визуальная приёмка хозяина (PNG); карточка Viggle: steps 4/8, CFG 1.0, negative blank, euler.
- expected_effect: ~2× к времени шагов (4 против 8) при PASS.
- base_sha: `82d2bbfa5`
- branch: `task/IMG-VIGGLE4`
