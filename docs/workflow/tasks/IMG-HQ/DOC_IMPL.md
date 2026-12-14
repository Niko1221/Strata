# DOC_IMPL IMG-HQ

- math: профиль — это (DiT-квант, режим весов, max_side, steps, sigmas, TE). Q5_K_M (5.01 ГБ) resident
  держит все блоки на устройстве (driver 6.19–6.70 ГБ); Q8_0 (7.59 ГБ) streamed гонит блоки через 4 слота
  (driver 2.29–2.79 ГБ), TE8 (8.11 ГБ) льётся по слоям (0.635 ГБ). CFG не включается (scale 1.0) — один
  проход DiT на шаг.
- code_map: `terminal/tools/image/sakura.py` (FILES, PROFILES, section), `terminal/fork_setup.py`
  (images_ready читает TE профиля, help), `docs/IMAGES.md` (профили и цифры).
- algorithm_argumentation: 4-step DMD фиксирован Viggle-весами; качество задаёт квант DiT и TE, скорость —
  режим (resident vs streamed) и число шагов; на 8 ГиБ Q8 возможен только стримингом, Q5 — resident.
- algorithm_diagram: algorithm-flow.mmd
