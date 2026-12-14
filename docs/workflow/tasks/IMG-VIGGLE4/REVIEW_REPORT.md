# REVIEW_REPORT IMG-VIGGLE4

- reviewer: 9ba7a8a6-9973-4bce-8a66-93acde030932 (N; `independent: false` — разрешение хозяина 06.12)
- C1..C10: true
  - C1/Viggle 4-step по карточке (steps 4/8, CFG 1, euler, dynamic scheduler) — да.
  - C2 SRP — профили в sakura.py, пайплайн-флаги в main; DiT-ядро только namespace-префикс.
  - C3 детерминизм — resident == streamed (один PNG).
  - C4 pfx — Viggle без `model.diffusion_model.` префикса, добавлено автоопределение.
  - C5 скорость — 512² 6.15 с (−63 % к Sakura 16.6), 768×1152 11.82 с (−46 %).
  - C6 качество — PSNR 4-step vs 8-step 19.06 дБ (детали отличаются) → opt-in/flag, визуальная приёмка.
  - C7 LLM — не изменён; C8 артефакты — PATCH/DOC/FAST/FULL/metrics; C9 — default остаётся quality.
- verdict: CODE_APPROVED
- product decision: **opt-in профиль `viggle4`** (flag), quality — default.
