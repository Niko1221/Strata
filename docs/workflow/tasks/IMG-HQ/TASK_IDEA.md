# TASK_IDEA IMG-HQ

- goal: «максимум качества при максимуме скорости» на 8 ГиБ: рабочие (не тестовые) кванты viggle4 —
  Q5_K_M (5.01 ГБ, resident) и Q8_0 (7.59 ГБ, streamed, near-lossless), uncensored TE 8bit (Sakura
  рекомендует как ближайший к official) и TE 4bit для скорости; Q4 — только тестовый.
- idea_algorithm: профили `viggle4_q5` (Q5 resident, TE4) и `viggle4_q8` (Q8 streamed, TE8); `quality`
  (Sakura Q8) остаётся; sakura.py хранит пути/размеры/SHA; fork_setup выбирает профиль.
- idea_diagram: idea-flow.mmd
- constraints: 8 ГиБ (Q5 resident ~6.5–6.8 ГБ driver, Q8 streamed ~2–3 ГБ+VAE); 4 шага dynamic; CFG 1;
  Q4 после проверки удаляется (тестовый).
- expected_effect: Q8+TE8 — максимум качества 4-step, ~8–10 с/512²; Q5 — resident ~6 с; PSNR Q8 vs Q4 > 25 дБ.
- base_sha: `699104692`
- branch: `task/IMG-HQ`
