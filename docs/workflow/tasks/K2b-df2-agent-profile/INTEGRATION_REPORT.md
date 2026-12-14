# INTEGRATION_REPORT K2b-df2-agent-profile

- fast_32k_dynamics: pass по цели: медиана правила 56,0 с против 61,7; контроль с живым DF2 55,8 с — правило
  не даёт выигрыша; selq4+K2-conf сделали DF2 в агенте нейтральным (было 74,2 с).
- full_160k_dynamics: no_change (pp 1198,7 против 1196,8; tg 58,7 против 62,4 — разброс серии).
- full_200k_dynamics: no_change (pp 1195,4 против 1200,8; tg 51,8 против 50,1; accept 24/34 = 71 %).
- verdict: ARCHIVED

Сборка: G:/tmp/build-k2b-df2/strata.exe (2026-12-06 21:39), ветка feat/k2b-df2-agent-profile @ 2d28cd545.
В main не вливается; в main идёт только порт DF2 (PR Niko1221/Strata#8416 из feat/df2-port-qwen4).
