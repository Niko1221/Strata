# IMPL_PLAN IMG-VIGGLE4 (H)

1. `qi21_image_main.cpp`: `--steps N` (1..100) и `--sigmas dynamic|"a,b,..."`: 8 без сигм — Turbo (как было);
   `dynamic` — FlowMatchEulerDiscreteScheduler с use_dynamic_shifting (base_shift 0.5, max_shift 0.9,
   seq 256→8192): mu от числа латентных токенов, sigma' = shift·s/(1+(shift−1)s); иначе uniform;
   проверка len == steps+1; отчёт `sigmas_mode`.
2. Viggle GGUF: Q4_K_M 4.19 ГБ (Abiray), SHA256SUMS; раскладка проверяется open-report (297/265).
3. Тесты: 4 шага 512/768×1152; шаг и total против Sakura Q8 8 шагов; PASS; PNG — визуальная приёмка.
4. При удаче — профиль 4-step в sakura.py (по слову хозяина о хранении файла).
