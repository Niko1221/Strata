# DOC_IMPL IMG-VIGGLE4 (H)

- `qi21_image_main.cpp`: `--steps 1..100`, `--sigmas dynamic|"a,b,..."`; 8 без сигм — Turbo (прежнее),
  `dynamic` — FlowMatchEulerDiscreteScheduler с use_dynamic_shifting (base_shift 0.5, max_shift 0.9,
  seq 256→8192; sigma' = shift·s/(1+(shift−1)s)); отчёт `steps`, `sigmas_mode`.
- `qi21_dit.cu`: namespace-префикс тензоров определяется по файлу (`model.diffusion_model.` или без него —
  Viggle GGUF); раскладка 297 уже поддерживается.
- `terminal/tools/image/sakura.py`: `PROFILES` = quality (Q8_0, streamed, 8 шагов) / viggle4 (VIGGLE4,
  resident, 4 шага, dynamic); `section(profile=...)`.
- `terminal/serve/images.py`: `--sigmas` из cfg в strata-image; `steps` из cfg.
- `terminal/fork_setup.py`: `--images-profile quality|viggle4`; `images_ready(profile)`.
- Модель: `D:/Strata/models/webmp3/viggle4/qwen_image_2.1_turbo_Q4_K_M.gguf` (SHA b44de26e…).
