# DECISION_RECORD IMG-VIGGLE4

- Решение: **принято как opt-in профиль `viggle4`** (flag): `fork_setup --images-profile viggle4`
  или `sakura.section(profile="viggle4")`.
- Профиль: Viggle/Qwen-Image-2.1-viggle-turbo (4-step DMD) Q4 GGUF + uncensored TE Sakura + VAE,
  max_side 1152, динамические сигмы; default остаётся `quality` (Sakura Q8 8-step streamed).
- Замер: 512² 6.15 с (−63 %), 768×1152 11.82 с (−46 %); PSNR 4 vs 8 = 19.06 дБ; визуальная приёмка — за хозяином.
- Файл модели: `D:/Strata/models/webmp3/viggle4/qwen_image_2.1_turbo_Q4_K_M.gguf` (4.19 ГБ, SHA b44de26e…).
