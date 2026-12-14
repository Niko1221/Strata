# IMPL_PLAN IMG-FBC (H)

1. Новый `engine/include/strata/image/qi21_step_cache.hpp`: `rel_l1(a,b,n)`, класс политики
   (tau, prev_x, prev_vel, runs, skips), решение `skip_next(x, n)`.
2. `qi21_image_main.cpp`: `--fcache off|<tau>` (+env `QI21_FCACHE_TAU`); в цикле шагов: решение пропуска,
   при skip — vel = prev_vel без `qi21_dit_step`; отчёт `steps_run`, `steps_skipped`.
3. Тесты: 512² full vs tau∈{0.02,0.05,0.1} — время, PSNR к full; при удачном tau — 768×1152.
   Приёмка: ≥10 % и PSNR ≥ 30 дБ, иначе ARCHIVED.
