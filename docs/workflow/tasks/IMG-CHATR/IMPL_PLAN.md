# IMPL_PLAN IMG-CHATR (H)

1. `qi21_dit`: prefix-кэш ×2 — `prefix_key[2]`, `prefix_len[2]`, `pk/pv` на два слота; `blocks_pass(...,slot)`;
   `qi21_dit_step_slot(..., int prefix_slot)`; старая `qi21_dit_step` — обёртка слота 0.
2. `qi21_image_main`: `--cfg-scale F` (default 1), `--negative TEXT` (default ""); энкод negative до закрытия
   TE (план te-released); два прохода на шаг и смешивание; отчёт `cfg`, `sigmas_mode`.
3. `sakura.py`: профиль `chatr_bf16` (dit chatr BF16, streamed, steps 35, sigmas dynamic, cfg_scale 5.0,
   max_side 1152); `images.py`: прокинуть `--cfg-scale`/`--negative`.
4. Тесты: 512² 35 шагов cfg 5 streamed (PASS, время, VRAM); сравнение с Viggle/Sakura — только справочно.
