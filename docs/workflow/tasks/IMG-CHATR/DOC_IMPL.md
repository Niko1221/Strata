# DOC_IMPL IMG-CHATR (H)

- `qi21_dit`: **два prefix-кэша** (`prefix_key[2]`, `prefix_len[2]`, pk/pv на два слота);
  `qi21_dit_step_slot(..., prefix_slot)`; старая `qi21_dit_step` — обёртка слота 0.
- `qi21_image_main`: `--cfg-scale F`, `--negative TEXT`; энкод отрицательного условия до закрытия TE
  (план te-released); два прохода на шаг (slot 1 uncond, slot 0 cond), `vel = u + cfg(c−u)`;
  отчёт `cfg_scale`; статы стриминга переносятся в итоговый `dit_st` (streamed/slots/copied).
- `sakura.py`: профиль `chatr_bf16` (CHATR_BF16 14.23 ГБ, streamed, 35 шагов, dynamic, cfg_scale 5.0,
  negative « », max_side 1152); `images.py` прокидывает `--cfg-scale`/`--negative`.
- Модель: `D:/Strata/models/webmp3/chatr/qwen-image-2.1-step90000-BF16.gguf` (SHA 027501fd…).
