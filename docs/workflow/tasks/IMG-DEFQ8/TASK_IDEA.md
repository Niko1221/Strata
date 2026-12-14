# TASK_IDEA IMG-DEFQ8

- goal: дефолты локальных image-профилей — только Q8+/BF16 (Sakura Q8, Viggle Q8, ChatR BF16, TE 8-bit);
  поддержка низших квантов (Q4/Q5/TE4) сохраняется в коде как opt-in.
- constraints: 8 ГиБ VRAM, 32 ГиБ RAM; TE8 streamed; ChatR BF16 35 шагов с CFG.
- expected: quality/chatr на TE8 без OOM, цифры сняты; профили viggle4/viggle4_q8 на Q8+TE8.
- base_sha: 8d558337d; branch: task/IMG-DEFQ8
