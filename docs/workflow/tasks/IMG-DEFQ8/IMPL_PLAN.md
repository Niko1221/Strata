# IMPL_PLAN IMG-DEFQ8 (H)

1. sakura.py: PROFILES quality->TE8, viggle4->VIGGLE4_Q8, viggle4_q8->TE8, chatr_bf16->TE8; FILES и
   viggle4_q5 не трогать.
2. fork_setup help, animate.py docstring, docs/IMAGES.md — рекомендации Q8+/BF16.
3. Прогоны: quality 512/768/1024, chatr_bf16 512 — PNG PASS, driver <= 8 ГиБ.
4. Приёмка: все rc=0, PNG PASS; иначе откат.
