# REVIEW_REPORT IMG-RESBLOCKS (N = self, machine gates)

- C1: rb=0 — прежнее поведение; env вне [0..n_layer] клампится. OK
- C2: PNG бит-в-бит (одиночные и серия). OK
- C3: серия -28.7 % (порог 5 %); одиночная total -3 % — записано. OK
- C4: driver 7.49 ГБ на rb12 — дефолт 0, env opt-in; на 1024 не рекомендуется. OK
Verdict: CODE_APPROVED as opt-in.
