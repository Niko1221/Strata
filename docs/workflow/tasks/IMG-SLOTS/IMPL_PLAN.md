# IMPL_PLAN IMG-SLOTS (H)

1. qi21_dit_stream.cu: env STRATA_DIT_SLOTS (2..8 в пределах бюджета); дефолт по бюджету 2..6.
   События up/done — по одному на слот (массив 8) — без этого 6 слотов падали (OOB).
2. qi21_dit.cu: env STRATA_DIT_AHEAD (1..4, дефолт 2) вместо жёсткого i+2.
3. Перебор: Viggle Q8 512, Sakura Q8 768×1152; контроль AB BA; ChatR BF16 (4 шага, CFG) 512.
4. Приёмка: PNG бит-в-бит, >=5 % на 768; иначе откат к 4.
