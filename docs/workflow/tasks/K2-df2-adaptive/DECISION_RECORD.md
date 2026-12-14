# DECISION_RECORD K2-df2-adaptive

- Решение: **no_change** (ARCHIVED).
- Evidence: FAST 32k агент: K25b-auto 90.8 с (baseline DF2 conf0.8 = 99,7 с, -9,4%); FULL 160k: auto pp 1199.9 / base 1196.8 (в пределах шума, progress не выполнен); 200k: auto pp 1202,3 tg 58,8 против base 1200,8/50,1 (tg +17,4%).
- Причина: gate MERGED требует progress на 160k и 200k; на 160k разница в шуме.
- Код остаётся в ветке задачи (opt-in), в main не вливается; может быть принят как исключение по слову хозяина.
