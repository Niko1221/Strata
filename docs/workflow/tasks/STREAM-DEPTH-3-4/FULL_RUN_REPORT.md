# FULL_RUN_REPORT

- 160k AB: baseline depth=2 pp 907.4 / tg 16.3; candidate depth=3 pp 908.1 / tg 15.4; delta pp +0.0771%, delta tg −5.5215%; answer parity FAIL.
- 200k AB: baseline depth=2 pp 747.9 / tg 12.9; candidate depth=3 pp 747.5 / tg 12.7; delta pp −0.0535%, delta tg −1.5504%; answer parity FAIL.
- Controlled probe 32k, фиксированные 13 слотов: depth=2/3/4 дают одинаковый content SHA в 3/3 прогонах.
- Controlled probe 160k, фиксированные 8 слотов: depth=2 и depth=3 дают одинаковый content SHA; фактический `stream depth=3` подтверждён, pp 908.4 / 908.3, tg 15.2 / 15.3.
- Вывод: ring scheduling/lifetime исправен. Авто-placement depth=3/4 уменьшает число VRAM-слотов (26→19→13), меняет CPU/GPU expert path и ответы; hard parity gate не проходит.
- decision: `regress` на 160k и 200k; merge запрещён.
