# FULL_RUN_REPORT ADAPTIVE-EXPERT-REBALANCE

- Дата: 2026-11-30.
- Profile: KAT IQ4_XS, graph on, q4_0, MTP0, super-chunk8, att256, reserve512, FA v2/tile4, maxTokens512.
- Baseline main exe SHA-256: `d95e189dd0f755d5eadd3264d3d60cb212106911a766882b4b192777a25f28a9`.
- Candidate B1 exe SHA-256: `137ea473d63e2dde5fbf880acdf82f2e60e8da5f648b08cbf9514d01f88fe899`.
- Candidate prompt-cap exe SHA-256: `dcb21af82f096d52d0571317d9a66b248e60fe07f239c29908e9667f7bda7ad2`.

`pp` — скорость обработки входного промпта, `tg` — скорость генерации ответа, `exact parity` — побайтное совпадение ответа, `AB/BA` — прямой и обратный порядок прогонов, `swap` — перестановка эксперта в GPU-слоте, `H2D` — копирование данных с CPU в GPU.

## Default-off control main vs candidate

| Окно | Метрика | Baseline | Candidate | Delta |
|---|---|---:|---:|---:|
| 160k | pp median | 906.5 | 907.15 | +0.0717% |
| 160k | tg median | 15.6 | 16.1 | +3.2051% |
| 200k | pp median | 746.8 | 746.95 | +0.0201% |
| 200k | tg median | 12.3 | 12.5 | +1.6260% |

- 8/8 valid, exact parity PASS на обоих окнах.
- Policy identity `off` 8/8.
- Регрессии default-off нет.

Summary SHA-256: `0e1a2af11738dad05f0b52cc9216cbf1c4200baca545337f2159b1c20eb83b15`.
Ledger SHA-256: `cd03f3dac4b73fd41ec4cd75011f45329808788ccd90f9c73d09b4abe27ac468`.

## Apply 160k — исходный hard fail

| Метрика | Baseline | Candidate | Delta |
|---|---:|---:|---:|
| pp | 906.5 | 908.6 | +0.2317% |
| tg | 16.0 | 15.2 | −5.0000% |
| exact parity | — | FAIL | разные SHA |
| swaps | — | 256 | — |
| H2D bytes | — | 427897856 | — |

Summary SHA-256: `05cfe724248cb082f61949f93eb6619ece04d987de41e13f0f7518f28ab8e93d`.
Ledger SHA-256: `1bfeff97fc8757eaada55258b0bc2fc522dcd240e470f6c59d2739ab2d4748a9`.

## Fixed-slots placement control

`fixed slots` — режим без перестановки экспертов. Он отделяет эффект pure policy от эффекта размещения.

| Метрика | Baseline | Candidate | Delta |
|---|---:|---:|---:|
| pp | 906.8 | 907.6 | +0.0882% |
| tg | 14.6 | 15.1 | +3.4247% |
| exact parity | — | PASS | один SHA |
| swaps | — | 0 | PASS |
| H2D bytes | — | 0 | PASS |

Fixed-slots ответ отличается от normal baseline, поэтому placement влияет на численный результат.

Summary SHA-256: `a0049c0277d91b70b31c5ffe37e425966da163e3690928439c0ca8967c0351d7`.
Ledger SHA-256: `4da098ac5768dbab5cce60b73197f39d236b4583de083f5c23ed55ef7fd5631c`.

## Apply 160k после prompt-cap fix

H сохранил прежний prompt cap 2048. Decode продолжил использовать adaptive cadence/cap.

| Метрика | Baseline | Candidate | Delta |
|---|---:|---:|---:|
| pp | 906.7 | 907.0 | +0.0331% |
| tg | 15.9 | 15.8 | −0.6289% |
| exact parity | — | FAIL | разные SHA |
| rebalances | — | 14 | — |
| swaps | — | 484 | — |
| H2D bytes | — | 808945664 | — |

Первое расхождение сместилось с 59-го на 202-й символ (индекс 201 при счёте от нуля). Prompt-cap mismatch был частично исправлен, но decode adaptive placement всё ещё меняет ответ.

Summary SHA-256: `714bd055705c43245afd2b506a12e24b1737c5eba94c6930209d6f58309103ad`.
Ledger SHA-256: `9e661eebe1cd213b6d703d3be9eec917fd03b1456f8ef88d5d957b5afd889429`.

## 200k apply

Не запускался: после hard fail на 160k дальнейший apply-прогон не может изменить verdict exact parity. Для 200k есть только default-off control.

## Итог

- Default-off: PASS, регрессии нет.
- Shadow: PASS, no-apply.
- Apply: FAIL по exact parity на 160k после обоих code fixes.
- Решение: `ARCHIVED/no_change/regress`, production code в main не merge.
- Shadow diagnostic может быть отдельным полезным scope, но не принят в рамках текущего apply acceptance.
