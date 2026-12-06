# FAST_RUN_REPORT ADAPTIVE-EXPERT-REBALANCE — B1

- Дата: 2026-11-30.
- Окно: 32k, 6 прогонов на arm: 3 baseline + 3 candidate, порядок AB.
- Profile: KAT IQ4_XS, graph on, q4_0, MTP0, super-chunk8, att256, reserve512, FA v2/tile4, maxTokens32.
- Exe SHA-256: `137ea473d63e2dde5fbf880acdf82f2e60e8da5f648b08cbf9514d01f88fe899`.

`pp` — скорость обработки входного промпта (prefill), `tg` — скорость генерации ответа (decode), `exact parity` — побайтное совпадение ответа.

## Default-off control

| Метрика | Baseline | Candidate | Delta |
|---|---:|---:|---:|
| pp median | 1464.4 | 1466.4 | +0.1366% |
| tg median | 21.7 | 21.6 | −0.4608% |
| exact parity | — | PASS | 6/6 один SHA |
| valid runs | 3/3 | 3/3 | PASS |
| policy identity | off | off | PASS 6/6 |

Summary SHA-256: `6e8d7052b7141b80e86f5d97c836ae46b0d0a53bd9efcea8624333a11aeae218`.
Ledger SHA-256: `ab28933cecbf504c10a1117559c2273971a4bb0da604e75297af06ddf95f5be1`.

## Shadow control

| Метрика | Baseline | Candidate | Delta |
|---|---:|---:|---:|
| pp median | 1479.2 | 1465.4 | −0.9329% |
| tg median | 22.7 | 22.6 | −0.4405% |
| exact parity | — | PASS | 6/6 один SHA |
| valid runs | 3/3 | 3/3 | PASS |
| policy identity | off | shadow | PASS 6/6 |
| candidate rebalances | — | 28 | shadow decisions |
| executed rebalances | — | 0 | PASS |
| applied swaps / H2D | — | 0 / 0 | PASS |

`shadow` — диагностический режим: policy считает решения, но не переставляет экспертов.

Summary SHA-256: `5f9a7434047e0db6e50908dbb9d62ab44ecb1af0af5cf75ea4b4c4733be9286f`.
Ledger SHA-256: `3b365acab29f849614bb30bc6a271a608ad8990781c58c4acba89ccdd3b5fb02`.

## Apply control

| Метрика | Baseline | Candidate | Delta |
|---|---:|---:|---:|
| pp median | 1473.6 | 1480.4 | +0.4615% |
| tg median | 22.4 | 22.4 | 0.0000% |
| exact parity | — | PASS | 6/6 один SHA |
| valid runs | 3/3 | 3/3 | PASS |
| policy identity | off | apply | PASS 6/6 |
| candidate rebalances | — | 9 | 3 на candidate run |
| executed rebalances | — | 9 | вызовы policy |
| фактические swaps / H2D | — | 0 / 0 | fallback-вызовы не дали изменений |

`apply` — режим, в котором policy реально применяет ребаланс. На коротком 32k решения остались fallback, поэтому это не proof apply-эффекта.

Speed gate на 32k не пройден: pp +0.4615%, tg 0%. Решение `flag`, полный runtime обязателен.

Summary SHA-256: `e47a8687bafe6c89eab9432a03b6d58cacbdda699d1f3bf9492c0d700e408cf0`.
Ledger SHA-256: `ed3fdf2359a1faa807272c15ffa6381f98df8208db53ed9a0e57451a0570bbab`.

## Итог

Fast controls подтвердили identity, exact parity и shadow no-apply. Они не подтвердили ни speed benefit, ни безопасность реальных swaps на полном окне. Полный runtime после B1 выявил hard fail по exact parity; см. `FULL_RUN_REPORT.md`.
