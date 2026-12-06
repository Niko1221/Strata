# FAST_RUN_REPORT ADAPTER-LAYER-ROUTE — Stage C

- window: 32k, ctx 32768, chars 80000, max-tokens 32, completionTokens 32, finishReason `length`.
- profile: `q4_0_graph_fa-2_super8_mtp0`; graph on, no-thinking, super 8, att 256, reserve 512, MTP 0, prefill 2048, KV q4_0, FA -2, fa-tile 4.
- baseline exe: `F:/tmp/workflow-adapter-route-baseline/strata-q36.exe`, SHA-256 `c1dfb9cbc70e281ca2f351475cd8147190a50c9832a073312b498c0a13f0eaf2`.
- candidate exe: `F:/tmp/workflow-adapter-route-build/strata-q36.exe`, SHA-256 `44fb2ed33ee4ae1685e8820e330a75fdebcc2f4456db2c3ef6047d76974d5410`.
- comparison_rule: baseline и candidate используют один и тот же requested/actual route mode; пути/SHA и `mode=` проверены по engine log, config, provenance, ledger и summary.

## Same-route matrix

| route | runs | baseline pp / tg | candidate pp / tg | delta pp / tg | content/answer parity |
|---|---:|---:|---:|---:|---|
| default | 3 baseline + 3 candidate | 1468.7 / 21.5 | 1481.1 / 23.3 | +0.8443% / +8.3721% | PASS |
| fused | 1 baseline + 1 candidate | 1523.0 / 23.0 | 1520.3 / 20.3 | −0.1773% / −11.7391% | PASS |
| int8 | 1 baseline + 1 candidate | 1481.3 / 22.5 | 1471.4 / 22.9 | −0.6683% / +1.7778% | PASS |
| grouped | 1 baseline + 1 candidate | 807.1 / 22.7 | 807.0 / 22.4 | −0.0124% / −1.3216% | PASS |

- Все 12 runs valid, rc=0; content SHA и answer SHA каждой пары совпали.
- Default content SHA: `60a3efbf594d9fb272555ecc57a9a9cf85bd6aa0e47eb835dec265b8432653e3`.
- Fused/int8 content SHA совпадают с default; grouped same-route content SHA `6e8e364da828bd0916389698b1baaf35ba3c2284dc920fb76b05f53d20c4dd90` совпал между baseline grouped и candidate grouped.
- Одиночные fused/int8/grouped пары — route coverage, не performance verdict; короткий decode 32 tokens и один замер tg не используются для speed acceptance.
- Cross-route bundle `stage-c-fast-32k-matrix-2026-11-29` сохранён отдельно: default/fused/int8 exact parity, grouped против default имеет ожидаемое различие между маршрутами; он не используется для behavior-pure verdict.

## Raw

- Same-route acceptance: `glm/2026-11-29_session/adapter-extraction/stage-c-same-route-fast-2026-11-29`.
- Cross-route exploratory: `glm/2026-11-29_session/adapter-extraction/stage-c-fast-32k-matrix-2026-11-29`.
- Примечание: `stage-c-fast-cross-route-note.md`.

- decision: `pass`.
