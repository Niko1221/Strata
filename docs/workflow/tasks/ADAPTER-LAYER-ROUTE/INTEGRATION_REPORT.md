# INTEGRATION_REPORT ADAPTER-LAYER-ROUTE — Stage C

- fast_32k_dynamics: same-route matrix 12/12 valid и exact parity; default 3 пары pp 1468.7→1481.1 (+0.8443%), tg 21.5→23.3 (+8.3721%); fused/int8/grouped по одной паре как route coverage.
- full_160k_dynamics: 2/2 valid, exact parity; pp 907.9→908.1 (+0.0220%), tg 16.4→16.3 (−0.6098%).
- full_200k_dynamics: 2/2 valid, exact parity; pp 748.2→748.2 (0%), tg 12.9→12.8 (−0.7752%).
- build_tests: CUDA build rc=0; targeted CTest 5/5 PASS; compiled selector 5120/5120 и sabotage control PASS.
- identity: baseline `c1dfb9cb`, candidate `44fb2ed3`; exe/config/provenance/engine log/route mode проверены независимым A verifier.
- verdict: INTEGRATION_APPROVED.
- scope: Stage C завершает #67; merge/push выполняются отдельно, push не входит в текущее разрешение.
