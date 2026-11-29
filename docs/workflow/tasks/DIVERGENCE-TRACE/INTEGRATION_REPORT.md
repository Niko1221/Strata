# INTEGRATION_REPORT DIVERGENCE-TRACE — #68

- build_tests: candidate build rc=0; baseline emitter-only build rc=0; targeted CTest 6/6 PASS; Python 21/21; wrapper self-test и C++ emitter test PASS.
- default_off: main `44fb2ed3` против candidate `d95e189d`, 2/2 valid, exact content/answer parity, JSONL 0/0.
- real_ab: baseline emitter-only `5f2adb80` default против candidate `d95e189d` fused; 2200/2200 records, 440 canonical groups, payload parity без route/layout, orphans/parse errors/partial tails отсутствуют.
- identity: разные exe SHA, одинаковые emitter/schema и toolchain; baseline config без CLI flag, candidate с `--trace-divergence`.
- verdict: INTEGRATION_APPROVED.
- scope: #68 diagnostic feature; optimization metrics и improvement speed gate не применяются. WorkflowNote утверждён N.
