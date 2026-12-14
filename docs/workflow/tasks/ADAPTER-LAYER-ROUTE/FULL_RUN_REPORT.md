# FULL_RUN_REPORT ADAPTER-LAYER-ROUTE — Stage C

- 160k: 2/2 valid, rc=0, finishReason `length`, completionTokens 512; exact content/answer parity. Baseline pp 907.9/tg 16.4, candidate pp 908.1/tg 16.3; pp +0.022028857803735313%, tg −0.609756097560965%; decision `progress`.
- 200k: 2/2 valid, rc=0, finishReason `length`, completionTokens 512; exact content/answer parity. Baseline pp 748.2/tg 12.9, candidate pp 748.2/tg 12.8; pp 0%, tg −0.7751937984496138%; decision `progress`.
- comparison_rule: одинаковые окна/профиль/instruction/master, route `default` на обеих сторонах, trace=0, graph on, MTP=0.
- baseline exe: `F:/tmp/workflow-adapter-route-baseline/strata-q36.exe`, SHA-256 `c1dfb9cbc70e281ca2f351475cd8147190a50c9832a073312b498c0a13f0eaf2`.
- candidate exe: `F:/tmp/workflow-adapter-route-build/strata-q36.exe`, SHA-256 `44fb2ed33ee4ae1685e8820e330a75fdebcc2f4456db2c3ef6047d76974d5410`.
- 160k content SHA обеих сторон: `aa623c6ccf39c4b153e45923d7f9a6114ef4ab34ea0fcf95f3134a4036b64df5`; answer SHA `28328411d8c942be47251b722bdcd234368be9b1786ec0fc592140541591aa4e`.
- 200k content SHA обеих сторон: `80da283900013e75ef679585cddda22a3650d526493975add66b9c6b40a24708`; answer SHA `f1256500ab3b268701490abe4268ac5fee8b51b5eb3133422bee02e5f810f4c0`.
- peak VRAM: 160k 6991/6991 MiB; 200k 6945/6945 MiB. Min RAM: 160k 0.24/0.26 GiB; 200k 0.26/0.08 GiB.
- Severe regression отсутствует: pp в пределах шума, tg −0.61% и −0.78%.
- speed_gate: improvement +4% не применяется к behavior-pure refactor; acceptance основан на exact parity и отсутствии severe regression.
- raw: `glm/2026-11-29_session/adapter-extraction/stage-c-full-compare-2026-11-29`.
- independent identity verifier: `stage-c-runtime-proof.json`, full 4/4 и fast 12/12 PASS.
