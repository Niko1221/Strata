# INTEGRATION_REPORT ADAPTER-ROUTE — Stage B

- fast_32k_dynamics: 3 Stage A baseline + 3 Stage B candidate, 6/6 valid, exact parity; median pp +0.7897065831574679%, tg −0.4672897196261627%.
- full_160k_dynamics: Stage A `cf98c40a` vs Stage B `c1dfb9cb`, default/default; exact parity, pp +0.16545334215751772%, tg 0%.
- full_200k_dynamics: Stage A `cf98c40a` vs Stage B `c1dfb9cb`, default/default; exact parity, pp −0.0802031813928683%, tg 0%.
- build_tests: CUDA build rc=0; targeted CTest 5/5 PASS; N `CODE_APPROVED_FINAL`.
- verdict: INTEGRATION_APPROVED
- scope: только Stage B route adapter; Stage C, merge, push и release не одобрены.
