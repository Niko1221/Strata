# INTEGRATION_REPORT ADAPTER-EXTRACTION — Stage A

- fast_32k_dynamics: 3 baseline + 3 candidate, 6/6 valid, exact parity; median pp +0.08855585831062385%, tg +5.069124423963145%.
- full_160k_dynamics: exact parity, pp +2.508802816901423%, tg −0.613496932515345%, severe regression нет.
- full_200k_dynamics: exact parity, pp +2.044907778668792%, tg 0%, severe regression нет.
- build_tests: CUDA build rc=0; targeted CTest 5/5 PASS; N `CODE_APPROVED_FINAL`.
- verdict: INTEGRATION_APPROVED
- scope: только Stage A header extraction; Stage B/C, merge, push и release не одобрены.
