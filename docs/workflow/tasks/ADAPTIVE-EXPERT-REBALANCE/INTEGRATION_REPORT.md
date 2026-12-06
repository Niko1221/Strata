# INTEGRATION_REPORT

- fast_32k_dynamics: exact parity PASS, policy identity PASS, pp +0.4615%, tg 0%, speed gate FAIL; shadow 28 decisions/0 applied.
- full_160k_dynamics: default-off exact parity PASS; apply exact parity FAIL после исходного и prompt-cap fix. Финальный apply: pp +0.0331%, tg −0.6289%, 484 swaps, 808945664 H2D bytes.
- full_200k_dynamics: default-off exact parity PASS, pp +0.0201%, tg +1.6260%; apply не запускался после hard fail на 160k.
- verdict: `ARCHIVED`
