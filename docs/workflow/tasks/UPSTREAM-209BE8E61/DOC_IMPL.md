# DOC_IMPL UPSTREAM-209BE8E61

- H: кандидат f0343f3d2 собран (q4_lite-геометрия, CUDA sm_86) в G:/tmp/build-q4lite-merge028;
- parity/smoke: Qwen3.6 KAT (q36) и Qwen4 Abiray (q4lite) — greedy-ответы сравниваются с прежним exe;
- fast 32k: агентный сценарий 5 туров x3 (acceptance: ответы те же, время сценария в пределах шума);
- full 160k/200k — отдельным прогоном до UPSTREAM_PR_CHECK; PATCH.diff — diff upstream..candidate.
- границы: GPU-числа фиксируются FAST_RUN_REPORT.json; дефолты не менялись.
