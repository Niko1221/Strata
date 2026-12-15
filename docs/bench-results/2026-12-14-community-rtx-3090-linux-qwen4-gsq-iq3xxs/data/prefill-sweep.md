# 3090 prefill sweep (0.1.79, 5 reps per target)

| arm | decode tok/s | pp2048 | pp8192 | diverged of 12 | first diff |
|---|---:|---:|---:|---:|---:|
| base0179 | 259.1 | 3865.7 | 4571.3 | 0/12 | - |
| prefill4096 | 258.1 | 4065.8 | 4853.5 | 0/12 | - |
| prefill8192 | 257.8 | 4023.0 | 4758.6 | 0/12 | - |
| prefillauto | 256.7 | 4042.5 | 4690.9 | 0/12 | - |
| prefillpipe1 | 256.9 | 3867.8 | 4530.8 | 0/12 | - |
