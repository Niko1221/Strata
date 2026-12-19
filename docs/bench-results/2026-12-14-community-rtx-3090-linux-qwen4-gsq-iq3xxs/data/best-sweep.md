# 3090 final lever sweep, empty cache (0.1.79, 5 reps per target)

| arm | decode tok/s | pp2048 | pp8192 | diverged of 12 | first diff |
|---|---:|---:|---:|---:|---:|
| base0179 | 258.6 | 3879.0 | 4576.7 | 0/12 | - |
| prefill4096 | 258.2 | 4102.1 | 4853.7 | 0/12 | - |
| slots12288 | 257.6 | 3869.2 | 4557.4 | 0/12 | - |
| slots14336 | 256.6 | 3846.5 | 2755.7 | 0/12 | - |
| kvk8v4 | 224.0 | 2248.9 | 3636.4 | 1/12 | 6 |
| kvres | 255.5 | 3834.7 | 4517.4 | 0/12 | - |
| headalias | ERROR no health | | | | |
| qsaindex | 258.5 | 3892.9 | 4566.9 | 0/12 | - |
