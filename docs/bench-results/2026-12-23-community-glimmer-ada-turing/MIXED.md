# Mixed GPU prompt processing on Glimmer

Use the hardware, unmodified build, server options and warm-up in [the long-session report](README.md). Keep GPU 0 on Ada and GPU 1 on Turing. In [the engine initialization](https://github.com/Niko1221/Strata/blob/715c2c3b1/engine/src/glimmer/glimmer_engine.cu#L1548-L1569), the automatic choice of GLIMMER_KV_FLASH_FP32 uses device 0. The [Q8 dispatch](https://github.com/Niko1221/Strata/blob/715c2c3b1/engine/src/glimmer/glimmer_engine.cu#L4065-L4074) checks the individual device. With this order, GPU 1 can miss the pre-Ampere FP32 path. These measurements compare two settings of the same executable. No kernel trace was taken.

Start a fresh server for each run with the variable unset (A) or exported as GLIMMER_KV_FLASH_FP32=1 (B). Repeat in A, B, B, A order. The contributor ran this sequence twice. Each fp-off run used the automatic setting, with the variable unset. After the arithmetic warm-up, run this command from the report directory, choosing a different output file each time.

```sh
python3 -c "from agent import benchmark; from pathlib import Path; benchmark('http://127.0.0.1:19873', Path('replay.jsonl'), 32906)"
```

The prompt contained 32,908 tokens, including 138 shared with the warm-up. Six follow-ups added 45 tokens each. Rates below use total tokens divided by total phase time. Client time includes both phases. [All 56 measurements](mixed.jsonl) include generated lengths and acceptance counts.

| Run | Initial prompt tok/s | Initial decode tok/s | Initial seconds | Follow-up prompt tok/s | Follow-up decode tok/s | Six follow-ups seconds | Exact |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1-fp-off | 374.62 | 20.52 | 90.66 | 111.67 | 24.07 | 17.44 | 7/7 |
| 1-fp-on | 515.70 | 23.19 | 66.37 | 121.70 | 28.52 | 14.95 | 7/7 |
| 1-rev-fp-on | 515.41 | 23.14 | 66.41 | 121.56 | 28.52 | 14.96 | 7/7 |
| 1-rev-fp-off | 374.55 | 20.52 | 90.67 | 111.56 | 24.07 | 17.44 | 7/7 |
| 2-fp-off | 374.45 | 20.52 | 90.70 | 111.80 | 24.06 | 17.45 | 7/7 |
| 2-fp-on | 515.33 | 23.11 | 66.42 | 121.44 | 28.49 | 14.96 | 7/7 |
| 2-rev-fp-on | 515.20 | 23.11 | 66.44 | 121.54 | 28.49 | 14.97 | 7/7 |
| 2-rev-fp-off | 374.49 | 20.54 | 90.69 | 111.85 | 24.09 | 17.43 | 7/7 |

These are four runs per setting on one hardware pair. No general quality or token parity claim follows from the short seal answers. The FP32 dispatch requires more than 16 rows, so these measurements do not establish a direct speedup for one-token decode. Wider suffix verification can also occur. No change to engine defaults is proposed here.
