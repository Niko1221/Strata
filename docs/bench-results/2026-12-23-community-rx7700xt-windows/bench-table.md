
| Metric                           | Baseline (12/17 v0.2.33)           | Now (v0.2.40 + kq23 + 960 + Q6=0 (clean host)) | Change                             |
|----------------------------------|------------------------------------|------------------------------------------------|------------------------------------|
| Decode, 16K-token context        | 40-49 tok/s (26-27 ms/window)      | 93-109 tok/s (26-27 ms/window)                 | +134%                              |
| Decode, short prompt             | ~25.0-25.5 ms/window (46-52 tok/s) | 24.8-25.0 ms/window (116-119 tok/s)            | -3% per window, +137% tok/s        |
| Held-out real prompts (8 unseen) | 38-56 tok/s                        | 95-127 tok/s                                   | +126% to +180% depending on prompt |
| Prefill, 16K prompt              | ~1,311-1,331 tok/s                 | ~1,710-1,712 tok/s                             | +31%                               |
| Expert cache hit rate            | 91.6% (91.8% in suite)             | 89.3% (85.3% in suite)                         | -2.3 pts                           |
| Coding 8-task suite              | 8/8 pass, 34 s, median 43 tok/s    | 8/8 pass, 11 s, median 150 tok/s               | 0 pass, median +250%               |

16K prompt: 16096 tokens of code, short prompt: 344 tokens, 3 reps each; decode tok/s from the server's own timings.
