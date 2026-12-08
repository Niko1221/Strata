### serving-smoke (context 32K, 4 slots)

| arm | model | what is on | serial tok/s | 4-up tok/s | 4-up TTFT s | engine log says |
| --- | --- | --- | ---: | ---: | ---: | --- |
| `q4_off` | qwen4-35B-A3B-Compact | no drafter | 28.5 | 45.6 | 0.94 | MTP: weights 203 MiB (fp32), experts 254 MiB, scratch + KV 506 MiB, lo |
| `q4_mtp2` | qwen4-35B-A3B-Compact | MTP sidecar, --spec 2 (the shipped default) | 28.5 | 45.7 | 1.00 | MTP: weights 203 MiB (fp32), experts 254 MiB, scratch + KV 506 MiB, lo |
| `ink_off` | inkling-2-mini-sq-20 | no drafter | 23.0 | 28.9 | 2.51 | - |
| `ink_df2` | inkling-2-mini-sq-20 | DFlash 2 drafter (the shipped auto choice) | 20.1 | 29.2 | 2.39 | [InkDFlash2] DFlash 2 drafter on: /home/sedanrobot2/.local/share/strat |
| `q4_mtp4` | qwen4-35B-A3B-Compact | MTP sidecar, --spec 4 | 28.5 | 45.2 | 0.95 | MTP: weights 203 MiB (fp32), experts 254 MiB, scratch + KV 506 MiB, lo |
| `q4_mtp2_perf0` | qwen4-35B-A3B-Compact | MTP sidecar, --spec 2 + sm_110 speed switches OFF | 28.9 | 45.5 | 0.93 | MTP: weights 203 MiB (fp32), experts 254 MiB, scratch + KV 506 MiB, lo |
| `q4_spec0` | qwen4-35B-A3B-Compact | --spec 0: the sidecar still loads, nothing is speculated | 28.2 | 45.6 | 0.95 | - |
| `q36_off` | qwen3.6-35B-A3B-UD-Q4_K_XL | no drafter | 39.1 | 63.1 | 0.59 | strata-q36: context 32768 cells, prompt chunk 1024, MTP block loaded,  |
| `q36_mtp2` | qwen3.6-35B-A3B-UD-Q4_K_XL | --mtp 2 (the shipped default) | 46.9 | 62.6 | 0.61 | [strata] 2026-12-07 17:59:49 engine started: /home/sedanrobot2/rel-com |
| `q36_mtp2_perf0` | qwen3.6-35B-A3B-UD-Q4_K_XL | --mtp 2 + sm_110 speed switches OFF | 44.5 | 62.9 | 0.60 | [strata] 2026-12-07 18:00:24 engine started: /home/sedanrobot2/rel-com |
| `ink_df2_perf0` | inkling-2-mini-sq-20 | DFlash 2 + sm_110 speed switches OFF | 19.7 | 29.2 | 2.44 | [InkDFlash2] DFlash 2 drafter on: /home/sedanrobot2/.local/share/strat |
| `hy4_off` | hy4-flash-sq-64 | no drafter | 16.7 | 14.7 | 2.32 | [strata] 2026-12-07 18:01:26 engine started: /home/sedanrobot2/strata- |
| `hy4_dfly2` | hy4-flash-sq-64 | dfly2 drafter (the shipped default) | 17.1 | 15.8 | 2.38 | [strata] 2026-12-07 18:02:45 engine started: /home/sedanrobot2/strata- |
| `iq_rel` | qwen3.8-flash-next-iq3_s | PROBE: the 0.1.75.2 release engine, no --pack and no --expert-profile | - | - | - | - |

### standard-v1 (context 32K, 4 slots)

| arm | model | what is on | 4K prompt | 4K decode | 4K TTFT | 16K prompt | 16K decode | 16K TTFT |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `q4_mtp2` | qwen4-35B-A3B-Compact | MTP sidecar, --spec 2 (the shipped default) | 904 | 41.4 | 4.51 | 852 | 42.1 | 19.22 |
| `q4_mtp4` | qwen4-35B-A3B-Compact | MTP sidecar, --spec 4 | 922 | 41.6 | 4.42 | 871 | 42.5 | 18.81 |
| `q4_spec0` | qwen4-35B-A3B-Compact | --spec 0: the sidecar still loads, nothing is speculated | 1093 | 44.4 | 3.73 | 1080 | 44.2 | 15.17 |
| `iq_off` | qwen3.8-flash-next-iq3_s | no drafter (engine 0.1.61: the 0.1.75.2 engine refuses this IQ3_S pack) | - | - | - | - | - | - |
| `iq_mtp4` | qwen3.8-flash-next-iq3_s | MTP draft layer, --spec 4 (the shipped default; engine 0.1.61) | - | - | - | - | - | - |
| `iq_df2` | qwen3.8-flash-next-iq3_s | DFlash2 drafter, tuned pack (serve picks --spec 6 --draft-conf 0.35; engine 0.1.61) | 895 | 20.8 | 4.64 | 1122 | 20.0 | 14.69 |
| `q36_off` | qwen3.6-35B-A3B-UD-Q4_K_XL | no drafter | 1713 | 41.8 | 2.40 | 1539 | 24.7 | 10.70 |
| `q36_mtp2` | qwen3.6-35B-A3B-UD-Q4_K_XL | --mtp 2 (the shipped default) | 1676 | 41.8 | 2.45 | 1496 | 24.7 | 10.99 |
| `ink_off` | inkling-2-mini-sq-20 | no drafter | 0 | 0.0 | 0.00 | 0 | 0.0 | 0.00 |
| `ink_df2` | inkling-2-mini-sq-20 | DFlash 2 drafter (the shipped auto choice) | 0 | 0.0 | 0.00 | 0 | 0.0 | 0.00 |

### long inputs, one slot (the acceleration measured against a real long prompt)

| arm | model | what is on | prompt tokens | TTFT s | prompt tok/s | decode tok/s |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `q4_spec0` | qwen4-35B-A3B-Compact | --spec 0: the sidecar still loads, nothing is speculated | 3565 | 3.4 | 1046 | 45.1 |
| `q4_spec0` | qwen4-35B-A3B-Compact | --spec 0: the sidecar still loads, nothing is speculated | 28532 | 27.3 | 1046 | 44.7 |
| `q4_spec0` | qwen4-35B-A3B-Compact | --spec 0: the sidecar still loads, nothing is speculated | 114089 | 114.3 | 998 | 43.1 |
| `q4_spec0` | qwen4-35B-A3B-Compact | --spec 0: the sidecar still loads, nothing is speculated | 215851 | 225.3 | 958 | 43.0 |
| `q4_mtp2` | qwen4-35B-A3B-Compact | MTP sidecar, --spec 2 (the shipped default) | 3565 | 4.1 | 872 | 50.3 |
| `q4_mtp2` | qwen4-35B-A3B-Compact | MTP sidecar, --spec 2 (the shipped default) | 28532 | 33.4 | 854 | 43.0 |
| `q4_mtp2` | qwen4-35B-A3B-Compact | MTP sidecar, --spec 2 (the shipped default) | 114089 | 140.0 | 815 | 44.3 |
| `q4_mtp2` | qwen4-35B-A3B-Compact | MTP sidecar, --spec 2 (the shipped default) | 215851 | 276.5 | 780 | 43.4 |
| `q4_mtp4` | qwen4-35B-A3B-Compact | MTP sidecar, --spec 4 | 3565 | 4.1 | 869 | 48.9 |
| `q4_mtp4` | qwen4-35B-A3B-Compact | MTP sidecar, --spec 4 | 28532 | 33.5 | 852 | 44.4 |
| `q4_mtp4` | qwen4-35B-A3B-Compact | MTP sidecar, --spec 4 | 114089 | 140.5 | 812 | 44.9 |
| `q4_mtp4` | qwen4-35B-A3B-Compact | MTP sidecar, --spec 4 | 215851 | 277.1 | 779 | 45.5 |
| `hy4_off` | hy4-flash-sq-64 | no drafter | 3466 | 11.3 | 306 | 22.6 |
| `hy4_off` | hy4-flash-sq-64 | no drafter | 27748 | 92.0 | 302 | 20.3 |
| `hy4_off` | hy4-flash-sq-64 | no drafter | 110960 | 395.6 | 280 | 19.7 |
| `hy4_off` | hy4-flash-sq-64 | no drafter | 209934 | 812.3 | 258 | 18.4 |
| `hy4_dfly2` | hy4-flash-sq-64 | dfly2 drafter (the shipped default) | 3466 | 10.8 | 320 | 19.6 |
| `hy4_dfly2` | hy4-flash-sq-64 | dfly2 drafter (the shipped default) | 27748 | 86.3 | 321 | 20.3 |
| `hy4_dfly2` | hy4-flash-sq-64 | dfly2 drafter (the shipped default) | 110960 | 370.2 | 300 | 19.0 |
| `hy4_dfly2` | hy4-flash-sq-64 | dfly2 drafter (the shipped default) | 209934 | 757.4 | 277 | 19.8 |
| `iq_mtp4` |  |  | not run (engine_did_not_start) | - | - | - |
| `iq_df2` | qwen3.8-flash-next-iq3_s | DFlash2 drafter, tuned pack (serve picks --spec 6 --draft-conf 0.35; engine 0.1.61) | 3595 | 4.3 | 838 | 22.8 |
| `iq_df2` | qwen3.8-flash-next-iq3_s | DFlash2 drafter, tuned pack (serve picks --spec 6 --draft-conf 0.35; engine 0.1.61) | 28562 | 24.9 | 1145 | 29.1 |
| `iq_df2` | qwen3.8-flash-next-iq3_s | DFlash2 drafter, tuned pack (serve picks --spec 6 --draft-conf 0.35; engine 0.1.61) | 95796 | 83.3 | 1150 | 29.0 |
