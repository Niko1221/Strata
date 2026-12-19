# Lever sweep 2026-12-14T00:58:19-06:00

### strata-3090-gsq-iq3xxs-cache
```
run 1:   2.4 s  prompt  37  gen 512  215.1 tok/s
run 2:   2.0 s  prompt  37  gen 512  251.8 tok/s
run 3:   2.0 s  prompt  37  gen 512  251.7 tok/s
run 4:   2.0 s  prompt  37  gen 512  251.7 tok/s
run 5:   2.0 s  prompt  37  gen 512  251.5 tok/s
run 6:   2.0 s  prompt  37  gen 512  251.1 tok/s
MEDIAN 251.6 tok/s  (min 215.1, max 251.8)
  pp target  2048 | actual   1991 |   0.54 s |    3684 tok/s
  pp target  2048 | actual   1992 |   0.53 s |    3770 tok/s
  pp2048 ->    3727 tok/s (median of 2, n=1991 tokens)
  pp target  8192 | actual   7831 |   1.81 s |    4338 tok/s
  pp target  8192 | actual   7832 |   1.81 s |    4331 tok/s
  pp8192 ->    4335 tok/s (median of 2, n=7831 tokens)
strata serve: prompt 37 tokens = 33 reused + 4 read in 12 ms (333.6 tok/s), 512 generated in 2021 ms (253.4 tok/s), drafts accepted 262 of 598, 1 checkpoints
strata serve: suffix drafts: 4 windows, 8 of 12 drafts accepted
strata serve: prompt 1991 tokens = 0 reused + 1991 read in 493 ms (4041.9 tok/s), 8 generated in 34 ms (236.8 tok/s), drafts accepted 4 of 9, 1 checkpoints
strata serve: prompt 1992 tokens = 0 reused + 1992 read in 479 ms (4157.2 tok/s), 8 generated in 42 ms (192.1 tok/s), drafts accepted 3 of 12, 1 checkpoints
strata serve: prompt 7831 tokens = 0 reused + 7831 read in 1761 ms (4446.0 tok/s), 8 generated in 33 ms (245.4 tok/s), drafts accepted 4 of 9, 1 checkpoints
strata serve: prompt 7832 tokens = 0 reused + 7832 read in 1766 ms (4433.8 tok/s), 8 generated in 31 ms (260.6 tok/s), drafts accepted 4 of 7, 1 checkpoints
```

### strata-3090-lever-lookup
```
run 1:   2.5 s  prompt  37  gen 512  207.9 tok/s
run 2:   2.0 s  prompt  37  gen 512  262.0 tok/s
run 3:   2.0 s  prompt  37  gen 512  262.2 tok/s
run 4:   2.0 s  prompt  37  gen 512  261.9 tok/s
run 5:   2.0 s  prompt  37  gen 512  261.5 tok/s
run 6:   2.0 s  prompt  37  gen 512  261.3 tok/s
MEDIAN 261.7 tok/s  (min 207.9, max 262.2)
  pp target  2048 | actual   1993 |   0.60 s |    3329 tok/s
  pp target  2048 | actual   1990 |   0.52 s |    3863 tok/s
  pp2048 ->    3596 tok/s (median of 2, n=1991 tokens)
  pp target  8192 | actual   7831 |   1.82 s |    4315 tok/s
  pp target  8192 | actual   7833 |   1.81 s |    4330 tok/s
  pp8192 ->    4322 tok/s (median of 2, n=7832 tokens)
strata serve: prompt 37 tokens = 33 reused + 4 read in 12 ms (333.6 tok/s), 512 generated in 2021 ms (253.4 tok/s), drafts accepted 262 of 598, 1 checkpoints
strata serve: suffix drafts: 4 windows, 8 of 12 drafts accepted
strata serve: prompt 1991 tokens = 0 reused + 1991 read in 493 ms (4041.9 tok/s), 8 generated in 34 ms (236.8 tok/s), drafts accepted 4 of 9, 1 checkpoints
strata serve: prompt 1992 tokens = 0 reused + 1992 read in 479 ms (4157.2 tok/s), 8 generated in 42 ms (192.1 tok/s), drafts accepted 3 of 12, 1 checkpoints
strata serve: prompt 7831 tokens = 0 reused + 7831 read in 1761 ms (4446.0 tok/s), 8 generated in 33 ms (245.4 tok/s), drafts accepted 4 of 9, 1 checkpoints
strata serve: prompt 7832 tokens = 0 reused + 7832 read in 1766 ms (4433.8 tok/s), 8 generated in 31 ms (260.6 tok/s), drafts accepted 4 of 7, 1 checkpoints
```

### strata-3090-lever-pf1024
```
run 1:   2.5 s  prompt  37  gen 512  205.6 tok/s
run 2:   2.0 s  prompt  37  gen 512  251.6 tok/s
run 3:   2.0 s  prompt  37  gen 512  251.5 tok/s
run 4:   2.0 s  prompt  37  gen 512  251.3 tok/s
run 5:   2.0 s  prompt  37  gen 512  251.2 tok/s
run 6:   2.0 s  prompt  37  gen 512  250.7 tok/s
MEDIAN 251.3 tok/s  (min 205.6, max 251.6)
  pp target  2048 | actual   1991 |   0.58 s |    3427 tok/s
  pp target  2048 | actual   1992 |   0.55 s |    3611 tok/s
  pp2048 ->    3519 tok/s (median of 2, n=1991 tokens)
  pp target  8192 | actual   7831 |   2.00 s |    3919 tok/s
  pp target  8192 | actual   7831 |   1.99 s |    3933 tok/s
  pp8192 ->    3926 tok/s (median of 2, n=7831 tokens)
strata serve: prompt 37 tokens = 33 reused + 4 read in 12 ms (333.6 tok/s), 512 generated in 2021 ms (253.4 tok/s), drafts accepted 262 of 598, 1 checkpoints
strata serve: suffix drafts: 4 windows, 8 of 12 drafts accepted
strata serve: prompt 1991 tokens = 0 reused + 1991 read in 493 ms (4041.9 tok/s), 8 generated in 34 ms (236.8 tok/s), drafts accepted 4 of 9, 1 checkpoints
strata serve: prompt 1992 tokens = 0 reused + 1992 read in 479 ms (4157.2 tok/s), 8 generated in 42 ms (192.1 tok/s), drafts accepted 3 of 12, 1 checkpoints
strata serve: prompt 7831 tokens = 0 reused + 7831 read in 1761 ms (4446.0 tok/s), 8 generated in 33 ms (245.4 tok/s), drafts accepted 4 of 9, 1 checkpoints
strata serve: prompt 7832 tokens = 0 reused + 7832 read in 1766 ms (4433.8 tok/s), 8 generated in 31 ms (260.6 tok/s), drafts accepted 4 of 7, 1 checkpoints
```

### strata-3090-lever-kvint8
```
run 1:   2.5 s  prompt  37  gen 512  205.7 tok/s
run 2:   2.0 s  prompt  37  gen 512  258.2 tok/s
run 3:   2.0 s  prompt  37  gen 512  258.2 tok/s
run 4:   2.0 s  prompt  37  gen 512  258.1 tok/s
run 5:   2.0 s  prompt  37  gen 512  257.9 tok/s
run 6:   2.0 s  prompt  37  gen 512  257.6 tok/s
MEDIAN 258.0 tok/s  (min 205.7, max 258.2)
  pp target  2048 | actual   1991 |   0.52 s |    3806 tok/s
  pp target  2048 | actual   1991 |   0.50 s |    4005 tok/s
  pp2048 ->    3906 tok/s (median of 2, n=1991 tokens)
  pp target  8192 | actual   7833 |   1.61 s |    4863 tok/s
  pp target  8192 | actual   7832 |   1.61 s |    4860 tok/s
  pp8192 ->    4861 tok/s (median of 2, n=7832 tokens)
strata serve: prompt 37 tokens = 33 reused + 4 read in 12 ms (333.6 tok/s), 512 generated in 2021 ms (253.4 tok/s), drafts accepted 262 of 598, 1 checkpoints
strata serve: suffix drafts: 4 windows, 8 of 12 drafts accepted
strata serve: prompt 1991 tokens = 0 reused + 1991 read in 493 ms (4041.9 tok/s), 8 generated in 34 ms (236.8 tok/s), drafts accepted 4 of 9, 1 checkpoints
strata serve: prompt 1992 tokens = 0 reused + 1992 read in 479 ms (4157.2 tok/s), 8 generated in 42 ms (192.1 tok/s), drafts accepted 3 of 12, 1 checkpoints
strata serve: prompt 7831 tokens = 0 reused + 7831 read in 1761 ms (4446.0 tok/s), 8 generated in 33 ms (245.4 tok/s), drafts accepted 4 of 9, 1 checkpoints
strata serve: prompt 7832 tokens = 0 reused + 7832 read in 1766 ms (4433.8 tok/s), 8 generated in 31 ms (260.6 tok/s), drafts accepted 4 of 7, 1 checkpoints
```

restored baseline
