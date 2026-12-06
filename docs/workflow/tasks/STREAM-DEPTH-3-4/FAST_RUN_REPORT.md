# FAST_RUN_REPORT

- window: 32k.
- runs: 9 depth-прогонов (depth=2/3/4 по 3) плюс default-off main/candidate pair.
- hardware: RTX 3060 Ti 8 GiB, KAT-Coder-V2.5-Dev-35B-A3B-MTP-ABLITERATED.i1-IQ4_XS.gguf.
- build_flags: CUDA candidate `84c98c2db0bcd1be2b5178cc7258c8581f428cb2e0e6ab453ac77c958bc4b707`; targeted CTest 14/14 PASS.
- default_off: main `d95e189d…` vs candidate `84c98c2d…`, exact content/answer parity, 32/32 токена.
- depth=2: pp median 1460.4, tg median 21.9, content SHA `60a3efbf…`.
- depth=3: pp median 1465.1, tg median 20.6, content SHA `60a3efbf…`.
- depth=4: pp median 1468.3, tg median 20.4, content SHA `6e8e364d…` — отличается от depth=2/3 в 3/3 прогонах.
- depth identity: фактический depth подтверждён для всех точек.
- decision: `pass` для depth=3 на fast-этапе; depth=4 получает parity blocker и не допускается к full.
