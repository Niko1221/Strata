# INTEGRATION_REPORT IMG-HQ

- fast_512: Q5 resident 6.66 s / Q8 streamed 11.01 s warm (30.21 s cold) — PNG PASS, driver 6.87 / 2.29 GB.
- full_768: Q5 12.48 s / Q8 14.51 s — PNG PASS, driver 6.70 / 2.79 GB.
- profiles: `viggle4_q5`, `viggle4_q8` в sakura.py + fork_setup; `viggle4` = алиас Q5; Q4-запись удалена.
- docs: docs/IMAGES.md обновлён (профили, времена, память, Q4-история).
- base: 699104692, ветка task/IMG-HQ, ветка перенесена на переписанный main 46c503f58 (дерево байт-в-байт).
- verdict: INTEGRATION_APPROVED
