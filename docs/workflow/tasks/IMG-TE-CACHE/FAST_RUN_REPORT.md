# FAST_RUN_REPORT IMG-TE-CACHE

- одна картинка 512² viggle4_q8 seed 42: warm miss (IMG-HQ evidence hq_q8_512) 11.01 с -> hit 8.65 с
  (-21.4 %), stage encode 1692 ms -> 0 ms; холодный miss с чтением TE8 с SSD 29.48 с (не сравнение).
- инвалидция: другой prompt -> miss (encode 1786 ms), повтор -> hit; PNG hit == miss побитово.
- cache file 294 940 B (C,L,L0 + f32).
