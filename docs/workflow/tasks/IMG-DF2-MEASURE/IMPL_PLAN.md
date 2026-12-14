# IMPL_PLAN IMG-DF2-MEASURE (H)

1. Два сервера (8099 MTP, 8100 DFlash2) с prefill 8192; один и тот же промпт 32k/160k/200k,
   max_tokens 96, temperature 0; брать pp/tg из лога движка и wall из запроса.
2. Решение: >=+4 % на всех точках — оставить; иначе откат дефолта (MTP) и prefill.
