# IMPL_PLAN IMG-WARM (H)

1. strata-image: флаг `--warm` — последовательно читает TE/DiT/VAE (буфер 8 МБ), печатает объёмы,
   выходит rc=0; CUDA не инициализируется.
2. fork_setup: `warm_images(profile)` — фоновый Popen `strata-image --warm` при images_on до старта serve.
3. Приёмка: объём прогрева = сумме файлов; после прогрева первый прогон тёплый; --check не затронут.
