# FAST_RUN_REPORT IMG-WARM

- `strata-image --warm --te TE8 --dit SakuraQ8 --vae VAE`: прочитано 8 709 519 552 + 7 591 580 704 +
  675 508 656 = 16 976 608 912 B за 27 344 мс (SSD ~620 МБ/с), rc=0, `STRATA-IMAGE WARM OK`.
- после прогрева прогон 768×1152 (8 шагов, cond-cache hit): total 18.99 с (steps 17.26 с) — тёплый.
- `fork_setup --check` не изменился: abiray ready, images ready; `warm_images('quality')` спавнит процесс.
