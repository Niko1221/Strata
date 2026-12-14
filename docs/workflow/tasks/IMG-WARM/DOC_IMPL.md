# DOC_IMPL IMG-WARM

- math: прогрев = чтение всех байтов трёх файлов в page cache ОС (RAM 32 ГиБ позволяет держать 16.97 ГБ);
  первый прогон затем берёт веса из RAM, как тёплый.
- code_map: engine/src/image/qi21_image_main.cpp (--warm), terminal/fork_setup.py (warm_images).
- argumentation: холодный первый прогон 26–31 с против тёплых 12.4–13.1 с (768×1152) — разница это диск;
  фоновая загрузка при старте сервера переносит её до запроса.
- algorithm_diagram: algorithm-flow.mmd
