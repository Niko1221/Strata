# TASK_IDEA U5-ple-vram-cache

## Шаг 0 (read-only, 07.12)
- PLE-строки читает `strata::ngram::PleReader` (`include/strata/ngram/ple_reader.hpp`): host-row cache —
  set-associative 8-way, `--ple-cache-rows`, io_thread, keep-alive; **VRAM-кэша строк нет**.
- q4lite: `q4_engine.cu:623` — `ple->gather_batch(rows, N, ple_host, err)` → host → затем H2D в эмбеддинг.
- Апстрим уже закрыл: io_thread, host row cache 1M, PLE_COMPACT/PLECopyStream; fused-порог 1024.

## Идея
VRAM hot-cache свежих PLE-строк (~32–64 МиБ, LRU) поверх host-кэша:
- попадание: строка уже в VRAM → сразу в эмбеддинг (без H2D);
- промах: read из host-кэша/SSD → H2D композитом (батч построчных копий);
- цена: 50–100 слотов экспертов (VRAM), при бюджете 64 МиБ ≈ 7,5k строк.

## Критерий
FAST: pp дельты (агентный тур 2–4, chunk 8192) +5–10 %; слоты не ниже −100; FULL 200k без регресса;
ответы идентичны (cold-recall проба).
