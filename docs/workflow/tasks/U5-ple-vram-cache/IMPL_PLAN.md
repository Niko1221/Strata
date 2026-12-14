# IMPL_PLAN U5-ple-vram-cache

1. H: новый файл `engine/include/strata/core/ple_vram_cache.hpp` + `.cu` (SRP): LRU-кэш строк в VRAM
   (ключ — номер строки таблицы, значение — байты строки как в файле), бюджет в МиБ, статистика hit/miss.
2. Подключение: q4lite-путь `q4_engine.cu` (около `gather_batch`): до host-gather спросить VRAM-кэш;
   промахи — собрать списком, одним H2D-композитом залить и внести; эмбеддинг читает либо VRAM-кэш, либо
   собранный буфер. Главный serve-движок (`generate.cpp`, prefill.on_taps/PLE) — вторая точка, если формат
   строки совпадает (та же таблица).
3. Budget: `STRATA_PLE_VRAM_MIB` (default 0 = off, default-on не делаем до приёмки), учёт в VRAM-резерве
   рядом с expert cache; отдавать слоты только при нехватке.
4. Замер: агентный S2 (chunk 8192, U4) ×3, pp дельты туров 2–4; 200k FULL; слоты экспертов.
5. Приёмка: pp дельты +5–10 %, слоты ≥ −100, ответы (cold-recall) идентичны; иначе ARCHIVED/no_change.
