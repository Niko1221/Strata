# DOC_IMPL U5-ple-vram-cache

## Что сделано (ветка archive/u5-ple-vram-cache, коммиты 48352f5f5 + 1193e15ab)
- Новый файл `engine/include/strata/core/ple_vram_cache.hpp` + `engine/src/core/ple_vram_cache.cu`:
  LRU-кэш декодированных PLE-юнитов (токен = 16 row-id + 2560 float) в VRAM; FNV-ключ, D2D на попадании
  прямо в `ple_emb`, H2D+вставка на промахе; бюджет `STRATA_PLE_VRAM_MIB` (default 0 = off).
- `engine/src/q4lite/q4_engine.cu`: include, поле `ple_vram`, init в `Q4Engine::init` (env, key_len PLE_N_HEADS,
  row_floats ple_dim), ветка в `e_ple_gather` (hash → resolve → ple_emb без host-буфера и H2D).
- `engine/src/q4lite/CMakeLists.txt`: файл добавлен в список CUDA-исходников.
- Default-off: без env путь побитово прежний.

## Почему SRP
Вся логика — в новых файлах; в q4_engine — только точка вызова (одна ветка) и член.

## Результат A/B (glm/2026-12-07_session/u5/)
32k ×3: off pp 1529,6/1514,9/1530,1 — on 1524,9/1512,9/1521,9 (−0,4…−1,0 %);
160k: 1578,1 → 1572,4; 200k: 1561,7 → 1558,2; агентный S2: 55,0 → 57,5 с. Слоты и cache hit не изменились.
Вывод: host row cache + io_thread уже снимают это узкое место; VRAM-кэш тратит память без выигрыша.
