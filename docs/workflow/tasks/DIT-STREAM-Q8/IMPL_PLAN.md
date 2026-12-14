# IMPL_PLAN DIT-STREAM-Q8 (H)

## Шаги

1. Политика `engine/include/strata/image/qi21_dit_stream.hpp` + `engine/src/image/dit/qi21_dit_stream.cu`:
   `DitStreamItem{src,bytes,off}`, `dit_streamer_open(blocks, resident, resident_bytes, slot_bytes, device,
   compute_stream, mode, budget_gib)`, `issue/wait/done/block/block_base/resident`, счётчики
   `blocks_copied/bytes_copied`. Механика — как `qwen3vl_te.cu`: два pinned 32 МиБ чанка на copy-stream,
   host-copy в потоках, события `up_ev[slot]`/`done_ev[slot]`; auto: total VRAM < 14 ГиБ → streamed.
2. Подключение в `qi21_dit.cu` (минимум): `W2.block`; разбиение плана на блоки/non-block; streamed —
   cudaMalloc слотов через streamer вместо одного `d_w`; `wp()` берёт байты из слота текущего блока
   (`streamer_block(w.block) + (w.off - block_base)`); в `blocks_pass` — prologue `issue(0),issue(1)`,
   `wait(i)` перед блоком, `done(i); issue(i+2)` после; `f16-resident` остаётся старым путём.
3. Статистика/отчёт в `qi21_dit.hpp`/`qi21_dit.cu`: `streamed, slots, blocks_copied, bytes_copied,
   full_weight_bytes`; строка open-report «weights streamed: resident + slots».
4. `qi21_image_main.cpp`: `--dit-mode auto|resident|streamed` → флаги `QI21_DIT_RESIDENT/STREAMED`,
   `QI21_DIT_MODE` env, `QI21_DIT_VRAM_GIB`; в JSON-отчёт поля dit_streamed/slots/blocks_copied/
   bytes_copied/full_weight_gb; Windows `host_peak_gb` через `GetProcessMemoryInfo` (NOMINMAX).
5. Сборка: `strata-image` nvcc (CUDA 13.3, sm_86) с новым .cu; шум — `sdcpp_noise/apply.py --prepare noiseinc`.
6. Тесты: эквивалентность 512² (seed 42, resident vs streamed — latent/PNG), G4 три прогона streamed,
   полные 768×1152 и 1024², Q5 resident как контроль.
7. Серверный stage: `serve/images.py` runner "strata", `tools/image/sakura.py`, `fork_setup` images-секция,
   e2e PNG через API + текстовый «привет» после.

## Файлы
- engine/include/strata/image/qi21_dit_stream.hpp (new)
- engine/src/image/dit/qi21_dit_stream.cu (new)
- engine/src/image/dit/qi21_dit.cu (connection)
- engine/include/strata/image/qi21_dit.hpp (stats/flags)
- engine/src/image/qi21_image_main.cpp (--dit-mode, Windows host peak)
- docs/workflow/tasks/DIT-STREAM-Q8/* (артефакты)

## Риски/проверки
- Бюджет 6 ГиБ: 2 слота достаточно (слот ≈150 МБ Q8); на 1024² активации — следить по report.
- Префикс-кэш: per-step image pass = 32 загрузки; prefix — только при смене cond.
- Ошибки copy-stream (нехватка pinned/памяти) обязаны всплыть на `wait` (stream error) — проверяется
  негативным тестом с крошечным бюджетом не требуется: malloc вернёт ошибку на open.
