# IMPL_PLAN DIT-DEQ1 (H)

1. `qi21_dit_stream.hpp`: `DitStreamItem` += `type, K, N, f16_off`; `dit_streamer_open(..., slot_bytes16, ...)`;
   статы: `slot16_bytes`.
2. `qi21_dit_stream.cu`: staging (raw slot_bytes, один) + N f16-слотов; issue: upload raw в staging, затем
   `te_dequant_f16(type, staging + (off-base), K, N, slot16 + f16_off, copy_stream)`; up_ev после декванта;
   resident-путь и API issue/wait/done прежние; `dit_streamer_block` (streamed) возвращает f16-слот.
3. `qi21_dit.cu`: `W2.soff` (f16-офсет в слоте); при streamed сборка items с f16 layout (align 256) и
   slot_bytes16; `wp/mm/mm16`: для streamed-блочных — `TE_F16` и `slot16 + w.soff`.
4. `qi21_image_main.cpp`/отчёт: `dit_dequant_once` в JSON.
5. Тесты: эквивалентность streamed vs resident (vel/PNG бит-в-бит), скорость Q5/Q8 512/768/1024,
   память; регрессия LLM 32k.
