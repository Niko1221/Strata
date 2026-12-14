# DOC_IMPL DIT-STREAM-Q8 (H)

## Что добавлено

- `engine/include/strata/image/qi21_dit_stream.hpp`, `engine/src/image/dit/qi21_dit_stream.cu` — политика
  и механика блочного стриминга: `DitStreamItem{src,bytes,off}`, `dit_streamer_open(blocks, resident,
  resident_bytes, slot_bytes, device, compute_stream, mode, budget_gib)`, `issue/wait/done/block/resident`,
  счётчики трафика. Режим auto: total VRAM < 14 ГиБ → streamed (как у TE). Бюджет — `QI21_DIT_VRAM_GIB`
  (default 6), число слотов 2..4.
- `qi21_dit.cu` — подключение: `W2.block` (какому блоку принадлежит вес); разбиение плана на блоки и
  non-block; streamed — слоты вместо одного `d_w`, non-block веса в компактном resident-буфере;
  `wp()` читает блок из его слота; `blocks_pass`: `issue(0),issue(1)`, `wait(i)` → GEMM → `done(i)`,
  `issue(i+2)`. `f16-resident` — прежний путь без streamer.
- `qi21_dit.hpp` — флаги `QI21_DIT_STREAMED/RESIDENT`, статистика `streamed, slots, blocks_copied,
  bytes_copied, full_weight_bytes`.
- `qi21_image_main.cpp` — `--dit-mode auto|resident|streamed`, JSON-поля `dit_streamed, dit_slots,
  dit_blocks_copied, dit_bytes_copied, dit_full_weight_gb`; Windows `host_peak_gb` через
  `GetProcessMemoryInfo` (NOMINMAX).

## Инварианты

- Байты весов — GGUF-овские (mmap); GEMM получает те же указатели на те же байты, что и resident, поэтому
  streamed обязан совпасть с resident (проверяется тестом эквивалентности).
- Resident-режим и `QI21_DIT_F16_RESIDENT` не меняют поведение прежних тестов (`strata-dit-step`).
- Синхронизация: copy-stream ждёт `done_ev[slot]` перед перезаписью слота; compute-stream ждёт
  `up_ev[slot]` перед GEMM.

## Раскладки и VAE

- GGUF бывают двух раскладок MLP: 265 (fused `img_mlp.gate_up`) и 297 (Sakura/ComfyUI-GGUF:
  `img_mlp.gate_layer` + `proj`). `qi21_dit.cu` читает обе: F берётся из `gate_up` (÷2) или из `out`
  (shape[0]); в 297 два GEMM пишут половины `gu` (ld=2F), swiglu не меняется.
- VAE: `wan_vae` ждёт Wan-раскладку (`post_quant_conv`, `decoder.conv_in/mid_block/up_blocks`) — это
  Unsloth-файл `vae/qwen_image_2.1_vae_bf16.safetensors` (sha `71879ffd…`), скачан в
  `D:/Strata/models/webmp3/unsloth_vae/`. Файл Comfy-Org/ChatR (`bb21f747…`) — diffusers-имена, не читается.
- Исправлено по ходу: абсолютные офсеты в `DitStreamItem` (streamer сам вычитает base), иначе MLP-указатели
  resident-режима уходили за буфер; `flags` в `open_impl`; namespace `DitStreamer`.

## Ограничения

- Только Turbo-расписание 8 шагов (как весь `strata-image`).
- Prefix-кэш текста: при смене condition блоки перезагружаются и для prefix-прохода.
- Слоты не перекрывают prelude/head: non-block веса всегда на устройстве.

## Как собрать/запустить

```bat
python terminal/tools/image/sdcpp_noise/apply.py --prepare noiseinc
nvcc -O3 -std=c++17 -arch=native -Iengine/include -Iengine/src/image/te -Iengine/src/image/vae ^
     -Iterminal/tools/image/sdcpp_noise -Inoiseinc engine/src/image/qi21_image_main.cpp ... ^
     engine/src/image/dit/qi21_dit_stream.cu ... -lcublas -o engine-image/strata-image.exe
strata-image --te <TE.gguf> --dit <Q8.gguf> --vae <VAE> --prompt "..." -o out.png ^
             --plan te-released --te-mode streamed --dit-mode streamed --report out.json
```
`QI21_DIT_VRAM_GIB=6` меняет бюджет слотов; `QI21_DIT_MODE=resident` — как раньше.
