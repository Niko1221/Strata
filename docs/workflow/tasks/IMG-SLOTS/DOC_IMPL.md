# DOC_IMPL IMG-SLOTS

- math: слоты = room/slot_bytes (room = бюджет минус resident); в streamed копия блока ждёт done того же
  слота; больше слотов — глубже конвейер PCIe. ahead — на сколько раньше выпускать копию блока.
- code_map: engine/src/image/dit/qi21_dit_stream.cu (slots, события), engine/src/image/dit/qi21_dit.cu
  (issue(0..ahead-1), issue(i+ahead)).
- argumentation: на 8 ГиБ бюджет 6 ГиБ; при slot около 237 МБ (Q8 DiT) до 6 слотов помещаются, driver
  растёт на ~0.5 ГБ; 6 слотов убирают простой на 768 и радикально на ChatR BF16 (14.2 ГБ).
- algorithm_diagram: algorithm-flow.mmd
