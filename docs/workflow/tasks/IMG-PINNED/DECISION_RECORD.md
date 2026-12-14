# DECISION_RECORD IMG-PINNED

- decision: ARCHIVED — already implemented; отдельная работа не нужна.
- reason: streamed DiT уже загружает блоки через pinned staging: `upload()` в qi21_dit_stream.cu копирует
  в 32-МиБ pinned-буферы (два, кольцо) восемью потоками и отправляет cudaMemcpyAsync на copy-стриме.
  Перемер дал прежние числа (Viggle 512 s6 9.63–9.79 с), то есть рычаг уже в базе.
- evidence: engine/src/image/dit/qi21_dit_stream.cu (PIN_CHUNK, pinned[2], cudaMemcpyAsync).
