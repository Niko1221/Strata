# DECISION_RECORD IMG-DF2-MEASURE

- decision: ARCHIVED — DFlash2 для Qwen4 на 8 ГиБ не даёт >=+4 %; авто-включение откачено, MTP — дефолт;
  DFlash2 остаётся opt-in (`--draft dflash2`), пак оставлен на диске.
- reason: драфтер (~580 МиБ VRAM) урезает кэш экспертов: tg на 32k -11.6 %, на длинных окнах паритет;
  wall-дельты -1.6…-2.8 % в пределах шума. --prefill 8192 на 8 ГиБ сервер сам урезает до 4096.
- evidence: FAST_RUN_REPORT.md, FULL_RUN_REPORT.md, PATCH.diff (откат).
