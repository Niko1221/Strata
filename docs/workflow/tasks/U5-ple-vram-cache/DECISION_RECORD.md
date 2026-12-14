# DECISION_RECORD U5-ple-vram-cache

- decision: ARCHIVED (no_change)
- what: LRU-кэш декодированных PLE-строк в VRAM (96/64 МиБ) поверх host row cache; интеграция в q4_engine
  (`STRATA_PLE_VRAM_MIB`, default off), API + реализация + хуки в gather.
- how checked: агентный S2 (chunk 8192) A/B: total 55,0 (off) vs 57,5 с (on); pp дельт 903/1183/1317 vs 911/1182/1386;
  200k A/B: pp 1561,7 vs 1558,2. Слоты не изменились (1574).
- expected: pp дельт +5–10 %. Result: 0 % — host-кэш строк + io_thread уже снимают это узкое место.
- why not main: улучшения нет; кэш тратит VRAM и код без выигрыша. Код сохранён в ветке
  `archive/u5-ple-vram-cache` (форк) и в bundle `glm/2026-12-07_session/u5/u5-ple-vram-cache.bundle`.
- evidence: glm/2026-12-07_session/u5/{u5-off,u5-on,200k-off,200k-on}.jsonl, metrics 200k no_change.
