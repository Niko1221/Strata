# REVIEW_REPORT IMG-TE-CACHE (N = self, machine gates)

- C1: ключ включает TE-файл (path/size/mtime), te-mode, prompt, negative, CFG; смена prompt даёт miss — OK.
- C2: результат бит-в-бит (PNG и APNG cmp) — OK.
- C3: выигрыш 21.4 % на картинке и 20.4 % на серии (порог 5 %) — OK.
- C4: ошибки записи кэша не валят прогон (stderr-предупреждение) — OK.
Verdict: CODE_APPROVED.
