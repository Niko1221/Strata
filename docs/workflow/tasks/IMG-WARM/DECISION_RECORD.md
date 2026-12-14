# DECISION_RECORD IMG-WARM

- decision: ACCEPTED — прогрев включается при images_on, фоном; `--warm` доступен и вручную.
- reason: холодное чтение 16.97 ГБ стоит ~15 с на первом прогоне; перенос на старт сервера убирает его
  из пользовательского ожидания; риска нет (только чтение файлов).
- evidence: FAST_RUN_REPORT.md, FULL_RUN_REPORT.md.
