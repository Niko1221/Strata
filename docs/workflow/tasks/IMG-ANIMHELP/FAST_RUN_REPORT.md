# FAST_RUN_REPORT IMG-ANIMHELP

- `python terminal/tools/web_i18n.py` — rc=0 (каталоги полные, плейсхолдеры совпадают).
- `python -m unittest serve.test_web_i18n` из terminal — 6 тестов, OK (1 skip: нет node).
- живой сервер: `/` содержит 8 вхождений images.help*, `/web/locales/ru.json` отдаёт перевод
  «Какие настройки быстрее, а какие качественнее», `/web/app.css` содержит .img-help.
