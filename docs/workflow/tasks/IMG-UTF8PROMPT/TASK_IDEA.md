# TASK_IDEA IMG-UTF8PROMPT

- goal: кириллический (и любой не-ASCII) промпт из UI/CLI не падает в strata-image: передавать его файлом
  UTF-8, а не argv (на Windows argv приходит в CP1251, токенизатор ждёт UTF-8).
- constraints: APNG/GIF без изменений; путь prompt-файла — рядом с кадрами.
- expected: animate с русским промптом выдаёт кадры; ошибка «regex input is not valid UTF-8» уходит.
- base_sha: 74b563b74; branch: task/IMG-UTF8PROMPT
