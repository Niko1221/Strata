# DECISION_RECORD IMG-UTF8PROMPT

- decision: ACCEPTED — промпт аниматора передаётся файлом UTF-8.
- reason: на Windows argv идёт через ANSI-кодовую страницу; кириллица ломала токенизатор.
- evidence: FAST_RUN_REPORT.md, evidence/anim_ru.apng/gif.
