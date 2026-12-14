# TASK_IDEA IMG-TE-CACHE

- goal: повторный prompt при том же TE не должен кодироваться заново: cond-строки кэшируются на диск
  по ключу (TE путь+размер+mtime+режим, prompt, negative, CFG).
- constraints: 8 ГиБ; без изменения результата (PNG бит-в-бит); инвалидция по файлу TE и режиму.
- expected: hit пропускает TE open+encode (TE8 ~1.7 с тёплый, ~20 с холодный); серия animate ≥5 %.
- base_sha: d7852c5ef; branch: task/IMG-TE-CACHE
