# DOC_IMPL K2-df2-adaptive

- Реализовано новым файлом server_parts/*.py + подключение в server.py (ядро не тронуто, дефолты не менялись).
- Юнит-проверка: engine_args выдаёт ожидаемые --draft-conf/--spec/--kv по auto-политике (см. REPORT §9).
- Приёмка прогонами: K25-auto-r1..3 (агент), K7-kvauto-200k, FULL-df2auto-200k.
