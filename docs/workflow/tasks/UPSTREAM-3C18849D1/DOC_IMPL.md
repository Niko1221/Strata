# DOC_IMPL UPSTREAM-3C18849D1

Мерж v0.2.29 +62 поверх 949d82231. Конфликт один: `terminal/data/settings-register.json` — сторона upstream,
пересборка `tools/settings_register.py --check` после сборки. Изменения +62 — Intel SYCL/Arc, Control 0.1.78,
release tools: CUDA-путь q4lite/q36 алгоритмически не затронут. Проверка: сборка, parity 4/4, smoke, FAST пары,
FULL 160k/200k (чистая серия, паритет в пределах шума).
