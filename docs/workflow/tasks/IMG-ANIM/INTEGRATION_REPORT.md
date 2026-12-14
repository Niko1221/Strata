# INTEGRATION_REPORT IMG-ANIM

Инструмент CLI (`terminal/tools/image/animate.py`) с профилем viggle4; серверных изменений нет.
Проверка: оба файла открываются Pillow — `anim_blend.apng` 8 кадров/250 мс, `anim_vary.gif` 4/500 мс;
генерация 6.6–11.6 с/кадр (viggle4 Q4, 512²). Артефакты в `glm/2026-12-11_session/evidence/anim_*`.
