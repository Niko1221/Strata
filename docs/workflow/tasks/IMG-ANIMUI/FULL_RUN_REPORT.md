# FULL_RUN_REPORT IMG-ANIMUI

- полноценный HTTP-смоук не снят: запущенный пользователем сервер — процесс старой сборки; поднимать
  второй экземпляр рядом с 31-ГБ движком на 8 ГиБ не стал. Маршрут тонкий (validate + gpu_turn + store),
  обе ветки (APNG/GIF) проверены прямой функцией.
- UI: поля Frames/FPS/Motion/Format и кнопка Animate добавлены; результат — <img src=url> (APNG/GIF
  анимируются в браузере), подпись содержит size/frames/fps/seed/time.
