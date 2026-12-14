# TASK_IDEA IMG-PROFILE

- goal: выбор профиля изображения прямо в Images (quality / viggle4 / chatr_bf16) и снятие лимита кадров:
  до 512 в API/UI (exe принимает до 1024), чтобы 120 кадров @ 24 fps были возможны.
- constraints: API-совместимость (значения полей), профиль per-request поверх серверного конфига.
- expected: profile в теле запроса меняет модель/шаги; frames=120 проходит валидацию.
- base_sha: 241008ad0; branch: task/IMG-PROFILE
