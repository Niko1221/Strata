# TASK_IDEA IMG-Q4FAST

- goal: дать быстрый режим картинок: Q4_K_M (3.77 ГиБ) **resident** в VRAM, без стриминга, для размеров
  до 768 px; качество/Sakura-уровень остаётся за Q8 streamed.
- idea_algorithm: профили в `sakura.py` (`quality` = Q8_0 + dit streamed; `fast` = Q4_K_M + dit resident,
  max_side 768); `fork_setup --images-fast`; сервер получает готовую images-секцию.
- idea_diagram: idea-flow.mmd
- constraints: не менять DiT-код; Q4-файл уже есть (SHA 69cba…); Q8-профиль не трогать; если Q4 resident
  1024² OOM — fast ограничен 768.
- expected_effect: Q4 resident 512² ~2–3× быстрее Q8 streamed при том же seed-классе; VRAM ≤ 8 ГиБ.
- base_sha: `e28b540c4`
- branch: `task/IMG-Q4FAST`
