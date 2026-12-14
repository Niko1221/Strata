# TASK_IDEA IMG-FRAMES

- goal: серия кадров (animate vary) в одном процессе: один open TE/DiT/VAE и один encode промпта,
  дальше N seed-ов; кадры побитово те же, что поштучные прогоны.
- constraints: 8 ГиБ; -o при --frames>1 — каталог с frame_<NNN>.png.
- expected: >=5 % на серии из 6 кадров.
- base_sha: 6683f661f; branch: task/IMG-FRAMES
