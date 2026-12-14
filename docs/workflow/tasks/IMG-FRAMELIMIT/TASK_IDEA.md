# TASK_IDEA IMG-FRAMELIMIT

- goal: аниматор принимает до 512 кадров (было 2..32), чтобы 120 кадров @ 24 fps работали из UI и CLI.
- constraints: API уже 2..512; exe clamp 1024; память сборки кадров — в разумных пределах.
- expected: --frames 120 проходит валидацию; серия >32 реально генерируется.
- base_sha: 57c868d97; branch: task/IMG-FRAMELIMIT
