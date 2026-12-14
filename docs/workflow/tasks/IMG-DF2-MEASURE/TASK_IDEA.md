# TASK_IDEA IMG-DF2-MEASURE

- goal: замерить DFlash2 (Qwen4-пак) против MTP на 8 ГиБ на 32k/160k/200k; при >=+4 % оставить авто-DFlash2
  и --prefill 8192, иначе откатить.
- constraints: окно 204800; один и тот же промпт; сервер сам решает, влезает ли prefill 8192.
- expected: решение по wall/pp/tg; дефолт меняется только при выигрыше.
- base_sha: 409f6153e; branch: task/IMG-DF2-MEASURE
