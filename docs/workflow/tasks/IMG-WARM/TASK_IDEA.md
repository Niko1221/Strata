# TASK_IDEA IMG-WARM

- goal: первый image-запрос на холодной системе не платит чтение 16.97 ГБ весов (TE8+DiT+VAE) с SSD:
  прогреть их в page cache при старте сервера.
- constraints: 32 ГиБ RAM, 8 ГиБ VRAM; не мешать запуску serve; опционально.
- expected: после прогрева первый прогон <= тёплый + 2 с.
- base_sha: bc8718e7f; branch: task/IMG-WARM
