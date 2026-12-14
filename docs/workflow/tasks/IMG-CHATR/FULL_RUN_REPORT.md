# FULL_RUN_REPORT IMG-CHATR

ChatR Qwen-Image-2.1 Uncensored **BF16 14.23 ГБ**, стриминг блоков, 512×512, seed 42, 35 шагов,
CFG 5.0, negative `" "`, dynamic-shift sigmas, TE4 streamed:

| стадия | время |
|---|---|
| open (TE + DiT streamer + VAE) | 1.6 с |
| encode (cond + отрицательный) | 2.0 с |
| steps (35 шагов × 2 прохода CFG) | **216.6 с** (GPU 96.8 с; 2.68 с/шаг) |
| decode | 0.39 с |
| **всего** | **220.6 с** |
| driver VRAM | 3.20–3.88 ГБ |
| DiT own (streamer) | 2.02 ГБ (resident+слоты) |
| host peak | 14.9 ГБ (mmap BF16) |

PASS (PNG `chatr_512.png`). BF16 14.2 ГБ не резидентен — работает только благодаря стримингу (driver ≤3.9 ГБ).
Wall > GPU: ~120 с — PCIe-трафик слотов (14.2 ГБ × 70 проходов) и деквант BF16.

Оценка: ~3.7 мин на 512², 1024² — дольше; профиль — opt-in «максимальное качество/uncensored BF16».
