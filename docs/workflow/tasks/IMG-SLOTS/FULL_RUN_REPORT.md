# FULL_RUN_REPORT IMG-SLOTS (768×1152)

- Sakura Q8 768: s4a2 warm 13.14/13.16 с (steps 10.36/10.43); s6a2 12.32/12.33 с (steps 9.60/9.65) —
  AB BA стабильно, -5.5 % total, -7.6 % steps; PNG бит-в-бит.
- default после правки (6 слотов, без env): sk768 warm 12.41 с (steps 9.59) — подтверждает выигрыш.
- память: 6 слотов добавляют ~0.5 ГБ driver к 2.79 ГБ (Sakura 768) и ~0.9 ГБ к 3.2 ГБ (ChatR); OOM нет.
