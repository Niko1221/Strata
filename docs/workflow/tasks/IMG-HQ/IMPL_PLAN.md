# IMPL_PLAN IMG-HQ (H)

1. Скачать viggle4 Q5_K_M (5.01 ГБ) и Q8_0 (7.59 ГБ); SHA из SHA256SUMS Abiray.
2. `sakura.py`: FILES VIGGLE4_Q5/VIGGLE4_Q8; PROFILES `viggle4_q5` (resident, TE4, 1152) и
   `viggle4_q8` (streamed, TE8, 2048); `viggle4` (Q4) — тестовый, пометить.
3. Тесты 512²: Q5 resident (время/VRAM), Q8 streamed+TE8 (время/VRAM), PSNR Q8 vs Q4; 768×1152 Q5/Q8.
4. Принятие: PASS, PSNR > 25 дБ; Q4-файл удалить после проверки (по слову «q4 — тесты»).
