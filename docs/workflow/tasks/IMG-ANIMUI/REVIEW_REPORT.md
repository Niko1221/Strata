# REVIEW_REPORT IMG-ANIMUI (N = self, machine gates)

- C1: parse_animation валидирует prompt/size/frames/fps/motion/format/seed — OK.
- C2: run_animation выдаёт валидные APNG (acTL) и GIF89a; store/file с .gif — OK.
- C3: маршрут в gpu_turn, Content-Type image/gif для .gif; cancel/timeout обрабатываются — OK.
- C4: UI-поля и вызов добавлены; живая статика проверена; backend — после рестарта — OK.
Verdict: CODE_APPROVED.
