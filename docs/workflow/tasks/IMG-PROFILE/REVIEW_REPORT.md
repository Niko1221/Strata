# REVIEW_REPORT IMG-PROFILE (N = self, machine gates)

- C1: profile валидируется по cfg["profiles"], неизвестный — 400. OK
- C2: frames 2..512 в API/UI, exe 1..1024; 120 проходит. OK
- C3: cfg_for подменяет dit/te/режимы; для серверного профиля — исходный cfg. OK
- C4: UI передаёт profile в оба запроса; статика отдаётся. OK
- C5: steps по умолчанию — из выбранного профиля (quality 8, viggle4 4, chatr 35); явный steps приоритетнее.
Verdict: CODE_APPROVED.
