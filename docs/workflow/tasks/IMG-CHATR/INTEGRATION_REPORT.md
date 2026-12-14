# INTEGRATION_REPORT IMG-CHATR

Сервер форка с профилем `chatr_bf16` (`fork_setup --images on --images-profile chatr_bf16`):

- `POST /v1/images/generations` 512×512, seed 42 → **HTTP 200**, PNG URL;
  `[strata] image done in 234.3 s (unload)`; `strata`: steps 35, quant CHATR_BF16, total 232.4 с,
  `gpu_policy unload` (текстовик вернётся при следующем чате).
- Direct-прогон: 220.6 с — разница на unload/старт job. BF16 14.2 ГБ идёт при driver 3.9 ГБ.
- Артефакты: `glm/2026-12-11_session/evidence/chatr_api_body.json`, `fork_chatr.log`.
