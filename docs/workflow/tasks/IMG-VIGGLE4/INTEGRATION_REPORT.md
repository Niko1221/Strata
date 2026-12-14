# INTEGRATION_REPORT IMG-VIGGLE4

Сервер форка с профилем viggle4 (`fork_setup --images on --images-profile viggle4`):

- startup: `image generation: sakura-qwen-image-2.1-turbo-uncensored-viggle4 VIGGLE4 on cuda` (health ок);
- `POST /v1/images/generations` 512×512, seed 42 → **HTTP 200**, PNG URL, `strata.seconds 28.51`,
  `steps 4`, `total_ms 27579`, `gpu_policy unload` (текстовик выгружен/восстановится при следующем чате);
- direct-прогон того же конфига: 6.15 с (разница — unload текстового движка и старт job).

Артефакт: `glm/2026-12-11_session/evidence/vg_api_body.json`, `fork_viggle3.log`.
