# IMPL_PLAN IMG-PROFILE (H)

1. images.py: _profile_field (по cfg["profiles"]), job["profile"] в parse_request/parse_animation;
   cfg_for(job) — секция профиля поверх серверной; run() использует run_cfg; run_animation — job profile;
   frames 2..512.
2. fork_setup: images["profiles"] = все PROFILES (sakura.section).
3. exe: clamp кадров 1..1024.
4. UI: select Profile (quality/viggle4/chatr_bf16), frames max 512; body.profile в обоих вызовах.
