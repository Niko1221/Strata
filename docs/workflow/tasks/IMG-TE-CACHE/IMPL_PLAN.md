# IMPL_PLAN IMG-TE-CACHE (H)

1. qi21_image_main.cpp: --cond-cache DIR / STRATA_IMAGE_COND_CACHE; ключ FNV-1a по TE path+size+mtime+
   te_mode+prompt+negative+cfg; файл STRCOND1 (C,L,L0 + f32 cond/cond0), атомарная запись.
2. Hit: пропуск Qwen2Tok/Qwen3VlTe open и encode; stage encode 0 ms, note "cond cache hit"; отчёт
   cond_cache_hit/key.
3. animate.py: --cond-cache пробрасывается в каждый кадр.
4. Приёмка: PNG/APNG бит-в-бит; одиночная картинка и серия кадров ≥5 %.
