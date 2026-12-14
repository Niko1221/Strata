# DOC_IMPL IMG-TE-CACHE

- math: cond = qi21_condition(qwen3vl_te_encode(tokens(prompt))); при кэше cond/cond0 читаются как f32
  бит-в-бит; ключ детерминирован по входным данным, значения не зависят от режима TE (в ключе te-mode).
- code_map: engine/src/image/qi21_image_main.cpp (CondCache, cond_cache_key/load/save, ветка hit),
  terminal/tools/image/animate.py (--cond-cache).
- argumentation: TE8 encode ~1.7 с на кадр; серии (animate, правки одного промпта) платят его каждый раз;
  кэш 0.3 МБ на промпт против 1.7 с на кадр.
- algorithm_diagram: algorithm-flow.mmd
