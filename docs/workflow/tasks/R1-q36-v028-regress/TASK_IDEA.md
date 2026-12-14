# TASK_IDEA R1-q36-v028-regress

## Факт (07.12)
q36 (Huihui hybrid, 40 слоёв, 8-ГБ sm_86): сборки из апстрим-базы v0.2.28 (209be8e61, чистая flash_next,
`G:/tmp/build-u6-main`) падают на первом длинном запросе:
`cudaMemcpyAsync(ecpu, cpu_out, (size_t) n_ent * N * 4, HostToDevice) failed: an illegal memory access`
(`q36_engine.cu:3943`), и с `STRATA_Q36_PINNED_LAYERS=-1`, и с `CUDA_LAUNCH_BLOCKING=1`; пиннинг не причина
(0 pinned — та же ошибка). Старая сборка v0.2.27 (`G:/tmp/build-f73230`) на том же конфиге и машине работает
(с `--pinned-layers -1`, 154 с на 12k; с пиннингом 37/40 слоёв — illegal: отдельный дефект pinned-арены на
8-ГБ WDDM, тоже зафиксировать).

## Что уже исключено
- q36-исходники (`src/qwen35/**`, `.cuh`) между v0.2.27 и v0.2.28 идентичны (git diff пуст).
- Заголовки-зависимости q36: единственный диф — `prefill/fused_tile_rule.hpp` (+sm120 mid_all), sm_86 не задет.
- DEFINES сборок совпадают (VERIFY_MAX_T=8 и пр.); отличается только версия 0.1.74.2→0.1.75.2.
- Геометрия: чистый build с STRATA_GEOMETRY=flash_next (без geometry_selected.hpp) — падает так же.

## Идея
1. Диагностический патч (default-off env STRATA_Q36_DEBUG): печать перед копией `n_ent, N (tokens), T (tmax),
   Kp, tmax, байты ecpu/cpu_out` и проверка `n_ent*N*4 <= выделенного ecpu` — поймать переполнение/несоответствие.
2. Сравнить прохождение тех же переменных в v0.2.27 (рабочая сборка) — где они расходятся.
3. Найти коммит v0.2.28, меняющий kVerify/Kp/tmax-раскладку для hybrid (по grep kVerify/Kp в общих заголовках),
   либо дать апстриму reproduction (сборка+конфиг) — PR/issue по слову.
4. Исправление — в нашем q36-слое (SRP), в апстрим — только подтверждённый фикс.

## Критерий
Huihui 12k на 8-ГБ карте: без ошибки, ответ тот же; KAT-190k (harness-профиль) — без регресса (эталон:
176 174 токена, needle hit, 417,9 с на v0.2.27).
