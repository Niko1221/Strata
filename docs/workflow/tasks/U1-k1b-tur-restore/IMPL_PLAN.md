# IMPL_PLAN U1-k1b-tur-restore

1. H: диагностика без смены поведения — в serve (q4lite) печатать профиль стадий prefill/restore под env
   `STRATA_Q4_PROFILE=1`: файлы `engine/src/q4lite/q4_serve.hpp` (точка печати после prefill/декода тура),
   данные уже собирает `eng.profile_report()`. Ядро не меняется.
2. Замер: агентский сценарий S2 ×3 (`glm/scripts/run_k2b_agent_2026-12-06.sh`-профиль), разбор строк профиля —
   prefill дельты (PLE gather/hash, GEMM экспертов, attention) vs restore чекпойнта vs sampling.
3. По данным — один рычаг: (а) готовый тур-чекпойнт (`STRATA_CKPT_POOL_READY`, политика park_pool_plan:
   проверить, выделяется ли заранее при conversation cache); (б) перекрытие restore с prefill дельты
   (async copy уже есть в conversation_copy/park); (в) если виноват prefill — задача уходит в U2 (fused-порог),
   U1 закрывается no_change с evidence.
4. SRP: всё новое — в q4lite/serve-частях; в общий generate.cpp — только при доказанной необходимости.
5. Приёмка: FAST 32k ×3 (туры 1–4 ≤10 с, ответы равны), FULL 160k/200k (нормальные окна — полный промпт 150k/195k),
   N-ревью C1–C10, speed gate +4 % (иначе MERGE_BLOCKED_POLICY).
