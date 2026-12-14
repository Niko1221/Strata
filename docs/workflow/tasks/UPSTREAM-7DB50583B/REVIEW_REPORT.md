# REVIEW_REPORT UPSTREAM-7DB50583B

- Reviewer: N (сеанс-ревьюер; self, owner-approved, independent=false). Разрешение хозяина 2026-12-06: A/H/N в одном сеансе.
- Candidate: `0afb6598fbe4dd0c26f41643ad1dd82dee217911`; base main `cf0445722`; upstream `7db50583b`.
- Code review: q36 не изменён (diff 3c..7db=0); конфликт settings_register решён узким гибридом (KN_RE → CALL_RE+SECOND_RE+ARCH_FNS), реестр 2078, --check rc=0; gemm_w16_parity `_WIN32` = upstream.
- Parity: 4/4 (iq_multi, native_expert_down_ref, gemm_w16, native_grouped).
- Speed: FAST 32k ×3 пары; FULL 160k/200k — см. FAST/FULL. Подтверждённого регресса нет.
- Инварианты: дефолтный q4lite/q36-путь прежний; новые модули opt-in; имена STRATA_ — контракт.
- Ограничения: HIP/SYCL/Metal не запускались; full engine sanitizer not-run; quality-набор не перемерялся (модель не менялась).
- Verdict: CODE_APPROVED.
