# DECISION_RECORD IMG-OVERLAP

- decision: ARCHIVED (regress) — overlap TE/DiT open не ускоряет на PCIe-bound стенде.
- reason: оба потока конкурируют за PCIe; последовательный порядок 11.11 с против 11.86–12.11 с.
- evidence: FAST_RUN_REPORT.md; ветка-архив task/IMG-OVERLAP = 82c55f51d; PATCH.diff.
