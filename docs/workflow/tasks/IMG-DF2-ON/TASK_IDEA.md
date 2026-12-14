# TASK_IDEA IMG-DF2-ON

- goal: включить DFlash2-драфтер для Abiray Qwen4-35B в fork_setup: пак Qwen4 (RadixArk) → D:/Strata/dflash2;
  `--draft auto` = DFlash2 при наличии пака, иначе MTP; откат `--draft mtp`.
- constraints: 8 ГиБ; DFlash2 требует ~580 МиБ VRAM; замена Auto-дефолта — при наличии пака.
- expected: cfg несёт --draft-model и drafting=dflash2; serve/drafting.apply даёт один --spec 6.
- base_sha: 78cf38604; branch: task/IMG-DF2-ON
