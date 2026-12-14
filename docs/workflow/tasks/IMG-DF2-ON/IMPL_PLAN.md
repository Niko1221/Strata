# IMPL_PLAN IMG-DF2-ON (H)

1. Источник RadixArk/Qwen4-35B-A3B-Dflash2 (config.json+model.safetensors) → tools/dflash2_pack.py --q4_0.
2. Пак в D:/Strata/dflash2/qwen4-35b-a3b-dflash2.q4_0.pack (405 419 008 B, sha 0396fb…).
3. fork_setup: `--draft auto|mtp|dflash2`; при DFlash2 — без --spec 2, args += --draft-model, cfg.drafting=dflash2.
4. Проверки: sha пака, drafting.apply → dflash2/--spec 6 без двойного --spec; замер AB — отдельной задачей.
