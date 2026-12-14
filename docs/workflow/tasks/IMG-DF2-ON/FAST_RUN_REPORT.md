# FAST_RUN_REPORT IMG-DF2-ON

- конверсия: 81 тензор, 405 419 008 B, sha256 0396fbc9a0569ec33e3890408491ccb1dc7e5c2fc5e771a58763293beed21d29
  — совпал с QWEN4_PACK_BYTES/SHA256 в drafting.py.
- serve_cfg('abiray', draft_mode='auto'): cfg.drafting=dflash2, --spec 2 отсутствует, --draft-model на месте.
- drafting.apply: drafter=dflash2, note="", итог args содержат один --spec 6, --draft-fallback none,
  --mtp-draft-vocab terminal/data/draft_vocab.bin, --draft-conf 0.35.
