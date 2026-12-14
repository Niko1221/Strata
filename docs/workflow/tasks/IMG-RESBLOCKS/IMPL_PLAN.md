# IMPL_PLAN IMG-RESBLOCKS (H)

1. streamer: res_blocks из env; resident_bytes += rb*slot; block() отдаёт d_res для block<rb;
   issue/wait/done — no-op для них; при open первые rb блоков копируются в d_res.
2. Перебор rb=0/4/6/10/12: Viggle 768, Sakura 768; серия 6 кадров 512 rb0/rb12.
3. Приёмка: PNG бит-в-бит; >=5 % на серии; дефолт 0 (opt-in) из-за driver 7.5 ГБ.
