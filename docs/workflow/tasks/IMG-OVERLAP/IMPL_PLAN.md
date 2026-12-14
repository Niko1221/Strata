# IMPL_PLAN IMG-OVERLAP (H)

1. open_dit_vae получает строку ошибки; при !resident и miss — std::thread до encode, join после.
2. Замер: 512² viggle4 seed 42 без cond-cache, 3 прогона; PNG бит-в-бит.
