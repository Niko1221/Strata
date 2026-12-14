# IMPL_PLAN IMG-FRAMES (H)

1. strata-image: --frames N (1..64); при N>1 -o — каталог; цикл по seed+i вокруг steps/decode/png,
   open/encode один раз; отчёт получает "frames".
2. animate.py: motion=vary вызывает exe один раз с --frames N и собирает APNG/GIF из кадров.
3. Приёмка: frame_000/005 побитово равны одиночным прогонам seed 42/47; серия 6 кадров >=5 %.
