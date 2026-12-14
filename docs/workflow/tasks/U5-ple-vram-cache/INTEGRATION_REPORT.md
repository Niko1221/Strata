# INTEGRATION_REPORT U5-ple-vram-cache

- fast_32k_dynamics: нет эффекта (pp −0,4…−1,0 % при 64 МиБ кэше).
- full_160k_dynamics: no_change (1578,1 → 1572,4).
- full_200k_dynamics: no_change (1561,7 → 1558,2).
- verdict: ARCHIVED

Что дальше: узкое место PLE на chunk 8192 уже закрыто host row cache + io_thread; вернуться, если появится
сценарий с холодными строками (первый проход без кэша).
