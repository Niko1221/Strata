# Hakua / Strata 0.13.0

> **Hakua 0.13.0 jest opublikowana jako niepodpisane ręczne wydanie dla Windows x64, podobnie jak pakiet all-in-one All-Engines 0.13.0a.**

[English](README.md) · [日本語](README.ja.md) · [Deutsch](README.de.md) · [Español](README.es.md) · [Français](README.fr.md) · [Polski](README.pl.md) · [Português (Brasil)](README.pt-BR.md) · [简体中文](README.zh-CN.md)

![Hakua / はくあ · 0.12.6](docs/assets/strata_hakua_v0_12_6_banner.jpg)

Cześć, jestem Hakua (はくあ), twoja przewodniczka z kocimi uszami. Ta odmiana Strata powstaje głównie z myślą o Windows. Do lokalnego czatu lub pracy z asystentem programowania wybierz najpierw model, który zmieści się w pamięci komputera.

## Windows x64 · wyłącznie instalacja ręczna (bez podpisu)

**Hakua 0.13.0 jest opublikowana.** [Wydanie v0.13.0](https://github.com/zapabob/Strata/releases/tag/v0.13.0) zawiera instalator dla Windows x64 i plik `SHA256SUMS`; pakiety All-Engines z linii 0.12.7 są dostępne w [v0.12.7a](https://github.com/zapabob/Strata/releases/tag/v0.12.7a) i [v0.12.7b](https://github.com/zapabob/Strata/releases/tag/v0.12.7b), a pakiet All-in-One 0.13.0 w [v0.13.0a](https://github.com/zapabob/Strata/releases/tag/v0.13.0a).

**Pakiety all-in-one All-Engines są opublikowane.** v0.12.7a i v0.12.7b zawierają osiem plików wykonywalnych silników (`strata`, `strata-q36`, `strata-hy4`, `strata-ling32`, `strata-inkling`, `strata-dsv41`, `strata_q38`, `strata-ergo`) wraz ze środowiskiem uruchomieniowym CUDA 13.5; v0.13.0a to pakiet All-in-One 0.13.0 z komponentem silnika 0.1.84, instalatorem aplikacji i przenośnym ZIP-em.

Co zawiera ta seria wydań:

- Control 0.8.2 z hakua-memory 0.5.1, najnowszym wydaniem na PyPI (zakresy Memory45 i schemat Ebbinghausa, które odczytuje harness, nie zmieniły się od 0.4.0).
- Irodori TTS dla Windows v0.2.0, zbudowany ze źródeł w `208be31a` za pomocą clang 22.1.8 (worker odpowiada protokołem JSONL 4).
- Natywny planer certyfikowanego KV w `strata::plan`: plany całkowitoliczbowe są przyjmowane tylko wtedy, gdy `2 * joint bound` jest poniżej marginesu zaobserwowanego na przeliczonej tabeli (hipotezy dowodów Lean `KVReload`). Produkcyjna ścieżka Qwen4 nadal pobiera każdą wybraną stronę.
- Opcjonalne kierowanie do 16 ekspertów z `research/moe-routing`: `moe_topk_select` i `moe_topk_denom` w konfiguracji modelu wybierają więcej ekspertów i mogą dzielić przez pierwsze N. Domyślnie nadal wybieranych jest 8 ekspertów i dzielenie przez 8.
- Silnik CUDA 13.5 dla Windows zbudowany bez ggml. llama.cpp jest używany wyłącznie jako zewnętrzny oracle w testach i nigdy nie jest linkowany ani kopiowany do silnika.
- Obsługa CUDA od `sm_70` do `sm_121`. Weryfikacja różni się zależnie od generacji: `sm_70`, `sm_86`, `sm_120` i `sm_121` mają własne zmierzone domyślne tabele przełączeń, a inne generacje korzystają ze wspólnej ścieżki z dużo mniejszą liczbą pomiarów. Silnik dla Windows w tym wydaniu jest zbudowany dla `sm_86` i `sm_120`.
- Przegląd jąder PQ2 (`engine/tests/pq2_sweep.py`, 9 układów, po 8 powtórzeń, dokładny test Wilcoxona dla par zależnych z korekcją Holma). Na RTX 5060 Ti najlepszy układ, `2x8x1`, zajął 98,9 us wobec 214,7 us dla domyślnego `4x4x1`. Na RTX 3080 dostrojony układ zajął 91,0 us wobec 114,0 us (p = 0,0078). Cztery nieprawidłowe układy wykluczono.
- Volta (V100): CUDA 12 to oficjalny silnik. CUDA 13.5 działa tylko przez społecznościowe obejście `volta-forever`, które nie jest wspierane (jedno zgłoszenie użytkownika, nieodtworzone niezależnie).

0.13.0 to wydanie ręczne: aktualizacje pochodzą z jego strony wydania, a nie z automatycznego kanału aktualizacji. [Przewodnik instalacji Hakua](docs/HAKUA_INSTALL.md) nadal opisuje starsze wersje.

Przed instalacją:

1. Używaj wyłącznie instalatora lub przenośnego ZIP-a Hakua 0.13.0 dla Windows x64. W PowerShellu zastąp przykładową nazwę pliku w `Get-FileHash -Algorithm SHA256 -LiteralPath '.\installer.exe'`. Porównaj pełny skrót SHA-256 z wartością opublikowaną przez Hakua dla tego pliku. Zatrzymaj się, jeśli wartość brakuje lub różni się.
2. Zgodny skrót nie identyfikuje wydawcy. Instalator nie ma podpisu Authenticode. Jeśli Microsoft Defender SmartScreen wyświetli ostrzeżenie, zatrzymaj się i zweryfikuj źródło. Nie omijaj ostrzeżenia.
3. Dokończ aktywne żądania, zamknij Strata z zasobnika i zatrzymaj dołączone serwery. Przed ręczną aktualizacją wykonaj kopię zapasową ustawień i historii czatu poza folderem instalacji.

Wagi modeli pobierz osobno. Instalatory dla Windows, Linux i macOS z projektu źródłowego dotyczą Strata 0.2.32, nie Hakua.

## Aplikacja czy terminal?


[Hakua · Windows x64](docs/HAKUA_INSTALL.md) · [Projekt źródłowy · Strata 0.2.32](docs/INSTALL.md)

Jeśli masz zainstalowany Strata Terminal, przed pobraniem czegokolwiek podejrzyj plan. Sprawdź GPU, wolne miejsce na dysku i rozmiar kontekstu. Ostatnie polecenie wyświetla połączenia klientów; nie uruchamia serwera.

```sh
strata launch --plan --family qwen --model q2_0
strata connect
```

## Modele i pamięć

- [Projekt źródłowy](docs/MODELS.md): Qwen3.8-Flash-Next · Qwen3.6-35B-A3B
- [GGUF](docs/AI_REFERENCE.md): ISTA-DASLab → Unsloth → Gyro

Wybierz zgodny pakiet. Dla lokalnych plików GGUF sprawdź silnik, a nie tylko format pliku. Hakua rozdziela zgodę na odczyt notatek od zgody na zapis podsumowania w każdej turze. Na czas prywatnej próby pozostaw obie wyłączone.

[BasinKV](docs/BASINKV.md) · [Multi-GPU](docs/MULTI_GPU.md)

## Wcześniejsze wyniki

Ilustracja pochodzi z wersji 0.12.6. Ta wersja opisywała CUDA 13.5 i strumieniowy odczyt Engram Q8_0 dla DeepSeek. Wykres dla dwóch GPU poniżej dotyczy tylko Qwen4. Żaden z nich nie potwierdza wydajności ani zgodności sprzętowej tej serii wydań.

[Qwen4 · 2 GPU · **0.11.21**](docs/images/qwen4-v01121-2gpu-benchmark.jpg) · [Hakua](docs/HAKUA_RELEASE.md)

## Pomoc i kod źródłowy

Dla lokalnych klientów zgodnych z OpenAI lub Anthropic ogranicz serwer do 127.0.0.1. Modele mają osobne licencje.

[Terminal](docs/TERMINAL_LAUNCH.md) · [FAQ](docs/TROUBLESHOOTING.md) · [Strata](docs/SOURCE_INSTALL.md) · [MIT](LICENSE)
