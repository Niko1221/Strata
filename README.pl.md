# Hakua / Strata

> Wersja testowa `Strata-0.13.4-windows-x64-setup.exe` dla systemu Windows nie została jeszcze opublikowana.

> **Hakua 0.13.0 jest opublikowana jako niepodpisane ręczne wydanie dla Windows x64, podobnie jak pakiet all-in-one All-Engines 0.13.0a.**

[English](README.md) · [日本語](README.ja.md) · [Deutsch](README.de.md) · [Español](README.es.md) · [Français](README.fr.md) · [Polski](README.pl.md) · [Português (Brasil)](README.pt-BR.md) · [简体中文](README.zh-CN.md)

![Strata Hakua / はくあ v0.13.4 · Muse-Glimmer 30B MoE-4 · CUDA 13.5 · Multi-GPU](docs/assets/strata_hakua_v0_13_2_banner.png)

Cześć, jestem Hakua (はくあ), twoja przewodniczka z kocimi uszami. Ta odmiana Strata powstaje głównie z myślą o Windows. Do lokalnego czatu lub pracy z asystentem programowania wybierz najpierw model, który zmieści się w pamięci komputera.


## Poznaj Nekomimi Hakua (猫耳はくあ) · Wydanie v0.13.4

![Nekomimi Hakua](docs/media/hakua-v0133-nekomimi-release.jpg)

**Nekomimi Hakua (猫耳はくあ)** to maskotka z kocimi uszami i lokalny asystent AI forka Hakua / Strata, stworzony do maksymalnego wykorzystania lokalnych konfiguracji multi-GPU w czystych jądrach CUDA.

### Nowości w v0.13.4 (3-drożny merge Strata v0.2.38 + Optymalizacje)
- **Przywrócone menu akcji folderów w lewym pasku bocznym i normalizacja ścieżek Windows**: Przywrócono zawsze widoczne menu (`…`) dla folderów obszarów roboczych (CRUD plików, kosz, czyszczenie czatów).
- **Wybór długości kontekstu (CTX) dla Muse (`4K–256K`)**: Pełny wybór długości kontekstu (`4K–256K`) w panelu Muse MoE / DeepSeek V4.1, Host oraz Terminal (`--ctx` / `--max-context`).
- **3-drożny merge Strata v0.2.38 (silnik 0.1.90)**: Integruje `strata-glimmer`, utwardzenie DP4A/softmax/SWA, GPU Vision bez cuBLAS oraz `strata update` przy zachowaniu 100% funkcji Hakua.
- **Muse-Glimmer Top-2 Zero-Sync CUDA Graph & DB-TC32**: **301,4 tok/s Prefill (2,21×)** oraz **93,9 tok/s Decode (2,04×)**.
- **DSV4.1 DSE1 N-gram × mHC-Q8 pojedynczy GGUF (`--engram-corr / --dsv41-shard3 / --qsa-index (official strata-glimmer + QSA Indexer)`)** i **ścisła pamięć podręczna O(1) 4-way** podłączone do silnika, CLI i GUI.

## Windows x64 · wyłącznie instalacja ręczna (bez podpisu)

**Hakua 0.13.0 jest opublikowana.** [Wydanie v0.13.0](https://github.com/zapabob/Strata/releases/tag/v0.13.0) zawiera instalator dla Windows x64 i plik `SHA256SUMS`; pakiety All-Engines z linii 0.12.7 są dostępne w [v0.12.7a](https://github.com/zapabob/Strata/releases/tag/v0.12.7a) i [v0.12.7b](https://github.com/zapabob/Strata/releases/tag/v0.12.7b), a pakiet All-in-One 0.13.0 w [v0.13.0a](https://github.com/zapabob/Strata/releases/tag/v0.13.0a).

**Pakiety all-in-one All-Engines są opublikowane.** v0.12.7a i v0.12.7b zawierają pliki wykonywalne silników wraz ze środowiskiem uruchomieniowym CUDA 13.5; v0.13.0a to pakiet All-in-One 0.13.0 z komponentem silnika 0.1.84, instalatorem aplikacji i przenośnym ZIP-em.

Co dodaje to wydanie:

- **Jeden silnik dla wszystkich rodzin.** `strata.exe --families` wypisuje `qwen4exp qwen35moe nemochonk muse-glimmer`. NemoChonk i Muse-Glimmer są kierowane wewnątrz tego jednego silnika; osobny plik wykonywalny `strata-nemochonk` zniknął.
- **Muse-Glimmer 1.5 30B.** Nowa rodzina: 52 bloki, 6656 ukrytych, 32 głowy zapytań i 2 głowy KV przy rozmiarze głowy 128, RoPE 500000, trzy warstwy z przesuwnym oknem (okno 2048) na jedną warstwę pełnej uwagi oraz logity z miękkim ograniczeniem. Na małym modelu testowym forward CUDA (C++20, CUDA 13.5) zgadza się z referencją CPU: najgorsza względna różnica logitów 2.74e-09 na RTX 5060 Ti (sm_120) i 2.79e-09 na RTX 3080 (sm_86). Skwantyzowane macierze pozostają w swoich blokach GGUF przez `iq_mmvq`: 0.00303 najgorszej różnicy względnej na zestawie Q8_0/Q5_K, na obu kartach. Prawdziwy model Q4_K o rozmiarze 15.69 GB uruchomił się na obu kartach.
- **Duże modele na mniejszych kartach.** Muse-Glimmer i NemoChonk rozkładają wagi między VRAM, przypięty RAM, RAM i plik przelewowy NVMe. `--print-placement` pokazuje tabelę decyzji: macierze, bajty, koszt na GiB i modelowane milisekundy na token dla każdego poziomu. Planer NemoChonk wycenia też pasmo CPU. Ceny pochodzą ze zmierzonych kosztów poziomów: 25 GB/s przez PCIe, 6 GB/s dla sekwencyjnego odczytu NVMe oraz pasmo ekspertów CPU, które zmierzono jako oczekiwanie 19.1 s na token, gdy trwały kopie.
- **Planer pierwszego wczytania.** Wspólny planer plecakowy wybiera rozmieszczenie raz i zapisuje je w `knapsack_profile.bin` obok modelu. Kolejne wczytania je odczytują; `STRATA_KNAPSACK_REFRESH=1` przelicza je ponownie.
- **Wagi MXFP4.** Jądra CUDA kwantyzacji odczytują typ 39 ggml (MXFP4), ze ścieżką programową dla kart RTX 30. Test parzystości wykazał 0 błędnych wartości na RTX 5060 Ti i RTX 3080, a dekwantyzacja jest bitowo dokładna dla wszystkich 256 bajtów wykładnika E8M0.
- **Narzędzia do plików modeli.** Strumieniowe dzielniki GGUF dzielą pliki DSV41 na części trunk, Engram i MTP (z możliwością wznowienia), a pliki NemoChonk na części dense, experts, shared, MTP i DFlash2; `--delete-consumed` usuwa fragment, gdy wszystkie jego bajty są zapisane. Dokładny ekspertyzator dense-do-MoE zamienia bloki feed-forward gęstego GGUF na stosy ekspertów do rozmieszczenia.
- **Szukanie modeli.** `strata models remote` i okno „Browse HF Hub” na ekranie Models listują repozytoria GGUF w Hugging Face, które silnik potrafi uruchomić. Nic nie jest pobierane; lista jest buforowana.

Także w tej linii:

- Control 0.8.2 z hakua-memory 0.5.1, najnowszym wydaniem na PyPI (zakresy Memory45 i schemat Ebbinghausa, które odczytuje harness, nie zmieniły się od 0.4.0).
- Irodori TTS dla Windows v0.2.0, zbudowany ze źródeł w `208be31a` za pomocą clang 22.1.8 (worker odpowiada protokołem JSONL 4).
- Planer certyfikowanego KV w `strata::plan`: plan jest przyjmowany tylko wtedy, gdy `2 * joint bound` jest poniżej marginesu zaobserwowanego na przeliczonej tabeli (hipotezy dowodów Lean `KVReload`). Produkcyjna ścieżka Qwen4 nadal pobiera każdą wybraną stronę.
- Opcjonalne kierowanie do 16 ekspertów z `research/moe-routing`: `moe_topk_select` i `moe_topk_denom` w konfiguracji modelu wybierają więcej ekspertów i mogą dzielić przez pierwsze N. Domyślnie nadal wybieranych jest 8 ekspertów i dzielenie przez 8.
- Silnik CUDA 13.5 dla Windows zbudowany bez ggml. llama.cpp jest używany wyłącznie jako zewnętrzny oracle w testach i nigdy nie jest linkowany ani kopiowany do silnika. Obsługuje od `sm_70` do `sm_121`: `sm_70`, `sm_86`, `sm_120` i `sm_121` mają własne zmierzone domyślne tabele przełączeń, a ten silnik dla Windows jest zbudowany dla `sm_86` i `sm_120`. W przeglądzie PQ2 (9 układów, po 8 powtórzeń, dokładny test Wilcoxona dla par zależnych z korekcją Holma) najlepszy układ `2x8x1` zajął 98,9 us na RTX 5060 Ti wobec 214,7 us dla domyślnego `4x4x1`, a na RTX 3080 91,0 us wobec 114,0 us (p = 0,0078); cztery nieprawidłowe układy wykluczono.
- Volta (V100): CUDA 12 to oficjalny silnik. CUDA 13.5 działa tylko przez społecznościowe obejście `volta-forever`, które nie jest wspierane (jedno zgłoszenie użytkownika, nieodtworzone niezależnie).

0.13.0 to wydanie ręczne: aktualizacje pochodzą z jego strony wydania, a nie z automatycznego kanału aktualizacji. [Przewodnik instalacji Hakua](docs/HAKUA_INSTALL.md) nadal opisuje starsze wersje.

Przed instalacją:

1. Używaj wyłącznie instalatora lub przenośnego ZIP-a Hakua 0.13.0 dla Windows x64. W PowerShellu zastąp przykładową nazwę pliku w `Get-FileHash -Algorithm SHA256 -LiteralPath '.\installer.exe'`. Porównaj pełny skrót SHA-256 z wartością opublikowaną przez Hakua dla tego pliku. Zatrzymaj się, jeśli wartość brakuje lub różni się.
2. Zgodny skrót nie identyfikuje wydawcy. Instalator nie ma podpisu Authenticode. Jeśli Microsoft Defender SmartScreen wyświetli ostrzeżenie, zatrzymaj się i zweryfikuj źródło. Nie omijaj ostrzeżenia.
3. Dokończ aktywne żądania, zamknij Strata z zasobnika i zatrzymaj dołączone serwery. Przed ręczną aktualizacją wykonaj kopię zapasową ustawień i historii czatu poza folderem instalacji.

Wagi modeli pobierz osobno. Instalatory dla Windows, Linux i macOS z projektu źródłowego dotyczą Strata 0.2.34, nie Hakua.

## Aplikacja czy terminal?

[Hakua · Windows x64](docs/HAKUA_INSTALL.md) · [Projekt źródłowy · Strata 0.2.34](docs/INSTALL.md)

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

Ilustracja pochodzi z 0.12.6. Ta wersja opisywała CUDA 13.5 i strumieniowanie Engram Q8_0 dla DeepSeek. Wykres dwóch GPU poniżej dotyczy tylko Qwen4. Żadne z nich nie ustala szybkości ani obsługi sprzętu dla tej linii wydań.

[Qwen4 · 2 GPU · **0.11.21**](docs/images/qwen4-v01121-2gpu-benchmark.jpg) · [Hakua](docs/HAKUA_RELEASE.md)

## Pomoc i kod źródłowy

Dla lokalnych klientów OpenAI lub Anthropic pozostaw serwer na 127.0.0.1. Licencje modeli są osobne.

[Terminal](docs/TERMINAL_LAUNCH.md) · [FAQ](docs/TROUBLESHOOTING.md) · [Strata](docs/SOURCE_INSTALL.md) · [MIT](LICENSE)
