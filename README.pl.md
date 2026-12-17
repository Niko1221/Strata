# Hakua / Strata 0.12.7

> **Wersja do integracji, jeszcze nieopublikowana. Nie ma tu plików do pobrania ani wyników pomiarów dla 0.12.7.**

[English](README.md) · [日本語](README.ja.md) · [Deutsch](README.de.md) · [Español](README.es.md) · [Français](README.fr.md) · [Polski](README.pl.md) · [Português (Brasil)](README.pt-BR.md) · [简体中文](README.zh-CN.md)

![Hakua / はくあ · 0.12.6](docs/assets/strata_hakua_v0_12_6_banner.jpg)

Cześć, jestem Hakua (はくあ), twoja przewodniczka z kocimi uszami. Ta odmiana Strata powstaje głównie z myślą o Windows. Do lokalnego czatu lub pracy z asystentem programowania wybierz najpierw model, który zmieści się w pamięci komputera.

## Aplikacja czy terminal?

W Windows x64 skorzystaj z instrukcji dla swojej wersji Hakua. Przed aktualizacją zamknij aplikację w obszarze powiadomień i sprawdź sumę SHA-256 instalatora. Wagi pobierz osobno. Instalatory dla Windows, Linux i macOS z oryginalnej instrukcji dotyczą Strata 0.2.32, nie Hakua.

[Hakua · Windows x64](docs/HAKUA_INSTALL.md) · [Projekt źródłowy · Strata 0.2.32](docs/INSTALL.md)

Jeśli masz Strata Terminal, przed pobraniem sprawdź plan: GPU, wolne miejsce na dysku i długość kontekstu. Ostatnie polecenie wyświetla dostępne połączenia bez uruchamiania serwera.

```sh
strata launch --plan --family qwen --model q2_0
strata connect
```

## Modele i pamięć

- [Projekt źródłowy](docs/MODELS.md): Qwen3.8-Flash-Next · Qwen3.6-35B-A3B
- [GGUF](docs/AI_REFERENCE.md): ISTA-DASLab → Unsloth → Gyro

Wybierz zgodny pakiet. Dla lokalnych plików GGUF sprawdź też silnik. W każdej turze osobno zezwalasz na odczyt notatek i zapis podsumowania. Na czas prywatnej próby wyłącz obie opcje.

[BasinKV](docs/BASINKV.md) · [Multi-GPU](docs/MULTI_GPU.md)

## Wcześniejsze wyniki

Ilustracja pochodzi z wersji 0.12.6, w której opisano CUDA 13.5 i strumieniowy odczyt Engram Q8_0 dla DeepSeek. Wykres dla dwóch GPU dotyczy tylko Qwen4. Nie potwierdza to wydajności ani zgodności sprzętowej tej wersji próbnej.

[Qwen4 · 2 GPU · **0.11.21**](docs/images/qwen4-v01121-2gpu-benchmark.jpg) · [Hakua](docs/HAKUA_RELEASE.md)

## Pomoc i kod źródłowy

Dla lokalnych klientów zgodnych z OpenAI lub Anthropic ogranicz serwer do 127.0.0.1. Modele mają osobne licencje.

[Terminal](docs/TERMINAL_LAUNCH.md) · [FAQ](docs/TROUBLESHOOTING.md) · [Strata](docs/SOURCE_INSTALL.md) · [MIT](LICENSE)
