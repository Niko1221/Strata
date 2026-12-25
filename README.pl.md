# Hakua / Strata

[English](README.md) · [日本語](README.ja.md) · [Deutsch](README.de.md) · [Español](README.es.md) · [Français](README.fr.md) · [Polski](README.pl.md) · [Português (Brasil)](README.pt-BR.md) · [简体中文](README.zh-CN.md)

Uruchom model AI na swoim PC, zadawaj pytania w **Chat** i obserwuj użycie pamięci oraz szybkość generowania w **Monitor**. Inne aplikacje mogą łączyć się przez lokalne API zgodne z OpenAI lub Anthropic.

[Pobieranie](https://github.com/zapabob/Strata/releases) · [Informacje o wersji zapoznawczej v0.14.1](_docs/RELEASE_NOTES_v0.14.1.md) · [Rozwiązywanie problemów](docs/TROUBLESHOOTING.md)

## Wybór pakietu dla Windows x64

Wersja zapoznawcza aplikacji desktopowej v0.14.1 nie jest podpisana. Przed aktualizacją wykonaj kopię rozmów i ustawień. Najpierw sprawdź [wymagania sprzętowe](docs/AI_REFERENCE.md) i [rozmiary modeli](docs/MODELS.md). Pakiet All-in-One ZIP zawiera silniki CUDA 13.5 Flash Next i Q4 Lite dla kart NVIDIA. Sterownik GPU zainstaluj osobno. Wszystkie pakiety wymagają oddzielnego pobrania modelu.

| Pakiet | Uruchomienie |
| --- | --- |
| `Strata-All-in-One-v0.14.1-windows-x64-cuda135.zip` | Rozpakuj wszystko do krótkiej ścieżki lokalnej, zamknij Strata i uruchom `Start-Strata.cmd`. |
| `Strata-0.14.1-windows-x64-setup.exe` | Uruchom instalator dla swojego konta Windows, a następnie otwórz Strata. |
| `Strata-0.14.1-windows-x64-portable.zip` | Rozpakuj do nowego folderu i otwórz `Strata\strata-desktop.exe`. |

Przed otwarciem pakietu pobierz `SHA256SUMS` z tego samego wydania. W folderze pobranych plików uruchom w PowerShell odpowiednie polecenie i porównaj całą wartość **Hash** z wpisem dla tej nazwy pliku.

```powershell
Get-FileHash .\Strata-All-in-One-v0.14.1-windows-x64-cuda135.zip -Algorithm SHA256
Get-FileHash .\Strata-0.14.1-windows-x64-setup.exe -Algorithm SHA256
Get-FileHash .\Strata-0.14.1-windows-x64-portable.zip -Algorithm SHA256
```

## Ubuntu 24.04 x86_64

Pakiety dla Ubuntu nie są częścią wydania v0.14.1; zbuduj je na Ubuntu 24.04 za pomocą `tools/release/build_ubuntu.py`. Archiwum All-in-One dla Ubuntu zawiera interfejs przeglądarkowy, Node, Control oraz oba silniki CUDA 13.5. Zainstaluj zgodny sterownik NVIDIA i pobierz archiwum oraz `SHA256SUMS` z tego samego wydania. Uruchom te polecenia w folderze pobranych plików.

```sh
archive=Strata-All-in-One-v0.14.1-ubuntu-x86_64-cuda135.tar.gz
grep -F "  $archive" SHA256SUMS | sha256sum --check --strict - &&
mkdir strata-0.14.1 &&
tar -xzf "$archive" -C strata-0.14.1 &&
./strata-0.14.1/start-strata.sh
```

Otwórz `http://127.0.0.1:8791` na tym PC. Podczas korzystania ze Strata pozostaw otwarty terminal. Naciśnij w nim Ctrl+C, aby zatrzymać serwer. Model pobierz osobno.

## Rozpocznij rozmowę

1. W samodzielnym instalatorze lub przenośnym ZIP otwórz **Settings → Update engine**, aby pobrać silnik dla swojej karty GPU. W każdej wersji wybierz zgodny model w **Models**. W **Settings** zmienisz ustawienia modelu lub [rozłożysz pracę na kilka kart GPU](docs/MULTI_GPU.md).
2. W **Chat** wyślij krótkie pytanie. W przypadku pytań o obrazy wybierz model obsługujący obraz i otwórz **+ → Take a photo**. Poczekaj na podgląd, zanim naciśniesz **Capture**. Jeśli kamera nie działa, spróbuj **Flip camera**. Zdjęcie zostanie dołączone jako JPEG.
3. Sprawdź w **Monitor** użycie pamięci i historię zapytań. Aby połączyć inną aplikację, otwórz **Serving** i skopiuj adres punktu końcowego. Pozostaw `127.0.0.1`, jeśli dostęp ma być możliwy tylko z tego PC.

## Uruchom testy regresji interfejsu

Użyj Node 24.22.3 oraz Edge lub Chromium. W folderze `app/host` uruchom w PowerShell poniższe polecenia.

```powershell
npm ci
npm run typecheck
npm run build
node tests/browser/camera-capture.mjs
node tests/browser/hakua-nav-regression.mjs
npm run serve
```

Pozostaw host uruchomiony. W drugim terminalu w folderze `app/host` uruchom `node scripts/pw-real-e2e.mjs`. Ustaw `STRATA_URL`, jeśli host używa adresu innego niż `http://127.0.0.1:8791`.

Playwright sprawdza Chat, Models, Settings, Monitor i Serving, a także czat Hakua i przechwytywanie z kamery z symulowanym strumieniem wideo. Prawdziwe wnioskowanie na GPU wymaga osobnej weryfikacji. Zobacz [eksperymentalne testy CUDA dla GLM-5.4](engine/tests/glm54/README.md). Samo sprawdzenie pakietu DFlash2 nie potwierdza dekodowania spekulatywnego.

[Terminal](docs/TERMINAL_LAUNCH.md) · [Instalacja ze źródeł](docs/SOURCE_INSTALL.md) · [Pierwotny Strata](https://github.com/Niko1221/Strata) · [Licencja MIT](LICENSE)

Licencje modeli obowiązują oddzielnie.
