# Hakua / Strata

[English](README.md) · [日本語](README.ja.md) · [Windows x64 v0.14.1](https://github.com/zapabob/Strata/releases/tag/v0.14.1)

Hakua pozwala uruchamiać modele AI na własnym komputerze. W widoku **Models** wybierzesz model i kartę graficzną. W widoku **Monitor** sprawdzisz zużycie pamięci i historię żądań.

## Instalacja w systemie Windows

1. Ze strony wydania pobierz instalator lub przenośne archiwum ZIP oraz plik `SHA256SUMS`. Ta wersja testowa nie ma podpisu cyfrowego.
2. Otwórz PowerShell w folderze pobierania. Uruchom `Get-FileHash .\Strata-0.14.1-windows-x64-setup.exe -Algorithm SHA256` i porównaj całą sumę z wpisem w `SHA256SUMS`. W przypadku archiwum ZIP podaj jego nazwę.
3. Uruchom instalator lub rozpakuj ZIP do nowego folderu i otwórz `strata-desktop.exe`. Wagi modeli pobiera się osobno. Najpierw sprawdź [wymagania sprzętowe](docs/AI_REFERENCE.md).

## Pierwsze kroki

Wybierz **Chat → + → Take a photo**, aby zrobić zdjęcie i dołączyć je jako plik JPEG. Do pytań o zdjęcie wybierz model obsługujący obrazy. W widoku **Serving** połączysz inne aplikacje. Jeśli korzystasz z nich tylko na tym komputerze, zachowaj adres `127.0.0.1`.

Testy przeglądarkowe sprawdzają pięć widoków. Wydajność generowania wymaga osobnych pomiarów. Obsługa GLM-5.4 i DFlash2 jest eksperymentalna.

[Modele](docs/MODELS.md) · [Wiele GPU](docs/MULTI_GPU.md) · [Terminal](docs/TERMINAL_LAUNCH.md) · [Rozwiązywanie problemów](docs/TROUBLESHOOTING.md) · [Licencja](LICENSE)
