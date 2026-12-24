# Hakua / Strata

**Wydanie:** [v0.13.7b](https://github.com/zapabob/Strata/releases/tag/v0.13.7bb) · baza upstream: [Niko1221/Strata v0.2.40](https://github.com/Niko1221/Strata/releases/tag/v0.2.40) (`715c2c3b1`) · [English](README.md) · [日本語](README.ja.md)

[English](README.md) · [日本語](README.ja.md) · [Deutsch](README.de.md) · [Español](README.es.md) · [Français](README.fr.md) · [Polski](README.pl.md) · [Português (Brasil)](README.pt-BR.md) · [简体中文](README.zh-CN.md)

![Strata Hakua v0.13.7 · DeepSeek-V4.1 · Muse-Glimmer 30B MoE-4 · CUDA 13.5 · Multi-GPU](docs/assets/strata_hakua_v0_13_2_banner.png)

Hakua to fork Strata dla Windows z lokalnymi modelami, rozmieszczeniem na wielu GPU i własnymi narzędziami. Niepodpisane kompilacje Windows są publikowane ręcznie na GitHub Releases. Wagi modeli nie są dołączane.

## Nowości w v0.13.7

- **Scalenie upstream v0.2.40:** lista katalogu, wybór modeli i ustawienia zaawansowane trybu zaawansowanego zostały połączone bez utraty funkcji Hakua.
- **DeepSeek-V4.1-Flash-1214:** oficjalne 5-fragmentowe kompilacje GSQ-RCO `IQ1_S` (domyślna), `IQ1_M` i `IQ2_XXS` z DSpark-3, Engram i Vision.
- **Zachowane funkcje Hakua:** Muse-Glimmer MoE-4/QSA/Engram, narzędzia podziału DSV4.1 i Qwen4, RustXNG 1.2.0, Hakua Memory, speech.cpp + Irodori, role GPU i polityka serwowania.

## Instalacja i weryfikacja

- [Przewodnik instalacji Windows](docs/HAKUA_INSTALL.md) · [Lista modeli](docs/MODELS.md) · [Informacje o wydaniu](_docs/RELEASE_NOTES_v0.13.7.md)
- **Niepodpisany instalator Windows:** [Strata-0.13.7-windows-x64-setup.exe](https://github.com/zapabob/Strata/releases/download/v0.13.7b/Strata-0.13.7-windows-x64-setup.exe) (NSIS 3.13, 130 567 120 bajtów, SHA-256 `85b0ee039375c0ab3bd72836ecb3eab60d960fe3cae8a7730774df9fcf58b100`) i [SHA256SUMS](https://github.com/zapabob/Strata/releases/download/v0.13.7b/SHA256SUMS).
- To wydanie jest **niepodpisane**. Przed uruchomieniem sprawdź pliki za pomocą `Get-FileHash -Algorithm SHA256` względem `SHA256SUMS` i nie omijaj ostrzeżeń SmartScreen.
- Przed ręcznym nadpisaniem wykonaj kopię ustawień i czatów; modele i czaty są przechowywane poza folderami programu.

## Dokumentacja

[Terminal](docs/TERMINAL_LAUNCH.md) · [Rozwiązywanie problemów](docs/TROUBLESHOOTING.md) · [Instalacja ze źródeł](docs/SOURCE_INSTALL.md) · [Historia wydań Hakua](docs/HAKUA_RELEASE.md) · [Licencja MIT](LICENSE)
