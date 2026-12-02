<p align="center">
  <img src="docs/media/hakua-v0101-release-cute.jpg" alt="Hakua / Strata v0.10.1" width="900">
</p>

# Hakua / Strata 0.10.1

[English](README.md) · [日本語](README.ja.md) · [简体中文](README.zh-CN.md) · [Deutsch](README.de.md) · [Français](README.fr.md) · [Español](README.es.md) · [Português](README.pt-BR.md) · **Polski**

**Nowości w 0.10.1:** Zarządzaj prywatnymi dokumentami `SOUL.md` i `MEMORY.md` w **Ustawienia → Kontekst i pamięć → Dokumenty pamięci** (przeciągnij i upuść, podgląd szkicu, do 64 KiB UTF-8 każdy, do 4 000 znaków dla lokalnych czatów i agentów) oraz włączaj dla wybranej tury odczyt notatek z pamięci agenta wybranego obszaru roboczego w czacie Hakua.

Wydanie kontynuuje zmiany ze Strata 0.2.24 (wyszukiwanie w obszarze roboczym, lokalna pamięć SQLite, przeglądarka wizualna, zachowywanie zarchiwizowanych rozmów) oraz silnik CUDA 0.9.0 (Hy4-Flash GGUF i pamięć KV Inkling).

Hakua / Strata to przeznaczona dla systemu Windows gałąź [Niko1221/Strata](https://github.com/Niko1221/Strata) do uruchamiania lokalnych modeli w czacie, programowaniu i zadaniach agentowych, z rozmieszczaniem ekspertów MoE między VRAM, RAM i SSD.

## Szacunek i podziękowania dla RustXNG

Składamy najwyższy szacunek i podziękowania projektowi **[RustXNG](https://github.com/RustXNG/RustXNG)** autorstwa **sahenjp** (oraz jego lustrzanemu repozytorium na GitLabie **[sahenjp/rustxng-mirror](https://gitlab.com/sahenjp/rustxng-mirror)**, AGPL-3.0-or-later). Dzięki 40 wyszukiwarkom, bezpiecznikom (circuit breakers) dla każdego silnika, wspólnemu rankingowi oraz lokalnym API Content/MCP, RustXNG umożliwia lokalnym agentom AI szybkie i prywatne wyszukiwanie w sieci bez zewnętrznych kluczy API. Hakua 0.10.1 zawiera **RustXNG v0.40.1** (zbudowany z GitLaba, zweryfikowany SHA-256, wraz z pełnym kodem źródłowym AGPL).

## Pierwsze uruchomienie (v0.10.1)

[Windows x64](https://github.com/zapabob/Strata/releases/download/v0.10.1/Strata-0.10.1-windows-x64-setup.exe) · [SHA-256](https://github.com/zapabob/Strata/releases/tag/v0.10.1) · [Windows](docs/HAKUA_INSTALL.md)

## Procedury i licencje

Włącz umiejętności `SKILL.md` w **Ustawieniach → Narzędziach** ([Przewodnik](docs/WORKFLOW_SKILLS.md)). Zobacz [rejestr wydań](docs/HAKUA_RELEASE.md). Hakua korzysta z [licencji MIT](LICENSE), a RustXNG z AGPL-3.0-or-later.
