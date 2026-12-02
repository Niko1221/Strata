# Hakua / Strata

[English](README.md) · [日本語](README.ja.md) · [简体中文](README.zh-CN.md) · [Deutsch](README.de.md) · [Français](README.fr.md) · [Español](README.es.md) · [Português](README.pt-BR.md) · [Polski](README.pl.md)

![Hakua / Strata v0.8.15](_docs/2026-12-02_hakua-v0815-release-cute.jpg)

Hakua / Strata to przeznaczona dla systemu Windows gałąź [Niko1221/Strata](https://github.com/Niko1221/Strata) do uruchamiania lokalnych modeli w czacie, programowaniu i zadaniach agentowych, z rozmieszczaniem ekspertów MoE między VRAM, RAM i SSD.

## Szacunek i podziękowania dla RustXNG

Składamy najwyższy szacunek i podziękowania projektowi **[RustXNG](https://github.com/RustXNG/RustXNG)** autorstwa **sahenjp** (oraz jego lustrzanemu repozytorium na GitLabie **[sahenjp/rustxng-mirror](https://gitlab.com/sahenjp/rustxng-mirror)**, AGPL-3.0-or-later). Dzięki 40 wyszukiwarkom, bezpiecznikom (circuit breakers) dla każdego silnika, wspólnemu rankingowi oraz lokalnym API Content/MCP, RustXNG umożliwia lokalnym agentom AI szybkie i prywatne wyszukiwanie w sieci bez zewnętrznych kluczy API. Hakua 0.8.15 zawiera **RustXNG v0.40.1** (zbudowany z GitLaba, zweryfikowany SHA-256, wraz z pełnym kodem źródłowym AGPL).

## Pierwsze uruchomienie (v0.8.15)

Pobierz [instalator Windows x64](https://github.com/zapabob/Strata/releases/download/v0.8.15/Strata-0.8.15-windows-x64-setup.exe) lub [pakiet offline](https://github.com/zapabob/Strata/releases/tag/v0.8.15). Wersja 0.8.15 dodaje cztery **sergiogmn Cyber GGUF** obok czterech **Abiray Unbound v3.1 GSQ-RCO GGUF**, udostępnia w **Ustawieniach → Serving** **strażnika entropii pętli (`STRATA_INK_LOOP_GUARD`)** oraz **rzutową ortogonalizację o zerowym iloczynie skalarnym (`STRATA_INK_OUTPUT_ORTHO`)** (`0,0%` narzutu prefill, `1,3 µs/token`, `0,0 KL` dla zwykłych tokenów), a także wielowyspowy optymalizator Pareto inspirowany SakanaAI ShinkaEvolve. [Instrukcja Windows](docs/HAKUA_INSTALL.md) · [Modele](docs/MODELS.md)

## Procedury i licencje

Włącz umiejętności `SKILL.md` w **Ustawieniach → Narzędziach** ([Przewodnik](docs/WORKFLOW_SKILLS.md)). Zobacz [rejestr wydań](docs/HAKUA_RELEASE.md). Hakua korzysta z [licencji MIT](LICENSE), a RustXNG z AGPL-3.0-or-later.
