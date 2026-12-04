<p align="center">
  <img src="docs/media/hakua-v0101-release-cute.jpg" alt="Hakua / Strata v0.10.4" width="900">
</p>

# Hakua / Strata 0.10.4

[English](README.md) · [日本語](README.ja.md) · [简体中文](README.zh-CN.md) · [Deutsch](README.de.md) · [Français](README.fr.md) · [Español](README.es.md) · [Português](README.pt-BR.md) · **Polski**

**Nowości w 0.10.4:**
- **Zweryfikowana instalacja nadpisująca (re-cut 0.10.4):** instalator i archiwum offline zostały odbudowane z tych samych zweryfikowanych źródeł co 0.10.3 (bez zmian w kodzie produktu); lokalna instalacja nadpisująca `0.10.2 → 0.10.4` zakończyła się sukcesem (komponent `0.10.4-windows-x86_64-cuda-cuda13` zweryfikowany SHA-256, test samosprawdzający zaliczony, profile zachowane). Przed aktualizacją zamknij Strata z zasobnika systemowego.
- **Natywne trasowanie gęstych modeli `PTQ1_0`:** host kieruje gęste modele `PTQ1_0` (np. `Offrail-27B-12G.gguf`) natywną ścieżką Q38 zamiast PrismML; Control akceptuje `PTQ1_0` w gęstych CODECS.
- **Archiwum silnika CUDA 13.5 (`0.10.4`):** zawiera wkompilowane flagi `--loop-adapter`, `--loop-passes` i `--loop-cd-omega`, zweryfikowane w izolowanym środowisku `PATH=C:\Windows\System32`.
- **Silnik Q38 Dense (`qwen35`):** wieloarchitekturowa obsługa **RTX 3080 (`SM 8.6`)** + **RTX 5060 Ti (`SM 12.0`)**, natywna obsługa PrismML **`PTQ1_0`** (`type=143`, np. `Offrail-27B-12G.gguf`) oraz opcjonalna ścieżka `STRATA_Q38_RH_OPT=1` (`__dp4a` / `BlockQ8_1`, połączony `Add+RMSNorm+Q8_1`, FA4 `exp2f` GQA i heurystyka ewolucyjna inspirowana RH dostrojona empirycznie na RTX 5060 Ti + RTX 3080 — to heurystyka empiryczna, nie gwarancja z teorii liczb; bez flagi ścieżka domyślna pozostaje identyczna co do bajtu).
- **Integralność pamięci masowej Inkling MoE i konfiguracja:** `InkColdStore` odrzuca ucięte odczyty i propaguje błędy we/wy przez `ink_hybrid.cuh`; host przekazuje `STRATA_INK_SCRATCH_DIRS` z zachowaniem `user_args`.
- **Zmierzone vs oczekujące:** niezależne mikrobenchmarki jąder CUDA 13.5 (nie pełna generacja E2E modelu, `_docs/q38_rh_evolve_receipt.json`, `ctx=2048`) zweryfikowane — **RTX 3080 (`SM 8.6`)**: `PQ2_0` `__dp4a` **1.29×**, `PTQ1_0` **1.04×**, `GQA` Split-K **22.75×**, proxy warstwy **4.00×**; **RTX 5060 Ti (`SM 12.0`)**: `Add+RMS+Q8_1` **2.08×**, `PTQ1_0` **1.03×**, `GQA` Split-K+`exp2f` **17.28×**, proxy warstwy **3.25×**. Przekazywanie hosta (`2/2`) i integralność `InkColdStore` (`0` błędów) zweryfikowane; pełna generacja E2E na `Offrail-27B-12G.gguf` oraz końcowe sumy SHA-256 wydania 0.10.4 są dodane w [rejestrze wydań](docs/HAKUA_RELEASE.md).

Wydanie zachowuje dokumenty `SOUL.md` i `MEMORY.md`, wybiórczy odczyt pamięci agenta w czacie Hakua, Strata 0.2.24, Control `0.7.2` oraz CUDA `0.9.0`. Hakua / Strata to przeznaczona dla systemu Windows gałąź [Niko1221/Strata](https://github.com/Niko1221/Strata).

## Szacunek i podziękowania dla RustXNG

Składamy najwyższy szacunek i podziękowania projektowi **[RustXNG](https://github.com/RustXNG/RustXNG)** autorstwa **sahenjp** (oraz jego lustrzanemu repozytorium na GitLabie **[sahenjp/rustxng-mirror](https://gitlab.com/sahenjp/rustxng-mirror)**, AGPL-3.0-or-later). Hakua 0.10.4 zawiera **RustXNG v0.40.1** (zweryfikowany SHA-256, wraz z pełnym kodem źródłowym AGPL) do lokalnego wyszukiwania w sieci bez zewnętrznych kluczy API.

## Pierwsze uruchomienie (v0.10.4)

[Windows x64](https://github.com/zapabob/Strata/releases/download/v0.10.4/Strata-0.10.4-windows-x64-setup.exe) · [SHA-256](https://github.com/zapabob/Strata/releases/tag/v0.10.4) · [Windows](docs/HAKUA_INSTALL.md)

## Procedury i licencje

Włącz umiejętności `SKILL.md` w **Ustawieniach → Narzędziach** ([Przewodnik](docs/WORKFLOW_SKILLS.md)). Zobacz [rejestr wydań](docs/HAKUA_RELEASE.md). Hakua korzysta z [licencji MIT](LICENSE), a RustXNG z AGPL-3.0-or-later.
