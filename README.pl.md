# Hakua / Strata 0.12.6

![Hakua / Strata v0.12.6 Showcase — Cat-Eared Hakua (はくあ)](docs/assets/strata_hakua_v0_12_6_banner.jpg)

> To tłumaczenie jest skrótem. Pełny opis zmian znajduje się w [angielskim README](README.md).

Fork Strata dla systemu Windows do lokalnego czatu, analizy plików i pracy agentów.

## Zmiany w wersji 0.12.6

- **Przenośna kompilacja wszystkich silników w CUDA 13.5.37 + C++20 + AVX-512 + hardening pamięci**: 8 architektur GPU (`sm_75..sm_120` + PTX `compute_120`), `/GS /guard:cf /CETCOMPAT` i dynamiczny dispatch `AVX-512 ⇔ AVX2 ⇔ Scalar`.
- **Natywny Engram `Q8_0` (`fmt=4`) oraz weryfikacja na żywo na 2 GPU dla `DeepSeek-V4.1-Flash-1214` (332,28 GiB)**: zero NaN, zero OOM i tylko `20,38 ms/tok` oczekiwania Engram z SATA (RTX 5060 Ti 16GB + RTX 3080 10GB).
- **Samodzielny SDK mostka sprzętowego ([`zapabob/hakua-hw-bridge`](https://github.com/zapabob/hakua-hw-bridge))**: `AVX-512 ⇔ AVX2` + `PCIe 3.0 ⇔ Pseudo-PCIe 4.0` (do `3,34×`) i pierścień N-GPU.
- **Implementacje z prac Qwen4, Lean 4.37.0 (15/15 twierdzeń), pakiet 1M NIAH / Pagoda / Pelican oraz oficjalny pakiet All-in-One (`SHA256SUMS`)**.

## Instalacja i aktualizacja

Zakończ aktywne zapytania, zamknij Strata z zasobnika systemowego i zweryfikuj sumy `SHA256SUMS`.

[Release files](https://github.com/zapabob/Strata/releases/tag/v0.12.6) - [English](README.md) - [日本語](README.ja.md) - [Przewodnik instalacji](docs/HAKUA_INSTALL.md)
