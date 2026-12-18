# Hakua / Strata 0.13.0

> **Hakua 0.13.0 ist als unsignierte manuelle Windows-x64-Veröffentlichung erschienen. Das All-Engines-All-in-One-ZIP der 0.13.0 ist in Vorbereitung.**

[English](README.md) · [日本語](README.ja.md) · [Deutsch](README.de.md) · [Español](README.es.md) · [Français](README.fr.md) · [Polski](README.pl.md) · [Português (Brasil)](README.pt-BR.md) · [简体中文](README.zh-CN.md)

![Hakua / はくあ · 0.12.6](docs/assets/strata_hakua_v0_12_6_banner.jpg)

Hallo, ich bin Hakua (はくあ), deine Begleiterin mit Katzenohren. Dieser Strata-Fork richtet sich vor allem an Windows-Nutzer. Für lokale Chats und Programmierhilfe brauchst du zuerst ein Modell, das in deinen Speicher passt.

## Windows x64 · nur manuelle Installation (unsigniert)

**Hakua 0.13.0 ist veröffentlicht.** Die [v0.13.0-Veröffentlichung](https://github.com/zapabob/Strata/releases/tag/v0.13.0) enthält das Windows-x64-Setup und `SHA256SUMS`; die All-Engines-Pakete der 0.12.7-Reihe stehen unter [v0.12.7a](https://github.com/zapabob/Strata/releases/tag/v0.12.7a) und [v0.12.7b](https://github.com/zapabob/Strata/releases/tag/v0.12.7b) bereit, das 0.13.0-All-in-One-Paket unter [v0.13.0a](https://github.com/zapabob/Strata/releases/tag/v0.13.0a).

**Die All-Engines-All-in-One-Pakete sind veröffentlicht.** v0.12.7a und v0.12.7b enthalten die acht Engine-Programmdateien (`strata`, `strata-q36`, `strata-hy4`, `strata-ling32`, `strata-inkling`, `strata-dsv41`, `strata_q38`, `strata-ergo`) mit der CUDA-13.5-Laufzeit; v0.13.0a ist das 0.13.0-All-in-One mit der Engine-Komponente 0.1.84, dem Desktop-Installer und dem portablen ZIP.

Was diese Release-Reihe enthält:

- Control 0.8.2 mit hakua-memory 0.5.1, der aktuellen PyPI-Version (die Memory45-Bereiche und das Ebbinghaus-Schema, die der Harness liest, sind gegenüber 0.4.0 unverändert).
- Irodori TTS für Windows v0.2.0, aus dem Quellcode bei `208be31a` mit clang 22.1.8 gebaut (der Worker beantwortet das JSONL-Protokoll 4).
- Ein nativer Planer für zertifiziertes KV in `strata::plan`: Ganzzahlpläne werden nur akzeptiert, wenn `2 * joint bound` unter der Marge liegt, die auf der neu berechneten Tabelle beobachtet wurde (die Hypothesen der Lean-Beweise `KVReload`). Der produktive Qwen4-Pfad lädt weiterhin jede ausgewählte Seite.
- Optionales 16-Experten-Routing aus `research/moe-routing`: `moe_topk_select` und `moe_topk_denom` in der Modellkonfiguration wählen mehr Experten aus und können durch die ersten N teilen. Der Standard bleibt 8 ausgewählt, geteilt durch 8.
- Eine CUDA-13.5-Windows-Engine, gebaut ohne ggml. llama.cpp wird nur als externes Orakel in Tests verwendet und nie in die Engine gelinkt oder kopiert.
- CUDA-Abdeckung von `sm_70` bis `sm_121`. Die Verifikation unterscheidet sich je Generation: `sm_70`, `sm_86`, `sm_120` und `sm_121` haben eigene gemessene Standard-Switch-Tabellen, während andere Generationen den gemeinsamen Pfad mit deutlich weniger Messungen nutzen. Die Windows-Engine hier ist für `sm_86` und `sm_120` gebaut.
- Ein PQ2-Kernel-Sweep (`engine/tests/pq2_sweep.py`, 9 Layouts, je 8 Wiederholungen, exakter Wilcoxon-Vorzeichen-Rang-Test mit Holm-Korrektur). Auf der RTX 5060 Ti benötigte das beste Layout `2x8x1` 98,9 us gegenüber 214,7 us für das Standardlayout `4x4x1`. Auf der RTX 3080 benötigte das abgestimmte Layout 91,0 us gegenüber 114,0 us (p = 0,0078). Vier ungültige Layouts wurden ausgeschlossen.
- Volta (V100): CUDA 12 ist die offizielle Engine. CUDA 13.5 funktioniert nur über den Community-Workaround `volta-forever`, der nicht unterstützt wird (ein Benutzerbericht, nicht unabhängig reproduziert).

0.13.0 ist eine manuelle Veröffentlichung: Updates kommen von ihrer Release-Seite, nicht über einen automatischen Update-Feed. Die [Hakua-Installationsanleitung](docs/HAKUA_INSTALL.md) beschreibt noch ältere Versionen.

Vor der Installation:

1. Nutze nur den Hakua-0.13.0-Installer für Windows x64 oder das portable ZIP. Ersetze in PowerShell den Beispieldateinamen in `Get-FileHash -Algorithm SHA256 -LiteralPath '.\installer.exe'`. Vergleiche die vollständige SHA-256-Summe mit dem Wert, den Hakua für diese Datei veröffentlicht hat. Brich ab, wenn der Wert fehlt oder abweicht.
2. Eine passende Prüfsumme identifiziert nicht den Herausgeber. Der Installer hat keine Authenticode-Signatur. Wenn Microsoft Defender SmartScreen warnt, brich ab und prüfe die Quelle. Umgehe die Warnung nicht.
3. Schließe laufende Anfragen ab, beende Strata über den Infobereich und stoppe mitgelieferte Server. Sichere Einstellungen und Chatverlauf vor einem manuellen Update außerhalb des Installationsordners.

Lade Modellgewichte separat. Die Installer für Windows, Linux und macOS des Originalprojekts gehören zu Strata 0.2.32, nicht zu Hakua.

## App oder Terminal?


[Hakua · Windows x64](docs/HAKUA_INSTALL.md) · [Originalprojekt · Strata 0.2.32](docs/INSTALL.md)

Mit installiertem Strata Terminal kannst du den Plan prüfen, bevor du etwas herunterlädst. Prüfe GPU, freien Speicherplatz und Kontextlänge. Der letzte Befehl listet Client-Verbindungen auf; er startet keinen Server.

```sh
strata launch --plan --family qwen --model q2_0
strata connect
```

## Modelle und Speicher

- [Originalprojekt](docs/MODELS.md): Qwen3.8-Flash-Next · Qwen3.6-35B-A3B
- [GGUF](docs/AI_REFERENCE.md): ISTA-DASLab → Unsloth → Gyro

Wähle ein kompatibles Paket. Prüfe bei lokalen GGUF-Dateien sowohl das Dateiformat als auch die Engine. Hakua trennt für jede Nachricht die Erlaubnis, Notizen zu lesen, von der Erlaubnis, eine Zusammenfassung zu speichern. Lass zum privaten Test beides aus.

[BasinKV](docs/BASINKV.md) · [Multi-GPU](docs/MULTI_GPU.md)

## Frühere Ergebnisse

Das Bild stammt aus 0.12.6. Diese Version beschrieb CUDA 13.5 und Q8_0-Engram-Streaming für DeepSeek. Die Grafik mit zwei GPUs unten betrifft nur Qwen4. Keines von beiden belegt Geschwindigkeit oder Hardwareunterstützung für diese Release-Reihe.

[Qwen4 · 2 GPU · **0.11.21**](docs/images/qwen4-v01121-2gpu-benchmark.jpg) · [Hakua](docs/HAKUA_RELEASE.md)

## Hilfe und Quellcode

Für lokale OpenAI- oder Anthropic-Clients sollte der Server auf 127.0.0.1 bleiben. Modelle haben eigene Lizenzen.

[Terminal](docs/TERMINAL_LAUNCH.md) · [FAQ](docs/TROUBLESHOOTING.md) · [Strata](docs/SOURCE_INSTALL.md) · [MIT](LICENSE)
