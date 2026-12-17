# Hakua / Strata 0.12.7

> **Integrationskandidat, keine Veröffentlichung. Hier gibt es weder Downloads noch Messwerte für 0.12.7.**

[English](README.md) · [日本語](README.ja.md) · [Deutsch](README.de.md) · [Español](README.es.md) · [Français](README.fr.md) · [Polski](README.pl.md) · [Português (Brasil)](README.pt-BR.md) · [简体中文](README.zh-CN.md)

![Hakua / はくあ · 0.12.6](docs/assets/strata_hakua_v0_12_6_banner.jpg)

Hallo, ich bin Hakua (はくあ), deine Begleiterin mit Katzenohren. Dieser Strata-Fork richtet sich vor allem an Windows-Nutzer. Für lokale Chats und Programmierhilfe brauchst du zuerst ein Modell, das in deinen Speicher passt.

## App oder Terminal?

Folge unter Windows x64 der Hakua-Anleitung für deine Version. Beende die App vor dem Update im Infobereich und prüfe die SHA-256-Summe des Installers. Lade die Gewichte separat. Die Pakete für Windows, Linux und macOS im Originalhandbuch gehören zu Strata 0.2.32, nicht zu Hakua.

[Hakua · Windows x64](docs/HAKUA_INSTALL.md) · [Originalprojekt · Strata 0.2.32](docs/INSTALL.md)

Mit installiertem Strata Terminal kannst du vor dem Download GPU, freien Speicherplatz und Kontextlänge im Plan prüfen. Der letzte Befehl listet Verbindungen auf, startet aber keinen Server.

```sh
strata launch --plan --family qwen --model q2_0
strata connect
```

## Modelle und Speicher

- [Originalprojekt](docs/MODELS.md): Qwen3.8-Flash-Next · Qwen3.6-35B-A3B
- [GGUF](docs/AI_REFERENCE.md): ISTA-DASLab → Unsloth → Gyro

Wähle ein kompatibles Paket. Prüfe bei lokalen GGUF-Dateien auch die Engine. In Hakua erlaubst du für jede Nachricht das Lesen von Notizen und das Speichern einer Zusammenfassung getrennt. Lass zum Testen beides aus.

[BasinKV](docs/BASINKV.md) · [Multi-GPU](docs/MULTI_GPU.md)

## Frühere Ergebnisse

Das Bild stammt aus 0.12.6. Dort wurden CUDA 13.5 und Q8_0-Engram-Streaming für DeepSeek beschrieben. Die Grafik mit zwei GPUs betrifft nur Qwen4. Daraus folgen keine Aussagen über Leistung oder Hardwareunterstützung dieses Kandidaten.

[Qwen4 · 2 GPU · **0.11.21**](docs/images/qwen4-v01121-2gpu-benchmark.jpg) · [Hakua](docs/HAKUA_RELEASE.md)

## Hilfe und Quellcode

Für lokale OpenAI- oder Anthropic-Clients sollte der Server nur auf 127.0.0.1 lauschen. Modelle haben eigene Lizenzen.

[Terminal](docs/TERMINAL_LAUNCH.md) · [FAQ](docs/TROUBLESHOOTING.md) · [Strata](docs/SOURCE_INSTALL.md) · [MIT](LICENSE)
