# Hakua / Strata

[English](README.md) · [日本語](README.ja.md) · [Windows x64 v0.14.1](https://github.com/zapabob/Strata/releases/tag/v0.14.1)

Mit Hakua kannst du KI-Modelle auf deinem PC ausführen. Unter **Models** wählst du das Modell und die GPU aus. **Monitor** zeigt die Speichernutzung und den Verlauf der Anfragen.

## Installation unter Windows

1. Lade das Installationsprogramm oder das portable ZIP und die Datei `SHA256SUMS` von der verlinkten Release-Seite herunter. Die Vorschau ist nicht digital signiert.
2. Wechsle in PowerShell in den Downloadordner. Vergleiche die vollständige Ausgabe von `Get-FileHash .\Strata-0.14.1-windows-x64-setup.exe -Algorithm SHA256` mit dem Eintrag in `SHA256SUMS`. Für das ZIP setzt du dessen Dateinamen ein.
3. Starte das Installationsprogramm oder entpacke das ZIP in einen neuen Ordner und öffne `strata-desktop.exe`. Die Modellgewichte musst du separat herunterladen. Prüfe vorher die [Hardwareanforderungen](docs/AI_REFERENCE.md).

## Erste Schritte

Öffne **Chat → + → Take a photo**, um eine Aufnahme als JPEG anzuhängen. Für Bildfragen brauchst du ein Modell mit Bildverarbeitung. Unter **Serving** kannst du andere Anwendungen verbinden. Für den Zugriff vom selben PC genügt `127.0.0.1`.

Die Browser-Tests prüfen fünf Ansichten. Sie messen keine Rechenleistung. Die Unterstützung für GLM-5.4 und DFlash2 ist experimentell.

[Modelle](docs/MODELS.md) · [Mehrere GPUs](docs/MULTI_GPU.md) · [Terminal](docs/TERMINAL_LAUNCH.md) · [Fehlerbehebung](docs/TROUBLESHOOTING.md) · [Lizenz](LICENSE)
