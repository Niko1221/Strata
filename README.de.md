# Hakua / Strata

[English](README.md) · [日本語](README.ja.md) · [Deutsch](README.de.md) · [Español](README.es.md) · [Français](README.fr.md) · [Polski](README.pl.md) · [Português (Brasil)](README.pt-BR.md) · [简体中文](README.zh-CN.md)

Führe ein KI-Modell auf deinem PC aus, stelle Fragen in **Chat** und beobachte Speichernutzung und Generierungsgeschwindigkeit in **Monitor**. Andere Anwendungen können über die lokale OpenAI- oder Anthropic-kompatible API zugreifen.

[Downloads](https://github.com/zapabob/Strata/releases) · [Versionshinweise zu v0.14.1](_docs/RELEASE_NOTES_v0.14.1.md) · [Fehlerbehebung](docs/TROUBLESHOOTING.md)

## Windows-x64-Paket auswählen

Die Desktop-Vorschau v0.14.1 ist nicht signiert. Sichere Chats und Einstellungen vor dem Update. Prüfe zuerst die [Hardwareanforderungen](docs/AI_REFERENCE.md) und [Modellgrößen](docs/MODELS.md). Das All-in-One-ZIP enthält die CUDA-13.5-Engines Flash Next und Q4 Lite für NVIDIA-GPUs. Installiere den GPU-Treiber separat. Für alle Pakete ist ein separater Modell-Download nötig.

| Paket | Start |
| --- | --- |
| `Strata-All-in-One-v0.14.1-windows-x64-cuda135.zip` | Alles in einen kurzen lokalen Pfad entpacken, Strata schließen und `Start-Strata.cmd` ausführen. |
| `Strata-0.14.1-windows-x64-setup.exe` | Das Installationsprogramm für dein Windows-Konto ausführen und Strata öffnen. |
| `Strata-0.14.1-windows-x64-portable.zip` | In einen neuen Ordner entpacken und `Strata\strata-desktop.exe` öffnen. |

Lade vor dem Öffnen eines Pakets `SHA256SUMS` aus derselben Veröffentlichung herunter. Führe in PowerShell den passenden Befehl im Downloadordner aus und vergleiche den gesamten **Hash**-Wert mit dem Eintrag für diesen Dateinamen.

```powershell
Get-FileHash .\Strata-All-in-One-v0.14.1-windows-x64-cuda135.zip -Algorithm SHA256
Get-FileHash .\Strata-0.14.1-windows-x64-setup.exe -Algorithm SHA256
Get-FileHash .\Strata-0.14.1-windows-x64-portable.zip -Algorithm SHA256
```

## Ubuntu 24.04 x86_64

Ubuntu-Pakete sind nicht Teil der Veröffentlichung v0.14.1; baue sie auf Ubuntu 24.04 mit `tools/release/build_ubuntu.py`. Ein Ubuntu-All-in-One-Archiv enthält die Browser-Oberfläche, Node, Control und beide CUDA-13.5-Engines. Installiere einen passenden NVIDIA-Treiber und lade das Archiv und `SHA256SUMS` aus derselben Veröffentlichung herunter. Führe diese Befehle im Downloadordner aus.

```sh
archive=Strata-All-in-One-v0.14.1-ubuntu-x86_64-cuda135.tar.gz
grep -F "  $archive" SHA256SUMS | sha256sum --check --strict - &&
mkdir strata-0.14.1 &&
tar -xzf "$archive" -C strata-0.14.1 &&
./strata-0.14.1/start-strata.sh
```

Öffne `http://127.0.0.1:8791` auf diesem PC. Lass das Terminal geöffnet, solange du Strata verwendest. Drücke dort Ctrl+C, um den Server zu stoppen. Lade das Modell separat herunter.

## Ein Gespräch starten

1. Nutze beim eigenständigen Installationsprogramm oder beim portablen ZIP **Settings → Update engine**, um die Engine für deine GPU zu laden. Wähle in allen Varianten ein passendes Modell in **Models** aus. In **Settings** kannst du Modelleinstellungen ändern oder [die Arbeit auf mehrere GPUs verteilen](docs/MULTI_GPU.md).
2. Sende in **Chat** eine kurze Eingabe. Für Bildfragen wähle ein Vision-Modell und öffne **+ → Take a photo**. Warte auf die Vorschau, bevor du **Capture** drückst. Wenn die Kamera nicht funktioniert, versuche **Flip camera**. Das Foto wird als JPEG angehängt.
3. Prüfe in **Monitor** die Speichernutzung und den Verlauf der Anfragen. Um eine andere Anwendung zu verbinden, öffne **Serving** und kopiere den Endpunkt. Behalte `127.0.0.1` bei, wenn nur dieser PC zugreifen soll.

## GUI-Regressionstests ausführen

Verwende Node 24.22.3 sowie Edge oder Chromium. Führe in `app/host` in PowerShell die folgenden Befehle aus.

```powershell
npm ci
npm run typecheck
npm run build
node tests/browser/camera-capture.mjs
node tests/browser/hakua-nav-regression.mjs
npm run serve
```

Lass den Host laufen. Führe in einem zweiten Terminal in `app/host` `node scripts/pw-real-e2e.mjs` aus. Setze `STRATA_URL`, wenn der Host eine andere Adresse als `http://127.0.0.1:8791` verwendet.

Playwright prüft Chat, Models, Settings, Monitor und Serving sowie den Hakua-Chat und die Kameraaufnahme mit einem simulierten Videostream. Echte GPU-Inferenz muss separat geprüft werden. Siehe die [experimentellen GLM-5.4-CUDA-Tests](engine/tests/glm54/README.md). Die bloße Prüfung eines DFlash2-Pakets belegt kein spekulatives Dekodieren.

[Terminal](docs/TERMINAL_LAUNCH.md) · [Installation aus dem Quellcode](docs/SOURCE_INSTALL.md) · [Upstream-Strata](https://github.com/Niko1221/Strata) · [MIT-Lizenz](LICENSE)

Für Modelle gelten eigene Lizenzen.
