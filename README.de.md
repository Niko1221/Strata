# Hakua / Strata

> Der Windows-Build `Strata-0.13.6a-windows-x64-setup.exe` ist eine unveröffentlichte Testversion.

> **Release:** [v0.13.6b](https://github.com/zapabob/Strata/releases/tag/v0.13.6b) (Control) · [v0.13.6a](https://github.com/zapabob/Strata/releases/tag/v0.13.6a) · Details: [English](README.md) / [日本語](README.ja.md)

> **Hakua 0.13.0 ist als unsignierte manuelle Windows-x64-Veröffentlichung erschienen, ebenso das All-Engines-All-in-One-Paket 0.13.0a.**

[English](README.md) · [日本語](README.ja.md) · [Deutsch](README.de.md) · [Español](README.es.md) · [Français](README.fr.md) · [Polski](README.pl.md) · [Português (Brasil)](README.pt-BR.md) · [简体中文](README.zh-CN.md)

![Strata Hakua / はくあ v0.13.6 · Muse-Glimmer 30B MoE-4 · CUDA 13.5 · Multi-GPU](docs/assets/strata_hakua_v0_13_2_banner.png)

Hallo, ich bin Hakua (はくあ), deine Begleiterin mit Katzenohren. Dieser Strata-Fork richtet sich vor allem an Windows-Nutzer. Für lokale Chats und Programmierhilfe brauchst du zuerst ein Modell, das in deinen Speicher passt.


### Neuerungen in v0.13.5 (Universal-Runner-Oracle-Parität + Neubau der Unified Engine)
- **Pure-Native Universal GGUF Runner (C11 Multi-ISA + C++20 + CUDA 13.5)**: Dense-/MoE-Transformer, QSA, Mamba-2 und **GDN (Gated DeltaNet)-Hybridschichten**, alle 27 GGUF-Quantisierungsformate (GSQ-RCO gemischte I/K-Quants, MXFP4, NVFP4, TQ1_0/TQ2_0) mit **keinen llama.cpp-Abhängigkeiten**. Laufzeit-ISA-Dispatch über AVX-512 / AVX2+FMA+F16C / Skalar sowie `--dump-logits`/`--dump-hidden`-Oracle-Werkzeuge.
- **llama.cpp-v1.2.0-Logit-Oracle-Parität erreicht**: Qwen3.5-2B-Hybrid (18 GDN- + 6 gated-Attention-Schichten, Q8_0) erreicht **Korrelation 0,9998 mit argmax-identischen Logits** („The capital of France is“ → „ Paris“), Pythia-70m gptneox/Q2_K **Korrelation 1,00000**, AVX2↔skalar ISA-Parität mit Top-100-Jaccard 1,000 im selben Binary.
- **post_attention_norm-Schichtfluss-Korrektur**: Die Post-Attention-Norm normalisiert jetzt die Residuensumme (den FFN-Eingang) gemäß llama.cpp-/Strata-q36-Semantik — bisher umschloss sie das Mixer-Delta, was jede Post-Norm-Architektur (qwen35-Familie) brach.
- **11-Familien-Unified-Engine aus dem Quellcode neu gebaut**: `strata --families` meldet `qwen4exp qwen35moe qwen35 nemochonk muse-glimmer deepseek41 ncx ling32 hy4 inkling2 ergo` — DeepSeek-V4.1 (dsv41) kehrt in den CUDA-13.5-Build (`86;120a`) zurück.
- **Gemessene Muse-Glimmer-Top-2-Physik**: Der Roofline-Planer balanciert den Dual-GPU-Layer-Split automatisch neu (19/33 → 26/26 bei 760+448 GB/s) und erreicht **45,5 tok/s Decode** mit dem qualitätsgesicherten Top-2-Router — jenseits der Dense-4/4-Bandbreitengrenze von ~37 tok/s.


## Windows x64 · nur manuelle Installation (unsigniert)

**Hakua 0.13.0 ist veröffentlicht.** Die [v0.13.0-Veröffentlichung](https://github.com/zapabob/Strata/releases/tag/v0.13.0) enthält das Windows-x64-Setup und `SHA256SUMS`; die All-Engines-Pakete der 0.12.7-Reihe stehen unter [v0.12.7a](https://github.com/zapabob/Strata/releases/tag/v0.12.7a) und [v0.12.7b](https://github.com/zapabob/Strata/releases/tag/v0.12.7b) bereit, das 0.13.0-All-in-One-Paket unter [v0.13.0a](https://github.com/zapabob/Strata/releases/tag/v0.13.0a).

**Die All-Engines-All-in-One-Pakete sind veröffentlicht.** v0.12.7a und v0.12.7b enthalten die Engine-Programmdateien mit der CUDA-13.5-Laufzeit; v0.13.0a ist das 0.13.0-All-in-One mit der Engine-Komponente 0.1.84, dem Desktop-Installer und dem portablen ZIP.

Was dieses Release hinzufügt:

- **Eine Engine für alle Familien.** `strata.exe --families` gibt `qwen4exp qwen35moe nemochonk muse-glimmer` aus. NemoChonk und Muse-Glimmer laufen innerhalb dieser einen Engine; die separate Programmdatei `strata-nemochonk` gibt es nicht mehr.
- **Muse-Glimmer 1.5 30B.** Eine neue Familie: 52 Blöcke, 6656 Hidden, 32 Query- und 2 KV-Köpfe bei Kopfgröße 128, RoPE 500000, drei Sliding-Window-Schichten (Fenster 2048) auf eine Vollattention-Schicht, und weich begrenzte Logits. Auf dem kleinen Testmodell stimmt der CUDA-Forward (C++20, CUDA 13.5) mit der CPU-Referenz überein: größte relative Logit-Abweichung 2,74e-09 auf der RTX 5060 Ti (sm_120) und 2,79e-09 auf der RTX 3080 (sm_86). Quantisierte Matrizen bleiben als GGUF-Blöcke über `iq_mmvq` erhalten: 0,00303 größte relative Abweichung auf dem Q8_0/Q5_K-Fixture, auf beiden Karten. Ein echtes Q4_K-Modell mit 15,69 GB lief auf beiden Karten.
- **Große Modelle auf kleineren Karten.** Muse-Glimmer und NemoChonk verteilen die Gewichte auf VRAM, gepinnten RAM, RAM und eine NVMe-Spill-Datei. `--print-placement` zeigt die Entscheidungstabelle: Matrizen, Bytes, Kosten pro GiB und modellierte Millisekunden pro Token für jede Stufe. Der NemoChonk-Planer bepreist auch eine CPU-Lane. Die Preise stammen aus gemessenen Stufenkosten: 25 GB/s über PCIe, 6 GB/s für sequenzielles NVMe-Lesen, und eine CPU-Expert-Lane, die gemessen 19,1 s pro Token wartete, während Kopien liefen.
- **Ein Planer für den ersten Ladevorgang.** Der gemeinsame Rucksack-Planer wählt die Platzierung einmal und speichert sie in `knapsack_profile.bin` neben dem Modell. Spätere Ladevorgänge lesen sie zurück; `STRATA_KNAPSACK_REFRESH=1` berechnet sie neu.
- **MXFP4-Gewichte.** Die CUDA-Quantisierungskernel lesen ggml-Typ 39 (MXFP4), mit einem Softwarepfad für RTX-30-Karten. Der Paritätstest fand 0 fehlerhafte Werte auf der RTX 5060 Ti und der RTX 3080, und die Dequantisierung ist für alle 256 E8M0-Exponentenbytes bitgenau.
- **Werkzeuge für Modelldateien.** Streaming-GGUF-Splitter teilen DSV41-Dateien in Trunk-, Engram- und MTP-Teile (fortsetzbar) und NemoChonk-Dateien in Dense-, Experts-, Shared-, MTP- und DFlash2-Teile; `--delete-consumed` löscht einen Shard, sobald alle seine Bytes geschrieben sind. Ein exakter Dense-to-MoE-Expertifier verwandelt die Feed-Forward-Blöcke eines dichten GGUF in Expertenstapel für die Platzierung.
- **Modelle finden.** `strata models remote` und der Dialog „Browse HF Hub“ im Models-Bildschirm listen Hugging-Face-GGUF-Repositories, die die Engine ausführen kann. Es wird nichts heruntergeladen; die Liste wird zwischengespeichert.

Auch in dieser Reihe:

- Control 0.8.2 mit hakua-memory 0.5.1, der aktuellen PyPI-Version (die Memory45-Bereiche und das Ebbinghaus-Schema, die der Harness liest, sind gegenüber 0.4.0 unverändert).
- Irodori TTS für Windows v0.2.0, aus dem Quellcode bei `208be31a` mit clang 22.1.8 gebaut (der Worker beantwortet das JSONL-Protokoll 4).
- Der Planer für zertifiziertes KV in `strata::plan`: Ein Plan wird nur akzeptiert, wenn `2 * joint bound` unter der Marge liegt, die auf der neu berechneten Tabelle beobachtet wurde (die Hypothesen der Lean-Beweise `KVReload`). Der produktive Qwen4-Pfad lädt weiterhin jede ausgewählte Seite.
- Optionales 16-Experten-Routing aus `research/moe-routing`: `moe_topk_select` und `moe_topk_denom` in der Modellkonfiguration wählen mehr Experten aus und können durch die ersten N teilen. Der Standard bleibt 8 ausgewählt, geteilt durch 8.
- Eine CUDA-13.5-Windows-Engine, gebaut ohne ggml. llama.cpp wird nur als externes Orakel in Tests verwendet und nie in die Engine gelinkt oder kopiert. Sie deckt `sm_70` bis `sm_121` ab: `sm_70`, `sm_86`, `sm_120` und `sm_121` haben eigene gemessene Standard-Switch-Tabellen, und die Windows-Engine hier ist für `sm_86` und `sm_120` gebaut. Beim PQ2-Sweep (9 Layouts, je 8 Wiederholungen, exakter Wilcoxon-Vorzeichen-Rang-Test mit Holm-Korrektur) benötigte das beste Layout `2x8x1` auf der RTX 5060 Ti 98,9 us gegenüber 214,7 us für das Standardlayout `4x4x1`, und auf der RTX 3080 91,0 us gegenüber 114,0 us (p = 0,0078); vier ungültige Layouts wurden ausgeschlossen.
- Volta (V100): CUDA 12 ist die offizielle Engine. CUDA 13.5 funktioniert nur über den Community-Workaround `volta-forever`, der nicht unterstützt wird (ein Benutzerbericht, nicht unabhängig reproduziert).

0.13.0 ist eine manuelle Veröffentlichung: Updates kommen von ihrer Release-Seite, nicht über einen automatischen Update-Feed. Die [Hakua-Installationsanleitung](docs/HAKUA_INSTALL.md) beschreibt noch ältere Versionen.

Vor der Installation:

1. Nutze nur den Hakua-0.13.0-Installer für Windows x64 oder das portable ZIP. Ersetze in PowerShell den Beispieldateinamen in `Get-FileHash -Algorithm SHA256 -LiteralPath '.\installer.exe'`. Vergleiche die vollständige SHA-256-Summe mit dem Wert, den Hakua für diese Datei veröffentlicht hat. Brich ab, wenn der Wert fehlt oder abweicht.
2. Eine passende Prüfsumme identifiziert nicht den Herausgeber. Der Installer hat keine Authenticode-Signatur. Wenn Microsoft Defender SmartScreen warnt, brich ab und prüfe die Quelle. Umgehe die Warnung nicht.
3. Schließe laufende Anfragen ab, beende Strata über den Infobereich und stoppe mitgelieferte Server. Sichere Einstellungen und Chatverlauf vor einem manuellen Update außerhalb des Installationsordners.

Lade Modellgewichte separat. Die Installer für Windows, Linux und macOS des Originalprojekts gehören zu Strata 0.2.34, nicht zu Hakua.

## App oder Terminal?

[Hakua · Windows x64](docs/HAKUA_INSTALL.md) · [Originalprojekt · Strata 0.2.34](docs/INSTALL.md)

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
