<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../app/host/public/brand/strata-lockup-dark.svg">
    <img src="../../app/host/public/brand/strata-lockup-light.svg" alt="Strata" width="340">
  </picture>
</p>

<h3 align="center">Güçlü yapay zekâyı kendi bilgisayarında çalıştır.</h3>
<p align="center">Sohbet et, kod yaz ve görsellerle çalış; hepsi yerelde.</p>

<p align="center">
  <a href="#modeller">Modeller</a> · <a href="#kurulum"><b>Kurulum</b></a> ·
  <a href="#donanım">Donanım</a> · <a href="#araçlar">Araçlar</a> ·
  <a href="#yardım">Yardım</a> · <a href="#stratayı-destekle">Destek</a>
</p>

<p align="center">
  <a href="https://github.com/Niko1221/Strata/releases/latest"><img src="https://img.shields.io/github/v/release/Niko1221/Strata?label=download&color=0ab887" alt="Strata'yı indir"></a>
  <a href="../../LICENSE"><img src="https://img.shields.io/github/license/Niko1221/Strata" alt="MIT lisansı"></a>
  <a href="https://github.com/sponsors/Niko1221"><img src="https://img.shields.io/badge/Sponsor-EA4AAA?logo=githubsponsors&logoColor=fff" alt="Strata'ya GitHub Sponsors üzerinden destek ol"></a>
  <a href="https://buymeacoffee.com/strataengine"><img src="https://img.shields.io/badge/Buy_me_a_coffee-FFDD00?logo=buymeacoffee&logoColor=000" alt="Strata'ya Buy Me a Coffee üzerinden destek ol"></a>
</p>

<p align="center"><sub><a href="../../README.md">English</a> · <a href="README.zh-CN.md">简体中文</a> · <a href="README.ja.md">日本語</a> · <a href="README.de.md">Deutsch</a> · <a href="README.fr.md">Français</a> · <a href="README.es.md">Español</a> · <a href="README.pt-BR.md">Português</a> · <a href="README.pl.md">Polski</a> · <b>Türkçe</b></sub></p>

**Ücretsiz, açık kaynak ve tamamen senin kontrolünde.** Strata'yı masaüstünde ya da sevdiğin kodlama araçlarıyla kullan. Hesap gerekmez.

## Modeller

Uyumlu bir model belleğine sığıyorsa **önce ISTA-DASLab**, ardından **Unsloth** ve diğer sağlayıcıları öneriyoruz.

<details>
<summary><img src="../media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen4-35B-A3B</b></summary>

| Paket | Boyut | Hedef |
| --- | --- | --- |
| **Strata Compact** | 11.49 GB | 12 GiB ekran kartı |
| **Strata Balanced** | 22.64 GB | 24 GiB ekran kartı |
| **Strata Ultra** | 28.08 GB | 32 GiB ekran kartı |

**Unsloth:** UD-Q4_K_XL, UD-IQ4_XS, UD-IQ3_XXS.

Her paket 6 GiB'lık bir ekran kartında ya da 16 GiB'lık bir Mac'te çalışır; bellek arttıkça daha hızlı çalışır.

[Hugging Face'teki Strata paketleri](https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata)

</details>

<details>
<summary><img src="../media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen3.8-Flash-Next</b></summary>

| Sağlayıcı | Seçenekler |
| --- | --- |
| **ISTA-DASLab · önerilen** | Q2\_0, IQ2\_XS, IQ3\_XXS, IQ3\_S. Kodlama için [Coder: IQ1\_M](../MODELS.md#coder). |
| **Unsloth** | UD-IQ4\_XS, UD-Q4\_K\_XL, UD-Q5\_K\_XL, UD-Q6\_K\_XL, Q8\_0 |
| **Gyro · agentionai** | [Gyro-S, Gyro-M](https://huggingface.co/agentionai/Qwen3.8-Flash-Next-Gyro-GGUF). Daha az bellek kullanır ama daha yavaştır. |
| **Diğer seçenekler** | [Swift 1.5](../MODELS.md#swift-15), [NVFP4](../NVFP4.md), [OrcaRouter](../ORCA.md) |

[Boyutları, bellek gereksinimlerini ve uyumluluğu karşılaştır](../MODELS.md).

</details>

<details>
<summary><img src="../media/models/hunyuan.svg" width="22" alt="" align="middle"> &nbsp;<b>Tencent Hy4-Flash</b></summary>

| Paket | RAM'in | Ekran kartı |
| --- | --- | --- |
| **SQ-64** | 64 GiB | 8, 12 veya 16 GiB |
| **SQ-96** | 96 GiB | 8 veya 12 GiB |
| **SQ-128** | 128 GiB | 8 veya 12 GiB |

Adındaki sayı, paketin hedeflediği RAM miktarıdır.

[Hugging Face'teki Hy4-Flash paketleri](https://huggingface.co/strata-engine/Hy4-Flash-Strata)

</details>

<details>
<summary><img src="../media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen3.6-35B-A3B · Ornith-1.5-35B-A3B</b></summary>

**Unsloth:** UD-Q4_K_XL, UD-Q6_K_XL, Q8_0. Bunlar bu model için şu anda belgelenmiş paketlerdir.

**Ornith AI (MIT):** Q4_K_M, Q5_K_M, Q6_K, Q8_0. Qwen3.6-35B-A3B ile aynı mimari ve motor yolu. Katalog girdisi eSPiYa'nın yamasından gelir.

[Model rehberi ve uyumluluk](../QWEN36.md) · [Ornith boyutları ve kurulumu](../MODELS.md#ornith-15-35b-a3b)

</details>

<details>
<summary><picture><source media="(prefers-color-scheme: dark)" srcset="../media/models/thinking-machines-white.png"><img src="../media/models/thinking-machines.png" height="22" alt="Thinking Machines" align="middle"></picture> &nbsp;<b>Inkling 2 Mini</b></summary>

| Sağlayıcı | Seçenekler |
| --- | --- |
| **Strata** | SQ-20 (19.37 GB), SQ-15 (14.35 GB), SQ-10 (10.47 GB) |
| **GSQ-RCO** | IQ3\_S (11.43 GB) |
| **Unsloth** | UD-Q4\_K\_XL (17.63 GB) |

SQ-20 24 GiB'lık, SQ-15 16 GiB'lık ve SQ-10 12 GiB'lık ekran kartları için hazırlandı. Başlamak için 4 GiB'lık bir kart yeterlidir.

[Hugging Face'teki Strata paketleri](https://huggingface.co/strata-engine/Inkling-2-Mini-Strata) · [GSQ-RCO GGUF dosyası](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF) · [Unsloth GGUF dosyaları](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF)

</details>

<a id="the-other-sizes"></a>

Hangisinin uyacağından emin değil misin? [Bilgisayarına uygun bir model seç](../MODELS.md#pick-by-memory).

## Kurulum

<a id="option-a-the-strata-app"></a>

### Masaüstü uygulaması

**[Strata'yı Windows, Linux veya Mac için indir →](https://github.com/Niko1221/Strata/releases/latest)**

Uygulamayı kur, bir model seç ve sohbete başla. Her sistem için tek bir yükleyici var. İlk açılışta uygulama, ekran kartına uygun motoru indirir. [Yükleyiciyle ilgili yardım](../INSTALL.md#the-app).

<sub>Dosyalar: `Strata-0.2.29-windows-x64-setup.exe` · `Strata-0.2.29-linux-x86_64.AppImage` · `Strata-0.2.28-macos-arm64.dmg`</sub>

<p align="center">
  <img src="../media/app-chat.png" width="900" alt="Sohbet ve canlı kod önizlemesi yan yana açık Strata masaüstü uygulaması">
  <br><sub>Sohbet, dosyalar ve canlı önizleme tek pencerede.</sub>
</p>

<a id="option-b-the-terminal-one-line"></a>

### Terminal uygulaması

Terminali mi tercih ediyorsun? Strata'yı kur, ardından **`strata launch`** komutunu çalıştır.

<details open>
<summary><b>Kurulum komutları</b></summary>

**Linux / Mac**

```sh
curl -fsSL --connect-timeout 15 --max-time 120 https://github.com/Niko1221/Strata/releases/latest/download/install.sh -o install.sh && sh install.sh
```

**Windows PowerShell**

```powershell
irm -TimeoutSec 120 https://github.com/Niko1221/Strata/releases/latest/download/install.ps1 | iex
```

Windows'ta ardından yeni bir terminal aç. Sonra:

```sh
strata launch
```

Bir modeli indirip başlatmak için yönergeleri izle. [Terminal rehberi](../TERMINAL_LAUNCH.md).

</details>

<p align="center">
  <img src="../media/terminal-monitor.png" width="900" alt="Model etkinliğini, hızı, belleği ve son istekleri gösteren Strata terminal uygulaması">
  <br><sub>Modelin ve donanımın çalışırken neler yaptığını izle.</sub>
</p>

<a id="build-from-source"></a>

[Kaynaktan derle](../SOURCE_INSTALL.md) · [Docker](../DOCKER.md) · [Tam kurulum rehberi](../INSTALL.md)

<a id="what-you-need"></a>

## Donanım

| Desteklenen donanım | Rehber |
| --- | --- |
| **NVIDIA GeForce RTX 20 / 30 / 40 / 50 serisi** | [NVIDIA kurulumu](../INSTALL.md#what-you-need) |
| **AMD Radeon RX 7700 / 7800 / 7900, RX 9060 / 9070, AI PRO R9700** | [AMD kurulumu](../AMD_HIP.md) |
| **AMD Radeon RX 6800 / 6900 · deneysel** | [RX 6000 kurulumu](../AMD_HIP.md#rdna2-gfx1030) |
| **Intel Arc · Linux** | [Intel kurulumu](../INTEL_ARC.md) |
| **Apple Silicon · M1 veya daha yeni** | [Mac kurulumu](../MAC.md) |
| **AMD Ryzen AI Max · Strix Halo** | [Strix Halo kurulumu](../STRIX_HALO.md) |
| **NVIDIA DGX Spark · Linux** | [DGX Spark kurulumu](../DGX_SPARK_LINUX.md) |

<a id="using-it"></a>

## Araçlar

**Claude Code · Codex CLI · OpenCode · oh-my-pi · pi.dev · Hermes Agent · OpenClaw** ve OpenAI ile Anthropic uyumlu API'ler üzerinden daha fazlası.

Aracının kurulum talimatlarını görmek için **`strata connect`** komutunu çalıştır. [Bağlantı rehberi](../TERMINAL_LAUNCH.md#connect-your-apps-strata-connect).

<a id="guides"></a>
<a id="how-fast-is-it"></a>
<a id="how-does-it-work"></a>
<a id="something-went-wrong"></a>

## Yardım

[Tüm rehberler](..) · [Sorun giderme](../TROUBLESHOOTING.md) · [Hata bildir](https://github.com/Niko1221/Strata/issues/new/choose) ·
[Performans testleri](../COMMUNITY_BENCHMARKS.md) · [Nasıl çalışır](../HOW_IT_WORKS.md) · [Katkıda bulun](../../.github/CONTRIBUTING.md)

## Strata'nın sponsorları

<!-- Sponsor logos: one centred row with room for five, each 130 px wide. Add the next sponsor after Olares, with &nbsp;&nbsp;&nbsp;&nbsp; between two logos. -->
<p align="center">
  <a href="https://heylinger.com"><picture><source media="(prefers-color-scheme: dark)" srcset="../media/sponsors/linger-logo-white.svg"><img src="../media/sponsors/linger-logo-color.svg" alt="Linger" title="Linger" width="130" align="middle"></picture></a>
  &nbsp;&nbsp;&nbsp;&nbsp;
  <a href="https://www.olares.com/one"><picture><source media="(prefers-color-scheme: dark)" srcset="../media/sponsors/olares-logo-white.svg"><img src="../media/sponsors/olares-logo-color.svg" alt="Olares" title="Olares" width="130" align="middle"></picture></a>
</p>

## Strata'yı destekle

**Yerel yapay zekânın herkese açık kalmasına yardım et.** Bir GitHub sponsorluğu ya da bir kahve, geliştirmeyi ve daha fazla donanımda test yapılmasını finanse etmeye yardımcı olur.

<a href="https://github.com/sponsors/Niko1221"><img src="https://img.shields.io/badge/Sponsor_on_GitHub-EA4AAA?style=for-the-badge&logo=githubsponsors&logoColor=white" alt="GitHub Sponsors: Strata'ya destek ol" height="48"></a>
<a href="https://buymeacoffee.com/strataengine"><img src="https://cdn.buymeacoffee.com/buttons/v2/default-yellow.png" alt="Buy Me a Coffee: Strata'ya destek ol" height="48"></a>

### Sadık destekçiler

Strata'yı destekleyen herkese teşekkürler.

<!-- supporters:start (generated from the public GitHub sponsors: one row per level, the biggest supporters first and largest; private sponsors are not listed) -->
<a href="https://github.com/codeconduit-official"><img src="https://images.weserv.nl/?url=github.com/codeconduit-official.png&w=240&h=240&fit=cover&mask=circle&output=png" width="120" height="120" alt="codeconduit-official" title="codeconduit-official"></a>

<a href="https://github.com/kod88vn"><img src="https://images.weserv.nl/?url=github.com/kod88vn.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="kod88vn" title="kod88vn"></a>
<a href="https://github.com/router0mail"><img src="https://images.weserv.nl/?url=github.com/router0mail.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="router0mail" title="router0mail"></a>
<a href="https://github.com/kingdonb"><img src="https://images.weserv.nl/?url=github.com/kingdonb.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="kingdonb" title="kingdonb"></a>
<a href="https://github.com/Daisame"><img src="https://images.weserv.nl/?url=github.com/Daisame.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="Daisame" title="Daisame"></a>
<a href="https://github.com/monta42"><img src="https://images.weserv.nl/?url=github.com/monta42.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="monta42" title="monta42"></a>
<a href="https://github.com/sudocarlos"><img src="https://images.weserv.nl/?url=github.com/sudocarlos.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="sudocarlos" title="sudocarlos"></a>

<a href="https://github.com/ryan4yin"><img src="https://images.weserv.nl/?url=github.com/ryan4yin.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="ryan4yin" title="ryan4yin"></a>
<a href="https://github.com/themactep"><img src="https://images.weserv.nl/?url=github.com/themactep.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="themactep" title="themactep"></a>
<a href="https://github.com/macintog"><img src="https://images.weserv.nl/?url=github.com/macintog.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="macintog" title="macintog"></a>
<a href="https://github.com/vizv"><img src="https://images.weserv.nl/?url=github.com/vizv.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="vizv" title="vizv"></a>
<a href="https://github.com/seoulworker"><img src="https://images.weserv.nl/?url=github.com/seoulworker.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="seoulworker" title="seoulworker"></a>
<a href="https://github.com/jaceknoga"><img src="https://images.weserv.nl/?url=github.com/jaceknoga.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="jaceknoga" title="jaceknoga"></a>
<a href="https://github.com/dacendale"><img src="https://images.weserv.nl/?url=github.com/dacendale.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="dacendale" title="dacendale"></a>
<a href="https://github.com/rbravo7054"><img src="https://images.weserv.nl/?url=github.com/rbravo7054.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="rbravo7054" title="rbravo7054"></a>
<a href="https://github.com/jackyini"><img src="https://images.weserv.nl/?url=github.com/jackyini.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="jackyini" title="jackyini"></a>
<a href="https://github.com/moruku36"><img src="https://images.weserv.nl/?url=github.com/moruku36.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="moruku36" title="moruku36"></a>
<a href="https://github.com/hrkgk"><img src="https://images.weserv.nl/?url=github.com/hrkgk.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="hrkgk" title="hrkgk"></a>
<a href="https://github.com/chaitanyaprem"><img src="https://images.weserv.nl/?url=github.com/chaitanyaprem.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="chaitanyaprem" title="chaitanyaprem"></a>
<a href="https://github.com/kazoob"><img src="https://images.weserv.nl/?url=github.com/kazoob.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="kazoob" title="kazoob"></a>
<a href="https://github.com/ProPatte"><img src="https://images.weserv.nl/?url=github.com/ProPatte.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="ProPatte" title="ProPatte"></a>
<!-- supporters:end -->

Tüm destekçiler ve Strata'yı nasıl destekleyebileceğin: [SUPPORTERS.md](../../SUPPORTERS.md)

[MIT lisansı](../../LICENSE) · [Katkıda bulunanlar ve model lisansları](../HOW_IT_WORKS.md#credits) · [Gizlilik](../SAFETY.md)

<a id="option-c-let-your-ai-set-it-up"></a>

<sub>Yapay zekâ araçları ve otomatik okuyucular için: <a href="../../AGENTS.md">teknik başvuru</a> · <a href="../AI_SETUP.md">kurulum talimatları</a>.</sub>

**Sponsorluk, donanım ortaklıkları veya iş birlikleri:** [niko.veit@outlook.com](mailto:niko.veit@outlook.com).
