# Hakua / Strata

[English](README.md) · [日本語](README.ja.md) · [Deutsch](README.de.md) · [Español](README.es.md) · [Français](README.fr.md) · [Polski](README.pl.md) · [Português (Brasil)](README.pt-BR.md) · [简体中文](README.zh-CN.md)

Execute um modelo de IA no seu PC, faça perguntas em **Chat** e acompanhe o uso de memória e a velocidade de geração em **Monitor**. Outros aplicativos podem se conectar pela API local compatível com OpenAI ou Anthropic.

[Downloads](https://github.com/zapabob/Strata/releases) · [Notas da versão preliminar v0.14.1](_docs/RELEASE_NOTES_v0.14.1.md) · [Solução de problemas](docs/TROUBLESHOOTING.md)

## Escolha um pacote para Windows x64

A prévia para desktop v0.14.1 não é assinada. Faça backup das conversas e configurações antes de atualizar. Verifique primeiro os [requisitos de hardware](docs/AI_REFERENCE.md) e os [tamanhos dos modelos](docs/MODELS.md). O ZIP All-in-One inclui os motores CUDA 13.5 Flash Next e Q4 Lite para GPUs NVIDIA. Instale o driver da GPU separadamente. Todos os pacotes exigem o download separado do modelo.

| Pacote | Como iniciar |
| --- | --- |
| `Strata-All-in-One-v0.14.1-windows-x64-cuda135.zip` | Extraia tudo para um caminho local curto, feche o Strata e execute `Start-Strata.cmd`. |
| `Strata-0.14.1-windows-x64-setup.exe` | Execute o instalador para a sua conta do Windows e abra o Strata. |
| `Strata-0.14.1-windows-x64-portable.zip` | Extraia para uma pasta nova e abra `Strata\strata-desktop.exe`. |

Antes de abrir um pacote, baixe o `SHA256SUMS` da mesma versão. No PowerShell, execute o comando correspondente na pasta de downloads e compare o valor **Hash** completo com a linha desse nome de arquivo.

```powershell
Get-FileHash .\Strata-All-in-One-v0.14.1-windows-x64-cuda135.zip -Algorithm SHA256
Get-FileHash .\Strata-0.14.1-windows-x64-setup.exe -Algorithm SHA256
Get-FileHash .\Strata-0.14.1-windows-x64-portable.zip -Algorithm SHA256
```

## Ubuntu 24.04 x86_64

Os pacotes para Ubuntu não fazem parte da versão v0.14.1; compile-os no Ubuntu 24.04 com `tools/release/build_ubuntu.py`. Um arquivo All-in-One do Ubuntu inclui a interface no navegador, Node, Control e os dois motores CUDA 13.5. Instale um driver NVIDIA compatível e baixe o arquivo e o `SHA256SUMS` da mesma versão. Execute estes comandos na pasta de downloads.

```sh
archive=Strata-All-in-One-v0.14.1-ubuntu-x86_64-cuda135.tar.gz
grep -F "  $archive" SHA256SUMS | sha256sum --check --strict - &&
mkdir strata-0.14.1 &&
tar -xzf "$archive" -C strata-0.14.1 &&
./strata-0.14.1/start-strata.sh
```

Abra `http://127.0.0.1:8791` neste PC. Mantenha o terminal aberto enquanto usa o Strata. Pressione Ctrl+C nele para parar o servidor. Baixe o modelo separadamente.

## Inicie uma conversa

1. No instalador autônomo ou no ZIP portátil, use **Settings → Update engine** para obter o motor para a sua GPU. Em todas as edições, escolha um modelo compatível em **Models**. Use **Settings** para ajustar as preferências do modelo ou [dividir o trabalho entre várias GPUs](docs/MULTI_GPU.md).
2. Em **Chat**, envie uma mensagem curta. Para perguntas sobre imagens, escolha um modelo de visão e selecione **+ → Take a photo**. Aguarde a prévia antes de pressionar **Capture**. Se a câmera falhar, tente **Flip camera**. A foto é anexada como JPEG.
3. Verifique em **Monitor** o uso de memória e o histórico de solicitações. Para conectar outro aplicativo, abra **Serving** e copie o endpoint. Mantenha `127.0.0.1` para permitir acesso apenas deste PC.

## Execute os testes de regressão da GUI

Use Node 24.22.3 e Edge ou Chromium. Em `app/host`, execute o seguinte no PowerShell.

```powershell
npm ci
npm run typecheck
npm run build
node tests/browser/camera-capture.mjs
node tests/browser/hakua-nav-regression.mjs
npm run serve
```

Deixe o host em execução. Em outro terminal, dentro de `app/host`, execute `node scripts/pw-real-e2e.mjs`. Defina `STRATA_URL` se o host usar outro endereço além de `http://127.0.0.1:8791`.

O Playwright verifica Chat, Models, Settings, Monitor e Serving, além do chat do Hakua e da captura pela câmera com um fluxo de vídeo simulado. A inferência real na GPU exige validação separada. Consulte os [testes CUDA experimentais do GLM-5.4](engine/tests/glm54/README.md). Apenas inspecionar um pacote DFlash2 não comprova a decodificação especulativa.

[Terminal](docs/TERMINAL_LAUNCH.md) · [Instalação a partir do código-fonte](docs/SOURCE_INSTALL.md) · [Strata original](https://github.com/Niko1221/Strata) · [Licença MIT](LICENSE)

As licenças dos modelos se aplicam separadamente.
