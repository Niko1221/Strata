# Hakua / Strata

[English](README.md) · [日本語](README.ja.md) · [Windows x64 v0.14.1](https://github.com/zapabob/Strata/releases/tag/v0.14.1)

Com o Hakua, você pode executar modelos de IA no próprio computador. Em **Models**, escolha o modelo e a GPU. Em **Monitor**, acompanhe o uso de memória e o histórico de solicitações.

## Instalação no Windows

1. Na página da versão, baixe o instalador ou o ZIP portátil e o arquivo `SHA256SUMS`. Esta versão de teste não tem assinatura digital.
2. Abra o PowerShell na pasta de downloads. Execute `Get-FileHash .\Strata-0.14.1-windows-x64-setup.exe -Algorithm SHA256` e compare o valor completo com o registro em `SHA256SUMS`. Para verificar o ZIP, use o nome dele no comando.
3. Execute o instalador ou extraia o ZIP em uma pasta nova e abra `strata-desktop.exe`. Os pesos dos modelos são baixados separadamente. Confira primeiro os [requisitos de hardware](docs/AI_REFERENCE.md).

## Primeiros passos

Use **Chat → + → Take a photo** para tirar uma foto e anexá-la como JPEG. Para fazer perguntas sobre a imagem, escolha um modelo com suporte a visão. Conecte outros aplicativos em **Serving**. Para uso no mesmo computador, mantenha o endereço `127.0.0.1`.

Os testes de navegador verificam cinco telas. O desempenho da inferência é medido separadamente. O suporte a GLM-5.4 e DFlash2 é experimental.

[Modelos](docs/MODELS.md) · [Várias GPUs](docs/MULTI_GPU.md) · [Terminal](docs/TERMINAL_LAUNCH.md) · [Solução de problemas](docs/TROUBLESHOOTING.md) · [Licença](LICENSE)
