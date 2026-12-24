# Hakua / Strata

[English](README.md) · [日本語](README.ja.md) · [Windows x64 v0.14.1](https://github.com/zapabob/Strata/releases/tag/v0.14.1)

Hakua permite ejecutar modelos de IA en tu PC. Elige el modelo y la GPU en **Models**. En **Monitor** puedes consultar el consumo de memoria y el historial de solicitudes.

## Instalación en Windows

1. Descarga el instalador o el ZIP portátil junto con `SHA256SUMS` desde el enlace de la versión. Esta versión preliminar carece de firma digital.
2. Abre PowerShell en la carpeta de descargas. Ejecuta `Get-FileHash .\Strata-0.14.1-windows-x64-setup.exe -Algorithm SHA256` y compara el valor completo con `SHA256SUMS`. Si elegiste el ZIP, sustituye el nombre del archivo.
3. Ejecuta el instalador o extrae el ZIP en una carpeta nueva y abre `strata-desktop.exe`. Los pesos del modelo se descargan por separado. Comprueba los [requisitos de hardware](docs/AI_REFERENCE.md) antes de elegirlos.

## Primeros pasos

En **Chat → + → Take a photo** puedes sacar una foto y adjuntarla en formato JPEG. Elige un modelo con visión para hacer preguntas sobre la imagen. En **Serving** puedes conectar otras aplicaciones. Mantén `127.0.0.1` para el acceso desde el mismo equipo.

Las pruebas del navegador comprueban cinco pantallas. El rendimiento de la inferencia se evalúa por separado. La compatibilidad con GLM-5.4 y DFlash2 es experimental.

[Modelos](docs/MODELS.md) · [Varias GPU](docs/MULTI_GPU.md) · [Terminal](docs/TERMINAL_LAUNCH.md) · [Solución de problemas](docs/TROUBLESHOOTING.md) · [Licencia](LICENSE)
