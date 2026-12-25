# Hakua / Strata

[English](README.md) · [日本語](README.ja.md) · [Deutsch](README.de.md) · [Español](README.es.md) · [Français](README.fr.md) · [Polski](README.pl.md) · [Português (Brasil)](README.pt-BR.md) · [简体中文](README.zh-CN.md)

Ejecuta un modelo de IA en tu PC, haz preguntas en **Chat** y observa el uso de memoria y la velocidad de generación en **Monitor**. Otras aplicaciones pueden conectarse a través de la API local compatible con OpenAI o Anthropic.

[Descargas](https://github.com/zapabob/Strata/releases) · [Notas de la versión preliminar v0.14.1](_docs/RELEASE_NOTES_v0.14.1.md) · [Solución de problemas](docs/TROUBLESHOOTING.md)

## Elige un paquete para Windows x64

La vista previa de escritorio v0.14.1 no está firmada. Haz una copia de seguridad de tus chats y ajustes antes de actualizar. Consulta primero los [requisitos de hardware](docs/AI_REFERENCE.md) y los [tamaños de modelo](docs/MODELS.md). El ZIP All-in-One incluye los motores CUDA 13.5 Flash Next y Q4 Lite para GPU NVIDIA. Instala el controlador de la GPU por separado. Todos los paquetes requieren descargar el modelo aparte.

| Paquete | Cómo iniciar |
| --- | --- |
| `Strata-All-in-One-v0.14.1-windows-x64-cuda135.zip` | Extrae todo en una ruta local corta, cierra Strata y ejecuta `Start-Strata.cmd`. |
| `Strata-0.14.1-windows-x64-setup.exe` | Ejecuta el instalador para tu cuenta de Windows y abre Strata. |
| `Strata-0.14.1-windows-x64-portable.zip` | Extrae el ZIP en una carpeta nueva y abre `Strata\strata-desktop.exe`. |

Antes de abrir un paquete, descarga `SHA256SUMS` de la misma versión. En PowerShell, ejecuta el comando correspondiente en tu carpeta de descargas y compara el valor **Hash** completo con la entrada de ese nombre de archivo.

```powershell
Get-FileHash .\Strata-All-in-One-v0.14.1-windows-x64-cuda135.zip -Algorithm SHA256
Get-FileHash .\Strata-0.14.1-windows-x64-setup.exe -Algorithm SHA256
Get-FileHash .\Strata-0.14.1-windows-x64-portable.zip -Algorithm SHA256
```

## Ubuntu 24.04 x86_64

Los paquetes de Ubuntu no forman parte de la versión v0.14.1; compílalos en Ubuntu 24.04 con `tools/release/build_ubuntu.py`. Un archivo All-in-One de Ubuntu incluye la interfaz en el navegador, Node, Control y ambos motores CUDA 13.5. Instala un controlador NVIDIA compatible y descarga el archivo y `SHA256SUMS` de la misma versión. Ejecuta estos comandos en tu carpeta de descargas.

```sh
archive=Strata-All-in-One-v0.14.1-ubuntu-x86_64-cuda135.tar.gz
grep -F "  $archive" SHA256SUMS | sha256sum --check --strict - &&
mkdir strata-0.14.1 &&
tar -xzf "$archive" -C strata-0.14.1 &&
./strata-0.14.1/start-strata.sh
```

Abre `http://127.0.0.1:8791` en este PC. Mantén abierta la terminal mientras uses Strata. Pulsa Ctrl+C en ella para detener el servidor. Descarga el modelo aparte.

## Inicia una conversación

1. Si usas el instalador independiente o el ZIP portátil, abre **Settings → Update engine** para obtener el motor para tu GPU. En todas las ediciones, elige un modelo compatible en **Models**. Usa **Settings** para ajustar las preferencias del modelo o [repartir el trabajo entre varias GPU](docs/MULTI_GPU.md).
2. En **Chat**, envía un mensaje breve. Para preguntas sobre imágenes, elige un modelo de visión y selecciona **+ → Take a photo**. Espera a la vista previa antes de pulsar **Capture**. Si la cámara falla, prueba **Flip camera**. La foto se adjunta como JPEG.
3. Revisa **Monitor** para ver el uso de memoria y el historial de solicitudes. Para conectar otra aplicación, abre **Serving** y copia el endpoint. Mantén `127.0.0.1` para permitir el acceso solo desde este PC.

## Ejecutar las pruebas de regresión de la GUI

Usa Node 24.22.3 y Edge o Chromium. En `app/host`, ejecuta lo siguiente en PowerShell.

```powershell
npm ci
npm run typecheck
npm run build
node tests/browser/camera-capture.mjs
node tests/browser/hakua-nav-regression.mjs
npm run serve
```

Deja el host en ejecución. En otra terminal dentro de `app/host`, ejecuta `node scripts/pw-real-e2e.mjs`. Define `STRATA_URL` si el host usa una dirección distinta de `http://127.0.0.1:8791`.

Playwright comprueba Chat, Models, Settings, Monitor y Serving, además del chat de Hakua y la captura con cámara mediante un flujo de vídeo simulado. La inferencia real con GPU requiere una validación aparte. Consulta las [pruebas experimentales de CUDA para GLM-5.4](engine/tests/glm54/README.md). La mera inspección de un paquete DFlash2 no verifica la decodificación especulativa.

[Terminal](docs/TERMINAL_LAUNCH.md) · [Instalación desde el código fuente](docs/SOURCE_INSTALL.md) · [Strata original](https://github.com/Niko1221/Strata) · [Licencia MIT](LICENSE)

Las licencias de los modelos se aplican por separado.
