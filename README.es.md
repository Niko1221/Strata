# Hakua / Strata 0.13.0

> **Hakua 0.13.0 se ha publicado como una versión manual de Windows x64 sin firma, y también el paquete todo en uno All-Engines 0.13.0a.**

[English](README.md) · [日本語](README.ja.md) · [Deutsch](README.de.md) · [Español](README.es.md) · [Français](README.fr.md) · [Polski](README.pl.md) · [Português (Brasil)](README.pt-BR.md) · [简体中文](README.zh-CN.md)

![Hakua / はくあ · 0.12.6](docs/assets/strata_hakua_v0_12_6_banner.jpg)

Hola, soy Hakua (はくあ), tu guía con orejas de gato en esta variante de Strata centrada en Windows. ¿Quieres conversar en local o conectar un asistente de programación? Empieza con un modelo que quepa en tu equipo.

## Windows x64 · solo instalación manual (sin firma)

**Hakua 0.13.0 está publicada.** La [versión v0.13.0](https://github.com/zapabob/Strata/releases/tag/v0.13.0) incluye el instalador de Windows x64 y `SHA256SUMS`; los paquetes All-Engines de la línea 0.12.7 están en [v0.12.7a](https://github.com/zapabob/Strata/releases/tag/v0.12.7a) y [v0.12.7b](https://github.com/zapabob/Strata/releases/tag/v0.12.7b), y el paquete todo en uno de 0.13.0 en [v0.13.0a](https://github.com/zapabob/Strata/releases/tag/v0.13.0a).

**Los paquetes todo en uno All-Engines están publicados.** v0.12.7a y v0.12.7b incluyen los ocho ejecutables de motor (`strata`, `strata-q36`, `strata-hy4`, `strata-ling32`, `strata-inkling`, `strata-dsv41`, `strata_q38`, `strata-ergo`) con el runtime de CUDA 13.5; v0.13.0a es el todo en uno de 0.13.0 con el componente de motor 0.1.84, el instalador de escritorio y el ZIP portátil.

Lo que incluye esta línea de versiones:

- Control 0.8.2 con hakua-memory 0.5.1, la última versión de PyPI (los ámbitos de Memory45 y el esquema Ebbinghaus que lee el arnés no han cambiado desde 0.4.0).
- Irodori TTS para Windows v0.2.0, compilado desde el código fuente en `208be31a` con clang 22.1.8 (el worker responde al protocolo JSONL 4).
- Un planificador certificado de KV nativo en `strata::plan`: los planes enteros solo se aceptan cuando `2 * joint bound` está por debajo del margen observado en la tabla recalculada (las hipótesis de las demostraciones Lean `KVReload`). La ruta de producción de Qwen4 sigue obteniendo cada página seleccionada.
- Enrutamiento opcional de 16 expertos desde `research/moe-routing`: `moe_topk_select` y `moe_topk_denom` en la configuración del modelo seleccionan más expertos y pueden dividir entre los primeros N. El valor predeterminado sigue siendo 8 seleccionados, divididos entre 8.
- Un motor de Windows CUDA 13.5 compilado sin ggml. llama.cpp se usa solo como oráculo externo en las pruebas; nunca se enlaza ni se copia en el motor.
- Cobertura CUDA de `sm_70` a `sm_121`. La verificación varía según la generación: `sm_70`, `sm_86`, `sm_120` y `sm_121` tienen tablas de conmutación predeterminadas medidas propias, mientras que otras generaciones usan la ruta compartida con muchas menos mediciones. El motor de Windows de esta versión está compilado para `sm_86` y `sm_120`.
- Un barrido de kernels PQ2 (`engine/tests/pq2_sweep.py`, 9 disposiciones, 8 repeticiones cada una, prueba exacta de rangos con signo de Wilcoxon con corrección de Holm). En la RTX 5060 Ti, la mejor disposición, `2x8x1`, tardó 98.9 us frente a 214.7 us de la predeterminada `4x4x1`. En la RTX 3080, la disposición ajustada tardó 91.0 us frente a 114.0 us (p = 0.0078). Se excluyeron cuatro disposiciones no válidas.
- Volta (V100): CUDA 12 es el motor oficial. CUDA 13.5 solo funciona con la solución alternativa de la comunidad `volta-forever`, que no tiene soporte (un informe de usuario, no reproducido de forma independiente).

0.13.0 es una versión manual: las actualizaciones llegan desde su página de versión, no desde un canal de actualización automática. La [guía de instalación de Hakua](docs/HAKUA_INSTALL.md) todavía describe versiones anteriores.

Antes de instalar:

1. Usa solo el instalador de Windows x64 o el ZIP portátil de Hakua 0.13.0. En PowerShell, sustituye el nombre de archivo de ejemplo en `Get-FileHash -Algorithm SHA256 -LiteralPath '.\installer.exe'`. Compara el SHA-256 completo con el valor publicado por Hakua para ese archivo. Detente si el valor falta o no coincide.
2. Un hash coincidente no identifica al editor. El instalador no tiene firma Authenticode. Si Microsoft Defender SmartScreen te avisa, detente y verifica el origen. No eludas el aviso.
3. Termina las solicitudes activas, cierra Strata desde la bandeja del sistema y detén los servidores incluidos. Haz una copia de seguridad de la configuración y del historial de chat fuera de la carpeta de instalación antes de actualizar manualmente.

Descarga los pesos de los modelos por separado. Los instaladores originales para Windows, Linux y macOS son de Strata 0.2.32, no de Hakua.

## ¿Aplicación o terminal?


[Hakua · Windows x64](docs/HAKUA_INSTALL.md) · [Proyecto original · Strata 0.2.32](docs/INSTALL.md)

Con Strata Terminal instalado, revisa el plan antes de descargar nada. Comprueba la GPU, el espacio libre en disco y el tamaño del contexto. El último comando enumera las conexiones de clientes; no inicia un servidor.

```sh
strata launch --plan --family qwen --model q2_0
strata connect
```

## Modelos y memoria

- [Proyecto original](docs/MODELS.md): Qwen3.8-Flash-Next · Qwen3.6-35B-A3B
- [GGUF](docs/AI_REFERENCE.md): ISTA-DASLab → Unsloth → Gyro

Elige un paquete compatible. Para archivos GGUF locales, comprueba el motor además del formato del archivo. Hakua separa el permiso para leer notas del permiso para guardar un resumen en cada turno. Deja ambos desactivados para una prueba privada.

[BasinKV](docs/BASINKV.md) · [Multi-GPU](docs/MULTI_GPU.md)

## Resultados anteriores

La ilustración es de 0.12.6. Esa versión describía CUDA 13.5 y la transmisión Engram Q8_0 de DeepSeek. La gráfica con dos GPU que aparece abajo solo corresponde a Qwen4. Ninguna de las dos demuestra velocidad ni compatibilidad de hardware para esta línea de versiones.

[Qwen4 · 2 GPU · **0.11.21**](docs/images/qwen4-v01121-2gpu-benchmark.jpg) · [Hakua](docs/HAKUA_RELEASE.md)

## Ayuda y código fuente

Para clientes locales compatibles con OpenAI o Anthropic, limita el servidor a 127.0.0.1. Cada modelo tiene su propia licencia.

[Terminal](docs/TERMINAL_LAUNCH.md) · [FAQ](docs/TROUBLESHOOTING.md) · [Strata](docs/SOURCE_INSTALL.md) · [MIT](LICENSE)
