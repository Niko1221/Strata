# Hakua / Strata

> La versión de prueba para Windows `Strata-0.13.6a-windows-x64-setup.exe` aún no se ha publicado.

> **Release:** [v0.13.6b](https://github.com/zapabob/Strata/releases/tag/v0.13.6b) (Control) · [v0.13.6a](https://github.com/zapabob/Strata/releases/tag/v0.13.6a) · Detalles: [English](README.md) / [日本語](README.ja.md)

> **Hakua 0.13.0 se ha publicado como una versión manual de Windows x64 sin firma, y también el paquete todo en uno All-Engines 0.13.0a.**

[English](README.md) · [日本語](README.ja.md) · [Deutsch](README.de.md) · [Español](README.es.md) · [Français](README.fr.md) · [Polski](README.pl.md) · [Português (Brasil)](README.pt-BR.md) · [简体中文](README.zh-CN.md)

![Strata Hakua / はくあ v0.13.6 · Muse-Glimmer 30B MoE-4 · CUDA 13.5 · Multi-GPU](docs/assets/strata_hakua_v0_13_2_banner.png)

Hola, soy Hakua (はくあ), tu guía con orejas de gato en esta variante de Strata centrada en Windows. ¿Quieres conversar en local o conectar un asistente de programación? Empieza con un modelo que quepa en tu equipo.


### Novedades de v0.13.5 (Paridad oráculo del runner universal + reconstrucción de la engine unificada)
- **Runner GGUF universal nativo puro (C11 multi-ISA + C++20 + CUDA 13.5)**: Transformers Dense/MoE, QSA, Mamba-2 y **capas híbridas GDN (Gated DeltaNet)**, los 27 formatos de cuantización GGUF (I/K-quants mixtos GSQ-RCO, MXFP4, NVFP4, TQ1_0/TQ2_0) con **cero dependencias de llama.cpp**. Despacho ISA en tiempo de ejecución AVX-512 / AVX2+FMA+F16C / escalar, además de herramientas de oráculo `--dump-logits` / `--dump-hidden`.
- **Paridad de oráculo de logits con llama.cpp v1.2.0 lograda**: el híbrido Qwen3.5-2B (18 capas GDN + 6 de atención con puerta, Q8_0) alcanza **correlación 0,9998 con logits argmax idénticos** («The capital of France is» → « Paris»), Pythia-70m gptneox/Q2_K **correlación 1,00000**, y paridad ISA AVX2↔escalar con Jaccard top-100 de 1,000 en el mismo binario.
- **Corrección del flujo de capas post_attention_norm**: la norma post-atención ahora normaliza la suma residual (la entrada del FFN), según la semántica de llama.cpp / Strata-q36 — antes envolvía el delta del mixer, rompiendo toda arquitectura con post-norm (familia qwen35).
- **Engine unificada de 11 familias reconstruida desde el código**: `strata --families` informa `qwen4exp qwen35moe qwen35 nemochonk muse-glimmer deepseek41 ncx ling32 hy4 inkling2 ergo` — DeepSeek-V4.1 (dsv41) regresa al build CUDA 13.5 (`86;120a`).
- **Física medida de Muse-Glimmer Top-2**: el planificador Roofline reequilibra automáticamente el reparto de capas entre GPU (19/33 → 26/26 para 760+448 GB/s), alcanzando **45,5 tok/s de decodificación** con el router Top-2 con garantía de calidad — más allá del techo de ancho de banda dense 4/4 de ~37 tok/s.


## Windows x64 · solo instalación manual (sin firma)

**Hakua 0.13.0 está publicada.** La [versión v0.13.0](https://github.com/zapabob/Strata/releases/tag/v0.13.0) incluye el instalador de Windows x64 y `SHA256SUMS`; los paquetes All-Engines de la línea 0.12.7 están en [v0.12.7a](https://github.com/zapabob/Strata/releases/tag/v0.12.7a) y [v0.12.7b](https://github.com/zapabob/Strata/releases/tag/v0.12.7b), y el paquete todo en uno de 0.13.0 en [v0.13.0a](https://github.com/zapabob/Strata/releases/tag/v0.13.0a).

**Los paquetes todo en uno All-Engines están publicados.** v0.12.7a y v0.12.7b incluyen los ejecutables de motor con el runtime de CUDA 13.5; v0.13.0a es el todo en uno de 0.13.0 con el componente de motor 0.1.84, el instalador de escritorio y el ZIP portátil.

Lo que añade esta versión:

- **Un motor para todas las familias.** `strata.exe --families` imprime `qwen4exp qwen35moe nemochonk muse-glimmer`. NemoChonk y Muse-Glimmer se ejecutan dentro de este único motor; el ejecutable separado `strata-nemochonk` ya no existe.
- **Muse-Glimmer 1.5 30B.** Una familia nueva: 52 bloques, 6656 ocultos, 32 cabezas de consulta y 2 de KV con tamaño de cabeza 128, RoPE 500000, tres capas de ventana deslizante (ventana 2048) por cada capa de atención completa, y logits con límite suave. En el modelo de prueba pequeño, el forward de CUDA (C++20, CUDA 13.5) coincide con la referencia de CPU: peor diferencia relativa de logits 2.74e-09 en la RTX 5060 Ti (sm_120) y 2.79e-09 en la RTX 3080 (sm_86). Las matrices cuantizadas se mantienen en sus bloques GGUF mediante `iq_mmvq`: 0.00303 de peor diferencia relativa en el conjunto de prueba Q8_0/Q5_K, en ambas tarjetas. Un modelo Q4_K real de 15.69 GB se ejecutó en ambas tarjetas.
- **Modelos grandes en tarjetas más pequeñas.** Muse-Glimmer y NemoChonk reparten los pesos entre VRAM, RAM fijada, RAM y un archivo de desbordamiento en NVMe. `--print-placement` muestra la tabla de decisión: matrices, bytes, coste por GiB y milisegundos modelados por token para cada nivel. El planificador de NemoChonk también valora un carril de CPU. Los precios vienen de costes medidos por nivel: 25 GB/s por PCIe, 6 GB/s para una lectura secuencial de NVMe, y un carril de expertos de CPU que se midió esperando 19.1 s por token mientras corrían las copias.
- **Un planificador de primera carga.** El planificador de mochila compartido elige una colocación una vez y la guarda en `knapsack_profile.bin` junto al modelo. Las cargas posteriores la leen; `STRATA_KNAPSACK_REFRESH=1` la recalcula.
- **Pesos MXFP4.** Los kernels CUDA de cuantización leen el tipo 39 de ggml (MXFP4), con una ruta de software para tarjetas RTX 30. La prueba de paridad encontró 0 valores incorrectos en la RTX 5060 Ti y en la RTX 3080, y la desquantización es bit a bit exacta para los 256 bytes de exponente E8M0.
- **Herramientas para archivos de modelos.** Los divisores GGUF en streaming cortan archivos DSV41 en partes trunk, Engram y MTP (se pueden reanudar) y archivos NemoChonk en partes dense, experts, shared, MTP y DFlash2; `--delete-consumed` elimina un fragmento cuando todos sus bytes están escritos. Un expertificador denso-a-MoE exacto convierte los bloques feed-forward de un GGUF denso en pilas de expertos para la colocación.
- **Encontrar modelos.** `strata models remote` y el diálogo "Browse HF Hub" de la pantalla Models enumeran repositorios GGUF de Hugging Face que el motor puede ejecutar. No se descarga nada; la lista se guarda en caché.

También en esta línea:

- Control 0.8.2 con hakua-memory 0.5.1, la última versión de PyPI (los ámbitos de Memory45 y el esquema Ebbinghaus que lee el arnés no han cambiado desde 0.4.0).
- Irodori TTS para Windows v0.2.0, compilado desde el código fuente en `208be31a` con clang 22.1.8 (el worker responde al protocolo JSONL 4).
- El planificador certificado de KV en `strata::plan`: un plan solo se acepta cuando `2 * joint bound` está por debajo del margen observado en la tabla recalculada (las hipótesis de las demostraciones Lean `KVReload`). La ruta de producción de Qwen4 sigue obteniendo cada página seleccionada.
- Enrutamiento opcional de 16 expertos desde `research/moe-routing`: `moe_topk_select` y `moe_topk_denom` en la configuración del modelo seleccionan más expertos y pueden dividir entre los primeros N. El valor predeterminado sigue siendo 8 seleccionados, divididos entre 8.
- Un motor de Windows CUDA 13.5 compilado sin ggml. llama.cpp se usa solo como oráculo externo en las pruebas; nunca se enlaza ni se copia en el motor. Cubre de `sm_70` a `sm_121`: `sm_70`, `sm_86`, `sm_120` y `sm_121` tienen tablas de conmutación predeterminadas medidas propias, y este motor de Windows está compilado para `sm_86` y `sm_120`. En el barrido PQ2 (9 disposiciones, 8 repeticiones cada una, prueba exacta de rangos con signo de Wilcoxon con corrección de Holm), la mejor disposición `2x8x1` tardó 98.9 us en la RTX 5060 Ti frente a 214.7 us de la predeterminada `4x4x1`, y 91.0 us frente a 114.0 us en la RTX 3080 (p = 0.0078); se excluyeron cuatro disposiciones no válidas.
- Volta (V100): CUDA 12 es el motor oficial. CUDA 13.5 solo funciona con la solución alternativa de la comunidad `volta-forever`, que no tiene soporte (un informe de usuario, no reproducido de forma independiente).

0.13.0 es una versión manual: las actualizaciones llegan desde su página de versión, no desde un canal de actualización automática. La [guía de instalación de Hakua](docs/HAKUA_INSTALL.md) todavía describe versiones anteriores.

Antes de instalar:

1. Usa solo el instalador de Windows x64 o el ZIP portátil de Hakua 0.13.0. En PowerShell, sustituye el nombre de archivo de ejemplo en `Get-FileHash -Algorithm SHA256 -LiteralPath '.\installer.exe'`. Compara el SHA-256 completo con el valor publicado por Hakua para ese archivo. Detente si el valor falta o no coincide.
2. Un hash coincidente no identifica al editor. El instalador no tiene firma Authenticode. Si Microsoft Defender SmartScreen te avisa, detente y verifica el origen. No eludas el aviso.
3. Termina las solicitudes activas, cierra Strata desde la bandeja del sistema y detén los servidores incluidos. Haz una copia de seguridad de la configuración y del historial de chat fuera de la carpeta de instalación antes de actualizar manualmente.

Descarga los pesos de los modelos por separado. Los instaladores del proyecto original para Windows, Linux y macOS son de Strata 0.2.34, no de Hakua.

## ¿Aplicación o terminal?

[Hakua · Windows x64](docs/HAKUA_INSTALL.md) · [Proyecto original · Strata 0.2.34](docs/INSTALL.md)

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

La ilustración es de 0.12.6. Esa versión describía CUDA 13.5 y el streaming de Engram Q8_0 de DeepSeek. El gráfico de dos GPU de abajo solo cubre Qwen4. Ninguno de los dos demuestra velocidad ni compatibilidad de hardware para esta línea de versiones.

[Qwen4 · 2 GPU · **0.11.21**](docs/images/qwen4-v01121-2gpu-benchmark.jpg) · [Hakua](docs/HAKUA_RELEASE.md)

## Ayuda y código fuente

Mantén el servidor en 127.0.0.1 para clientes locales de OpenAI o Anthropic. Las licencias de los modelos son aparte.

[Terminal](docs/TERMINAL_LAUNCH.md) · [FAQ](docs/TROUBLESHOOTING.md) · [Strata](docs/SOURCE_INSTALL.md) · [MIT](LICENSE)
