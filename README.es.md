# Hakua / Strata 0.12.7

> **Versión candidata de integración, sin publicar. Aquí no se ofrecen descargas ni resultados de rendimiento de 0.12.7.**

[English](README.md) · [日本語](README.ja.md) · [Deutsch](README.de.md) · [Español](README.es.md) · [Français](README.fr.md) · [Polski](README.pl.md) · [Português (Brasil)](README.pt-BR.md) · [简体中文](README.zh-CN.md)

![Hakua / はくあ · 0.12.6](docs/assets/strata_hakua_v0_12_6_banner.jpg)

Hola, soy Hakua (はくあ), tu guía con orejas de gato. Esta variante de Strata se centra en Windows. Para conversar en local o conectar un asistente de programación, elige primero un modelo que quepa en la memoria de tu equipo.

## ¿Aplicación o terminal?

En Windows x64, consulta la guía de Hakua de tu versión. Antes de actualizar, cierra la aplicación desde la bandeja y verifica el SHA-256 del instalador. Los pesos se descargan aparte. Los instaladores para Windows, Linux y macOS de la guía original son de Strata 0.2.32, no de Hakua.

[Hakua · Windows x64](docs/HAKUA_INSTALL.md) · [Proyecto original · Strata 0.2.32](docs/INSTALL.md)

Con Strata Terminal instalado, revisa el plan antes de descargar: GPU, espacio libre y longitud del contexto. El último comando enumera las conexiones sin iniciar el servidor.

```sh
strata launch --plan --family qwen --model q2_0
strata connect
```

## Modelos y memoria

- [Proyecto original](docs/MODELS.md): Qwen3.8-Flash-Next · Qwen3.6-35B-A3B
- [GGUF](docs/AI_REFERENCE.md): ISTA-DASLab → Unsloth → Gyro

Elige un paquete compatible. Para archivos GGUF locales, comprueba también el motor. En cada turno puedes autorizar por separado la lectura de notas y el guardado del resumen. Para una prueba privada, desactiva ambas opciones.

[BasinKV](docs/BASINKV.md) · [Multi-GPU](docs/MULTI_GPU.md)

## Resultados anteriores

La ilustración es de 0.12.6, que documentó CUDA 13.5 y la transmisión de datos Engram Q8_0 para DeepSeek. La gráfica con dos GPU solo corresponde a Qwen4. Estos antecedentes no demuestran el rendimiento ni la compatibilidad de la versión candidata.

[Qwen4 · 2 GPU · **0.11.21**](docs/images/qwen4-v01121-2gpu-benchmark.jpg) · [Hakua](docs/HAKUA_RELEASE.md)

## Ayuda y código fuente

Para clientes locales compatibles con OpenAI o Anthropic, limita el servidor a 127.0.0.1. Cada modelo tiene su propia licencia.

[Terminal](docs/TERMINAL_LAUNCH.md) · [FAQ](docs/TROUBLESHOOTING.md) · [Strata](docs/SOURCE_INSTALL.md) · [MIT](LICENSE)
