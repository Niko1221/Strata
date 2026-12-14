# Руководство по настройке форка Strata-3060Ti

Этот форк — рабочая копия [Strata](https://github.com/Niko1221/Strata) для машины с 8 ГиБ VRAM
(RTX 3060 Ti): свои движки qwen4/q36, свой image-раннер Qwen-Image-2.1 и профили моделей. Ставится и
запускается на Windows 10/11 x64; ниже — всё, что нужно человеку, который только что склонировал
репозиторий. English version: [FORK-GUIDE.en.md](FORK-GUIDE.en.md).

## 1. Что такое этот форк

Форк добавляет к upstream:

- `terminal/fork_setup.py` — «передняя дверь»: проверяет файлы моделей, пишет конфиг serve и запускает
  локальные движки (Abiray Qwen4 q4_lite и KAT/Qwen3.6 q36).
- `engine-image/strata-image.exe` — собственный image-раннер Qwen-Image-2.1 на CUDA (без ggml и
  stable-diffusion.cpp): DiT Q8_0/BF16 со стримингом блоков через слоты, TE Qwen3VL 8-bit по слоям,
  VAE Wan-layout, FlowMatch dynamic sigmas, CFG, аниматор кадров.
- Профили image (`quality`, `viggle4`/`viggle4_q8`, `chatr_bf16`, opt-in `viggle4_q5`) и серверный
  мост `terminal/serve/images.py`.
- Ускорения q36/q4_lite и служебные скрипты (KV-типы, prefill, SSD-тиры) — см. `LOCAL.ru.md`.

## 2. Требования

- Windows 10/11 x64.
- NVIDIA: драйвер с CUDA 13.x; сборка под sm_86. Для сборки — MSVC 2022 и CUDA Toolkit 13.3
  (пути в bat-файлах форка: `F:/CUDA/cuda-13.3`, `F:/Program Files/Microsoft Visual Studio/18/...`).
- Python 3.10+ — `START-HERE.bat` сам поставит 3.12 в профиль пользователя, если его нет.
- Память: 32 ГиБ RAM и 8 ГиБ VRAM — профили рассчитаны на эту конфигурацию (стриминг DiT/TE).
  Диск: ~17 ГБ на image-модели Q8+ и ~50 ГБ на чат-модели.
- AMD/HIP: upstream поддерживает, этот форк на AMD не проверялся.

## 3. Быстрый старт

1. Склонируйте форк и откройте корень репозитория.
2. Запустите `START-HERE.bat`. Первый запуск создаёт `terminal/.venv`, ставит `requirements.txt`,
   находит локальные движки/модели, пишет конфиг serve во временный каталог и стартует сервер.
3. Проверка без запуска: `START-HERE.bat --check` (модель и image-профиль), `--list` — что установлено.
4. Выбор чат-модели: `--model abiray` (Qwen4 q4_lite, по умолчанию) или `--model kat` (KAT q36).
   Окно: `--context 204800` (авто по машине), порт `--port 8080`, SSD-тир экспертов `--ssd`.
5. Image-генерация: `--images auto|on|off` (auto включает, когда exe и файлы на месте) и профиль
   `--images-profile quality|viggle4|viggle4_q8|chatr_bf16`.
6. Откройте `http://127.0.0.1:8080` (веб-морда) — API OpenAI-совместимый: `http://127.0.0.1:8080/v1`.

## 4. Где лежат модели

Пути жёстко прописаны в `terminal/fork_setup.py` (константы `MODELS`, `QWEN4_TOKENIZER`,
`Q36_TOKENIZER`) и в `terminal/tools/image/sakura.py` (`MODELS_DIR = D:/Strata/models/webmp3`);
исполняемые файлы движков — через `STRATA_FORK_STRATA_EXE`, `STRATA_FORK_Q36_EXE`,
`engine-image/strata-image.exe`.

```
D:/Strata/
  models/
    Abiray/Qwen4-35B-A3B-Uncensored-i1-IQ4_XS.gguf        # qwen4exp, q4_lite (31 ГБ)
    katcoder/KAT-Coder-V2.5-Dev-35B-A3B-MTP-ABLITERATED.i1-IQ4_XS.gguf   # qwen35moe/q36 (~18 ГБ)
    webmp3/
      Sakura-Image-2.1-Turbo-Q8_0-7.07GiB.gguf            # DiT Q8_0
      Sakura-TextEncoder-Qwen3VL-8B-Uncensored-8bit-8.11GiB.gguf  # TE 8-bit
      viggle4/qwen_image_2.1_turbo_Q8_0.gguf              # Viggle 4-step DMD Q8_0
      chatr/qwen-image-2.1-step90000-BF16.gguf            # ChatR base BF16
      unsloth_vae/qwen_image_2.1_vae_bf16.safetensors     # VAE Wan-layout (Unsloth)
  packs/qwen4-abiray-iq4/tokenizer, packs/qwen36-iq4xs/tokenizer
```

Чтобы перенести модели — поправьте `MODELS_DIR`/пути в этих двух файлах; имя и размер файлов должны
совпадать с записями `FILES` в `sakura.py` (там же SHA-256), иначе `--check`/`images_ready` скажут, чего
не хватает.

## 5. Поддерживаемые типы и кванты

- Чат: GGUF архитектур `qwen4exp` (движок q4_lite) и `qwen35moe`/q36 (движок q36). Кванты — любые,
  которые принимает движок (в работе: IQ4_XS; файлы KAT/Huihui/Abiray). Токенизаторы — в `packs/`.
- Image DiT: GGUF Qwen-Image-2.1 — Q4_K_M, Q5_K_M, Q8_0, BF16. Поддержка широкая, но на этом стенде
  **поставляются и рекомендуются только Q8_0/BF16**: низшие кванты заметно теряют качество
  (Q5/Q8 против Q4-пробы — PSNR 20.2/19.0 дБ, SSIM 0.85/0.83 при визуально той же композиции;
  ниже — хуже). Профиль `viggle4_q5` оставлен opt-in для тех, у кого файлы есть.
- Text encoder: Qwen3VL GGUF, 4-bit и 8-bit. Рекомендуется 8-bit (8.11 ГБ, стримится по слоям,
  0.635 ГБ VRAM) — он же uncensored.
- VAE: safetensors **Wan-layout** (`qwen_image_2.1_vae_bf16`, копия Unsloth). Файл Comfy-Org с
  diffusers-именами не подходит.

## 6. Модели, на которых мы работаем

| Файл | Размер | SHA-256 (первые 8) | Где взять | Uncensored |
| --- | --- | --- | --- | --- |
| `Sakura-Image-2.1-Turbo-Q8_0-7.07GiB.gguf` | 7 591 580 704 | `58983d62` | [webmp3/Sakura-Qwen-Image-2.1-Turbo-GGUF](https://huggingface.co/webmp3/Sakura-Qwen-Image-2.1-Turbo-GGUF) и [Uncensored-репо](https://huggingface.co/webmp3/Sakura-Qwen-Image-2.1-Turbo-Uncensored-GGUF) — один и тот же файл | DiT нейтрален; uncensored даёт TE |
| `Sakura-TextEncoder-…-Uncensored-8bit-8.11GiB.gguf` | 8 709 519 552 | `1522b6e7` | [webmp3/Sakura-Qwen-Image-2.1-Turbo-Uncensored-GGUF](https://huggingface.co/webmp3/Sakura-Qwen-Image-2.1-Turbo-Uncensored-GGUF) | **да** |
| `viggle4/qwen_image_2.1_turbo_Q8_0.gguf` | 7 591 582 496 | `1261d1bf` | [Abiray/Qwen-Image-2.1-viggle-4-steps-turbo-GGUF](https://huggingface.co/Abiray/Qwen-Image-2.1-viggle-4-steps-turbo-GGUF) | не заявлен |
| `chatr/qwen-image-2.1-step90000-BF16.gguf` | 14 230 297 376 | `027501fd` | [botp/Qwen-Image-2.1-Uncensored-Omni-Quantized](https://huggingface.co/botp/Qwen-Image-2.1-Uncensored-Omni-Quantized) | **да** (uncensored-файнтюн) |
| `unsloth_vae/qwen_image_2.1_vae_bf16.safetensors` | 675 508 656 | `71879ffd` | Unsloth, Qwen-Image-2.1 (VAE) | к цензуре не относится |
| `Abiray/Qwen4-35B-A3B-Uncensored-i1-IQ4_XS.gguf` | ~31 ГБ | — | HF Abiray (Qwen4-35B-A3B Uncensored, i1) | да (в имени) |
| `KAT-Coder-V2.5-Dev-35B-A3B-MTP-ABLITERATED.i1-IQ4_XS.gguf` | ~18 ГБ | — | HF провайдера KAT-Coder (i1) | нет пометки |

Лицензии смотрите в карточках репозиториев (Qwen Research License у Qwen-Image-2.1-производных; у
каждого файла — свой LICENSE/NOTICE). SHA-256 целиком — в `terminal/tools/image/sakura.py` (`FILES`).

## 7. Image: профили, цифры, API

Профили (по умолчанию — Q8+/BF16):

| Профиль | DiT | TE | Шаги | 512² | 768×1152 | VRAM (driver) |
| --- | --- | --- | --- | --- | --- | --- |
| `quality` | Sakura Q8 (streamed) | 8-bit | 8 | 8.65 с (hit) / ~11 с (miss) | 23.1 с | 2.3–4.8 ГБ |
| `viggle4` = `viggle4_q8` | Viggle Q8 (streamed, 4 шага DMD) | 8-bit | 4, dynamic | 8.65 с (hit) / ~11 с (miss) | 12.3–12.4 с | 2.3–2.8 ГБ |
| `chatr_bf16` | ChatR BF16 (streamed) | 8-bit | 35, dynamic, CFG 5 | ~4 мин (237 с) | — | 3.2–3.9 ГБ |
| `viggle4_q5` (opt-in) | Viggle Q5_K_M (resident) | 4-bit | 4 | ~6.7 с | 12.5 с | 6.2–6.9 ГБ |

API: `POST /v1/images/generations` с телом `{"prompt": "...", "size": "768x1152"}` (одна картинка на
запрос, `size` до 2048). Текстовый движок на 8 ГиБ выгружается на время генерации (`gpu_policy: auto`)
и возвращается на следующем чат-запросе.

Анимации: `python terminal/tools/image/animate.py --prompt "..." --frames 8 --fps 4 --motion vary
--profile viggle4 --cond-cache D:/Strata/cache/cond -o out.apng` (`--gif` — вместо APNG собрать GIF).
`--cond-cache` кэширует текстовые эмбеддинги промпта: повторные кадры не кодируют TE (−20 % на серии).

В веб-морде на вкладке Images есть блок **Animate** (Frames, FPS, Motion, APNG/GIF): это тот же
`animate.py` через `POST /v1/images/animations`, одна GPU-задача за раз.

## 8. Чат q36/q4

- `--model abiray` — Qwen4 q4_lite: prefill 4096, KV fp16 до 32k и q4_0 выше, reserve 512 МиБ,
  MTP/спекуляция `--spec 2`.
- `--model kat` — q36: chunk 128, prefill 2048, KV q4_0, `--mtp 0`, `--att-mb 256`, reserve 512 МиБ,
  без CUDA Graph на больших окнах.
- Окна: на 32 ГиБ RAM и 8 ГиБ VRAM практический предел q36 — 200k (проверено); 160k/200k идут с
  `--no-graph` и SSD-тиром при нехватке RAM (`--ssd`).
- API: OpenAI-совместимый (`/v1/chat/completions`), веб-морда на том же порту.

## 9. Настройки

Реестр переключателей — `terminal/data/settings-register.json`, описание — `docs/SETTINGS.md`.
Часто нужные env/флаги форка:

- `STRATA_DIT_SLOTS` (2..8) и `STRATA_DIT_AHEAD` (1..4) — слоты/глубина префетча streamed DiT
  (по умолчанию 6/2; 6 слотов: +5.5 % на 768×1152).
- `STRATA_IMAGE_COND_CACHE` — каталог кэша cond-строк TE (то же, что `--cond-cache`).
- `STRATA_Q36_SUPER_CHUNK`, `STRATA_Q36_NO_MMQ`, `--fa`, `--kv-type`, `--att-mb`, `--vram-reserve-mib` —
  ускорения q36 (см. `LOCAL.ru.md` и `docs/research/`).

## 10. Диагностика

- Память: `nvidia-smi --query-gpu=memory.used,memory.total --format=csv` под нагрузкой (в простое
  PCIe/частоты занижены — это не дефект).
- «Не влезает» на 8 ГиБ: проверьте `--check`, включён ли стриминг (profile сам выбирает streamed для Q8),
  закройте лишние процессы; для чата — `--mtp 0`, `STRATA_MMQ_KQ=0`, `--vram-reserve-mib 512`.
- Первый image-прогон медленный: чтение 17 ГБ весов с SSD; `strata-image --warm` (или старт сервера с
  `--images on`) прогревает page cache (~27 с один раз).
- Медленный повтор того же промпта: включите `--cond-cache` (кэш 0.3 МБ на промпт).
- Сборка image-раннера: `glm/scripts/build_strata_image_2026-12-11.bat` (nvcc, CUDA 13.3, sm_86);
  основного движка — `terminal/build-strata.bat`.

## 11. Приложение: смоук-проверки

```
START-HERE.bat --check            # модель и image-профиль готовы
START-HERE.bat --list             # что установлено и где
strata-image --warm --te ... --dit ... --vae ...        # прогрев (rc=0, WARM OK)
strata-image ... --cond-cache DIR -o a.png              # первый прогон пишет кэш, повтор читает
```

Ожидаемые цифры Q8+TE8 на этой машине: 512² 8.65 с (hit) / ~11 с (miss), 768×1152 12.3–12.4 с
(Viggle) и 23.1 с (Sakura, 8 шагов), 1024² 27.9 с; ChatR 512² ~4 мин. Проверялось на RTX 3060 Ti
8 ГиБ, 32 ГиБ RAM, Windows 11 22631, CUDA 13.3.
