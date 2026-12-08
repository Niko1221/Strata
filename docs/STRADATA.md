# Stradata: load a model from a folder and serve it, in the terminal

Stradata is a simpler front end for Strata's engines. One command, `stradata ui`, opens an in-terminal app that finds
your models in a folder, works out how to run them on your graphics cards, and serves them at
`http://<this machine>:8080/v1` (OpenAI and LM Studio compatible, pictures included).

It uses Strata's own engines and server (`serve/server.py`), so a model runs exactly as Strata runs it. It does not
replace the `strata` command; both can be installed side by side.

> **On this page:** [Install](#install) · [Your first model](#your-first-model) · [The app](#the-app) ·
> [How the cards are used](#how-the-cards-are-used) · [Speed](#speed-what-to-expect) · [The endpoint](#the-endpoint) ·
> [Settings](#settings) · [Commands](#commands) · [Troubleshooting](#troubleshooting)

## Install

Linux / Mac:

```sh
curl -fsSL --connect-timeout 15 --max-time 120 https://raw.githubusercontent.com/thisismynewfmail-ui/stradata/main/tools/packaging/install.sh -o install.sh && sh install.sh
```

Windows PowerShell:

```powershell
irm -TimeoutSec 120 https://raw.githubusercontent.com/thisismynewfmail-ui/stradata/main/tools/packaging/install.ps1 | iex
```

The installer does what Strata's installer does (the signed Strata Terminal, with its own Python, into
`~/.local/share/strata`), then installs Stradata into `~/.local/share/strata/stradata/app` and puts a `stradata`
command beside `strata` in `~/.local/bin`. No administrator rights are needed. `STRADATA_REF=<branch>` installs another
branch of this repository, `STRADATA_ONLY=1` updates Stradata alone.

Then:

```sh
stradata ui
```

The first time, press **i** to install the engine for your cards (Strata's signed engine package; for RX 6000 cards
on Linux it is the `rx6000` build for gfx1030 / gfx1031 / gfx1032).

## Your first model

Put each model in its own folder under `~/stradata/models` (the folder is a setting). For the abliterated Qwen4 Ultra
pack:

```
~/stradata/models/Qwen4-35B-A3B-Ultra-abliterated/
    Qwen4-35B-A3B-Ultra-abliterated.strata      the model (28.08 GB)
    Qwen4-35B-A3B-PLE-Q8_0.gguf                 the PLE table (21.76 GB; Q4 works too)
    Qwen4-35B-A3B-MTP.strata                    optional: the draft layer, faster answers (375 MB)
    Qwen4-35B-A3B-Vision.strata                 optional: picture reading (893 MB)
    tokenizer/tokenizer.json ...                optional: downloaded when missing
```

Press **r** (rescan) in the Models tab. The model appears with what it has and what it lacks. Press **d** to download
the missing small files (the tokenizer, the draft layer, the picture reader) from the model's Hugging Face repository,
then **l** to load it.

**Files are recognised by what is inside them, not by their names.** The pack above is a Qwen4 pack because its
header says so; the PLE table is the GGUF that holds the per-layer-embedding tensor. A renamed or community pack
(`...-abliterated.strata`) is paired with its PLE table like the official one. Before this, a renamed pack was found
while its PLE table was not, and the server started such a pack on the wrong engine path; both are fixed here
(`strata_control/qwen4_family.build_of_file` now knows a renamed tier).

A companion file is looked for in the model's folder, then in the folder above it (a PLE table in `~/stradata/models`
serves every pack there), then in Strata's own download folder.

## The app

```
 STRADATA  Qwen4-35B-A3B-Ultra-abliterated · ready · http://192.168.1.20:8080/v1 · up 01:02:03
 Models | Settings | Chat | Logs | System | Themes                │ State    ● READY / WORKING answering
                                                                   │ Endpoint http://192.168.1.20:8080/v1
  the models, each with its files, its plan (where every part of   │ Uptime   server, app
  the model goes on each card and in RAM), the sampling it uses    │ Decode   tok/s now, sparkline
                                                                   │ Prompt   prompt tok/s, first token
                                                                   │ Reading  prompt progress
                                                                   │ Tokens   generated / limit
                                                                   │ GPU0/1   memory, load, temperature, power
                                                                   │ RAM, CPU
                                                                   │ Streaming: the text being generated
                                                                   │ Events: loading stages, requests, warnings
```

| Tab | What it does |
| --- | --- |
| **Models** | The models in the folder, a 👁 mark for models that read pictures, the plan for this machine, Load (l), Unload (u), Download files (d), Rescan (r), Install engine (i) |
| **Settings** | Every setting, for all models or for the selected model only. Saved to `~/.config/stradata/settings.json` |
| **Chat** | A chat with the loaded model through the endpoint, with an optional picture file and a thinking-effort choice |
| **Logs** | The server's and the engines' logs, live |
| **System** | The cards (architecture, memory, PCIe link, screen attached), processor, memory, the engine and its features |
| **Themes** | Pick a theme (t cycles through them), or make your own colours and save them |

Loading shows its stages as the engines report them: the model header, the expert directory, the PLE table, the
context memory, the experts placed on the card and in RAM (with the engine's own numbers), the draft layer, ready.

Closing the app leaves the endpoint running (`stradata stop` ends it), unless "Stop the server when the app closes" is on.

## How the cards are used

`strata-q4-lite`, the engine of the `.strata` packs, runs on **one graphics card per process**. With two cards
Stradata runs **two replicas**: one engine per card, each with the whole model; the server sends each request to the
less busy card, and a conversation's next turn back to its card. One request runs on one card; two requests at once
run on two cards. The plan chooses this by itself (Settings, Graphics cards, "Use the cards as": auto) when the
cards match and the RAM holds what both need, and one engine on the best card otherwise.

What one card holds (the plan shows it per card):

| Part | Ultra pack, 64K context, int8 context memory |
| --- | --- |
| model trunk (everything but the routed experts) | about 2.9 GiB |
| context memory (65,536 tokens) | about 0.8 GiB |
| engine working memory | about 1 GiB |
| kept free for the draft layer (MTP) | about 1.5 GiB |
| routed experts, hottest first | the rest: about 9 GiB of the pack's 23.3 GiB on a 16 GB card |

The experts that do not fit stay in RAM, pinned, and the card reads them over PCIe. Each replica pins its own copy
(about 14 GiB each for Ultra on a 16 GB card), so the PLE table is shared by both through the page cache
(`--ple-io mmap`) and each engine gets a RAM budget (`--ram-budget-mib`). On 64 GB: about 28 GiB of experts +
20.3 GiB PLE table (Q8_0) + 6 GiB for the system ≈ 54 GiB. These two flags pass to the engine only when it is 0.1.75
or newer (the engine reads them; older ones would refuse them).

The memory numbers are estimates from the file sizes and the engine's own rules (`engine/src/q4lite/q4_mtp_reserve.hpp`);
the engine prints the real placement when it loads, and the Events panel shows that line.

## Speed: what to expect

**Nothing on this page is a measurement on RX 6800 cards.** Strata's RX 6000 engine package is built but, as its
release notes say, not tested on a real RX 6000 card, and no RX 6800 numbers for Qwen4-35B-A3B exist in this
repository. Read the live tok/s in the status panel.

What sets the decode speed of one answer is how many bytes are read per token and from where:

- **Experts on the card** are read at the card's memory speed (RX 6800: 512 GB/s).
- **Experts in RAM** are read over PCIe (4.0 x16: about 25 GB/s at best; a slot wired x4 or x8 is slower). With the
  Ultra pack on a 16 GB card about 60% of the experts live in RAM, so this, not the engine, limits one answer.
- **The draft layer (MTP)** checks several drafted tokens per step. On the cards it was measured on, a `.strata` pack
  decoded 1.08x to 1.12x faster on an RTX 3060, 1.35x on an RTX A6000 and 1.59x on a Radeon AI PRO R9700
  (`strata_control/qwen4_family.py`, STRATA_SPEC_ARGS). It is on by default when the MTP file is in the folder.

A rough upper bound for one answer on one RX 6800 with the Ultra pack is therefore well under 200 tokens per
second. Ways to more tokens per second, with what each costs:

| Change | Effect |
| --- | --- |
| Two requests at once (two replicas) | about twice the total tokens per second; each answer as fast as on one card |
| `Requests at once per engine` (batch slots) > 1 | more total tokens per second; each slot takes context memory from the experts, and the draft layer helps only while one slot is busy |
| A smaller pack (Balanced 22.6 GB, Compact 11.5 GB) | more or all experts on the card: much faster answers. Compact fits a 16 GB card whole |
| Thinking effort `off` | the answer starts at once (no thinking tokens) |
| Shorter context | a little more room for experts |
| `echo high \| sudo tee /sys/class/drm/cardN/device/power_dpm_force_performance_level` | the card stays at full clocks (the System tab shows the current profile) |

## The endpoint

| API | Address |
| --- | --- |
| OpenAI Chat Completions | `POST http://<machine>:8080/v1/chat/completions` |
| OpenAI models | `GET http://<machine>:8080/v1/models` |
| LM Studio REST | `GET /api/v0/models` (`"type": "vlm"` when the model reads pictures), `POST /api/v0/chat/completions` |
| Anthropic Messages | `POST http://<machine>:8080/v1/messages` |
| Server state | `GET /health`, `/status`, `/metrics` |

The model is listed under its tier name (`qwen4-35b-a3b-ultra`) and under the folder's name
(`Qwen4-35B-A3B-Ultra-abliterated`); a request may use either name (or any name). Text completion
(`/v1/completions`) and embeddings answer 501: this server offers chat completions.

```sh
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "Qwen4-35B-A3B-Ultra-abliterated",
  "messages": [{"role": "user", "content": [
    {"type": "text", "text": "What is in this picture?"},
    {"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}}]}]}'
```

**Chat template and sampling come from the model's own files.** The tokenizer folder the server reads is made from
the model's `tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja` and `generation_config.json` (Strata's
shipped copies of the published Qwen4 files stand in for the three small ones when the folder lacks them). For a GGUF
model the reader takes `tokenizer.chat_template` and the `general.sampling.*` keys. With "Sampling settings: model"
(the default) a Qwen4 request that sends no sampling gets the model's own values for its mode: thinking
temperature 1.0, top_p 0.95, top_k 20; no thinking 0.7, 0.8, 20 and presence penalty 1.5. If the model's
`generation_config.json` asks for other values, those are used. A request's own values always win.

The endpoint listens on every address of the machine by default (`0.0.0.0`). With no API key anyone who can reach the
port can use the model: set one in Settings, Endpoint, if the network is not yours alone.

## Settings

Every setting is on the Settings page, for all models or for the selected model only. The main ones:

| Setting | Default | |
| --- | --- | --- |
| Listen address / Port / API key | 0.0.0.0 / 8080 / none | the endpoint |
| Context length | 65,536 | 8K to 1M (1M needs engine 0.1.75+) |
| Context memory format | int8 | int8, fp16, k8v4, q4_0 (fp8 on NVIDIA) |
| Thinking effort | high | off, low, high, xhigh: the default for requests that name none |
| Read pictures / Picture reader on | auto / auto | auto puts the reader on the processor when the experts do not all fit the cards |
| Sampling settings | model | or custom: temperature, top_p, top_k, min_p, presence and repetition penalty |
| Use the cards as | auto | replicas or single; the cards to use; the main card for single |
| Requests at once per engine | 1 | batch slots |
| Graphics memory kept free | auto | 1024 MiB on a card with a screen, 512 otherwise |
| Draft layer (MTP) / Draft length | auto / 2 | |
| PLE table placement | auto | page cache for replicas or when locking is not allowed; else locked in RAM |
| RAM kept free | 6 GiB | |
| Theme, refresh, streamed text, stop on exit, load last model at start | | the app |
| Models folder | ~/stradata/models | |

## Commands

```sh
stradata ui                 # the app (also: stradata)
stradata models             # what is in the models folder
stradata plan [MODEL]       # how a model would run here, with the engine's arguments
stradata start [MODEL]      # serve in the background (--wait: until it is ready)
stradata serve [MODEL]      # serve in the foreground, Ctrl+C stops
stradata status             # what is served, where, how fast
stradata stop
stradata install-engine     # install or update the engine for this machine's cards
stradata fetch MODEL        # download missing companion files (--ple for the PLE table too)
stradata system             # cards, processor, memory, engine
stradata paths
```

## Troubleshooting

| Message | What to do |
| --- | --- |
| "the engine is not installed" | Press i, or run `stradata install-engine` |
| "port 8080 is already in use" | Another server (LM Studio, a `strata` server) holds the port: stop it, or set another port |
| "this account may lock only 8 MiB of RAM" (a note in the plan) | The PLE table is kept in the page cache instead. To lock it: add `<you> - memlock unlimited` to `/etc/security/limits.conf` and log in again |
| "missing the tokenizer" | Press d (13 MB download) |
| A load stops | The Logs tab and the Events panel show the engine's own reason; `~/.local/share/stradata/logs/` keeps the logs |
| Loading is slow the first time | The pack and the PLE table are read from the drive once; the next start reads them from the page cache when RAM allows |

Stradata's files: `terminal/stradata/` (the code), `terminal/bin/stradata` (the command), `terminal/serve/lmstudio.py`
(the LM Studio routes), `terminal/tests/terminal/test_stradata_*.py` (the tests).
