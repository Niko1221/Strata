# Data-parallel replicas

Data-parallel replicas let one PC answer several conversations at once. Enable them with `--replicas` or in the run
config. Each replica runs a full copy of the model on its own cards, and all replicas share one server address.

> **On this page:** [What replicas do](#what-replicas-do) · [Turning it on](#turning-it-on) ·
> [NVIDIA with AMD on one PC](#nvidia-with-amd-on-one-pc) · [How requests are routed](#how-requests-are-routed) ·
> [Memory and CPU cores](#memory-and-cpu-cores) · [Monitoring](#monitoring) · [Limits](#limits)

## What replicas do

A replica can use one card or a [layer split](MULTI_GPU.md) across several cards. Each replica runs independently, so
two replicas can answer two conversations at the same time.

The server keeps its one address, its one API and its one set of endpoints. A router in front of the engines spreads
requests over the replicas: different conversations go to different replicas at the same time, and one conversation's
turns go back to the same replica while it is the cheaper choice.

Replicas add throughput for several conversations. They do not make one request faster than the model runs on one card
group.

## Turning it on

In the run config (`strata-*.json`), merge one of these fields:

```json
{
  "gpu": [0, 1],
  "replicas": 2
}
```

A number cuts the `gpu` list into that many equal card groups (`[0, 1]` with `"replicas": 2` is one replica per card).
Named groups work too, and an entry may add its own `"env"` and `"args"`:

```json
{
  "replicas": [{"gpus": [0, 1]}, {"gpus": [2, 3]}]
}
```

Or on the command line: `python terminal/serve/server.py --config strata-example.json --replicas 2`. The startup line
names the cards each replica got. Each replica writes its own engine log (the config's log with `.r0`, `.r1` ... added).

In the Terminal, add `--gpu 0,1 --replicas 2` to a launch that uses two cards from the same engine family. From a
source checkout, `START-HERE.bat --gpus 0,1 --replicas 2` saves the choice for the selected model. Use `--replicas off`
to clear the choice. Two models, one per card, are covered in [MULTI_GPU.md](MULTI_GPU.md).
Split-serving and replicas are different features and cannot be combined in one config ([SPLIT_SERVE.md](SPLIT_SERVE.md)).

## NVIDIA with AMD on one PC

Set `"backend"` on a replica entry to select its engine family (`cuda`, `hip`, `sycl`, or `metal`). The names `nvidia`,
`amd`, and `intel` map to `cuda`, `hip`, and `sycl`. Each family must be supported on the host platform. This config
runs one replica on the first NVIDIA card and one on the first AMD card.

```json
{
  "exe": "component:strata-engine",
  "replicas": [
    {"gpus": [0], "backend": "cuda"},
    {"gpus": [0], "backend": "hip"}
  ]
}
```

From the Terminal or the Windows source checkout, quote the groups so the shell passes the pipe as part of the value.

```powershell
strata launch --family qwen4-35b-a3b --model UD-IQ4_XS --replicas "cuda:0|hip:0" --yes --no-tui
.\START-HERE.bat --% --replicas "cuda:0|hip:0" --yes
```

In PowerShell, `--%` passes the quoted pipe through to the batch file. In Command Prompt, omit `--%` and keep the quotes.
The batch file uses the model selected in that checkout. The Terminal saves the topology with a named launch preset
when you pass `--save-preset NAME`. Explicit groups supply the card selection, so leave out `--gpu` and `--gpu-roles`
(`--gpus` in source setup). Separate groups with `|` and the cards in each group with commas. An entry without a family
uses the primary engine. Omit `--backend` when `--replicas` names engine families.

**Each family numbers its own cards.** A CUDA entry's card `0` is the first NVIDIA card, numbered as `nvidia-smi`
numbers them. A HIP entry's card `0` is the first AMD card in HIP runtime order. Each card can appear in only one replica.
The server rejects duplicate assignments within a family at startup.

**Both engine packages must be installed.** Terminal launch can fetch missing standard packages, and
`strata update --backend amd` or `strata update --backend nvidia` can install them ahead of time. For a model with
its own engine component, such as Qwen4-35B-A3B, install that model's engine package for each family first.
Source setup checks for the required packages before compiling or downloading anything. The server resolves the engine
for every replica before starting any of them. Install a missing package with `strata update --backend <family>`.

An entry can override `"exe"` with a path or a `component:` reference. If the primary `"exe"` is a fixed local path,
each replica on a different family needs its own `"exe"`. The startup output names the GPU assignments.

## How requests are routed

The router estimates the cost of a request from the prompt tokens a replica would need to read again and the requests
it already has in flight. Each in-flight request adds a cost equivalent to 3,000 prompt tokens. A cached prefix can
make the previous replica cheaper for the conversation's next turn.

For replicas with different capacities or measured speeds, the router prefers a free slot. It uses measured prefill
rates once every live replica has reported one. Until then, measured decode rates can break ties between idle replicas.

A crashed replica can restart at most once a minute. Session state stays on the replica that handled the turn. If a
later turn goes to another replica, that replica processes any prompt prefix it does not have cached.

## Memory and CPU cores

**Host RAM.** Each engine normally keeps its own copy of the experts. On Linux and Windows, `"replica_shared_arena": true`
can let compatible engines share one copy. Strata logs why sharing is unavailable when known engine versions differ,
a `.strata` build uses `strata-q4-lite`, or engine settings prevent sharing.

**Graphics memory.** Each replica holds the model and its own session state on its card group.

**CPU cores.** On Linux, Strata assigns separate physical cores to each replica when it can. Set `"replica_cpus": false`
to let the replicas share cores.

## Monitoring

The Monitor and the web page show each card's readings. Mixed runs label cards by family, for example `GPU 0 CUDA` and
`GPU 0 HIP`. The PCIe bottleneck note identifies the slowest link by family and card number. `/v1/status` and `/metrics`
include a `replicas` list with each engine's family, reported version, VRAM, and running state.

## Limits

- The desktop app has no replica picker.
- The server runs one image reader (`strata-vision`). By default it uses the first replica entry's family and card
  selection. Put the family that supports pictures for your model first. The router handles image requests in the same
  way as text requests.
- Replicas on different engine families can give different answers to the same prompt.
- All replicas serve the same model. See [Multi-GPU](MULTI_GPU.md) to run different models on separate cards.
