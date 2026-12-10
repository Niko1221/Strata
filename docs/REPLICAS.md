# Data-parallel replicas

This page is for people who want several conversations answered at once on one PC: copies of the whole model, each on its
own cards, behind one address. It is opt-in. Nothing changes until the run config or the `--replicas` flag says otherwise.

> **On this page:** [What replicas do](#what-replicas-do) · [Turning it on](#turning-it-on) ·
> [NVIDIA with AMD on one PC](#nvidia-with-amd-on-one-pc) · [How requests are routed](#how-requests-are-routed) ·
> [Memory and CPU cores](#memory-and-cpu-cores) · [Limits](#limits)

## What replicas do

A layer split ([MULTI_GPU.md](MULTI_GPU.md)) cuts one model into pieces and every card works on the one pipeline; the
stages wait on each other. Replicas do the opposite: each replica holds the whole model on its own cards, and the
replicas run independent pipelines. A model that fits two cards runs as two whole copies better than as one split across
four cards, because nothing waits on another card.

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

One engine drives one make of card. An entry may name its own `"backend"` - an engine family (`cuda`, `hip`, `sycl`) or
a make (`nvidia`, `amd`, `intel`) - and that replica then runs that family's engine package beside the others. A PC with
an RTX 4070 Ti and an RX 7900 XTX can answer as two replicas:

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
uses the primary engine. `--backend` cannot be combined with a `--replicas` spec that names families: the spec names
each replica's family, and the launch refuses the pair.

**Each family numbers its own cards.** A CUDA entry's card `0` is the first NVIDIA card, numbered as `nvidia-smi`
numbers them; a HIP entry's card `0` is the first AMD card, numbered as the HIP runtime numbers them. The same number
can name a different physical card in two entries. A card cannot be in two replicas of its own family; the server
refuses at start and says which.

**Both engine packages must be installed.** Terminal launch can fetch missing standard packages, and
`strata update --backend amd` or `strata update --backend nvidia` can install them ahead of time. For a model with
its own engine component, such as Qwen4-35B-A3B, install that model's engine package for each family first.
Source startup checks before it compiles or downloads that every family the spec names has its engine package
installed, and names the missing one with the `strata update --backend <family>` hint. For a run config with a fixed
local engine executable, give each replica that
uses a different backend its own executable in the JSON config. The startup lines name the engine family and cards
assigned to each replica.

## How requests are routed

Each request goes to the replica with the lowest cost: the prompt tokens that replica would have to read again (it
holds the start of a conversation in its cache) plus 3000 tokens for every request already running there. A
conversation's next turn therefore goes back to its replica, until that replica is so much busier than another that
reading the prompt again is cheaper than waiting.

With replicas of different speeds - an NVIDIA card and an AMD card are that - the measured prefill rates price the
prompt cost, the measured decode rates break ties, and a replica with a free slot goes ahead of full ones. No setting
names the cards' speeds; the engines report them.

A replica that dies is started again, at most once a minute. Conversations have no hand-over between replicas: a turn
runs on the replica the router picked, and its state stays there.

## Memory and CPU cores

Host RAM: every engine keeps its own copy of the experts, so two replicas need two copies. `"replica_shared_arena":
true` (opt-in) backs all replicas' expert arenas with one shared memory object, so the experts are in RAM once; the
first engine to start reads them in and the others skip the read. Without it each replica's start reads its own copy.
The arena is refused, with a logged reason, when the replicas' engines are different versions or the model is a .strata
build: that engine does not take the flag.

Graphics memory: each replica holds the whole model plus its own session state, as one engine on one card group does.

CPU cores: on Linux the replicas get disjoint physical cores, so the engines' host threads do not compete.
`"replica_cpus": false` turns that off.

## Limits

- The desktop app has no replica picker.
- The Monitor, the web page, the stall detector and the free-VRAM guard read each replica's card with its own engine
  family, and label cards with their family when a run spans families (GPU 0 CUDA, GPU 0 HIP). The PCIe-bottleneck
  note names the slowest-link card by family and index, so on a mixed run it never points at an index two cards share.
- The image reader (`strata-vision`) is the server's own one process, whatever the number of replicas; it follows the
  FIRST replica entry's engine family and card, so order the entries so the family that can read pictures for the model
  comes first. A request with pictures goes through the same router as any other.
- The two engines can answer the same prompt differently. Builds for different card families are not bit-identical;
  that is expected, not a defect to report.
- No session hand-over between replicas (unlike split-serving, [SPLIT_SERVE.md](SPLIT_SERVE.md)): a conversation stays
  on the replica the router picked for it.
- Every replica serves the one configured model. Several different models on several cards is the app's feature
  ([MULTI_GPU.md](MULTI_GPU.md)).