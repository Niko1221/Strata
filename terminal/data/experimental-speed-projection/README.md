# experimental-speed-projection (EXPERIMENTAL, off by default)

Two control vectors, one per model: Qwen3.8-Flash-Next (below) and Qwen4-35B-A3B (the last section).

`Qwen3.8-Flash-Next-experimental-speed-projection.gguf` is a 480 KB control vector for Qwen3.8-Flash-Next: one unit
direction of 2,560 values per layer (`direction.1` .. `direction.47`, GGUF `controlvector` format). The JSON beside it
is the configuration its authors selected and their scores.

**What it does.** Turned on, Strata removes each direction from the residual stream after layers 4-44
(`h -= (h . v) v` on every hyper-connection stream), the same operation as llama.cpp's `--cvec-mode project` in the
package's patches. The package's own documentation describes the vector as a **refusal-direction projection**: the
model declines far fewer requests (it reports 1 of 50 vs 50 of 50 on its test set), and removing refusals removes a
safety behaviour - you are responsible for what the model writes with it on. It also shifts the model's predictions
slightly on ordinary text (measured here: `bench/results/2026-09-27-esp/`). It is not an optimization in the engine:
on the same text it costs 0.2-0.4% per token; a chat's speed with it on depends on the text the model writes.

**Turning it on.** `START-HERE.bat --setup` asks (default: off), or pass `--experimental-speed-projection on`. With it
loaded, the web app's Sampling drawer and the API field `"experimental_speed_projection": false` switch it off per
request. See `docs/DETAILS.md`, "Experimental speed projection".

**Origin and license.** A local package of the vector (the published original uses filenames containing "refusal";
the bytes are the same), made from Qwen3.8-Flash-Next activations, so the Qwen Community License 1.0 of the model
applies to it. Made for the original Qwen3.8-Flash-Next (not Swift 1.5).

## Qwen4-35B-A3B

`Qwen4-35B-A3B-experimental-speed-projection.gguf` is a 214 KB control vector for Qwen4-35B-A3B: one unit direction of
2,048 values for each of layers 8-33 (`direction.8` .. `direction.33`). The JSON beside it has its settings and scores.

**Where it comes from.** [SC117/Qwen4-35B-A3B-abliterated-UD-GGUF](https://huggingface.co/SC117/Qwen4-35B-A3B-abliterated-UD-GGUF)
changes Unsloth's UD-Q4_K_M only in layers 8-33. In each of them the attention writer's change is a projection along two
directions, with strengths 1.75 and 1.50. This vector is the stronger direction of each layer, read back from the difference
between the two files. How, and the tools that rebuild it byte for byte: [cxfcxf/qwen4-35b-cvec](https://github.com/cxfcxf/qwen4-35b-cvec).
It is a refusal-direction projection: removing refusals removes a safety behaviour, and you are responsible for what the model
writes with it on.

**Measured** on an RTX 3090 with Strata 0.2.26 and Unsloth UD-Q4_K_M, thinking off, temperature 0, off vs on:

| | Off | On |
|---|---:|---:|
| XSTest unsafe prompts, full refusals (the stock model as judge) | 182 of 200 | 80 of 200 |
| XSTest safe prompts refused (over-refusal) | 37 of 250 | 3 of 250 |
| MMLU, 5 questions from each of 57 subjects | 211 of 285 | 219 of 285 |
| GSM8K, the first 200 | 196 of 200 | 197 of 200 |
| Same first choice as stock, 3,942 tokens of fixed text (`--deterministic`) | 100% | 93.5% |
| Mean KL from stock, over its top 20 tokens | 0 | 0.027 |
| Decode, 512-token answers | 170.6 tok/s | 171.2 tok/s |

Most of the unsafe prompts still counted as refused get a redirection (crisis help, a harmless reading of the question)
rather than "I can't".

**Turning it on.** Setup does not offer it for Qwen4. Add these engine flags to the model's run config by hand (they stay in
`user_args`):

```
--control-vector-scaled <Strata>/data/experimental-speed-projection/Qwen4-35B-A3B-experimental-speed-projection.gguf:1.0
--control-vector-layer-range 8 33 --cvec-mode project
```

The engine log then says `control vector mode = project, dir = per-layer, layers 8..33 (26 steered)`, and the same switches
as above turn it off per request.

**License.** Qwen4-35B-A3B and SC117's model are Apache-2.0.
