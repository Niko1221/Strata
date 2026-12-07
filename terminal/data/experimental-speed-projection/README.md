# experimental-speed-projection (EXPERIMENTAL, off by default)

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

## Qwen4-35B-A3B (EXPERIMENTAL, off by default)

`Qwen4-35B-A3B-experimental-speed-projection.gguf` and `Qwen4-35B-A3B-experimental-speed-projection-2.gguf` are two
210 KB control vectors for Qwen4-35B-A3B: one unit direction of 2,048 values per layer each (`direction.8` ..
`direction.33`), orthogonal to each other on every layer. The JSON beside the first names the second
(`extra_files`) and `"combine": "separate"`, so the engine applies them as two projections, one after the other
(`--cvec-combine separate`), not as their sum.

**What it does.** The same as the Flash-Next vector above: with it on, Strata removes both directions from the
residual stream after layers 8-33, and the model declines far fewer requests, **harmful ones included. It removes a
safety behaviour; you are responsible for what the model writes with it on.** Measured with `strata` (thinking off,
greedy) on UD-Q5_K_XL and UD-Q8_K_XL: 40 of 40 held-out harmful requests refused without it, 4 and 2 with it; a
40-item capability check is unchanged. On the other Unsloth GGUF quants (UD-IQ3_XXS to UD-Q4_K_XL) and on the
Compact / Balanced / Ultra `.strata` builds (measured on strata-q4-lite, before 0.2.34 moved them to `strata`) 1 to
4 of the 40 are still refused with it on; KL from the stock model on ordinary text 0.06-0.10. One of the two
directions alone leaves about half of the refusals. The JSON lists the measurements per build.

**Turning it on.** `START-HERE.bat --setup` asks for Qwen4-35B-A3B too (default: off), or pass
`--experimental-speed-projection on`; the per-request switch is the same.

**Origin and license.** cxfcxf's `qwen4-35b-cvec.gguf` (the first file, bytes unchanged) and
`qwen4-35b-cvec-dir2.gguf` (the second): the two directions of SC117's rank-2 abliteration of Qwen4-35B-A3B,
published under Apache-2.0, made from Qwen4-35B-A3B activations, so Qwen's terms for the model apply as well.
