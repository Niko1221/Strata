# Unified Glimmer on RX 6900 XT at 131072 positions

December 20, 2026. Q4_K target, Q8 KV. **Long context remains unverified.**
131072 is the configured capacity. Neither 32768-token retrieval attempt
finished. Plain HIP and DFlash each matched 200/200 saved greedy IDs.
The unscaled DFlash selector was faster on all four extended prompts.

## Revisions

- Original engine at `37aeb791b79c498f293f2dd798664ad8bea98a25`.
- The guard-only build used the original engine with the BF16 dispatch condition from
  `9fd1af41586114cbd6f8a36a1f2aae1bd2613492`. That commit also adds
  a comment and the saved-ID regression. This is the unscaled control.
- The local scaled experiment `e569256e2f819ba3c53066a34e0e27083d161eb8`
  was replaced before publication. To reproduce its engine, apply
  [selector-experiment.patch](selector-experiment.patch) to 9fd1af415.
  Its fresh Release build passed 4 Glimmer CTests and 45 Muse Python tests.
  It supplied the 33-request replay, extra vision answer and both prefill
  attempts. The assistant was disabled for plain measurements and retrieval.
- The subsequent protocol fix `067194bfc7cfebb82a297b6aaf5ae9d00916f57a`
  retains the unscaled selector. Its gfx1030 Release build passed 5 Glimmer
  CTests and 45 Muse Python tests. The new DONE test also round-tripped
  through the Python parser with 7 accepted, 11 offered and 19 reused.
  No GPU run followed that fix.

## Draft behavior

| Four proposed tokens per round | Code | Prose | ATEM tool | Total accepted / proposed |
| --- | ---: | ---: | ---: | ---: |
| Original | 47/61 | 45/72 | 57/57 | 149/190 |
| BF16 guard alone | 47/61 | 45/72 | 57/57 | 149/190 |
| Guard plus selector scaling and softcap | 44/74 | 44/79 | 57/57 | 145/210 |

The HIP loader requires Q4_K attention-output, FFN-down and tap projections
in this pack. Only convolution and selector projections dispatch the
specialized BF16 kernel, always at width 6656 and 16 rows. Guarding those
dimensions did not change these results. Applying the target scale and
softcap before adding selector transition scores **reduced** acceptance.
All rows matched the saved IDs. This is a small regression set.

## Streaming HTTP decode

All 33 requests on the scaled build passed the client's checks, including
stream completion, expected image words and the Seattle tool call, with
no tool execution. 28 matched the recorded output length and 27 matched
the full reasoning, answer and tool digest. For short text requests a
successful client check can include reasoning alone.

All 25 guard-only requests matched the scaled-build response digests.
The extended cases below use the reported decode rate in tokens/s. DFlash
columns for the two new builds give accepted/proposed counts in parentheses.
Run 14 is plain. Runs 15 and 16 use the assistant.

| Prompt | Temp | Output old / new | Old plain | New plain | Old DFlash | Guard only | Guard + scaling |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Code | 0 | 160 / 160 | 12.5 | 12.5 | 26.6 | 26.6 (115/178) | 23.9 (110/198) |
| Prose | 0 | 117 / 117 | 12.5 | 12.5 | 25.6 | 25.7 (83/136) | 19.9 (73/176) |
| Code | 0.7 | 160 / 160 | 12.5 | 12.5 | 35.0 | 35.0 (126/135) | 24.9 (112/188) |
| Prose | 0.7 | 119 / 107 | 12.5 | 12.5 | 24.1 | 24.9 (75/128) | 20.5 (68/156) |

The new plain run used the scaled build without an assistant. For these
four cases both DFlash replays gave the same rounded rates and counts in
runs 15 and 16. The unscaled control was faster on all four. Sampled prose
ended earlier in the new engine at the same cap. The 24.9 versus 24.1
comparison has different output lengths. Image recall used 22 versus
21 tokens. The other digest difference was short sampled prose in run 15.
These are short desktop runs without confidence intervals.

## Vision and retrieval

With the scaled build, the [extra vision probe](vision.jsonl) returned
**red circle** and stopped naturally after 71 of 256 available tokens
(including 60 reasoning tokens). The server reported 159 prompt tokens.
The streaming red, blue and image recall checks also passed on both builds.
This is a synthetic shape check only.

The test machine reset twice during sustained paced prefill that day.
The earlier reset was outside this series. At 90% duty the guard stopped
the first retrieval attempt at 105 °C junction, after [4736 positions](prefill-90.log).
The 55% retry ended in a reset with [16128 positions saved](prefill-55.log) and a 98 °C peak in the surviving samples.
No build ran during either attempt. Logs can lose their final samples on a
reset. The cause is unknown. No retrieval answer or full-window result
was obtained.

## Reproduction

Tested on one RX 6900 XT 16 GiB (gfx1030), Ryzen 9 5900X and 64 GiB RAM,
CachyOS 7.3.9-1-cachyos, TheRock rocm-sdk-core 7.13.0a20260515.
Desktop active, one model at a time. Model files from
[meta-models/Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/tree/916bf4e6737f6e99751310a7d4c569f21da516aa).
All three local file hashes matched [SHA256SUMS](SHA256SUMS).

Configure HIP for the installed ROCm SDK. From the repository root, with a
fresh build directory and an idle GPU, use

```sh
cmake -G Ninja -S engine -B build-gfx1030 -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF -DCMAKE_HIP_ARCHITECTURES=gfx1030 \
  -DSTRATA_GEOMETRY=q4_lite -DSTRATA_BUILD_GLIMMER=ON -DSTRATA_MUSE_CPU_FFN=ON \
  -DSTRATA_BUILD_TESTS=ON
cmake --build build-gfx1030 -j8 --target strata-glimmer glimmer_sampling_test \
  glimmer_prefix_test glimmer_tier_test glimmer_cpu_ffn_test glimmer_protocol_test
ctest --test-dir build-gfx1030 -R '^glimmer_' --output-on-failure
python -m unittest discover -s terminal/serve -p 'test_muse*.py'
```

Use a terminal Python installation with Pillow. Set MODEL, DRAFT and MMPROJ
to the three absolute paths. For GPU tests use a bounded session with
temperature monitoring. The runs here sampled amdgpu edge, junction and
memory sensors every 250 ms and stopped the test process group at 105 °C
junction. [Draft checks](a2-thermal.csv), [HTTP and first prefill](b-thermal.csv)
and [retry](retrieval-thermal.csv) report maxima
per 40 consecutive samples. No concurrent build.

For builds before 067194bfc, omit `glimmer_protocol_test`.

### Draft checks

```sh
export MUSE_HOST_EMBED=1 MUSE_HIP_Q4=1 OMP_NUM_THREADS=12
BIN="$PWD/build-gfx1030/strata-glimmer"
python engine/tests/muse_rdna2/greedy.py "$BIN" "$MODEL" "$DRAFT"
```

[Saved prompts, token IDs and expected counts](../../../engine/tests/muse_rdna2/greedy.json)
are specific to the unscaled selector, pack and configuration. Use the
test and executable from the same revision. The scaled experiment had
separate expected counters, preserved in draft.jsonl. The regression sends three
uncached requests with ignore_eos=1, four tier slots, 38 hot layers, chunk
128, capacity 131072 and Q8 KV. Use four proposals per round for DFlash.
[Draft records](draft.jsonl) use original for 37aeb791b, guarded for the
same source with just the BF16 dispatch condition from e569256e2, scaled
for both changes and plain for both changes with the assistant disabled.
Close stdin after QUIT. The first baseline attempt completed all three
requests but exceeded 15 seconds waiting for exit with stdin open.
The repeat with EOF exited cleanly.

### HTTP replay

> **Historical revision note:** The HTTP replay commands and recorded outputs
> below target historical client/server revisions (`9b4ec259c` and `38da13c5e`).
> On current HEAD, `engine/tests/muse_rdna2/client.py` recognizes `swa1` and
> `swa3` (not `swa0`/`swa2`), rejects empty answer-only responses for ordinary
> requests (`#88`), and `terminal/serve/server.py` forwards frequency and
> presence penalties (`#87`). Treat these recorded logs as historical artifacts
> from that revision; re-running HTTP replay against HEAD requires updated case
> names and fresh baselines.

The comparison uses the [recorded standalone results](https://github.com/aiordanescu/Strata/blob/9b4ec259ccde4948332b232ab3fdcf78bf96a1ea/docs/bench-results/muse-rdna2-128k/requests.jsonl)
for runs 14 (2de24c9fc), 15 (09d29f5cb) and 16 (7b5740dfd). No new
standalone measurement. The [streaming client](../../../engine/tests/muse_rdna2/client.py)
has the same SHA-256 as at 9b4ec259c. Use a fresh authenticated local
server for each run and the pack tokenizer with model name
`muse-glimmer-1.5-30b`, arch `muse-glimmer`, backend `hip` and executable
`strata-glimmer`. Use the previous exports plus MUSE_PREFILL_DUTY=70.
All runs use two slots, with these arguments

```sh
--serve --model "$MODEL" --capacity 131072 --kv q8 --chunk 128 --tier-hot "$HOT" --tier-slots 2
```

Run 14 uses HOT=45 without the assistant. Runs 15 and 16 use HOT=38,
MUSE_INTERLEAVE=1, MUSE_PREFIX_CACHE=1 and MUSE_DFLASH_SAMPLE=1, with
`--draft "$DRAFT" --draft-tokens 4 --mmproj "$MMPROJ"`. The latter two
environment switches reproduce the old profile. Unified HIP selects
speculation with --draft and controls prefix reuse via cache_prompt.
It uses its built-in CPU image encoder instead of the old external reader.
No warm-up was discarded. Use the client on the corresponding server in
this order, with the local key supplied via STRATA_API_KEY

```sh
python engine/tests/muse_rdna2/client.py code_long,prose_long,code_long+,prose_long+,turn1,turn2,code,prose
python engine/tests/muse_rdna2/client.py red,recall,blue,tool,code_long,prose_long,code_long+,prose_long+,code+,prose+,turn1,turn2
python engine/tests/muse_rdna2/client.py swa0,swa1,swa2,red,recall,blue,tool,code_long,prose_long,code_long+,prose_long+,turn1,turn2
```

Plus denotes temperature 0.7, seed 42, top-p 0.9, frequency penalty 0.15
and presence penalty 0.1. Otherwise temperature is zero. Low reasoning
effort, max_tokens 160 for extended prompts. Each request uses the same
cap as the recording. EOS can shorten output. The old engine received
both penalties. The unified Muse server omits both from GEN. This behavior is inherited from
38da13c5e, terminal/serve/server.py lines 1565–1585 and
engine/src/glimmer/glimmer_main.cpp lines 271–285.
Treat sampled results as a comparison of the same HTTP requests with
different effective sampling settings. The extra vision request after
run 15 repeats the red probe non-streaming with max_tokens 256.

[Replay logs](requests.jsonl) retain raw timing fields. old_ denotes the
standalone recording. In both timed builds the engine writes proposed then
accepted, whereas the server expects accepted then proposed. In the new
HTTP rows, proposed and accepted correct this reversal. The raw
`draft_n` and `draft_n_accepted` are preserved. The old fields already have
the correct order. [Unscaled control](unscaled.jsonl) repeats runs 15
and 16 using the guarded binary with the selector scale and softcap
omitted. Rates are server predicted_per_second, excluding prompt
processing and server startup. One sample per request per run.

### Retrieval

Generate the token inputs with [prompts.py](prompts.py) and the exported
chat_template.jinja. Use one process with MUSE_INTERLEAVE=1,
MUSE_PREFILL_DUTY=90 (55 on retry), MUSE_HOST_EMBED=1, MUSE_HIP_Q4=1, OMP_NUM_THREADS=12,
HOT=45 and the run 14 arguments. The planned sequence used increasing
lengths in the same engine process with cache_prompt=1. Only the first
length ran. The other three files are untested inputs. The SHA-256 is over the
comma-separated decimal prompt IDs without a newline.

```sh
python docs/bench-results/glimmer-hip-gfx1030-128k/prompts.py "$MODEL" "$TEMPLATE" "$OUT"
```

Each prompt has a single fact after 8192 filler tokens, followed by more
repeated synthetic parcel logs and a question. The answer must include
SILVER ORCHID in the final response. Generation is greedy with up to
96 new tokens. [Records](retrieval.jsonl) contain the last saved PP row
and termination for each incomplete attempt. The temperature log and PP
output were buffered independently.
