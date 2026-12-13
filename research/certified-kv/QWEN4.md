# Qwen4-35B first-token audit

Two fixed Japanese questions were evaluated with the same Qwen4-35B-A3B
GSQ-RCO IQ3_S 40-layer trunk and IQ4_NL PLE. The comparison varied KV format.
The [stored record](qwen4.json) contains prompts, input IDs, file digests,
the full-precision comparison integers and the emitted tokens. No user
conversation or model files are required to check the summaries.

| Question | Input IDs | Emitted ID in both runs | FP16 lead | INT8 lead | Max absolute difference | INT8 lead > twice the difference |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Subtract 12 from 17 | 45 | 20 | 12.7677069 | 12.2153912 | 4.05366325 | yes |
| Repeat R | 41 | 49 | 4.62226486 | 6.68084335 | 3.22464871 | yes |

Each lead is the gap between the two highest scores in a 248,320-element
vector. The test uses the exact binary32 values on a common grid of
2⁻¹⁴⁹. Display values are rounded. FP16 KV is the reference here. Both
runs use quantized GGUF weights. The second question would fail the test
using the FP16 lead alone. The proof also allows checking the INT8 lead
against a symmetric bound. The two comparisons answer only whether these
observed vectors satisfy the inequality.

These are diagnostic examples with exactly one decision per question.
The two conditions emitted the same winners, with no discordant pairs
for a paired test of correctness. Neither a population effect nor an
online block bound is estimated. The capture used no KV streaming.
The only selective file reads measured here are in the separate
[synthetic experiment](PROTOCOL.md).

## Check or repeat

Use Python 3.12 from this directory. The first command checks summary
consistency. The second prints two exact native requests for each run.

```sh
python -B -S -X utf8 qwen4_pair.py
python -B -S -X utf8 qwen4_pair.py --requests
```

1. Build the unmodified [source](https://github.com/Niko1221/Strata/commit/68d642db54d4e41054f74ff09d9d173dbcaa446d)
   with the CUDA compile preset, geometry `q4_lite`, window 8 and own CPU
   quantization enabled. This capture used Windows x64, MSVC 19.44,
   CUDA 13.5.37, an RTX 5060 Ti 16 GB and `120a-real`. Use one visible
   device. These results do not measure the 3080 or K16.
2. Use the pinned pack and profile. Match the recorded arguments, replacing
   placeholders with local paths. Start one process per mode in order
   FP16 then INT8. Use a fresh capture directory for each mode. Set
   `STRATA_DUMP_FIRST_LOGITS` to its absolute path followed by `/raw`.
   Set only the additional Strata variables listed in the record.
3. After READY, send the first GEN line on stdin. Wait for DONE before
   sending the next, then wait for its DONE and send QUIT. Save the comma
   separated IDs actually sent in `0.ids` and `1.ids` under each mode.
   The engine creates `raw.0` and `raw.1`. Save stdout to compare emitted
   IDs against the raw winners. Check INFO for the chosen mode. Require no
   prompt reuse and zero draft offers. A first setup attempt stopped when
   the test reader rejected a valid `REUSED 0` frame. The [reader correction](https://github.com/zapabob/Strata/commit/4263fc3e3b3769851c63278fe94e7ce2d78743e8)
   accepts this frame. A fresh pair completed after that fix.
4. With the resulting `fp16/` and `int8/` directories, run the command below.
   It compares all logits again, verifies input identity and reports if
   the raw digests differ from this capture. A different GPU, model, pack,
   profile or binary may change the result. Raw vectors stay local.

```sh
python -B -S -X utf8 qwen4_pair.py --capture /path/to/captures
```

The [audit format](AUDIT.md) documents the checks and their limits.
For this run both processes exited normally. File sizes, identities and
modification times were checked during capture. The full GGUF and dense
file digests were computed separately afterwards with matching file metadata.
