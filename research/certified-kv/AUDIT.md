# Auditing one Qwen4 greedy decision

This offline check compares two saved vectors on the same prefix.
It requires both runs. Its result cannot authorize skipping a KV read.
A reference can itself be quantized. Identify that reference explicitly.

## Capture and compare

1. Pick one fixed prompt. Record the actual ordered token IDs after formatting,
   including special tokens, for **each** run. Use decimal IDs separated by
   commas or whitespace. Save model and tokenizer digests, build, GPU, cache
   settings, transcript and exact flags with the experiment.
2. Use two separate local runs. Hold weights, prefix, position, selection,
   arithmetic and decoding options fixed except for the stated comparison.
   Start from a clean session. Use one greedy decision, no speculation,
   logit bias, masks, penalties, token forcing or other score transforms.
   Verify that the compared vocabulary includes exactly the eligible tokens.
3. In each process set `STRATA_DUMP_FIRST_LOGITS` to a fresh, private file
   path. Native pack generation writes one row to that path. An isolated
   single GEN request under `--serve` appends `.0` to the filename. Check
   the engine log for capture errors. Copy the actual vocabulary width
   from the run. Keep dumps and IDs local.
4. From this directory, with Python 3.10 or newer, replace the example
   vocabulary width and filenames as needed.

```sh
python -B -S -X utf8 audit_logits.py ref.bin trial.bin --vocab 248320 --reference-ids ref.ids --approximate-ids trial.ids
python -B -S -X utf8 -m unittest discover -p test_audit_logits.py -v
```

The default `--format first` expects exactly one headerless row of little-endian
binary32 values. The optional `--format dump` reads the per-token
`--dump-logits` layout, only for stride one and `--max-new 1`.
It expects two little-endian signed int32 values (vocabulary size, input
token count) and that many rows in prefix order. Native packs bypass this
per-token dump. The separate multi-window `STRATA_LOGITS_DUMP` format is
unsupported. Choose the format deliberately. Raw files carry no magic,
prompt identity or checksum.

The reader accepts 2 to 1,048,576 logits per row, up to 16,777,216 values
per file and 1 to 1,048,576 input IDs per run (16 MiB of text, up to ten
digits per ID). Invalid sizes, nonfinite values and mismatched ID arrays
stop the audit. The input digest covers the common ordered array of
little-endian uint32 IDs. The two other SHA-256 digests cover complete logit
files. Compare them against the original capture records. These checks cannot
detect a falsely supplied prefix or every same-size corruption.

## Interpretation

For each pair, let `E = max_i |trial_i - reference_i|`. Let `D` be the gap
between the two largest trial logits. Each rival can close the lead by at
most `2 E`. A strict gap `D > 2 E` therefore preserves the unique winner
on this pair. The script decodes each finite binary32 word into an integer
multiple of `2^-149`. Every comparison uses those integers. The JSON stores
them as decimal strings in `*_units`. Rounded `*_display` fields aid reading.

| Result | Meaning |
| --- | --- |
| `strict_gap` | The observed error passes the strict inequality. |
| `observed_only` | Both unique winners agree, with insufficient gap for this test. |
| `tie` | At least one row has a tied maximum. Its winner is null. |
| `different` | The two unique winners differ. |

`counts` covers every row. `last` describes the final prompt position.
Exit zero means the input was audited, including negative results.
No outcome proves a per-block bound, a future token, an online policy,
a speedup or a stochastic sampling guarantee.

## Where the data comes from

Static source references below use [the reviewed Strata revision](https://github.com/zapabob/Strata/tree/bc8137c0febcda0b4aa4737af6504e05d1cfbaa9).

- The common Qwen4 GGUF path can keep KV in VRAM. In streaming mode the
  [authoritative copy resides in pinned host RAM](https://github.com/zapabob/Strata/blob/bc8137c0febcda0b4aa4737af6504e05d1cfbaa9/engine/include/strata/kernels/kv_stream.hpp#L3-L20).
  The device caches selected pages. A page in this layout has four cells.
  [Disk session files](https://github.com/zapabob/Strata/blob/bc8137c0febcda0b4aa4737af6504e05d1cfbaa9/engine/include/strata/core/conversation_file.hpp#L1-L7)
  save whole state. SSD reads for PLE and experts have separate purposes.
  The [Inkling SSD tier](https://github.com/zapabob/Strata/blob/bc8137c0febcda0b4aa4737af6504e05d1cfbaa9/engine/src/inkling2/cuda/ink_elastic_kv_ssd.cuh#L7-L19)
  belongs to a different engine path.
- In [single-step QSA](https://github.com/zapabob/Strata/blob/bc8137c0febcda0b4aa4737af6504e05d1cfbaa9/engine/src/core/layer.cpp#L1362-L1410)
  selection precedes KV resolution and attention. The verifier also has
  [grouped and serial paths](https://github.com/zapabob/Strata/blob/bc8137c0febcda0b4aa4737af6504e05d1cfbaa9/engine/src/core/verify.cpp#L3193-L3369).
  The [current counter](https://github.com/zapabob/Strata/blob/bc8137c0febcda0b4aa4737af6504e05d1cfbaa9/engine/src/program/generate.cpp#L26325-L26338)
  prices every miss at 4,224 bytes. Measure counter deltas and use the
  [actual format and geometry](https://github.com/zapabob/Strata/blob/bc8137c0febcda0b4aa4737af6504e05d1cfbaa9/engine/src/kernels/cuda/kv_stream.cu#L25-L62)
  when estimating RAM transfers. SSD traffic needs independent instrumentation.
- The first-window taps in [serve](https://github.com/zapabob/Strata/blob/bc8137c0febcda0b4aa4737af6504e05d1cfbaa9/engine/src/program/generate.cpp#L25399-L25410)
  and [generate](https://github.com/zapabob/Strata/blob/bc8137c0febcda0b4aa4737af6504e05d1cfbaa9/engine/src/program/generate.cpp#L27951-L27959)
  observe logits after KV reads. A changed reload set can change the gap.
  A real online fallback would need to restore the prefix state, including
  GDN recurrence, convolution history and indexer state, before recomputing
  and rechecking. A [one-token window can already commit state](https://github.com/zapabob/Strata/blob/bc8137c0febcda0b4aa4737af6504e05d1cfbaa9/engine/src/core/verify.cpp#L6060-L6077).
