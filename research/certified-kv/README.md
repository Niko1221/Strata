# Certified KV Tiering

The [Qwen4 residency experiment](RESIDENCY.md) uses the existing native
streamer to keep 20,480 of 131,072 INT8 cells on the GPU in each QSA
layer. With expert placement held fixed, three short questions gave
byte-identical first-step scores and matching generated IDs. The
[paired record](residency.json) includes the additional host memory cost.

![Device KV payload and process memory measured after READY](residency-ja.png)

The separate **one-decision research prototype** can choose
which pages to read, re-evaluate a proposed answer and fall back to a full
reference computation. Its file-backed demo uses a small attention model
with integer scores. The [native logit audit](AUDIT.md) can read scores
from Strata. The production Qwen4 engine still fetches all selected pages
in its normal way.

![First-token margins in two Qwen4 examples and requested bytes on 120 synthetic instances](comparison-ja.png)

See the [paired Qwen4 capture](QWEN4.md) for the exact settings and
input IDs. To regenerate the Japanese figure use Manim Community 0.19.0,
Python 3.12 and Noto Sans JP. Run `python -B -X utf8 figure.py fresh.png`
from this directory. It checks the integer summaries and replays the
synthetic experiment before drawing. The Cairo render shown here is
2240 × 1260 pixels. Font versions can affect the rendered bytes.

## The decision rule

Consider a fixed prefix and one greedy selection. Each page has an error
bound before and after restoration, in units of final scores. To justify a
bound, account for the effect of replacing that page along a sequence of
partial replacements. The bound must cover its interaction with the other
pages. Include other errors, such as rounding and recurrent-state error,
in a common base. Sum the base and one bound per page to obtain **B**.

A unique winner is safe if its lead over the runner-up is **strictly
greater than 2B**. The leading score can fall by B while a competitor
rises by B. Raw distances between keys or values do not give this guarantee.
The [Lean and Coq proofs](https://github.com/zapabob/photon-reset-certificates/tree/e6207f6c2f3da713309f15e5ad14c3d13eeae9d3/extensions/kv-reload)
state the required hypotheses and include a stale-margin counterexample.

Example in hundredths of a logit, assuming valid joint bounds and zero
residual after restoration. From this directory run Python 3.12.

```python
from planner import Block, choose

pages = [Block("A", 1, 0, 4224), Block("B", 30, 0, 4224), Block("C", 80, 0, 4224)]
print(choose(pages, margin=120))
# Plan(keys=('C',), cost=4224, bound=31)
```

Before reading, B is 111. After reading C, B is 31. The **new** gap must
exceed 62. The old gap of 120 cannot be reused unless it was independently
proved to hold after the read. With a base error of 30, even the target
gap of 120 would be insufficient for that one-page plan.

## Cost and correctness

- [choose](planner.py) minimizes the sum of read costs for a fixed threshold.
  Equal-size pages use the largest reductions first. For variable costs the
  algorithm keeps nondominated combinations of cost, count and removed
  error. It returns no plan when infeasible or when the frontier would
  exceed the configured limit. Tests compare costs, counts and residuals
  with all subsets on 720 seeded small instances.
- To price compressed storage, group blocks sharing one decompression unit
  into a single item. Include realistic costs. Per-block bytes cease to be
  additive when one fetch serves several blocks.
- [resolve](planner.py) accepts the proposed score vector and two callbacks.
  The first recomputes the complete vector after a read. The second runs
  the exact reference with its tie rule. Missing bounds, an inconclusive
  recheck or an unavailable plan require the reference. A malformed input
  raises an error without emitting a token. The preview gap is a planning
  hint. Actual minimality is restricted to the chosen fixed threshold.
- A caller must stage state until the check passes. A fallback needs the
  reference prefix, KV, recurrent and convolution state, indexer and history.
  Matching one token alone does not restore state. This prototype never
  authorizes changes to speculative decoding or stochastic sampling.

## Reproduce the file experiment

The [protocol](PROTOCOL.md) was [committed before the run](https://github.com/zapabob/Strata/commit/22e7a388eb1058894300f117ac5f8fc0c76e866a).
Run these commands in this directory. The last compares the generated JSON
to the [complete recorded results](replay.json), independent of terminal
line endings.

```sh
python -B -S -X utf8 -m unittest discover
python -B -S -X utf8 replay.py
python -B -S -X utf8 -c "import json,replay,pathlib; assert replay.experiment()==json.loads(pathlib.Path('replay.json').read_bytes())"
```

| Result over 120 fixed instances | Count |
| --- | ---: |
| Wrong preview winners | 17 |
| Accepted before a read | 4 |
| Accepted on recomputation | 91 |
| Reference fallback | 25 |
| Wrong final winners | 0 |
| Fewer / same / more requested bytes | 91 / 29 / 0 |

Two runs produced identical records. Requested payload fell from 130,560
to 75,412 bytes (42.24%). The paired sign calculation gives 2⁻⁹⁰ under
symmetric non-ties. This null is artificial because the policy cannot read
a page twice. The useful result is the actual byte count and its scope.
Some successful rechecks read every page. The counts for successful
rechecks and reduced bytes happen to coincide.

The file contains sixteen 68-byte pages for each case. The preview is
already in memory. It uses quantized coordinates in an unpacked layout.
The table stores three query-specific bounds per page. Neither its creation
nor preview storage is counted as a read. No physical SSD, PCIe, latency
or memory-capacity saving follows from the result. The exact numerator
argument relies on a single attention head and a linear projection with a
common positive denominator. Extending it to Qwen4 would require valid
bounds through routing, selection and every downstream layer.
