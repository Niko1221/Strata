# SoloSpec: the model drafts and verifies with its own weights

Nvidia's [SoloSpec](https://github.com/NVlabs/SoloSpec) (issue #9903) turns a language model into its own
diffusion drafter: a LoRA adapter proposes several tokens in parallel and the frozen target verifies which of
them to keep. Two-pass SoloSpec runs the draft forward and the verify forward in sequence; one-pass SoloSpec
verifies the current proposal while drafting the next one in the same forward pass. In Nvidia's tests it
outperforms DSpark2 and MTP on long-context tasks. This page is about Strata's port of it. The reference
implementation was examined first; the algorithm here follows it file by file (see "The Strata mapping" below
for the two places Strata's architecture changes the shape, and "Not ported yet" for what is still missing).

## What Strata's port does

Strata's MTP draft layer proposes a chain of tokens and the verify window checks them. The SoloSpec port keeps
the MTP layer as the proposal source and adds the two pieces the reference adds on top of a drafter:

- **The LiteTree scorer** (`--draft-model PACK`): a small learned head that scores, for each draft position, a
  candidate set conditioned on the parent a tree would hang it from, with the same features the reference's
  one-pass head uses (row context, parent slot, parent log-probability, parent rank, compressed hidden state,
  a bilinear parent/child similarity). A best-first walk over its scores turns the candidates into the next
  window's verify tree.
- **The reference's round math**: the acceptance recurrence, the bonus token, the carry of the unverified tail
  into the next block, the EOS clipping and the proposed/accepted/emitted counters, all matching
  `pytorch/solospec/rollout.py` and `serving/sglang_qwen38_onepass/` in the reference checkout.

Without a pack the same tree is walked over the source's own probabilities (the raw log-p scorer). Either way
the window verifies what the tree proposes, so a draft can only change the speed, never the output - the same
contract every Strata drafter has.

## Running it

SoloSpec is opt-in and the default path is unchanged without it.

```sh
# the two-pass chain (every backend the MTP drafts on): propose, verify, carry
strata generate --family qwen --model q2_0 --mtp DIR --draft solospec

# the one-pass tree: the MTP's per-step top-4 candidates, scored and walked into the next window's tree.
# The tree window rides the STRATA_UBTREE opt-in (CUDA / HIP cards; see the matrix below).
STRATA_UBTREE=1 strata generate --family qwen --model q2_0 --mtp DIR --draft solospec --solospec-mode onepass

# with the learned scorer from a checkpoint pack (see "The pack" below)
STRATA_UBTREE=1 strata generate --family qwen --model q2_0 --mtp DIR --draft solospec --solospec-mode onepass \
    --draft-model qwen38-solospec.ss.pk
```

`--solospec-mode` takes `twopass` (the default) and `onepass`. The drafter needs the MTP layer (`--mtp DIR`)
because its per-step candidates are what the scorer reads. The tree window follows the same rules as the
DFlash2 UBTree window (it never extends past the QSA-exact cap, it is skipped for lookup rounds, and
`STRATA_UBTREE=4`'s linear tree stays what it is).

## The Strata mapping

Two places differ from the reference, on purpose:

1. **The draft source.** The reference drafts with the model's own weights through a LoRA adapter (its packed
   canvas). Strata's cheap per-depth source is the MTP layer, whose per-step top-4 capture the scorer reads -
   the scorer's exact role in the reference, where it scores a drafter's candidates into a tree. The adapter
   canvas is the follow-up port (the pack already carries the LoRA sidecar for it; see "Not ported yet").
2. **The canvas.** The reference's one-pass runs 64 physical rows (32 verifier lanes, a duplicated pending row
   and 31 drafter lanes) through one forward. Strata's window runs the verify tree; the tree for the next
   round is built while this round's window verifies, which is the same "verify while drafting in one pass"
   shape with Strata's own machinery (`run_tree`, the 8-row UBTree window).

## The pack

`terminal/tools/solospec_pack.py` packs an official SoloSpec checkpoint (the one-pass pair from
`huggingface.co/nvidia/...`) into an SSPK file:

```sh
python tools/solospec_pack.py --head head.safetensors --embedding model-embed.safetensors \
    --adapter adapter_model.safetensors --config head_config.json qwen38-solospec.ss.pk
```

The tool pre-projects the checkpoint's vocabulary-side tables from the base model's input embedding exactly
the way the reference's `_project_vocab` does (including the bf16 round-trips), so the engine gathers rows per
round instead of running a GEMM. The container is the DF2P layout with a new magic ("SSPK"); the engine reads
it with `strata::spec::SspkPack`. A pack trained for one model family scores that family's candidates; a pack
for Strata's public families is its own training run, the way the DFlash2 pack came from its vendor.

## Engines and backends

| Engine | Backend | Two-pass chain | One-pass tree |
| --- | --- | --- | --- |
| `strata` (the main engine) | CUDA / HIP | yes | yes (`STRATA_UBTREE=1`) |
| `strata` (the main engine) | Metal (Mac) | yes | the MTP's top-4 capture is not wired here yet |
| `strata` (the Intel build) | SYCL (Intel Arc) | yes | the MTP's top-4 capture is not wired here yet |
| `strata` (the hy_v4_flash family) | CUDA / HIP / Metal | - | this family drafts with `dfly` or its own MTP; `--draft solospec` says so and stops |
| `strata-split` (sFNX) | CUDA / HIP | yes (the MTP proposes) | not on this engine |
| `strata-inkling` | CUDA / HIP / SYCL / Metal | - | its drafters are DFlash2 / DSpark; `--draft solospec` says so and stops |
| CPU-only builds | CPU | the drafter compiles (`strata_spec`) and its tests run; there is no decode engine to draft in | - |

The one-pass tree needs the MTP layer's per-step top-4 capture, which is wired on CUDA / HIP; extending it to
the Metal and Intel MTP ports is mechanical (the same `set_top4_capture` switch and read-back those builds
already use for their own heads).

## Not ported yet

- **The LoRA canvas** (the reference's own draft forward, with the adapter on): the pack carries the LoRA
  sidecar and the chain/tree machinery consumes candidates from whatever source a backend provides, but no
  backend runs the adapter-augmented block forward yet. Until then the MTP layer is the source and the scorer
  shapes its candidates into the tree.
- **The serve path.** `--draft solospec` runs in `strata generate` for now; `--serve` with it says so and
  stops. The serve engine's per-request drafter pick (`draft=mtp|dflash2`) is a separate wiring.
- **The Terminal's `drafting` command** manages the DFlash2 pack; SoloSpec is set with generate flags.
- **Measurements.** None yet. The repo publishes measured numbers with what they were measured on; the port's
  correctness is the verifier's guarantee (the window checks every token), but no acceptance-rate or tok/s
  number on Strata hardware exists at the time of writing. The tree shape, the scorer math and the round
  accounting are covered by `solospec_test` (engine/src/spec/solospec_test.cpp), which checks the ported
  reference semantics on hand-computed cases, including the reference's own tree-walk example.
