# Repeatable answers (`--deterministic`)

By default two runs of the same prompt with the same settings can give different words after a while. Two things decide it, and both
follow timing:

- **Where an expert runs.** On a graphics card that holds most of the model, which experts run on the card and which on the CPU depends
  on when the adaptive tier's copies land and on how the prompt's CPU share splits the work. The CPU and the card do not give exactly the
  same last digits. The difference is tiny (top scores of about 20.7 against 20.6 in the measured case), but a close choice between two
  words can flip, and everything after it changes.
- **How many words are checked at once.** The speculative-decoding policy picks the size of each verify window from the round times it
  measures, and a different window is a different batch for the verifier.

`--deterministic` (engine), `STRATA_DETERMINISTIC=1` (any launcher) or `strata launch --deterministic` takes both out:

- every expert that is not already on the graphics card is computed on the graphics card (`--pcie-frac 1`, unless you give your own `--pcie-frac`);
- the prompt does not use CPU experts (`STRATA_PREFILL_CPU_SHARE=0`, unless you set it yourself);
- the window sizes follow a fixed cost table, not the round times (`STRATA_SPEC_FIXED=1`, unless you set it yourself).

The engine prints one line at the start when it is on. **It is off unless you ask for it**, and with it off nothing changes (checked: the
logits of the old and the new build are byte-identical).

## What was measured

RTX A6000 (48 GB), the Qwen3.8-Flash-Next IQ3_S pack, MTP with 4 drafts, 300 tokens of a code prompt, a fresh process and a cold page
cache for every run. "Same" means the same 300 token ids.

| setting | runs | result | decode tok/s |
|---|---|---|---|
| default flags | 2 | different (20c9637c, 3c2dc1ff) | 50.4, 51.3 |
| `--deterministic` | 4 | same (09984247) | 49.3, 50.1, 48.8, 49.2 |
| `--deterministic` and `STRATA_LOGITS_DUMP` | 2 | same tokens, and the logits dumps are byte-identical | 47.7, 48.4 |

Prompt speed is the same within noise (4,096-token prompt 2,528 tokens per second with the switch against 2,488 without, 16,384-token
prompt 2,905 against 2,909; medians of the two warm repeats and of three repeats, one start each).

The cost is about 3 percent of decode speed (median 49.3 against 50.9). A switch that sets only the first two items still gave different
answers in some runs (the window sizes), and `--pcie-frac 1` alone gave three different answers in three runs.

The extra traffic over the link is small with the model mostly cached (about 12 MB per token, an estimate from the engine's counters) and
large with a small expert cache (about 550 MB per token at `--expert-cache 1500`, about 6.3 GB/s on a link measured at 12 GB/s), so a card
with a slower link or less of the model on it can be limited by the link.

## What is not measured yet

A small card (an RTX 3060 or a 12 GB RTX 5070 is not yet measured; an expert cache of 4,200 slots on the A6000 stands in for one and its numbers are still to come), AMD and Intel cards, Q2_0 and other packs. The switch changes only where an expert is computed and how the windows are
sized; the answers it gives are the card's own, and they are not the same as the default's (the default's answers depend on the timing
of that run).

## Two cards with `STRATA_EP2=1`

`--deterministic` also covers the opt-in two-card tensor and expert split (`STRATA_EP2=1`). Besides the three items above it then:

- turns the adaptive expert swaps off (`STRATA_EP2_ADAPT=0`, unless you set it yourself): a swap lands when its copy finishes, and an expert
  that moves between a card and the CPU changes its last digits;
- skips the startup card-speed probe and places the experts with equal costs (`STRATA_EP2_CARD_COST=1,1`, unless you set it yourself): the
  probe reads a few percent of noise, which moved experts from one card to the other from one start to the next, and the two cards add
  their experts in separate sums, so a different split gives different last digits.

One more thing is not a race but still moves the words: with the suffix drafter on (the default), the window sizes of a request depend on the
requests before it in the same process. Two processes that see the same requests in the same order give the same answers; the first request
of a fresh process can differ from the same request later. `--suffix-draft 0` removes that dependence.
