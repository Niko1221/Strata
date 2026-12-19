# The all-cards split engine (starts by itself on the cards it has been run on; `--split-engine off` turns it off)

`strata-split` gives every card a share of **every** layer instead of some of the layers, and the cards exchange the layer sums through
page-locked host memory. It is built from [sFNX](https://github.com/johnfink8/sfnx) by John Fink (MIT; the licence and credit travel with the
code in `engine/third_party/sfnx`). Strata starts it by itself when the rule below says yes, and starts the normal layer split, with no message, when it does not.

## What it is for

Qwen3.8-Flash-Next on two or more big identical cards on Linux, when the whole model fits in the cards' memory. With the normal layer split one
card works while the other waits; here all cards read the weights at the same time, so answers are written faster.

Measured on two RTX A6000 (48 GB), UD-Q4_K_XL, 128K context, against the normal layer split (3 interleaved pairs, medians of 3 runs; an internal measurement, the run logs are not published):

| | normal layer split | all-cards split |
| --- | --- | --- |
| code edit, tokens per second | 195 | 377 to 394 |
| new code | 139 to 144 | 189 to 232 |
| prose | 93 | 139 to 146 |
| agent loop (sampled, up to 123K-token prompts) | 112 to 119 | 165 |
| 8K / 32K / 114K prompt, first token | 4.6 / 14.8 / 37.2 s | 2.50 / 9.4 / 34.0 s |
| one, 2, 4, 6 requests at once (combined tokens per second) | 69, 104, 144, 168 | 108, 169, 212, 224 |
| a 28K prompt joins running requests: its first token / the longest stall of the others | 8.0 s / 8.0 s | 8.45 s / 2.29 s |
| the 61-task quality suite (temperature 0) | 57 of 61 | 57 of 61 (the same four fail) |

## When it starts by itself, and how to turn it off

Auto starts it on:

- **NVIDIA:** 2 cards of compute capability 8.6 (RTX A6000) or 12.0 (RTX PRO 6000 Blackwell), the same model of card and memory size. On these cards the split
  with its MTP drafter decodes faster than the layer split with DFlash2, so Auto picks it.
- **AMD:** 4 Radeon AI PRO R9700 cards (gfx1201) with a UD-Q4_K_XL-type file (routed experts Q4_K, Q5_K, Q5_1 or Q8_0).

Every other case keeps the layer split without a message. On AMD that includes 2 and 3 R9700 cards, other AMD architectures, and the IQ3_S set
(its i-quant tiles are a first, untuned version and the layer split is faster today).

Both sides need all of this: Linux; the Qwen3.8-Flash-Next shapes (48 layers, 512 experts) in a file the engine reads (checked from the tensor
types, not the name); **all routed experts fit in the cards' memory** (the memory that is free when the launch is made, minus the engine's 700 MiB reserve: cards that other programs hold get the layer split with DFlash2 and no draft-layer fetch); enough free RAM for what stays in RAM (the 27.5 GiB embedding table, about
3 GiB of buffers, the 4 GiB conversation cache and 8 GiB spare, about 43 GiB; measured 31 GB at start and 35 GB after long prompts); a context of
131072 or less. The split uses the MTP drafter, so Strata fetches the MTP draft layer (about 5.2 GB) when it is not on the disk; if that layer is
missing, the launch is a quiet layer split.

**Turn it off:** `strata launch --split-engine off`, or `"split_engine": "off"` in the run config, or `STRATA_SPLIT_ENGINE=0` in the environment.
**Ask for it:** `--split-engine on` (or `"on"` in the config) uses the same rule, but says why in one line when it cannot run. It also runs the
cases Auto leaves out (2 or 3 R9700 cards, the IQ3_S set on AMD, other AMD cards, 3 or 4 NVIDIA cards); the line says which part has not been run.

If the engine refuses or fails to start, the server says so in one line and starts the normal layer split (`terminal/serve/server.py`,
`start_engine_or_fallback`). A crash after it was running restarts the same engine (the fallback is for starting only).

## In the desktop app

The app follows the same rule as the Terminal (Linux only, so the Windows and macOS apps never see it). On a computer where the rule says yes, Auto in the Models screen is the all-cards
split engine with the MTP draft layer: the plan (`strata drafting plan`, no `--no-split`) says `split` and, when the draft layer is not on the disk, `mtp_needed` (about 5.2 GB); the Load
fetches that layer once through the same installer step the MTP choice uses (it names the model's own files folder, so the model is not downloaded again), and the start asks Control
(`strata split-engine apply`) to turn the run config the app built into the split engine's, with the app's request slots (default 4) as the lanes (1 to 8). A choice the person made keeps
its meaning: DFlash2 or Off stay on the layer split, and the app asks the rule with the choice in hand, so Auto on the screen over a saved DFlash2 is Auto. If the draft layer cannot be
downloaded, the Load says so in one line and goes on with the layer split and the plan DFlash2's again (`--no-split` is still there for that call and for a person to use). If the split engine will not come
up, the server starts the layer split itself (as above) and the load says so in one line. The second try after a failed start is the layer split with one request at a time.

## No card writes into another card's memory (NVIDIA, and AMD when the check fails)

sFNX as published needs the cards to write into each other (CUDA peer access): GeForce drivers refuse that, and its start checks need the
IOMMU in identity mode, which most Linux PCs do not have by default. Here the buffers the cards exchange sums through live in page-locked
host memory that both cards read and write with ordinary loads and stores. The engine calls no peer API on NVIDIA (with `FNX_PF_NCCL=1`, NCCL makes its own
choice; a build with `-DSTRATA_SPLIT_CUDA_PEER=ON` pushes into the other cards' memory: both below): `terminal/tests/split/test_split_engine.py`
fails if one appears in `engine/src/split` outside `hip/peer.h` (AMD) and `hip/peer_cuda.h` (compiled only into that build), and
`tools/packaging/build_split_cuda.sh` fails if the default build can call one. The IOMMU and BAR1 start checks are removed because the path they protect no longer exists.

### NCCL for the prompt sums on NVIDIA (opt-in)

`FNX_PF_NCCL=1` (NVIDIA, off by default) sums the prompt chunks through NCCL instead of the host exchange, with the same code as the AMD path's
RCCL (below). Strata does not ship NCCL: the engine loads `libnccl.so.2` from the library path when it starts (`dlopen`, never linked) and runs the
same exact fp16 self-test on every card. Without the library, or if the self-test fails, it says so in one line and keeps the host exchange. Unset
or `0`, nothing is loaded and nothing changes.

- **What it needs:** any `libnccl.so.2` the dynamic loader finds, for example NVIDIA's NCCL 2.x on `LD_LIBRARY_PATH`. The start line says which:
  `fnx: The prompt sums use NCCL (libnccl.so.2).`
- **Peer access:** the engine itself calls no peer API (unless built with the peer push, below), but NCCL chooses its own way between the cards: host memory where the driver refuses peer
  access (GeForce cards on NVIDIA's driver), its own peer mappings where the driver offers P2P (NVLink, workstation cards, a P2P-enabled driver).
  `NCCL_P2P_DISABLE=1` keeps it in host memory.
- **Answers:** NCCL rounds every card's part to fp16 before it adds, so answers can differ from the host exchange's after some tokens, as with
  RCCL. `FNX_PF_RCCL_F32=1` sums in f32 with NCCL too.
- **Decode** is unchanged: only the prompt's chunk sums go through NCCL.
- **Logs:** NCCL writes `NCCL_DEBUG` output to standard output, which is the engine's protocol channel; set `NCCL_DEBUG_FILE` as well.
- `FNX_RCCL_LIB` points the loader at another file, for NCCL too.

Measured on three RTX 3090 (24 GB, 250 W; one on PCIe 4.0 x4 behind the X570 chipset, two on PCIe 4.0 x8 CPU lanes), Ryzen 9
5900X, 121 GB RAM, Linux, NVIDIA 615.71.09, NVIDIA's NCCL 2.32.6, Flash-Next GSQ-RCO IQ3_S, context 262,144, `strata-split-3`,
DFlash2 drafting, greedy. Prompt read in seconds, the median of two engine starts (same-day runs):

| Prompt, tokens | Host exchange (the default) | NCCL through host memory | NCCL over P2P |
| --- | --- | --- | --- |
| 8,192 | 3.06 | 2.51 (+22 %) | 2.79 (+10 %) |
| 32,768 | 11.99 | 9.90 (+21 %) | 11.14 (+8 %) |
| 65,536 | 24.06 | 20.03 (+20 %) | 22.57 (+7 %) |
| 131,072 | 49.20 | 41.45 (+19 %) | 46.50 (+6 %) |
| 261,120 | 105.43 | 89.96 (+17 %) | 99.74 (+6 %) |

NCCL over P2P needs a driver that offers peer access between these cards (GeForce drivers refuse it) and, on this board, where the
cards meet at the CPU's host bridge, `NCCL_P2P_LEVEL=SYS`; it was slower than NCCL through host memory here, so measure both on your
PC. Between the two NCCL routes every answer was the same, token for token. On two of these cards (both on PCIe 4.0 x8 CPU lanes,
`strata-split-2`) NCCL through host memory read 8K and 32K prompts about 4 % faster than the host exchange. The default path is unchanged:
the engine built without this change read every prompt in the same time (within 0.3 %), gave the same tokens and printed the same lines.

### The peer push for decode on NVIDIA (opt-in, at build time)

A build with `-DSTRATA_SPLIT_CUDA_PEER=ON` (`PEER=1 tools/packaging/build_split_cuda.sh`; never the packaged binaries) runs the AMD path's peer
push (below) on NVIDIA: kernels store the decode window sums and the attention merge straight into the other cards' memory instead of going
through page-locked host memory. At start the engine checks that CUDA allows peer access between every pair of cards, enables it, and probes
every directed pair (4 MiB stored and compared in full on both sides, 200 flag round trips). It says in one line which exchange it uses: if
anything fails, the host exchange for the whole run. `FNX_PEER=0` forces the host exchange. Without the option nothing of this is compiled in:
the binary has no peer symbol and runs exactly as before.

- **What it needs:** CUDA peer access between every pair of cards (NVLink, workstation cards, or a P2P-enabled driver on GeForce cards). NVIDIA's
  driver refuses it on GeForce cards; there the line is `fnx: The cards cannot push into each other's memory here (card 0 cannot access card 1):
  using the host exchange for this run.`
- **Decode only:** the prompt keeps its exchange (the host exchange, or NCCL with `FNX_PF_NCCL=1`). `FNX_PEER_PARTS=1` pushes only the window
  sums, `2` only the attention merge (default `3`, both).
- **Answers:** the same sums in the same order, so the same tokens as the host exchange.
- **Validated** by the contributor on one PC only: three RTX 3090 on PCIe (no NVLink) with a P2P-enabled driver. Not run: NVLink, workstation
  cards, two or four cards, Windows.

Measured on the PC above (three RTX 3090 on PCIe, no NVLink) with a P2P-enabled build of the 615.71.09 driver, NVIDIA's NCCL 2.32.6,
256 tokens generated, two prompts of each length; one peer build, with `FNX_PEER=0` and with its default. A round is one forward pass
with its drafts (lower is better):

| | `FNX_PEER=0` (host exchange) | Peer push (the default of this build) |
| --- | --- | --- |
| Decode after an 8,192-token prompt, ms a round | 15.68 | 14.56 (-7.1 %) |
| Decode after a 32,768-token prompt, ms a round | 14.52 | 13.50 (-7.0 %) |
| Prompt with `FNX_PF_NCCL=1`, tokens a second, 8K / 32K | 3,225 / 3,266 | 3,170 / 3,201 (-1.7 / -2.0 %) |
| Prompt with the host exchange, tokens a second, 8K / 32K | 2,679 / 2,741 | 2,398 / 2,421 (-10.5 / -11.7 %) |

Every answer was the same, token for token, and decode was as much faster with the host exchange for the prompt (rounds -6.8 / -6.7 %).
After 64K, 128K and 255K-token prompts decode rounds were 5-6 % shorter too (the same code before the build option). With peer access
on, the host exchange reads prompts 10-12 % slower (not explained yet), so pair the push with `FNX_PF_NCCL=1`. On the stock driver the
same build printed the line above, ran the host exchange and gave the default build's answers at its speed (within 0.7 %).

## AMD (Radeon AI PRO R9700, gfx1201)

The same sources build for HIP (`-DSTRATA_ENABLE_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx1201`, `tools/packaging/build_split_hip.sh`): gfx12 WMMA tiles, wave32, the HIP runtime through the tree's
hip_compat shim. `AUTO_SPLIT_AMD_ARCHS`, `AUTO_SPLIT_AMD_CARD_COUNTS` and `AUTO_SPLIT_AMD_EXPERT_TYPES` in `terminal/strata_control/split_engine.py` name what Auto starts; removing an entry keeps
the layer split there while `--split-engine on` still runs the split. It looks for `strata-split-<N>-gfx1201` beside the engine.

**Other AMD cards the package has code for (gfx1100, gfx1101, gfx1102, gfx1103 and gfx1200) are opt-in:** only `--split-engine on` starts it there, and before the model loads the engine runs a
kernel self-test on every card (`engine/src/split/src/hip/selftest_policy.hpp`: the expert tile and the attention tile's WMMA shapes). It prints one line saying the card has not been run and asking for a report;
if the self-test fails, the line says so and Strata starts the normal layer split. `FNX_SELFTEST=1` runs the self-test on gfx1201 too.

The cards exchange sums differently from NVIDIA here. By default (`FNX_PEER` unset) the engine probes every directed pair of cards at start (kernel stores into the peer, a full read-back
compare, a flag round trip) and, if all pass, pushes the decode sums and the attention merge with kernel stores into the receiver's memory (never `hipMemcpyPeerAsync`); on any
failure, or with `FNX_PEER=0`, it uses the host-memory exchange for the whole run and prints one plain line. HIP peer access is enabled in exactly one file (`engine/src/split/src/hip/peer.h`), pinned by
`terminal/tests/split/test_split_engine.py`. `FNX_PF_RCCL=1` (off by default, needs the peer push) sums the prompt chunks through RCCL, which is loaded with `dlopen` and never linked: without
`librccl.so.1`, or if its self-test fails, the engine says so in one line and keeps the host exchange (`tools/rccl_policy_test.cpp`). The numbers and open items for this path are an internal measurement; the run logs are not published.

## DFlash2 instead of the MTP draft layer (engine flag; the launcher starts it only when you choose both)

`strata-split-N --draft dflash2 --draft-model PACK --draft-vocab FILE` (or `FNX_DRAFT=dflash2`) drafts with the DFlash2 block drafter instead of the MTP draft layer: one drafter a lane on the first card (about 0.7 GB for the pack and the draft head, about 75 MiB a lane), the taps of layers 5, 15, 25, 35 and 45 made inside the window graphs, nothing exchanged between the cards. Answers are those of the MTP split and of the split with no drafter (greedy hashes equal, 1 and 8 users). It is measured faster on greedy code and JSON (+5 to +14%) and slower on sampled text and agent turns, and at 4 users, so Auto keeps the MTP draft layer and nothing starts it by itself. The launcher and the app start it only for a person who chose DFlash2 by name (`--drafting dflash2`) and the split engine on (`--split-engine on`): the run config then carries `--draft dflash2 --draft-model PACK` instead of `--mtp`, the MTP layer is not loaded or needed, and `--parallel N` sets the lanes as before. With the split engine on Auto, DFlash2 chosen by name keeps the normal layer split with DFlash2. The numbers are an internal measurement; the run logs are not published. Testers' switches: `FNX_DF2_CONF` (0.35), `FNX_DF2_DEFER`, `FNX_DF2_REFRESH`, `FNX_DF2_CALL_MS`, `FNX_DF2_TRACE`, `FNX_SPECULATE=0` (one row a window, no drafts).

## Not proven

No GeForce pair has been tested (there is none in the lab). Three and four NVIDIA cards, Windows and macOS, a 64 GB RAM PC
with two big cards, and contexts over 128K have not been run. The copy-engine ring now used for prompts differs in its last bits from sFNX's GPU-thread ring (`FNX_PF_RING_SM=1`, kept): 39 of 61 suite answers are identical between the two. Answers differ from the normal layer split's in the same way (29 of 61 identical), because the arithmetic differs.

## Build

`-DSTRATA_BUILD_SPLIT=ON [-DSTRATA_SPLIT_CARDS="2;3"] [-DSTRATA_SPLIT_ARCH=86]` builds
`strata-split-N` per card count; `tools/packaging/build_split_cuda.sh` does that with the release engine's toolchain rules and checks the result (`tools/packaging/build_split_hip.sh` for AMD).

## Intel Arc Pro, two cards (experimental, SYCL)

`engine/src/split/sycl` builds the same engine for two Intel Arc Pro cards with oneAPI DPC++ (`strata-split-sycl-2`; its own CMake project, off by default, not started by Auto, not in the app).
It carries Intel's prompt-ring options `FNX_PF_RING_Q8` (INT8 ring sums) and `FNX_PF_RING_P3` (device-to-device copies between the cards), both off unless set. Its README says how to
build and run it with one or two cards and what has and has not been checked; the model has not been run on it by Strata.
