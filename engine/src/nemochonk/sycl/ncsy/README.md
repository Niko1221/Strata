# ncsy: NemoChonk-Nano-95B-A7B on Intel Arc (SYCL / Level Zero)

A forward pass for the `.strata v3.1` Compact / Ultra packs, written from the wire spec and the model description. No ggml or llama.cpp code.

Build (oneAPI 2026.x, Windows or Linux; AOT for Battlemage):

    cmake -S engine/src/nemochonk/sycl/ncsy -B build -G Ninja -DCMAKE_CXX_COMPILER=icx -DNCSY_TARGETS=intel_gpu_bmg_g31
    cmake --build build

Run (token ids in, token ids out; the tokenizer is not part of this engine yet):

    python make_idx.py <pack manifest.json> Compact.idx          # flat index of the trunk tensors (manifest = Section 0 of the pack)
    ncsy --pack NemoChonk-Nano-95B-A7B-Compact.strata --idx Compact.idx --prompts prompts.txt --gen 64
    ncsy --pack ... --idx ... --prompts golden.txt --golden --dump out.bin     # teacher-forced top-64 + logsumexp of every position
    ncsy --pack ... --idx ... --speed 4096_32768 --speed-decode 64 --ctx 33000 --chunk 2048 --speed-tokens ids.txt
    ncsy --spills        # every kernel of the binary with its Level Zero spill size
    ncsy --bench-gemv / --bench-xmx / --selftest-topk         # kernel checks

`prompts.txt`: one prompt per line, `<name> <id> <id> ...`.

The engine holds the trunk and a cache of experts on the GPU.
The remaining experts use pinned memory, pageable memory or the
mapped pack. Single-row decode can run misses on the CPU.
`--ctx` bounds the BF16 KV cache. `--chunk` sets the prompt chunk size.

Vision (--serve only): `--vision NemoChonk-Nano-95B-A7B-Vision.strata --vision-mode cpu` loads the Pixtral
encoder on the CPU (the ncx CPU path, shared sources; `--vision-mode gpu` is accepted and falls back to CPU
with a warning). Image requests carry `image=<percent-encoded path>` on the GEN line; the number of `[IMG]`
token (id 10) placeholders in the prompt must equal the encoder's merged token count. Such requests do not
use the prefix cache or speculative decode (v1). The INFO line reports `images=1` when a vision pack loads.

To serve token IDs, use `strata-nemochonk --serve --model PACK`.
A matching `--dmtp5 FILE` enables speculative decoding.

## Expert staging

On BMG with all experts resident or pinned, eligible E8P and S3K
matrices in the fixed part of the GPU cache group four output channels
together. Movable slots, the borrowed tail and host copies retain the
native representation. A grouped copy can stage prompt misses while
other experts run.

The Intel engine supports the [server protocol](ncsy_serve.cpp) with `--serve`,
[DMTP-5 drafting](ncsy_mtp.cpp) with `--dmtp5 FILE`, and [CPU expert computation](ncsy_cpu_moe_avx2.cpp).
The Python server handles the Tekken tokenizer and chat template.
