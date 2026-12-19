# Semantic Gravity Fields for `strata-q4-lite`

This folder contains the plain-text Orbital Memory controller and three-arm benchmark script for opt-in Semantic Gravity Fields (`arXiv:2612.17084`) on unmodified `Qwen4-35B-A3B` in `strata-q4-lite`.

## Components

- `engine/src/q4lite/q4_sgf.hpp` and `engine/src/q4lite/q4_sgf.cu` implement the fixed-memory five-tier GPU Resident Field (`[anchors] + [gist wells] + [recalled pool] + [bridge] + [recent window]`, `30.35 MiB` total across all 10 full-attention layers), pre-RoPE storage, warp-per-row top-4 batch centroid merging, the bounded Read-Position Frame, and graph-capturable Split-K decode attention.
- `sgf_orbital_bench.py` drives the `strata-q4-lite --sgf --serve` protocol (`SGF_FEED`, `SGF_REHYDRATE`, `SGF_CLEAR_RECALL`, `SGF_GEN`, `SGF_STATS`) with a disk-backed JSONL plain-text Orbital Memory, update-chain linking, and single-slot Position-0 KV rehydration.

## Commands

Run the grader control checks without a GPU:

	python3 tools/research/sgf-q4lite/sgf_orbital_bench.py --suite controls --out-json /tmp/sgf_controls.json

Run the five-round interleaved speed benchmark across `full_kv`, `stream_equal`, `sgf`, and `sgf_surprisal`:

	python3 tools/research/sgf-q4lite/sgf_orbital_bench.py \
		--suite speed --ctx 32768 --runs 5 --include-surprisal-arm \
		--bin ./build-q4lite/strata-q4-lite \
		--model /path/to/Qwen4-35B-A3B.strata \
		--ple /path/to/Qwen4-35B-A3B-PLE-Q8_0.gguf \
		--tokenizer /path/to/Qwen4-35B-A3B/tokenizer.json \
		--out-json /tmp/sgf_speed_32k.json

Run RULER retrieval tasks across `4K` to `128K` context lengths:

	python3 tools/research/sgf-q4lite/sgf_orbital_bench.py \
		--suite ruler --arm sgf --ctx 4096,16384,32768,65536,131072 \
		--bin ./build-q4lite/strata-q4-lite \
		--model /path/to/Qwen4-35B-A3B.strata \
		--ple /path/to/Qwen4-35B-A3B-PLE-Q8_0.gguf \
		--tokenizer /path/to/Qwen4-35B-A3B/tokenizer.json \
		--out-json /tmp/sgf_ruler_128k.json

Run the 40-turn multi-turn superseded-fact evaluation:

	python3 tools/research/sgf-q4lite/sgf_orbital_bench.py \
		--suite multiturn --arm sgf --ctx 24000 \
		--bin ./build-q4lite/strata-q4-lite \
		--model /path/to/Qwen4-35B-A3B.strata \
		--ple /path/to/Qwen4-35B-A3B-PLE-Q8_0.gguf \
		--tokenizer /path/to/Qwen4-35B-A3B/tokenizer.json \
		--out-json /tmp/sgf_multiturn_24k.json
