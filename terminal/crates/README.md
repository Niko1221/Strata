# The Terminal's Rust programs

One Cargo workspace. Every program goes into the Terminal's `bin` folder. The Python code calls the helpers through one versioned
contract (`strata_control/native_helpers.py`), and a job that moves here leaves Python: there is no second implementation to fall
back to.

| Crate | Program | What it does |
|---|---|---|
| `strata-launcher` | `strata` | Runs `status`, `monitor`, `logs`, `connection`, `config` and `connect` itself; finds the Python that runs the Terminal and hands it every other command line unchanged. |
| `strata-connect` | (library) | The coding apps a Strata server is connected to (OpenCode, Codex CLI, Claude Code, Cline, oh-my-pi, pi, Hermes Agent, OpenClaw, DeepSeek Harness): their tested setup filled in for the server, writing it after a backup, and the check that the server answers the app's prompt and tool call. `strata connect` and the monitor's Connect view. |
| `strata-client` | `strata-client` | Reads a Strata server: the address rules (plain HTTP only to this computer), `/v1/telemetry` bounded and sanitized, saved connections. The library of `strata` and `strata-monitor`; the program is the helper behind `strata_cli/client.py` (`models list --served`, `bench`, `launch`). |
| `strata-monitor` | (library) | The monitor's screens in a terminal (ratatui): Overview, Serving, Requests, Engine, Hardware, Logs and, for `strata launch`, Connect; and the plain text of `strata status`. |
| `strata-gguf` | `strata-gguf` | Reads GGUF headers in bounded memory: `inspect` (import preview), `general-name`, `tensor-types`, `identity` (`strata scan`). Its ggml type table is `terminal/data/ggml_types.json`, which `tools/gguf_reader.py` reads too. Its `model` module reads a whole header (every metadata value with its type, every tensor) and writes GGUF v3 files the way gguf-py does, byte for byte: the preparation tools' files. |
| `strata-prepare` | `strata-prepare` | Prepares downloaded model files for the engine, plain commands setup runs and shows. `iq-pack --gguf <shard 1> --out <folder> [--compat-bf16] [--experts-bin] [--skip-experts] [--base <pack>]` writes the native pack of a model: index.txt and dense.bin (the float tensors in the form the engine reads them, converted exactly or, with `--compat-bf16`, rounded to nearest-even; every conversion in conversions.json), the tokenizer, hadamard.txt for prism.hadamard models, engram_token_map.bin for hy4-flash, native_experts.txt last (the experts' table, per-role shards for a layer split across shards), and experts.bin when asked or for NVFP4 experts (reused when it was cut from these shards, resumed after a stop). `nvfp4-pack --model <checkpoint> --dense-gguf <file> --out <folder>` is the same pack with the routed experts read from NVIDIA's FP4 checkpoint (`tools/nvfp4_local_pack.py prepare` runs it). `tokenizer --gguf <file> --out <folder>` writes `<folder>/tokenizer/` alone (the split rules are `terminal/data/tokenizer_split.json`, which `tools/strata_tokenizer.py` reads too), and `tokenizer --hf <folder> --pre <name> --out <folder>` writes it from Hugging Face's tokenizer files (tokenizer.json, the end-of-text token of tokenizer_config.json, chat_template.jinja: the Qwen4 builds). `qwen4-trunk --gguf <shard 1> --out <file> [--iq1s-as-iq1m]` writes the trunk view of a Qwen4-35B-A3B GGUF (the trunk's blocks alone, the merged tensors split into byte-exact slices of their rows, without the in-file MTP block and the PLE table; a routed-expert IQ1_S tensor written as IQ1_M with the same values on request). `pack-index [--pack <folder>] [-o <file>]` writes the index.txt of a canonical pack (the manifest.json of `strata-pack build` as the flat table the engine's loader reads; the columns and kinds are `engine/include/strata/core/weights.hpp`'s). `mtp-fetch inventory|fetch|verify --out <folder> [--only <text>] [--repo <address>]` reads the draft layer's `mtp.*` tensors out of the BF16 checkpoint (Qwen/Qwen3.8-Flash-Next at its pinned revision, Hugging Face or `HF_ENDPOINT` or ModelScope, or `--repo`) by range requests: the shards' headers, then only the tensors' bytes, each range a 206 with the range asked for, the address a redirect leads to reused, a tensor resumed after a stop, every tensor of a pinned revision checked against its SHA-256 (`verify` keeps its verdict by size and time), a progress line in the form of setup's own download line, a stall said and a crawl given up (exit 6) so the optional layer never holds the install, exit 5 when this computer is offline and 4 when the server did not answer. `gsq-mtp-patch --file <shard 1> --offset N --size N --sha256 <new> --url <address>...` brings a GSQ-RCO file to its new draft layer by fetching only its last stretch, the whole file checked against the new SHA-256 before anything is written and again after. Both follow the network rule of `strata-net`. `mtp-pack --src <folder> --out <file> [--experts q2_0|q4_0|iq4_nl|q8_0]` packs the draft layer's `mtp.*` tensors fetched by `mtp-fetch` into a GGUF (the routed experts quantized, an expert at a time; the 1-D norms F32, the rest BF16) with `<file>.report.json` beside it. `mtp-rt --gguf <file> --out <folder>` writes the draft layer's runtime from that GGUF: dense.bin and dense.txt, and experts.bin in the S2 layout (Q2_0 experts) or as the GGUF holds them (with experts.txt). `qwen4-mtp-rt --gguf <file> | --safetensors <file> --out <folder> [--experts native|iq4_nl|q4_0|q8_0] [--norm-offset <x>]` writes the same runtime from a Qwen4 MTP block: `blk.<trunk>` of a qwen4exp GGUF, or a Hugging Face head. `qwen4-strata-gguf --strata <tier>.strata --hf-dir <folder> --ple-gguf <file> --out <file>` converts a Qwen4-35B-A3B .strata tier to the dense half of a qwen4exp GGUF (the header from the .strata's config, the tokenizer files and the PLE table; the routed experts stay in the .strata, named by `qwen4exp.strata_experts`; `Q4S_ROT`, `Q4S_DENSE` and `Q4S_Q8` choose the dense forms), `qwen4-pack-fix <pack> [--q4s --strata <file>]` sets that pack's native_experts.txt to the Metal engine's placeholder experts or writes it as v6 from the .strata's expert directory, `qwen4-mtp-strata-gguf` and `qwen4-mtp-strata-rt --strata <file> --out <path>` make the draft layer's GGUF (Metal) and runtime (main engine) from MTP.strata, and `qwen4-vision-gguf --strata <file> --out <file> [--check-template <mmproj>]` the picture reader's mmproj from Vision.strata. `dflash2-pack <model.safetensors> <config.json> <out> [--q4_0] [--q4_0-selector]` writes the DFlash2 drafter's runtime file (DF2P: the matrices as Q8_0 or Q4_0, the norms and base kernels as F32, the selector's codebooks as BF16 or Q4_0 rows), and `dflash2-selector <pack> <out>` rewrites a finished Q4_0 pack's codebooks as Q4_0 rows. `metal-repack --shard1 <shard 1> --out <file> [--verify]` writes Unsloth's multi-shard set as one GGUF for the Metal engine (shard 1's metadata, every tensor but the n-gram table, the dense ones first, then each layer's experts, each on a 16 KiB boundary; synced every GiB and kept out of the page cache, `<out>.repack.lock` holding its id while it runs), and `stream-experts --gguf <file> [--out <file>] [--verify] [--size]` the experts' streaming copy `<gguf>.experts` of a 48-layer, 512-expert model. `strata-pack build --gguf <shard 1> --out <folder> [--layers N] [--skip-hash] [--force]` writes the canonical pack of a Q2_0 model for the AVX-512 kernel (docs/pack-format.md: experts.bin in the kernel's blob layout with experts.json, dense.bin and embd.bin with every other tensor as codes, scales and offsets in separate planes, manifest.json last; refused over another pack unless `--force`), `strata-pack verify --gguf <shard 1> --out <folder> [--limit N] [--expert-every N]` decodes it from disk and compares it with the source bit for bit, and `strata-pack info --out <folder>` summarises it. `inspect <source> [<variant>]` (setup's `--inspect`) tells what a GGUF is and whether Strata runs it from its headers alone, read by range requests under the network rule for a remote file (`ms:owner/repo`, `hf:owner/repo` with `HF_ENDPOINT` honoured, an address, a file or a folder; several variants without one chosen are listed): the real storage of every weight group, then the verdict against the files setup installs (`terminal/data/gguf_fingerprints.json`, exit 2 when Strata cannot run it); `inspect --fingerprints <file>` remakes that table from ModelScope. They replace `tools/iq_pack.py`, the two extractions of `tools/strata_tokenizer.py` (from a GGUF and from Hugging Face's files), `tools/qwen4_split_gguf.py`, `tools/pack_index.py`, `tools/mtp_pack.py`, `tools/mtp_rt.py`, `tools/qwen4_mtp_rt.py`, `tools/qwen4_strata_to_gguf.py` (with `qwen4_gguf_meta.py` and `qwen4_strata_reader.py`), `tools/qwen4_strata_pack_fix.py`, `tools/qwen4_mtp_strata_to_gguf.py`, `tools/qwen4_mtp_strata_rt.py`, `tools/qwen4_vision_strata_to_gguf.py`, `tools/dflash2_pack.py`, `tools/mtp_fetch.py`, `tools/gsq_mtp_patch.py`, the engine's `metal/tools/metal_repack.py` and `metal/tools/stream_experts.py`, `tools/strata_pack.py` (with `tools/canonical_xcheck.py`, `tools/pack_layer.py` and `ref/load.py`), and `tools/strata_inspect.py` (with the vendored `tools/quantscope.py`), whose outputs they write byte for byte (only the tool's name in a header changes, and a dense GGUF's `ssm_a`, -exp(A_log), may differ from numpy's float32 exponential in the last bit), so what they made before stays current (`prepared_files`). The dequantizers (every ggml type a GGUF of ours can hold) are bit for bit `tools/strata_quants.py`'s, from the codebooks of `tools/format_tables`, and so are the quantizers (Q8_0, Q4_0, IQ4_NL, the Q2_0 scale search, BF16), down to numpy's pairwise sums. A packing run stops when the process named by `STRATA_EXIT_WITH_PARENT` ends. In the desktop app's install it is the one program besides the bundled Python tools that setup may run. |
| `strata-machine` | `strata-machine` | Reads this computer: `memory` gives the total and available RAM in bytes, and the limit of a Linux container (cgroup v1 or v2), whose clean file cache counts as available. On macOS available is vm_stat's free, inactive and speculative pages; on Windows it comes from the system through `sysinfo`. Setup, `strata tune` and the split engine read the RAM only here (`strata_control/machine.py`). `cpu` gives the processor's name (/proc/cpuinfo, lscpu on Arm, the registry on Windows), the instruction sets the engine builds are chosen by (AVX-512 with VNNI and VBMI, AVX2, AVX, SSE4.2 with POPCNT, from CPUID with the OS support) and the performance and efficiency cores of a hybrid CPU and the sockets (Linux's sysfs; gdt-cpus on Windows); setup, `strata tune` and `strata doctor` read the processor there. `nvidia` lists the NVIDIA cards from nvidia-smi (number, name, memory, free and used memory in MiB, compute capability, driver), and `nvidia-display`, `nvidia-mode` and `nvidia-link` give one card's desktop, compute mode and PCIe link; setup, `strata tune`, the split engine, hy4-flash's plan and the MCP tool read the NVIDIA cards there. `amd <sysfs root>` lists the AMD GPUs of the kernel's KFD topology (architecture, SIMD count, product name, VRAM and GTT in bytes, PCI id) and `amd-pci <sysfs root>` the AMD display devices of class/drm; on Windows `video-controllers` lists the display adapters (Win32_VideoController, one PowerShell start, read as UTF-8) and `display-drivers` the display-class registry entries (VRAM past 4 GiB). Setup names the cards and counts an APU's unified memory from these; the MCP tool reads the KFD topology and the adapters there too. |
| `strata-fetch` | `strata-fetch` | Every request of the install, update and launch path, under the network rule of `strata-net` (`strata_control/fetch.py` calls it). `get <job>` fills a `.part` over ranged connections: the finished pieces are listed in `<part>.chunks`, so a stopped download continues; every answer must be exactly the range asked for, of the same file (ETag); at the end a slow piece is read by a second connection too, a crawling connection is asked again, and with a pace floor the download ends for a faster source. `single <job>` reads a file (an address or a path) in one stream resumed from its size: a server that does not answer the first request, a refused certificate, an HTTP error, more bytes than the file has or a `.part` that cannot be written end it at once (with `full`, `quota` or `read_only` when its drive has no room), a broken connection is resumed while bytes keep coming. `read <request>` makes one small request (a document, a listing, a HEAD) and answers its status, headers and body (base64) or why it brought none; `measure <test>` reads ranges of a big file side by side for a few seconds and gives the pace; `repair <job>` compares a finished file with the server and writes again only the blocks that differ, `range-total <url> <times>` gives a length from a one-byte ranged GET, and `hash <file>` gives the SHA-256 and the size of a file: every file checksum of the Terminal is computed there (`fetch.sha256`). A job is one JSON argument: the address, the path, the length and what the command needs (setup's tuning for the pieces), with the rule's times that differ from its own and the hosts given up earlier in the run, which the answer gives back. The Hugging Face token comes from the environment (`HF_TOKEN`), never from the command line, and goes only to Hugging Face's hosts. |
| `strata-net` | (library) | What every program that reaches the network shares: the TLS (the system's certificates: rustls with the system's store on Linux, the platform's own TLS on Windows and macOS) and the network rule (`rule`): each try waits at most 12 s, then 30 s on the one retry, for its connection and the answer's headers; a clear answer (no such host, refused, no route, a refused certificate, an HTTP error other than 408, 429 and 5xx) is final at once; a host given up after both tries is not asked again for 10 minutes in the same run (a program that asks carries them to the next one); a refused host is written to `net/refused-hosts.json` in Strata's state folder and removed by its first answer, and a read nobody asked for by name fails at once for a host there; a read that gets no byte for 60 s ends its connection and a download ends after 5 minutes without a new byte; a line names a host that has not answered after 5 s, then every 10 s. Its words are `terminal/data/net_words.json`, which `strata_control/fetch.py` reads too for the sentences it says. |
| `strata-helper` | (library) | The helper contract below, shared by every helper program, and JSON written as Python's `json.dumps` writes it (separators, indentation, float digits). |

## Where the programs are

- In a Terminal archive (and the desktop app's Control, which is one): `bin/`, built by `tools/packaging/package_terminal.py`
  for the target (`RUST_TARGETS`: static musl on Linux, so no glibc floor). A Linux builder adds that target once:
  `rustup target add x86_64-unknown-linux-musl`. TLS is the system's on Windows and macOS, and rustls with ring on Linux: ring has
  C parts, so a Linux build needs a C compiler (`CC_<target>`, else `cc`).
- In a source checkout, `setup.sh` and `START-HERE.bat` build them into `terminal/bin` before they start `setup.py`, every time (an
  unchanged build takes about a second), and again after `--update` pulls new code. By hand, from `terminal`:

  ```sh
  for main in crates/*/src/main.rs; do
    CARGO_TARGET_DIR=crates/target cargo install --quiet --locked --root . --path "${main%/src/main.rs}"
  done
  ```

  `terminal/bin/strata` then starts the checkout's `strata.py`, with its `.venv`.
- `STRATA_NATIVE_HELPER_DIR` names another folder for the helpers. `tools/check` uses it: it builds the workspace into its scratch
  folder before the Python steps.

## The launcher

`status`, `monitor`, `logs`, `connection`, `config` and `connect` never reach Python: the launcher runs them, and their options,
messages, exit codes and JSON are those of the Python commands they replace. The one exception is a command with no `--url`,
`--connection`, `STRATA_URL` or `STRATA_CONNECTION` (for `connect`: not everything given, or a `--preset`): it asks
`python -m strata_cli.launch.running [--preset NAME]` once for the running `strata launch` (address, key, model, context), and reads
the default address when there is none (or no Python). `strata launch` runs `strata monitor` with hidden options (`--launch-result
FILE`, `--connect-info FILE`, `--view N`, `--note-file FILE`, `--last-run TEXT`, `--notice TEXT`): the Connect view sets apps up for
the launch in the info file (its key is the monitor's credential), and the monitor writes what it ended with (`keep`, `stop`, or
`update` and its view) to the result file; launch runs the update before it opens the monitor again.

For every other command, `strata` looks for `strata.py` in its own folder, then in the parent folder (`<root>/bin/strata`). It follows a link on PATH into
the installation. It takes the first usable Python in this order:

1. `STRATA_PYTHON`. It always wins. It must be a file that can run, or the launcher stops.
2. The private runtime of the installation: `<root>/python/bin/python3` (Windows: `<root>\python\python.exe`). The launcher sets
   `PYTHONNOUSERSITE=1` and removes `PYTHONHOME` and `PYTHONPATH` for it.
3. The virtual environment of a source checkout: `<root>/.venv` (setup.sh, START-HERE.bat).
4. A Python 3.10 or newer: `python3` or `python` on PATH and the usual macOS places (Windows: `py -3`, then `python`).

On Windows it also sets `PYTHONUTF8=1`. On Unix Python replaces the launcher (exec). On Windows the launcher waits for Python,
ignores Ctrl+C itself and returns Python's exit code. Every failure of the launcher itself is exit code 5 with one line on stderr.

What changed from the scripts that archives up to 0.2.31 carried (`bin/strata`, `bin/strata.cmd`, `bin/strata-direct.ps1`):

- The arguments reach Python exactly as typed on Windows too. `strata.cmd` let cmd.exe re-read `& | < > ^`.
- On Linux and macOS a source checkout's `.venv` is used, as on Windows.
- The launcher does not check the API server's packages before `serve` and `bench`. `strata.py` already does it, and its message
  names the missing package.

An installation made before keeps its scripts: `strata update` changes Control, not the install's `bin` folder. Both start the
same `strata.py`.

## The helper contract

`strata-<name> --strata-protocol 1 <command> <args...>` prints exactly one JSON object: `{"protocol": 1, "ok": true, "result": {...}}`
or `{"protocol": 1, "ok": false, "error": {"code": N, "message": "..."}}`. Any other command line is a usage error: exit 2, nothing
on stdout. Python checks the shape of every `result`, bounds the time and the size of the answer, and shows the `message` of a
refusal as it is.

A long command (a download, the SHA-256 of tens of GB) is run by `native_helpers.stream`: no time limit, and before its answer it
sends events, one line `{"protocol": 1, "event": {...}}` each, which Python checks and hands on as they come. It runs in its own
process group, so Ctrl+C reaches Python only; Python then closes the command's input, which is how a stop is asked (`Stop`), and
the command ends cleanly with the refusal 130 `stopped`. A caller's own stop (the updater's Cancel) closes the input the same way,
after the next event.

## Rules

- Edition 2024, Rust 1.96 or newer.
- No unsafe code and no unused code: `unsafe_code` is forbidden and `unused` is an error for every crate (`Cargo.toml`).
- Clippy with warnings as errors, and `cargo fmt`.
- Only item documentation (`///`), short: no file headers, no inline comments.
- Code, comments and messages in English.

## Check

```sh
python tools/check --only rust
```

It runs `cargo fmt --check`, clippy and `cargo test`; GitHub's Checks workflow runs it on Linux, Windows and macOS. The launcher's
end-to-end tests (`strata-launcher/tests`) start the built program against fake installations and run on Linux and macOS; its search
order is tested on every system.
