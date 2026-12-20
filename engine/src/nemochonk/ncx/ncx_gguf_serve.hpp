// ncx_gguf_serve.hpp - community GGUF support for the ncx runtime (issue #10327).
//
// ncx reads .strata v3.1 packs; a community NemoChonk GGUF stopped at "not a .strata file" (ncx_pack.cpp). The native GGUF
// reader of PR #10138 (NcEngine + NcGgufDir, nemochonk_core) is linked into ncx already, so a GGUF model is routed to it:
// the same --serve line protocol as the pack runtime, or the OpenAI HTTP server when --port is given.
#pragma once
#include <string>

namespace ncx {

// true when PATH is a GGUF file (the "GGUF" magic at offset 0) or a directory whose first .gguf shard (sorted) carries it
bool gguf_model_detected(const std::string& path);

// re-parses argv with the strata-nemochonk GGUF flag set (--model, --ctx, --gpus, --gpu-ids, --kv, --mmproj, --mtp*, --port,
// --host, --served-model-name, ...; unknown flags are ignored with a note) and serves the GGUF through the native reader.
// Returns the process exit code. Only called once gguf_model_detected() matched.
int gguf_serve_main(int argc, char** argv);

}  // namespace ncx
