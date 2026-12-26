#pragma once
// ncsy_serve.hpp - the Strata engine line protocol (stdin/stdout) on the ncsy runtime, with conversation prefix reuse.
//
//   out:  INFO ...            once, then  READY <max_ctx> stop
//   in :  GEN <max_new> [temperature=F] [top_p=F] [min_p=F] [top_k=N] [seed=N] [prefill=1] [predict=ids] <comma separated token ids>
//         STOP | QUIT | EXIT
//   out:  RESUME <n>          prompt tokens served from the cache (only when n > 0)
//         PP <done> <total> <ms> <tok/s>
//         T <id>              one per generated token
//         DONE <gen> <prompt_tokens> <pp_ms> <tg_ms> <finish> <mtp_acc> <mtp_drafted> <reused> <expert_hits> <expert_lookups> <pred_drafted> <pred_accepted>
//         ERR <code>
//
// Same lines as the ncx (CUDA) serve loop. The attention KV (keys, values, indexer keys) is positional and append-only, so a prefix of
// length L is reused by setting past = L. The recurrent GDP state cannot be rolled back, so the engine keeps checkpoints of it (host RAM) at
// every 4096 prompt tokens, the end of each prompt and the end of each generation; a request resumes from the checkpoint with the longest
// token prefix common to the new prompt (it must leave >= 1 token to forward, to get logits). A checkpoint is dropped when a later request
// overwrote the KV beyond its common prefix.
#include "ncsy_engine.hpp"

namespace ncsy {

struct ServeOpts {
    bool prefix_cache = true;
    int max_ckpts = 8;
};

// returns the process exit code
int run_serve(Engine& e, const ServeOpts& so);
int run_serve_dual(Engine& e0, Engine& e1, const ServeOpts& so);
int run_serve_multi(Engine& e0, Engine* e1, const ServeOpts& so, int num_slots);

}  // namespace ncsy
