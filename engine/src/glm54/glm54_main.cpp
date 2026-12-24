// engine/src/glm54/glm54_main.cpp
// strata-glm54 — the dedicated GLM-5.4 (glm-loop) family launcher.
//
// The engine math lives in the universal runner (engine/src/universal_gguf/, the verified
// oracle: absorbed MLA + DSA indexer + loop gates + sigmoid-MoE, GSQ-RCO quants). This
// program is the family face: it pre-sets the GLM-5.4 defaults so a plain invocation does
// the right thing, forwards every other flag, and answers the standard engine protocol.
//
//   strata-glm54 --model GLM-5.4-...-00001-of-00005.gguf [--serve] [--gpus 0,1]
//                [--drafting dflash2 --draft-model glm54-dflash2.pack]
//                [--ngram-table engram.gguf] [--ctx N]
//
// Defaults applied here (overridable by explicit flags):
//   --gpus 0,1          both cards (layer split proportional to free VRAM)
//   --ctx 8192
//   --drafting dflash2  forward pack settings only when --draft-model is present
#include "universal_engine.hpp"
#include "glm54_engine.hpp"

#include <cstring>
#include <string>
#include <vector>

int strata::glm54::run(int argc, char** argv) {
    std::vector<std::string> args;
    args.reserve(static_cast<size_t>(argc) + 4);
    args.push_back("strata-glm54");
    bool gpus = false, ctx = false, drafting = false, pack = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        args.push_back(a);
        if (a == "--gpus" || a == "--device") { gpus = true; if (i + 1 < argc) args.push_back(argv[++i]); }
        else if (a == "--ctx" || a == "-c") { ctx = true; if (i + 1 < argc) args.push_back(argv[++i]); }
        else if (a == "--drafting" || a == "--draft") { drafting = true; if (i + 1 < argc) args.push_back(argv[++i]); }
        else if (a == "--draft-model" && i + 1 < argc) { pack = true; args.push_back(argv[++i]); }
    }
    if (!gpus) { args.push_back("--gpus"); args.push_back("0,1"); }
    if (!ctx) { args.push_back("--ctx"); args.push_back("8192"); }
    if (pack && !drafting) { args.push_back("--drafting"); args.push_back("dflash2"); }

    std::vector<char*> argv2;
    argv2.reserve(args.size());
    for (auto& a : args) argv2.push_back(a.data());
    argv2.push_back(nullptr);
    return strata::universal::run_glm54(static_cast<int>(argv2.size() - 1), argv2.data());
}
