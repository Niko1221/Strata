// The Xing4.0-29B-A4B engine entry: the CLI and the `--serve` line protocol (`GEN` / `T` / `DONE`).
#pragma once

namespace strata::xing4_0 {

/// `strata --native model.gguf [--serve] ...`; see run.cpp for the accepted flags.
int run(int argc, char** argv);

}  // namespace strata::xing4_0
