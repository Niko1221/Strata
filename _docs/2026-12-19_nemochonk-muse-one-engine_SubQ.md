# NemoChonk and Muse-Glimmer in the one engine binary - 2026-12-19 - SubQ

## Overview

The release engine is ONE program, strata.exe, carrying both NemoChonk (nemochonk) and Muse-Glimmer
(muse-glimmer) behind the same main entry.  The separate strata-nemochonk executable is gone; the
strata-nemochonk runner library and its CUDA forward link into strata, and a nemochonk GGUF is
dispatched to it.  Muse-Glimmer is linked into strata too and dispatched for a muse-glimmer GGUF.

## Background and requirements

- Owner: "the release distributes ONE engine binary, strata.exe, with NemoChonk integrated - not a
  second strata-nemochonk.exe", extended to Muse-Glimmer.
- Every other family's path stays byte-identical: dispatch only on the model's architecture.

## Assumptions and decisions

- STRATA_BUILD_NEMOCHONK now defaults ON (it was OFF, opt-in).  The owner requirement puts the
  family in the release binary; the option still allows a build without it.
- The standalone strata-muse-glimmer development executable stays (the Muse module's own area uses
  it); the released binary is strata.exe either way.  A later packaging step can drop it.
- engine/src/muse_glimmer was NOT edited.  Its entry point `int strata::muse_glimmer::run(int,
  char**)` exists (src/muse_glimmer/forward.hpp:121) but there is no public header, so generate.cpp
  forward-declares it.  A public strata/muse_glimmer/engine.hpp is the clean follow-up.

## Files changed

- engine/CMakeLists.txt - NemoChonk: removed the strata-nemochonk target, default ON; Muse: link
  strata_muse_glimmer into strata + STRATA_HAVE_MUSE_GLIMMER.
- engine/src/nemochonk/nemochonk_main.cpp - messages/usage say `strata` (one engine).
- engine/src/nemochonk/nemochonk_cli.cpp - deleted (the second executable's main).
- engine/src/program/generate.cpp - NemoChonk dispatch (4564), Muse-Glimmer dispatch (4576), the
  Muse entry declaration (230), `--families` lists both (4390-4393).
- terminal/serve/nemochonk_kind.py, server.py, test_nemochonk_kind.py - the exe is the one engine;
  the family is decided by the arch (an old strata-nemochonk build is still recognised).
- terminal/strata_control/nemochonk_family.py - local_engine finds strata.exe / the installed
  engine component / PATH.
- terminal/setup.py, strata_control/models.py, strata_cli/launch/runner.py, tools/strata_mcp.py -
  wording and the family's engine name.

## Commands run

```text
cmake -S engine -B H:\Strata\default-on-build-subq -DSTRATA_BUILD_NEMOCHONK=ON
cmake --build H:\Strata\default-on-build-subq --target strata nemochonk_forward_test muse_glimmer_test --parallel 5
H:\Strata\default-on-build-subq\nemochonk_forward_test.exe
H:\Strata\default-on-build-subq\muse_glimmer_test.exe --emit-model D:\Strata-build\fixtures\muse-tiny.gguf
H:\Strata\default-on-build-subq\nemochonk_forward_test.exe --emit-model D:\Strata-build\fixtures\nemochonk-tiny.gguf
H:\Strata\default-on-build-subq\strata.exe --families
H:\Strata\default-on-build-subq\strata.exe --model D:\Strata-build\fixtures\muse-tiny.gguf --tokens 1,2 --n 1
"GEN 2 1,2" | H:\Strata\default-on-build-subq\strata.exe --model D:\Strata-build\fixtures\nemochonk-tiny.gguf --serve --ctx 64
py -m pytest terminal/tests/terminal -k nemochonk
py -m pytest terminal/serve/test_nemochonk_kind.py terminal/serve/test_nemochonk_dialect.py
```

## Test and verification results

- nemochonk_forward_test: ALL PASSED (CUDA forward agrees with the CPU reference, worst relative
  logit difference 6.94e-17, RTX 5060 Ti).
- strata.exe (157,394,432 bytes): `--families` -> `qwen4exp qwen35moe nemochonk muse-glimmer`.
- NemoChonk serve handshake: `READY 64 stop`, then `PP`/`T`/`DONE` for two GEN requests, exit 0.
- Muse-Glimmer fixture through the same exe: `gen: 3`, exit 0.
- pytest terminal/tests/terminal -k nemochonk: 4 passed, 6309 deselected.
- pytest terminal/serve/test_nemochonk_kind.py test_nemochonk_dialect.py: 10 passed.
- Muse-Glimmer's own muse_glimmer_test: its CUDA cases fail (8: "invalid argument", "the model has
  no tensor output_norm.weight") in the module's own area; the CPU reference cases pass.  Not
  caused by the dispatch; no muse_glimmer source was edited.

## Residual risks

- The real MXFP4 NemoChonk weights were not run: H:\Strata\models\nemochonk-obl-mxfp4 holds no
  complete .gguf (the download is incomplete).  Only the synthetic F32 fixture was run.
- The Muse-Glimmer runner has no --serve mode yet, so serve cannot drive it until its owner adds
  one; the dispatch proves the CLI path (--tokens).
- app/host's EngineWarning.tsx still describes NemoChonk as a separate engine program (the app was
  not built or tested here).
- HIP / SYCL / Metal builds were not built; only the CUDA 13.5 (sm_86;120) build was.
- H: was full for part of the session (link failures were disk, not code); the final build is the
  H: build after space was freed.

## Next recommended actions

1. Add a public strata/muse_glimmer/engine.hpp (run's declaration) and include it from generate.cpp.
2. Add a --serve mode to the Muse-Glimmer runner so serve can start it.
3. Run the MXFP4 model end to end when its download completes; compare with the reference.
4. Update the app's engine warning for the one-engine reality.