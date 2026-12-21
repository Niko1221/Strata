// Host-only prefix matching and bounded rewind for the Muse serve loop.
//
// PR #60 staged its own copy of this header under glimmer/hip/.  This tree keeps ONE
// implementation (engine/src/museglimmer/muse_prefix.hpp, the version the checkpoint-ring
// unit test exercises), so the HIP engine shares it rather than forking it.  The HIP path
// only needs prefix::available(); the two implementations agree on its semantics.
#pragma once

#include "../../museglimmer/muse_prefix.hpp"
