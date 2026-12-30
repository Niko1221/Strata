#pragma once
// chain_settings_sm120.hpp — settings of single launches, measured inside the complete decoders. Written by make_chain_settings.py: do not edit.
// Included by chain_settle_sm120.hpp, which explains the rows. A row without fields: searched, and the kernel's default won.
// Step times are GPU times with synthetic weights in the real shapes and formats and with every expert present. Where a model does not fit on the card, the time to fetch
// experts comes on top.
// Measured:
//   RTX PRO 6000 qwen4 M = 1: 2295 -> 2257 us per step; launches with 86% of the step's time searched, of 86% that have settings; driver 595.91.07; measured with version 3b6890b183cb, the same machine code and start values on this card
//   RTX PRO 6000 qwen4 M = 4: 3566 -> 3513 us per step; launches with 87% of the step's time searched, of 87% that have settings; driver 595.91.07; measured with version 3b6890b183cb, the same machine code and start values on this card
//   RTX PRO 6000 nemochonk M = 1: 2602 -> 2565 us per step; launches with 81% of the step's time searched, of 81% that have settings; driver 595.91.07; measured with version 21f99520e12b, the same machine code and start values on this card
//   RTX PRO 6000 nemochonk M = 2: 3107 -> 3032 us per step; launches with 84% of the step's time searched, of 84% that have settings; driver 595.91.07; measured with version 21f99520e12b, the same machine code and start values on this card
//   RTX PRO 6000 nemochonk M = 3: 3609 -> 3521 us per step; launches with 86% of the step's time searched, of 86% that have settings; driver 595.91.07; measured with version 21f99520e12b, the same machine code and start values on this card
//   RTX PRO 6000 hy41 M = 1: 8218 -> 8104 us per step; launches with 96% of the step's time searched, of 96% that have settings; driver 595.91.07; measured with version 2476a44ca827, the same machine code and start values on this card
//   RTX PRO 6000 hy41 M = 2: 9258 -> 9079 us per step; launches with 96% of the step's time searched, of 96% that have settings; driver 595.91.07; measured with version 2476a44ca827, the same machine code and start values on this card
//   RTX PRO 6000 hy41 M = 3: 10146 -> 9966 us per step; launches with 96% of the step's time searched, of 96% that have settings; driver 595.91.07; measured with version 2476a44ca827, the same machine code and start values on this card
//   RTX PRO 6000 hy41 M = 4: 11537 -> 11052 us per step; launches with 97% of the step's time searched, of 97% that have settings; driver 595.91.07; measured with version 2476a44ca827, the same machine code and start values on this card
//   RTX 5090 qwen4 M = 1: 2270 -> 2262 us per step; launches with 86% of the step's time searched, of 86% that have settings; measured with version d2a05984265a, the same machine code and start values on this card
//   RTX 5090 qwen4 M = 4: 3533 -> 3525 us per step; launches with 88% of the step's time searched, of 88% that have settings; measured with version d2a05984265a, the same machine code and start values on this card
//   RTX 5090 nemochonk M = 1: 2582 -> 2557 us per step; launches with 81% of the step's time searched, of 81% that have settings; measured with version 21f99520e12b, the same machine code and start values on this card
//   RTX 5090 nemochonk M = 2: 3060 -> 3032 us per step; launches with 84% of the step's time searched, of 84% that have settings; driver 595.99.02; measured with version 21f99520e12b, the same machine code and start values on this card
//   RTX 5090 nemochonk M = 3: 3601 -> 3548 us per step; launches with 86% of the step's time searched, of 86% that have settings; driver 595.99.02; measured with version 21f99520e12b, the same machine code and start values on this card
//   RTX 5090 hy41 M = 1: 8071 -> 8018 us per step; launches with 96% of the step's time searched, of 96% that have settings; the model does not fit on this card: synthetic step with shared buffers; driver 595.99.02; measured with version 2476a44ca827, the same machine code and start values on this card
//   RTX 5090 hy41 M = 2: 9128 -> 9044 us per step; launches with 96% of the step's time searched, of 96% that have settings; the model does not fit on this card: synthetic step with shared buffers; driver 620.85.02; measured with version 2476a44ca827, the same machine code and start values on this card
//   RTX 5090 hy41 M = 3: 10026 -> 9972 us per step; launches with 96% of the step's time searched, of 96% that have settings; the model does not fit on this card: synthetic step with shared buffers; driver 620.85.02; measured with version 2476a44ca827, the same machine code and start values on this card
//   RTX 5090 hy41 M = 4: 11352 -> 11073 us per step; launches with 96% of the step's time searched, of 96% that have settings; the model does not fit on this card: synthetic step with shared buffers; driver 595.99.02; measured with version 2476a44ca827, the same machine code and start values on this card
//   RTX 5080 qwen4 M = 1: 3683 -> 3472 us per step; launches with 88% of the step's time searched, of 88% that have settings; driver 595.91.07; measured with version 3b6890b183cb, the same machine code and start values on this card
//   RTX 5080 qwen4 M = 4: 6088 -> 5432 us per step; launches with 87% of the step's time searched, of 87% that have settings; driver 595.91.07; measured with version 3b6890b183cb, the same machine code and start values on this card
//   RTX 5080 nemochonk M = 1: 4770 -> 4150 us per step; launches with 86% of the step's time searched, of 86% that have settings; the model does not fit on this card: synthetic step with shared buffers; driver 595.91.07; measured with version 21f99520e12b, the same machine code and start values on this card
//   RTX 5080 nemochonk M = 2: 5452 -> 4884 us per step; launches with 88% of the step's time searched, of 88% that have settings; the model does not fit on this card: synthetic step with shared buffers; driver 595.91.07; measured with version 21f99520e12b, the same machine code and start values on this card
//   RTX 5080 nemochonk M = 3: 6326 -> 5733 us per step; launches with 90% of the step's time searched, of 90% that have settings; the model does not fit on this card: synthetic step with shared buffers; driver 595.91.07; measured with version 21f99520e12b, the same machine code and start values on this card
//   RTX 5070 Ti qwen4 M = 1: 4010 -> 3743 us per step; launches with 88% of the step's time searched, of 88% that have settings; measured with version 3b6890b183cb, the same machine code and start values on this card
//   RTX 5070 Ti qwen4 M = 4: 7148 -> 5965 us per step; launches with 88% of the step's time searched, of 88% that have settings; driver 595.99.02; measured with version 3b6890b183cb, the same machine code and start values on this card
//   RTX 5070 Ti nemochonk M = 1: 5165 -> 4453 us per step; launches with 88% of the step's time searched, of 88% that have settings; the model does not fit on this card: synthetic step with shared buffers; driver 595.99.02; measured with version 21f99520e12b, the same machine code and start values on this card
//   RTX 5070 Ti nemochonk M = 2: 6018 -> 5503 us per step; launches with 90% of the step's time searched, of 90% that have settings; the model does not fit on this card: synthetic step with shared buffers; driver 595.99.02; measured with version 21f99520e12b, the same machine code and start values on this card
//   RTX 5070 Ti nemochonk M = 3: 7135 -> 6312 us per step; launches with 91% of the step's time searched, of 91% that have settings; the model does not fit on this card: synthetic step with shared buffers; driver 595.99.02; measured with version 21f99520e12b, the same machine code and start values on this card
//   RTX 5070 qwen4 M = 1: 4765 -> 4748 us per step; launches with 88% of the step's time searched, of 88% that have settings; the model does not fit on this card: synthetic step with shared buffers; measured with version f76cc696b502, the same machine code and start values on this card
//   RTX 5070 qwen4 M = 4: 8140 -> 7991 us per step; launches with 88% of the step's time searched, of 88% that have settings; the model does not fit on this card: synthetic step with shared buffers; measured with version f76cc696b502, the same machine code and start values on this card
//   RTX 5070 nemochonk M = 1: 5614 -> 5567 us per step; launches with 90% of the step's time searched, of 90% that have settings; the model does not fit on this card: synthetic step with shared buffers; driver 615.71.09; measured with version 21f99520e12b, the same machine code and start values on this card
//   RTX 5070 nemochonk M = 2: 6848 -> 6807 us per step; launches with 91% of the step's time searched, of 91% that have settings; the model does not fit on this card: synthetic step with shared buffers; driver 615.71.09; measured with version 21f99520e12b, the same machine code and start values on this card
//   RTX 5070 nemochonk M = 3: 8226 -> 8108 us per step; launches with 93% of the step's time searched, of 93% that have settings; the model does not fit on this card: synthetic step with shared buffers; driver 615.71.09; measured with version 21f99520e12b, the same machine code and start values on this card
//   RTX 5070 hy41 M = 1: 19514 -> 19453 us per step; launches with 98% of the step's time searched, of 98% that have settings; the model does not fit on this card: synthetic step with shared buffers; driver 615.71.09; measured with version 2476a44ca827, the same machine code and start values on this card
//   RTX 5070 hy41 M = 2: 23552 -> 22171 us per step; launches with 98% of the step's time searched, of 98% that have settings; the model does not fit on this card: synthetic step with shared buffers; driver 595.84; measured with version 2476a44ca827, the same machine code and start values on this card
//   RTX 5070 hy41 M = 3: 25427 -> 24714 us per step; launches with 98% of the step's time searched, of 98% that have settings; the model does not fit on this card: synthetic step with shared buffers; driver 595.84; measured with version 2476a44ca827, the same machine code and start values on this card
//   RTX 5070 hy41 M = 4: 27581 -> 27412 us per step; launches with 98% of the step's time searched, of 98% that have settings; the model does not fit on this card: synthetic step with shared buffers; driver 595.84; measured with version 2476a44ca827, the same machine code and start values on this card
//   RTX 5060 Ti 16 GB qwen4 M = 1: 6749 -> 6660 us per step; launches with 88% of the step's time searched, of 88% that have settings; driver 595.91.07; measured with version 3b6890b183cb, the same machine code and start values on this card
//   RTX 5060 Ti 16 GB qwen4 M = 4: 11705 -> 11002 us per step; launches with 89% of the step's time searched, of 89% that have settings; driver 595.91.07; measured with version 3b6890b183cb, the same machine code and start values on this card
//   RTX 5060 Ti 16 GB nemochonk M = 1: 8073 -> 7962 us per step; launches with 92% of the step's time searched, of 92% that have settings; the model does not fit on this card: synthetic step with shared buffers; measured with version 21f99520e12b, the same machine code and start values on this card
//   RTX 5060 Ti 16 GB nemochonk M = 2: 9870 -> 9504 us per step; launches with 94% of the step's time searched, of 94% that have settings; the model does not fit on this card: synthetic step with shared buffers; measured with version 21f99520e12b, the same machine code and start values on this card
//   RTX 5060 Ti 16 GB nemochonk M = 3: 11956 -> 11454 us per step; launches with 94% of the step's time searched, of 94% that have settings; the model does not fit on this card: synthetic step with shared buffers; measured with version 21f99520e12b, the same machine code and start values on this card
//   RTX 5060 Ti 8 GB qwen4 M = 1: MEASURED ON THE RTX 5060 Ti 16 GB, NOT ON THE 8 GB CARD: 6749 -> 6660 us per step; the gain of the whole step with exactly these settings was confirmed on the 8 GB card itself: 6790 -> 6703 us; launches with 88% of the step's time searched, of 88% that have settings; the model does not fit on this card: synthetic step with shared buffers; driver 595.91.07; measured with version 3b6890b183cb, the same machine code and start values on this card
//   RTX 5060 Ti 8 GB qwen4 M = 4: MEASURED ON THE RTX 5060 Ti 16 GB, NOT ON THE 8 GB CARD: 11705 -> 11002 us per step; the gain of the whole step with exactly these settings was confirmed on the 8 GB card itself: 11766 -> 11052 us; launches with 89% of the step's time searched, of 89% that have settings; the model does not fit on this card: synthetic step with shared buffers; driver 595.91.07; measured with version 3b6890b183cb, the same machine code and start values on this card
//   RTX 5060 Ti 8 GB nemochonk M = 1: MEASURED ON THE RTX 5060 Ti 16 GB, NOT ON THE 8 GB CARD: 8073 -> 7962 us per step; the gain of the whole step with exactly these settings was confirmed on the 8 GB card itself: 8108 -> 8011 us; launches with 92% of the step's time searched, of 92% that have settings; the model does not fit on this card: synthetic step with shared buffers; measured with version 21f99520e12b, the same machine code and start values on this card
//   RTX 5060 Ti 8 GB nemochonk M = 2: MEASURED ON THE RTX 5060 Ti 16 GB, NOT ON THE 8 GB CARD: 9870 -> 9504 us per step; the gain of the whole step with exactly these settings was confirmed on the 8 GB card itself: 9906 -> 9549 us; launches with 94% of the step's time searched, of 94% that have settings; the model does not fit on this card: synthetic step with shared buffers; measured with version 21f99520e12b, the same machine code and start values on this card
//   RTX 5060 Ti 8 GB nemochonk M = 3: MEASURED ON THE RTX 5060 Ti 16 GB, NOT ON THE 8 GB CARD: 11956 -> 11454 us per step; the gain of the whole step with exactly these settings was confirmed on the 8 GB card itself: 12081 -> 11562 us; launches with 94% of the step's time searched, of 94% that have settings; the model does not fit on this card: synthetic step with shared buffers; measured with version 21f99520e12b, the same machine code and start values on this card
//   RTX 5060 qwen4 M = 1: 7366 -> 7033 us per step; launches with 88% of the step's time searched, of 88% that have settings; the model does not fit on this card: synthetic step with shared buffers; driver 595.112.07; measured with version 3b6890b183cb, the same machine code and start values on this card
//   RTX 5060 qwen4 M = 4: 13102 -> 12013 us per step; launches with 89% of the step's time searched, of 89% that have settings; the model does not fit on this card: synthetic step with shared buffers; driver 595.112.07; measured with version 3b6890b183cb, the same machine code and start values on this card
//   RTX 5060 nemochonk M = 1: 8608 -> 8187 us per step; launches with 93% of the step's time searched, of 93% that have settings; the model does not fit on this card: synthetic step with shared buffers; driver 595.112.07; measured with version 21f99520e12b, the same machine code and start values on this card
//   RTX 5060 nemochonk M = 2: 10954 -> 10217 us per step; launches with 94% of the step's time searched, of 94% that have settings; the model does not fit on this card: synthetic step with shared buffers; driver 595.112.07; measured with version 21f99520e12b, the same machine code and start values on this card
//   RTX 5060 nemochonk M = 3: 13453 -> 12425 us per step; launches with 95% of the step's time searched, of 95% that have settings; the model does not fit on this card: synthetic step with shared buffers; driver 595.112.07; measured with version 21f99520e12b, the same machine code and start values on this card
// Row without fields on a card with 60 to 139 SMs, whose rows otherwise name every value: RTX 5070 Ti nemochonk M = 1, output_and_up/joint (the start won). The start values are not the same in every layer, so the row cannot name them; the launch keeps what the kernel chooses.
// Rows with some fields only, because not all of the others are the same in every layer; those stay as the kernel chooses them: RTX 5080 nemochonk M = 2, output_and_up/joint: only dense_cost; RTX 5070 Ti nemochonk M = 2, output_and_up/joint: only dense_cost.

namespace strata::cuda::sm120_v3::chain {

// Versions of the decoders that the rows were measured with (chain_versions.py): Qwen4, NemoChonk, Hy4.1; empty: no rows
inline constexpr const char* kMeasuredWith[] = {"8dfbc2a4868f", "72ce5eb89268", "3b8594501211"};  // host-ported from 62456aed2426 / fe970d44c382 / 812e421589e2 (0 SASS diff)

inline constexpr Row kRows[] = {
    {0, 0, {Model::kQwen4, 0, "", 0u, 0, 0}, {}},  // no card has 0 SMs: keeps the array from being empty
    // RTX PRO 6000 qwen4 M = 1
    {188, 96, {Model::kQwen4, 1, "reads/reads", 0u, 0, 0}, {}},
    {188, 96, {Model::kQwen4, 1, "experts_down/xl", 6u, 2048, 512}, {{"warps", 4}, {"rows", 4}, {"ctas", 564}}},  // 128 registers, 4 warps, 3.0 blocks per SM
    {188, 96, {Model::kQwen4, 1, "matrix/choice", 14u, 248320, 2048}, {}},
    {188, 96, {Model::kQwen4, 1, "matrix/dense", 14u, 248320, 2048}, {}},
    {188, 96, {Model::kQwen4, 1, "state/state", 0u, 0, 0}, {{"warps", 8}, {"rows_per_warp", 16}, {"lazy", 2}}},  // 128 registers, 9 warps, 0.2 blocks per SM
    {188, 96, {Model::kQwen4, 1, "matrix/choice", 13u, 12288, 2048}, {}},
    {188, 96, {Model::kQwen4, 1, "matrix/q5k", 13u, 12288, 2048}, {}},
    {188, 96, {Model::kQwen4, 1, "experts_up/xl", 6u, 1024, 2048}, {{"warps", 16}, {"rows", 2}, {"ctas", 188}}},  // 76 registers, 16 warps, 1.0 blocks per SM
    {188, 96, {Model::kQwen4, 1, "sparse/search", 0u, 0, 0}, {}},
    {188, 96, {Model::kQwen4, 1, "sparse/selected", 0u, 0, 0}, {{"rows", 32}, {"merge_columns", 64}}},  // 64 registers, 8 warps, 0.0 blocks per SM
    {188, 96, {Model::kQwen4, 1, "matrix/choice", 13u, 2048, 4096}, {}},
    {188, 96, {Model::kQwen4, 1, "matrix/q5k", 13u, 2048, 4096}, {{"warps", 4}, {"split", 4}, {"rows", 4}, {"batch", 1}, {"groups", 1}, {"small", 0}}},  // 128 registers, 4 warps, 2.7 blocks per SM
    {188, 96, {Model::kQwen4, 1, "matrix/choice", 23u, 12288, 2048}, {}},
    {188, 96, {Model::kQwen4, 1, "matrix/iqd", 23u, 12288, 2048}, {}},
    {188, 96, {Model::kQwen4, 1, "experts_up/xl", 4u, 1024, 2048}, {}},
    {188, 96, {Model::kQwen4, 1, "matrix/choice", 14u, 2048, 4096}, {}},
    {188, 96, {Model::kQwen4, 1, "matrix/dense", 14u, 2048, 4096}, {{"warps", 4}, {"split", 2}, {"fat_rows", 1}, {"lane_rows", 1}, {"ahead", 2}}},  // 72 registers, 4 warps, 5.5 blocks per SM
    {188, 96, {Model::kQwen4, 1, "matrix/choice", 12u, 12288, 2048}, {}},
    {188, 96, {Model::kQwen4, 1, "matrix/q5k", 12u, 12288, 2048}, {}},
    {188, 96, {Model::kQwen4, 1, "matrix/dense", 30u, 1664, 2048}, {}},
    {188, 96, {Model::kQwen4, 1, "matrix/choice", 23u, 8192, 2048}, {{"kernel", 0}}},
    {188, 96, {Model::kQwen4, 1, "matrix/dense", 23u, 8192, 2048}, {}},
    {188, 96, {Model::kQwen4, 1, "matrix/choice", 12u, 2048, 4096}, {}},
    {188, 96, {Model::kQwen4, 1, "matrix/q5k", 12u, 2048, 4096}, {}},
    {188, 96, {Model::kQwen4, 1, "experts_up/xl", 2u, 1024, 2048}, {}},
    {188, 96, {Model::kQwen4, 1, "experts_down/xl", 5u, 2048, 512}, {}},
    {188, 96, {Model::kQwen4, 1, "experts_down/xl", 4u, 2048, 512}, {}},
    {188, 96, {Model::kQwen4, 1, "experts_up/xl", 3u, 1024, 2048}, {}},
    {188, 96, {Model::kQwen4, 1, "matrix/choice", 13u, 8192, 2048}, {}},
    {188, 96, {Model::kQwen4, 1, "matrix/q5k", 13u, 8192, 2048}, {}},
    {188, 96, {Model::kQwen4, 1, "experts_up/xl", 5u, 1024, 2048}, {}},
    {188, 96, {Model::kQwen4, 1, "ngram/dense", 30u, 10240, 2048}, {}},
    {188, 96, {Model::kQwen4, 1, "matrix/choice", 23u, 2048, 4096}, {}},
    {188, 96, {Model::kQwen4, 1, "matrix/iqd", 23u, 2048, 4096}, {}},
    {188, 96, {Model::kQwen4, 1, "last_read/reads", 0u, 0, 0}, {}},
    {188, 96, {Model::kQwen4, 1, "experts_up/xl", 1u, 1024, 2048}, {}},
    {188, 96, {Model::kQwen4, 1, "experts_down/xl", 3u, 2048, 512}, {}},
    {188, 96, {Model::kQwen4, 1, "matrix/choice", 12u, 8192, 2048}, {}},
    {188, 96, {Model::kQwen4, 1, "matrix/q5k", 12u, 8192, 2048}, {}},
    {188, 96, {Model::kQwen4, 1, "experts_down/xl", 2u, 2048, 512}, {}},
    {188, 96, {Model::kQwen4, 1, "tail/loop", 0u, 248320, 0}, {}},
    // RTX PRO 6000 qwen4 M = 4
    {188, 96, {Model::kQwen4, 4, "reads/reads", 0u, 0, 0}, {}},
    {188, 96, {Model::kQwen4, 4, "experts_down/xl", 6u, 2048, 512}, {}},
    {188, 96, {Model::kQwen4, 4, "experts_up/xl", 6u, 1024, 2048}, {}},
    {188, 96, {Model::kQwen4, 4, "state/state", 0u, 0, 0}, {{"warps", 8}, {"rows_per_warp", 8}, {"lazy", 8}}},  // 127 registers, 9 warps, 0.3 blocks per SM
    {188, 96, {Model::kQwen4, 4, "matrix/choice", 14u, 248320, 2048}, {}},
    {188, 96, {Model::kQwen4, 4, "matrix/dense", 14u, 248320, 2048}, {}},
    {188, 96, {Model::kQwen4, 4, "matrix/choice", 13u, 12288, 2048}, {}},
    {188, 96, {Model::kQwen4, 4, "matrix/mma16", 13u, 12288, 2048}, {}},
    {188, 96, {Model::kQwen4, 4, "sparse/search", 0u, 0, 0}, {}},
    {188, 96, {Model::kQwen4, 4, "sparse/selected", 0u, 0, 0}, {}},
    {188, 96, {Model::kQwen4, 4, "matrix/choice", 13u, 2048, 4096}, {}},
    {188, 96, {Model::kQwen4, 4, "matrix/q5k", 13u, 2048, 4096}, {}},
    {188, 96, {Model::kQwen4, 4, "matrix/choice", 23u, 12288, 2048}, {}},
    {188, 96, {Model::kQwen4, 4, "matrix/mma16", 23u, 12288, 2048}, {}},
    {188, 96, {Model::kQwen4, 4, "experts_up/xl", 4u, 1024, 2048}, {}},
    {188, 96, {Model::kQwen4, 4, "matrix/dense", 30u, 1664, 2048}, {{"warps", 12}, {"split", 4}, {"fat_rows", 4}, {"lane_rows", 1}, {"ahead", 2}}},  // 116 registers, 12 warps, 0.7 blocks per SM
    {188, 96, {Model::kQwen4, 4, "matrix/choice", 12u, 12288, 2048}, {}},
    {188, 96, {Model::kQwen4, 4, "matrix/mma16", 12u, 12288, 2048}, {}},
    {188, 96, {Model::kQwen4, 4, "matrix/choice", 14u, 2048, 4096}, {}},
    {188, 96, {Model::kQwen4, 4, "matrix/dense", 14u, 2048, 4096}, {{"warps", 4}, {"split", 4}, {"fat_rows", 2}, {"lane_rows", 2}, {"ahead", 2}}},  // 168 registers, 4 warps, 2.7 blocks per SM
    {188, 96, {Model::kQwen4, 4, "matrix/choice", 23u, 8192, 2048}, {}},
    {188, 96, {Model::kQwen4, 4, "matrix/mma16", 23u, 8192, 2048}, {}},
    {188, 96, {Model::kQwen4, 4, "experts_up/xl", 2u, 1024, 2048}, {}},
    {188, 96, {Model::kQwen4, 4, "matrix/choice", 12u, 2048, 4096}, {}},
    {188, 96, {Model::kQwen4, 4, "matrix/q5k", 12u, 2048, 4096}, {}},
    {188, 96, {Model::kQwen4, 4, "experts_down/xl", 5u, 2048, 512}, {}},
    {188, 96, {Model::kQwen4, 4, "experts_up/xl", 3u, 1024, 2048}, {}},
    {188, 96, {Model::kQwen4, 4, "experts_up/xl", 5u, 1024, 2048}, {}},
    {188, 96, {Model::kQwen4, 4, "experts_down/xl", 4u, 2048, 512}, {}},
    {188, 96, {Model::kQwen4, 4, "matrix/choice", 13u, 8192, 2048}, {}},
    {188, 96, {Model::kQwen4, 4, "matrix/mma16", 13u, 8192, 2048}, {}},
    {188, 96, {Model::kQwen4, 4, "matrix/choice", 23u, 2048, 4096}, {}},
    {188, 96, {Model::kQwen4, 4, "matrix/dense", 23u, 2048, 4096}, {}},
    {188, 96, {Model::kQwen4, 4, "ngram/dense", 30u, 10240, 2048}, {}},
    {188, 96, {Model::kQwen4, 4, "last_read/reads", 0u, 0, 0}, {}},
    {188, 96, {Model::kQwen4, 4, "experts_up/xl", 1u, 1024, 2048}, {}},
    {188, 96, {Model::kQwen4, 4, "experts_down/xl", 2u, 2048, 512}, {}},
    {188, 96, {Model::kQwen4, 4, "experts_down/xl", 3u, 2048, 512}, {}},
    {188, 96, {Model::kQwen4, 4, "matrix/choice", 12u, 8192, 2048}, {}},
    {188, 96, {Model::kQwen4, 4, "matrix/mma16", 12u, 8192, 2048}, {}},
    {188, 96, {Model::kQwen4, 4, "tail/loop", 0u, 248320, 0}, {}},
    // RTX PRO 6000 nemochonk M = 1
    {188, 96, {Model::kNemoChonk, 1, "step/stages", 0u, 0, 0}, {}},
    {188, 96, {Model::kNemoChonk, 1, "step/triggers", 0u, 0, 0}, {}},
    {188, 96, {Model::kNemoChonk, 1, "input_linear/joint", 0u, 0, 0}, {{"warps", 16}, {"rows", 2}, {"ctas", 188}, {"dense_cost", 80}, {"row_cost", 25}}},  // 72 registers, 17 warps, 0.9 blocks per SM
    {188, 96, {Model::kNemoChonk, 1, "output_and_up/joint", 0u, 0, 0}, {}},
    {188, 96, {Model::kNemoChonk, 1, "up_and_down/joint", 0u, 0, 0}, {}},
    {188, 96, {Model::kNemoChonk, 1, "down/joint", 0u, 0, 0}, {}},
    {188, 96, {Model::kNemoChonk, 1, "state/state", 0u, 0, 0}, {}},
    {188, 96, {Model::kNemoChonk, 1, "input_linear_dense/joint", 0u, 0, 0}, {}},
    {188, 96, {Model::kNemoChonk, 1, "matrix/iqd", 21u, 262144, 3072}, {{"warps", 4}, {"split", 1}, {"rows", 4}, {"burst", 0}, {"loads_first", 0}, {"ctas", 752}, {"small", 0}}},  // 124 registers, 4 warps, 4.0 blocks per SM
    {188, 96, {Model::kNemoChonk, 1, "input_sparse/joint", 0u, 0, 0}, {}},
    {188, 96, {Model::kNemoChonk, 1, "sparse/search", 0u, 0, 0}, {}},
    {188, 96, {Model::kNemoChonk, 1, "sparse/selected", 0u, 0, 0}, {}},
    {188, 96, {Model::kNemoChonk, 1, "matrix/dense", 8u, 12288, 3072}, {}},
    {188, 96, {Model::kNemoChonk, 1, "matrix/dense", 8u, 3072, 12288}, {}},
    {188, 96, {Model::kNemoChonk, 1, "matrix/iqd", 21u, 3072, 1536}, {}},
    {188, 96, {Model::kNemoChonk, 1, "matrix/iqd", 18u, 3072, 1536}, {}},
    {188, 96, {Model::kNemoChonk, 1, "tail/loop", 0u, 262144, 0}, {}},
    {188, 96, {Model::kNemoChonk, 1, "matrix/iqd", 22u, 3072, 1536}, {}},
    // RTX PRO 6000 nemochonk M = 2
    {188, 96, {Model::kNemoChonk, 2, "step/stages", 0u, 0, 0}, {}},
    {188, 96, {Model::kNemoChonk, 2, "step/triggers", 0u, 0, 0}, {}},
    {188, 96, {Model::kNemoChonk, 2, "output_and_up/joint", 0u, 0, 0}, {}},
    {188, 96, {Model::kNemoChonk, 2, "up_and_down/joint", 0u, 0, 0}, {}},
    {188, 96, {Model::kNemoChonk, 2, "input_linear/joint", 0u, 0, 0}, {{"warps", 6}, {"rows", 4}, {"ctas", 188}, {"dense_cost", 80}, {"row_cost", 60}}},  // 168 registers, 7 warps, 0.9 blocks per SM
    {188, 96, {Model::kNemoChonk, 2, "sparse/search", 0u, 0, 0}, {}},
    {188, 96, {Model::kNemoChonk, 2, "sparse/selected", 0u, 0, 0}, {{"rows", 64}, {"merge_columns", 64}}},  // 64 registers, 8 warps, 0.1 blocks per SM
    {188, 96, {Model::kNemoChonk, 2, "down/joint", 0u, 0, 0}, {{"warps", 6}, {"rows", 4}, {"ctas", 376}, {"dense_cost", 53}, {"row_cost", 60}}},  // 168 registers, 7 warps, 0.8 blocks per SM
    {188, 96, {Model::kNemoChonk, 2, "state/state", 0u, 0, 0}, {}},
    {188, 96, {Model::kNemoChonk, 2, "input_linear_dense/joint", 0u, 0, 0}, {}},
    {188, 96, {Model::kNemoChonk, 2, "matrix/iqm", 21u, 262144, 3072}, {}},
    {188, 96, {Model::kNemoChonk, 2, "input_sparse/joint", 0u, 0, 0}, {}},
    {188, 96, {Model::kNemoChonk, 2, "matrix/dense_m", 8u, 3072, 12288}, {{"warps", 4}, {"split", 4}, {"fat_rows", 2}, {"lane_rows", 1}, {"ahead", 1}, {"small", 0}}},  // 80 registers, 4 warps, 8.2 blocks per SM
    {188, 96, {Model::kNemoChonk, 2, "matrix/dense_m", 8u, 12288, 3072}, {}},
    {188, 96, {Model::kNemoChonk, 2, "matrix/iqm", 21u, 3072, 1536}, {}},
    {188, 96, {Model::kNemoChonk, 2, "matrix/iqm", 18u, 3072, 1536}, {}},
    {188, 96, {Model::kNemoChonk, 2, "tail/loop", 0u, 262144, 0}, {}},
    {188, 96, {Model::kNemoChonk, 2, "matrix/iqm", 22u, 3072, 1536}, {}},
    // RTX PRO 6000 nemochonk M = 3
    {188, 96, {Model::kNemoChonk, 3, "step/stages", 0u, 0, 0}, {{"stage_input", 1}, {"stage_output", 0}, {"stage_middle", 0}, {"stage_down", 1}, {"stage_small", 1}, {"stage_streams", 1}}},
    {188, 96, {Model::kNemoChonk, 3, "step/triggers", 0u, 0, 0}, {}},
    {188, 96, {Model::kNemoChonk, 3, "input_linear/joint", 0u, 0, 0}, {{"warps", 8}, {"rows", 4}, {"ctas", 188}, {"dense_cost", 80}, {"row_cost", 25}}},  // 160 registers, 9 warps, 0.9 blocks per SM
    {188, 96, {Model::kNemoChonk, 3, "sparse/search", 0u, 0, 0}, {}},
    {188, 96, {Model::kNemoChonk, 3, "sparse/selected", 0u, 0, 0}, {}},
    {188, 96, {Model::kNemoChonk, 3, "down/joint", 0u, 0, 0}, {{"warps", 6}, {"rows", 4}, {"ctas", 188}, {"dense_cost", 80}, {"row_cost", 25}}},  // 160 registers, 7 warps, 0.8 blocks per SM
    {188, 96, {Model::kNemoChonk, 3, "input_linear_dense/joint", 0u, 0, 0}, {}},
    {188, 96, {Model::kNemoChonk, 3, "state/state", 0u, 0, 0}, {{"warps", 8}, {"rows_per_warp", 4}, {"lazy", 4}}},  // 123 registers, 9 warps, 0.3 blocks per SM
    {188, 96, {Model::kNemoChonk, 3, "experts_down/xl", 16u, 768, 4096}, {}},
    {188, 96, {Model::kNemoChonk, 3, "experts_up/xl", 17u, 4096, 768}, {}},
    {188, 96, {Model::kNemoChonk, 3, "matrix/iqm", 21u, 262144, 3072}, {}},
    {188, 96, {Model::kNemoChonk, 3, "input_sparse/joint", 0u, 0, 0}, {}},
    {188, 96, {Model::kNemoChonk, 3, "matrix/iqm", 21u, 3072, 1536}, {{"warps", 4}, {"split", 4}, {"rows", 8}, {"burst", 0}, {"loads_first", 1}, {"ctas", 188}, {"small", 0}, {"cores", 1}}},  // 128 registers, 4 warps, 2.0 blocks per SM
    {188, 96, {Model::kNemoChonk, 3, "experts_up/xl", 22u, 4096, 768}, {}},
    {188, 96, {Model::kNemoChonk, 3, "matrix/iqm", 21u, 4096, 3072}, {}},
    {188, 96, {Model::kNemoChonk, 3, "matrix/dense_m", 8u, 12288, 3072}, {{"warps", 2}, {"split", 2}, {"fat_rows", 4}, {"lane_rows", 2}, {"ahead", 1}, {"small", 0}}},  // 165 registers, 2 warps, 8.2 blocks per SM
    {188, 96, {Model::kNemoChonk, 3, "matrix/dense_m", 8u, 3072, 12288}, {}},
    {188, 96, {Model::kNemoChonk, 3, "matrix/iqm", 18u, 4096, 3072}, {}},
    {188, 96, {Model::kNemoChonk, 3, "matrix/dense_m", 8u, 3072, 4096}, {}},
    {188, 96, {Model::kNemoChonk, 3, "experts_down/xl", 29u, 768, 4096}, {}},
    {188, 96, {Model::kNemoChonk, 3, "experts_down/xl", 17u, 768, 4096}, {}},
    {188, 96, {Model::kNemoChonk, 3, "experts_up/xl", 16u, 4096, 768}, {}},
    {188, 96, {Model::kNemoChonk, 3, "experts_down/xl", 19u, 768, 4096}, {}},
    {188, 96, {Model::kNemoChonk, 3, "experts_up/xl", 29u, 4096, 768}, {}},
    {188, 96, {Model::kNemoChonk, 3, "matrix/iqm", 18u, 3072, 1536}, {}},
    {188, 96, {Model::kNemoChonk, 3, "experts_up/xl", 18u, 4096, 768}, {}},
    {188, 96, {Model::kNemoChonk, 3, "matrix/iqm", 16u, 4096, 3072}, {}},
    {188, 96, {Model::kNemoChonk, 3, "matrix/iqm", 22u, 3072, 1536}, {}},
    {188, 96, {Model::kNemoChonk, 3, "tail/loop", 0u, 262144, 0}, {}},
    // RTX PRO 6000 hy41 M = 1
    {188, 96, {Model::kHy41, 1, "step/stages", 0u, 0, 0}, {}},
    {188, 96, {Model::kHy41, 1, "input_window/joint", 0u, 0, 0}, {{"warps", 12}, {"rows", 2}, {"ctas", 564}, {"dense_cost", 30}, {"row_cost", 40}}},  // 72 registers, 13 warps, 2.0 blocks per SM
    {188, 96, {Model::kHy41, 1, "matrix/dense", 8u, 3072, 16384}, {{"warps", 16}, {"split", 4}, {"fat_rows", 2}, {"lane_rows", 1}, {"ahead", 2}}},  // 107 registers, 16 warps, 2.0 blocks per SM
    {188, 96, {Model::kHy41, 1, "ffn/joint", 0u, 0, 0}, {}},
    {188, 96, {Model::kHy41, 1, "window/window", 0u, 0, 0}, {}},
    {188, 96, {Model::kHy41, 1, "experts_down/xl", 18u, 1536, 1536}, {}},
    {188, 96, {Model::kHy41, 1, "experts_up/xl", 16u, 3072, 1536}, {}},
    {188, 96, {Model::kHy41, 1, "matrix/dense", 30u, 16384, 1024}, {}},
    {188, 96, {Model::kHy41, 1, "matrix/dense", 30u, 3072, 3072}, {}},
    {188, 96, {Model::kHy41, 1, "streams/streams", 0u, 0, 0}, {}},
    {188, 96, {Model::kHy41, 1, "sparse/search", 0u, 0, 0}, {{"scan_ctas", 94}, {"scan_warps", 16}, {"select_ctas", 9}}},  // 114 registers, 16 warps, 0.3 blocks per SM
    {188, 96, {Model::kHy41, 1, "sparse/hysparse", 0u, 0, 0}, {}},
    {188, 96, {Model::kHy41, 1, "matrix/dense", 30u, 120832, 3072}, {}},
    {188, 96, {Model::kHy41, 1, "input_sparse/joint", 0u, 0, 0}, {}},
    {188, 96, {Model::kHy41, 1, "matrix/dense", 8u, 3072, 8192}, {{"warps", 4}, {"split", 2}, {"fat_rows", 2}, {"lane_rows", 1}, {"ahead", 1}}},  // 71 registers, 4 warps, 4.1 blocks per SM
    {188, 96, {Model::kHy41, 1, "query_sparse/joint", 0u, 0, 0}, {}},
    {188, 96, {Model::kHy41, 1, "matrix/dense", 30u, 15360, 1536}, {}},
    {188, 96, {Model::kHy41, 1, "matrix/dense", 30u, 27648, 3072}, {}},
    {188, 96, {Model::kHy41, 1, "matrix/dense", 30u, 3072, 13824}, {}},
    {188, 96, {Model::kHy41, 1, "tail/loop", 0u, 120832, 0}, {}},
    // RTX PRO 6000 hy41 M = 2
    {188, 96, {Model::kHy41, 2, "step/stages", 0u, 0, 0}, {}},
    {188, 96, {Model::kHy41, 2, "input_window/joint", 0u, 0, 0}, {{"warps", 4}, {"rows", 4}, {"ctas", 1128}, {"dense_cost", 30}, {"row_cost", 40}}},  // 168 registers, 5 warps, 6.0 blocks per SM
    {188, 96, {Model::kHy41, 2, "experts_up/xl", 16u, 3072, 1536}, {{"warps", 4}, {"rows", 4}, {"ctas", 752}}},  // 116 registers, 4 warps, 4.0 blocks per SM
    {188, 96, {Model::kHy41, 2, "matrix/dense_m", 8u, 3072, 16384}, {}},
    {188, 96, {Model::kHy41, 2, "experts_down/xl", 18u, 1536, 1536}, {{"warps", 16}, {"rows", 4}, {"ctas", 188}}},  // 127 registers, 16 warps, 1.0 blocks per SM
    {188, 96, {Model::kHy41, 2, "ffn/joint", 0u, 0, 0}, {{"warps", 8}, {"rows", 4}, {"ctas", 376}, {"dense_cost", 30}, {"row_cost", 40}}},  // 168 registers, 9 warps, 0.9 blocks per SM
    {188, 96, {Model::kHy41, 2, "window/window", 0u, 0, 0}, {{"rows", 64}, {"key_units", 8}, {"value_units", 4}, {"pace", 0}}},  // 118 registers, 16 warps, 0.3 blocks per SM
    {188, 96, {Model::kHy41, 2, "matrix/dense_m", 30u, 16384, 1024}, {}},
    {188, 96, {Model::kHy41, 2, "matrix/dense_m", 30u, 3072, 3072}, {{"warps", 4}, {"split", 4}, {"fat_rows", 1}, {"lane_rows", 1}, {"ahead", 2}, {"small", 0}}},  // 48 registers, 4 warps, 16.3 blocks per SM
    {188, 96, {Model::kHy41, 2, "sparse/search", 0u, 0, 0}, {}},
    {188, 96, {Model::kHy41, 2, "sparse/hysparse", 0u, 0, 0}, {}},
    {188, 96, {Model::kHy41, 2, "streams/streams", 0u, 0, 0}, {}},
    {188, 96, {Model::kHy41, 2, "matrix/dense_m", 30u, 120832, 3072}, {}},
    {188, 96, {Model::kHy41, 2, "input_sparse/joint", 0u, 0, 0}, {}},
    {188, 96, {Model::kHy41, 2, "matrix/dense_m", 8u, 3072, 8192}, {}},
    {188, 96, {Model::kHy41, 2, "matrix/dense_m", 30u, 8192, 1024}, {}},
    {188, 96, {Model::kHy41, 2, "matrix/dense_m", 30u, 15360, 1536}, {}},
    {188, 96, {Model::kHy41, 2, "matrix/dense_m", 30u, 27648, 3072}, {}},
    {188, 96, {Model::kHy41, 2, "matrix/dense_m", 30u, 2048, 1024}, {}},
    {188, 96, {Model::kHy41, 2, "matrix/dense_m", 30u, 3072, 13824}, {}},
    {188, 96, {Model::kHy41, 2, "tail/loop", 0u, 120832, 0}, {}},
    // RTX PRO 6000 hy41 M = 3
    {188, 96, {Model::kHy41, 3, "step/stages", 0u, 0, 0}, {{"stage_input", 1}, {"stage_query", 0}, {"stage_ffn", 0}}},
    {188, 96, {Model::kHy41, 3, "experts_up/xl", 16u, 3072, 1536}, {}},
    {188, 96, {Model::kHy41, 3, "experts_down/xl", 18u, 1536, 1536}, {}},
    {188, 96, {Model::kHy41, 3, "input_window/joint", 0u, 0, 0}, {}},
    {188, 96, {Model::kHy41, 3, "matrix/dense_m", 30u, 3072, 3072}, {}},
    {188, 96, {Model::kHy41, 3, "matrix/dense_m", 8u, 3072, 16384}, {{"warps", 4}, {"split", 4}, {"fat_rows", 4}, {"lane_rows", 1}, {"ahead", 1}, {"small", 0}}},  // 165 registers, 4 warps, 4.1 blocks per SM
    {188, 96, {Model::kHy41, 3, "window/window", 0u, 0, 0}, {{"rows", 64}, {"key_units", 8}, {"value_units", 4}, {"pace", 300}}},  // 118 registers, 16 warps, 0.5 blocks per SM
    {188, 96, {Model::kHy41, 3, "matrix/dense_m", 30u, 16384, 1024}, {{"warps", 8}, {"split", 1}, {"fat_rows", 4}, {"lane_rows", 4}, {"ahead", 2}, {"small", 0}}},  // 96 registers, 8 warps, 0.7 blocks per SM
    {188, 96, {Model::kHy41, 3, "sparse/search", 0u, 0, 0}, {}},
    {188, 96, {Model::kHy41, 3, "sparse/hysparse", 0u, 0, 0}, {}},
    {188, 96, {Model::kHy41, 3, "streams/streams", 0u, 0, 0}, {}},
    {188, 96, {Model::kHy41, 3, "matrix/dense_m", 30u, 120832, 3072}, {}},
    {188, 96, {Model::kHy41, 3, "matrix/dense_m", 30u, 1536, 3072}, {}},
    {188, 96, {Model::kHy41, 3, "matrix/dense_m", 0u, 512, 3072}, {}},
    {188, 96, {Model::kHy41, 3, "input_sparse/joint", 0u, 0, 0}, {}},
    {188, 96, {Model::kHy41, 3, "matrix/dense_m", 8u, 3072, 8192}, {{"warps", 4}, {"split", 2}, {"fat_rows", 4}, {"lane_rows", 2}, {"ahead", 1}, {"small", 0}}},  // 165 registers, 4 warps, 1.0 blocks per SM
    {188, 96, {Model::kHy41, 3, "matrix/dense_m", 30u, 8192, 1024}, {}},
    {188, 96, {Model::kHy41, 3, "matrix/dense_m", 30u, 15360, 1536}, {}},
    {188, 96, {Model::kHy41, 3, "matrix/dense_m", 30u, 27648, 3072}, {}},
    {188, 96, {Model::kHy41, 3, "matrix/dense_m", 30u, 2048, 1024}, {}},
    {188, 96, {Model::kHy41, 3, "matrix/dense_m", 30u, 3072, 13824}, {}},
    {188, 96, {Model::kHy41, 3, "tail/loop", 0u, 120832, 0}, {}},
    // RTX PRO 6000 hy41 M = 4
    {188, 96, {Model::kHy41, 4, "step/stages", 0u, 0, 0}, {}},
    {188, 96, {Model::kHy41, 4, "experts_up/xl", 16u, 3072, 1536}, {{"warps", 4}, {"rows", 4}, {"ctas", 752}}},  // 116 registers, 4 warps, 4.0 blocks per SM
    {188, 96, {Model::kHy41, 4, "experts_down/xl", 18u, 1536, 1536}, {{"warps", 16}, {"rows", 4}, {"ctas", 188}}},  // 127 registers, 16 warps, 1.0 blocks per SM
    {188, 96, {Model::kHy41, 4, "matrix/dense_m", 30u, 3072, 3072}, {{"warps", 4}, {"split", 2}, {"fat_rows", 2}, {"lane_rows", 1}, {"ahead", 2}, {"small", 0}}},  // 72 registers, 4 warps, 4.1 blocks per SM
    {188, 96, {Model::kHy41, 4, "matrix/dense_m", 8u, 16384, 3072}, {{"warps", 4}, {"split", 2}, {"fat_rows", 4}, {"lane_rows", 1}, {"ahead", 1}, {"small", 0}}},  // 168 registers, 4 warps, 10.9 blocks per SM
    {188, 96, {Model::kHy41, 4, "matrix/dense_m", 8u, 3072, 16384}, {{"warps", 4}, {"split", 4}, {"fat_rows", 4}, {"lane_rows", 1}, {"ahead", 1}, {"small", 0}}},  // 168 registers, 4 warps, 4.1 blocks per SM
    {188, 96, {Model::kHy41, 4, "window/window", 0u, 0, 0}, {}},
    {188, 96, {Model::kHy41, 4, "matrix/dense_m", 30u, 16384, 1024}, {{"warps", 12}, {"split", 1}, {"fat_rows", 4}, {"lane_rows", 1}, {"ahead", 1}, {"small", 0}}},  // 96 registers, 12 warps, 1.8 blocks per SM
    {188, 96, {Model::kHy41, 4, "sparse/search", 0u, 0, 0}, {}},
    {188, 96, {Model::kHy41, 4, "sparse/hysparse", 0u, 0, 0}, {}},
    {188, 96, {Model::kHy41, 4, "streams/streams", 0u, 0, 0}, {}},
    {188, 96, {Model::kHy41, 4, "matrix/dense_m", 30u, 120832, 3072}, {}},
    {188, 96, {Model::kHy41, 4, "matrix/dense_m", 30u, 1024, 3072}, {}},
    {188, 96, {Model::kHy41, 4, "matrix/dense_m", 30u, 1536, 3072}, {}},
    {188, 96, {Model::kHy41, 4, "matrix/dense_m", 0u, 512, 3072}, {}},
    {188, 96, {Model::kHy41, 4, "matrix/dense_m", 30u, 576, 3072}, {{"warps", 16}, {"split", 8}, {"fat_rows", 4}, {"lane_rows", 1}, {"ahead", 2}, {"small", 0}}},  // 125 registers, 16 warps, 0.4 blocks per SM
    {188, 96, {Model::kHy41, 4, "matrix/dense_m", 8u, 8192, 3072}, {}},
    {188, 96, {Model::kHy41, 4, "matrix/dense_m", 8u, 3072, 8192}, {{"warps", 4}, {"split", 2}, {"fat_rows", 4}, {"lane_rows", 2}, {"ahead", 1}, {"small", 0}}},  // 168 registers, 4 warps, 1.0 blocks per SM
    {188, 96, {Model::kHy41, 4, "matrix/dense_m", 30u, 8192, 1024}, {{"warps", 8}, {"split", 1}, {"fat_rows", 4}, {"lane_rows", 1}, {"ahead", 2}, {"small", 0}}},  // 125 registers, 8 warps, 1.4 blocks per SM
    {188, 96, {Model::kHy41, 4, "matrix/dense_m", 30u, 15360, 1536}, {}},
    {188, 96, {Model::kHy41, 4, "matrix/dense_m", 30u, 27648, 3072}, {}},
    {188, 96, {Model::kHy41, 4, "matrix/dense_m", 30u, 2048, 1024}, {}},
    {188, 96, {Model::kHy41, 4, "matrix/dense_m", 30u, 128, 3072}, {}},
    {188, 96, {Model::kHy41, 4, "matrix/dense_m", 0u, 16, 3072}, {}},
    {188, 96, {Model::kHy41, 4, "matrix/dense_m", 30u, 3072, 13824}, {}},
    {188, 96, {Model::kHy41, 4, "tail/loop", 0u, 120832, 0}, {}},
    // RTX 5090 qwen4 M = 1
    {170, 32, {Model::kQwen4, 1, "reads/reads", 0u, 0, 0}, {}},
    {170, 32, {Model::kQwen4, 1, "experts_down/xl", 6u, 2048, 512}, {}},
    {170, 32, {Model::kQwen4, 1, "matrix/choice", 14u, 248320, 2048}, {}},
    {170, 32, {Model::kQwen4, 1, "matrix/dense", 14u, 248320, 2048}, {}},
    {170, 32, {Model::kQwen4, 1, "state/state", 0u, 0, 0}, {}},
    {170, 32, {Model::kQwen4, 1, "matrix/choice", 13u, 12288, 2048}, {}},
    {170, 32, {Model::kQwen4, 1, "matrix/q5k", 13u, 12288, 2048}, {}},
    {170, 32, {Model::kQwen4, 1, "experts_up/xl", 6u, 1024, 2048}, {}},
    {170, 32, {Model::kQwen4, 1, "sparse/search", 0u, 0, 0}, {}},
    {170, 32, {Model::kQwen4, 1, "sparse/selected", 0u, 0, 0}, {{"rows", 32}, {"merge_columns", 64}}},  // 64 registers, 8 warps, 0.0 blocks per SM
    {170, 32, {Model::kQwen4, 1, "matrix/choice", 13u, 2048, 4096}, {}},
    {170, 32, {Model::kQwen4, 1, "matrix/q5k", 13u, 2048, 4096}, {}},
    {170, 32, {Model::kQwen4, 1, "matrix/choice", 23u, 12288, 2048}, {}},
    {170, 32, {Model::kQwen4, 1, "matrix/iqd", 23u, 12288, 2048}, {}},
    {170, 32, {Model::kQwen4, 1, "experts_up/xl", 4u, 1024, 2048}, {}},
    {170, 32, {Model::kQwen4, 1, "matrix/choice", 14u, 2048, 4096}, {}},
    {170, 32, {Model::kQwen4, 1, "matrix/dense", 14u, 2048, 4096}, {}},
    {170, 32, {Model::kQwen4, 1, "matrix/dense", 30u, 1664, 2048}, {}},
    {170, 32, {Model::kQwen4, 1, "matrix/choice", 12u, 12288, 2048}, {}},
    {170, 32, {Model::kQwen4, 1, "matrix/q5k", 12u, 12288, 2048}, {}},
    {170, 32, {Model::kQwen4, 1, "matrix/choice", 23u, 8192, 2048}, {}},
    {170, 32, {Model::kQwen4, 1, "matrix/iqd", 23u, 8192, 2048}, {}},
    {170, 32, {Model::kQwen4, 1, "matrix/choice", 12u, 2048, 4096}, {}},
    {170, 32, {Model::kQwen4, 1, "matrix/q5k", 12u, 2048, 4096}, {{"warps", 4}, {"split", 4}, {"rows", 4}, {"batch", 1}, {"groups", 1}, {"small", 0}}},  // 115 registers, 4 warps, 3.0 blocks per SM
    {170, 32, {Model::kQwen4, 1, "experts_up/xl", 2u, 1024, 2048}, {}},
    {170, 32, {Model::kQwen4, 1, "experts_down/xl", 4u, 2048, 512}, {}},
    {170, 32, {Model::kQwen4, 1, "experts_down/xl", 5u, 2048, 512}, {}},
    {170, 32, {Model::kQwen4, 1, "experts_up/xl", 3u, 1024, 2048}, {}},
    {170, 32, {Model::kQwen4, 1, "experts_up/xl", 5u, 1024, 2048}, {}},
    {170, 32, {Model::kQwen4, 1, "matrix/choice", 13u, 8192, 2048}, {}},
    {170, 32, {Model::kQwen4, 1, "matrix/q5k", 13u, 8192, 2048}, {}},
    {170, 32, {Model::kQwen4, 1, "ngram/dense", 30u, 10240, 2048}, {}},
    {170, 32, {Model::kQwen4, 1, "matrix/choice", 23u, 2048, 4096}, {}},
    {170, 32, {Model::kQwen4, 1, "matrix/iqd", 23u, 2048, 4096}, {}},
    {170, 32, {Model::kQwen4, 1, "last_read/reads", 0u, 0, 0}, {}},
    {170, 32, {Model::kQwen4, 1, "experts_up/xl", 1u, 1024, 2048}, {}},
    {170, 32, {Model::kQwen4, 1, "matrix/choice", 12u, 8192, 2048}, {}},
    {170, 32, {Model::kQwen4, 1, "matrix/q5k", 12u, 8192, 2048}, {}},
    {170, 32, {Model::kQwen4, 1, "experts_down/xl", 3u, 2048, 512}, {}},
    {170, 32, {Model::kQwen4, 1, "experts_down/xl", 2u, 2048, 512}, {}},
    {170, 32, {Model::kQwen4, 1, "tail/loop", 0u, 248320, 0}, {}},
    // RTX 5090 qwen4 M = 4
    {170, 32, {Model::kQwen4, 4, "reads/reads", 0u, 0, 0}, {}},
    {170, 32, {Model::kQwen4, 4, "experts_down/xl", 6u, 2048, 512}, {{"warps", 6}, {"rows", 4}, {"ctas", 340}}},  // 128 registers, 6 warps, 2.0 blocks per SM
    {170, 32, {Model::kQwen4, 4, "experts_up/xl", 6u, 1024, 2048}, {}},
    {170, 32, {Model::kQwen4, 4, "state/state", 0u, 0, 0}, {}},
    {170, 32, {Model::kQwen4, 4, "matrix/choice", 14u, 248320, 2048}, {}},
    {170, 32, {Model::kQwen4, 4, "matrix/dense", 14u, 248320, 2048}, {}},
    {170, 32, {Model::kQwen4, 4, "matrix/choice", 13u, 12288, 2048}, {}},
    {170, 32, {Model::kQwen4, 4, "matrix/mma16", 13u, 12288, 2048}, {}},
    {170, 32, {Model::kQwen4, 4, "sparse/search", 0u, 0, 0}, {}},
    {170, 32, {Model::kQwen4, 4, "sparse/selected", 0u, 0, 0}, {}},
    {170, 32, {Model::kQwen4, 4, "matrix/choice", 13u, 2048, 4096}, {}},
    {170, 32, {Model::kQwen4, 4, "matrix/q5k", 13u, 2048, 4096}, {}},
    {170, 32, {Model::kQwen4, 4, "matrix/choice", 23u, 12288, 2048}, {}},
    {170, 32, {Model::kQwen4, 4, "matrix/mma16", 23u, 12288, 2048}, {}},
    {170, 32, {Model::kQwen4, 4, "experts_up/xl", 4u, 1024, 2048}, {}},
    {170, 32, {Model::kQwen4, 4, "matrix/choice", 12u, 12288, 2048}, {}},
    {170, 32, {Model::kQwen4, 4, "matrix/mma16", 12u, 12288, 2048}, {}},
    {170, 32, {Model::kQwen4, 4, "matrix/dense", 30u, 1664, 2048}, {}},
    {170, 32, {Model::kQwen4, 4, "matrix/choice", 14u, 2048, 4096}, {}},
    {170, 32, {Model::kQwen4, 4, "matrix/dense", 14u, 2048, 4096}, {}},
    {170, 32, {Model::kQwen4, 4, "matrix/choice", 23u, 8192, 2048}, {}},
    {170, 32, {Model::kQwen4, 4, "matrix/mma16", 23u, 8192, 2048}, {}},
    {170, 32, {Model::kQwen4, 4, "matrix/choice", 12u, 2048, 4096}, {}},
    {170, 32, {Model::kQwen4, 4, "matrix/q5k", 12u, 2048, 4096}, {}},
    {170, 32, {Model::kQwen4, 4, "experts_up/xl", 2u, 1024, 2048}, {}},
    {170, 32, {Model::kQwen4, 4, "experts_down/xl", 5u, 2048, 512}, {}},
    {170, 32, {Model::kQwen4, 4, "experts_up/xl", 3u, 1024, 2048}, {}},
    {170, 32, {Model::kQwen4, 4, "experts_down/xl", 4u, 2048, 512}, {}},
    {170, 32, {Model::kQwen4, 4, "experts_up/xl", 5u, 1024, 2048}, {}},
    {170, 32, {Model::kQwen4, 4, "matrix/choice", 13u, 8192, 2048}, {}},
    {170, 32, {Model::kQwen4, 4, "matrix/mma16", 13u, 8192, 2048}, {{"warps", 4}, {"split", 4}, {"groups", 1}, {"burst", 1}, {"loads_first", 0}, {"small", 0}}},  // 104 registers, 4 warps, 3.0 blocks per SM
    {170, 32, {Model::kQwen4, 4, "matrix/choice", 23u, 2048, 4096}, {}},
    {170, 32, {Model::kQwen4, 4, "matrix/dense", 23u, 2048, 4096}, {}},
    {170, 32, {Model::kQwen4, 4, "ngram/dense", 30u, 10240, 2048}, {}},
    {170, 32, {Model::kQwen4, 4, "experts_up/xl", 1u, 1024, 2048}, {}},
    {170, 32, {Model::kQwen4, 4, "last_read/reads", 0u, 0, 0}, {}},
    {170, 32, {Model::kQwen4, 4, "experts_down/xl", 3u, 2048, 512}, {}},
    {170, 32, {Model::kQwen4, 4, "experts_down/xl", 2u, 2048, 512}, {}},
    {170, 32, {Model::kQwen4, 4, "matrix/choice", 12u, 8192, 2048}, {}},
    {170, 32, {Model::kQwen4, 4, "matrix/mma16", 12u, 8192, 2048}, {}},
    {170, 32, {Model::kQwen4, 4, "tail/loop", 0u, 248320, 0}, {}},
    // RTX 5090 nemochonk M = 1
    {170, 32, {Model::kNemoChonk, 1, "step/stages", 0u, 0, 0}, {}},
    {170, 32, {Model::kNemoChonk, 1, "step/triggers", 0u, 0, 0}, {}},
    {170, 32, {Model::kNemoChonk, 1, "input_linear/joint", 0u, 0, 0}, {}},
    {170, 32, {Model::kNemoChonk, 1, "output_and_up/joint", 0u, 0, 0}, {}},
    {170, 32, {Model::kNemoChonk, 1, "up_and_down/joint", 0u, 0, 0}, {}},
    {170, 32, {Model::kNemoChonk, 1, "down/joint", 0u, 0, 0}, {}},
    {170, 32, {Model::kNemoChonk, 1, "state/state", 0u, 0, 0}, {}},
    {170, 32, {Model::kNemoChonk, 1, "input_linear_dense/joint", 0u, 0, 0}, {}},
    {170, 32, {Model::kNemoChonk, 1, "matrix/iqd", 21u, 262144, 3072}, {{"warps", 4}, {"split", 1}, {"rows", 4}, {"burst", 0}, {"loads_first", 0}, {"ctas", 680}, {"small", 0}}},  // 124 registers, 4 warps, 4.0 blocks per SM
    {170, 32, {Model::kNemoChonk, 1, "sparse/search", 0u, 0, 0}, {}},
    {170, 32, {Model::kNemoChonk, 1, "sparse/selected", 0u, 0, 0}, {}},
    {170, 32, {Model::kNemoChonk, 1, "matrix/dense", 8u, 12288, 3072}, {}},
    {170, 32, {Model::kNemoChonk, 1, "input_sparse/joint", 0u, 0, 0}, {}},
    {170, 32, {Model::kNemoChonk, 1, "matrix/dense", 8u, 3072, 12288}, {}},
    {170, 32, {Model::kNemoChonk, 1, "matrix/iqd", 21u, 3072, 1536}, {{"warps", 8}, {"split", 2}, {"rows", 2}, {"burst", 0}, {"loads_first", 0}, {"ctas", 680}, {"small", 0}}},  // 64 registers, 8 warps, 2.3 blocks per SM
    {170, 32, {Model::kNemoChonk, 1, "matrix/iqd", 18u, 3072, 1536}, {}},
    {170, 32, {Model::kNemoChonk, 1, "tail/loop", 0u, 262144, 0}, {}},
    {170, 32, {Model::kNemoChonk, 1, "matrix/iqd", 22u, 3072, 1536}, {}},
    // RTX 5090 nemochonk M = 2
    {170, 32, {Model::kNemoChonk, 2, "step/stages", 0u, 0, 0}, {}},
    {170, 32, {Model::kNemoChonk, 2, "step/triggers", 0u, 0, 0}, {}},
    {170, 32, {Model::kNemoChonk, 2, "output_and_up/joint", 0u, 0, 0}, {}},
    {170, 32, {Model::kNemoChonk, 2, "up_and_down/joint", 0u, 0, 0}, {}},
    {170, 32, {Model::kNemoChonk, 2, "input_linear/joint", 0u, 0, 0}, {}},
    {170, 32, {Model::kNemoChonk, 2, "sparse/search", 0u, 0, 0}, {}},
    {170, 32, {Model::kNemoChonk, 2, "sparse/selected", 0u, 0, 0}, {{"rows", 64}, {"merge_columns", 64}}},  // 64 registers, 8 warps, 0.1 blocks per SM
    {170, 32, {Model::kNemoChonk, 2, "down/joint", 0u, 0, 0}, {{"warps", 6}, {"rows", 4}, {"ctas", 340}, {"dense_cost", 53}, {"row_cost", 60}}},  // 168 registers, 7 warps, 0.9 blocks per SM
    {170, 32, {Model::kNemoChonk, 2, "state/state", 0u, 0, 0}, {}},
    {170, 32, {Model::kNemoChonk, 2, "input_linear_dense/joint", 0u, 0, 0}, {}},
    {170, 32, {Model::kNemoChonk, 2, "matrix/iqm", 21u, 262144, 3072}, {}},
    {170, 32, {Model::kNemoChonk, 2, "input_sparse/joint", 0u, 0, 0}, {}},
    {170, 32, {Model::kNemoChonk, 2, "matrix/dense_m", 8u, 12288, 3072}, {}},
    {170, 32, {Model::kNemoChonk, 2, "matrix/dense_m", 8u, 3072, 12288}, {}},
    {170, 32, {Model::kNemoChonk, 2, "matrix/iqm", 21u, 3072, 1536}, {}},
    {170, 32, {Model::kNemoChonk, 2, "matrix/iqm", 18u, 3072, 1536}, {}},
    {170, 32, {Model::kNemoChonk, 2, "tail/loop", 0u, 262144, 0}, {}},
    {170, 32, {Model::kNemoChonk, 2, "matrix/iqm", 22u, 3072, 1536}, {}},
    // RTX 5090 nemochonk M = 3
    {170, 32, {Model::kNemoChonk, 3, "step/stages", 0u, 0, 0}, {}},
    {170, 32, {Model::kNemoChonk, 3, "step/triggers", 0u, 0, 0}, {}},
    {170, 32, {Model::kNemoChonk, 3, "output_and_up/joint", 0u, 0, 0}, {}},
    {170, 32, {Model::kNemoChonk, 3, "input_linear/joint", 0u, 0, 0}, {}},
    {170, 32, {Model::kNemoChonk, 3, "sparse/search", 0u, 0, 0}, {{"scan_ctas", 85}, {"scan_warps", 32}, {"select_ctas", 5}}},  // 64 registers, 8 warps, 0.1 blocks per SM
    {170, 32, {Model::kNemoChonk, 3, "sparse/selected", 0u, 0, 0}, {}},
    {170, 32, {Model::kNemoChonk, 3, "down/joint", 0u, 0, 0}, {{"warps", 6}, {"rows", 4}, {"ctas", 170}, {"dense_cost", 80}, {"row_cost", 25}}},  // 160 registers, 7 warps, 0.9 blocks per SM
    {170, 32, {Model::kNemoChonk, 3, "state/state", 0u, 0, 0}, {{"warps", 8}, {"rows_per_warp", 4}, {"lazy", 2}}},  // 123 registers, 9 warps, 0.3 blocks per SM
    {170, 32, {Model::kNemoChonk, 3, "input_linear_dense/joint", 0u, 0, 0}, {}},
    {170, 32, {Model::kNemoChonk, 3, "experts_down/xl", 16u, 768, 4096}, {}},
    {170, 32, {Model::kNemoChonk, 3, "matrix/iqm", 21u, 262144, 3072}, {{"warps", 12}, {"split", 1}, {"rows", 4}, {"burst", 0}, {"loads_first", 1}, {"ctas", 170}, {"small", 0}, {"cores", 0}}},  // 128 registers, 12 warps, 1.0 blocks per SM
    {170, 32, {Model::kNemoChonk, 3, "input_sparse/joint", 0u, 0, 0}, {}},
    {170, 32, {Model::kNemoChonk, 3, "matrix/iqm", 21u, 4096, 3072}, {}},
    {170, 32, {Model::kNemoChonk, 3, "matrix/dense_m", 8u, 3072, 12288}, {{"warps", 4}, {"split", 4}, {"fat_rows", 4}, {"lane_rows", 1}, {"ahead", 1}, {"small", 0}}},  // 165 registers, 4 warps, 4.5 blocks per SM
    {170, 32, {Model::kNemoChonk, 3, "matrix/iqm", 18u, 4096, 3072}, {}},
    {170, 32, {Model::kNemoChonk, 3, "experts_down/xl", 29u, 768, 4096}, {}},
    {170, 32, {Model::kNemoChonk, 3, "matrix/dense_m", 8u, 12288, 3072}, {}},
    {170, 32, {Model::kNemoChonk, 3, "experts_down/xl", 17u, 768, 4096}, {}},
    {170, 32, {Model::kNemoChonk, 3, "matrix/iqm", 21u, 3072, 1536}, {}},
    {170, 32, {Model::kNemoChonk, 3, "experts_down/xl", 19u, 768, 4096}, {}},
    {170, 32, {Model::kNemoChonk, 3, "matrix/iqm", 16u, 4096, 3072}, {}},
    {170, 32, {Model::kNemoChonk, 3, "matrix/iqm", 18u, 3072, 1536}, {}},
    {170, 32, {Model::kNemoChonk, 3, "tail/loop", 0u, 262144, 0}, {}},
    {170, 32, {Model::kNemoChonk, 3, "matrix/iqm", 22u, 3072, 1536}, {}},
    // RTX 5090 hy41 M = 1
    {170, 32, {Model::kHy41, 1, "step/stages", 0u, 0, 0}, {}},
    {170, 32, {Model::kHy41, 1, "input_window/joint", 0u, 0, 0}, {}},
    {170, 32, {Model::kHy41, 1, "matrix/dense", 8u, 3072, 16384}, {{"warps", 12}, {"split", 4}, {"fat_rows", 2}, {"lane_rows", 1}, {"ahead", 2}}},  // 107 registers, 12 warps, 3.0 blocks per SM
    {170, 32, {Model::kHy41, 1, "ffn/joint", 0u, 0, 0}, {}},
    {170, 32, {Model::kHy41, 1, "window/window", 0u, 0, 0}, {}},
    {170, 32, {Model::kHy41, 1, "experts_down/xl", 18u, 1536, 1536}, {}},
    {170, 32, {Model::kHy41, 1, "experts_up/xl", 16u, 3072, 1536}, {}},
    {170, 32, {Model::kHy41, 1, "matrix/dense", 30u, 16384, 1024}, {}},
    {170, 32, {Model::kHy41, 1, "matrix/dense", 30u, 3072, 3072}, {}},
    {170, 32, {Model::kHy41, 1, "streams/streams", 0u, 0, 0}, {}},
    {170, 32, {Model::kHy41, 1, "sparse/search", 0u, 0, 0}, {}},
    {170, 32, {Model::kHy41, 1, "sparse/hysparse", 0u, 0, 0}, {}},
    {170, 32, {Model::kHy41, 1, "matrix/dense", 30u, 120832, 3072}, {}},
    {170, 32, {Model::kHy41, 1, "input_sparse/joint", 0u, 0, 0}, {}},
    {170, 32, {Model::kHy41, 1, "matrix/dense", 8u, 3072, 8192}, {{"warps", 4}, {"split", 2}, {"fat_rows", 1}, {"lane_rows", 1}, {"ahead", 2}}},  // 63 registers, 4 warps, 9.0 blocks per SM
    {170, 32, {Model::kHy41, 1, "query_sparse/joint", 0u, 0, 0}, {}},
    {170, 32, {Model::kHy41, 1, "matrix/dense", 30u, 15360, 1536}, {}},
    {170, 32, {Model::kHy41, 1, "matrix/dense", 30u, 27648, 3072}, {}},
    {170, 32, {Model::kHy41, 1, "matrix/dense", 30u, 3072, 13824}, {}},
    {170, 32, {Model::kHy41, 1, "tail/loop", 0u, 120832, 0}, {}},
    // RTX 5090 hy41 M = 2
    {170, 32, {Model::kHy41, 2, "step/stages", 0u, 0, 0}, {}},
    {170, 32, {Model::kHy41, 2, "input_window/joint", 0u, 0, 0}, {}},
    {170, 32, {Model::kHy41, 2, "experts_up/xl", 16u, 3072, 1536}, {}},
    {170, 32, {Model::kHy41, 2, "matrix/dense_m", 8u, 3072, 16384}, {{"warps", 4}, {"split", 4}, {"fat_rows", 4}, {"lane_rows", 1}, {"ahead", 1}, {"small", 0}}},  // 128 registers, 4 warps, 4.5 blocks per SM
    {170, 32, {Model::kHy41, 2, "ffn/joint", 0u, 0, 0}, {}},
    {170, 32, {Model::kHy41, 2, "experts_down/xl", 18u, 1536, 1536}, {}},
    {170, 32, {Model::kHy41, 2, "window/window", 0u, 0, 0}, {}},
    {170, 32, {Model::kHy41, 2, "matrix/dense_m", 30u, 16384, 1024}, {}},
    {170, 32, {Model::kHy41, 2, "matrix/dense_m", 30u, 3072, 3072}, {{"warps", 4}, {"split", 4}, {"fat_rows", 1}, {"lane_rows", 1}, {"ahead", 2}, {"small", 0}}},  // 48 registers, 4 warps, 18.1 blocks per SM
    {170, 32, {Model::kHy41, 2, "sparse/search", 0u, 0, 0}, {}},
    {170, 32, {Model::kHy41, 2, "sparse/hysparse", 0u, 0, 0}, {}},
    {170, 32, {Model::kHy41, 2, "streams/streams", 0u, 0, 0}, {}},
    {170, 32, {Model::kHy41, 2, "matrix/dense_m", 30u, 120832, 3072}, {}},
    {170, 32, {Model::kHy41, 2, "input_sparse/joint", 0u, 0, 0}, {{"warps", 16}, {"rows", 2}, {"ctas", 170}, {"dense_cost", 30}, {"row_cost", 40}}},  // 96 registers, 17 warps, 0.9 blocks per SM
    {170, 32, {Model::kHy41, 2, "matrix/dense_m", 8u, 3072, 8192}, {}},
    {170, 32, {Model::kHy41, 2, "matrix/dense_m", 30u, 8192, 1024}, {}},
    {170, 32, {Model::kHy41, 2, "matrix/dense_m", 30u, 15360, 1536}, {}},
    {170, 32, {Model::kHy41, 2, "matrix/dense_m", 30u, 27648, 3072}, {}},
    {170, 32, {Model::kHy41, 2, "matrix/dense_m", 30u, 2048, 1024}, {}},
    {170, 32, {Model::kHy41, 2, "matrix/dense_m", 30u, 3072, 13824}, {}},
    {170, 32, {Model::kHy41, 2, "tail/loop", 0u, 120832, 0}, {}},
    // RTX 5090 hy41 M = 3
    {170, 32, {Model::kHy41, 3, "step/stages", 0u, 0, 0}, {}},
    {170, 32, {Model::kHy41, 3, "experts_up/xl", 16u, 3072, 1536}, {}},
    {170, 32, {Model::kHy41, 3, "experts_down/xl", 18u, 1536, 1536}, {}},
    {170, 32, {Model::kHy41, 3, "input_window/joint", 0u, 0, 0}, {}},
    {170, 32, {Model::kHy41, 3, "matrix/dense_m", 8u, 3072, 16384}, {}},
    {170, 32, {Model::kHy41, 3, "window/window", 0u, 0, 0}, {{"rows", 64}, {"key_units", 8}, {"value_units", 4}, {"pace", 300}}},  // 118 registers, 16 warps, 0.6 blocks per SM
    {170, 32, {Model::kHy41, 3, "ffn/joint", 0u, 0, 0}, {}},
    {170, 32, {Model::kHy41, 3, "matrix/dense_m", 30u, 16384, 1024}, {}},
    {170, 32, {Model::kHy41, 3, "matrix/dense_m", 30u, 3072, 3072}, {}},
    {170, 32, {Model::kHy41, 3, "sparse/search", 0u, 0, 0}, {}},
    {170, 32, {Model::kHy41, 3, "sparse/hysparse", 0u, 0, 0}, {}},
    {170, 32, {Model::kHy41, 3, "streams/streams", 0u, 0, 0}, {}},
    {170, 32, {Model::kHy41, 3, "matrix/dense_m", 30u, 120832, 3072}, {}},
    {170, 32, {Model::kHy41, 3, "input_sparse/joint", 0u, 0, 0}, {}},
    {170, 32, {Model::kHy41, 3, "matrix/dense_m", 8u, 3072, 8192}, {{"warps", 4}, {"split", 2}, {"fat_rows", 4}, {"lane_rows", 2}, {"ahead", 1}, {"small", 0}}},  // 165 registers, 4 warps, 1.1 blocks per SM
    {170, 32, {Model::kHy41, 3, "matrix/dense_m", 30u, 8192, 1024}, {}},
    {170, 32, {Model::kHy41, 3, "matrix/dense_m", 30u, 15360, 1536}, {}},
    {170, 32, {Model::kHy41, 3, "matrix/dense_m", 30u, 27648, 3072}, {}},
    {170, 32, {Model::kHy41, 3, "matrix/dense_m", 30u, 2048, 1024}, {}},
    {170, 32, {Model::kHy41, 3, "matrix/dense_m", 30u, 3072, 13824}, {}},
    {170, 32, {Model::kHy41, 3, "tail/loop", 0u, 120832, 0}, {}},
    // RTX 5090 hy41 M = 4
    {170, 32, {Model::kHy41, 4, "step/stages", 0u, 0, 0}, {}},
    {170, 32, {Model::kHy41, 4, "experts_up/xl", 16u, 3072, 1536}, {{"warps", 6}, {"rows", 4}, {"ctas", 340}}},  // 116 registers, 6 warps, 2.0 blocks per SM
    {170, 32, {Model::kHy41, 4, "experts_down/xl", 18u, 1536, 1536}, {}},
    {170, 32, {Model::kHy41, 4, "matrix/dense_m", 30u, 3072, 3072}, {{"warps", 6}, {"split", 2}, {"fat_rows", 4}, {"lane_rows", 1}, {"ahead", 2}, {"small", 0}}},  // 125 registers, 6 warps, 1.5 blocks per SM
    {170, 32, {Model::kHy41, 4, "matrix/dense_m", 8u, 16384, 3072}, {}},
    {170, 32, {Model::kHy41, 4, "matrix/dense_m", 8u, 3072, 16384}, {{"warps", 4}, {"split", 4}, {"fat_rows", 4}, {"lane_rows", 4}, {"ahead", 1}, {"small", 0}}},  // 168 registers, 4 warps, 1.1 blocks per SM
    {170, 32, {Model::kHy41, 4, "window/window", 0u, 0, 0}, {}},
    {170, 32, {Model::kHy41, 4, "matrix/dense_m", 30u, 16384, 1024}, {}},
    {170, 32, {Model::kHy41, 4, "sparse/search", 0u, 0, 0}, {}},
    {170, 32, {Model::kHy41, 4, "sparse/hysparse", 0u, 0, 0}, {}},
    {170, 32, {Model::kHy41, 4, "streams/streams", 0u, 0, 0}, {}},
    {170, 32, {Model::kHy41, 4, "matrix/dense_m", 30u, 1536, 3072}, {{"warps", 8}, {"split", 4}, {"fat_rows", 2}, {"lane_rows", 1}, {"ahead", 1}, {"small", 0}}},  // 66 registers, 8 warps, 2.3 blocks per SM
    {170, 32, {Model::kHy41, 4, "matrix/dense_m", 30u, 120832, 3072}, {}},
    {170, 32, {Model::kHy41, 4, "matrix/dense_m", 30u, 1024, 3072}, {{"warps", 8}, {"split", 4}, {"fat_rows", 4}, {"lane_rows", 1}, {"ahead", 2}, {"small", 0}}},  // 125 registers, 8 warps, 0.8 blocks per SM
    {170, 32, {Model::kHy41, 4, "matrix/dense_m", 0u, 512, 3072}, {}},
    {170, 32, {Model::kHy41, 4, "matrix/dense_m", 30u, 576, 3072}, {}},
    {170, 32, {Model::kHy41, 4, "matrix/dense_m", 8u, 8192, 3072}, {}},
    {170, 32, {Model::kHy41, 4, "matrix/dense_m", 8u, 3072, 8192}, {{"warps", 4}, {"split", 2}, {"fat_rows", 4}, {"lane_rows", 2}, {"ahead", 1}, {"small", 0}}},  // 168 registers, 4 warps, 1.1 blocks per SM
    {170, 32, {Model::kHy41, 4, "matrix/dense_m", 30u, 8192, 1024}, {}},
    {170, 32, {Model::kHy41, 4, "matrix/dense_m", 30u, 15360, 1536}, {}},
    {170, 32, {Model::kHy41, 4, "matrix/dense_m", 30u, 27648, 3072}, {}},
    {170, 32, {Model::kHy41, 4, "matrix/dense_m", 0u, 16, 3072}, {}},
    {170, 32, {Model::kHy41, 4, "matrix/dense_m", 30u, 2048, 1024}, {}},
    {170, 32, {Model::kHy41, 4, "matrix/dense_m", 30u, 128, 3072}, {}},
    {170, 32, {Model::kHy41, 4, "matrix/dense_m", 30u, 3072, 13824}, {}},
    {170, 32, {Model::kHy41, 4, "tail/loop", 0u, 120832, 0}, {}},
    // RTX 5080 qwen4 M = 1
    {84, 16, {Model::kQwen4, 1, "reads/reads", 0u, 0, 0}, {{"down_warps", 12}, {"down_rows", 4}, {"up_rows", 4}}},  // 96 registers, 12 warps, 0.6 blocks per SM; nothing with at most 64 registers was found
    {84, 16, {Model::kQwen4, 1, "matrix/choice", 14u, 248320, 2048}, {{"kernel", 0}}},
    {84, 16, {Model::kQwen4, 1, "matrix/dense", 14u, 248320, 2048}, {{"warps", 4}, {"split", 1}, {"fat_rows", 4}, {"lane_rows", 1}, {"ahead", 1}}},  // 165 registers, 4 warps, 184.8 blocks per SM; at most 64 registers: warps 2, split 1, fat_rows 1, lane_rows 1, ahead 1, -0 us per step (-0.2% of this launch)
    {84, 16, {Model::kQwen4, 1, "experts_down/xl", 6u, 2048, 512}, {{"warps", 4}, {"rows", 4}, {"ctas", 336}}},  // 128 registers, 4 warps, 4.0 blocks per SM; at most 64 registers: warps 8, rows 1, ctas 336, +60 us per step (+20.7% of this launch)
    {84, 16, {Model::kQwen4, 1, "matrix/choice", 13u, 12288, 2048}, {{"kernel", 1}}},
    {84, 16, {Model::kQwen4, 1, "matrix/q5k", 13u, 12288, 2048}, {{"warps", 8}, {"split", 1}, {"rows", 4}, {"batch", 1}, {"groups", 1}, {"small", 0}}},  // 128 registers, 8 warps, 4.6 blocks per SM; at most 64 registers: warps 4, split 1, rows 1, batch 1, groups 2, small 0, +6 us per step (+2.5% of this launch)
    {84, 16, {Model::kQwen4, 1, "experts_up/xl", 6u, 1024, 2048}, {{"warps", 20}, {"rows", 2}, {"ctas", 84}}},  // 76 registers, 20 warps, 1.0 blocks per SM; at most 64 registers: warps 12, rows 1, ctas 168, +14 us per step (+7.0% of this launch)
    {84, 16, {Model::kQwen4, 1, "state/state", 0u, 0, 0}, {{"warps", 8}, {"rows_per_warp", 16}, {"lazy", 8}}},  // 128 registers, 9 warps, 0.4 blocks per SM
    {84, 16, {Model::kQwen4, 1, "matrix/choice", 13u, 2048, 4096}, {{"kernel", 1}}},
    {84, 16, {Model::kQwen4, 1, "matrix/q5k", 13u, 2048, 4096}, {{"warps", 8}, {"split", 1}, {"rows", 4}, {"batch", 1}, {"groups", 1}, {"small", 0}}},  // 128 registers, 8 warps, 0.8 blocks per SM; at most 64 registers: warps 4, split 2, rows 1, batch 1, groups 1, small 0, +0 us per step (+0.3% of this launch)
    {84, 16, {Model::kQwen4, 1, "sparse/search", 0u, 0, 0}, {{"scan_ctas", 84}, {"scan_warps", 16}, {"select_ctas", 2}}},  // 64 registers, 8 warps, 0.0 blocks per SM
    {84, 16, {Model::kQwen4, 1, "sparse/selected", 0u, 0, 0}, {{"rows", 64}, {"merge_columns", 64}}},  // 64 registers, 8 warps, 0.0 blocks per SM
    {84, 16, {Model::kQwen4, 1, "matrix/choice", 23u, 12288, 2048}, {{"kernel", 4}}},
    {84, 16, {Model::kQwen4, 1, "matrix/iqd", 23u, 12288, 2048}, {{"warps", 16}, {"split", 1}, {"rows", 2}, {"burst", 0}, {"loads_first", 0}, {"ctas", 252}, {"small", 0}}},  // 64 registers, 16 warps, 3.0 blocks per SM
    {84, 16, {Model::kQwen4, 1, "experts_up/xl", 4u, 1024, 2048}, {{"warps", 6}, {"rows", 4}, {"ctas", 168}}},  // 126 registers, 6 warps, 2.0 blocks per SM; at most 64 registers: warps 12, rows 1, ctas 168, +14 us per step (+14.9% of this launch)
    {84, 16, {Model::kQwen4, 1, "matrix/choice", 12u, 12288, 2048}, {{"kernel", 1}}},
    {84, 16, {Model::kQwen4, 1, "matrix/q5k", 12u, 12288, 2048}, {{"warps", 8}, {"split", 1}, {"rows", 4}, {"batch", 1}, {"groups", 4}, {"small", 0}}},  // 115 registers, 8 warps, 1.1 blocks per SM
    {84, 16, {Model::kQwen4, 1, "matrix/dense", 30u, 1664, 2048}, {{"warps", 8}, {"split", 4}, {"fat_rows", 4}, {"lane_rows", 1}, {"ahead", 1}}},  // 56 registers, 8 warps, 2.5 blocks per SM
    {84, 16, {Model::kQwen4, 1, "matrix/choice", 14u, 2048, 4096}, {{"kernel", 0}}},
    {84, 16, {Model::kQwen4, 1, "matrix/dense", 14u, 2048, 4096}, {{"warps", 8}, {"split", 1}, {"fat_rows", 1}, {"lane_rows", 1}, {"ahead", 1}}},  // 56 registers, 8 warps, 3.0 blocks per SM
    {84, 16, {Model::kQwen4, 1, "matrix/choice", 23u, 8192, 2048}, {{"kernel", 4}}},
    {84, 16, {Model::kQwen4, 1, "matrix/iqd", 23u, 8192, 2048}, {{"warps", 16}, {"split", 1}, {"rows", 2}, {"burst", 0}, {"loads_first", 0}, {"ctas", 168}, {"small", 0}}},  // 64 registers, 16 warps, 2.0 blocks per SM
    {84, 16, {Model::kQwen4, 1, "matrix/choice", 12u, 2048, 4096}, {{"kernel", 1}}},
    {84, 16, {Model::kQwen4, 1, "matrix/q5k", 12u, 2048, 4096}, {{"warps", 2}, {"split", 2}, {"rows", 4}, {"batch", 1}, {"groups", 1}, {"small", 0}}},  // 115 registers, 2 warps, 6.1 blocks per SM
    {84, 16, {Model::kQwen4, 1, "experts_up/xl", 2u, 1024, 2048}, {{"warps", 6}, {"rows", 4}, {"ctas", 168}}},  // 120 registers, 6 warps, 2.0 blocks per SM; at most 64 registers: warps 12, rows 2, ctas 168, +5 us per step (+11.4% of this launch)
    {84, 16, {Model::kQwen4, 1, "ngram/dense", 30u, 10240, 2048}, {{"warps", 4}, {"split", 2}, {"fat_rows", 2}, {"lane_rows", 1}, {"ahead", 2}}},  // 48 registers, 4 warps, 30.5 blocks per SM
    {84, 16, {Model::kQwen4, 1, "experts_down/xl", 4u, 2048, 512}, {{"warps", 8}, {"rows", 4}, {"ctas", 168}}},  // 126 registers, 8 warps, 2.0 blocks per SM; at most 64 registers: warps 10, rows 1, ctas 252, +10 us per step (+25.8% of this launch)
    {84, 16, {Model::kQwen4, 1, "experts_down/xl", 5u, 2048, 512}, {{"warps", 6}, {"rows", 2}, {"ctas", 336}}},  // 63 registers, 6 warps, 4.0 blocks per SM
    {84, 16, {Model::kQwen4, 1, "experts_up/xl", 3u, 1024, 2048}, {{"warps", 6}, {"rows", 4}, {"ctas", 168}}},  // 118 registers, 6 warps, 2.0 blocks per SM; at most 64 registers: warps 12, rows 2, ctas 168, +3 us per step (+7.8% of this launch)
    {84, 16, {Model::kQwen4, 1, "matrix/choice", 13u, 8192, 2048}, {{"kernel", 1}}},
    {84, 16, {Model::kQwen4, 1, "matrix/q5k", 13u, 8192, 2048}, {{"warps", 4}, {"split", 1}, {"rows", 1}, {"batch", 1}, {"groups", 1}, {"small", 0}}},  // 46 registers, 4 warps, 24.4 blocks per SM
    {84, 16, {Model::kQwen4, 1, "experts_up/xl", 5u, 1024, 2048}, {{"warps", 6}, {"rows", 4}, {"ctas", 168}}},  // 126 registers, 6 warps, 2.0 blocks per SM; at most 64 registers: warps 20, rows 2, ctas 84, +3 us per step (+8.1% of this launch)
    {84, 16, {Model::kQwen4, 1, "matrix/choice", 23u, 2048, 4096}, {{"kernel", 4}}},
    {84, 16, {Model::kQwen4, 1, "matrix/iqd", 23u, 2048, 4096}, {{"warps", 8}, {"split", 2}, {"rows", 4}, {"burst", 0}, {"loads_first", 1}, {"ctas", 336}, {"small", 0}}},  // 92 registers, 8 warps, 1.5 blocks per SM
    {84, 16, {Model::kQwen4, 1, "last_read/reads", 0u, 0, 0}, {{"down_warps", 8}, {"down_rows", 4}, {"up_rows", 2}}},  // 123 registers, 8 warps, 0.8 blocks per SM
    {84, 16, {Model::kQwen4, 1, "matrix/choice", 12u, 8192, 2048}, {{"kernel", 1}}},
    {84, 16, {Model::kQwen4, 1, "matrix/q5k", 12u, 8192, 2048}, {{"warps", 8}, {"split", 1}, {"rows", 4}, {"batch", 1}, {"groups", 4}, {"small", 0}}},  // 115 registers, 8 warps, 0.8 blocks per SM
    {84, 16, {Model::kQwen4, 1, "experts_down/xl", 3u, 2048, 512}, {{"warps", 8}, {"rows", 2}, {"ctas", 252}}},  // 64 registers, 8 warps, 3.0 blocks per SM
    {84, 16, {Model::kQwen4, 1, "experts_down/xl", 2u, 2048, 512}, {{"warps", 8}, {"rows", 2}, {"ctas", 168}}},  // 63 registers, 8 warps, 2.0 blocks per SM
    {84, 16, {Model::kQwen4, 1, "experts_up/xl", 1u, 1024, 2048}, {{"warps", 8}, {"rows", 2}, {"ctas", 336}}},  // 64 registers, 8 warps, 4.0 blocks per SM
    {84, 16, {Model::kQwen4, 1, "tail/loop", 0u, 248320, 0}, {{"threads", 256}, {"per_cta", 2048}, {"regs64", 0}}},  // 63 registers, 8 warps, 1.4 blocks per SM
    // RTX 5080 qwen4 M = 4
    {84, 16, {Model::kQwen4, 4, "reads/reads", 0u, 0, 0}, {{"down_warps", 12}, {"down_rows", 4}, {"up_rows", 2}}},  // 167 registers, 12 warps, 0.6 blocks per SM; nothing with at most 64 registers was found
    {84, 16, {Model::kQwen4, 4, "experts_down/xl", 6u, 2048, 512}, {{"warps", 4}, {"rows", 4}, {"ctas", 336}}},  // 128 registers, 4 warps, 4.0 blocks per SM; at most 64 registers: warps 10, rows 1, ctas 252, +210 us per step (+33.7% of this launch)
    {84, 16, {Model::kQwen4, 4, "experts_up/xl", 6u, 1024, 2048}, {{"warps", 8}, {"rows", 4}, {"ctas", 168}}},  // 128 registers, 8 warps, 2.0 blocks per SM; at most 64 registers: warps 16, rows 1, ctas 168, +163 us per step (+30.6% of this launch)
    {84, 16, {Model::kQwen4, 4, "matrix/choice", 13u, 12288, 2048}, {{"kernel", 2}}},
    {84, 16, {Model::kQwen4, 4, "matrix/choice", 14u, 248320, 2048}, {{"kernel", 0}}},
    {84, 16, {Model::kQwen4, 4, "matrix/dense", 14u, 248320, 2048}, {{"warps", 8}, {"split", 1}, {"fat_rows", 2}, {"lane_rows", 1}, {"ahead", 1}}},  // 128 registers, 8 warps, 184.8 blocks per SM
    {84, 16, {Model::kQwen4, 4, "matrix/mma16", 13u, 12288, 2048}, {{"warps", 2}, {"split", 2}, {"groups", 1}, {"burst", 0}, {"loads_first", 1}, {"small", 0}}},  // 125 registers, 2 warps, 9.1 blocks per SM; at most 64 registers: warps 8, split 8, groups 1, burst 1, loads_first 0, small 1, +12 us per step (+3.7% of this launch)
    {84, 16, {Model::kQwen4, 4, "state/state", 0u, 0, 0}, {{"warps", 8}, {"rows_per_warp", 16}, {"lazy", 8}}},  // 167 registers, 9 warps, 0.4 blocks per SM
    {84, 16, {Model::kQwen4, 4, "matrix/choice", 13u, 2048, 4096}, {{"kernel", 2}}},
    {84, 16, {Model::kQwen4, 4, "sparse/search", 0u, 0, 0}, {{"scan_ctas", 84}, {"scan_warps", 32}, {"select_ctas", 2}}},  // 64 registers, 8 warps, 0.1 blocks per SM
    {84, 16, {Model::kQwen4, 4, "sparse/selected", 0u, 0, 0}, {{"rows", 64}, {"merge_columns", 64}}},  // 64 registers, 8 warps, 0.1 blocks per SM
    {84, 16, {Model::kQwen4, 4, "matrix/mma16", 13u, 2048, 4096}, {{"warps", 8}, {"split", 8}, {"groups", 1}, {"burst", 1}, {"loads_first", 1}, {"small", 0}}},  // 104 registers, 8 warps, 1.5 blocks per SM; at most 64 registers: warps 8, split 1, groups 1, burst 0, loads_first 0, small 1, +87 us per step (+37.7% of this launch)
    {84, 16, {Model::kQwen4, 4, "experts_up/xl", 4u, 1024, 2048}, {{"warps", 12}, {"rows", 4}, {"ctas", 84}}},  // 126 registers, 12 warps, 1.0 blocks per SM; at most 64 registers: warps 16, rows 1, ctas 168, +95 us per step (+43.3% of this launch)
    {84, 16, {Model::kQwen4, 4, "matrix/choice", 23u, 12288, 2048}, {{"kernel", 0}}},
    {84, 16, {Model::kQwen4, 4, "matrix/dense", 23u, 12288, 2048}, {{"warps", 4}, {"split", 1}, {"fat_rows", 4}, {"lane_rows", 1}, {"ahead", 1}}},  // 128 registers, 4 warps, 9.1 blocks per SM
    {84, 16, {Model::kQwen4, 4, "matrix/choice", 12u, 12288, 2048}, {{"kernel", 2}}},
    {84, 16, {Model::kQwen4, 4, "matrix/mma16", 12u, 12288, 2048}, {{"warps", 4}, {"split", 4}, {"groups", 1}, {"burst", 1}, {"loads_first", 0}, {"small", 0}}},  // 92 registers, 4 warps, 9.1 blocks per SM; at most 64 registers: warps 8, split 8, groups 1, burst 1, loads_first 0, small 1, +14 us per step (+11.4% of this launch)
    {84, 16, {Model::kQwen4, 4, "experts_up/xl", 2u, 1024, 2048}, {{"warps", 8}, {"rows", 4}, {"ctas", 168}}},  // 120 registers, 8 warps, 2.0 blocks per SM; at most 64 registers: warps 24, rows 2, ctas 84, +20 us per step (+17.7% of this launch)
    {84, 16, {Model::kQwen4, 4, "matrix/dense", 30u, 1664, 2048}, {{"warps", 8}, {"split", 2}, {"fat_rows", 2}, {"lane_rows", 1}, {"ahead", 2}}},  // 70 registers, 8 warps, 2.5 blocks per SM; at most 64 registers: warps 8, split 2, fat_rows 1, lane_rows 1, ahead 2, +19 us per step (+18.0% of this launch)
    {84, 16, {Model::kQwen4, 4, "matrix/choice", 14u, 2048, 4096}, {{"kernel", 0}}},
    {84, 16, {Model::kQwen4, 4, "matrix/dense", 14u, 2048, 4096}, {{"warps", 4}, {"split", 1}, {"fat_rows", 2}, {"lane_rows", 1}, {"ahead", 1}}},  // 128 registers, 4 warps, 3.0 blocks per SM
    {84, 16, {Model::kQwen4, 4, "experts_up/xl", 3u, 1024, 2048}, {{"warps", 16}, {"rows", 4}, {"ctas", 84}}},  // 118 registers, 16 warps, 1.0 blocks per SM; at most 64 registers: warps 12, rows 2, ctas 168, +9 us per step (+9.4% of this launch)
    {84, 16, {Model::kQwen4, 4, "experts_up/xl", 5u, 1024, 2048}, {{"warps", 16}, {"rows", 4}, {"ctas", 84}}},  // 126 registers, 16 warps, 1.0 blocks per SM; at most 64 registers: warps 8, rows 2, ctas 336, +6 us per step (+6.7% of this launch)
    {84, 16, {Model::kQwen4, 4, "matrix/choice", 23u, 8192, 2048}, {{"kernel", 0}}},
    {84, 16, {Model::kQwen4, 4, "matrix/dense", 23u, 8192, 2048}, {{"warps", 4}, {"split", 1}, {"fat_rows", 4}, {"lane_rows", 1}, {"ahead", 1}}},  // 128 registers, 4 warps, 6.1 blocks per SM
    {84, 16, {Model::kQwen4, 4, "experts_down/xl", 5u, 2048, 512}, {{"warps", 4}, {"rows", 4}, {"ctas", 336}}},  // 127 registers, 4 warps, 4.0 blocks per SM; at most 64 registers: warps 16, rows 2, ctas 168, +9 us per step (+11.4% of this launch)
    {84, 16, {Model::kQwen4, 4, "matrix/choice", 12u, 2048, 4096}, {{"kernel", 2}}},
    {84, 16, {Model::kQwen4, 4, "matrix/mma16", 12u, 2048, 4096}, {{"warps", 8}, {"split", 8}, {"groups", 1}, {"burst", 0}, {"loads_first", 1}, {"small", 0}}},  // 98 registers, 8 warps, 1.5 blocks per SM; at most 64 registers: warps 4, split 1, groups 1, burst 0, loads_first 0, small 1, +38 us per step (+50.0% of this launch)
    {84, 16, {Model::kQwen4, 4, "experts_down/xl", 4u, 2048, 512}, {{"warps", 16}, {"rows", 4}, {"ctas", 84}}},  // 126 registers, 16 warps, 1.0 blocks per SM; at most 64 registers: warps 16, rows 1, ctas 168, +27 us per step (+35.9% of this launch)
    {84, 16, {Model::kQwen4, 4, "matrix/choice", 13u, 8192, 2048}, {{"kernel", 2}}},
    {84, 16, {Model::kQwen4, 4, "matrix/mma16", 13u, 8192, 2048}, {{"warps", 4}, {"split", 2}, {"groups", 1}, {"burst", 0}, {"loads_first", 1}, {"small", 0}}},  // 125 registers, 4 warps, 3.0 blocks per SM
    {84, 16, {Model::kQwen4, 4, "ngram/dense", 30u, 10240, 2048}, {{"warps", 8}, {"split", 1}, {"fat_rows", 4}, {"lane_rows", 1}, {"ahead", 2}}},  // 116 registers, 8 warps, 3.8 blocks per SM
    {84, 16, {Model::kQwen4, 4, "matrix/choice", 23u, 2048, 4096}, {{"kernel", 0}}},
    {84, 16, {Model::kQwen4, 4, "matrix/dense", 23u, 2048, 4096}, {{"warps", 4}, {"split", 1}, {"fat_rows", 4}, {"lane_rows", 1}, {"ahead", 1}}},  // 128 registers, 4 warps, 1.5 blocks per SM
    {84, 16, {Model::kQwen4, 4, "matrix/choice", 12u, 8192, 2048}, {{"kernel", 2}}},
    {84, 16, {Model::kQwen4, 4, "experts_up/xl", 1u, 1024, 2048}, {{"warps", 8}, {"rows", 2}, {"ctas", 336}}},  // 64 registers, 8 warps, 4.0 blocks per SM
    {84, 16, {Model::kQwen4, 4, "experts_down/xl", 3u, 2048, 512}, {{"warps", 8}, {"rows", 2}, {"ctas", 336}}},  // 64 registers, 8 warps, 4.0 blocks per SM
    {84, 16, {Model::kQwen4, 4, "experts_down/xl", 2u, 2048, 512}, {{"warps", 8}, {"rows", 2}, {"ctas", 336}}},  // 63 registers, 8 warps, 4.0 blocks per SM
    {84, 16, {Model::kQwen4, 4, "last_read/reads", 0u, 0, 0}, {{"down_warps", 8}, {"down_rows", 4}, {"up_rows", 2}}},  // 168 registers, 8 warps, 0.8 blocks per SM
    {84, 16, {Model::kQwen4, 4, "matrix/mma16", 12u, 8192, 2048}, {{"warps", 2}, {"split", 1}, {"groups", 1}, {"burst", 0}, {"loads_first", 0}, {"small", 0}}},  // 104 registers, 2 warps, 3.0 blocks per SM
    {84, 16, {Model::kQwen4, 4, "tail/loop", 0u, 248320, 0}, {{"threads", 256}, {"per_cta", 4096}, {"regs64", 0}}},  // 63 registers, 8 warps, 2.9 blocks per SM
    // RTX 5080 nemochonk M = 1
    {84, 16, {Model::kNemoChonk, 1, "step/stages", 0u, 0, 0}, {{"stage_input", 1}, {"stage_output", 1}, {"stage_middle", 1}, {"stage_down", 1}, {"stage_small", 1}, {"stage_streams", 1}}},
    {84, 16, {Model::kNemoChonk, 1, "step/triggers", 0u, 0, 0}, {{"early", 0}}},
    {84, 16, {Model::kNemoChonk, 1, "input_linear/joint", 0u, 0, 0}, {{"warps", 5}, {"rows", 4}, {"ctas", 168}, {"dense_cost", 80}, {"row_cost", 25}}},  // 135 registers, 6 warps, 1.9 blocks per SM
    {84, 16, {Model::kNemoChonk, 1, "output_and_up/joint", 0u, 0, 0}, {{"warps", 8}, {"rows", 4}, {"ctas", 84}, {"dense_cost", 80}, {"row_cost", 25}}},  // 147 registers, 9 warps, 0.9 blocks per SM; nothing with at most 64 registers was found
    {84, 16, {Model::kNemoChonk, 1, "up_and_down/joint", 0u, 0, 0}, {{"warps", 2}, {"rows", 4}, {"ctas", 336}, {"dense_cost", 80}, {"row_cost", 25}}},  // 147 registers, 3 warps, 3.9 blocks per SM; nothing with at most 64 registers was found
    {84, 16, {Model::kNemoChonk, 1, "down/joint", 0u, 0, 0}, {{"warps", 10}, {"rows", 2}, {"ctas", 168}, {"dense_cost", 120}, {"row_cost", 25}}},  // 72 registers, 11 warps, 1.4 blocks per SM; nothing with at most 64 registers was found
    {84, 16, {Model::kNemoChonk, 1, "matrix/iqd", 21u, 262144, 3072}, {{"warps", 6}, {"split", 1}, {"rows", 4}, {"burst", 0}, {"loads_first", 1}, {"ctas", 504}, {"small", 0}}},  // 124 registers, 6 warps, 6.0 blocks per SM; at most 64 registers: warps 16, split 1, rows 2, burst 0, loads_first 0, ctas 168, small 1, +8 us per step (+2.5% of this launch)
    {84, 16, {Model::kNemoChonk, 1, "input_linear_dense/joint", 0u, 0, 0}, {{"warps", 4}, {"rows", 4}, {"ctas", 168}, {"dense_cost", 80}, {"row_cost", 25}}},  // 135 registers, 5 warps, 2.0 blocks per SM; nothing with at most 64 registers was found
    {84, 16, {Model::kNemoChonk, 1, "input_sparse/joint", 0u, 0, 0}, {{"warps", 12}, {"rows", 2}, {"ctas", 168}, {"dense_cost", 80}, {"row_cost", 0}}},  // 72 registers, 13 warps, 1.8 blocks per SM; nothing with at most 64 registers was found
    {84, 16, {Model::kNemoChonk, 1, "state/state", 0u, 0, 0}, {{"warps", 8}, {"rows_per_warp", 4}, {"lazy", 4}}},  // 92 registers, 9 warps, 0.6 blocks per SM
    {84, 16, {Model::kNemoChonk, 1, "matrix/dense", 8u, 3072, 12288}, {{"warps", 16}, {"split", 2}, {"fat_rows", 2}, {"lane_rows", 1}, {"ahead", 1}}},  // 71 registers, 16 warps, 2.3 blocks per SM; at most 64 registers: warps 4, split 4, fat_rows 1, lane_rows 1, ahead 1, -1 us per step (-0.4% of this launch)
    {84, 16, {Model::kNemoChonk, 1, "matrix/dense", 8u, 12288, 3072}, {{"warps", 4}, {"split", 1}, {"fat_rows", 1}, {"lane_rows", 1}, {"ahead", 2}}},  // 63 registers, 4 warps, 36.6 blocks per SM
    {84, 16, {Model::kNemoChonk, 1, "sparse/search", 0u, 0, 0}, {{"scan_ctas", 84}, {"scan_warps", 16}, {"select_ctas", 5}}},  // 64 registers, 8 warps, 0.1 blocks per SM
    {84, 16, {Model::kNemoChonk, 1, "sparse/selected", 0u, 0, 0}, {{"rows", 64}, {"merge_columns", 64}}},  // 64 registers, 8 warps, 0.1 blocks per SM
    {84, 16, {Model::kNemoChonk, 1, "matrix/iqd", 21u, 3072, 1536}, {{"warps", 4}, {"split", 1}, {"rows", 2}, {"burst", 1}, {"loads_first", 1}, {"ctas", 168}, {"small", 0}}},  // 64 registers, 4 warps, 4.6 blocks per SM
    {84, 16, {Model::kNemoChonk, 1, "matrix/iqd", 18u, 3072, 1536}, {{"warps", 2}, {"split", 1}, {"rows", 2}, {"burst", 1}, {"loads_first", 0}, {"ctas", 1344}, {"small", 0}}},  // 60 registers, 2 warps, 9.1 blocks per SM
    {84, 16, {Model::kNemoChonk, 1, "tail/loop", 0u, 262144, 0}, {{"threads", 256}, {"per_cta", 2048}, {"regs64", 0}}},  // 63 registers, 8 warps, 1.5 blocks per SM
    {84, 16, {Model::kNemoChonk, 1, "matrix/iqd", 22u, 3072, 1536}, {{"warps", 8}, {"split", 1}, {"rows", 4}, {"burst", 0}, {"loads_first", 1}, {"ctas", 336}, {"small", 0}}},  // 97 registers, 8 warps, 1.1 blocks per SM
    // RTX 5080 nemochonk M = 2
    {84, 16, {Model::kNemoChonk, 2, "step/stages", 0u, 0, 0}, {{"stage_input", 1}, {"stage_output", 1}, {"stage_middle", 1}, {"stage_down", 1}, {"stage_small", 1}, {"stage_streams", 1}}},
    {84, 16, {Model::kNemoChonk, 2, "step/triggers", 0u, 0, 0}, {{"early", 0}}},
    {84, 16, {Model::kNemoChonk, 2, "output_and_up/joint", 0u, 0, 0}, {{"dense_cost", 53}}},  // 168 registers, 9 warps, 1.0 blocks per SM
    {84, 16, {Model::kNemoChonk, 2, "up_and_down/joint", 0u, 0, 0}, {{"warps", 8}, {"rows", 4}, {"ctas", 84}, {"dense_cost", 80}, {"row_cost", 60}}},  // 168 registers, 9 warps, 1.0 blocks per SM
    {84, 16, {Model::kNemoChonk, 2, "input_linear/joint", 0u, 0, 0}, {{"warps", 8}, {"rows", 4}, {"ctas", 84}, {"dense_cost", 80}, {"row_cost", 60}}},  // 168 registers, 9 warps, 1.0 blocks per SM
    {84, 16, {Model::kNemoChonk, 2, "sparse/search", 0u, 0, 0}, {{"scan_ctas", 84}, {"scan_warps", 32}, {"select_ctas", 5}}},  // 64 registers, 8 warps, 0.1 blocks per SM
    {84, 16, {Model::kNemoChonk, 2, "sparse/selected", 0u, 0, 0}, {{"rows", 64}, {"merge_columns", 64}}},  // 64 registers, 8 warps, 0.1 blocks per SM
    {84, 16, {Model::kNemoChonk, 2, "input_linear_dense/joint", 0u, 0, 0}, {{"warps", 8}, {"rows", 4}, {"ctas", 84}, {"dense_cost", 80}, {"row_cost", 60}}},  // 168 registers, 9 warps, 1.0 blocks per SM
    {84, 16, {Model::kNemoChonk, 2, "down/joint", 0u, 0, 0}, {{"warps", 5}, {"rows", 4}, {"ctas", 168}, {"dense_cost", 120}, {"row_cost", 60}}},  // 168 registers, 6 warps, 1.4 blocks per SM; nothing with at most 64 registers was found
    {84, 16, {Model::kNemoChonk, 2, "matrix/iqm", 21u, 262144, 3072}, {{"warps", 8}, {"split", 1}, {"rows", 4}, {"burst", 0}, {"loads_first", 1}, {"ctas", 168}, {"small", 0}, {"cores", 0}}},  // 128 registers, 8 warps, 2.0 blocks per SM; at most 64 registers: warps 16, split 1, rows 1, burst 0, loads_first 0, ctas 168, small 1, cores 0, +265 us per step (+76.7% of this launch)
    {84, 16, {Model::kNemoChonk, 2, "state/state", 0u, 0, 0}, {{"warps", 8}, {"rows_per_warp", 4}, {"lazy", 4}}},  // 104 registers, 9 warps, 0.6 blocks per SM
    {84, 16, {Model::kNemoChonk, 2, "input_sparse/joint", 0u, 0, 0}, {{"warps", 8}, {"rows", 2}, {"ctas", 168}, {"dense_cost", 80}, {"row_cost", 60}}},  // 96 registers, 9 warps, 1.8 blocks per SM
    {84, 16, {Model::kNemoChonk, 2, "matrix/dense_m", 8u, 12288, 3072}, {{"warps", 16}, {"split", 1}, {"fat_rows", 2}, {"lane_rows", 2}, {"ahead", 1}, {"small", 0}}},  // 80 registers, 16 warps, 2.3 blocks per SM; at most 64 registers: warps 16, split 1, fat_rows 1, lane_rows 2, ahead 1, small 0, +13 us per step (+7.3% of this launch)
    {84, 16, {Model::kNemoChonk, 2, "matrix/dense_m", 8u, 3072, 12288}, {{"warps", 1}, {"split", 1}, {"fat_rows", 4}, {"lane_rows", 1}, {"ahead", 1}, {"small", 0}}},  // 128 registers, 1 warps, 9.1 blocks per SM
    {84, 16, {Model::kNemoChonk, 2, "matrix/iqm", 21u, 3072, 1536}, {{"warps", 6}, {"split", 1}, {"rows", 2}, {"burst", 0}, {"loads_first", 0}, {"ctas", 168}, {"small", 0}, {"cores", 0}}},  // 108 registers, 6 warps, 2.0 blocks per SM; at most 64 registers: warps 16, split 1, rows 1, burst 0, loads_first 1, ctas 168, small 1, cores 0, +17 us per step (+22.5% of this launch)
    {84, 16, {Model::kNemoChonk, 2, "matrix/iqm", 18u, 3072, 1536}, {{"warps", 4}, {"split", 1}, {"rows", 4}, {"burst", 0}, {"loads_first", 1}, {"ctas", 336}, {"small", 0}, {"cores", 0}}},  // 122 registers, 4 warps, 2.3 blocks per SM
    {84, 16, {Model::kNemoChonk, 2, "tail/loop", 0u, 262144, 0}, {{"threads", 256}, {"per_cta", 4096}, {"regs64", 0}}},  // 63 registers, 8 warps, 1.5 blocks per SM
    {84, 16, {Model::kNemoChonk, 2, "matrix/iqm", 22u, 3072, 1536}, {{"warps", 4}, {"split", 1}, {"rows", 4}, {"burst", 0}, {"loads_first", 1}, {"ctas", 336}, {"small", 0}, {"cores", 0}}},  // 128 registers, 4 warps, 2.3 blocks per SM
    // RTX 5080 nemochonk M = 3
    {84, 16, {Model::kNemoChonk, 3, "step/stages", 0u, 0, 0}, {{"stage_input", 1}, {"stage_output", 1}, {"stage_middle", 1}, {"stage_down", 1}, {"stage_small", 1}, {"stage_streams", 1}}},
    {84, 16, {Model::kNemoChonk, 3, "step/triggers", 0u, 0, 0}, {{"early", 0}}},
    {84, 16, {Model::kNemoChonk, 3, "up_and_down/joint", 0u, 0, 0}, {{"warps", 8}, {"rows", 4}, {"ctas", 84}, {"dense_cost", 80}, {"row_cost", 37}}},  // 168 registers, 9 warps, 1.0 blocks per SM; nothing with at most 64 registers was found
    {84, 16, {Model::kNemoChonk, 3, "output_and_up/joint", 0u, 0, 0}, {{"warps", 5}, {"rows", 4}, {"ctas", 168}, {"dense_cost", 80}, {"row_cost", 25}}},  // 168 registers, 6 warps, 2.0 blocks per SM; nothing with at most 64 registers was found
    {84, 16, {Model::kNemoChonk, 3, "input_linear/joint", 0u, 0, 0}, {{"warps", 8}, {"rows", 4}, {"ctas", 84}, {"dense_cost", 80}, {"row_cost", 25}}},  // 160 registers, 9 warps, 1.0 blocks per SM
    {84, 16, {Model::kNemoChonk, 3, "sparse/search", 0u, 0, 0}, {{"scan_ctas", 42}, {"scan_warps", 32}, {"select_ctas", 21}}},  // 64 registers, 8 warps, 0.8 blocks per SM
    {84, 16, {Model::kNemoChonk, 3, "sparse/selected", 0u, 0, 0}, {{"rows", 64}, {"merge_columns", 64}}},  // 64 registers, 8 warps, 0.8 blocks per SM
    {84, 16, {Model::kNemoChonk, 3, "down/joint", 0u, 0, 0}, {{"warps", 6}, {"rows", 4}, {"ctas", 84}, {"dense_cost", 80}, {"row_cost", 25}}},  // 160 registers, 7 warps, 0.9 blocks per SM; nothing with at most 64 registers was found
    {84, 16, {Model::kNemoChonk, 3, "input_linear_dense/joint", 0u, 0, 0}, {{"warps", 8}, {"rows", 4}, {"ctas", 84}, {"dense_cost", 80}, {"row_cost", 25}}},  // 160 registers, 9 warps, 1.0 blocks per SM
    {84, 16, {Model::kNemoChonk, 3, "matrix/iqm", 21u, 262144, 3072}, {{"warps", 16}, {"split", 1}, {"rows", 4}, {"burst", 0}, {"loads_first", 1}, {"ctas", 84}, {"small", 0}, {"cores", 0}}},  // 128 registers, 16 warps, 1.0 blocks per SM
    {84, 16, {Model::kNemoChonk, 3, "state/state", 0u, 0, 0}, {{"warps", 8}, {"rows_per_warp", 4}, {"lazy", 1}}},  // 123 registers, 9 warps, 0.6 blocks per SM
    {84, 16, {Model::kNemoChonk, 3, "input_sparse/joint", 0u, 0, 0}, {{"warps", 8}, {"rows", 2}, {"ctas", 168}, {"dense_cost", 80}, {"row_cost", 25}}},  // 96 registers, 9 warps, 1.8 blocks per SM
    {84, 16, {Model::kNemoChonk, 3, "matrix/dense_m", 8u, 12288, 3072}, {{"warps", 4}, {"split", 1}, {"fat_rows", 4}, {"lane_rows", 2}, {"ahead", 1}, {"small", 0}}},  // 165 registers, 4 warps, 4.6 blocks per SM
    {84, 16, {Model::kNemoChonk, 3, "matrix/dense_m", 8u, 3072, 12288}, {{"warps", 2}, {"split", 1}, {"fat_rows", 4}, {"lane_rows", 1}, {"ahead", 1}, {"small", 0}}},  // 165 registers, 2 warps, 4.6 blocks per SM
    {84, 16, {Model::kNemoChonk, 3, "matrix/iqm", 21u, 3072, 1536}, {{"warps", 6}, {"split", 2}, {"rows", 8}, {"burst", 0}, {"loads_first", 1}, {"ctas", 168}, {"small", 0}, {"cores", 1}}},  // 128 registers, 6 warps, 1.5 blocks per SM; at most 64 registers: warps 8, split 4, rows 8, burst 0, loads_first 0, ctas 336, small 1, cores 1, +25 us per step (+38.1% of this launch)
    {84, 16, {Model::kNemoChonk, 3, "matrix/iqm", 18u, 3072, 1536}, {{"warps", 4}, {"split", 2}, {"rows", 8}, {"burst", 0}, {"loads_first", 1}, {"ctas", 168}, {"small", 0}, {"cores", 1}}},  // 128 registers, 4 warps, 2.3 blocks per SM
    {84, 16, {Model::kNemoChonk, 3, "tail/loop", 0u, 262144, 0}, {{"threads", 256}, {"per_cta", 4096}, {"regs64", 0}}},  // 63 registers, 8 warps, 2.3 blocks per SM
    {84, 16, {Model::kNemoChonk, 3, "matrix/iqm", 22u, 3072, 1536}, {{"warps", 4}, {"split", 2}, {"rows", 8}, {"burst", 0}, {"loads_first", 0}, {"ctas", 168}, {"small", 0}, {"cores", 1}}},  // 128 registers, 4 warps, 2.3 blocks per SM
    // RTX 5070 Ti qwen4 M = 1
    {70, 16, {Model::kQwen4, 1, "reads/reads", 0u, 0, 0}, {{"down_warps", 12}, {"down_rows", 2}, {"up_rows", 2}}},  // 70 registers, 12 warps, 1.3 blocks per SM; nothing with at most 64 registers was found
    {70, 16, {Model::kQwen4, 1, "matrix/choice", 14u, 248320, 2048}, {{"kernel", 0}}},
    {70, 16, {Model::kQwen4, 1, "matrix/dense", 14u, 248320, 2048}, {{"warps", 4}, {"split", 1}, {"fat_rows", 4}, {"lane_rows", 1}, {"ahead", 1}}},  // 165 registers, 4 warps, 221.7 blocks per SM; at most 64 registers: warps 16, split 1, fat_rows 1, lane_rows 1, ahead 1, +1 us per step (+0.3% of this launch)
    {70, 16, {Model::kQwen4, 1, "experts_down/xl", 6u, 2048, 512}, {{"warps", 12}, {"rows", 4}, {"ctas", 70}}},  // 128 registers, 12 warps, 1.0 blocks per SM; at most 64 registers: warps 8, rows 1, ctas 280, +52 us per step (+16.3% of this launch)
    {70, 16, {Model::kQwen4, 1, "matrix/choice", 13u, 12288, 2048}, {{"kernel", 1}}},
    {70, 16, {Model::kQwen4, 1, "matrix/q5k", 13u, 12288, 2048}, {{"warps", 8}, {"split", 2}, {"rows", 2}, {"batch", 1}, {"groups", 4}, {"small", 0}}},  // 78 registers, 8 warps, 5.5 blocks per SM; at most 64 registers: warps 4, split 1, rows 1, batch 1, groups 2, small 0, +3 us per step (+1.0% of this launch)
    {70, 16, {Model::kQwen4, 1, "experts_up/xl", 6u, 1024, 2048}, {{"warps", 20}, {"rows", 2}, {"ctas", 70}}},  // 76 registers, 20 warps, 1.0 blocks per SM; at most 64 registers: warps 12, rows 1, ctas 140, +36 us per step (+15.5% of this launch)
    {70, 16, {Model::kQwen4, 1, "state/state", 0u, 0, 0}, {{"warps", 8}, {"rows_per_warp", 16}, {"lazy", 8}}},  // 128 registers, 9 warps, 0.5 blocks per SM
    {70, 16, {Model::kQwen4, 1, "matrix/choice", 13u, 2048, 4096}, {{"kernel", 1}}},
    {70, 16, {Model::kQwen4, 1, "matrix/q5k", 13u, 2048, 4096}, {{"warps", 8}, {"split", 2}, {"rows", 2}, {"batch", 1}, {"groups", 2}, {"small", 0}}},  // 78 registers, 8 warps, 1.8 blocks per SM
    {70, 16, {Model::kQwen4, 1, "sparse/search", 0u, 0, 0}, {{"scan_ctas", 70}, {"scan_warps", 16}, {"select_ctas", 2}}},  // 64 registers, 8 warps, 0.0 blocks per SM
    {70, 16, {Model::kQwen4, 1, "sparse/selected", 0u, 0, 0}, {{"rows", 64}, {"merge_columns", 64}}},  // 64 registers, 8 warps, 0.0 blocks per SM
    {70, 16, {Model::kQwen4, 1, "matrix/choice", 23u, 12288, 2048}, {{"kernel", 4}}},
    {70, 16, {Model::kQwen4, 1, "matrix/iqd", 23u, 12288, 2048}, {{"warps", 16}, {"split", 1}, {"rows", 2}, {"burst", 0}, {"loads_first", 0}, {"ctas", 140}, {"small", 0}}},  // 64 registers, 16 warps, 2.0 blocks per SM
    {70, 16, {Model::kQwen4, 1, "experts_up/xl", 4u, 1024, 2048}, {{"warps", 4}, {"rows", 4}, {"ctas", 210}}},  // 126 registers, 4 warps, 3.0 blocks per SM; at most 64 registers: warps 12, rows 1, ctas 140, +22 us per step (+21.4% of this launch)
    {70, 16, {Model::kQwen4, 1, "matrix/choice", 12u, 12288, 2048}, {{"kernel", 1}}},
    {70, 16, {Model::kQwen4, 1, "matrix/q5k", 12u, 12288, 2048}, {{"warps", 8}, {"split", 1}, {"rows", 4}, {"batch", 1}, {"groups", 2}, {"small", 0}}},  // 115 registers, 8 warps, 2.7 blocks per SM; at most 64 registers: warps 2, split 1, rows 2, batch 1, groups 1, small 0, +4 us per step (+3.8% of this launch)
    {70, 16, {Model::kQwen4, 1, "matrix/dense", 30u, 1664, 2048}, {{"warps", 8}, {"split", 4}, {"fat_rows", 4}, {"lane_rows", 1}, {"ahead", 1}}},  // 56 registers, 8 warps, 3.0 blocks per SM
    {70, 16, {Model::kQwen4, 1, "matrix/choice", 14u, 2048, 4096}, {{"kernel", 0}}},
    {70, 16, {Model::kQwen4, 1, "matrix/dense", 14u, 2048, 4096}, {{"warps", 8}, {"split", 1}, {"fat_rows", 2}, {"lane_rows", 1}, {"ahead", 1}}},  // 96 registers, 8 warps, 1.8 blocks per SM
    {70, 16, {Model::kQwen4, 1, "matrix/choice", 23u, 8192, 2048}, {{"kernel", 4}}},
    {70, 16, {Model::kQwen4, 1, "matrix/iqd", 23u, 8192, 2048}, {{"warps", 16}, {"split", 1}, {"rows", 2}, {"burst", 0}, {"loads_first", 0}, {"ctas", 140}, {"small", 0}}},  // 64 registers, 16 warps, 2.0 blocks per SM
    {70, 16, {Model::kQwen4, 1, "matrix/choice", 12u, 2048, 4096}, {{"kernel", 1}}},
    {70, 16, {Model::kQwen4, 1, "matrix/q5k", 12u, 2048, 4096}, {{"warps", 2}, {"split", 2}, {"rows", 4}, {"batch", 1}, {"groups", 1}, {"small", 0}}},  // 115 registers, 2 warps, 7.3 blocks per SM
    {70, 16, {Model::kQwen4, 1, "experts_up/xl", 2u, 1024, 2048}, {{"warps", 4}, {"rows", 4}, {"ctas", 280}}},  // 120 registers, 4 warps, 4.0 blocks per SM; at most 64 registers: warps 12, rows 2, ctas 140, +4 us per step (+8.5% of this launch)
    {70, 16, {Model::kQwen4, 1, "ngram/dense", 30u, 10240, 2048}, {{"warps", 4}, {"split", 2}, {"fat_rows", 2}, {"lane_rows", 1}, {"ahead", 2}}},  // 48 registers, 4 warps, 36.6 blocks per SM
    {70, 16, {Model::kQwen4, 1, "experts_down/xl", 4u, 2048, 512}, {{"warps", 8}, {"rows", 4}, {"ctas", 140}}},  // 126 registers, 8 warps, 2.0 blocks per SM; at most 64 registers: warps 10, rows 1, ctas 210, +11 us per step (+28.1% of this launch)
    {70, 16, {Model::kQwen4, 1, "experts_up/xl", 3u, 1024, 2048}, {{"warps", 4}, {"rows", 4}, {"ctas", 280}}},  // 118 registers, 4 warps, 4.0 blocks per SM; at most 64 registers: warps 12, rows 2, ctas 140, +3 us per step (+7.0% of this launch)
    {70, 16, {Model::kQwen4, 1, "experts_down/xl", 5u, 2048, 512}, {{"warps", 20}, {"rows", 2}, {"ctas", 70}}},  // 63 registers, 20 warps, 1.0 blocks per SM
    {70, 16, {Model::kQwen4, 1, "experts_up/xl", 5u, 1024, 2048}, {{"warps", 4}, {"rows", 4}, {"ctas", 210}}},  // 126 registers, 4 warps, 3.0 blocks per SM; at most 64 registers: warps 12, rows 2, ctas 140, +2 us per step (+5.2% of this launch)
    {70, 16, {Model::kQwen4, 1, "matrix/choice", 13u, 8192, 2048}, {{"kernel", 1}}},
    {70, 16, {Model::kQwen4, 1, "matrix/q5k", 13u, 8192, 2048}, {{"warps", 4}, {"split", 1}, {"rows", 1}, {"batch", 1}, {"groups", 1}, {"small", 0}}},  // 46 registers, 4 warps, 29.3 blocks per SM
    {70, 16, {Model::kQwen4, 1, "matrix/choice", 23u, 2048, 4096}, {{"kernel", 4}}},
    {70, 16, {Model::kQwen4, 1, "matrix/iqd", 23u, 2048, 4096}, {{"warps", 8}, {"split", 2}, {"rows", 4}, {"burst", 0}, {"loads_first", 1}, {"ctas", 280}, {"small", 0}}},  // 92 registers, 8 warps, 1.8 blocks per SM
    {70, 16, {Model::kQwen4, 1, "last_read/reads", 0u, 0, 0}, {{"down_warps", 8}, {"down_rows", 4}, {"up_rows", 2}}},  // 123 registers, 8 warps, 0.9 blocks per SM
    {70, 16, {Model::kQwen4, 1, "matrix/choice", 12u, 8192, 2048}, {{"kernel", 1}}},
    {70, 16, {Model::kQwen4, 1, "matrix/q5k", 12u, 8192, 2048}, {{"warps", 8}, {"split", 1}, {"rows", 4}, {"batch", 1}, {"groups", 4}, {"small", 0}}},  // 115 registers, 8 warps, 0.9 blocks per SM
    {70, 16, {Model::kQwen4, 1, "experts_down/xl", 2u, 2048, 512}, {{"warps", 8}, {"rows", 2}, {"ctas", 140}}},  // 63 registers, 8 warps, 2.0 blocks per SM
    {70, 16, {Model::kQwen4, 1, "experts_up/xl", 1u, 1024, 2048}, {{"warps", 8}, {"rows", 2}, {"ctas", 280}}},  // 64 registers, 8 warps, 4.0 blocks per SM
    {70, 16, {Model::kQwen4, 1, "experts_down/xl", 3u, 2048, 512}, {{"warps", 8}, {"rows", 2}, {"ctas", 210}}},  // 64 registers, 8 warps, 3.0 blocks per SM
    {70, 16, {Model::kQwen4, 1, "tail/loop", 0u, 248320, 0}, {{"threads", 256}, {"per_cta", 2048}, {"regs64", 0}}},  // 63 registers, 8 warps, 1.7 blocks per SM
    // RTX 5070 Ti qwen4 M = 4
    {70, 16, {Model::kQwen4, 4, "reads/reads", 0u, 0, 0}, {{"down_warps", 12}, {"down_rows", 4}, {"up_rows", 2}}},  // 167 registers, 12 warps, 0.7 blocks per SM; nothing with at most 64 registers was found
    {70, 16, {Model::kQwen4, 4, "experts_down/xl", 6u, 2048, 512}, {{"warps", 8}, {"rows", 4}, {"ctas", 140}}},  // 128 registers, 8 warps, 2.0 blocks per SM; at most 64 registers: warps 16, rows 1, ctas 140, +256 us per step (+34.3% of this launch)
    {70, 16, {Model::kQwen4, 4, "experts_up/xl", 6u, 1024, 2048}, {{"warps", 16}, {"rows", 4}, {"ctas", 70}}},  // 128 registers, 16 warps, 1.0 blocks per SM; at most 64 registers: warps 16, rows 1, ctas 140, +262 us per step (+39.2% of this launch)
    {70, 16, {Model::kQwen4, 4, "matrix/choice", 13u, 12288, 2048}, {{"kernel", 2}}},
    {70, 16, {Model::kQwen4, 4, "matrix/choice", 14u, 248320, 2048}, {{"kernel", 0}}},
    {70, 16, {Model::kQwen4, 4, "matrix/dense", 14u, 248320, 2048}, {{"warps", 8}, {"split", 1}, {"fat_rows", 2}, {"lane_rows", 1}, {"ahead", 1}}},  // 128 registers, 8 warps, 221.7 blocks per SM
    {70, 16, {Model::kQwen4, 4, "matrix/mma16", 13u, 12288, 2048}, {{"warps", 4}, {"split", 2}, {"groups", 1}, {"burst", 0}, {"loads_first", 1}, {"small", 0}}},  // 125 registers, 4 warps, 5.5 blocks per SM
    {70, 16, {Model::kQwen4, 4, "state/state", 0u, 0, 0}, {{"warps", 8}, {"rows_per_warp", 8}, {"lazy", 8}}},  // 127 registers, 9 warps, 0.9 blocks per SM; nothing with at most 64 registers was found
    {70, 16, {Model::kQwen4, 4, "sparse/search", 0u, 0, 0}, {{"scan_ctas", 35}, {"scan_warps", 32}, {"select_ctas", 3}}},  // 64 registers, 8 warps, 0.2 blocks per SM
    {70, 16, {Model::kQwen4, 4, "sparse/selected", 0u, 0, 0}, {{"rows", 64}, {"merge_columns", 64}}},  // 64 registers, 8 warps, 0.2 blocks per SM
    {70, 16, {Model::kQwen4, 4, "matrix/choice", 13u, 2048, 4096}, {{"kernel", 2}}},
    {70, 16, {Model::kQwen4, 4, "experts_up/xl", 4u, 1024, 2048}, {{"warps", 16}, {"rows", 4}, {"ctas", 70}}},  // 126 registers, 16 warps, 1.0 blocks per SM; at most 64 registers: warps 24, rows 1, ctas 70, +155 us per step (+55.9% of this launch)
    {70, 16, {Model::kQwen4, 4, "matrix/mma16", 13u, 2048, 4096}, {{"warps", 8}, {"split", 8}, {"groups", 1}, {"burst", 0}, {"loads_first", 1}, {"small", 0}}},  // 125 registers, 8 warps, 1.8 blocks per SM
    {70, 16, {Model::kQwen4, 4, "matrix/choice", 12u, 12288, 2048}, {{"kernel", 2}}},
    {70, 16, {Model::kQwen4, 4, "matrix/choice", 23u, 12288, 2048}, {{"kernel", 0}}},
    {70, 16, {Model::kQwen4, 4, "matrix/dense", 23u, 12288, 2048}, {{"warps", 4}, {"split", 1}, {"fat_rows", 4}, {"lane_rows", 1}, {"ahead", 1}}},  // 128 registers, 4 warps, 11.0 blocks per SM
    {70, 16, {Model::kQwen4, 4, "experts_up/xl", 2u, 1024, 2048}, {{"warps", 16}, {"rows", 4}, {"ctas", 70}}},  // 120 registers, 16 warps, 1.0 blocks per SM; at most 64 registers: warps 32, rows 2, ctas 70, +26 us per step (+18.2% of this launch)
    {70, 16, {Model::kQwen4, 4, "matrix/mma16", 12u, 12288, 2048}, {{"warps", 8}, {"split", 4}, {"groups", 1}, {"burst", 1}, {"loads_first", 0}, {"small", 0}}},  // 92 registers, 8 warps, 5.5 blocks per SM; at most 64 registers: warps 8, split 8, groups 1, burst 1, loads_first 0, small 1, +16 us per step (+10.9% of this launch)
    {70, 16, {Model::kQwen4, 4, "experts_up/xl", 3u, 1024, 2048}, {{"warps", 16}, {"rows", 4}, {"ctas", 70}}},  // 118 registers, 16 warps, 1.0 blocks per SM; at most 64 registers: warps 12, rows 2, ctas 140, +21 us per step (+17.0% of this launch)
    {70, 16, {Model::kQwen4, 4, "experts_up/xl", 5u, 1024, 2048}, {{"warps", 8}, {"rows", 4}, {"ctas", 140}}},  // 126 registers, 8 warps, 2.0 blocks per SM; at most 64 registers: warps 32, rows 2, ctas 70, +11 us per step (+9.1% of this launch)
    {70, 16, {Model::kQwen4, 4, "matrix/dense", 30u, 1664, 2048}, {{"warps", 8}, {"split", 2}, {"fat_rows", 2}, {"lane_rows", 1}, {"ahead", 1}}},  // 66 registers, 8 warps, 3.0 blocks per SM; at most 64 registers: warps 8, split 2, fat_rows 1, lane_rows 1, ahead 1, +16 us per step (+13.5% of this launch)
    {70, 16, {Model::kQwen4, 4, "matrix/choice", 14u, 2048, 4096}, {{"kernel", 0}}},
    {70, 16, {Model::kQwen4, 4, "matrix/dense", 14u, 2048, 4096}, {{"warps", 4}, {"split", 1}, {"fat_rows", 2}, {"lane_rows", 1}, {"ahead", 1}}},  // 128 registers, 4 warps, 3.7 blocks per SM
    {70, 16, {Model::kQwen4, 4, "experts_down/xl", 5u, 2048, 512}, {{"warps", 16}, {"rows", 4}, {"ctas", 70}}},  // 127 registers, 16 warps, 1.0 blocks per SM; at most 64 registers: warps 16, rows 2, ctas 140, +18 us per step (+17.0% of this launch)
    {70, 16, {Model::kQwen4, 4, "matrix/choice", 23u, 8192, 2048}, {{"kernel", 0}}},
    {70, 16, {Model::kQwen4, 4, "matrix/dense", 23u, 8192, 2048}, {{"warps", 4}, {"split", 1}, {"fat_rows", 4}, {"lane_rows", 1}, {"ahead", 1}}},  // 128 registers, 4 warps, 7.3 blocks per SM
    {70, 16, {Model::kQwen4, 4, "matrix/choice", 12u, 2048, 4096}, {{"kernel", 2}}},
    {70, 16, {Model::kQwen4, 4, "experts_down/xl", 4u, 2048, 512}, {{"warps", 16}, {"rows", 4}, {"ctas", 70}}},  // 126 registers, 16 warps, 1.0 blocks per SM; at most 64 registers: warps 24, rows 1, ctas 70, +42 us per step (+46.0% of this launch)
    {70, 16, {Model::kQwen4, 4, "matrix/mma16", 12u, 2048, 4096}, {{"warps", 8}, {"split", 8}, {"groups", 1}, {"burst", 0}, {"loads_first", 1}, {"small", 0}}},  // 98 registers, 8 warps, 1.8 blocks per SM; at most 64 registers: warps 8, split 1, groups 1, burst 0, loads_first 0, small 1, +42 us per step (+48.0% of this launch)
    {70, 16, {Model::kQwen4, 4, "matrix/choice", 13u, 8192, 2048}, {{"kernel", 2}}},
    {70, 16, {Model::kQwen4, 4, "matrix/mma16", 13u, 8192, 2048}, {{"warps", 4}, {"split", 2}, {"groups", 1}, {"burst", 0}, {"loads_first", 1}, {"small", 0}}},  // 125 registers, 4 warps, 3.7 blocks per SM
    {70, 16, {Model::kQwen4, 4, "ngram/dense", 30u, 10240, 2048}, {{"warps", 8}, {"split", 1}, {"fat_rows", 4}, {"lane_rows", 1}, {"ahead", 2}}},  // 116 registers, 8 warps, 4.6 blocks per SM
    {70, 16, {Model::kQwen4, 4, "matrix/choice", 23u, 2048, 4096}, {{"kernel", 0}}},
    {70, 16, {Model::kQwen4, 4, "matrix/dense", 23u, 2048, 4096}, {{"warps", 16}, {"split", 8}, {"fat_rows", 4}, {"lane_rows", 2}, {"ahead", 1}}},  // 128 registers, 16 warps, 1.8 blocks per SM; nothing with at most 64 registers was found
    {70, 16, {Model::kQwen4, 4, "experts_up/xl", 1u, 1024, 2048}, {{"warps", 8}, {"rows", 2}, {"ctas", 280}}},  // 64 registers, 8 warps, 4.0 blocks per SM
    {70, 16, {Model::kQwen4, 4, "matrix/choice", 12u, 8192, 2048}, {{"kernel", 1}}},
    {70, 16, {Model::kQwen4, 4, "matrix/q5k", 12u, 8192, 2048}, {{"warps", 4}, {"split", 1}, {"rows", 1}, {"batch", 1}, {"groups", 2}, {"small", 0}}},  // 80 registers, 4 warps, 14.6 blocks per SM
    {70, 16, {Model::kQwen4, 4, "experts_down/xl", 2u, 2048, 512}, {{"warps", 8}, {"rows", 2}, {"ctas", 280}}},  // 63 registers, 8 warps, 4.0 blocks per SM
    {70, 16, {Model::kQwen4, 4, "experts_down/xl", 3u, 2048, 512}, {{"warps", 8}, {"rows", 2}, {"ctas", 280}}},  // 64 registers, 8 warps, 4.0 blocks per SM
    {70, 16, {Model::kQwen4, 4, "last_read/reads", 0u, 0, 0}, {{"down_warps", 8}, {"down_rows", 4}, {"up_rows", 2}}},  // 168 registers, 8 warps, 0.9 blocks per SM
    {70, 16, {Model::kQwen4, 4, "tail/loop", 0u, 248320, 0}, {{"threads", 256}, {"per_cta", 4096}, {"regs64", 0}}},  // 63 registers, 8 warps, 3.5 blocks per SM
    // RTX 5070 Ti nemochonk M = 1
    {70, 16, {Model::kNemoChonk, 1, "step/stages", 0u, 0, 0}, {{"stage_input", 1}, {"stage_output", 1}, {"stage_middle", 1}, {"stage_down", 0}, {"stage_small", 1}, {"stage_streams", 1}}},
    {70, 16, {Model::kNemoChonk, 1, "step/triggers", 0u, 0, 0}, {{"early", 1}}},
    {70, 16, {Model::kNemoChonk, 1, "input_linear/joint", 0u, 0, 0}, {{"warps", 5}, {"rows", 4}, {"ctas", 140}, {"dense_cost", 80}, {"row_cost", 25}}},  // 135 registers, 6 warps, 1.9 blocks per SM
    {70, 16, {Model::kNemoChonk, 1, "up_and_down/joint", 0u, 0, 0}, {{"warps", 8}, {"rows", 4}, {"ctas", 70}, {"dense_cost", 80}, {"row_cost", 25}}},  // 147 registers, 9 warps, 1.0 blocks per SM; nothing with at most 64 registers was found
    {70, 16, {Model::kNemoChonk, 1, "output_and_up/joint", 0u, 0, 0}, {}},
    {70, 16, {Model::kNemoChonk, 1, "matrix/iqd", 21u, 262144, 3072}, {{"warps", 6}, {"split", 1}, {"rows", 4}, {"burst", 0}, {"loads_first", 1}, {"ctas", 420}, {"small", 0}}},  // 124 registers, 6 warps, 6.0 blocks per SM; at most 64 registers: warps 8, split 1, rows 2, burst 0, loads_first 1, ctas 420, small 0, +7 us per step (+1.8% of this launch)
    {70, 16, {Model::kNemoChonk, 1, "input_linear_dense/joint", 0u, 0, 0}, {{"warps", 5}, {"rows", 4}, {"ctas", 140}, {"dense_cost", 80}, {"row_cost", 25}}},  // 135 registers, 6 warps, 1.9 blocks per SM
    {70, 16, {Model::kNemoChonk, 1, "input_sparse/joint", 0u, 0, 0}, {{"warps", 5}, {"rows", 4}, {"ctas", 140}, {"dense_cost", 80}, {"row_cost", 25}}},  // 135 registers, 6 warps, 1.7 blocks per SM
    {70, 16, {Model::kNemoChonk, 1, "state/state", 0u, 0, 0}, {{"warps", 8}, {"rows_per_warp", 8}, {"lazy", 4}}},  // 107 registers, 9 warps, 0.3 blocks per SM; nothing with at most 64 registers was found
    {70, 16, {Model::kNemoChonk, 1, "matrix/dense", 8u, 3072, 768}, {{"warps", 8}, {"split", 2}, {"fat_rows", 2}, {"lane_rows", 4}, {"ahead", 2}}},  // 107 registers, 8 warps, 1.4 blocks per SM; at most 64 registers: warps 8, split 2, fat_rows 1, lane_rows 4, ahead 2, +10 us per step (+5.4% of this launch)
    {70, 16, {Model::kNemoChonk, 1, "matrix/dense", 8u, 3072, 12288}, {{"warps", 16}, {"split", 1}, {"fat_rows", 2}, {"lane_rows", 1}, {"ahead", 1}}},  // 71 registers, 16 warps, 1.4 blocks per SM
    {70, 16, {Model::kNemoChonk, 1, "matrix/dense", 8u, 12288, 3072}, {{"warps", 4}, {"split", 1}, {"fat_rows", 1}, {"lane_rows", 1}, {"ahead", 2}}},  // 63 registers, 4 warps, 43.9 blocks per SM
    {70, 16, {Model::kNemoChonk, 1, "matrix/iqd", 21u, 3072, 4096}, {{"warps", 6}, {"split", 1}, {"rows", 4}, {"burst", 0}, {"loads_first", 1}, {"ctas", 560}, {"small", 0}}},  // 124 registers, 6 warps, 1.8 blocks per SM; at most 64 registers: warps 12, split 1, rows 2, burst 0, loads_first 1, ctas 280, small 1, +12 us per step (+6.6% of this launch)
    {70, 16, {Model::kNemoChonk, 1, "sparse/search", 0u, 0, 0}, {{"scan_ctas", 35}, {"scan_warps", 16}, {"select_ctas", 5}}},  // 64 registers, 8 warps, 0.1 blocks per SM
    {70, 16, {Model::kNemoChonk, 1, "sparse/selected", 0u, 0, 0}, {{"rows", 64}, {"merge_columns", 64}}},  // 64 registers, 8 warps, 0.1 blocks per SM
    {70, 16, {Model::kNemoChonk, 1, "matrix/iqd", 18u, 3072, 4096}, {{"warps", 6}, {"split", 1}, {"rows", 4}, {"burst", 0}, {"loads_first", 1}, {"ctas", 280}, {"small", 0}}},  // 98 registers, 6 warps, 1.8 blocks per SM; at most 64 registers: warps 12, split 1, rows 2, burst 0, loads_first 1, ctas 280, small 1, +5 us per step (+6.3% of this launch)
    {70, 16, {Model::kNemoChonk, 1, "matrix/iqd", 21u, 3072, 1536}, {{"warps", 6}, {"split", 1}, {"rows", 4}, {"burst", 0}, {"loads_first", 1}, {"ctas", 140}, {"small", 0}}},  // 124 registers, 6 warps, 1.8 blocks per SM; at most 64 registers: warps 4, split 1, rows 2, burst 1, loads_first 1, ctas 140, small 0, +7 us per step (+9.1% of this launch)
    {70, 16, {Model::kNemoChonk, 1, "matrix/iqd", 18u, 3072, 1536}, {{"warps", 2}, {"split", 1}, {"rows", 2}, {"burst", 1}, {"loads_first", 0}, {"ctas", 1120}, {"small", 0}}},  // 60 registers, 2 warps, 11.0 blocks per SM
    {70, 16, {Model::kNemoChonk, 1, "matrix/iqd", 22u, 3072, 4096}, {{"warps", 8}, {"split", 1}, {"rows", 4}, {"burst", 0}, {"loads_first", 1}, {"ctas", 140}, {"small", 0}}},  // 97 registers, 8 warps, 1.4 blocks per SM
    {70, 16, {Model::kNemoChonk, 1, "matrix/iqd", 17u, 3072, 4096}, {{"warps", 8}, {"split", 1}, {"rows", 4}, {"burst", 0}, {"loads_first", 1}, {"ctas", 280}, {"small", 0}}},  // 85 registers, 8 warps, 1.4 blocks per SM
    {70, 16, {Model::kNemoChonk, 1, "tail/loop", 0u, 262144, 0}, {{"threads", 256}, {"per_cta", 2048}, {"regs64", 0}}},  // 63 registers, 8 warps, 1.8 blocks per SM
    {70, 16, {Model::kNemoChonk, 1, "matrix/iqd", 22u, 3072, 1536}, {{"warps", 8}, {"split", 1}, {"rows", 4}, {"burst", 0}, {"loads_first", 1}, {"ctas", 280}, {"small", 0}}},  // 97 registers, 8 warps, 1.4 blocks per SM
    // RTX 5070 Ti nemochonk M = 2
    {70, 16, {Model::kNemoChonk, 2, "step/stages", 0u, 0, 0}, {{"stage_input", 1}, {"stage_output", 1}, {"stage_middle", 1}, {"stage_down", 0}, {"stage_small", 1}, {"stage_streams", 1}}},
    {70, 16, {Model::kNemoChonk, 2, "step/triggers", 0u, 0, 0}, {{"early", 0}}},
    {70, 16, {Model::kNemoChonk, 2, "output_and_up/joint", 0u, 0, 0}, {{"dense_cost", 53}}},  // 168 registers, 9 warps, 1.0 blocks per SM
    {70, 16, {Model::kNemoChonk, 2, "up_and_down/joint", 0u, 0, 0}, {{"warps", 8}, {"rows", 4}, {"ctas", 70}, {"dense_cost", 80}, {"row_cost", 60}}},  // 168 registers, 9 warps, 1.0 blocks per SM
    {70, 16, {Model::kNemoChonk, 2, "input_linear/joint", 0u, 0, 0}, {{"warps", 8}, {"rows", 4}, {"ctas", 70}, {"dense_cost", 80}, {"row_cost", 60}}},  // 168 registers, 9 warps, 1.0 blocks per SM
    {70, 16, {Model::kNemoChonk, 2, "sparse/search", 0u, 0, 0}, {{"scan_ctas", 70}, {"scan_warps", 32}, {"select_ctas", 5}}},  // 64 registers, 8 warps, 0.1 blocks per SM
    {70, 16, {Model::kNemoChonk, 2, "sparse/selected", 0u, 0, 0}, {{"rows", 64}, {"merge_columns", 64}}},  // 64 registers, 8 warps, 0.1 blocks per SM
    {70, 16, {Model::kNemoChonk, 2, "input_linear_dense/joint", 0u, 0, 0}, {{"warps", 8}, {"rows", 4}, {"ctas", 70}, {"dense_cost", 80}, {"row_cost", 60}}},  // 168 registers, 9 warps, 0.9 blocks per SM
    {70, 16, {Model::kNemoChonk, 2, "matrix/iqm", 21u, 262144, 3072}, {{"warps", 16}, {"split", 1}, {"rows", 4}, {"burst", 0}, {"loads_first", 1}, {"ctas", 70}, {"small", 0}, {"cores", 0}}},  // 128 registers, 16 warps, 1.0 blocks per SM
    {70, 16, {Model::kNemoChonk, 2, "input_sparse/joint", 0u, 0, 0}, {{"warps", 8}, {"rows", 4}, {"ctas", 140}, {"dense_cost", 80}, {"row_cost", 60}}},  // 168 registers, 9 warps, 1.6 blocks per SM; nothing with at most 64 registers was found
    {70, 16, {Model::kNemoChonk, 2, "state/state", 0u, 0, 0}, {{"warps", 8}, {"rows_per_warp", 4}, {"lazy", 4}}},  // 104 registers, 9 warps, 0.7 blocks per SM
    {70, 16, {Model::kNemoChonk, 2, "matrix/iqm", 21u, 3072, 4096}, {{"warps", 6}, {"split", 1}, {"rows", 4}, {"burst", 0}, {"loads_first", 1}, {"ctas", 280}, {"small", 0}, {"cores", 0}}},  // 128 registers, 6 warps, 1.8 blocks per SM; at most 64 registers: warps 16, split 1, rows 1, burst 0, loads_first 1, ctas 140, small 1, cores 0, +92 us per step (+43.7% of this launch)
    {70, 16, {Model::kNemoChonk, 2, "matrix/dense_m", 8u, 12288, 3072}, {{"warps", 2}, {"split", 2}, {"fat_rows", 2}, {"lane_rows", 2}, {"ahead", 1}, {"small", 0}}},  // 80 registers, 2 warps, 43.9 blocks per SM; at most 64 registers: warps 2, split 2, fat_rows 1, lane_rows 2, ahead 1, small 0, +4 us per step (+2.2% of this launch)
    {70, 16, {Model::kNemoChonk, 2, "matrix/dense_m", 8u, 3072, 12288}, {{"warps", 1}, {"split", 1}, {"fat_rows", 4}, {"lane_rows", 1}, {"ahead", 1}, {"small", 0}}},  // 128 registers, 1 warps, 11.0 blocks per SM
    {70, 16, {Model::kNemoChonk, 2, "matrix/dense_m", 8u, 3072, 768}, {{"warps", 4}, {"split", 1}, {"fat_rows", 1}, {"lane_rows", 4}, {"ahead", 1}, {"small", 0}}},  // 56 registers, 4 warps, 2.7 blocks per SM
    {70, 16, {Model::kNemoChonk, 2, "matrix/iqm", 18u, 3072, 4096}, {{"warps", 6}, {"split", 1}, {"rows", 4}, {"burst", 0}, {"loads_first", 1}, {"ctas", 420}, {"small", 0}, {"cores", 0}}},  // 122 registers, 6 warps, 1.8 blocks per SM; at most 64 registers: warps 16, split 1, rows 1, burst 0, loads_first 1, ctas 140, small 1, cores 0, +42 us per step (+53.5% of this launch)
    {70, 16, {Model::kNemoChonk, 2, "matrix/iqm", 21u, 3072, 1536}, {{"warps", 6}, {"split", 1}, {"rows", 4}, {"burst", 0}, {"loads_first", 0}, {"ctas", 140}, {"small", 0}, {"cores", 0}}},  // 128 registers, 6 warps, 1.8 blocks per SM; at most 64 registers: warps 16, split 1, rows 1, burst 0, loads_first 1, ctas 140, small 1, cores 0, +14 us per step (+18.2% of this launch)
    {70, 16, {Model::kNemoChonk, 2, "matrix/iqm", 18u, 3072, 1536}, {{"warps", 4}, {"split", 1}, {"rows", 4}, {"burst", 0}, {"loads_first", 1}, {"ctas", 280}, {"small", 0}, {"cores", 0}}},  // 122 registers, 4 warps, 2.7 blocks per SM
    {70, 16, {Model::kNemoChonk, 2, "matrix/iqm", 22u, 3072, 4096}, {{"warps", 8}, {"split", 1}, {"rows", 4}, {"burst", 0}, {"loads_first", 1}, {"ctas", 140}, {"small", 0}, {"cores", 0}}},  // 128 registers, 8 warps, 1.4 blocks per SM
    {70, 16, {Model::kNemoChonk, 2, "matrix/iqm", 17u, 3072, 4096}, {{"warps", 8}, {"split", 1}, {"rows", 4}, {"burst", 0}, {"loads_first", 1}, {"ctas", 280}, {"small", 0}, {"cores", 0}}},  // 123 registers, 8 warps, 1.4 blocks per SM
    {70, 16, {Model::kNemoChonk, 2, "tail/loop", 0u, 262144, 0}, {{"threads", 256}, {"per_cta", 4096}, {"regs64", 0}}},  // 63 registers, 8 warps, 1.8 blocks per SM
    {70, 16, {Model::kNemoChonk, 2, "matrix/iqm", 22u, 3072, 1536}, {{"warps", 4}, {"split", 1}, {"rows", 4}, {"burst", 0}, {"loads_first", 1}, {"ctas", 280}, {"small", 0}, {"cores", 0}}},  // 128 registers, 4 warps, 2.7 blocks per SM
    // RTX 5070 Ti nemochonk M = 3
    {70, 16, {Model::kNemoChonk, 3, "step/stages", 0u, 0, 0}, {{"stage_input", 1}, {"stage_output", 0}, {"stage_middle", 0}, {"stage_down", 0}, {"stage_small", 1}, {"stage_streams", 1}}},
    {70, 16, {Model::kNemoChonk, 3, "step/triggers", 0u, 0, 0}, {{"early", 0}}},
    {70, 16, {Model::kNemoChonk, 3, "input_linear/joint", 0u, 0, 0}, {{"warps", 8}, {"rows", 4}, {"ctas", 70}, {"dense_cost", 80}, {"row_cost", 25}}},  // 160 registers, 9 warps, 1.0 blocks per SM
    {70, 16, {Model::kNemoChonk, 3, "experts_down/xl", 16u, 768, 4096}, {{"warps", 8}, {"rows", 4}, {"ctas", 140}}},  // 120 registers, 8 warps, 2.0 blocks per SM; at most 64 registers: warps 24, rows 2, ctas 70, +84 us per step (+16.8% of this launch)
    {70, 16, {Model::kNemoChonk, 3, "input_linear_dense/joint", 0u, 0, 0}, {{"warps", 8}, {"rows", 4}, {"ctas", 70}, {"dense_cost", 80}, {"row_cost", 25}}},  // 160 registers, 9 warps, 0.9 blocks per SM
    {70, 16, {Model::kNemoChonk, 3, "experts_up/xl", 17u, 4096, 768}, {{"warps", 8}, {"rows", 4}, {"ctas", 140}}},  // 117 registers, 8 warps, 2.0 blocks per SM; at most 64 registers: warps 16, rows 2, ctas 140, +30 us per step (+6.1% of this launch)
    {70, 16, {Model::kNemoChonk, 3, "sparse/search", 0u, 0, 0}, {{"scan_ctas", 70}, {"scan_warps", 32}, {"select_ctas", 5}}},  // 64 registers, 8 warps, 0.2 blocks per SM
    {70, 16, {Model::kNemoChonk, 3, "sparse/selected", 0u, 0, 0}, {{"rows", 64}, {"merge_columns", 64}}},  // 64 registers, 8 warps, 0.2 blocks per SM
    {70, 16, {Model::kNemoChonk, 3, "matrix/iqm", 21u, 262144, 3072}, {{"warps", 16}, {"split", 1}, {"rows", 4}, {"burst", 0}, {"loads_first", 1}, {"ctas", 70}, {"small", 0}, {"cores", 0}}},  // 128 registers, 16 warps, 1.0 blocks per SM
    {70, 16, {Model::kNemoChonk, 3, "input_sparse/joint", 0u, 0, 0}, {{"warps", 6}, {"rows", 4}, {"ctas", 70}, {"dense_cost", 80}, {"row_cost", 25}}},  // 160 registers, 7 warps, 0.9 blocks per SM; nothing with at most 64 registers was found
    {70, 16, {Model::kNemoChonk, 3, "state/state", 0u, 0, 0}, {{"warps", 8}, {"rows_per_warp", 4}, {"lazy", 2}}},  // 123 registers, 9 warps, 0.7 blocks per SM; nothing with at most 64 registers was found
    {70, 16, {Model::kNemoChonk, 3, "experts_up/xl", 22u, 4096, 768}, {{"warps", 20}, {"rows", 2}, {"ctas", 70}}},  // 75 registers, 20 warps, 1.0 blocks per SM; at most 64 registers: warps 24, rows 1, ctas 70, +116 us per step (+42.6% of this launch)
    {70, 16, {Model::kNemoChonk, 3, "experts_down/xl", 29u, 768, 4096}, {{"warps", 16}, {"rows", 4}, {"ctas", 70}}},  // 120 registers, 16 warps, 1.0 blocks per SM; at most 64 registers: warps 24, rows 2, ctas 70, +30 us per step (+13.3% of this launch)
    {70, 16, {Model::kNemoChonk, 3, "matrix/iqm", 21u, 3072, 4096}, {{"warps", 6}, {"split", 1}, {"rows", 4}, {"burst", 0}, {"loads_first", 1}, {"ctas", 560}, {"small", 0}, {"cores", 0}}},  // 128 registers, 6 warps, 1.8 blocks per SM; at most 64 registers: warps 8, split 4, rows 8, burst 0, loads_first 1, ctas 280, small 1, cores 1, +111 us per step (+52.0% of this launch)
    {70, 16, {Model::kNemoChonk, 3, "experts_down/xl", 17u, 768, 4096}, {{"warps", 12}, {"rows", 4}, {"ctas", 70}}},  // 118 registers, 12 warps, 1.0 blocks per SM; at most 64 registers: warps 24, rows 2, ctas 70, +29 us per step (+15.7% of this launch)
    {70, 16, {Model::kNemoChonk, 3, "matrix/dense_m", 8u, 12288, 3072}, {{"warps", 4}, {"split", 1}, {"fat_rows", 4}, {"lane_rows", 2}, {"ahead", 1}, {"small", 0}}},  // 165 registers, 4 warps, 5.5 blocks per SM
    {70, 16, {Model::kNemoChonk, 3, "matrix/dense_m", 8u, 3072, 12288}, {{"warps", 2}, {"split", 1}, {"fat_rows", 4}, {"lane_rows", 1}, {"ahead", 1}, {"small", 0}}},  // 165 registers, 2 warps, 5.5 blocks per SM
    {70, 16, {Model::kNemoChonk, 3, "matrix/iqm", 21u, 4096, 3072}, {{"warps", 8}, {"split", 1}, {"rows", 4}, {"burst", 0}, {"loads_first", 0}, {"ctas", 140}, {"small", 0}, {"cores", 0}}},  // 128 registers, 8 warps, 1.8 blocks per SM
    {70, 16, {Model::kNemoChonk, 3, "matrix/dense_m", 8u, 3072, 768}, {{"warps", 3}, {"split", 1}, {"fat_rows", 4}, {"lane_rows", 2}, {"ahead", 1}, {"small", 0}}},  // 165 registers, 3 warps, 1.8 blocks per SM; at most 64 registers: warps 4, split 1, fat_rows 1, lane_rows 2, ahead 1, small 0, +33 us per step (+19.4% of this launch)
    {70, 16, {Model::kNemoChonk, 3, "matrix/iqm", 21u, 3072, 1536}, {{"warps", 6}, {"split", 2}, {"rows", 8}, {"burst", 0}, {"loads_first", 1}, {"ctas", 140}, {"small", 0}, {"cores", 1}}},  // 128 registers, 6 warps, 1.8 blocks per SM; at most 64 registers: warps 8, split 4, rows 8, burst 0, loads_first 0, ctas 280, small 1, cores 1, +64 us per step (+41.5% of this launch)
    {70, 16, {Model::kNemoChonk, 3, "experts_up/xl", 16u, 4096, 768}, {{"warps", 12}, {"rows", 4}, {"ctas", 70}}},  // 112 registers, 12 warps, 1.0 blocks per SM; at most 64 registers: warps 20, rows 2, ctas 70, +16 us per step (+10.8% of this launch)
    {70, 16, {Model::kNemoChonk, 3, "matrix/iqm", 18u, 4096, 3072}, {{"warps", 8}, {"split", 2}, {"rows", 8}, {"burst", 0}, {"loads_first", 1}, {"ctas", 70}, {"small", 0}, {"cores", 1}}},  // 128 registers, 8 warps, 1.8 blocks per SM; at most 64 registers: warps 8, split 8, rows 8, burst 0, loads_first 0, ctas 280, small 1, cores 1, +57 us per step (+39.9% of this launch)
    {70, 16, {Model::kNemoChonk, 3, "matrix/dense_m", 8u, 3072, 4096}, {{"warps", 8}, {"split", 1}, {"fat_rows", 4}, {"lane_rows", 2}, {"ahead", 1}, {"small", 0}}},  // 165 registers, 8 warps, 0.7 blocks per SM
    {70, 16, {Model::kNemoChonk, 3, "experts_down/xl", 19u, 768, 4096}, {{"warps", 16}, {"rows", 4}, {"ctas", 70}}},  // 112 registers, 16 warps, 1.0 blocks per SM; at most 64 registers: warps 32, rows 2, ctas 70, +23 us per step (+18.4% of this launch)
    {70, 16, {Model::kNemoChonk, 3, "experts_up/xl", 29u, 4096, 768}, {{"warps", 8}, {"rows", 4}, {"ctas", 140}}},  // 120 registers, 8 warps, 2.0 blocks per SM; at most 64 registers: warps 24, rows 2, ctas 70, +12 us per step (+11.4% of this launch)
    {70, 16, {Model::kNemoChonk, 3, "matrix/iqm", 18u, 3072, 4096}, {{"warps", 6}, {"split", 1}, {"rows", 4}, {"burst", 0}, {"loads_first", 1}, {"ctas", 280}, {"small", 0}, {"cores", 0}}},  // 128 registers, 6 warps, 1.8 blocks per SM; at most 64 registers: warps 8, split 4, rows 8, burst 0, loads_first 1, ctas 280, small 1, cores 1, +36 us per step (+37.0% of this launch)
    {70, 16, {Model::kNemoChonk, 3, "experts_up/xl", 18u, 4096, 768}, {{"warps", 8}, {"rows", 2}, {"ctas", 280}}},  // 64 registers, 8 warps, 4.0 blocks per SM
    {70, 16, {Model::kNemoChonk, 3, "matrix/iqm", 18u, 3072, 1536}, {{"warps", 4}, {"split", 2}, {"rows", 8}, {"burst", 0}, {"loads_first", 1}, {"ctas", 140}, {"small", 0}, {"cores", 1}}},  // 128 registers, 4 warps, 2.7 blocks per SM
    {70, 16, {Model::kNemoChonk, 3, "matrix/iqm", 16u, 4096, 3072}, {{"warps", 4}, {"split", 1}, {"rows", 4}, {"burst", 0}, {"loads_first", 1}, {"ctas", 280}, {"small", 0}, {"cores", 0}}},  // 128 registers, 4 warps, 3.7 blocks per SM
    {70, 16, {Model::kNemoChonk, 3, "matrix/iqm", 22u, 3072, 1536}, {{"warps", 4}, {"split", 2}, {"rows", 8}, {"burst", 0}, {"loads_first", 0}, {"ctas", 140}, {"small", 0}, {"cores", 1}}},  // 128 registers, 4 warps, 2.7 blocks per SM
    {70, 16, {Model::kNemoChonk, 3, "matrix/iqm", 22u, 3072, 4096}, {{"warps", 8}, {"split", 1}, {"rows", 4}, {"burst", 0}, {"loads_first", 1}, {"ctas", 140}, {"small", 0}, {"cores", 0}}},  // 128 registers, 8 warps, 1.4 blocks per SM
    {70, 16, {Model::kNemoChonk, 3, "matrix/iqm", 17u, 3072, 4096}, {{"warps", 8}, {"split", 1}, {"rows", 4}, {"burst", 0}, {"loads_first", 1}, {"ctas", 280}, {"small", 0}, {"cores", 0}}},  // 128 registers, 8 warps, 1.4 blocks per SM
    {70, 16, {Model::kNemoChonk, 3, "tail/loop", 0u, 262144, 0}, {{"threads", 256}, {"per_cta", 4096}, {"regs64", 0}}},  // 63 registers, 8 warps, 2.7 blocks per SM
    // RTX 5070 qwen4 M = 1
    {48, 12, {Model::kQwen4, 1, "reads/reads", 0u, 0, 0}, {}},  // default: 96 registers, 8 warps, 1.5 blocks per SM; nothing with at most 64 registers was found
    {48, 12, {Model::kQwen4, 1, "matrix/choice", 14u, 248320, 2048}, {}},
    {48, 12, {Model::kQwen4, 1, "matrix/dense", 14u, 248320, 2048}, {}},
    {48, 12, {Model::kQwen4, 1, "experts_down/xl", 6u, 2048, 512}, {}},  // default: 128 registers, 8 warps, 2.0 blocks per SM; at most 64 registers: warps 10, rows 1, ctas 144, +72 us per step (+21.2% of this launch)
    {48, 12, {Model::kQwen4, 1, "matrix/choice", 13u, 12288, 2048}, {}},
    {48, 12, {Model::kQwen4, 1, "matrix/q5k", 13u, 12288, 2048}, {}},
    {48, 12, {Model::kQwen4, 1, "experts_up/xl", 6u, 1024, 2048}, {{"warps", 6}, {"rows", 4}, {"ctas", 96}}},  // 128 registers, 6 warps, 2.0 blocks per SM; at most 64 registers: warps 16, rows 1, ctas 96, +67 us per step (+26.1% of this launch)
    {48, 12, {Model::kQwen4, 1, "state/state", 0u, 0, 0}, {}},  // default: 128 registers, 9 warps, 0.7 blocks per SM; nothing with at most 64 registers was found
    {48, 12, {Model::kQwen4, 1, "matrix/choice", 13u, 2048, 4096}, {}},
    {48, 12, {Model::kQwen4, 1, "matrix/q5k", 13u, 2048, 4096}, {}},
    {48, 12, {Model::kQwen4, 1, "matrix/choice", 23u, 12288, 2048}, {}},
    {48, 12, {Model::kQwen4, 1, "matrix/iqd", 23u, 12288, 2048}, {}},
    {48, 12, {Model::kQwen4, 1, "sparse/search", 0u, 0, 0}, {}},
    {48, 12, {Model::kQwen4, 1, "sparse/selected", 0u, 0, 0}, {}},
    {48, 12, {Model::kQwen4, 1, "matrix/choice", 12u, 12288, 2048}, {}},
    {48, 12, {Model::kQwen4, 1, "matrix/q5k", 12u, 12288, 2048}, {}},
    {48, 12, {Model::kQwen4, 1, "matrix/dense", 30u, 1664, 2048}, {}},
    {48, 12, {Model::kQwen4, 1, "experts_up/xl", 4u, 1024, 2048}, {}},  // default: 73 registers, 12 warps, 2.0 blocks per SM; at most 64 registers: warps 16, rows 1, ctas 96, +31 us per step (+28.6% of this launch)
    {48, 12, {Model::kQwen4, 1, "matrix/choice", 14u, 2048, 4096}, {}},
    {48, 12, {Model::kQwen4, 1, "matrix/dense", 14u, 2048, 4096}, {}},  // default: 165 registers, 4 warps, 5.3 blocks per SM; nothing with at most 64 registers was found
    {48, 12, {Model::kQwen4, 1, "matrix/choice", 23u, 8192, 2048}, {}},
    {48, 12, {Model::kQwen4, 1, "matrix/iqd", 23u, 8192, 2048}, {}},
    {48, 12, {Model::kQwen4, 1, "matrix/choice", 12u, 2048, 4096}, {}},
    {48, 12, {Model::kQwen4, 1, "matrix/q5k", 12u, 2048, 4096}, {{"warps", 8}, {"split", 1}, {"rows", 2}, {"batch", 1}, {"groups", 1}, {"small", 0}}},  // 64 registers, 8 warps, 2.7 blocks per SM
    {48, 12, {Model::kQwen4, 1, "experts_up/xl", 2u, 1024, 2048}, {}},
    {48, 12, {Model::kQwen4, 1, "ngram/dense", 30u, 10240, 2048}, {}},
    {48, 12, {Model::kQwen4, 1, "matrix/choice", 13u, 8192, 2048}, {}},
    {48, 12, {Model::kQwen4, 1, "matrix/q5k", 13u, 8192, 2048}, {}},
    {48, 12, {Model::kQwen4, 1, "experts_up/xl", 3u, 1024, 2048}, {}},
    {48, 12, {Model::kQwen4, 1, "experts_down/xl", 5u, 2048, 512}, {}},
    {48, 12, {Model::kQwen4, 1, "experts_up/xl", 5u, 1024, 2048}, {}},
    {48, 12, {Model::kQwen4, 1, "experts_down/xl", 4u, 2048, 512}, {}},  // default: 72 registers, 12 warps, 2.0 blocks per SM; at most 64 registers: warps 16, rows 1, ctas 96, +8 us per step (+20.3% of this launch)
    {48, 12, {Model::kQwen4, 1, "matrix/choice", 23u, 2048, 4096}, {}},
    {48, 12, {Model::kQwen4, 1, "matrix/iqd", 23u, 2048, 4096}, {{"warps", 6}, {"split", 2}, {"rows", 4}, {"burst", 0}, {"loads_first", 1}, {"ctas", 192}, {"small", 0}}},  // 92 registers, 6 warps, 3.6 blocks per SM; at most 64 registers: warps 6, split 2, rows 2, burst 0, loads_first 1, ctas 192, small 0, +1 us per step (+2.4% of this launch)
    {48, 12, {Model::kQwen4, 1, "last_read/reads", 0u, 0, 0}, {}},  // default: 123 registers, 8 warps, 1.3 blocks per SM; nothing with at most 64 registers was found
    {48, 12, {Model::kQwen4, 1, "matrix/choice", 12u, 8192, 2048}, {}},
    {48, 12, {Model::kQwen4, 1, "matrix/q5k", 12u, 8192, 2048}, {{"warps", 4}, {"split", 1}, {"rows", 2}, {"batch", 1}, {"groups", 1}, {"small", 0}}},  // 64 registers, 4 warps, 21.3 blocks per SM
    {48, 12, {Model::kQwen4, 1, "experts_up/xl", 1u, 1024, 2048}, {}},
    {48, 12, {Model::kQwen4, 1, "experts_down/xl", 3u, 2048, 512}, {}},
    {48, 12, {Model::kQwen4, 1, "experts_down/xl", 2u, 2048, 512}, {}},
    {48, 12, {Model::kQwen4, 1, "tail/loop", 0u, 248320, 0}, {}},
    // RTX 5070 qwen4 M = 4
    {48, 12, {Model::kQwen4, 4, "reads/reads", 0u, 0, 0}, {{"down_warps", 12}, {"down_rows", 4}, {"up_rows", 2}}},  // 167 registers, 12 warps, 1.0 blocks per SM; nothing with at most 64 registers was found
    {48, 12, {Model::kQwen4, 4, "experts_down/xl", 6u, 2048, 512}, {}},  // default: 128 registers, 8 warps, 2.0 blocks per SM; at most 64 registers: warps 16, rows 1, ctas 96, +406 us per step (+46.9% of this launch)
    {48, 12, {Model::kQwen4, 4, "experts_up/xl", 6u, 1024, 2048}, {}},  // default: 128 registers, 8 warps, 2.0 blocks per SM; at most 64 registers: warps 16, rows 1, ctas 96, +390 us per step (+50.2% of this launch)
    {48, 12, {Model::kQwen4, 4, "matrix/choice", 14u, 248320, 2048}, {}},
    {48, 12, {Model::kQwen4, 4, "matrix/dense", 14u, 248320, 2048}, {}},  // default: 128 registers, 2 warps, 646.7 blocks per SM; nothing with at most 64 registers was found
    {48, 12, {Model::kQwen4, 4, "matrix/choice", 13u, 12288, 2048}, {}},
    {48, 12, {Model::kQwen4, 4, "matrix/mma16", 13u, 12288, 2048}, {{"warps", 8}, {"split", 8}, {"groups", 1}, {"burst", 1}, {"loads_first", 0}, {"small", 1}}},  // 62 registers, 8 warps, 16.0 blocks per SM
    {48, 12, {Model::kQwen4, 4, "sparse/search", 0u, 0, 0}, {{"scan_ctas", 24}, {"scan_warps", 32}, {"select_ctas", 2}}},  // 64 registers, 8 warps, 0.2 blocks per SM
    {48, 12, {Model::kQwen4, 4, "sparse/selected", 0u, 0, 0}, {}},
    {48, 12, {Model::kQwen4, 4, "state/state", 0u, 0, 0}, {}},  // default: 167 registers, 9 warps, 0.7 blocks per SM; nothing with at most 64 registers was found
    {48, 12, {Model::kQwen4, 4, "matrix/choice", 13u, 2048, 4096}, {}},
    {48, 12, {Model::kQwen4, 4, "matrix/mma16", 13u, 2048, 4096}, {}},  // default: 125 registers, 8 warps, 2.7 blocks per SM; at most 64 registers: warps 4, split 1, groups 1, burst 0, loads_first 0, small 1, +129 us per step (+44.8% of this launch)
    {48, 12, {Model::kQwen4, 4, "experts_up/xl", 4u, 1024, 2048}, {}},  // default: 126 registers, 16 warps, 1.0 blocks per SM; at most 64 registers: warps 16, rows 1, ctas 96, +196 us per step (+68.3% of this launch)
    {48, 12, {Model::kQwen4, 4, "matrix/choice", 23u, 12288, 2048}, {}},
    {48, 12, {Model::kQwen4, 4, "matrix/dense", 23u, 12288, 2048}, {{"warps", 16}, {"split", 1}, {"fat_rows", 4}, {"lane_rows", 2}, {"ahead", 1}}},  // 128 registers, 16 warps, 2.0 blocks per SM; nothing with at most 64 registers was found
    {48, 12, {Model::kQwen4, 4, "matrix/choice", 12u, 12288, 2048}, {}},
    {48, 12, {Model::kQwen4, 4, "matrix/mma16", 12u, 12288, 2048}, {{"warps", 8}, {"split", 8}, {"groups", 1}, {"burst", 1}, {"loads_first", 0}, {"small", 1}}},  // 54 registers, 8 warps, 16.0 blocks per SM
    {48, 12, {Model::kQwen4, 4, "experts_up/xl", 2u, 1024, 2048}, {}},  // default: 120 registers, 16 warps, 1.0 blocks per SM; at most 64 registers: warps 24, rows 2, ctas 48, +31 us per step (+22.1% of this launch)
    {48, 12, {Model::kQwen4, 4, "matrix/dense", 30u, 1664, 2048}, {}},  // default: 116 registers, 4 warps, 4.3 blocks per SM; nothing with at most 64 registers was found
    {48, 12, {Model::kQwen4, 4, "matrix/choice", 14u, 2048, 4096}, {}},
    {48, 12, {Model::kQwen4, 4, "matrix/dense", 14u, 2048, 4096}, {}},  // default: 168 registers, 4 warps, 2.7 blocks per SM; nothing with at most 64 registers was found
    {48, 12, {Model::kQwen4, 4, "matrix/choice", 23u, 8192, 2048}, {}},
    {48, 12, {Model::kQwen4, 4, "matrix/mma16", 23u, 8192, 2048}, {}},  // default: 99 registers, 4 warps, 2.7 blocks per SM; at most 64 registers: warps 8, split 8, groups 1, burst 1, loads_first 0, small 1, +2 us per step (+2.0% of this launch)
    {48, 12, {Model::kQwen4, 4, "experts_up/xl", 5u, 1024, 2048}, {}},  // default: 126 registers, 8 warps, 2.0 blocks per SM; at most 64 registers: warps 24, rows 2, ctas 48, +11 us per step (+9.1% of this launch)
    {48, 12, {Model::kQwen4, 4, "experts_up/xl", 3u, 1024, 2048}, {}},  // default: 118 registers, 16 warps, 1.0 blocks per SM; at most 64 registers: warps 32, rows 2, ctas 48, +20 us per step (+16.9% of this launch)
    {48, 12, {Model::kQwen4, 4, "experts_down/xl", 5u, 2048, 512}, {}},  // default: 127 registers, 8 warps, 2.0 blocks per SM; at most 64 registers: warps 24, rows 2, ctas 48, +20 us per step (+17.9% of this launch)
    {48, 12, {Model::kQwen4, 4, "matrix/choice", 12u, 2048, 4096}, {}},
    {48, 12, {Model::kQwen4, 4, "matrix/mma16", 12u, 2048, 4096}, {{"warps", 4}, {"split", 4}, {"groups", 1}, {"burst", 0}, {"loads_first", 1}, {"small", 0}}},  // 98 registers, 4 warps, 2.7 blocks per SM; at most 64 registers: warps 4, split 1, groups 1, burst 0, loads_first 0, small 1, +48 us per step (+48.5% of this launch)
    {48, 12, {Model::kQwen4, 4, "experts_down/xl", 4u, 2048, 512}, {}},  // default: 126 registers, 16 warps, 1.0 blocks per SM; at most 64 registers: warps 16, rows 1, ctas 96, +56 us per step (+57.0% of this launch)
    {48, 12, {Model::kQwen4, 4, "matrix/choice", 13u, 8192, 2048}, {}},
    {48, 12, {Model::kQwen4, 4, "matrix/mma16", 13u, 8192, 2048}, {{"warps", 8}, {"split", 8}, {"groups", 1}, {"burst", 1}, {"loads_first", 0}, {"small", 1}}},  // 62 registers, 8 warps, 10.7 blocks per SM
    {48, 12, {Model::kQwen4, 4, "ngram/dense", 30u, 10240, 2048}, {}},  // default: 66 registers, 4 warps, 106.7 blocks per SM; at most 64 registers: warps 4, split 4, fat_rows 1, lane_rows 1, ahead 1, +9 us per step (+13.7% of this launch)
    {48, 12, {Model::kQwen4, 4, "matrix/choice", 23u, 2048, 4096}, {}},
    {48, 12, {Model::kQwen4, 4, "matrix/dense", 23u, 2048, 4096}, {}},  // default: 128 registers, 4 warps, 2.7 blocks per SM; nothing with at most 64 registers was found
    {48, 12, {Model::kQwen4, 4, "experts_up/xl", 1u, 1024, 2048}, {}},
    {48, 12, {Model::kQwen4, 4, "experts_down/xl", 2u, 2048, 512}, {}},
    {48, 12, {Model::kQwen4, 4, "experts_down/xl", 3u, 2048, 512}, {}},
    {48, 12, {Model::kQwen4, 4, "last_read/reads", 0u, 0, 0}, {}},  // default: 168 registers, 8 warps, 1.3 blocks per SM; nothing with at most 64 registers was found
    {48, 12, {Model::kQwen4, 4, "matrix/choice", 12u, 8192, 2048}, {}},
    {48, 12, {Model::kQwen4, 4, "matrix/mma16", 12u, 8192, 2048}, {}},  // default: 104 registers, 2 warps, 5.3 blocks per SM; at most 64 registers: warps 8, split 8, groups 1, burst 1, loads_first 0, small 1, +1 us per step (+4.6% of this launch)
    {48, 12, {Model::kQwen4, 4, "tail/loop", 0u, 248320, 0}, {}},
    // RTX 5070 nemochonk M = 1
    {48, 12, {Model::kNemoChonk, 1, "step/stages", 0u, 0, 0}, {{"stage_input", 1}, {"stage_output", 0}, {"stage_middle", 0}, {"stage_down", 1}, {"stage_small", 1}, {"stage_streams", 1}}},
    {48, 12, {Model::kNemoChonk, 1, "step/triggers", 0u, 0, 0}, {}},
    {48, 12, {Model::kNemoChonk, 1, "input_linear/joint", 0u, 0, 0}, {}},  // default: 135 registers, 6 warps, 1.9 blocks per SM; nothing with at most 64 registers was found
    {48, 12, {Model::kNemoChonk, 1, "matrix/iqd", 21u, 262144, 3072}, {{"warps", 6}, {"split", 1}, {"rows", 4}, {"burst", 0}, {"loads_first", 1}, {"ctas", 288}, {"small", 0}}},  // 124 registers, 6 warps, 6.0 blocks per SM; at most 64 registers: warps 16, split 1, rows 2, burst 0, loads_first 0, ctas 96, small 1, +53 us per step (+11.7% of this launch)
    {48, 12, {Model::kNemoChonk, 1, "input_linear_dense/joint", 0u, 0, 0}, {}},  // default: 135 registers, 6 warps, 1.9 blocks per SM; nothing with at most 64 registers was found
    {48, 12, {Model::kNemoChonk, 1, "down/joint", 0u, 0, 0}, {}},  // default: 72 registers, 11 warps, 2.0 blocks per SM; nothing with at most 64 registers was found
    {48, 12, {Model::kNemoChonk, 1, "input_sparse/joint", 0u, 0, 0}, {}},  // default: 135 registers, 6 warps, 1.9 blocks per SM; nothing with at most 64 registers was found
    {48, 12, {Model::kNemoChonk, 1, "state/state", 0u, 0, 0}, {}},  // default: 107 registers, 9 warps, 0.5 blocks per SM; nothing with at most 64 registers was found
    {48, 12, {Model::kNemoChonk, 1, "experts_up/xl", 17u, 4096, 768}, {}},  // default: 117 registers, 8 warps, 2.0 blocks per SM; at most 64 registers: warps 8, rows 2, ctas 192, +10 us per step (+4.2% of this launch)
    {48, 12, {Model::kNemoChonk, 1, "experts_down/xl", 16u, 768, 4096}, {{"warps", 4}, {"rows", 4}, {"ctas", 192}}},  // 120 registers, 4 warps, 4.0 blocks per SM; at most 64 registers: warps 8, rows 2, ctas 192, +42 us per step (+18.3% of this launch)
    {48, 12, {Model::kNemoChonk, 1, "matrix/dense", 8u, 12288, 3072}, {{"warps", 12}, {"split", 1}, {"fat_rows", 1}, {"lane_rows", 4}, {"ahead", 2}}},  // 63 registers, 12 warps, 5.3 blocks per SM
    {48, 12, {Model::kNemoChonk, 1, "matrix/dense", 8u, 3072, 12288}, {}},  // default: 71 registers, 8 warps, 32.0 blocks per SM; at most 64 registers: warps 8, split 8, fat_rows 1, lane_rows 1, ahead 1, +6 us per step (+2.5% of this launch)
    {48, 12, {Model::kNemoChonk, 1, "matrix/iqd", 21u, 3072, 1536}, {{"warps", 6}, {"split", 1}, {"rows", 4}, {"burst", 0}, {"loads_first", 1}, {"ctas", 96}, {"small", 0}}},  // 124 registers, 6 warps, 2.0 blocks per SM; at most 64 registers: warps 8, split 1, rows 2, burst 1, loads_first 1, ctas 96, small 0, +12 us per step (+6.7% of this launch)
    {48, 12, {Model::kNemoChonk, 1, "matrix/dense", 8u, 3072, 4096}, {{"warps", 4}, {"split", 1}, {"fat_rows", 1}, {"lane_rows", 2}, {"ahead", 2}}},  // 63 registers, 4 warps, 8.0 blocks per SM
    {48, 12, {Model::kNemoChonk, 1, "matrix/iqd", 21u, 4096, 3072}, {}},  // default: 124 registers, 4 warps, 4.0 blocks per SM; at most 64 registers: warps 8, split 1, rows 1, burst 1, loads_first 1, ctas 192, small 0, +83 us per step (+53.5% of this launch)
    {48, 12, {Model::kNemoChonk, 1, "experts_up/xl", 22u, 4096, 768}, {}},  // default: 123 registers, 8 warps, 2.0 blocks per SM; at most 64 registers: warps 16, rows 1, ctas 96, +57 us per step (+41.5% of this launch)
    {48, 12, {Model::kNemoChonk, 1, "matrix/iqd", 18u, 4096, 3072}, {}},  // default: 98 registers, 4 warps, 4.0 blocks per SM; at most 64 registers: warps 12, split 1, rows 2, burst 0, loads_first 1, ctas 96, small 1, +4 us per step (+2.8% of this launch)
    {48, 12, {Model::kNemoChonk, 1, "sparse/search", 0u, 0, 0}, {}},
    {48, 12, {Model::kNemoChonk, 1, "sparse/selected", 0u, 0, 0}, {}},
    {48, 12, {Model::kNemoChonk, 1, "experts_down/xl", 29u, 768, 4096}, {}},  // default: 120 registers, 8 warps, 2.0 blocks per SM; at most 64 registers: warps 24, rows 2, ctas 48, +12 us per step (+13.2% of this launch)
    {48, 12, {Model::kNemoChonk, 1, "experts_down/xl", 17u, 768, 4096}, {}},  // default: 118 registers, 8 warps, 2.0 blocks per SM; at most 64 registers: warps 20, rows 2, ctas 48, +11 us per step (+11.7% of this launch)
    {48, 12, {Model::kNemoChonk, 1, "experts_up/xl", 16u, 4096, 768}, {}},  // default: 112 registers, 8 warps, 2.0 blocks per SM; at most 64 registers: warps 20, rows 2, ctas 48, +8 us per step (+12.4% of this launch)
    {48, 12, {Model::kNemoChonk, 1, "matrix/iqd", 18u, 3072, 1536}, {{"warps", 8}, {"split", 1}, {"rows", 4}, {"burst", 0}, {"loads_first", 0}, {"ctas", 96}, {"small", 0}}},  // 98 registers, 8 warps, 2.0 blocks per SM; at most 64 registers: warps 16, split 1, rows 2, burst 1, loads_first 0, ctas 96, small 0, +2 us per step (+4.1% of this launch)
    {48, 12, {Model::kNemoChonk, 1, "experts_down/xl", 19u, 768, 4096}, {}},  // default: 112 registers, 8 warps, 2.0 blocks per SM; at most 64 registers: warps 16, rows 2, ctas 96, +7 us per step (+15.0% of this launch)
    {48, 12, {Model::kNemoChonk, 1, "experts_up/xl", 29u, 4096, 768}, {}},  // default: 120 registers, 8 warps, 2.0 blocks per SM; at most 64 registers: warps 16, rows 2, ctas 96, +4 us per step (+8.5% of this launch)
    {48, 12, {Model::kNemoChonk, 1, "experts_up/xl", 18u, 4096, 768}, {}},
    {48, 12, {Model::kNemoChonk, 1, "matrix/iqd", 16u, 4096, 3072}, {}},  // default: 76 registers, 4 warps, 5.3 blocks per SM; at most 64 registers: warps 12, split 1, rows 2, burst 0, loads_first 1, ctas 192, small 1, +4 us per step (+23.6% of this launch)
    {48, 12, {Model::kNemoChonk, 1, "matrix/iqd", 22u, 3072, 1536}, {}},  // default: 97 registers, 8 warps, 2.0 blocks per SM; at most 64 registers: warps 16, split 1, rows 2, burst 1, loads_first 1, ctas 192, small 0, +1 us per step (+5.6% of this launch)
    {48, 12, {Model::kNemoChonk, 1, "tail/loop", 0u, 262144, 0}, {}},
    // RTX 5070 nemochonk M = 2
    {48, 12, {Model::kNemoChonk, 2, "step/stages", 0u, 0, 0}, {}},
    {48, 12, {Model::kNemoChonk, 2, "step/triggers", 0u, 0, 0}, {{"early", 0}}},
    {48, 12, {Model::kNemoChonk, 2, "input_linear/joint", 0u, 0, 0}, {}},  // default: 168 registers, 9 warps, 1.0 blocks per SM; nothing with at most 64 registers was found
    {48, 12, {Model::kNemoChonk, 2, "input_linear_dense/joint", 0u, 0, 0}, {}},  // default: 168 registers, 9 warps, 1.0 blocks per SM; nothing with at most 64 registers was found
    {48, 12, {Model::kNemoChonk, 2, "matrix/iqm", 21u, 262144, 3072}, {}},  // default: 128 registers, 16 warps, 1.0 blocks per SM; at most 64 registers: warps 16, split 1, rows 1, burst 0, loads_first 0, ctas 96, small 1, cores 0, +559 us per step (+112.5% of this launch)
    {48, 12, {Model::kNemoChonk, 2, "down/joint", 0u, 0, 0}, {}},  // default: 168 registers, 6 warps, 2.0 blocks per SM; nothing with at most 64 registers was found
    {48, 12, {Model::kNemoChonk, 2, "sparse/search", 0u, 0, 0}, {{"scan_ctas", 24}, {"scan_warps", 32}, {"select_ctas", 5}}},  // 64 registers, 8 warps, 0.2 blocks per SM
    {48, 12, {Model::kNemoChonk, 2, "sparse/selected", 0u, 0, 0}, {}},
    {48, 12, {Model::kNemoChonk, 2, "experts_up/xl", 17u, 4096, 768}, {}},  // default: 117 registers, 8 warps, 2.0 blocks per SM; at most 64 registers: warps 16, rows 2, ctas 96, +47 us per step (+11.8% of this launch)
    {48, 12, {Model::kNemoChonk, 2, "experts_down/xl", 16u, 768, 4096}, {}},  // default: 120 registers, 16 warps, 1.0 blocks per SM; at most 64 registers: warps 32, rows 2, ctas 48, +85 us per step (+23.1% of this launch)
    {48, 12, {Model::kNemoChonk, 2, "input_sparse/joint", 0u, 0, 0}, {{"warps", 8}, {"rows", 4}, {"ctas", 96}, {"dense_cost", 80}, {"row_cost", 25}}},  // 168 registers, 9 warps, 1.5 blocks per SM; nothing with at most 64 registers was found
    {48, 12, {Model::kNemoChonk, 2, "state/state", 0u, 0, 0}, {}},  // default: 128 registers, 9 warps, 0.5 blocks per SM; nothing with at most 64 registers was found
    {48, 12, {Model::kNemoChonk, 2, "experts_up/xl", 22u, 4096, 768}, {{"warps", 6}, {"rows", 4}, {"ctas", 96}}},  // 123 registers, 6 warps, 2.0 blocks per SM; at most 64 registers: warps 16, rows 1, ctas 96, +132 us per step (+55.1% of this launch)
    {48, 12, {Model::kNemoChonk, 2, "matrix/dense_m", 8u, 12288, 3072}, {}},
    {48, 12, {Model::kNemoChonk, 2, "matrix/dense_m", 8u, 3072, 12288}, {}},
    {48, 12, {Model::kNemoChonk, 2, "matrix/iqm", 21u, 3072, 1536}, {}},  // default: 128 registers, 8 warps, 2.0 blocks per SM; at most 64 registers: warps 16, split 1, rows 1, burst 0, loads_first 1, ctas 96, small 1, cores 0, +102 us per step (+55.1% of this launch)
    {48, 12, {Model::kNemoChonk, 2, "matrix/iqm", 21u, 4096, 3072}, {}},  // default: 128 registers, 4 warps, 4.0 blocks per SM; at most 64 registers: warps 16, split 1, rows 1, burst 0, loads_first 1, ctas 96, small 1, cores 0, +106 us per step (+58.2% of this launch)
    {48, 12, {Model::kNemoChonk, 2, "matrix/dense_m", 8u, 3072, 4096}, {}},  // default: 128 registers, 2 warps, 8.0 blocks per SM; at most 64 registers: warps 16, split 2, fat_rows 1, lane_rows 4, ahead 1, small 0, +22 us per step (+13.0% of this launch)
    {48, 12, {Model::kNemoChonk, 2, "experts_down/xl", 17u, 768, 4096}, {}},  // default: 118 registers, 8 warps, 2.0 blocks per SM; at most 64 registers: warps 16, rows 2, ctas 96, +25 us per step (+16.0% of this launch)
    {48, 12, {Model::kNemoChonk, 2, "experts_down/xl", 29u, 768, 4096}, {}},  // default: 120 registers, 8 warps, 2.0 blocks per SM; at most 64 registers: warps 16, rows 2, ctas 96, +27 us per step (+18.1% of this launch)
    {48, 12, {Model::kNemoChonk, 2, "matrix/iqm", 18u, 4096, 3072}, {}},  // default: 122 registers, 4 warps, 4.0 blocks per SM; at most 64 registers: warps 16, split 1, rows 1, burst 0, loads_first 1, ctas 96, small 1, cores 0, +94 us per step (+69.5% of this launch)
    {48, 12, {Model::kNemoChonk, 2, "experts_up/xl", 16u, 4096, 768}, {}},  // default: 112 registers, 8 warps, 2.0 blocks per SM; at most 64 registers: warps 12, rows 2, ctas 96, +18 us per step (+16.6% of this launch)
    {48, 12, {Model::kNemoChonk, 2, "experts_up/xl", 29u, 4096, 768}, {}},  // default: 120 registers, 8 warps, 2.0 blocks per SM; at most 64 registers: warps 16, rows 2, ctas 96, +12 us per step (+16.0% of this launch)
    {48, 12, {Model::kNemoChonk, 2, "experts_down/xl", 19u, 768, 4096}, {}},  // default: 112 registers, 8 warps, 2.0 blocks per SM; at most 64 registers: warps 12, rows 2, ctas 96, +22 us per step (+30.9% of this launch)
    {48, 12, {Model::kNemoChonk, 2, "matrix/iqm", 18u, 3072, 1536}, {}},  // default: 122 registers, 4 warps, 4.0 blocks per SM; at most 64 registers: warps 16, split 1, rows 1, burst 0, loads_first 1, ctas 96, small 1, cores 0, +21 us per step (+39.0% of this launch)
    {48, 12, {Model::kNemoChonk, 2, "experts_up/xl", 18u, 4096, 768}, {}},
    {48, 12, {Model::kNemoChonk, 2, "matrix/iqm", 16u, 4096, 3072}, {}},  // default: 118 registers, 4 warps, 4.0 blocks per SM; at most 64 registers: warps 16, split 1, rows 1, burst 0, loads_first 1, ctas 96, small 1, cores 0, +18 us per step (+88.6% of this launch)
    {48, 12, {Model::kNemoChonk, 2, "matrix/iqm", 22u, 3072, 1536}, {{"warps", 16}, {"split", 1}, {"rows", 1}, {"burst", 0}, {"loads_first", 1}, {"ctas", 96}, {"small", 1}, {"cores", 0}}},  // 60 registers, 16 warps, 2.0 blocks per SM
    {48, 12, {Model::kNemoChonk, 2, "tail/loop", 0u, 262144, 0}, {}},
    // RTX 5070 nemochonk M = 3
    {48, 12, {Model::kNemoChonk, 3, "step/stages", 0u, 0, 0}, {}},
    {48, 12, {Model::kNemoChonk, 3, "step/triggers", 0u, 0, 0}, {{"early", 0}}},
    {48, 12, {Model::kNemoChonk, 3, "input_linear/joint", 0u, 0, 0}, {}},  // default: 160 registers, 9 warps, 1.0 blocks per SM; nothing with at most 64 registers was found
    {48, 12, {Model::kNemoChonk, 3, "input_linear_dense/joint", 0u, 0, 0}, {}},  // default: 160 registers, 9 warps, 1.0 blocks per SM; nothing with at most 64 registers was found
    {48, 12, {Model::kNemoChonk, 3, "matrix/iqm", 21u, 262144, 3072}, {}},  // default: 128 registers, 16 warps, 1.0 blocks per SM; at most 64 registers: warps 8, split 2, rows 8, burst 0, loads_first 0, ctas 192, small 1, cores 1, +256 us per step (+42.7% of this launch)
    {48, 12, {Model::kNemoChonk, 3, "experts_up/xl", 17u, 4096, 768}, {{"warps", 6}, {"rows", 4}, {"ctas", 96}}},  // 117 registers, 6 warps, 2.0 blocks per SM; at most 64 registers: warps 12, rows 2, ctas 96, +84 us per step (+15.3% of this launch)
    {48, 12, {Model::kNemoChonk, 3, "experts_down/xl", 16u, 768, 4096}, {}},  // default: 120 registers, 16 warps, 1.0 blocks per SM; at most 64 registers: warps 24, rows 2, ctas 48, +128 us per step (+24.5% of this launch)
    {48, 12, {Model::kNemoChonk, 3, "sparse/search", 0u, 0, 0}, {}},
    {48, 12, {Model::kNemoChonk, 3, "sparse/selected", 0u, 0, 0}, {}},
    {48, 12, {Model::kNemoChonk, 3, "input_sparse/joint", 0u, 0, 0}, {{"warps", 8}, {"rows", 4}, {"ctas", 48}, {"dense_cost", 80}, {"row_cost", 60}}},  // 160 registers, 9 warps, 0.9 blocks per SM; nothing with at most 64 registers was found
    {48, 12, {Model::kNemoChonk, 3, "state/state", 0u, 0, 0}, {{"warps", 8}, {"rows_per_warp", 8}, {"lazy", 2}}},  // 155 registers, 9 warps, 0.5 blocks per SM; nothing with at most 64 registers was found
    {48, 12, {Model::kNemoChonk, 3, "experts_up/xl", 22u, 4096, 768}, {}},  // default: 123 registers, 8 warps, 2.0 blocks per SM; at most 64 registers: warps 16, rows 1, ctas 96, +214 us per step (+70.0% of this launch)
    {48, 12, {Model::kNemoChonk, 3, "matrix/iqm", 21u, 3072, 4096}, {}},  // default: 128 registers, 4 warps, 4.0 blocks per SM; at most 64 registers: warps 8, split 4, rows 8, burst 0, loads_first 1, ctas 192, small 1, cores 1, +66 us per step (+26.2% of this launch)
    {48, 12, {Model::kNemoChonk, 3, "matrix/dense_m", 8u, 3072, 12288}, {}},  // default: 165 registers, 2 warps, 16.0 blocks per SM; at most 64 registers: warps 8, split 2, fat_rows 1, lane_rows 2, ahead 1, small 0, +15 us per step (+6.4% of this launch)
    {48, 12, {Model::kNemoChonk, 3, "matrix/dense_m", 8u, 12288, 3072}, {}},  // default: 165 registers, 4 warps, 8.0 blocks per SM; at most 64 registers: warps 8, split 1, fat_rows 1, lane_rows 4, ahead 1, small 0, +20 us per step (+8.5% of this launch)
    {48, 12, {Model::kNemoChonk, 3, "matrix/iqm", 21u, 4096, 3072}, {{"warps", 6}, {"split", 1}, {"rows", 4}, {"burst", 0}, {"loads_first", 0}, {"ctas", 96}, {"small", 0}, {"cores", 0}}},  // 128 registers, 6 warps, 2.0 blocks per SM; at most 64 registers: warps 8, split 8, rows 8, burst 0, loads_first 0, ctas 192, small 1, cores 1, +72 us per step (+33.8% of this launch)
    {48, 12, {Model::kNemoChonk, 3, "experts_down/xl", 29u, 768, 4096}, {{"warps", 16}, {"rows", 4}, {"ctas", 48}}},  // 120 registers, 16 warps, 1.0 blocks per SM; at most 64 registers: warps 20, rows 2, ctas 48, +61 us per step (+30.6% of this launch)
    {48, 12, {Model::kNemoChonk, 3, "experts_down/xl", 17u, 768, 4096}, {}},  // default: 118 registers, 8 warps, 2.0 blocks per SM; at most 64 registers: warps 32, rows 2, ctas 48, +44 us per step (+22.3% of this launch)
    {48, 12, {Model::kNemoChonk, 3, "matrix/iqm", 21u, 3072, 1536}, {}},  // default: 128 registers, 4 warps, 4.0 blocks per SM; at most 64 registers: warps 8, split 4, rows 8, burst 0, loads_first 0, ctas 192, small 1, cores 1, +21 us per step (+10.9% of this launch)
    {48, 12, {Model::kNemoChonk, 3, "matrix/dense_m", 8u, 3072, 768}, {}},  // default: 84 registers, 4 warps, 4.0 blocks per SM; at most 64 registers: warps 2, split 1, fat_rows 1, lane_rows 2, ahead 1, small 0, +32 us per step (+17.7% of this launch)
    {48, 12, {Model::kNemoChonk, 3, "matrix/dense_m", 8u, 3072, 4096}, {}},  // default: 165 registers, 8 warps, 1.0 blocks per SM; at most 64 registers: warps 2, split 2, fat_rows 1, lane_rows 4, ahead 1, small 0, +34 us per step (+18.7% of this launch)
    {48, 12, {Model::kNemoChonk, 3, "matrix/iqm", 18u, 4096, 3072}, {}},  // default: 128 registers, 8 warps, 2.0 blocks per SM; at most 64 registers: warps 8, split 8, rows 8, burst 0, loads_first 0, ctas 192, small 1, cores 1, +73 us per step (+41.6% of this launch)
    {48, 12, {Model::kNemoChonk, 3, "experts_up/xl", 16u, 4096, 768}, {}},  // default: 112 registers, 8 warps, 2.0 blocks per SM; at most 64 registers: warps 24, rows 2, ctas 48, +27 us per step (+17.2% of this launch)
    {48, 12, {Model::kNemoChonk, 3, "matrix/iqm", 18u, 3072, 4096}, {}},  // default: 128 registers, 4 warps, 4.0 blocks per SM; at most 64 registers: warps 8, split 4, rows 8, burst 0, loads_first 1, ctas 192, small 1, cores 1, +21 us per step (+19.5% of this launch)
    {48, 12, {Model::kNemoChonk, 3, "experts_down/xl", 19u, 768, 4096}, {}},  // default: 112 registers, 8 warps, 2.0 blocks per SM; at most 64 registers: warps 24, rows 2, ctas 48, +26 us per step (+26.3% of this launch)
    {48, 12, {Model::kNemoChonk, 3, "experts_up/xl", 29u, 4096, 768}, {}},  // default: 120 registers, 8 warps, 2.0 blocks per SM; at most 64 registers: warps 20, rows 2, ctas 48, +27 us per step (+27.8% of this launch)
    {48, 12, {Model::kNemoChonk, 3, "experts_up/xl", 18u, 4096, 768}, {}},
    {48, 12, {Model::kNemoChonk, 3, "matrix/iqm", 18u, 3072, 1536}, {}},  // default: 128 registers, 4 warps, 4.0 blocks per SM; at most 64 registers: warps 8, split 4, rows 8, burst 0, loads_first 1, ctas 192, small 1, cores 1, +11 us per step (+22.0% of this launch)
    {48, 12, {Model::kNemoChonk, 3, "matrix/iqm", 16u, 4096, 3072}, {}},  // default: 128 registers, 4 warps, 4.0 blocks per SM; at most 64 registers: warps 8, split 8, rows 8, burst 0, loads_first 1, ctas 192, small 1, cores 1, +10 us per step (+41.7% of this launch)
    {48, 12, {Model::kNemoChonk, 3, "matrix/iqm", 22u, 3072, 1536}, {{"warps", 8}, {"split", 4}, {"rows", 8}, {"burst", 0}, {"loads_first", 0}, {"ctas", 192}, {"small", 1}, {"cores", 1}}},  // 62 registers, 8 warps, 4.0 blocks per SM
    {48, 12, {Model::kNemoChonk, 3, "matrix/iqm", 22u, 3072, 4096}, {}},  // default: 128 registers, 8 warps, 2.0 blocks per SM; at most 64 registers: warps 8, split 4, rows 8, burst 0, loads_first 1, ctas 192, small 1, cores 1, +5 us per step (+45.0% of this launch)
    {48, 12, {Model::kNemoChonk, 3, "matrix/iqm", 17u, 3072, 4096}, {}},  // default: 128 registers, 8 warps, 2.0 blocks per SM; at most 64 registers: warps 4, split 4, rows 8, burst 0, loads_first 1, ctas 192, small 1, cores 1, +3 us per step (+22.9% of this launch)
    {48, 12, {Model::kNemoChonk, 3, "tail/loop", 0u, 262144, 0}, {}},
    // RTX 5070 hy41 M = 1
    {48, 12, {Model::kHy41, 1, "step/stages", 0u, 0, 0}, {}},
    {48, 12, {Model::kHy41, 1, "matrix/dense", 30u, 3072, 3072}, {}},
    {48, 12, {Model::kHy41, 1, "matrix/dense", 8u, 16384, 3072}, {{"warps", 4}, {"split", 2}, {"fat_rows", 1}, {"lane_rows", 1}, {"ahead", 1}}},  // 48 registers, 4 warps, 170.7 blocks per SM
    {48, 12, {Model::kHy41, 1, "matrix/dense", 8u, 3072, 16384}, {}},  // default: 71 registers, 8 warps, 8.0 blocks per SM; at most 64 registers: warps 8, split 2, fat_rows 1, lane_rows 1, ahead 1, +113 us per step (+4.9% of this launch)
    {48, 12, {Model::kHy41, 1, "window/window", 0u, 0, 0}, {}},  // default: 118 registers, 16 warps, 0.7 blocks per SM; at most 64 registers: rows 32, key_units 8, value_units 4, pace 0, +282 us per step (+16.5% of this launch)
    {48, 12, {Model::kHy41, 1, "matrix/dense", 30u, 16384, 1024}, {}},
    {48, 12, {Model::kHy41, 1, "experts_up/xl", 16u, 3072, 1536}, {}},  // default: 116 registers, 8 warps, 2.0 blocks per SM; at most 64 registers: warps 20, rows 2, ctas 48, +275 us per step (+20.1% of this launch)
    {48, 12, {Model::kHy41, 1, "experts_down/xl", 18u, 1536, 1536}, {}},  // default: 127 registers, 16 warps, 1.0 blocks per SM; at most 64 registers: warps 16, rows 2, ctas 96, +190 us per step (+15.5% of this launch)
    {48, 12, {Model::kHy41, 1, "matrix/dense", 30u, 120832, 3072}, {}},
    {48, 12, {Model::kHy41, 1, "sparse/search", 0u, 0, 0}, {{"scan_ctas", 48}, {"scan_warps", 24}, {"select_ctas", 48}}},  // 114 registers, 16 warps, 1.3 blocks per SM; nothing with at most 64 registers was found
    {48, 12, {Model::kHy41, 1, "sparse/hysparse", 0u, 0, 0}, {}},  // default: 114 registers, 16 warps, 1.3 blocks per SM; nothing with at most 64 registers was found
    {48, 12, {Model::kHy41, 1, "matrix/dense", 30u, 1536, 3072}, {}},
    {48, 12, {Model::kHy41, 1, "matrix/dense", 0u, 512, 3072}, {}},
    {48, 12, {Model::kHy41, 1, "matrix/dense", 30u, 1024, 3072}, {}},
    {48, 12, {Model::kHy41, 1, "matrix/dense", 8u, 3072, 8192}, {{"warps", 16}, {"split", 4}, {"fat_rows", 4}, {"lane_rows", 1}, {"ahead", 1}}},  // 96 registers, 16 warps, 4.0 blocks per SM; at most 64 registers: warps 4, split 4, fat_rows 1, lane_rows 1, ahead 1, +64 us per step (+13.2% of this launch)
    {48, 12, {Model::kHy41, 1, "matrix/dense", 8u, 8192, 3072}, {{"warps", 4}, {"split", 2}, {"fat_rows", 1}, {"lane_rows", 1}, {"ahead", 1}}},  // 48 registers, 4 warps, 85.3 blocks per SM
    {48, 12, {Model::kHy41, 1, "streams/streams", 0u, 0, 0}, {{"slices", 2}}},  // 72 registers, 8 warps, 0.2 blocks per SM; nothing with at most 64 registers was found
    {48, 12, {Model::kHy41, 1, "matrix/dense", 30u, 576, 3072}, {}},
    {48, 12, {Model::kHy41, 1, "matrix/dense", 30u, 8192, 1024}, {}},
    {48, 12, {Model::kHy41, 1, "matrix/dense", 30u, 15360, 1536}, {}},
    {48, 12, {Model::kHy41, 1, "matrix/dense", 30u, 27648, 3072}, {}},
    {48, 12, {Model::kHy41, 1, "matrix/dense", 30u, 3072, 13824}, {}},
    {48, 12, {Model::kHy41, 1, "matrix/dense", 30u, 2048, 1024}, {}},
    {48, 12, {Model::kHy41, 1, "matrix/dense", 30u, 128, 3072}, {}},
    {48, 12, {Model::kHy41, 1, "matrix/dense", 0u, 16, 3072}, {}},
    {48, 12, {Model::kHy41, 1, "tail/loop", 0u, 120832, 0}, {}},
    // RTX 5070 hy41 M = 2
    {48, 12, {Model::kHy41, 2, "step/stages", 0u, 0, 0}, {}},
    {48, 12, {Model::kHy41, 2, "matrix/dense_m", 30u, 3072, 3072}, {{"warps", 2}, {"split", 2}, {"fat_rows", 2}, {"lane_rows", 1}, {"ahead", 2}, {"small", 0}}},  // 48 registers, 2 warps, 32.0 blocks per SM
    {48, 12, {Model::kHy41, 2, "matrix/dense_m", 8u, 3072, 16384}, {{"warps", 3}, {"split", 1}, {"fat_rows", 4}, {"lane_rows", 1}, {"ahead", 1}, {"small", 0}}},  // 128 registers, 3 warps, 5.3 blocks per SM; at most 64 registers: warps 16, split 1, fat_rows 1, lane_rows 4, ahead 1, small 0, +1343 us per step (+52.9% of this launch)
    {48, 12, {Model::kHy41, 2, "matrix/dense_m", 8u, 16384, 3072}, {{"warps", 8}, {"split", 1}, {"fat_rows", 1}, {"lane_rows", 4}, {"ahead", 1}, {"small", 0}}},  // 56 registers, 8 warps, 10.7 blocks per SM
    {48, 12, {Model::kHy41, 2, "experts_up/xl", 16u, 3072, 1536}, {}},  // default: 116 registers, 16 warps, 1.0 blocks per SM; at most 64 registers: warps 32, rows 2, ctas 48, +702 us per step (+28.4% of this launch)
    {48, 12, {Model::kHy41, 2, "experts_down/xl", 18u, 1536, 1536}, {}},  // default: 127 registers, 16 warps, 1.0 blocks per SM; at most 64 registers: warps 32, rows 2, ctas 48, +418 us per step (+19.3% of this launch)
    {48, 12, {Model::kHy41, 2, "window/window", 0u, 0, 0}, {}},  // default: 118 registers, 16 warps, 1.3 blocks per SM; at most 64 registers: rows 32, key_units 8, value_units 2, pace 0, +130 us per step (+6.4% of this launch)
    {48, 12, {Model::kHy41, 2, "matrix/dense_m", 30u, 16384, 1024}, {{"warps", 16}, {"split", 1}, {"fat_rows", 2}, {"lane_rows", 1}, {"ahead", 2}, {"small", 0}}},  // 48 registers, 16 warps, 10.7 blocks per SM
    {48, 12, {Model::kHy41, 2, "matrix/dense_m", 30u, 120832, 3072}, {{"warps", 8}, {"split", 1}, {"fat_rows", 2}, {"lane_rows", 1}, {"ahead", 2}, {"small", 0}}},  // 48 registers, 8 warps, 157.3 blocks per SM
    {48, 12, {Model::kHy41, 2, "sparse/search", 0u, 0, 0}, {}},  // default: 114 registers, 16 warps, 2.7 blocks per SM; nothing with at most 64 registers was found
    {48, 12, {Model::kHy41, 2, "sparse/hysparse", 0u, 0, 0}, {{"rows", 64}, {"key_units", 4}, {"value_units", 4}, {"pace", 150}}},  // 114 registers, 16 warps, 2.7 blocks per SM; nothing with at most 64 registers was found
    {48, 12, {Model::kHy41, 2, "matrix/dense_m", 30u, 1536, 3072}, {{"warps", 12}, {"split", 1}, {"fat_rows", 4}, {"lane_rows", 1}, {"ahead", 1}, {"small", 0}}},  // 56 registers, 12 warps, 0.7 blocks per SM
    {48, 12, {Model::kHy41, 2, "matrix/dense_m", 0u, 512, 3072}, {}},
    {48, 12, {Model::kHy41, 2, "matrix/dense_m", 30u, 1024, 3072}, {{"warps", 4}, {"split", 4}, {"fat_rows", 4}, {"lane_rows", 1}, {"ahead", 1}, {"small", 0}}},  // 56 registers, 4 warps, 5.3 blocks per SM
    {48, 12, {Model::kHy41, 2, "matrix/dense_m", 8u, 3072, 8192}, {}},  // default: 128 registers, 1 warps, 8.0 blocks per SM; at most 64 registers: warps 4, split 1, fat_rows 1, lane_rows 4, ahead 1, small 0, +34 us per step (+6.5% of this launch)
    {48, 12, {Model::kHy41, 2, "matrix/dense_m", 8u, 8192, 3072}, {}},  // default: 128 registers, 1 warps, 21.3 blocks per SM; at most 64 registers: warps 16, split 1, fat_rows 1, lane_rows 4, ahead 1, small 0, +100 us per step (+19.1% of this launch)
    {48, 12, {Model::kHy41, 2, "streams/streams", 0u, 0, 0}, {}},  // default: 72 registers, 4 warps, 1.0 blocks per SM; nothing with at most 64 registers was found
    {48, 12, {Model::kHy41, 2, "matrix/dense_m", 30u, 576, 3072}, {}},
    {48, 12, {Model::kHy41, 2, "matrix/dense_m", 30u, 8192, 1024}, {{"warps", 16}, {"split", 1}, {"fat_rows", 2}, {"lane_rows", 1}, {"ahead", 2}, {"small", 0}}},  // 48 registers, 16 warps, 5.3 blocks per SM
    {48, 12, {Model::kHy41, 2, "matrix/dense_m", 30u, 15360, 1536}, {{"warps", 16}, {"split", 1}, {"fat_rows", 2}, {"lane_rows", 1}, {"ahead", 2}, {"small", 0}}},  // 48 registers, 16 warps, 10.0 blocks per SM
    {48, 12, {Model::kHy41, 2, "matrix/dense_m", 30u, 27648, 3072}, {{"warps", 8}, {"split", 1}, {"fat_rows", 2}, {"lane_rows", 1}, {"ahead", 2}, {"small", 0}}},  // 48 registers, 8 warps, 36.0 blocks per SM
    {48, 12, {Model::kHy41, 2, "matrix/dense_m", 30u, 3072, 13824}, {{"warps", 16}, {"split", 1}, {"fat_rows", 2}, {"lane_rows", 1}, {"ahead", 2}, {"small", 0}}},  // 48 registers, 16 warps, 2.0 blocks per SM
    {48, 12, {Model::kHy41, 2, "matrix/dense_m", 30u, 2048, 1024}, {}},
    {48, 12, {Model::kHy41, 2, "matrix/dense_m", 30u, 128, 3072}, {}},
    {48, 12, {Model::kHy41, 2, "matrix/dense_m", 0u, 16, 3072}, {}},
    {48, 12, {Model::kHy41, 2, "tail/loop", 0u, 120832, 0}, {}},
    // RTX 5070 hy41 M = 3
    {48, 12, {Model::kHy41, 3, "step/stages", 0u, 0, 0}, {}},
    {48, 12, {Model::kHy41, 3, "experts_up/xl", 16u, 3072, 1536}, {}},  // default: 116 registers, 16 warps, 1.0 blocks per SM; at most 64 registers: warps 32, rows 2, ctas 48, +1098 us per step (+30.4% of this launch)
    {48, 12, {Model::kHy41, 3, "experts_down/xl", 18u, 1536, 1536}, {}},  // default: 127 registers, 16 warps, 1.0 blocks per SM; at most 64 registers: warps 24, rows 2, ctas 48, +634 us per step (+21.0% of this launch)
    {48, 12, {Model::kHy41, 3, "matrix/dense_m", 30u, 3072, 3072}, {{"warps", 4}, {"split", 2}, {"fat_rows", 2}, {"lane_rows", 1}, {"ahead", 1}, {"small", 0}}},  // 52 registers, 4 warps, 16.0 blocks per SM
    {48, 12, {Model::kHy41, 3, "matrix/dense_m", 8u, 3072, 16384}, {{"warps", 4}, {"split", 2}, {"fat_rows", 4}, {"lane_rows", 2}, {"ahead", 1}, {"small", 0}}},  // 165 registers, 4 warps, 4.0 blocks per SM; at most 64 registers: warps 8, split 1, fat_rows 1, lane_rows 4, ahead 1, small 0, +2536 us per step (+101.8% of this launch)
    {48, 12, {Model::kHy41, 3, "matrix/dense_m", 8u, 16384, 3072}, {}},  // default: 165 registers, 4 warps, 10.7 blocks per SM; at most 64 registers: warps 8, split 1, fat_rows 1, lane_rows 4, ahead 1, small 0, +313 us per step (+12.8% of this launch)
    {48, 12, {Model::kHy41, 3, "window/window", 0u, 0, 0}, {{"rows", 64}, {"key_units", 4}, {"value_units", 2}, {"pace", 0}}},  // 118 registers, 16 warps, 2.0 blocks per SM; at most 64 registers: rows 32, key_units 4, value_units 4, pace 0, +122 us per step (+5.7% of this launch)
    {48, 12, {Model::kHy41, 3, "matrix/dense_m", 30u, 16384, 1024}, {{"warps", 16}, {"split", 1}, {"fat_rows", 2}, {"lane_rows", 1}, {"ahead", 1}, {"small", 0}}},  // 52 registers, 16 warps, 10.7 blocks per SM
    {48, 12, {Model::kHy41, 3, "matrix/dense_m", 30u, 120832, 3072}, {{"warps", 16}, {"split", 1}, {"fat_rows", 2}, {"lane_rows", 1}, {"ahead", 1}, {"small", 0}}},  // 52 registers, 16 warps, 78.7 blocks per SM
    {48, 12, {Model::kHy41, 3, "sparse/search", 0u, 0, 0}, {}},
    {48, 12, {Model::kHy41, 3, "sparse/hysparse", 0u, 0, 0}, {}},
    {48, 12, {Model::kHy41, 3, "matrix/dense_m", 30u, 1536, 3072}, {{"warps", 16}, {"split", 2}, {"fat_rows", 2}, {"lane_rows", 1}, {"ahead", 1}, {"small", 0}}},  // 52 registers, 16 warps, 2.0 blocks per SM
    {48, 12, {Model::kHy41, 3, "matrix/dense_m", 0u, 512, 3072}, {}},  // default: 123 registers, 16 warps, 0.7 blocks per SM; at most 64 registers: warps 16, split 4, fat_rows 2, lane_rows 1, ahead 2, small 0, +61 us per step (+11.3% of this launch)
    {48, 12, {Model::kHy41, 3, "matrix/dense_m", 30u, 1024, 3072}, {}},  // default: 78 registers, 4 warps, 5.3 blocks per SM; at most 64 registers: warps 4, split 2, fat_rows 2, lane_rows 1, ahead 2, small 0, +19 us per step (+3.6% of this launch)
    {48, 12, {Model::kHy41, 3, "matrix/dense_m", 8u, 8192, 3072}, {}},  // default: 165 registers, 4 warps, 5.3 blocks per SM; at most 64 registers: warps 8, split 1, fat_rows 1, lane_rows 4, ahead 1, small 0, +156 us per step (+29.7% of this launch)
    {48, 12, {Model::kHy41, 3, "matrix/dense_m", 8u, 3072, 8192}, {{"warps", 3}, {"split", 1}, {"fat_rows", 4}, {"lane_rows", 2}, {"ahead", 1}, {"small", 0}}},  // 165 registers, 3 warps, 2.7 blocks per SM; at most 64 registers: warps 8, split 1, fat_rows 1, lane_rows 4, ahead 1, small 0, +195 us per step (+37.3% of this launch)
    {48, 12, {Model::kHy41, 3, "streams/streams", 0u, 0, 0}, {}},  // default: 72 registers, 4 warps, 1.5 blocks per SM; nothing with at most 64 registers was found
    {48, 12, {Model::kHy41, 3, "matrix/dense_m", 30u, 576, 3072}, {}},
    {48, 12, {Model::kHy41, 3, "matrix/dense_m", 30u, 8192, 1024}, {{"warps", 16}, {"split", 1}, {"fat_rows", 2}, {"lane_rows", 1}, {"ahead", 2}, {"small", 0}}},  // 56 registers, 16 warps, 5.3 blocks per SM
    {48, 12, {Model::kHy41, 3, "matrix/dense_m", 30u, 15360, 1536}, {{"warps", 4}, {"split", 1}, {"fat_rows", 2}, {"lane_rows", 1}, {"ahead", 1}, {"small", 0}}},  // 52 registers, 4 warps, 40.0 blocks per SM
    {48, 12, {Model::kHy41, 3, "matrix/dense_m", 30u, 27648, 3072}, {{"warps", 12}, {"split", 1}, {"fat_rows", 2}, {"lane_rows", 1}, {"ahead", 2}, {"small", 0}}},  // 56 registers, 12 warps, 24.0 blocks per SM
    {48, 12, {Model::kHy41, 3, "matrix/dense_m", 30u, 3072, 13824}, {}},  // default: 78 registers, 4 warps, 4.0 blocks per SM; at most 64 registers: warps 4, split 1, fat_rows 2, lane_rows 1, ahead 1, small 0, +7 us per step (+5.3% of this launch)
    {48, 12, {Model::kHy41, 3, "matrix/dense_m", 30u, 2048, 1024}, {}},
    {48, 12, {Model::kHy41, 3, "matrix/dense_m", 30u, 128, 3072}, {}},  // default: 96 registers, 8 warps, 0.7 blocks per SM; at most 64 registers: warps 8, split 8, fat_rows 2, lane_rows 1, ahead 2, small 0, +9 us per step (+13.7% of this launch)
    {48, 12, {Model::kHy41, 3, "matrix/dense_m", 0u, 16, 3072}, {}},
    {48, 12, {Model::kHy41, 3, "tail/loop", 0u, 120832, 0}, {}},
    // RTX 5070 hy41 M = 4
    {48, 12, {Model::kHy41, 4, "step/stages", 0u, 0, 0}, {}},
    {48, 12, {Model::kHy41, 4, "experts_up/xl", 16u, 3072, 1536}, {}},  // default: 116 registers, 16 warps, 1.0 blocks per SM; at most 64 registers: warps 32, rows 2, ctas 48, +1490 us per step (+32.4% of this launch)
    {48, 12, {Model::kHy41, 4, "experts_down/xl", 18u, 1536, 1536}, {}},  // default: 127 registers, 16 warps, 1.0 blocks per SM; at most 64 registers: warps 32, rows 2, ctas 48, +874 us per step (+22.7% of this launch)
    {48, 12, {Model::kHy41, 4, "matrix/dense_m", 30u, 3072, 3072}, {{"warps", 4}, {"split", 2}, {"fat_rows", 4}, {"lane_rows", 1}, {"ahead", 2}, {"small", 0}}},  // 125 registers, 4 warps, 8.0 blocks per SM; at most 64 registers: warps 8, split 1, fat_rows 2, lane_rows 1, ahead 1, small 0, +96 us per step (+3.7% of this launch)
    {48, 12, {Model::kHy41, 4, "matrix/dense_m", 8u, 3072, 16384}, {{"warps", 4}, {"split", 1}, {"fat_rows", 4}, {"lane_rows", 1}, {"ahead", 1}, {"small", 0}}},  // 168 registers, 4 warps, 4.0 blocks per SM; at most 64 registers: warps 16, split 2, fat_rows 1, lane_rows 2, ahead 1, small 0, +782 us per step (+32.1% of this launch)
    {48, 12, {Model::kHy41, 4, "matrix/dense_m", 8u, 16384, 3072}, {}},  // default: 168 registers, 4 warps, 10.7 blocks per SM; at most 64 registers: warps 4, split 1, fat_rows 1, lane_rows 2, ahead 1, small 0, +821 us per step (+33.8% of this launch)
    {48, 12, {Model::kHy41, 4, "window/window", 0u, 0, 0}, {}},  // default: 118 registers, 16 warps, 2.7 blocks per SM; at most 64 registers: rows 32, key_units 4, value_units 4, pace 0, +363 us per step (+15.9% of this launch)
    {48, 12, {Model::kHy41, 4, "matrix/dense_m", 30u, 16384, 1024}, {}},
    {48, 12, {Model::kHy41, 4, "sparse/search", 0u, 0, 0}, {}},
    {48, 12, {Model::kHy41, 4, "sparse/hysparse", 0u, 0, 0}, {}},
    {48, 12, {Model::kHy41, 4, "matrix/dense_m", 30u, 120832, 3072}, {}},
    {48, 12, {Model::kHy41, 4, "matrix/dense_m", 30u, 1536, 3072}, {}},  // default: 125 registers, 4 warps, 4.0 blocks per SM; at most 64 registers: warps 6, split 1, fat_rows 2, lane_rows 1, ahead 1, small 0, +69 us per step (+10.0% of this launch)
    {48, 12, {Model::kHy41, 4, "matrix/dense_m", 30u, 1024, 3072}, {}},  // default: 70 registers, 4 warps, 5.3 blocks per SM; at most 64 registers: warps 4, split 2, fat_rows 1, lane_rows 1, ahead 2, small 0, +92 us per step (+15.7% of this launch)
    {48, 12, {Model::kHy41, 4, "streams/streams", 0u, 0, 0}, {}},  // default: 72 registers, 4 warps, 2.0 blocks per SM; nothing with at most 64 registers was found
    {48, 12, {Model::kHy41, 4, "matrix/dense_m", 0u, 512, 3072}, {}},  // default: 128 registers, 8 warps, 1.3 blocks per SM; at most 64 registers: warps 12, split 1, fat_rows 1, lane_rows 1, ahead 1, small 1, +58 us per step (+10.9% of this launch)
    {48, 12, {Model::kHy41, 4, "matrix/dense_m", 8u, 3072, 8192}, {}},  // default: 168 registers, 4 warps, 8.0 blocks per SM; at most 64 registers: warps 16, split 2, fat_rows 1, lane_rows 2, ahead 1, small 0, +170 us per step (+32.4% of this launch)
    {48, 12, {Model::kHy41, 4, "matrix/dense_m", 8u, 8192, 3072}, {}},  // default: 168 registers, 4 warps, 2.7 blocks per SM; at most 64 registers: warps 8, split 1, fat_rows 1, lane_rows 2, ahead 1, small 0, +173 us per step (+33.4% of this launch)
    {48, 12, {Model::kHy41, 4, "matrix/dense_m", 30u, 576, 3072}, {}},  // default: 125 registers, 4 warps, 3.0 blocks per SM; at most 64 registers: warps 8, split 2, fat_rows 2, lane_rows 1, ahead 1, small 0, +48 us per step (+12.2% of this launch)
    {48, 12, {Model::kHy41, 4, "matrix/dense_m", 30u, 8192, 1024}, {}},
    {48, 12, {Model::kHy41, 4, "matrix/dense_m", 30u, 15360, 1536}, {}},
    {48, 12, {Model::kHy41, 4, "matrix/dense_m", 30u, 27648, 3072}, {{"warps", 8}, {"split", 1}, {"fat_rows", 2}, {"lane_rows", 1}, {"ahead", 1}, {"small", 0}}},  // 62 registers, 8 warps, 36.0 blocks per SM
    {48, 12, {Model::kHy41, 4, "matrix/dense_m", 30u, 3072, 13824}, {{"warps", 2}, {"split", 1}, {"fat_rows", 2}, {"lane_rows", 1}, {"ahead", 1}, {"small", 0}}},  // 62 registers, 2 warps, 16.0 blocks per SM
    {48, 12, {Model::kHy41, 4, "matrix/dense_m", 30u, 2048, 1024}, {}},  // default: 70 registers, 8 warps, 2.7 blocks per SM; at most 64 registers: warps 8, split 1, fat_rows 1, lane_rows 1, ahead 2, small 0, +10 us per step (+9.0% of this launch)
    {48, 12, {Model::kHy41, 4, "matrix/dense_m", 0u, 16, 3072}, {}},
    {48, 12, {Model::kHy41, 4, "matrix/dense_m", 30u, 128, 3072}, {}},  // default: 125 registers, 8 warps, 0.7 blocks per SM; at most 64 registers: warps 16, split 8, fat_rows 2, lane_rows 1, ahead 1, small 0, +5 us per step (+6.9% of this launch)
    {48, 12, {Model::kHy41, 4, "tail/loop", 0u, 120832, 0}, {}},
    // RTX 5060 Ti 16 GB qwen4 M = 1
    {36, 16, {Model::kQwen4, 1, "reads/reads", 0u, 0, 0}, {{"down_warps", 16}, {"down_rows", 4}, {"up_rows", 4}}},  // 96 registers, 16 warps, 1.1 blocks per SM; nothing with at most 64 registers was found
    {36, 16, {Model::kQwen4, 1, "matrix/choice", 14u, 248320, 2048}, {}},
    {36, 16, {Model::kQwen4, 1, "matrix/dense", 14u, 248320, 2048}, {}},
    {36, 16, {Model::kQwen4, 1, "matrix/choice", 13u, 12288, 2048}, {}},
    {36, 16, {Model::kQwen4, 1, "matrix/q5k", 13u, 12288, 2048}, {{"warps", 8}, {"split", 1}, {"rows", 4}, {"batch", 1}, {"groups", 1}, {"small", 0}}},  // 128 registers, 8 warps, 10.7 blocks per SM; at most 64 registers: warps 8, split 1, rows 1, batch 1, groups 1, small 0, +12 us per step (+2.3% of this launch)
    {36, 16, {Model::kQwen4, 1, "experts_down/xl", 6u, 2048, 512}, {{"warps", 8}, {"rows", 4}, {"ctas", 72}}},  // 128 registers, 8 warps, 2.0 blocks per SM; at most 64 registers: warps 16, rows 1, ctas 72, +135 us per step (+28.7% of this launch)
    {36, 16, {Model::kQwen4, 1, "experts_up/xl", 6u, 1024, 2048}, {}},  // default: 76 registers, 12 warps, 2.0 blocks per SM; at most 64 registers: warps 16, rows 1, ctas 72, +85 us per step (+23.6% of this launch)
    {36, 16, {Model::kQwen4, 1, "state/state", 0u, 0, 0}, {}},  // default: 128 registers, 9 warps, 0.9 blocks per SM; nothing with at most 64 registers was found
    {36, 16, {Model::kQwen4, 1, "matrix/choice", 13u, 2048, 4096}, {}},
    {36, 16, {Model::kQwen4, 1, "matrix/q5k", 13u, 2048, 4096}, {}},  // default: 78 registers, 8 warps, 3.6 blocks per SM; at most 64 registers: warps 6, split 2, rows 1, batch 1, groups 1, small 0, +44 us per step (+14.8% of this launch)
    {36, 16, {Model::kQwen4, 1, "matrix/choice", 23u, 12288, 2048}, {}},
    {36, 16, {Model::kQwen4, 1, "matrix/iqd", 23u, 12288, 2048}, {{"warps", 2}, {"split", 1}, {"rows", 2}, {"burst", 1}, {"loads_first", 0}, {"ctas", 72}, {"small", 0}}},  // 60 registers, 2 warps, 85.3 blocks per SM
    {36, 16, {Model::kQwen4, 1, "sparse/search", 0u, 0, 0}, {}},
    {36, 16, {Model::kQwen4, 1, "sparse/selected", 0u, 0, 0}, {}},
    {36, 16, {Model::kQwen4, 1, "matrix/choice", 12u, 12288, 2048}, {}},
    {36, 16, {Model::kQwen4, 1, "matrix/q5k", 12u, 12288, 2048}, {}},
    {36, 16, {Model::kQwen4, 1, "matrix/dense", 30u, 1664, 2048}, {}},
    {36, 16, {Model::kQwen4, 1, "matrix/choice", 14u, 2048, 4096}, {}},
    {36, 16, {Model::kQwen4, 1, "matrix/dense", 14u, 2048, 4096}, {}},  // default: 165 registers, 4 warps, 3.6 blocks per SM; nothing with at most 64 registers was found
    {36, 16, {Model::kQwen4, 1, "experts_up/xl", 4u, 1024, 2048}, {}},  // default: 73 registers, 12 warps, 2.0 blocks per SM; at most 64 registers: warps 10, rows 1, ctas 108, +54 us per step (+36.7% of this launch)
    {36, 16, {Model::kQwen4, 1, "matrix/choice", 23u, 8192, 2048}, {}},
    {36, 16, {Model::kQwen4, 1, "matrix/iqd", 23u, 8192, 2048}, {}},
    {36, 16, {Model::kQwen4, 1, "ngram/dense", 30u, 10240, 2048}, {}},
    {36, 16, {Model::kQwen4, 1, "matrix/choice", 12u, 2048, 4096}, {}},
    {36, 16, {Model::kQwen4, 1, "matrix/q5k", 12u, 2048, 4096}, {}},  // default: 115 registers, 2 warps, 14.2 blocks per SM; at most 64 registers: warps 8, split 1, rows 2, batch 1, groups 1, small 0, +2 us per step (+2.5% of this launch)
    {36, 16, {Model::kQwen4, 1, "experts_up/xl", 2u, 1024, 2048}, {{"warps", 4}, {"rows", 4}, {"ctas", 144}}},  // 120 registers, 4 warps, 4.0 blocks per SM; at most 64 registers: warps 8, rows 2, ctas 144, +8 us per step (+9.6% of this launch)
    {36, 16, {Model::kQwen4, 1, "matrix/choice", 13u, 8192, 2048}, {}},
    {36, 16, {Model::kQwen4, 1, "matrix/q5k", 13u, 8192, 2048}, {}},
    {36, 16, {Model::kQwen4, 1, "experts_up/xl", 3u, 1024, 2048}, {}},
    {36, 16, {Model::kQwen4, 1, "experts_down/xl", 5u, 2048, 512}, {{"warps", 16}, {"rows", 4}, {"ctas", 36}}},  // 127 registers, 16 warps, 1.0 blocks per SM; at most 64 registers: warps 12, rows 2, ctas 72, +5 us per step (+9.3% of this launch)
    {36, 16, {Model::kQwen4, 1, "experts_up/xl", 5u, 1024, 2048}, {}},
    {36, 16, {Model::kQwen4, 1, "experts_down/xl", 4u, 2048, 512}, {}},  // default: 72 registers, 12 warps, 2.0 blocks per SM; at most 64 registers: warps 16, rows 1, ctas 72, +18 us per step (+32.5% of this launch)
    {36, 16, {Model::kQwen4, 1, "matrix/choice", 23u, 2048, 4096}, {}},
    {36, 16, {Model::kQwen4, 1, "matrix/iqd", 23u, 2048, 4096}, {}},  // default: 92 registers, 8 warps, 3.6 blocks per SM; at most 64 registers: warps 2, split 2, rows 2, burst 0, loads_first 0, ctas 288, small 1, +4 us per step (+7.8% of this launch)
    {36, 16, {Model::kQwen4, 1, "matrix/choice", 12u, 8192, 2048}, {}},
    {36, 16, {Model::kQwen4, 1, "matrix/q5k", 12u, 8192, 2048}, {{"warps", 1}, {"split", 1}, {"rows", 2}, {"batch", 1}, {"groups", 1}, {"small", 0}}},  // 64 registers, 1 warps, 113.8 blocks per SM
    {36, 16, {Model::kQwen4, 1, "last_read/reads", 0u, 0, 0}, {}},  // default: 123 registers, 8 warps, 1.8 blocks per SM; nothing with at most 64 registers was found
    {36, 16, {Model::kQwen4, 1, "experts_up/xl", 1u, 1024, 2048}, {}},
    {36, 16, {Model::kQwen4, 1, "experts_down/xl", 2u, 2048, 512}, {}},
    {36, 16, {Model::kQwen4, 1, "experts_down/xl", 3u, 2048, 512}, {}},
    {36, 16, {Model::kQwen4, 1, "tail/loop", 0u, 248320, 0}, {}},
    // RTX 5060 Ti 16 GB qwen4 M = 4
    {36, 16, {Model::kQwen4, 4, "reads/reads", 0u, 0, 0}, {{"down_warps", 12}, {"down_rows", 4}, {"up_rows", 2}}},  // 167 registers, 12 warps, 1.3 blocks per SM; nothing with at most 64 registers was found
    {36, 16, {Model::kQwen4, 4, "experts_down/xl", 6u, 2048, 512}, {{"warps", 8}, {"rows", 4}, {"ctas", 72}}},  // 128 registers, 8 warps, 2.0 blocks per SM; at most 64 registers: warps 16, rows 1, ctas 72, +498 us per step (+38.8% of this launch)
    {36, 16, {Model::kQwen4, 4, "experts_up/xl", 6u, 1024, 2048}, {{"warps", 16}, {"rows", 4}, {"ctas", 36}}},  // 128 registers, 16 warps, 1.0 blocks per SM; at most 64 registers: warps 16, rows 1, ctas 72, +529 us per step (+42.6% of this launch)
    {36, 16, {Model::kQwen4, 4, "matrix/choice", 14u, 248320, 2048}, {}},
    {36, 16, {Model::kQwen4, 4, "matrix/dense", 14u, 248320, 2048}, {}},  // default: 128 registers, 2 warps, 862.2 blocks per SM; nothing with at most 64 registers was found
    {36, 16, {Model::kQwen4, 4, "matrix/choice", 13u, 12288, 2048}, {}},
    {36, 16, {Model::kQwen4, 4, "matrix/mma16", 13u, 12288, 2048}, {{"warps", 8}, {"split", 8}, {"groups", 1}, {"burst", 1}, {"loads_first", 0}, {"small", 1}}},  // 62 registers, 8 warps, 21.3 blocks per SM
    {36, 16, {Model::kQwen4, 4, "experts_up/xl", 4u, 1024, 2048}, {{"warps", 12}, {"rows", 4}, {"ctas", 36}}},  // 126 registers, 12 warps, 1.0 blocks per SM; at most 64 registers: warps 16, rows 1, ctas 72, +251 us per step (+53.8% of this launch)
    {36, 16, {Model::kQwen4, 4, "matrix/choice", 23u, 12288, 2048}, {{"kernel", 2}}},
    {36, 16, {Model::kQwen4, 4, "matrix/mma16", 23u, 12288, 2048}, {{"warps", 8}, {"split", 8}, {"groups", 1}, {"burst", 1}, {"loads_first", 0}, {"small", 1}}},  // 52 registers, 8 warps, 21.3 blocks per SM
    {36, 16, {Model::kQwen4, 4, "state/state", 0u, 0, 0}, {}},  // default: 167 registers, 9 warps, 0.9 blocks per SM; nothing with at most 64 registers was found
    {36, 16, {Model::kQwen4, 4, "sparse/search", 0u, 0, 0}, {{"scan_ctas", 18}, {"scan_warps", 32}, {"select_ctas", 2}}},  // 64 registers, 8 warps, 0.2 blocks per SM
    {36, 16, {Model::kQwen4, 4, "sparse/selected", 0u, 0, 0}, {}},
    {36, 16, {Model::kQwen4, 4, "matrix/choice", 13u, 2048, 4096}, {}},
    {36, 16, {Model::kQwen4, 4, "matrix/mma16", 13u, 2048, 4096}, {}},  // default: 125 registers, 8 warps, 3.6 blocks per SM; at most 64 registers: warps 4, split 1, groups 1, burst 0, loads_first 0, small 1, +175 us per step (+43.9% of this launch)
    {36, 16, {Model::kQwen4, 4, "matrix/choice", 12u, 12288, 2048}, {}},
    {36, 16, {Model::kQwen4, 4, "matrix/mma16", 12u, 12288, 2048}, {{"warps", 8}, {"split", 8}, {"groups", 1}, {"burst", 1}, {"loads_first", 0}, {"small", 1}}},  // 54 registers, 8 warps, 21.3 blocks per SM
    {36, 16, {Model::kQwen4, 4, "experts_up/xl", 2u, 1024, 2048}, {{"warps", 16}, {"rows", 4}, {"ctas", 36}}},  // 120 registers, 16 warps, 1.0 blocks per SM; at most 64 registers: warps 24, rows 2, ctas 36, +36 us per step (+14.4% of this launch)
    {36, 16, {Model::kQwen4, 4, "matrix/choice", 14u, 2048, 4096}, {}},
    {36, 16, {Model::kQwen4, 4, "matrix/dense", 14u, 2048, 4096}, {{"warps", 4}, {"split", 1}, {"fat_rows", 2}, {"lane_rows", 2}, {"ahead", 1}}},  // 128 registers, 4 warps, 3.6 blocks per SM; nothing with at most 64 registers was found
    {36, 16, {Model::kQwen4, 4, "experts_up/xl", 3u, 1024, 2048}, {{"warps", 16}, {"rows", 4}, {"ctas", 36}}},  // 118 registers, 16 warps, 1.0 blocks per SM; at most 64 registers: warps 24, rows 2, ctas 36, +21 us per step (+10.0% of this launch)
    {36, 16, {Model::kQwen4, 4, "experts_up/xl", 5u, 1024, 2048}, {{"warps", 16}, {"rows", 4}, {"ctas", 36}}},  // 126 registers, 16 warps, 1.0 blocks per SM; at most 64 registers: warps 20, rows 2, ctas 36, +16 us per step (+7.8% of this launch)
    {36, 16, {Model::kQwen4, 4, "matrix/dense", 30u, 1664, 2048}, {}},  // default: 116 registers, 4 warps, 5.8 blocks per SM; nothing with at most 64 registers was found
    {36, 16, {Model::kQwen4, 4, "experts_down/xl", 5u, 2048, 512}, {{"warps", 16}, {"rows", 4}, {"ctas", 36}}},  // 127 registers, 16 warps, 1.0 blocks per SM; at most 64 registers: warps 24, rows 2, ctas 36, +27 us per step (+14.7% of this launch)
    {36, 16, {Model::kQwen4, 4, "matrix/choice", 23u, 8192, 2048}, {{"kernel", 0}}},
    {36, 16, {Model::kQwen4, 4, "matrix/dense", 23u, 8192, 2048}, {}},  // default: 128 registers, 8 warps, 7.1 blocks per SM; nothing with at most 64 registers was found
    {36, 16, {Model::kQwen4, 4, "experts_down/xl", 4u, 2048, 512}, {{"warps", 8}, {"rows", 4}, {"ctas", 72}}},  // 126 registers, 8 warps, 2.0 blocks per SM; at most 64 registers: warps 16, rows 1, ctas 72, +74 us per step (+48.8% of this launch)
    {36, 16, {Model::kQwen4, 4, "matrix/choice", 12u, 2048, 4096}, {}},
    {36, 16, {Model::kQwen4, 4, "matrix/mma16", 12u, 2048, 4096}, {}},  // default: 98 registers, 8 warps, 1.8 blocks per SM; at most 64 registers: warps 4, split 1, groups 1, burst 0, loads_first 0, small 1, +78 us per step (+62.7% of this launch)
    {36, 16, {Model::kQwen4, 4, "ngram/dense", 30u, 10240, 2048}, {}},  // default: 66 registers, 4 warps, 142.2 blocks per SM; at most 64 registers: warps 4, split 4, fat_rows 1, lane_rows 1, ahead 1, +8 us per step (+8.4% of this launch)
    {36, 16, {Model::kQwen4, 4, "matrix/choice", 13u, 8192, 2048}, {}},
    {36, 16, {Model::kQwen4, 4, "matrix/mma16", 13u, 8192, 2048}, {{"warps", 8}, {"split", 8}, {"groups", 1}, {"burst", 1}, {"loads_first", 0}, {"small", 1}}},  // 62 registers, 8 warps, 14.2 blocks per SM
    {36, 16, {Model::kQwen4, 4, "matrix/choice", 23u, 2048, 4096}, {}},
    {36, 16, {Model::kQwen4, 4, "matrix/dense", 23u, 2048, 4096}, {}},  // default: 128 registers, 4 warps, 3.6 blocks per SM; nothing with at most 64 registers was found
    {36, 16, {Model::kQwen4, 4, "experts_up/xl", 1u, 1024, 2048}, {}},
    {36, 16, {Model::kQwen4, 4, "experts_down/xl", 2u, 2048, 512}, {}},
    {36, 16, {Model::kQwen4, 4, "experts_down/xl", 3u, 2048, 512}, {}},
    {36, 16, {Model::kQwen4, 4, "last_read/reads", 0u, 0, 0}, {}},  // default: 168 registers, 8 warps, 1.8 blocks per SM; nothing with at most 64 registers was found
    {36, 16, {Model::kQwen4, 4, "matrix/choice", 12u, 8192, 2048}, {}},
    {36, 16, {Model::kQwen4, 4, "matrix/mma16", 12u, 8192, 2048}, {{"warps", 8}, {"split", 8}, {"groups", 1}, {"burst", 1}, {"loads_first", 0}, {"small", 1}}},  // 54 registers, 8 warps, 14.2 blocks per SM
    {36, 16, {Model::kQwen4, 4, "tail/loop", 0u, 248320, 0}, {}},
    // RTX 5060 Ti 16 GB nemochonk M = 1
    {36, 16, {Model::kNemoChonk, 1, "step/stages", 0u, 0, 0}, {}},
    {36, 16, {Model::kNemoChonk, 1, "step/triggers", 0u, 0, 0}, {}},
    {36, 16, {Model::kNemoChonk, 1, "input_linear/joint", 0u, 0, 0}, {{"warps", 4}, {"rows", 4}, {"ctas", 72}, {"dense_cost", 80}, {"row_cost", 25}}},  // 135 registers, 5 warps, 2.0 blocks per SM; nothing with at most 64 registers was found
    {36, 16, {Model::kNemoChonk, 1, "output_and_up/joint", 0u, 0, 0}, {}},
    {36, 16, {Model::kNemoChonk, 1, "matrix/iqd", 21u, 262144, 3072}, {}},  // default: 124 registers, 8 warps, 6.0 blocks per SM; at most 64 registers: warps 8, split 1, rows 2, burst 0, loads_first 1, ctas 216, small 0, +16 us per step (+2.3% of this launch)
    {36, 16, {Model::kNemoChonk, 1, "input_linear_dense/joint", 0u, 0, 0}, {}},  // default: 135 registers, 6 warps, 2.0 blocks per SM; nothing with at most 64 registers was found
    {36, 16, {Model::kNemoChonk, 1, "down/joint", 0u, 0, 0}, {{"warps", 8}, {"rows", 4}, {"ctas", 36}, {"dense_cost", 80}, {"row_cost", 25}}},  // 135 registers, 9 warps, 0.9 blocks per SM; nothing with at most 64 registers was found
    {36, 16, {Model::kNemoChonk, 1, "input_sparse/joint", 0u, 0, 0}, {}},  // default: 135 registers, 6 warps, 2.0 blocks per SM; nothing with at most 64 registers was found
    {36, 16, {Model::kNemoChonk, 1, "experts_down/xl", 16u, 768, 4096}, {{"warps", 6}, {"rows", 4}, {"ctas", 72}}},  // 120 registers, 6 warps, 2.0 blocks per SM; at most 64 registers: warps 20, rows 2, ctas 36, +32 us per step (+8.2% of this launch)
    {36, 16, {Model::kNemoChonk, 1, "matrix/dense", 8u, 12288, 3072}, {{"warps", 16}, {"split", 1}, {"fat_rows", 1}, {"lane_rows", 2}, {"ahead", 2}}},  // 63 registers, 16 warps, 10.7 blocks per SM
    {36, 16, {Model::kNemoChonk, 1, "matrix/dense", 8u, 3072, 12288}, {{"warps", 8}, {"split", 8}, {"fat_rows", 1}, {"lane_rows", 1}, {"ahead", 1}}},  // 48 registers, 8 warps, 85.3 blocks per SM
    {36, 16, {Model::kNemoChonk, 1, "state/state", 0u, 0, 0}, {}},  // default: 107 registers, 9 warps, 0.7 blocks per SM; nothing with at most 64 registers was found
    {36, 16, {Model::kNemoChonk, 1, "matrix/iqd", 21u, 4096, 3072}, {}},  // default: 124 registers, 4 warps, 4.0 blocks per SM; at most 64 registers: warps 16, split 1, rows 2, burst 0, loads_first 0, ctas 36, small 1, +116 us per step (+51.5% of this launch)
    {36, 16, {Model::kNemoChonk, 1, "matrix/iqd", 18u, 4096, 3072}, {}},  // default: 98 registers, 4 warps, 4.0 blocks per SM; at most 64 registers: warps 16, split 1, rows 2, burst 0, loads_first 1, ctas 72, small 1, +14 us per step (+7.8% of this launch)
    {36, 16, {Model::kNemoChonk, 1, "sparse/search", 0u, 0, 0}, {}},
    {36, 16, {Model::kNemoChonk, 1, "sparse/selected", 0u, 0, 0}, {}},
    {36, 16, {Model::kNemoChonk, 1, "experts_down/xl", 17u, 768, 4096}, {{"warps", 4}, {"rows", 4}, {"ctas", 144}}},  // 118 registers, 4 warps, 4.0 blocks per SM; at most 64 registers: warps 20, rows 2, ctas 36, +9 us per step (+6.2% of this launch)
    {36, 16, {Model::kNemoChonk, 1, "experts_down/xl", 29u, 768, 4096}, {{"warps", 8}, {"rows", 4}, {"ctas", 72}}},  // 120 registers, 8 warps, 2.0 blocks per SM; at most 64 registers: warps 24, rows 2, ctas 36, +14 us per step (+9.5% of this launch)
    {36, 16, {Model::kNemoChonk, 1, "matrix/iqd", 21u, 3072, 1536}, {{"warps", 2}, {"split", 1}, {"rows", 2}, {"burst", 1}, {"loads_first", 1}, {"ctas", 72}, {"small", 0}}},  // 64 registers, 2 warps, 21.3 blocks per SM
    {36, 16, {Model::kNemoChonk, 1, "experts_down/xl", 19u, 768, 4096}, {{"warps", 16}, {"rows", 4}, {"ctas", 36}}},  // 112 registers, 16 warps, 1.0 blocks per SM; at most 64 registers: warps 32, rows 2, ctas 36, +12 us per step (+17.1% of this launch)
    {36, 16, {Model::kNemoChonk, 1, "matrix/iqd", 16u, 4096, 3072}, {{"warps", 8}, {"split", 1}, {"rows", 2}, {"burst", 0}, {"loads_first", 1}, {"ctas", 144}, {"small", 1}}},  // 61 registers, 8 warps, 4.0 blocks per SM
    {36, 16, {Model::kNemoChonk, 1, "matrix/iqd", 18u, 3072, 1536}, {}},
    {36, 16, {Model::kNemoChonk, 1, "matrix/iqd", 22u, 3072, 1536}, {{"warps", 8}, {"split", 1}, {"rows", 2}, {"burst", 1}, {"loads_first", 1}, {"ctas", 144}, {"small", 0}}},  // 54 registers, 8 warps, 5.3 blocks per SM
    {36, 16, {Model::kNemoChonk, 1, "tail/loop", 0u, 262144, 0}, {}},
    // RTX 5060 Ti 16 GB nemochonk M = 2
    {36, 16, {Model::kNemoChonk, 2, "step/stages", 0u, 0, 0}, {}},
    {36, 16, {Model::kNemoChonk, 2, "step/triggers", 0u, 0, 0}, {}},
    {36, 16, {Model::kNemoChonk, 2, "input_linear/joint", 0u, 0, 0}, {{"warps", 8}, {"rows", 4}, {"ctas", 36}, {"dense_cost", 80}, {"row_cost", 90}}},  // 168 registers, 9 warps, 1.0 blocks per SM; nothing with at most 64 registers was found
    {36, 16, {Model::kNemoChonk, 2, "input_linear_dense/joint", 0u, 0, 0}, {}},  // default: 168 registers, 9 warps, 1.0 blocks per SM; nothing with at most 64 registers was found
    {36, 16, {Model::kNemoChonk, 2, "matrix/iqm", 21u, 262144, 3072}, {}},  // default: 128 registers, 16 warps, 1.0 blocks per SM; at most 64 registers: warps 16, split 1, rows 1, burst 0, loads_first 0, ctas 72, small 1, cores 0, +774 us per step (+108.0% of this launch)
    {36, 16, {Model::kNemoChonk, 2, "down/joint", 0u, 0, 0}, {}},  // default: 168 registers, 6 warps, 1.9 blocks per SM; nothing with at most 64 registers was found
    {36, 16, {Model::kNemoChonk, 2, "experts_up/xl", 17u, 4096, 768}, {{"warps", 12}, {"rows", 4}, {"ctas", 36}}},  // 117 registers, 12 warps, 1.0 blocks per SM; at most 64 registers: warps 20, rows 2, ctas 36, +56 us per step (+8.7% of this launch)
    {36, 16, {Model::kNemoChonk, 2, "experts_down/xl", 16u, 768, 4096}, {{"warps", 16}, {"rows", 4}, {"ctas", 36}}},  // 120 registers, 16 warps, 1.0 blocks per SM; at most 64 registers: warps 24, rows 2, ctas 36, +89 us per step (+14.2% of this launch)
    {36, 16, {Model::kNemoChonk, 2, "input_sparse/joint", 0u, 0, 0}, {}},  // default: 96 registers, 9 warps, 1.8 blocks per SM; nothing with at most 64 registers was found
    {36, 16, {Model::kNemoChonk, 2, "sparse/search", 0u, 0, 0}, {{"scan_ctas", 18}, {"scan_warps", 32}, {"select_ctas", 5}}},  // 64 registers, 8 warps, 0.3 blocks per SM
    {36, 16, {Model::kNemoChonk, 2, "sparse/selected", 0u, 0, 0}, {}},
    {36, 16, {Model::kNemoChonk, 2, "experts_up/xl", 22u, 4096, 768}, {{"warps", 12}, {"rows", 4}, {"ctas", 36}}},  // 123 registers, 12 warps, 1.0 blocks per SM; at most 64 registers: warps 24, rows 1, ctas 36, +168 us per step (+46.6% of this launch)
    {36, 16, {Model::kNemoChonk, 2, "matrix/dense_m", 8u, 3072, 12288}, {{"warps", 16}, {"split", 1}, {"fat_rows", 4}, {"lane_rows", 1}, {"ahead", 1}, {"small", 0}}},  // 128 registers, 16 warps, 1.3 blocks per SM; at most 64 registers: warps 6, split 1, fat_rows 1, lane_rows 1, ahead 1, small 0, +31 us per step (+8.7% of this launch)
    {36, 16, {Model::kNemoChonk, 2, "state/state", 0u, 0, 0}, {}},  // default: 128 registers, 9 warps, 0.7 blocks per SM; nothing with at most 64 registers was found
    {36, 16, {Model::kNemoChonk, 2, "matrix/dense_m", 8u, 12288, 3072}, {}},
    {36, 16, {Model::kNemoChonk, 2, "matrix/iqm", 21u, 3072, 1536}, {{"warps", 6}, {"split", 1}, {"rows", 4}, {"burst", 0}, {"loads_first", 0}, {"ctas", 72}, {"small", 0}, {"cores", 0}}},  // 128 registers, 6 warps, 2.0 blocks per SM; at most 64 registers: warps 16, split 1, rows 1, burst 0, loads_first 1, ctas 72, small 1, cores 0, +112 us per step (+42.9% of this launch)
    {36, 16, {Model::kNemoChonk, 2, "matrix/iqm", 21u, 4096, 3072}, {}},  // default: 128 registers, 4 warps, 4.0 blocks per SM; at most 64 registers: warps 16, split 1, rows 1, burst 0, loads_first 1, ctas 72, small 1, cores 0, +140 us per step (+54.5% of this launch)
    {36, 16, {Model::kNemoChonk, 2, "matrix/dense_m", 8u, 3072, 4096}, {}},  // default: 128 registers, 2 warps, 5.3 blocks per SM; at most 64 registers: warps 16, split 1, fat_rows 1, lane_rows 4, ahead 1, small 0, +26 us per step (+10.7% of this launch)
    {36, 16, {Model::kNemoChonk, 2, "experts_down/xl", 17u, 768, 4096}, {{"warps", 8}, {"rows", 4}, {"ctas", 72}}},  // 118 registers, 8 warps, 2.0 blocks per SM; at most 64 registers: warps 24, rows 2, ctas 36, +30 us per step (+12.4% of this launch)
    {36, 16, {Model::kNemoChonk, 2, "experts_down/xl", 29u, 768, 4096}, {{"warps", 16}, {"rows", 4}, {"ctas", 36}}},  // 120 registers, 16 warps, 1.0 blocks per SM; at most 64 registers: warps 24, rows 2, ctas 36, +32 us per step (+13.7% of this launch)
    {36, 16, {Model::kNemoChonk, 2, "matrix/iqm", 18u, 4096, 3072}, {}},  // default: 122 registers, 4 warps, 4.0 blocks per SM; at most 64 registers: warps 16, split 1, rows 1, burst 0, loads_first 1, ctas 72, small 1, cores 0, +145 us per step (+72.2% of this launch)
    {36, 16, {Model::kNemoChonk, 2, "experts_up/xl", 16u, 4096, 768}, {{"warps", 12}, {"rows", 4}, {"ctas", 36}}},  // 112 registers, 12 warps, 1.0 blocks per SM; at most 64 registers: warps 24, rows 2, ctas 36, +24 us per step (+12.7% of this launch)
    {36, 16, {Model::kNemoChonk, 2, "experts_down/xl", 19u, 768, 4096}, {{"warps", 6}, {"rows", 4}, {"ctas", 72}}},  // 112 registers, 6 warps, 2.0 blocks per SM; at most 64 registers: warps 32, rows 2, ctas 36, +16 us per step (+13.6% of this launch)
    {36, 16, {Model::kNemoChonk, 2, "experts_up/xl", 29u, 4096, 768}, {{"warps", 12}, {"rows", 4}, {"ctas", 36}}},  // 120 registers, 12 warps, 1.0 blocks per SM; at most 64 registers: warps 20, rows 2, ctas 36, +17 us per step (+14.5% of this launch)
    {36, 16, {Model::kNemoChonk, 2, "matrix/iqm", 18u, 3072, 1536}, {}},  // default: 122 registers, 4 warps, 4.0 blocks per SM; at most 64 registers: warps 16, split 1, rows 1, burst 0, loads_first 1, ctas 72, small 1, cores 0, +34 us per step (+47.4% of this launch)
    {36, 16, {Model::kNemoChonk, 2, "experts_up/xl", 18u, 4096, 768}, {}},
    {36, 16, {Model::kNemoChonk, 2, "matrix/iqm", 16u, 4096, 3072}, {}},  // default: 118 registers, 4 warps, 4.0 blocks per SM; at most 64 registers: warps 16, split 1, rows 1, burst 0, loads_first 1, ctas 72, small 1, cores 0, +28 us per step (+99.7% of this launch)
    {36, 16, {Model::kNemoChonk, 2, "matrix/iqm", 22u, 3072, 1536}, {}},  // default: 128 registers, 4 warps, 4.0 blocks per SM; at most 64 registers: warps 16, split 1, rows 1, burst 0, loads_first 1, ctas 72, small 1, cores 0, +9 us per step (+44.9% of this launch)
    {36, 16, {Model::kNemoChonk, 2, "tail/loop", 0u, 262144, 0}, {}},
    // RTX 5060 Ti 16 GB nemochonk M = 3
    {36, 16, {Model::kNemoChonk, 3, "step/stages", 0u, 0, 0}, {{"stage_input", 1}, {"stage_output", 0}, {"stage_middle", 0}, {"stage_down", 1}, {"stage_small", 1}, {"stage_streams", 1}}},
    {36, 16, {Model::kNemoChonk, 3, "step/triggers", 0u, 0, 0}, {{"early", 0}}},
    {36, 16, {Model::kNemoChonk, 3, "input_linear/joint", 0u, 0, 0}, {}},  // default: 160 registers, 9 warps, 1.0 blocks per SM; nothing with at most 64 registers was found
    {36, 16, {Model::kNemoChonk, 3, "experts_up/xl", 17u, 4096, 768}, {{"warps", 6}, {"rows", 4}, {"ctas", 72}}},  // 117 registers, 6 warps, 2.0 blocks per SM; at most 64 registers: warps 20, rows 2, ctas 36, +62 us per step (+6.5% of this launch)
    {36, 16, {Model::kNemoChonk, 3, "experts_down/xl", 16u, 768, 4096}, {{"warps", 16}, {"rows", 4}, {"ctas", 36}}},  // 120 registers, 16 warps, 1.0 blocks per SM; at most 64 registers: warps 32, rows 2, ctas 36, +113 us per step (+12.4% of this launch)
    {36, 16, {Model::kNemoChonk, 3, "input_linear_dense/joint", 0u, 0, 0}, {}},  // default: 160 registers, 9 warps, 1.0 blocks per SM; nothing with at most 64 registers was found
    {36, 16, {Model::kNemoChonk, 3, "matrix/iqm", 21u, 262144, 3072}, {}},  // default: 128 registers, 16 warps, 1.0 blocks per SM; at most 64 registers: warps 8, split 2, rows 8, burst 0, loads_first 0, ctas 144, small 1, cores 1, +342 us per step (+40.3% of this launch)
    {36, 16, {Model::kNemoChonk, 3, "down/joint", 0u, 0, 0}, {}},  // default: 160 registers, 6 warps, 1.9 blocks per SM; nothing with at most 64 registers was found
    {36, 16, {Model::kNemoChonk, 3, "input_sparse/joint", 0u, 0, 0}, {}},  // default: 96 registers, 9 warps, 1.8 blocks per SM; nothing with at most 64 registers was found
    {36, 16, {Model::kNemoChonk, 3, "experts_up/xl", 22u, 4096, 768}, {{"warps", 6}, {"rows", 4}, {"ctas", 72}}},  // 123 registers, 6 warps, 2.0 blocks per SM; at most 64 registers: warps 16, rows 1, ctas 72, +242 us per step (+45.3% of this launch)
    {36, 16, {Model::kNemoChonk, 3, "sparse/search", 0u, 0, 0}, {}},
    {36, 16, {Model::kNemoChonk, 3, "sparse/selected", 0u, 0, 0}, {}},
    {36, 16, {Model::kNemoChonk, 3, "state/state", 0u, 0, 0}, {{"warps", 8}, {"rows_per_warp", 8}, {"lazy", 2}}},  // 155 registers, 9 warps, 0.7 blocks per SM; nothing with at most 64 registers was found
    {36, 16, {Model::kNemoChonk, 3, "matrix/dense_m", 8u, 3072, 12288}, {}},  // default: 165 registers, 2 warps, 10.7 blocks per SM; at most 64 registers: warps 12, split 1, fat_rows 1, lane_rows 2, ahead 1, small 0, +18 us per step (+5.0% of this launch)
    {36, 16, {Model::kNemoChonk, 3, "matrix/dense_m", 8u, 12288, 3072}, {}},  // default: 165 registers, 4 warps, 10.7 blocks per SM; at most 64 registers: warps 8, split 1, fat_rows 1, lane_rows 4, ahead 1, small 0, +32 us per step (+9.3% of this launch)
    {36, 16, {Model::kNemoChonk, 3, "experts_down/xl", 17u, 768, 4096}, {{"warps", 16}, {"rows", 4}, {"ctas", 36}}},  // 118 registers, 16 warps, 1.0 blocks per SM; at most 64 registers: warps 16, rows 2, ctas 72, +53 us per step (+15.7% of this launch)
    {36, 16, {Model::kNemoChonk, 3, "experts_down/xl", 29u, 768, 4096}, {{"warps", 16}, {"rows", 4}, {"ctas", 36}}},  // 120 registers, 16 warps, 1.0 blocks per SM; at most 64 registers: warps 32, rows 2, ctas 36, +36 us per step (+11.0% of this launch)
    {36, 16, {Model::kNemoChonk, 3, "matrix/iqm", 21u, 4096, 3072}, {}},  // default: 128 registers, 8 warps, 2.0 blocks per SM; at most 64 registers: warps 8, split 8, rows 8, burst 0, loads_first 0, ctas 144, small 1, cores 1, +129 us per step (+42.7% of this launch)
    {36, 16, {Model::kNemoChonk, 3, "experts_up/xl", 16u, 4096, 768}, {{"warps", 12}, {"rows", 4}, {"ctas", 36}}},  // 112 registers, 12 warps, 1.0 blocks per SM; at most 64 registers: warps 24, rows 2, ctas 36, +32 us per step (+11.0% of this launch)
    {36, 16, {Model::kNemoChonk, 3, "matrix/iqm", 21u, 3072, 1536}, {}},  // default: 128 registers, 4 warps, 5.3 blocks per SM; at most 64 registers: warps 8, split 4, rows 8, burst 0, loads_first 0, ctas 144, small 1, cores 1, +48 us per step (+17.1% of this launch)
    {36, 16, {Model::kNemoChonk, 3, "matrix/dense_m", 8u, 3072, 4096}, {}},  // default: 165 registers, 8 warps, 1.3 blocks per SM; at most 64 registers: warps 1, split 1, fat_rows 1, lane_rows 4, ahead 1, small 0, +60 us per step (+22.0% of this launch)
    {36, 16, {Model::kNemoChonk, 3, "matrix/iqm", 18u, 4096, 3072}, {}},  // default: 128 registers, 8 warps, 2.0 blocks per SM; at most 64 registers: warps 8, split 8, rows 8, burst 0, loads_first 0, ctas 144, small 1, cores 1, +90 us per step (+36.9% of this launch)
    {36, 16, {Model::kNemoChonk, 3, "experts_up/xl", 29u, 4096, 768}, {{"warps", 16}, {"rows", 4}, {"ctas", 36}}},  // 120 registers, 16 warps, 1.0 blocks per SM; at most 64 registers: warps 32, rows 2, ctas 36, +26 us per step (+14.5% of this launch)
    {36, 16, {Model::kNemoChonk, 3, "experts_down/xl", 19u, 768, 4096}, {{"warps", 16}, {"rows", 4}, {"ctas", 36}}},  // 112 registers, 16 warps, 1.0 blocks per SM; at most 64 registers: warps 24, rows 2, ctas 36, +37 us per step (+21.1% of this launch)
    {36, 16, {Model::kNemoChonk, 3, "experts_up/xl", 18u, 4096, 768}, {}},
    {36, 16, {Model::kNemoChonk, 3, "matrix/iqm", 18u, 3072, 1536}, {}},  // default: 128 registers, 4 warps, 5.3 blocks per SM; at most 64 registers: warps 8, split 4, rows 8, burst 0, loads_first 1, ctas 144, small 1, cores 1, +17 us per step (+20.3% of this launch)
    {36, 16, {Model::kNemoChonk, 3, "matrix/iqm", 16u, 4096, 3072}, {}},  // default: 128 registers, 4 warps, 4.0 blocks per SM; at most 64 registers: warps 8, split 8, rows 8, burst 0, loads_first 1, ctas 144, small 1, cores 1, +22 us per step (+66.5% of this launch)
    {36, 16, {Model::kNemoChonk, 3, "matrix/iqm", 22u, 3072, 1536}, {}},  // default: 128 registers, 4 warps, 5.3 blocks per SM; at most 64 registers: warps 4, split 2, rows 8, burst 0, loads_first 0, ctas 72, small 1, cores 1, +6 us per step (+26.4% of this launch)
    {36, 16, {Model::kNemoChonk, 3, "tail/loop", 0u, 262144, 0}, {}},
    // RTX 5060 Ti 8 GB qwen4 M = 1
    {36, 8, {Model::kQwen4, 1, "reads/reads", 0u, 0, 0}, {{"down_warps", 16}, {"down_rows", 4}, {"up_rows", 4}}, true},  // 96 registers, 16 warps, 1.1 blocks per SM; nothing with at most 64 registers was found
    {36, 8, {Model::kQwen4, 1, "matrix/choice", 14u, 248320, 2048}, {}, true},
    {36, 8, {Model::kQwen4, 1, "matrix/dense", 14u, 248320, 2048}, {}, true},
    {36, 8, {Model::kQwen4, 1, "matrix/choice", 13u, 12288, 2048}, {}, true},
    {36, 8, {Model::kQwen4, 1, "matrix/q5k", 13u, 12288, 2048}, {{"warps", 8}, {"split", 1}, {"rows", 4}, {"batch", 1}, {"groups", 1}, {"small", 0}}, true},  // 128 registers, 8 warps, 10.7 blocks per SM; at most 64 registers: warps 8, split 1, rows 1, batch 1, groups 1, small 0, +12 us per step (+2.3% of this launch)
    {36, 8, {Model::kQwen4, 1, "experts_down/xl", 6u, 2048, 512}, {{"warps", 8}, {"rows", 4}, {"ctas", 72}}, true},  // 128 registers, 8 warps, 2.0 blocks per SM; at most 64 registers: warps 16, rows 1, ctas 72, +135 us per step (+28.7% of this launch)
    {36, 8, {Model::kQwen4, 1, "experts_up/xl", 6u, 1024, 2048}, {}, true},  // default: 76 registers, 12 warps, 2.0 blocks per SM; at most 64 registers: warps 16, rows 1, ctas 72, +85 us per step (+23.6% of this launch)
    {36, 8, {Model::kQwen4, 1, "state/state", 0u, 0, 0}, {}, true},  // default: 128 registers, 9 warps, 0.9 blocks per SM; nothing with at most 64 registers was found
    {36, 8, {Model::kQwen4, 1, "matrix/choice", 13u, 2048, 4096}, {}, true},
    {36, 8, {Model::kQwen4, 1, "matrix/q5k", 13u, 2048, 4096}, {}, true},  // default: 78 registers, 8 warps, 3.6 blocks per SM; at most 64 registers: warps 6, split 2, rows 1, batch 1, groups 1, small 0, +44 us per step (+14.8% of this launch)
    {36, 8, {Model::kQwen4, 1, "matrix/choice", 23u, 12288, 2048}, {}, true},
    {36, 8, {Model::kQwen4, 1, "matrix/iqd", 23u, 12288, 2048}, {{"warps", 2}, {"split", 1}, {"rows", 2}, {"burst", 1}, {"loads_first", 0}, {"ctas", 72}, {"small", 0}}, true},  // 60 registers, 2 warps, 85.3 blocks per SM
    {36, 8, {Model::kQwen4, 1, "sparse/search", 0u, 0, 0}, {}, true},
    {36, 8, {Model::kQwen4, 1, "sparse/selected", 0u, 0, 0}, {}, true},
    {36, 8, {Model::kQwen4, 1, "matrix/choice", 12u, 12288, 2048}, {}, true},
    {36, 8, {Model::kQwen4, 1, "matrix/q5k", 12u, 12288, 2048}, {}, true},
    {36, 8, {Model::kQwen4, 1, "matrix/dense", 30u, 1664, 2048}, {}, true},
    {36, 8, {Model::kQwen4, 1, "matrix/choice", 14u, 2048, 4096}, {}, true},
    {36, 8, {Model::kQwen4, 1, "matrix/dense", 14u, 2048, 4096}, {}, true},  // default: 165 registers, 4 warps, 3.6 blocks per SM; nothing with at most 64 registers was found
    {36, 8, {Model::kQwen4, 1, "experts_up/xl", 4u, 1024, 2048}, {}, true},  // default: 73 registers, 12 warps, 2.0 blocks per SM; at most 64 registers: warps 10, rows 1, ctas 108, +54 us per step (+36.7% of this launch)
    {36, 8, {Model::kQwen4, 1, "matrix/choice", 23u, 8192, 2048}, {}, true},
    {36, 8, {Model::kQwen4, 1, "matrix/iqd", 23u, 8192, 2048}, {}, true},
    {36, 8, {Model::kQwen4, 1, "ngram/dense", 30u, 10240, 2048}, {}, true},
    {36, 8, {Model::kQwen4, 1, "matrix/choice", 12u, 2048, 4096}, {}, true},
    {36, 8, {Model::kQwen4, 1, "matrix/q5k", 12u, 2048, 4096}, {}, true},  // default: 115 registers, 2 warps, 14.2 blocks per SM; at most 64 registers: warps 8, split 1, rows 2, batch 1, groups 1, small 0, +2 us per step (+2.5% of this launch)
    {36, 8, {Model::kQwen4, 1, "experts_up/xl", 2u, 1024, 2048}, {{"warps", 4}, {"rows", 4}, {"ctas", 144}}, true},  // 120 registers, 4 warps, 4.0 blocks per SM; at most 64 registers: warps 8, rows 2, ctas 144, +8 us per step (+9.6% of this launch)
    {36, 8, {Model::kQwen4, 1, "matrix/choice", 13u, 8192, 2048}, {}, true},
    {36, 8, {Model::kQwen4, 1, "matrix/q5k", 13u, 8192, 2048}, {}, true},
    {36, 8, {Model::kQwen4, 1, "experts_up/xl", 3u, 1024, 2048}, {}, true},
    {36, 8, {Model::kQwen4, 1, "experts_down/xl", 5u, 2048, 512}, {{"warps", 16}, {"rows", 4}, {"ctas", 36}}, true},  // 127 registers, 16 warps, 1.0 blocks per SM; at most 64 registers: warps 12, rows 2, ctas 72, +5 us per step (+9.3% of this launch)
    {36, 8, {Model::kQwen4, 1, "experts_up/xl", 5u, 1024, 2048}, {}, true},
    {36, 8, {Model::kQwen4, 1, "experts_down/xl", 4u, 2048, 512}, {}, true},  // default: 72 registers, 12 warps, 2.0 blocks per SM; at most 64 registers: warps 16, rows 1, ctas 72, +18 us per step (+32.5% of this launch)
    {36, 8, {Model::kQwen4, 1, "matrix/choice", 23u, 2048, 4096}, {}, true},
    {36, 8, {Model::kQwen4, 1, "matrix/iqd", 23u, 2048, 4096}, {}, true},  // default: 92 registers, 8 warps, 3.6 blocks per SM; at most 64 registers: warps 2, split 2, rows 2, burst 0, loads_first 0, ctas 288, small 1, +4 us per step (+7.8% of this launch)
    {36, 8, {Model::kQwen4, 1, "matrix/choice", 12u, 8192, 2048}, {}, true},
    {36, 8, {Model::kQwen4, 1, "matrix/q5k", 12u, 8192, 2048}, {{"warps", 1}, {"split", 1}, {"rows", 2}, {"batch", 1}, {"groups", 1}, {"small", 0}}, true},  // 64 registers, 1 warps, 113.8 blocks per SM
    {36, 8, {Model::kQwen4, 1, "last_read/reads", 0u, 0, 0}, {}, true},  // default: 123 registers, 8 warps, 1.8 blocks per SM; nothing with at most 64 registers was found
    {36, 8, {Model::kQwen4, 1, "experts_up/xl", 1u, 1024, 2048}, {}, true},
    {36, 8, {Model::kQwen4, 1, "experts_down/xl", 2u, 2048, 512}, {}, true},
    {36, 8, {Model::kQwen4, 1, "experts_down/xl", 3u, 2048, 512}, {}, true},
    {36, 8, {Model::kQwen4, 1, "tail/loop", 0u, 248320, 0}, {}, true},
    // RTX 5060 Ti 8 GB qwen4 M = 4
    {36, 8, {Model::kQwen4, 4, "reads/reads", 0u, 0, 0}, {{"down_warps", 12}, {"down_rows", 4}, {"up_rows", 2}}, true},  // 167 registers, 12 warps, 1.3 blocks per SM; nothing with at most 64 registers was found
    {36, 8, {Model::kQwen4, 4, "experts_down/xl", 6u, 2048, 512}, {{"warps", 8}, {"rows", 4}, {"ctas", 72}}, true},  // 128 registers, 8 warps, 2.0 blocks per SM; at most 64 registers: warps 16, rows 1, ctas 72, +498 us per step (+38.8% of this launch)
    {36, 8, {Model::kQwen4, 4, "experts_up/xl", 6u, 1024, 2048}, {{"warps", 16}, {"rows", 4}, {"ctas", 36}}, true},  // 128 registers, 16 warps, 1.0 blocks per SM; at most 64 registers: warps 16, rows 1, ctas 72, +529 us per step (+42.6% of this launch)
    {36, 8, {Model::kQwen4, 4, "matrix/choice", 14u, 248320, 2048}, {}, true},
    {36, 8, {Model::kQwen4, 4, "matrix/dense", 14u, 248320, 2048}, {}, true},  // default: 128 registers, 2 warps, 862.2 blocks per SM; nothing with at most 64 registers was found
    {36, 8, {Model::kQwen4, 4, "matrix/choice", 13u, 12288, 2048}, {}, true},
    {36, 8, {Model::kQwen4, 4, "matrix/mma16", 13u, 12288, 2048}, {{"warps", 8}, {"split", 8}, {"groups", 1}, {"burst", 1}, {"loads_first", 0}, {"small", 1}}, true},  // 62 registers, 8 warps, 21.3 blocks per SM
    {36, 8, {Model::kQwen4, 4, "experts_up/xl", 4u, 1024, 2048}, {{"warps", 12}, {"rows", 4}, {"ctas", 36}}, true},  // 126 registers, 12 warps, 1.0 blocks per SM; at most 64 registers: warps 16, rows 1, ctas 72, +251 us per step (+53.8% of this launch)
    {36, 8, {Model::kQwen4, 4, "matrix/choice", 23u, 12288, 2048}, {{"kernel", 2}}, true},
    {36, 8, {Model::kQwen4, 4, "matrix/mma16", 23u, 12288, 2048}, {{"warps", 8}, {"split", 8}, {"groups", 1}, {"burst", 1}, {"loads_first", 0}, {"small", 1}}, true},  // 52 registers, 8 warps, 21.3 blocks per SM
    {36, 8, {Model::kQwen4, 4, "state/state", 0u, 0, 0}, {}, true},  // default: 167 registers, 9 warps, 0.9 blocks per SM; nothing with at most 64 registers was found
    {36, 8, {Model::kQwen4, 4, "sparse/search", 0u, 0, 0}, {{"scan_ctas", 18}, {"scan_warps", 32}, {"select_ctas", 2}}, true},  // 64 registers, 8 warps, 0.2 blocks per SM
    {36, 8, {Model::kQwen4, 4, "sparse/selected", 0u, 0, 0}, {}, true},
    {36, 8, {Model::kQwen4, 4, "matrix/choice", 13u, 2048, 4096}, {}, true},
    {36, 8, {Model::kQwen4, 4, "matrix/mma16", 13u, 2048, 4096}, {}, true},  // default: 125 registers, 8 warps, 3.6 blocks per SM; at most 64 registers: warps 4, split 1, groups 1, burst 0, loads_first 0, small 1, +175 us per step (+43.9% of this launch)
    {36, 8, {Model::kQwen4, 4, "matrix/choice", 12u, 12288, 2048}, {}, true},
    {36, 8, {Model::kQwen4, 4, "matrix/mma16", 12u, 12288, 2048}, {{"warps", 8}, {"split", 8}, {"groups", 1}, {"burst", 1}, {"loads_first", 0}, {"small", 1}}, true},  // 54 registers, 8 warps, 21.3 blocks per SM
    {36, 8, {Model::kQwen4, 4, "experts_up/xl", 2u, 1024, 2048}, {{"warps", 16}, {"rows", 4}, {"ctas", 36}}, true},  // 120 registers, 16 warps, 1.0 blocks per SM; at most 64 registers: warps 24, rows 2, ctas 36, +36 us per step (+14.4% of this launch)
    {36, 8, {Model::kQwen4, 4, "matrix/choice", 14u, 2048, 4096}, {}, true},
    {36, 8, {Model::kQwen4, 4, "matrix/dense", 14u, 2048, 4096}, {{"warps", 4}, {"split", 1}, {"fat_rows", 2}, {"lane_rows", 2}, {"ahead", 1}}, true},  // 128 registers, 4 warps, 3.6 blocks per SM; nothing with at most 64 registers was found
    {36, 8, {Model::kQwen4, 4, "experts_up/xl", 3u, 1024, 2048}, {{"warps", 16}, {"rows", 4}, {"ctas", 36}}, true},  // 118 registers, 16 warps, 1.0 blocks per SM; at most 64 registers: warps 24, rows 2, ctas 36, +21 us per step (+10.0% of this launch)
    {36, 8, {Model::kQwen4, 4, "experts_up/xl", 5u, 1024, 2048}, {{"warps", 16}, {"rows", 4}, {"ctas", 36}}, true},  // 126 registers, 16 warps, 1.0 blocks per SM; at most 64 registers: warps 20, rows 2, ctas 36, +16 us per step (+7.8% of this launch)
    {36, 8, {Model::kQwen4, 4, "matrix/dense", 30u, 1664, 2048}, {}, true},  // default: 116 registers, 4 warps, 5.8 blocks per SM; nothing with at most 64 registers was found
    {36, 8, {Model::kQwen4, 4, "experts_down/xl", 5u, 2048, 512}, {{"warps", 16}, {"rows", 4}, {"ctas", 36}}, true},  // 127 registers, 16 warps, 1.0 blocks per SM; at most 64 registers: warps 24, rows 2, ctas 36, +27 us per step (+14.7% of this launch)
    {36, 8, {Model::kQwen4, 4, "matrix/choice", 23u, 8192, 2048}, {{"kernel", 0}}, true},
    {36, 8, {Model::kQwen4, 4, "matrix/dense", 23u, 8192, 2048}, {}, true},  // default: 128 registers, 8 warps, 7.1 blocks per SM; nothing with at most 64 registers was found
    {36, 8, {Model::kQwen4, 4, "experts_down/xl", 4u, 2048, 512}, {{"warps", 8}, {"rows", 4}, {"ctas", 72}}, true},  // 126 registers, 8 warps, 2.0 blocks per SM; at most 64 registers: warps 16, rows 1, ctas 72, +74 us per step (+48.8% of this launch)
    {36, 8, {Model::kQwen4, 4, "matrix/choice", 12u, 2048, 4096}, {}, true},
    {36, 8, {Model::kQwen4, 4, "matrix/mma16", 12u, 2048, 4096}, {}, true},  // default: 98 registers, 8 warps, 1.8 blocks per SM; at most 64 registers: warps 4, split 1, groups 1, burst 0, loads_first 0, small 1, +78 us per step (+62.7% of this launch)
    {36, 8, {Model::kQwen4, 4, "ngram/dense", 30u, 10240, 2048}, {}, true},  // default: 66 registers, 4 warps, 142.2 blocks per SM; at most 64 registers: warps 4, split 4, fat_rows 1, lane_rows 1, ahead 1, +8 us per step (+8.4% of this launch)
    {36, 8, {Model::kQwen4, 4, "matrix/choice", 13u, 8192, 2048}, {}, true},
    {36, 8, {Model::kQwen4, 4, "matrix/mma16", 13u, 8192, 2048}, {{"warps", 8}, {"split", 8}, {"groups", 1}, {"burst", 1}, {"loads_first", 0}, {"small", 1}}, true},  // 62 registers, 8 warps, 14.2 blocks per SM
    {36, 8, {Model::kQwen4, 4, "matrix/choice", 23u, 2048, 4096}, {}, true},
    {36, 8, {Model::kQwen4, 4, "matrix/dense", 23u, 2048, 4096}, {}, true},  // default: 128 registers, 4 warps, 3.6 blocks per SM; nothing with at most 64 registers was found
    {36, 8, {Model::kQwen4, 4, "experts_up/xl", 1u, 1024, 2048}, {}, true},
    {36, 8, {Model::kQwen4, 4, "experts_down/xl", 2u, 2048, 512}, {}, true},
    {36, 8, {Model::kQwen4, 4, "experts_down/xl", 3u, 2048, 512}, {}, true},
    {36, 8, {Model::kQwen4, 4, "last_read/reads", 0u, 0, 0}, {}, true},  // default: 168 registers, 8 warps, 1.8 blocks per SM; nothing with at most 64 registers was found
    {36, 8, {Model::kQwen4, 4, "matrix/choice", 12u, 8192, 2048}, {}, true},
    {36, 8, {Model::kQwen4, 4, "matrix/mma16", 12u, 8192, 2048}, {{"warps", 8}, {"split", 8}, {"groups", 1}, {"burst", 1}, {"loads_first", 0}, {"small", 1}}, true},  // 54 registers, 8 warps, 14.2 blocks per SM
    {36, 8, {Model::kQwen4, 4, "tail/loop", 0u, 248320, 0}, {}, true},
    // RTX 5060 Ti 8 GB nemochonk M = 1
    {36, 8, {Model::kNemoChonk, 1, "step/stages", 0u, 0, 0}, {}, true},
    {36, 8, {Model::kNemoChonk, 1, "step/triggers", 0u, 0, 0}, {}, true},
    {36, 8, {Model::kNemoChonk, 1, "input_linear/joint", 0u, 0, 0}, {{"warps", 4}, {"rows", 4}, {"ctas", 72}, {"dense_cost", 80}, {"row_cost", 25}}, true},  // 135 registers, 5 warps, 2.0 blocks per SM; nothing with at most 64 registers was found
    {36, 8, {Model::kNemoChonk, 1, "output_and_up/joint", 0u, 0, 0}, {}, true},
    {36, 8, {Model::kNemoChonk, 1, "matrix/iqd", 21u, 262144, 3072}, {}, true},  // default: 124 registers, 8 warps, 6.0 blocks per SM; at most 64 registers: warps 8, split 1, rows 2, burst 0, loads_first 1, ctas 216, small 0, +16 us per step (+2.3% of this launch)
    {36, 8, {Model::kNemoChonk, 1, "input_linear_dense/joint", 0u, 0, 0}, {}, true},  // default: 135 registers, 6 warps, 2.0 blocks per SM; nothing with at most 64 registers was found
    {36, 8, {Model::kNemoChonk, 1, "down/joint", 0u, 0, 0}, {{"warps", 8}, {"rows", 4}, {"ctas", 36}, {"dense_cost", 80}, {"row_cost", 25}}, true},  // 135 registers, 9 warps, 0.9 blocks per SM; nothing with at most 64 registers was found
    {36, 8, {Model::kNemoChonk, 1, "input_sparse/joint", 0u, 0, 0}, {}, true},  // default: 135 registers, 6 warps, 2.0 blocks per SM; nothing with at most 64 registers was found
    {36, 8, {Model::kNemoChonk, 1, "experts_down/xl", 16u, 768, 4096}, {{"warps", 6}, {"rows", 4}, {"ctas", 72}}, true},  // 120 registers, 6 warps, 2.0 blocks per SM; at most 64 registers: warps 20, rows 2, ctas 36, +32 us per step (+8.2% of this launch)
    {36, 8, {Model::kNemoChonk, 1, "matrix/dense", 8u, 12288, 3072}, {{"warps", 16}, {"split", 1}, {"fat_rows", 1}, {"lane_rows", 2}, {"ahead", 2}}, true},  // 63 registers, 16 warps, 10.7 blocks per SM
    {36, 8, {Model::kNemoChonk, 1, "matrix/dense", 8u, 3072, 12288}, {{"warps", 8}, {"split", 8}, {"fat_rows", 1}, {"lane_rows", 1}, {"ahead", 1}}, true},  // 48 registers, 8 warps, 85.3 blocks per SM
    {36, 8, {Model::kNemoChonk, 1, "state/state", 0u, 0, 0}, {}, true},  // default: 107 registers, 9 warps, 0.7 blocks per SM; nothing with at most 64 registers was found
    {36, 8, {Model::kNemoChonk, 1, "matrix/iqd", 21u, 4096, 3072}, {}, true},  // default: 124 registers, 4 warps, 4.0 blocks per SM; at most 64 registers: warps 16, split 1, rows 2, burst 0, loads_first 0, ctas 36, small 1, +116 us per step (+51.5% of this launch)
    {36, 8, {Model::kNemoChonk, 1, "matrix/iqd", 18u, 4096, 3072}, {}, true},  // default: 98 registers, 4 warps, 4.0 blocks per SM; at most 64 registers: warps 16, split 1, rows 2, burst 0, loads_first 1, ctas 72, small 1, +14 us per step (+7.8% of this launch)
    {36, 8, {Model::kNemoChonk, 1, "sparse/search", 0u, 0, 0}, {}, true},
    {36, 8, {Model::kNemoChonk, 1, "sparse/selected", 0u, 0, 0}, {}, true},
    {36, 8, {Model::kNemoChonk, 1, "experts_down/xl", 17u, 768, 4096}, {{"warps", 4}, {"rows", 4}, {"ctas", 144}}, true},  // 118 registers, 4 warps, 4.0 blocks per SM; at most 64 registers: warps 20, rows 2, ctas 36, +9 us per step (+6.2% of this launch)
    {36, 8, {Model::kNemoChonk, 1, "experts_down/xl", 29u, 768, 4096}, {{"warps", 8}, {"rows", 4}, {"ctas", 72}}, true},  // 120 registers, 8 warps, 2.0 blocks per SM; at most 64 registers: warps 24, rows 2, ctas 36, +14 us per step (+9.5% of this launch)
    {36, 8, {Model::kNemoChonk, 1, "matrix/iqd", 21u, 3072, 1536}, {{"warps", 2}, {"split", 1}, {"rows", 2}, {"burst", 1}, {"loads_first", 1}, {"ctas", 72}, {"small", 0}}, true},  // 64 registers, 2 warps, 21.3 blocks per SM
    {36, 8, {Model::kNemoChonk, 1, "experts_down/xl", 19u, 768, 4096}, {{"warps", 16}, {"rows", 4}, {"ctas", 36}}, true},  // 112 registers, 16 warps, 1.0 blocks per SM; at most 64 registers: warps 32, rows 2, ctas 36, +12 us per step (+17.1% of this launch)
    {36, 8, {Model::kNemoChonk, 1, "matrix/iqd", 16u, 4096, 3072}, {{"warps", 8}, {"split", 1}, {"rows", 2}, {"burst", 0}, {"loads_first", 1}, {"ctas", 144}, {"small", 1}}, true},  // 61 registers, 8 warps, 4.0 blocks per SM
    {36, 8, {Model::kNemoChonk, 1, "matrix/iqd", 18u, 3072, 1536}, {}, true},
    {36, 8, {Model::kNemoChonk, 1, "matrix/iqd", 22u, 3072, 1536}, {{"warps", 8}, {"split", 1}, {"rows", 2}, {"burst", 1}, {"loads_first", 1}, {"ctas", 144}, {"small", 0}}, true},  // 54 registers, 8 warps, 5.3 blocks per SM
    {36, 8, {Model::kNemoChonk, 1, "tail/loop", 0u, 262144, 0}, {}, true},
    // RTX 5060 Ti 8 GB nemochonk M = 2
    {36, 8, {Model::kNemoChonk, 2, "step/stages", 0u, 0, 0}, {}, true},
    {36, 8, {Model::kNemoChonk, 2, "step/triggers", 0u, 0, 0}, {}, true},
    {36, 8, {Model::kNemoChonk, 2, "input_linear/joint", 0u, 0, 0}, {{"warps", 8}, {"rows", 4}, {"ctas", 36}, {"dense_cost", 80}, {"row_cost", 90}}, true},  // 168 registers, 9 warps, 1.0 blocks per SM; nothing with at most 64 registers was found
    {36, 8, {Model::kNemoChonk, 2, "input_linear_dense/joint", 0u, 0, 0}, {}, true},  // default: 168 registers, 9 warps, 1.0 blocks per SM; nothing with at most 64 registers was found
    {36, 8, {Model::kNemoChonk, 2, "matrix/iqm", 21u, 262144, 3072}, {}, true},  // default: 128 registers, 16 warps, 1.0 blocks per SM; at most 64 registers: warps 16, split 1, rows 1, burst 0, loads_first 0, ctas 72, small 1, cores 0, +774 us per step (+108.0% of this launch)
    {36, 8, {Model::kNemoChonk, 2, "down/joint", 0u, 0, 0}, {}, true},  // default: 168 registers, 6 warps, 1.9 blocks per SM; nothing with at most 64 registers was found
    {36, 8, {Model::kNemoChonk, 2, "experts_up/xl", 17u, 4096, 768}, {{"warps", 12}, {"rows", 4}, {"ctas", 36}}, true},  // 117 registers, 12 warps, 1.0 blocks per SM; at most 64 registers: warps 20, rows 2, ctas 36, +56 us per step (+8.7% of this launch)
    {36, 8, {Model::kNemoChonk, 2, "experts_down/xl", 16u, 768, 4096}, {{"warps", 16}, {"rows", 4}, {"ctas", 36}}, true},  // 120 registers, 16 warps, 1.0 blocks per SM; at most 64 registers: warps 24, rows 2, ctas 36, +89 us per step (+14.2% of this launch)
    {36, 8, {Model::kNemoChonk, 2, "input_sparse/joint", 0u, 0, 0}, {}, true},  // default: 96 registers, 9 warps, 1.8 blocks per SM; nothing with at most 64 registers was found
    {36, 8, {Model::kNemoChonk, 2, "sparse/search", 0u, 0, 0}, {{"scan_ctas", 18}, {"scan_warps", 32}, {"select_ctas", 5}}, true},  // 64 registers, 8 warps, 0.3 blocks per SM
    {36, 8, {Model::kNemoChonk, 2, "sparse/selected", 0u, 0, 0}, {}, true},
    {36, 8, {Model::kNemoChonk, 2, "experts_up/xl", 22u, 4096, 768}, {{"warps", 12}, {"rows", 4}, {"ctas", 36}}, true},  // 123 registers, 12 warps, 1.0 blocks per SM; at most 64 registers: warps 24, rows 1, ctas 36, +168 us per step (+46.6% of this launch)
    {36, 8, {Model::kNemoChonk, 2, "matrix/dense_m", 8u, 3072, 12288}, {{"warps", 16}, {"split", 1}, {"fat_rows", 4}, {"lane_rows", 1}, {"ahead", 1}, {"small", 0}}, true},  // 128 registers, 16 warps, 1.3 blocks per SM; at most 64 registers: warps 6, split 1, fat_rows 1, lane_rows 1, ahead 1, small 0, +31 us per step (+8.7% of this launch)
    {36, 8, {Model::kNemoChonk, 2, "state/state", 0u, 0, 0}, {}, true},  // default: 128 registers, 9 warps, 0.7 blocks per SM; nothing with at most 64 registers was found
    {36, 8, {Model::kNemoChonk, 2, "matrix/dense_m", 8u, 12288, 3072}, {}, true},
    {36, 8, {Model::kNemoChonk, 2, "matrix/iqm", 21u, 3072, 1536}, {{"warps", 6}, {"split", 1}, {"rows", 4}, {"burst", 0}, {"loads_first", 0}, {"ctas", 72}, {"small", 0}, {"cores", 0}}, true},  // 128 registers, 6 warps, 2.0 blocks per SM; at most 64 registers: warps 16, split 1, rows 1, burst 0, loads_first 1, ctas 72, small 1, cores 0, +112 us per step (+42.9% of this launch)
    {36, 8, {Model::kNemoChonk, 2, "matrix/iqm", 21u, 4096, 3072}, {}, true},  // default: 128 registers, 4 warps, 4.0 blocks per SM; at most 64 registers: warps 16, split 1, rows 1, burst 0, loads_first 1, ctas 72, small 1, cores 0, +140 us per step (+54.5% of this launch)
    {36, 8, {Model::kNemoChonk, 2, "matrix/dense_m", 8u, 3072, 4096}, {}, true},  // default: 128 registers, 2 warps, 5.3 blocks per SM; at most 64 registers: warps 16, split 1, fat_rows 1, lane_rows 4, ahead 1, small 0, +26 us per step (+10.7% of this launch)
    {36, 8, {Model::kNemoChonk, 2, "experts_down/xl", 17u, 768, 4096}, {{"warps", 8}, {"rows", 4}, {"ctas", 72}}, true},  // 118 registers, 8 warps, 2.0 blocks per SM; at most 64 registers: warps 24, rows 2, ctas 36, +30 us per step (+12.4% of this launch)
    {36, 8, {Model::kNemoChonk, 2, "experts_down/xl", 29u, 768, 4096}, {{"warps", 16}, {"rows", 4}, {"ctas", 36}}, true},  // 120 registers, 16 warps, 1.0 blocks per SM; at most 64 registers: warps 24, rows 2, ctas 36, +32 us per step (+13.7% of this launch)
    {36, 8, {Model::kNemoChonk, 2, "matrix/iqm", 18u, 4096, 3072}, {}, true},  // default: 122 registers, 4 warps, 4.0 blocks per SM; at most 64 registers: warps 16, split 1, rows 1, burst 0, loads_first 1, ctas 72, small 1, cores 0, +145 us per step (+72.2% of this launch)
    {36, 8, {Model::kNemoChonk, 2, "experts_up/xl", 16u, 4096, 768}, {{"warps", 12}, {"rows", 4}, {"ctas", 36}}, true},  // 112 registers, 12 warps, 1.0 blocks per SM; at most 64 registers: warps 24, rows 2, ctas 36, +24 us per step (+12.7% of this launch)
    {36, 8, {Model::kNemoChonk, 2, "experts_down/xl", 19u, 768, 4096}, {{"warps", 6}, {"rows", 4}, {"ctas", 72}}, true},  // 112 registers, 6 warps, 2.0 blocks per SM; at most 64 registers: warps 32, rows 2, ctas 36, +16 us per step (+13.6% of this launch)
    {36, 8, {Model::kNemoChonk, 2, "experts_up/xl", 29u, 4096, 768}, {{"warps", 12}, {"rows", 4}, {"ctas", 36}}, true},  // 120 registers, 12 warps, 1.0 blocks per SM; at most 64 registers: warps 20, rows 2, ctas 36, +17 us per step (+14.5% of this launch)
    {36, 8, {Model::kNemoChonk, 2, "matrix/iqm", 18u, 3072, 1536}, {}, true},  // default: 122 registers, 4 warps, 4.0 blocks per SM; at most 64 registers: warps 16, split 1, rows 1, burst 0, loads_first 1, ctas 72, small 1, cores 0, +34 us per step (+47.4% of this launch)
    {36, 8, {Model::kNemoChonk, 2, "experts_up/xl", 18u, 4096, 768}, {}, true},
    {36, 8, {Model::kNemoChonk, 2, "matrix/iqm", 16u, 4096, 3072}, {}, true},  // default: 118 registers, 4 warps, 4.0 blocks per SM; at most 64 registers: warps 16, split 1, rows 1, burst 0, loads_first 1, ctas 72, small 1, cores 0, +28 us per step (+99.7% of this launch)
    {36, 8, {Model::kNemoChonk, 2, "matrix/iqm", 22u, 3072, 1536}, {}, true},  // default: 128 registers, 4 warps, 4.0 blocks per SM; at most 64 registers: warps 16, split 1, rows 1, burst 0, loads_first 1, ctas 72, small 1, cores 0, +9 us per step (+44.9% of this launch)
    {36, 8, {Model::kNemoChonk, 2, "tail/loop", 0u, 262144, 0}, {}, true},
    // RTX 5060 Ti 8 GB nemochonk M = 3
    {36, 8, {Model::kNemoChonk, 3, "step/stages", 0u, 0, 0}, {{"stage_input", 1}, {"stage_output", 0}, {"stage_middle", 0}, {"stage_down", 1}, {"stage_small", 1}, {"stage_streams", 1}}, true},
    {36, 8, {Model::kNemoChonk, 3, "step/triggers", 0u, 0, 0}, {{"early", 0}}, true},
    {36, 8, {Model::kNemoChonk, 3, "input_linear/joint", 0u, 0, 0}, {}, true},  // default: 160 registers, 9 warps, 1.0 blocks per SM; nothing with at most 64 registers was found
    {36, 8, {Model::kNemoChonk, 3, "experts_up/xl", 17u, 4096, 768}, {{"warps", 6}, {"rows", 4}, {"ctas", 72}}, true},  // 117 registers, 6 warps, 2.0 blocks per SM; at most 64 registers: warps 20, rows 2, ctas 36, +62 us per step (+6.5% of this launch)
    {36, 8, {Model::kNemoChonk, 3, "experts_down/xl", 16u, 768, 4096}, {{"warps", 16}, {"rows", 4}, {"ctas", 36}}, true},  // 120 registers, 16 warps, 1.0 blocks per SM; at most 64 registers: warps 32, rows 2, ctas 36, +113 us per step (+12.4% of this launch)
    {36, 8, {Model::kNemoChonk, 3, "input_linear_dense/joint", 0u, 0, 0}, {}, true},  // default: 160 registers, 9 warps, 1.0 blocks per SM; nothing with at most 64 registers was found
    {36, 8, {Model::kNemoChonk, 3, "matrix/iqm", 21u, 262144, 3072}, {}, true},  // default: 128 registers, 16 warps, 1.0 blocks per SM; at most 64 registers: warps 8, split 2, rows 8, burst 0, loads_first 0, ctas 144, small 1, cores 1, +342 us per step (+40.3% of this launch)
    {36, 8, {Model::kNemoChonk, 3, "down/joint", 0u, 0, 0}, {}, true},  // default: 160 registers, 6 warps, 1.9 blocks per SM; nothing with at most 64 registers was found
    {36, 8, {Model::kNemoChonk, 3, "input_sparse/joint", 0u, 0, 0}, {}, true},  // default: 96 registers, 9 warps, 1.8 blocks per SM; nothing with at most 64 registers was found
    {36, 8, {Model::kNemoChonk, 3, "experts_up/xl", 22u, 4096, 768}, {{"warps", 6}, {"rows", 4}, {"ctas", 72}}, true},  // 123 registers, 6 warps, 2.0 blocks per SM; at most 64 registers: warps 16, rows 1, ctas 72, +242 us per step (+45.3% of this launch)
    {36, 8, {Model::kNemoChonk, 3, "sparse/search", 0u, 0, 0}, {}, true},
    {36, 8, {Model::kNemoChonk, 3, "sparse/selected", 0u, 0, 0}, {}, true},
    {36, 8, {Model::kNemoChonk, 3, "state/state", 0u, 0, 0}, {{"warps", 8}, {"rows_per_warp", 8}, {"lazy", 2}}, true},  // 155 registers, 9 warps, 0.7 blocks per SM; nothing with at most 64 registers was found
    {36, 8, {Model::kNemoChonk, 3, "matrix/dense_m", 8u, 3072, 12288}, {}, true},  // default: 165 registers, 2 warps, 10.7 blocks per SM; at most 64 registers: warps 12, split 1, fat_rows 1, lane_rows 2, ahead 1, small 0, +18 us per step (+5.0% of this launch)
    {36, 8, {Model::kNemoChonk, 3, "matrix/dense_m", 8u, 12288, 3072}, {}, true},  // default: 165 registers, 4 warps, 10.7 blocks per SM; at most 64 registers: warps 8, split 1, fat_rows 1, lane_rows 4, ahead 1, small 0, +32 us per step (+9.3% of this launch)
    {36, 8, {Model::kNemoChonk, 3, "experts_down/xl", 17u, 768, 4096}, {{"warps", 16}, {"rows", 4}, {"ctas", 36}}, true},  // 118 registers, 16 warps, 1.0 blocks per SM; at most 64 registers: warps 16, rows 2, ctas 72, +53 us per step (+15.7% of this launch)
    {36, 8, {Model::kNemoChonk, 3, "experts_down/xl", 29u, 768, 4096}, {{"warps", 16}, {"rows", 4}, {"ctas", 36}}, true},  // 120 registers, 16 warps, 1.0 blocks per SM; at most 64 registers: warps 32, rows 2, ctas 36, +36 us per step (+11.0% of this launch)
    {36, 8, {Model::kNemoChonk, 3, "matrix/iqm", 21u, 4096, 3072}, {}, true},  // default: 128 registers, 8 warps, 2.0 blocks per SM; at most 64 registers: warps 8, split 8, rows 8, burst 0, loads_first 0, ctas 144, small 1, cores 1, +129 us per step (+42.7% of this launch)
    {36, 8, {Model::kNemoChonk, 3, "experts_up/xl", 16u, 4096, 768}, {{"warps", 12}, {"rows", 4}, {"ctas", 36}}, true},  // 112 registers, 12 warps, 1.0 blocks per SM; at most 64 registers: warps 24, rows 2, ctas 36, +32 us per step (+11.0% of this launch)
    {36, 8, {Model::kNemoChonk, 3, "matrix/iqm", 21u, 3072, 1536}, {}, true},  // default: 128 registers, 4 warps, 5.3 blocks per SM; at most 64 registers: warps 8, split 4, rows 8, burst 0, loads_first 0, ctas 144, small 1, cores 1, +48 us per step (+17.1% of this launch)
    {36, 8, {Model::kNemoChonk, 3, "matrix/dense_m", 8u, 3072, 4096}, {}, true},  // default: 165 registers, 8 warps, 1.3 blocks per SM; at most 64 registers: warps 1, split 1, fat_rows 1, lane_rows 4, ahead 1, small 0, +60 us per step (+22.0% of this launch)
    {36, 8, {Model::kNemoChonk, 3, "matrix/iqm", 18u, 4096, 3072}, {}, true},  // default: 128 registers, 8 warps, 2.0 blocks per SM; at most 64 registers: warps 8, split 8, rows 8, burst 0, loads_first 0, ctas 144, small 1, cores 1, +90 us per step (+36.9% of this launch)
    {36, 8, {Model::kNemoChonk, 3, "experts_up/xl", 29u, 4096, 768}, {{"warps", 16}, {"rows", 4}, {"ctas", 36}}, true},  // 120 registers, 16 warps, 1.0 blocks per SM; at most 64 registers: warps 32, rows 2, ctas 36, +26 us per step (+14.5% of this launch)
    {36, 8, {Model::kNemoChonk, 3, "experts_down/xl", 19u, 768, 4096}, {{"warps", 16}, {"rows", 4}, {"ctas", 36}}, true},  // 112 registers, 16 warps, 1.0 blocks per SM; at most 64 registers: warps 24, rows 2, ctas 36, +37 us per step (+21.1% of this launch)
    {36, 8, {Model::kNemoChonk, 3, "experts_up/xl", 18u, 4096, 768}, {}, true},
    {36, 8, {Model::kNemoChonk, 3, "matrix/iqm", 18u, 3072, 1536}, {}, true},  // default: 128 registers, 4 warps, 5.3 blocks per SM; at most 64 registers: warps 8, split 4, rows 8, burst 0, loads_first 1, ctas 144, small 1, cores 1, +17 us per step (+20.3% of this launch)
    {36, 8, {Model::kNemoChonk, 3, "matrix/iqm", 16u, 4096, 3072}, {}, true},  // default: 128 registers, 4 warps, 4.0 blocks per SM; at most 64 registers: warps 8, split 8, rows 8, burst 0, loads_first 1, ctas 144, small 1, cores 1, +22 us per step (+66.5% of this launch)
    {36, 8, {Model::kNemoChonk, 3, "matrix/iqm", 22u, 3072, 1536}, {}, true},  // default: 128 registers, 4 warps, 5.3 blocks per SM; at most 64 registers: warps 4, split 2, rows 8, burst 0, loads_first 0, ctas 72, small 1, cores 1, +6 us per step (+26.4% of this launch)
    {36, 8, {Model::kNemoChonk, 3, "tail/loop", 0u, 262144, 0}, {}, true},
    // RTX 5060 qwen4 M = 1
    {30, 8, {Model::kQwen4, 1, "reads/reads", 0u, 0, 0}, {{"down_warps", 16}, {"down_rows", 4}, {"up_rows", 2}}},  // 96 registers, 16 warps, 1.3 blocks per SM; nothing with at most 64 registers was found
    {30, 8, {Model::kQwen4, 1, "matrix/choice", 14u, 248320, 2048}, {}},
    {30, 8, {Model::kQwen4, 1, "matrix/dense", 14u, 248320, 2048}, {}},
    {30, 8, {Model::kQwen4, 1, "matrix/choice", 13u, 12288, 2048}, {}},
    {30, 8, {Model::kQwen4, 1, "matrix/q5k", 13u, 12288, 2048}, {{"warps", 8}, {"split", 1}, {"rows", 4}, {"batch", 1}, {"groups", 1}, {"small", 0}}},  // 128 registers, 8 warps, 12.8 blocks per SM; at most 64 registers: warps 8, split 1, rows 1, batch 1, groups 1, small 0, +20 us per step (+4.0% of this launch)
    {30, 8, {Model::kQwen4, 1, "experts_down/xl", 6u, 2048, 512}, {{"warps", 6}, {"rows", 4}, {"ctas", 60}}},  // 128 registers, 6 warps, 2.0 blocks per SM; at most 64 registers: warps 16, rows 1, ctas 60, +143 us per step (+28.2% of this launch)
    {30, 8, {Model::kQwen4, 1, "experts_up/xl", 6u, 1024, 2048}, {{"warps", 6}, {"rows", 4}, {"ctas", 60}}},  // 128 registers, 6 warps, 2.0 blocks per SM; at most 64 registers: warps 16, rows 1, ctas 60, +133 us per step (+32.6% of this launch)
    {30, 8, {Model::kQwen4, 1, "state/state", 0u, 0, 0}, {{"warps", 8}, {"rows_per_warp", 8}, {"lazy", 8}}},  // 95 registers, 9 warps, 2.1 blocks per SM; nothing with at most 64 registers was found
    {30, 8, {Model::kQwen4, 1, "matrix/choice", 13u, 2048, 4096}, {}},
    {30, 8, {Model::kQwen4, 1, "matrix/q5k", 13u, 2048, 4096}, {}},  // default: 78 registers, 8 warps, 4.3 blocks per SM; at most 64 registers: warps 6, split 2, rows 1, batch 1, groups 1, small 0, +41 us per step (+13.6% of this launch)
    {30, 8, {Model::kQwen4, 1, "matrix/choice", 23u, 12288, 2048}, {}},
    {30, 8, {Model::kQwen4, 1, "matrix/iqd", 23u, 12288, 2048}, {{"warps", 2}, {"split", 1}, {"rows", 2}, {"burst", 1}, {"loads_first", 0}, {"ctas", 60}, {"small", 0}}},  // 60 registers, 2 warps, 102.4 blocks per SM
    {30, 8, {Model::kQwen4, 1, "sparse/search", 0u, 0, 0}, {}},
    {30, 8, {Model::kQwen4, 1, "sparse/selected", 0u, 0, 0}, {}},
    {30, 8, {Model::kQwen4, 1, "matrix/choice", 12u, 12288, 2048}, {}},
    {30, 8, {Model::kQwen4, 1, "matrix/q5k", 12u, 12288, 2048}, {}},  // default: 64 registers, 2 warps, 102.4 blocks per SM
    {30, 8, {Model::kQwen4, 1, "matrix/dense", 30u, 1664, 2048}, {}},
    {30, 8, {Model::kQwen4, 1, "experts_up/xl", 4u, 1024, 2048}, {{"warps", 12}, {"rows", 4}, {"ctas", 30}}},  // 126 registers, 12 warps, 1.0 blocks per SM; at most 64 registers: warps 16, rows 1, ctas 60, +76 us per step (+45.9% of this launch)
    {30, 8, {Model::kQwen4, 1, "matrix/choice", 14u, 2048, 4096}, {}},
    {30, 8, {Model::kQwen4, 1, "matrix/dense", 14u, 2048, 4096}, {}},  // default: 165 registers, 4 warps, 4.3 blocks per SM; nothing with at most 64 registers was found
    {30, 8, {Model::kQwen4, 1, "matrix/choice", 23u, 8192, 2048}, {}},
    {30, 8, {Model::kQwen4, 1, "matrix/iqd", 23u, 8192, 2048}, {{"warps", 16}, {"split", 1}, {"rows", 2}, {"burst", 0}, {"loads_first", 0}, {"ctas", 90}, {"small", 0}}},  // 64 registers, 16 warps, 3.0 blocks per SM
    {30, 8, {Model::kQwen4, 1, "matrix/choice", 12u, 2048, 4096}, {}},
    {30, 8, {Model::kQwen4, 1, "matrix/q5k", 12u, 2048, 4096}, {{"warps", 8}, {"split", 1}, {"rows", 4}, {"batch", 1}, {"groups", 1}, {"small", 0}}},  // 115 registers, 8 warps, 2.1 blocks per SM; at most 64 registers: warps 8, split 1, rows 2, batch 1, groups 1, small 0, +14 us per step (+15.1% of this launch)
    {30, 8, {Model::kQwen4, 1, "ngram/dense", 30u, 10240, 2048}, {}},
    {30, 8, {Model::kQwen4, 1, "experts_up/xl", 2u, 1024, 2048}, {{"warps", 16}, {"rows", 4}, {"ctas", 30}}},  // 120 registers, 16 warps, 1.0 blocks per SM; at most 64 registers: warps 32, rows 2, ctas 30, +13 us per step (+15.0% of this launch)
    {30, 8, {Model::kQwen4, 1, "matrix/choice", 13u, 8192, 2048}, {}},
    {30, 8, {Model::kQwen4, 1, "matrix/q5k", 13u, 8192, 2048}, {}},
    {30, 8, {Model::kQwen4, 1, "experts_up/xl", 3u, 1024, 2048}, {{"warps", 12}, {"rows", 4}, {"ctas", 30}}},  // 118 registers, 12 warps, 1.0 blocks per SM; at most 64 registers: warps 24, rows 2, ctas 30, +14 us per step (+20.3% of this launch)
    {30, 8, {Model::kQwen4, 1, "experts_up/xl", 5u, 1024, 2048}, {{"warps", 6}, {"rows", 4}, {"ctas", 60}}},  // 126 registers, 6 warps, 2.0 blocks per SM; at most 64 registers: warps 20, rows 2, ctas 30, +3 us per step (+4.5% of this launch)
    {30, 8, {Model::kQwen4, 1, "experts_down/xl", 5u, 2048, 512}, {}},
    {30, 8, {Model::kQwen4, 1, "experts_down/xl", 4u, 2048, 512}, {}},  // default: 72 registers, 12 warps, 2.0 blocks per SM; at most 64 registers: warps 16, rows 1, ctas 60, +19 us per step (+32.9% of this launch)
    {30, 8, {Model::kQwen4, 1, "matrix/choice", 23u, 2048, 4096}, {}},
    {30, 8, {Model::kQwen4, 1, "matrix/iqd", 23u, 2048, 4096}, {}},  // default: 92 registers, 8 warps, 4.3 blocks per SM; at most 64 registers: warps 2, split 2, rows 2, burst 0, loads_first 0, ctas 240, small 1, +14 us per step (+27.6% of this launch)
    {30, 8, {Model::kQwen4, 1, "matrix/choice", 12u, 8192, 2048}, {}},
    {30, 8, {Model::kQwen4, 1, "matrix/q5k", 12u, 8192, 2048}, {{"warps", 3}, {"split", 1}, {"rows", 2}, {"batch", 1}, {"groups", 1}, {"small", 0}}},  // 64 registers, 3 warps, 45.5 blocks per SM
    {30, 8, {Model::kQwen4, 1, "last_read/reads", 0u, 0, 0}, {}},  // default: 123 registers, 8 warps, 2.1 blocks per SM; nothing with at most 64 registers was found
    {30, 8, {Model::kQwen4, 1, "experts_up/xl", 1u, 1024, 2048}, {}},
    {30, 8, {Model::kQwen4, 1, "experts_down/xl", 2u, 2048, 512}, {}},
    {30, 8, {Model::kQwen4, 1, "experts_down/xl", 3u, 2048, 512}, {}},
    {30, 8, {Model::kQwen4, 1, "tail/loop", 0u, 248320, 0}, {}},
    // RTX 5060 qwen4 M = 4
    {30, 8, {Model::kQwen4, 4, "reads/reads", 0u, 0, 0}, {{"down_warps", 12}, {"down_rows", 4}, {"up_rows", 2}}},  // 167 registers, 12 warps, 1.6 blocks per SM; nothing with at most 64 registers was found
    {30, 8, {Model::kQwen4, 4, "experts_up/xl", 6u, 1024, 2048}, {{"warps", 16}, {"rows", 4}, {"ctas", 30}}},  // 128 registers, 16 warps, 1.0 blocks per SM; at most 64 registers: warps 16, rows 1, ctas 60, +678 us per step (+46.8% of this launch)
    {30, 8, {Model::kQwen4, 4, "experts_down/xl", 6u, 2048, 512}, {{"warps", 16}, {"rows", 4}, {"ctas", 30}}},  // 128 registers, 16 warps, 1.0 blocks per SM; at most 64 registers: warps 16, rows 1, ctas 60, +668 us per step (+46.1% of this launch)
    {30, 8, {Model::kQwen4, 4, "matrix/choice", 14u, 248320, 2048}, {}},
    {30, 8, {Model::kQwen4, 4, "matrix/dense", 14u, 248320, 2048}, {}},  // default: 128 registers, 2 warps, 1034.7 blocks per SM; nothing with at most 64 registers was found
    {30, 8, {Model::kQwen4, 4, "matrix/choice", 13u, 12288, 2048}, {}},
    {30, 8, {Model::kQwen4, 4, "matrix/mma16", 13u, 12288, 2048}, {}},  // default: 125 registers, 4 warps, 12.8 blocks per SM; at most 64 registers: warps 8, split 8, groups 1, burst 1, loads_first 0, small 1, +76 us per step (+12.5% of this launch)
    {30, 8, {Model::kQwen4, 4, "experts_up/xl", 4u, 1024, 2048}, {{"warps", 16}, {"rows", 4}, {"ctas", 30}}},  // 126 registers, 16 warps, 1.0 blocks per SM; at most 64 registers: warps 16, rows 1, ctas 60, +350 us per step (+63.8% of this launch)
    {30, 8, {Model::kQwen4, 4, "state/state", 0u, 0, 0}, {}},  // default: 167 registers, 9 warps, 1.1 blocks per SM; nothing with at most 64 registers was found
    {30, 8, {Model::kQwen4, 4, "sparse/search", 0u, 0, 0}, {{"scan_ctas", 15}, {"scan_warps", 32}, {"select_ctas", 1}}},  // 64 registers, 8 warps, 0.1 blocks per SM
    {30, 8, {Model::kQwen4, 4, "sparse/selected", 0u, 0, 0}, {}},
    {30, 8, {Model::kQwen4, 4, "matrix/choice", 23u, 12288, 2048}, {{"kernel", 2}}},
    {30, 8, {Model::kQwen4, 4, "matrix/choice", 13u, 2048, 4096}, {}},
    {30, 8, {Model::kQwen4, 4, "matrix/mma16", 13u, 2048, 4096}, {}},  // default: 125 registers, 8 warps, 4.3 blocks per SM; at most 64 registers: warps 8, split 1, groups 1, burst 0, loads_first 0, small 1, +280 us per step (+65.4% of this launch)
    {30, 8, {Model::kQwen4, 4, "matrix/mma16", 23u, 12288, 2048}, {{"warps", 4}, {"split", 2}, {"groups", 1}, {"burst", 0}, {"loads_first", 1}, {"small", 0}}},  // 100 registers, 4 warps, 12.8 blocks per SM; at most 64 registers: warps 8, split 8, groups 1, burst 1, loads_first 0, small 1, +67 us per step (+15.9% of this launch)
    {30, 8, {Model::kQwen4, 4, "experts_up/xl", 2u, 1024, 2048}, {{"warps", 16}, {"rows", 4}, {"ctas", 30}}},  // 120 registers, 16 warps, 1.0 blocks per SM; at most 64 registers: warps 32, rows 2, ctas 30, +57 us per step (+19.6% of this launch)
    {30, 8, {Model::kQwen4, 4, "matrix/choice", 12u, 12288, 2048}, {}},
    {30, 8, {Model::kQwen4, 4, "matrix/mma16", 12u, 12288, 2048}, {{"warps", 8}, {"split", 8}, {"groups", 1}, {"burst", 1}, {"loads_first", 0}, {"small", 1}}},  // 54 registers, 8 warps, 25.6 blocks per SM
    {30, 8, {Model::kQwen4, 4, "experts_up/xl", 3u, 1024, 2048}, {{"warps", 16}, {"rows", 4}, {"ctas", 30}}},  // 118 registers, 16 warps, 1.0 blocks per SM; at most 64 registers: warps 24, rows 2, ctas 30, +50 us per step (+20.2% of this launch)
    {30, 8, {Model::kQwen4, 4, "experts_up/xl", 5u, 1024, 2048}, {{"warps", 16}, {"rows", 4}, {"ctas", 30}}},  // 126 registers, 16 warps, 1.0 blocks per SM; at most 64 registers: warps 24, rows 2, ctas 30, +30 us per step (+12.1% of this launch)
    {30, 8, {Model::kQwen4, 4, "matrix/choice", 23u, 8192, 2048}, {{"kernel", 0}}},
    {30, 8, {Model::kQwen4, 4, "matrix/choice", 14u, 2048, 4096}, {}},
    {30, 8, {Model::kQwen4, 4, "matrix/dense", 14u, 2048, 4096}, {{"warps", 4}, {"split", 2}, {"fat_rows", 2}, {"lane_rows", 2}, {"ahead", 2}}},  // 168 registers, 4 warps, 8.5 blocks per SM; nothing with at most 64 registers was found
    {30, 8, {Model::kQwen4, 4, "experts_down/xl", 5u, 2048, 512}, {{"warps", 16}, {"rows", 4}, {"ctas", 30}}},  // 127 registers, 16 warps, 1.0 blocks per SM; at most 64 registers: warps 32, rows 2, ctas 30, +33 us per step (+15.8% of this launch)
    {30, 8, {Model::kQwen4, 4, "matrix/dense", 30u, 1664, 2048}, {}},  // default: 116 registers, 4 warps, 3.5 blocks per SM; nothing with at most 64 registers was found
    {30, 8, {Model::kQwen4, 4, "experts_down/xl", 4u, 2048, 512}, {{"warps", 16}, {"rows", 4}, {"ctas", 30}}},  // 126 registers, 16 warps, 1.0 blocks per SM; at most 64 registers: warps 16, rows 1, ctas 60, +102 us per step (+59.5% of this launch)
    {30, 8, {Model::kQwen4, 4, "matrix/dense", 23u, 8192, 2048}, {}},  // default: 128 registers, 8 warps, 8.5 blocks per SM; nothing with at most 64 registers was found
    {30, 8, {Model::kQwen4, 4, "matrix/choice", 12u, 2048, 4096}, {}},
    {30, 8, {Model::kQwen4, 4, "matrix/mma16", 12u, 2048, 4096}, {}},  // default: 98 registers, 8 warps, 2.1 blocks per SM; at most 64 registers: warps 8, split 1, groups 1, burst 0, loads_first 0, small 1, +73 us per step (+47.5% of this launch)
    {30, 8, {Model::kQwen4, 4, "ngram/dense", 30u, 10240, 2048}, {}},  // default: 66 registers, 4 warps, 170.7 blocks per SM; at most 64 registers: warps 4, split 4, fat_rows 1, lane_rows 1, ahead 1, +26 us per step (+25.6% of this launch)
    {30, 8, {Model::kQwen4, 4, "matrix/choice", 13u, 8192, 2048}, {}},
    {30, 8, {Model::kQwen4, 4, "matrix/mma16", 13u, 8192, 2048}, {{"warps", 8}, {"split", 8}, {"groups", 1}, {"burst", 1}, {"loads_first", 0}, {"small", 1}}},  // 62 registers, 8 warps, 17.1 blocks per SM
    {30, 8, {Model::kQwen4, 4, "matrix/choice", 23u, 2048, 4096}, {}},
    {30, 8, {Model::kQwen4, 4, "matrix/dense", 23u, 2048, 4096}, {}},  // default: 128 registers, 4 warps, 4.3 blocks per SM; nothing with at most 64 registers was found
    {30, 8, {Model::kQwen4, 4, "experts_up/xl", 1u, 1024, 2048}, {}},
    {30, 8, {Model::kQwen4, 4, "experts_down/xl", 3u, 2048, 512}, {}},
    {30, 8, {Model::kQwen4, 4, "experts_down/xl", 2u, 2048, 512}, {}},
    {30, 8, {Model::kQwen4, 4, "last_read/reads", 0u, 0, 0}, {}},  // default: 168 registers, 8 warps, 2.1 blocks per SM; nothing with at most 64 registers was found
    {30, 8, {Model::kQwen4, 4, "matrix/choice", 12u, 8192, 2048}, {}},
    {30, 8, {Model::kQwen4, 4, "matrix/mma16", 12u, 8192, 2048}, {{"warps", 8}, {"split", 8}, {"groups", 1}, {"burst", 1}, {"loads_first", 0}, {"small", 1}}},  // 54 registers, 8 warps, 17.1 blocks per SM
    {30, 8, {Model::kQwen4, 4, "tail/loop", 0u, 248320, 0}, {}},
    // RTX 5060 nemochonk M = 1
    {30, 8, {Model::kNemoChonk, 1, "step/stages", 0u, 0, 0}, {{"stage_input", 1}, {"stage_output", 0}, {"stage_middle", 0}, {"stage_down", 0}, {"stage_small", 1}, {"stage_streams", 1}}},
    {30, 8, {Model::kNemoChonk, 1, "step/triggers", 0u, 0, 0}, {}},
    {30, 8, {Model::kNemoChonk, 1, "input_linear/joint", 0u, 0, 0}, {}},  // default: 135 registers, 6 warps, 2.0 blocks per SM; nothing with at most 64 registers was found
    {30, 8, {Model::kNemoChonk, 1, "matrix/iqd", 21u, 262144, 3072}, {{"warps", 16}, {"split", 1}, {"rows", 4}, {"burst", 0}, {"loads_first", 1}, {"ctas", 30}, {"small", 0}}},  // 124 registers, 16 warps, 1.0 blocks per SM; at most 64 registers: warps 16, split 1, rows 2, burst 0, loads_first 0, ctas 60, small 1, +147 us per step (+20.0% of this launch)
    {30, 8, {Model::kNemoChonk, 1, "input_linear_dense/joint", 0u, 0, 0}, {{"warps", 4}, {"rows", 4}, {"ctas", 60}, {"dense_cost", 80}, {"row_cost", 25}}},  // 135 registers, 5 warps, 2.0 blocks per SM; nothing with at most 64 registers was found
    {30, 8, {Model::kNemoChonk, 1, "input_sparse/joint", 0u, 0, 0}, {}},  // default: 135 registers, 6 warps, 2.0 blocks per SM; nothing with at most 64 registers was found
    {30, 8, {Model::kNemoChonk, 1, "experts_down/xl", 16u, 768, 4096}, {{"warps", 16}, {"rows", 4}, {"ctas", 30}}},  // 120 registers, 16 warps, 1.0 blocks per SM; at most 64 registers: warps 24, rows 2, ctas 30, +71 us per step (+17.3% of this launch)
    {30, 8, {Model::kNemoChonk, 1, "experts_up/xl", 17u, 4096, 768}, {{"warps", 8}, {"rows", 4}, {"ctas", 60}}},  // 117 registers, 8 warps, 2.0 blocks per SM; at most 64 registers: warps 12, rows 2, ctas 60, +39 us per step (+9.7% of this launch)
    {30, 8, {Model::kNemoChonk, 1, "matrix/dense", 8u, 12288, 3072}, {{"warps", 16}, {"split", 1}, {"fat_rows", 1}, {"lane_rows", 2}, {"ahead", 2}}},  // 63 registers, 16 warps, 12.8 blocks per SM
    {30, 8, {Model::kNemoChonk, 1, "matrix/dense", 8u, 3072, 12288}, {}},  // default: 71 registers, 8 warps, 51.2 blocks per SM; at most 64 registers: warps 8, split 8, fat_rows 1, lane_rows 1, ahead 1, +9 us per step (+2.6% of this launch)
    {30, 8, {Model::kNemoChonk, 1, "matrix/iqd", 21u, 3072, 4096}, {{"warps", 8}, {"split", 1}, {"rows", 4}, {"burst", 0}, {"loads_first", 1}, {"ctas", 60}, {"small", 0}}},  // 124 registers, 8 warps, 2.0 blocks per SM; at most 64 registers: warps 8, split 1, rows 2, burst 0, loads_first 1, ctas 120, small 1, +34 us per step (+10.6% of this launch)
    {30, 8, {Model::kNemoChonk, 1, "state/state", 0u, 0, 0}, {}},  // default: 107 registers, 9 warps, 0.8 blocks per SM; nothing with at most 64 registers was found
    {30, 8, {Model::kNemoChonk, 1, "matrix/dense", 8u, 3072, 768}, {}},  // default: 71 registers, 8 warps, 3.2 blocks per SM; at most 64 registers: warps 8, split 2, fat_rows 1, lane_rows 4, ahead 1, +21 us per step (+8.1% of this launch)
    {30, 8, {Model::kNemoChonk, 1, "matrix/dense", 8u, 3072, 4096}, {{"warps", 4}, {"split", 1}, {"fat_rows", 1}, {"lane_rows", 2}, {"ahead", 2}}},  // 63 registers, 4 warps, 12.8 blocks per SM
    {30, 8, {Model::kNemoChonk, 1, "matrix/iqd", 21u, 4096, 3072}, {}},  // default: 124 registers, 4 warps, 4.0 blocks per SM; at most 64 registers: warps 8, split 1, rows 1, burst 1, loads_first 1, ctas 120, small 0, +152 us per step (+64.8% of this launch)
    {30, 8, {Model::kNemoChonk, 1, "matrix/iqd", 21u, 3072, 1536}, {}},  // default: 124 registers, 8 warps, 2.0 blocks per SM; at most 64 registers: warps 8, split 1, rows 2, burst 0, loads_first 0, ctas 120, small 1, +9 us per step (+4.0% of this launch)
    {30, 8, {Model::kNemoChonk, 1, "experts_up/xl", 22u, 4096, 768}, {{"warps", 6}, {"rows", 4}, {"ctas", 60}}},  // 123 registers, 6 warps, 2.0 blocks per SM; at most 64 registers: warps 20, rows 1, ctas 30, +118 us per step (+53.8% of this launch)
    {30, 8, {Model::kNemoChonk, 1, "matrix/iqd", 18u, 4096, 3072}, {}},  // default: 98 registers, 4 warps, 4.0 blocks per SM; at most 64 registers: warps 12, split 1, rows 2, burst 0, loads_first 1, ctas 60, small 1, +16 us per step (+8.4% of this launch)
    {30, 8, {Model::kNemoChonk, 1, "sparse/search", 0u, 0, 0}, {}},
    {30, 8, {Model::kNemoChonk, 1, "sparse/selected", 0u, 0, 0}, {}},
    {30, 8, {Model::kNemoChonk, 1, "experts_down/xl", 29u, 768, 4096}, {{"warps", 8}, {"rows", 4}, {"ctas", 60}}},  // 120 registers, 8 warps, 2.0 blocks per SM; at most 64 registers: warps 32, rows 2, ctas 30, +19 us per step (+11.8% of this launch)
    {30, 8, {Model::kNemoChonk, 1, "experts_down/xl", 17u, 768, 4096}, {{"warps", 16}, {"rows", 4}, {"ctas", 30}}},  // 118 registers, 16 warps, 1.0 blocks per SM; at most 64 registers: warps 32, rows 2, ctas 30, +20 us per step (+12.8% of this launch)
    {30, 8, {Model::kNemoChonk, 1, "matrix/iqd", 18u, 3072, 4096}, {}},  // default: 98 registers, 4 warps, 4.0 blocks per SM; at most 64 registers: warps 8, split 1, rows 2, burst 0, loads_first 1, ctas 120, small 1, +13 us per step (+10.5% of this launch)
    {30, 8, {Model::kNemoChonk, 1, "experts_up/xl", 16u, 4096, 768}, {{"warps", 6}, {"rows", 4}, {"ctas", 60}}},  // 112 registers, 6 warps, 2.0 blocks per SM; at most 64 registers: warps 12, rows 2, ctas 60, +17 us per step (+14.5% of this launch)
    {30, 8, {Model::kNemoChonk, 1, "experts_down/xl", 19u, 768, 4096}, {{"warps", 8}, {"rows", 4}, {"ctas", 60}}},  // 112 registers, 8 warps, 2.0 blocks per SM; at most 64 registers: warps 24, rows 2, ctas 30, +15 us per step (+18.7% of this launch)
    {30, 8, {Model::kNemoChonk, 1, "experts_up/xl", 29u, 4096, 768}, {{"warps", 16}, {"rows", 4}, {"ctas", 30}}},  // 120 registers, 16 warps, 1.0 blocks per SM; at most 64 registers: warps 24, rows 2, ctas 30, +10 us per step (+13.0% of this launch)
    {30, 8, {Model::kNemoChonk, 1, "matrix/iqd", 18u, 3072, 1536}, {{"warps", 8}, {"split", 1}, {"rows", 4}, {"burst", 0}, {"loads_first", 0}, {"ctas", 60}, {"small", 0}}},  // 98 registers, 8 warps, 2.0 blocks per SM; at most 64 registers: warps 3, split 1, rows 2, burst 1, loads_first 0, ctas 480, small 0, +5 us per step (+6.4% of this launch)
    {30, 8, {Model::kNemoChonk, 1, "experts_up/xl", 18u, 4096, 768}, {}},
    {30, 8, {Model::kNemoChonk, 1, "matrix/iqd", 16u, 4096, 3072}, {}},  // default: 76 registers, 4 warps, 6.0 blocks per SM; at most 64 registers: warps 8, split 1, rows 2, burst 0, loads_first 1, ctas 120, small 1, +2 us per step (+5.8% of this launch)
    {30, 8, {Model::kNemoChonk, 1, "matrix/iqd", 22u, 3072, 1536}, {}},  // default: 97 registers, 8 warps, 3.2 blocks per SM; at most 64 registers: warps 12, split 1, rows 2, burst 0, loads_first 1, ctas 120, small 1, +3 us per step (+13.9% of this launch)
    {30, 8, {Model::kNemoChonk, 1, "matrix/iqd", 17u, 3072, 4096}, {}},  // default: 85 registers, 8 warps, 3.2 blocks per SM; at most 64 registers: warps 8, split 1, rows 2, burst 0, loads_first 1, ctas 120, small 0, +1 us per step (+7.0% of this launch)
    {30, 8, {Model::kNemoChonk, 1, "matrix/iqd", 22u, 3072, 4096}, {}},  // default: 97 registers, 8 warps, 2.0 blocks per SM; at most 64 registers: warps 4, split 1, rows 2, burst 0, loads_first 1, ctas 120, small 1, +6 us per step (+45.7% of this launch)
    {30, 8, {Model::kNemoChonk, 1, "tail/loop", 0u, 262144, 0}, {}},
    // RTX 5060 nemochonk M = 2
    {30, 8, {Model::kNemoChonk, 2, "step/stages", 0u, 0, 0}, {{"stage_input", 1}, {"stage_output", 0}, {"stage_middle", 0}, {"stage_down", 0}, {"stage_small", 1}, {"stage_streams", 1}}},
    {30, 8, {Model::kNemoChonk, 2, "step/triggers", 0u, 0, 0}, {{"early", 0}}},
    {30, 8, {Model::kNemoChonk, 2, "input_linear/joint", 0u, 0, 0}, {}},  // default: 168 registers, 9 warps, 1.0 blocks per SM; nothing with at most 64 registers was found
    {30, 8, {Model::kNemoChonk, 2, "input_linear_dense/joint", 0u, 0, 0}, {}},  // default: 168 registers, 9 warps, 1.0 blocks per SM; nothing with at most 64 registers was found
    {30, 8, {Model::kNemoChonk, 2, "matrix/iqm", 21u, 262144, 3072}, {}},  // default: 128 registers, 16 warps, 1.0 blocks per SM; at most 64 registers: warps 16, split 1, rows 1, burst 0, loads_first 0, ctas 60, small 1, cores 0, +930 us per step (+109.2% of this launch)
    {30, 8, {Model::kNemoChonk, 2, "experts_up/xl", 17u, 4096, 768}, {{"warps", 12}, {"rows", 4}, {"ctas", 30}}},  // 117 registers, 12 warps, 1.0 blocks per SM; at most 64 registers: warps 24, rows 2, ctas 30, +84 us per step (+11.5% of this launch)
    {30, 8, {Model::kNemoChonk, 2, "experts_down/xl", 16u, 768, 4096}, {{"warps", 16}, {"rows", 4}, {"ctas", 30}}},  // 120 registers, 16 warps, 1.0 blocks per SM; at most 64 registers: warps 32, rows 2, ctas 30, +136 us per step (+19.2% of this launch)
    {30, 8, {Model::kNemoChonk, 2, "input_sparse/joint", 0u, 0, 0}, {{"warps", 8}, {"rows", 4}, {"ctas", 60}, {"dense_cost", 80}, {"row_cost", 60}}},  // 168 registers, 9 warps, 1.9 blocks per SM; nothing with at most 64 registers was found
    {30, 8, {Model::kNemoChonk, 2, "sparse/search", 0u, 0, 0}, {}},
    {30, 8, {Model::kNemoChonk, 2, "sparse/selected", 0u, 0, 0}, {}},
    {30, 8, {Model::kNemoChonk, 2, "experts_up/xl", 22u, 4096, 768}, {{"warps", 12}, {"rows", 4}, {"ctas", 30}}},  // 123 registers, 12 warps, 1.0 blocks per SM; at most 64 registers: warps 20, rows 1, ctas 30, +226 us per step (+55.5% of this launch)
    {30, 8, {Model::kNemoChonk, 2, "matrix/dense_m", 8u, 12288, 3072}, {{"warps", 8}, {"split", 1}, {"fat_rows", 1}, {"lane_rows", 2}, {"ahead", 1}, {"small", 0}}},  // 56 registers, 8 warps, 25.6 blocks per SM
    {30, 8, {Model::kNemoChonk, 2, "state/state", 0u, 0, 0}, {}},  // default: 128 registers, 9 warps, 0.8 blocks per SM; nothing with at most 64 registers was found
    {30, 8, {Model::kNemoChonk, 2, "matrix/dense_m", 8u, 3072, 12288}, {}},
    {30, 8, {Model::kNemoChonk, 2, "matrix/iqm", 21u, 3072, 4096}, {}},  // default: 128 registers, 4 warps, 4.0 blocks per SM; at most 64 registers: warps 16, split 1, rows 1, burst 0, loads_first 1, ctas 60, small 1, cores 0, +249 us per step (+73.1% of this launch)
    {30, 8, {Model::kNemoChonk, 2, "matrix/iqm", 21u, 3072, 1536}, {}},  // default: 128 registers, 8 warps, 2.0 blocks per SM; at most 64 registers: warps 16, split 1, rows 1, burst 0, loads_first 1, ctas 60, small 1, cores 0, +133 us per step (+48.2% of this launch)
    {30, 8, {Model::kNemoChonk, 2, "matrix/iqm", 21u, 4096, 3072}, {}},  // default: 128 registers, 4 warps, 4.0 blocks per SM; at most 64 registers: warps 16, split 1, rows 1, burst 0, loads_first 1, ctas 60, small 1, cores 0, +194 us per step (+71.1% of this launch)
    {30, 8, {Model::kNemoChonk, 2, "experts_down/xl", 17u, 768, 4096}, {{"warps", 16}, {"rows", 4}, {"ctas", 30}}},  // 118 registers, 16 warps, 1.0 blocks per SM; at most 64 registers: warps 20, rows 2, ctas 30, +55 us per step (+20.8% of this launch)
    {30, 8, {Model::kNemoChonk, 2, "experts_down/xl", 29u, 768, 4096}, {{"warps", 16}, {"rows", 4}, {"ctas", 30}}},  // 120 registers, 16 warps, 1.0 blocks per SM; at most 64 registers: warps 32, rows 2, ctas 30, +50 us per step (+18.4% of this launch)
    {30, 8, {Model::kNemoChonk, 2, "matrix/dense_m", 8u, 3072, 4096}, {{"warps", 16}, {"split", 1}, {"fat_rows", 1}, {"lane_rows", 4}, {"ahead", 1}, {"small", 0}}},  // 56 registers, 16 warps, 1.6 blocks per SM
    {30, 8, {Model::kNemoChonk, 2, "matrix/dense_m", 8u, 3072, 768}, {}},
    {30, 8, {Model::kNemoChonk, 2, "matrix/iqm", 18u, 4096, 3072}, {}},  // default: 122 registers, 4 warps, 4.0 blocks per SM; at most 64 registers: warps 16, split 1, rows 1, burst 0, loads_first 1, ctas 60, small 1, cores 0, +168 us per step (+74.3% of this launch)
    {30, 8, {Model::kNemoChonk, 2, "experts_up/xl", 16u, 4096, 768}, {{"warps", 6}, {"rows", 4}, {"ctas", 60}}},  // 112 registers, 6 warps, 2.0 blocks per SM; at most 64 registers: warps 20, rows 2, ctas 30, +24 us per step (+10.6% of this launch)
    {30, 8, {Model::kNemoChonk, 2, "matrix/iqm", 18u, 3072, 4096}, {{"warps", 8}, {"split", 1}, {"rows", 4}, {"burst", 0}, {"loads_first", 1}, {"ctas", 60}, {"small", 0}, {"cores", 0}}},  // 122 registers, 8 warps, 2.0 blocks per SM; at most 64 registers: warps 16, split 1, rows 1, burst 0, loads_first 1, ctas 60, small 1, cores 0, +120 us per step (+83.4% of this launch)
    {30, 8, {Model::kNemoChonk, 2, "experts_up/xl", 29u, 4096, 768}, {{"warps", 12}, {"rows", 4}, {"ctas", 30}}},  // 120 registers, 12 warps, 1.0 blocks per SM; at most 64 registers: warps 32, rows 2, ctas 30, +25 us per step (+18.4% of this launch)
    {30, 8, {Model::kNemoChonk, 2, "experts_down/xl", 19u, 768, 4096}, {{"warps", 16}, {"rows", 4}, {"ctas", 30}}},  // 112 registers, 16 warps, 1.0 blocks per SM; at most 64 registers: warps 16, rows 2, ctas 60, +37 us per step (+27.3% of this launch)
    {30, 8, {Model::kNemoChonk, 2, "matrix/iqm", 18u, 3072, 1536}, {}},  // default: 122 registers, 4 warps, 4.0 blocks per SM; at most 64 registers: warps 16, split 1, rows 1, burst 0, loads_first 1, ctas 60, small 1, cores 0, +43 us per step (+55.7% of this launch)
    {30, 8, {Model::kNemoChonk, 2, "experts_up/xl", 18u, 4096, 768}, {}},
    {30, 8, {Model::kNemoChonk, 2, "matrix/iqm", 16u, 4096, 3072}, {}},  // default: 118 registers, 4 warps, 4.0 blocks per SM; at most 64 registers: warps 16, split 1, rows 1, burst 0, loads_first 1, ctas 60, small 1, cores 0, +24 us per step (+76.0% of this launch)
    {30, 8, {Model::kNemoChonk, 2, "matrix/iqm", 22u, 3072, 1536}, {}},  // default: 128 registers, 4 warps, 4.0 blocks per SM; at most 64 registers: warps 16, split 1, rows 1, burst 0, loads_first 1, ctas 60, small 1, cores 0, +11 us per step (+52.1% of this launch)
    {30, 8, {Model::kNemoChonk, 2, "matrix/iqm", 17u, 3072, 4096}, {}},  // default: 123 registers, 8 warps, 3.2 blocks per SM; at most 64 registers: warps 16, split 1, rows 1, burst 0, loads_first 1, ctas 60, small 1, cores 0, +12 us per step (+69.9% of this launch)
    {30, 8, {Model::kNemoChonk, 2, "matrix/iqm", 22u, 3072, 4096}, {}},  // default: 128 registers, 8 warps, 2.0 blocks per SM; at most 64 registers: warps 16, split 1, rows 1, burst 0, loads_first 1, ctas 60, small 1, cores 0, +15 us per step (+92.5% of this launch)
    {30, 8, {Model::kNemoChonk, 2, "tail/loop", 0u, 262144, 0}, {}},
    // RTX 5060 nemochonk M = 3
    {30, 8, {Model::kNemoChonk, 3, "step/stages", 0u, 0, 0}, {{"stage_input", 0}, {"stage_output", 0}, {"stage_middle", 0}, {"stage_down", 0}, {"stage_small", 1}, {"stage_streams", 1}}},
    {30, 8, {Model::kNemoChonk, 3, "step/triggers", 0u, 0, 0}, {}},
    {30, 8, {Model::kNemoChonk, 3, "experts_up/xl", 17u, 4096, 768}, {{"warps", 16}, {"rows", 4}, {"ctas", 30}}},  // 117 registers, 16 warps, 1.0 blocks per SM; at most 64 registers: warps 24, rows 2, ctas 30, +155 us per step (+14.6% of this launch)
    {30, 8, {Model::kNemoChonk, 3, "experts_down/xl", 16u, 768, 4096}, {{"warps", 16}, {"rows", 4}, {"ctas", 30}}},  // 120 registers, 16 warps, 1.0 blocks per SM; at most 64 registers: warps 32, rows 2, ctas 30, +209 us per step (+20.7% of this launch)
    {30, 8, {Model::kNemoChonk, 3, "matrix/iqm", 21u, 262144, 3072}, {}},  // default: 128 registers, 16 warps, 1.0 blocks per SM; at most 64 registers: warps 8, split 2, rows 8, burst 0, loads_first 0, ctas 120, small 1, cores 1, +410 us per step (+42.3% of this launch)
    {30, 8, {Model::kNemoChonk, 3, "experts_up/xl", 22u, 4096, 768}, {{"warps", 12}, {"rows", 4}, {"ctas", 30}}},  // 123 registers, 12 warps, 1.0 blocks per SM; at most 64 registers: warps 16, rows 1, ctas 60, +368 us per step (+61.9% of this launch)
    {30, 8, {Model::kNemoChonk, 3, "matrix/iqm", 21u, 9216, 3072}, {}},  // default: 128 registers, 8 warps, 2.0 blocks per SM; at most 64 registers: warps 8, split 4, rows 8, burst 0, loads_first 1, ctas 120, small 1, cores 1, +217 us per step (+41.0% of this launch)
    {30, 8, {Model::kNemoChonk, 3, "sparse/search", 0u, 0, 0}, {}},
    {30, 8, {Model::kNemoChonk, 3, "sparse/selected", 0u, 0, 0}, {}},
    {30, 8, {Model::kNemoChonk, 3, "matrix/iqm", 18u, 9216, 3072}, {}},  // default: 128 registers, 4 warps, 4.0 blocks per SM; at most 64 registers: warps 8, split 4, rows 8, burst 0, loads_first 1, ctas 120, small 1, cores 1, +181 us per step (+36.5% of this launch)
    {30, 8, {Model::kNemoChonk, 3, "matrix/dense_m", 0u, 512, 3072}, {{"warps", 16}, {"split", 2}, {"fat_rows", 2}, {"lane_rows", 1}, {"ahead", 2}, {"small", 0}}},  // 64 registers, 16 warps, 1.1 blocks per SM
    {30, 8, {Model::kNemoChonk, 3, "matrix/iqm", 21u, 3072, 4096}, {{"warps", 8}, {"split", 1}, {"rows", 4}, {"burst", 0}, {"loads_first", 1}, {"ctas", 60}, {"small", 0}, {"cores", 0}}},  // 128 registers, 8 warps, 2.0 blocks per SM; at most 64 registers: warps 8, split 4, rows 8, burst 0, loads_first 1, ctas 120, small 1, cores 1, +135 us per step (+34.2% of this launch)
    {30, 8, {Model::kNemoChonk, 3, "experts_down/xl", 17u, 768, 4096}, {{"warps", 16}, {"rows", 4}, {"ctas", 30}}},  // 118 registers, 16 warps, 1.0 blocks per SM; at most 64 registers: warps 32, rows 2, ctas 30, +83 us per step (+21.2% of this launch)
    {30, 8, {Model::kNemoChonk, 3, "matrix/iqm", 21u, 4608, 3072}, {}},  // default: 128 registers, 8 warps, 2.0 blocks per SM; at most 64 registers: warps 8, split 8, rows 8, burst 0, loads_first 0, ctas 120, small 1, cores 1, +101 us per step (+26.4% of this launch)
    {30, 8, {Model::kNemoChonk, 3, "matrix/dense_m", 8u, 3072, 12288}, {{"warps", 2}, {"split", 2}, {"fat_rows", 4}, {"lane_rows", 1}, {"ahead", 1}, {"small", 0}}},  // 165 registers, 2 warps, 25.6 blocks per SM; at most 64 registers: warps 8, split 1, fat_rows 1, lane_rows 2, ahead 1, small 0, +91 us per step (+24.1% of this launch)
    {30, 8, {Model::kNemoChonk, 3, "experts_down/xl", 29u, 768, 4096}, {{"warps", 16}, {"rows", 4}, {"ctas", 30}}},  // 120 registers, 16 warps, 1.0 blocks per SM; at most 64 registers: warps 32, rows 2, ctas 30, +74 us per step (+19.7% of this launch)
    {30, 8, {Model::kNemoChonk, 3, "state/state", 0u, 0, 0}, {}},  // default: 155 registers, 9 warps, 0.8 blocks per SM; nothing with at most 64 registers was found
    {30, 8, {Model::kNemoChonk, 3, "matrix/dense_m", 8u, 12288, 3072}, {}},  // default: 165 registers, 4 warps, 12.8 blocks per SM; at most 64 registers: warps 16, split 1, fat_rows 1, lane_rows 4, ahead 1, small 0, +56 us per step (+15.7% of this launch)
    {30, 8, {Model::kNemoChonk, 3, "matrix/iqm", 21u, 4096, 3072}, {{"warps", 6}, {"split", 1}, {"rows", 4}, {"burst", 0}, {"loads_first", 0}, {"ctas", 60}, {"small", 0}, {"cores", 0}}},  // 128 registers, 6 warps, 2.0 blocks per SM; at most 64 registers: warps 8, split 8, rows 8, burst 0, loads_first 0, ctas 120, small 1, cores 1, +101 us per step (+30.8% of this launch)
    {30, 8, {Model::kNemoChonk, 3, "experts_up/xl", 16u, 4096, 768}, {{"warps", 8}, {"rows", 4}, {"ctas", 60}}},  // 112 registers, 8 warps, 2.0 blocks per SM; at most 64 registers: warps 32, rows 2, ctas 30, +46 us per step (+14.3% of this launch)
    {30, 8, {Model::kNemoChonk, 3, "matrix/iqm", 21u, 3072, 1536}, {}},  // default: 128 registers, 4 warps, 6.4 blocks per SM; at most 64 registers: warps 8, split 4, rows 8, burst 0, loads_first 0, ctas 120, small 1, cores 1, +40 us per step (+13.5% of this launch)
    {30, 8, {Model::kNemoChonk, 3, "matrix/dense_m", 8u, 768, 3072}, {{"warps", 8}, {"split", 1}, {"fat_rows", 4}, {"lane_rows", 1}, {"ahead", 1}, {"small", 0}}},  // 165 registers, 8 warps, 0.8 blocks per SM; at most 64 registers: warps 3, split 1, fat_rows 1, lane_rows 1, ahead 1, small 0, +59 us per step (+21.6% of this launch)
    {30, 8, {Model::kNemoChonk, 3, "matrix/dense_m", 8u, 3072, 768}, {}},  // default: 84 registers, 4 warps, 6.4 blocks per SM; at most 64 registers: warps 2, split 1, fat_rows 1, lane_rows 2, ahead 1, small 0, +29 us per step (+10.6% of this launch)
    {30, 8, {Model::kNemoChonk, 3, "matrix/iqm", 18u, 4096, 3072}, {{"warps", 6}, {"split", 1}, {"rows", 4}, {"burst", 0}, {"loads_first", 1}, {"ctas", 60}, {"small", 0}, {"cores", 0}}},  // 128 registers, 6 warps, 2.0 blocks per SM; at most 64 registers: warps 8, split 8, rows 8, burst 0, loads_first 0, ctas 120, small 1, cores 1, +120 us per step (+43.9% of this launch)
    {30, 8, {Model::kNemoChonk, 3, "matrix/iqm", 18u, 4608, 3072}, {}},  // default: 128 registers, 4 warps, 4.0 blocks per SM; at most 64 registers: warps 8, split 8, rows 8, burst 0, loads_first 1, ctas 120, small 1, cores 1, +88 us per step (+32.8% of this launch)
    {30, 8, {Model::kNemoChonk, 3, "matrix/dense_m", 8u, 4096, 3072}, {}},  // default: 165 registers, 4 warps, 8.5 blocks per SM; at most 64 registers: warps 2, split 1, fat_rows 1, lane_rows 1, ahead 1, small 0, +18 us per step (+6.9% of this launch)
    {30, 8, {Model::kNemoChonk, 3, "matrix/dense_m", 8u, 3072, 4096}, {{"warps", 6}, {"split", 1}, {"fat_rows", 4}, {"lane_rows", 2}, {"ahead", 1}, {"small", 0}}},  // 165 registers, 6 warps, 2.1 blocks per SM; at most 64 registers: warps 3, split 1, fat_rows 1, lane_rows 4, ahead 1, small 0, +108 us per step (+41.1% of this launch)
    {30, 8, {Model::kNemoChonk, 3, "experts_up/xl", 29u, 4096, 768}, {{"warps", 16}, {"rows", 4}, {"ctas", 30}}},  // 120 registers, 16 warps, 1.0 blocks per SM; at most 64 registers: warps 24, rows 2, ctas 30, +43 us per step (+21.5% of this launch)
    {30, 8, {Model::kNemoChonk, 3, "experts_down/xl", 19u, 768, 4096}, {{"warps", 16}, {"rows", 4}, {"ctas", 30}}},  // 112 registers, 16 warps, 1.0 blocks per SM; at most 64 registers: warps 32, rows 2, ctas 30, +47 us per step (+24.2% of this launch)
    {30, 8, {Model::kNemoChonk, 3, "matrix/iqm", 21u, 1536, 3072}, {{"warps", 8}, {"split", 1}, {"rows", 4}, {"burst", 0}, {"loads_first", 1}, {"ctas", 60}, {"small", 0}, {"cores", 0}}},  // 128 registers, 8 warps, 1.6 blocks per SM; at most 64 registers: warps 8, split 8, rows 8, burst 0, loads_first 0, ctas 120, small 1, cores 1, +44 us per step (+25.6% of this launch)
    {30, 8, {Model::kNemoChonk, 3, "matrix/iqm", 18u, 3072, 4096}, {}},  // default: 128 registers, 4 warps, 4.0 blocks per SM; at most 64 registers: warps 8, split 4, rows 8, burst 0, loads_first 1, ctas 120, small 1, cores 1, +62 us per step (+36.9% of this launch)
    {30, 8, {Model::kNemoChonk, 3, "matrix/iqm", 18u, 3072, 3072}, {{"warps", 8}, {"split", 1}, {"rows", 4}, {"burst", 0}, {"loads_first", 1}, {"ctas", 60}, {"small", 0}, {"cores", 0}}},  // 128 registers, 8 warps, 2.0 blocks per SM; at most 64 registers: warps 8, split 4, rows 8, burst 0, loads_first 1, ctas 120, small 1, cores 1, +66 us per step (+39.3% of this launch)
    {30, 8, {Model::kNemoChonk, 3, "matrix/iqm", 21u, 3072, 3072}, {}},  // default: 128 registers, 4 warps, 4.0 blocks per SM; at most 64 registers: warps 8, split 4, rows 8, burst 0, loads_first 1, ctas 120, small 1, cores 1, +55 us per step (+33.9% of this launch)
    {30, 8, {Model::kNemoChonk, 3, "experts_up/xl", 18u, 4096, 768}, {}},
    {30, 8, {Model::kNemoChonk, 3, "matrix/dense_m", 30u, 640, 3072}, {}},
    {30, 8, {Model::kNemoChonk, 3, "matrix/iqm", 16u, 9216, 3072}, {}},  // default: 128 registers, 16 warps, 1.0 blocks per SM; at most 64 registers: warps 8, split 4, rows 8, burst 0, loads_first 1, ctas 120, small 1, cores 1, +51 us per step (+55.7% of this launch)
    {30, 8, {Model::kNemoChonk, 3, "matrix/dense_m", 30u, 512, 3072}, {{"warps", 12}, {"split", 2}, {"fat_rows", 2}, {"lane_rows", 1}, {"ahead", 2}, {"small", 0}}},  // 56 registers, 12 warps, 1.4 blocks per SM
    {30, 8, {Model::kNemoChonk, 3, "matrix/iqm", 18u, 3072, 1536}, {}},  // default: 128 registers, 4 warps, 6.4 blocks per SM; at most 64 registers: warps 8, split 4, rows 8, burst 0, loads_first 1, ctas 120, small 1, cores 1, +13 us per step (+15.5% of this launch)
    {30, 8, {Model::kNemoChonk, 3, "matrix/iqm", 22u, 3072, 3072}, {}},  // default: 128 registers, 8 warps, 2.0 blocks per SM; at most 64 registers: warps 8, split 4, rows 8, burst 0, loads_first 0, ctas 120, small 1, cores 1, +30 us per step (+38.3% of this launch)
    {30, 8, {Model::kNemoChonk, 3, "matrix/iqm", 17u, 3072, 3072}, {}},  // default: 126 registers, 4 warps, 6.4 blocks per SM; at most 64 registers: warps 8, split 4, rows 8, burst 0, loads_first 0, ctas 120, small 1, cores 1, +4 us per step (+5.5% of this launch)
    {30, 8, {Model::kNemoChonk, 3, "matrix/iqm", 18u, 1536, 3072}, {}},  // default: 128 registers, 4 warps, 6.4 blocks per SM; at most 64 registers: warps 8, split 8, rows 8, burst 0, loads_first 1, ctas 120, small 1, cores 1, +16 us per step (+21.6% of this launch)
    {30, 8, {Model::kNemoChonk, 3, "matrix/iqm", 22u, 1536, 3072}, {}},  // default: 128 registers, 4 warps, 6.4 blocks per SM; at most 64 registers: warps 8, split 8, rows 8, burst 0, loads_first 0, ctas 120, small 1, cores 1, +5 us per step (+8.6% of this launch)
    {30, 8, {Model::kNemoChonk, 3, "matrix/iqm", 16u, 3072, 3072}, {}},  // default: 128 registers, 4 warps, 4.0 blocks per SM; at most 64 registers: warps 8, split 4, rows 8, burst 0, loads_first 1, ctas 120, small 1, cores 1, +16 us per step (+38.0% of this launch)
    {30, 8, {Model::kNemoChonk, 3, "matrix/iqm", 22u, 4608, 3072}, {}},  // default: 128 registers, 8 warps, 2.0 blocks per SM; at most 64 registers: warps 8, split 8, rows 8, burst 0, loads_first 0, ctas 120, small 1, cores 1, +13 us per step (+31.0% of this launch)
    {30, 8, {Model::kNemoChonk, 3, "matrix/dense_m", 0u, 4, 3072}, {}},
    {30, 8, {Model::kNemoChonk, 3, "matrix/iqm", 17u, 1536, 3072}, {{"warps", 8}, {"split", 4}, {"rows", 8}, {"burst", 0}, {"loads_first", 1}, {"ctas", 30}, {"small", 1}, {"cores", 1}}},  // 64 registers, 8 warps, 3.2 blocks per SM
    {30, 8, {Model::kNemoChonk, 3, "matrix/iqm", 16u, 4096, 3072}, {}},  // default: 128 registers, 4 warps, 4.0 blocks per SM; at most 64 registers: warps 8, split 8, rows 8, burst 0, loads_first 1, ctas 120, small 1, cores 1, +17 us per step (+48.5% of this launch)
    {30, 8, {Model::kNemoChonk, 3, "matrix/iqm", 22u, 9216, 3072}, {}},  // default: 128 registers, 8 warps, 2.0 blocks per SM; at most 64 registers: warps 4, split 4, rows 8, burst 0, loads_first 0, ctas 120, small 1, cores 1, +19 us per step (+57.2% of this launch)
    {30, 8, {Model::kNemoChonk, 3, "matrix/iqm", 17u, 9216, 3072}, {}},  // default: 128 registers, 16 warps, 1.0 blocks per SM; at most 64 registers: warps 8, split 4, rows 8, burst 0, loads_first 1, ctas 120, small 1, cores 1, +6 us per step (+17.2% of this launch)
    {30, 8, {Model::kNemoChonk, 3, "matrix/iqm", 16u, 1536, 3072}, {}},  // default: 121 registers, 4 warps, 6.4 blocks per SM; at most 64 registers: warps 8, split 8, rows 8, burst 0, loads_first 1, ctas 120, small 1, cores 1, +6 us per step (+20.0% of this launch)
    {30, 8, {Model::kNemoChonk, 3, "matrix/iqm", 29u, 9216, 3072}, {}},  // default: 127 registers, 16 warps, 1.0 blocks per SM; at most 64 registers: warps 8, split 1, rows 8, burst 0, loads_first 0, ctas 120, small 1, cores 1, +27 us per step (+97.8% of this launch)
    {30, 8, {Model::kNemoChonk, 3, "matrix/iqm", 22u, 3072, 1536}, {}},  // default: 128 registers, 4 warps, 6.4 blocks per SM; at most 64 registers: warps 4, split 4, rows 8, burst 0, loads_first 0, ctas 120, small 1, cores 1, +6 us per step (+24.0% of this launch)
    {30, 8, {Model::kNemoChonk, 3, "matrix/iqm", 22u, 3072, 4096}, {}},  // default: 128 registers, 8 warps, 2.0 blocks per SM; at most 64 registers: warps 8, split 4, rows 8, burst 0, loads_first 1, ctas 120, small 1, cores 1, +11 us per step (+54.4% of this launch)
    {30, 8, {Model::kNemoChonk, 3, "matrix/iqm", 17u, 3072, 4096}, {}},  // default: 128 registers, 8 warps, 3.2 blocks per SM; at most 64 registers: warps 4, split 4, rows 8, burst 0, loads_first 1, ctas 120, small 1, cores 1, +0 us per step (+2.6% of this launch)
    {30, 8, {Model::kNemoChonk, 3, "matrix/iqm", 16u, 4608, 3072}, {}},  // default: 128 registers, 8 warps, 2.0 blocks per SM; at most 64 registers: warps 8, split 8, rows 8, burst 0, loads_first 1, ctas 120, small 1, cores 1, +8 us per step (+43.0% of this launch)
    {30, 8, {Model::kNemoChonk, 3, "matrix/iqm", 29u, 4608, 3072}, {}},  // default: 127 registers, 16 warps, 1.0 blocks per SM; at most 64 registers: warps 8, split 4, rows 8, burst 0, loads_first 0, ctas 240, small 1, cores 1, +10 us per step (+57.7% of this launch)
    {30, 8, {Model::kNemoChonk, 3, "matrix/iqm", 19u, 3072, 3072}, {}},  // default: 128 registers, 8 warps, 2.0 blocks per SM; at most 64 registers: warps 8, split 4, rows 8, burst 0, loads_first 1, ctas 120, small 1, cores 1, +7 us per step (+46.0% of this launch)
    {30, 8, {Model::kNemoChonk, 3, "matrix/iqm", 29u, 1536, 3072}, {}},  // default: 128 registers, 8 warps, 3.2 blocks per SM; at most 64 registers: warps 8, split 8, rows 8, burst 0, loads_first 0, ctas 120, small 1, cores 1, +1 us per step (+11.2% of this launch)
    {30, 8, {Model::kNemoChonk, 3, "tail/loop", 0u, 262144, 0}, {}},
};

}  // namespace strata::cuda::sm120_v3::chain
