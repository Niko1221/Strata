// src/kernels/cpu/q4s_unpack.inl - one Q4S superblock's 256 codes, transposed (qt[j][l] = code of weight 8 l + j), included by
// q4s_cpu.cpp and q4s_avx2.cpp.  `static`: each file gets its own copy (internal linkage, no COMDAT a wide-ISA file could hand to
// the baseline callers, #795).  Integer only.  `e8p` is the E8P codebook (256 x 8 magnitudes, code 7); never null.

static void q4s_unpack_sb_transposed(int code, const uint8_t* pl, const strata::q4lite::cpu::Rdna23Tables& tab,
                                     const uint8_t* e8p, int32_t qt[8][32]) {
    switch (code) {
    case 1: {
        int8_t tmp[260];
        for (int k = 0; k < 52; ++k) {
            const uint64_t v = tab.s15_u64[pl[k]];
            tmp[5 * k + 0] = static_cast<int8_t>(v & 0xFFu);
            tmp[5 * k + 1] = static_cast<int8_t>((v >> 8) & 0xFFu);
            tmp[5 * k + 2] = static_cast<int8_t>((v >> 16) & 0xFFu);
            tmp[5 * k + 3] = static_cast<int8_t>((v >> 24) & 0xFFu);
            tmp[5 * k + 4] = static_cast<int8_t>((v >> 32) & 0xFFu);
        }
        for (int l = 0; l < 32; ++l) {
            const int8_t* p = tmp + 8 * l;
            for (int j = 0; j < 8; ++j) qt[j][l] = static_cast<int32_t>(p[j]);
        }
        break;
    }
    case 2:
        for (int l = 0; l < 32; ++l) {
            const uint8_t b0 = pl[2 * l], b1 = pl[2 * l + 1];
            qt[0][l] = b0 & 3;         qt[1][l] = (b0 >> 2) & 3;
            qt[2][l] = (b0 >> 4) & 3;  qt[3][l] = (b0 >> 6) & 3;
            qt[4][l] = b1 & 3;         qt[5][l] = (b1 >> 2) & 3;
            qt[6][l] = (b1 >> 4) & 3;  qt[7][l] = (b1 >> 6) & 3;
        }
        break;
    case 3:
        for (int l = 0; l < 32; ++l) {
            const uint8_t b0 = pl[2 * l], b1 = pl[2 * l + 1], hi = pl[64 + l];
            qt[0][l] = (b0 & 3) | ((hi & 1) << 2);
            qt[1][l] = ((b0 >> 2) & 3) | (((hi >> 1) & 1) << 2);
            qt[2][l] = ((b0 >> 4) & 3) | (((hi >> 2) & 1) << 2);
            qt[3][l] = ((b0 >> 6) & 3) | (((hi >> 3) & 1) << 2);
            qt[4][l] = (b1 & 3) | (((hi >> 4) & 1) << 2);
            qt[5][l] = ((b1 >> 2) & 3) | (((hi >> 5) & 1) << 2);
            qt[6][l] = ((b1 >> 4) & 3) | (((hi >> 6) & 1) << 2);
            qt[7][l] = ((b1 >> 6) & 3) | (((hi >> 7) & 1) << 2);
        }
        break;
    case 4:
        for (int l = 0; l < 32; ++l) {
            const uint8_t* p = pl + 4 * l;
            qt[0][l] = p[0] & 15; qt[1][l] = p[0] >> 4;
            qt[2][l] = p[1] & 15; qt[3][l] = p[1] >> 4;
            qt[4][l] = p[2] & 15; qt[5][l] = p[2] >> 4;
            qt[6][l] = p[3] & 15; qt[7][l] = p[3] >> 4;
        }
        break;
    case 5:
        for (int l = 0; l < 32; ++l) {
            const uint8_t* p = pl + 4 * l;
            const uint8_t hi = pl[128 + l];
            qt[0][l] = (p[0] & 15) | ((hi & 1) << 4);
            qt[1][l] = (p[0] >> 4) | (((hi >> 1) & 1) << 4);
            qt[2][l] = (p[1] & 15) | (((hi >> 2) & 1) << 4);
            qt[3][l] = (p[1] >> 4) | (((hi >> 3) & 1) << 4);
            qt[4][l] = (p[2] & 15) | (((hi >> 4) & 1) << 4);
            qt[5][l] = (p[2] >> 4) | (((hi >> 5) & 1) << 4);
            qt[6][l] = (p[3] & 15) | (((hi >> 6) & 1) << 4);
            qt[7][l] = (p[3] >> 4) | (((hi >> 7) & 1) << 4);
        }
        break;
    case 6:
        for (int l = 0; l < 32; ++l) {
            const uint8_t* p = pl + 4 * l;
            const uint8_t h0 = pl[128 + 2 * l], h1 = pl[128 + 2 * l + 1];
            qt[0][l] = (p[0] & 15) | ((h0 & 3) << 4);
            qt[1][l] = (p[0] >> 4) | (((h0 >> 2) & 3) << 4);
            qt[2][l] = (p[1] & 15) | (((h0 >> 4) & 3) << 4);
            qt[3][l] = (p[1] >> 4) | (((h0 >> 6) & 3) << 4);
            qt[4][l] = (p[2] & 15) | ((h1 & 3) << 4);
            qt[5][l] = (p[2] >> 4) | (((h1 >> 2) & 3) << 4);
            qt[6][l] = (p[3] & 15) | (((h1 >> 4) & 3) << 4);
            qt[7][l] = (p[3] >> 4) | (((h1 >> 6) & 3) << 4);
        }
        break;
    case 7:
        for (int l = 0; l < 32; ++l) {
            const int idx = pl[2 * l], sg = pl[2 * l + 1];
            const uint8_t* m = e8p + idx * 8;
            for (int j = 0; j < 8; ++j) {
                const int v = m[j];
                qt[j][l] = ((sg >> j) & 1) ? -v : v;
            }
        }
        break;
    case 8:
        for (int l = 0; l < 32; ++l) {
            const uint8_t* p = pl + 8 * l;
            for (int j = 0; j < 8; ++j) qt[j][l] = static_cast<int8_t>(p[j]);
        }
        break;
    default:
        for (int j = 0; j < 8; ++j)
            for (int l = 0; l < 32; ++l) qt[j][l] = 0;
        break;
    }
}
