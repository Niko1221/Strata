// sk_codes.metal - the S_K superblock family (codes 1..8) of the .strata v1.1/v1.2 container as Metal row-dot kernels, compiled at run time.
//
// A superblock is 256 weights: fp16 D, 4 x uint8 sub-block scales u (eff = D * u / 255 per 64 weights), then the payload of the code:
//   1 S1.5   58 B   6 + 52: 5 trits per byte, base 3, digit j of byte b is weight 5b + j, value (digit - 1)
//   2..6     S2_K..S6_K: symmetric half-integer q in 0..2^bits-1, centre (2^bits - 1) / 2 removed; packing as Ling's ling32_core.metal
//   7 S2_E8P 70 B   6 + 64: per 8 weights two bytes (index into the 256 x 8 magnitude table E8P_TAB, 8 sign bits: bit j negates weight j)
//   8 S8_K   262 B  6 + 256 int8
// The arithmetic is Ling's (ling32_core.metal row_dot): a simdgroup computes NT token dot products of one row, lane = (group of 64, 8 weights).
// The expert inputs of a Qwen4 .strata file go through FWHT-128 first (the caller); nothing here transforms activations.
// E8P_TAB is the exact table of production_quant_suite/ling32_squant_codecs_v11.py _build_e8p_codebook_256 (also sq.e8p_tables in section 1 of the file).
#include <metal_stdlib>
using namespace metal;

constexpr int sk_sb_bytes(int c) { return c == 1 ? 58 : c == 2 || c == 7 ? 70 : c == 3 ? 102 : c == 4 ? 134 : c == 5 ? 166 : c == 6 ? 198 : 262; }

constant uchar E8P_TAB[2048] = {
    0, 0, 0, 0, 0, 0, 0, 0,   // 0
    2, 2, 0, 0, 0, 0, 0, 0,   // 1
    2, 0, 2, 0, 0, 0, 0, 0,   // 2
    2, 0, 0, 2, 0, 0, 0, 0,   // 3
    2, 0, 0, 0, 2, 0, 0, 0,   // 4
    2, 0, 0, 0, 0, 2, 0, 0,   // 5
    2, 0, 0, 0, 0, 0, 2, 0,   // 6
    2, 0, 0, 0, 0, 0, 0, 2,   // 7
    0, 2, 2, 0, 0, 0, 0, 0,   // 8
    0, 2, 0, 2, 0, 0, 0, 0,   // 9
    0, 2, 0, 0, 2, 0, 0, 0,   // 10
    0, 2, 0, 0, 0, 2, 0, 0,   // 11
    0, 2, 0, 0, 0, 0, 2, 0,   // 12
    0, 2, 0, 0, 0, 0, 0, 2,   // 13
    0, 0, 2, 2, 0, 0, 0, 0,   // 14
    0, 0, 2, 0, 2, 0, 0, 0,   // 15
    0, 0, 2, 0, 0, 2, 0, 0,   // 16
    0, 0, 2, 0, 0, 0, 2, 0,   // 17
    0, 0, 2, 0, 0, 0, 0, 2,   // 18
    0, 0, 0, 2, 2, 0, 0, 0,   // 19
    0, 0, 0, 2, 0, 2, 0, 0,   // 20
    0, 0, 0, 2, 0, 0, 2, 0,   // 21
    0, 0, 0, 2, 0, 0, 0, 2,   // 22
    0, 0, 0, 0, 2, 2, 0, 0,   // 23
    0, 0, 0, 0, 2, 0, 2, 0,   // 24
    0, 0, 0, 0, 2, 0, 0, 2,   // 25
    0, 0, 0, 0, 0, 2, 2, 0,   // 26
    0, 0, 0, 0, 0, 2, 0, 2,   // 27
    0, 0, 0, 0, 0, 0, 2, 2,   // 28
    1, 1, 1, 1, 1, 1, 1, 1,   // 29
    4, 0, 0, 0, 0, 0, 0, 0,   // 30
    0, 4, 0, 0, 0, 0, 0, 0,   // 31
    0, 0, 4, 0, 0, 0, 0, 0,   // 32
    0, 0, 0, 4, 0, 0, 0, 0,   // 33
    0, 0, 0, 0, 4, 0, 0, 0,   // 34
    0, 0, 0, 0, 0, 4, 0, 0,   // 35
    0, 0, 0, 0, 0, 0, 4, 0,   // 36
    0, 0, 0, 0, 0, 0, 0, 4,   // 37
    2, 2, 2, 2, 0, 0, 0, 0,   // 38
    2, 2, 2, 0, 2, 0, 0, 0,   // 39
    2, 2, 2, 0, 0, 2, 0, 0,   // 40
    2, 2, 2, 0, 0, 0, 2, 0,   // 41
    2, 2, 2, 0, 0, 0, 0, 2,   // 42
    2, 2, 0, 2, 2, 0, 0, 0,   // 43
    2, 2, 0, 2, 0, 2, 0, 0,   // 44
    2, 2, 0, 2, 0, 0, 2, 0,   // 45
    2, 2, 0, 2, 0, 0, 0, 2,   // 46
    2, 2, 0, 0, 2, 2, 0, 0,   // 47
    2, 2, 0, 0, 2, 0, 2, 0,   // 48
    2, 2, 0, 0, 2, 0, 0, 2,   // 49
    2, 2, 0, 0, 0, 2, 2, 0,   // 50
    2, 2, 0, 0, 0, 2, 0, 2,   // 51
    2, 2, 0, 0, 0, 0, 2, 2,   // 52
    2, 0, 2, 2, 2, 0, 0, 0,   // 53
    2, 0, 2, 2, 0, 2, 0, 0,   // 54
    2, 0, 2, 2, 0, 0, 2, 0,   // 55
    2, 0, 2, 2, 0, 0, 0, 2,   // 56
    2, 0, 2, 0, 2, 2, 0, 0,   // 57
    2, 0, 2, 0, 2, 0, 2, 0,   // 58
    2, 0, 2, 0, 2, 0, 0, 2,   // 59
    2, 0, 2, 0, 0, 2, 2, 0,   // 60
    2, 0, 2, 0, 0, 2, 0, 2,   // 61
    2, 0, 2, 0, 0, 0, 2, 2,   // 62
    2, 0, 0, 2, 2, 2, 0, 0,   // 63
    2, 0, 0, 2, 2, 0, 2, 0,   // 64
    2, 0, 0, 2, 2, 0, 0, 2,   // 65
    2, 0, 0, 2, 0, 2, 2, 0,   // 66
    2, 0, 0, 2, 0, 2, 0, 2,   // 67
    2, 0, 0, 2, 0, 0, 2, 2,   // 68
    2, 0, 0, 0, 2, 2, 2, 0,   // 69
    2, 0, 0, 0, 2, 2, 0, 2,   // 70
    2, 0, 0, 0, 2, 0, 2, 2,   // 71
    2, 0, 0, 0, 0, 2, 2, 2,   // 72
    0, 2, 2, 2, 2, 0, 0, 0,   // 73
    0, 2, 2, 2, 0, 2, 0, 0,   // 74
    0, 2, 2, 2, 0, 0, 2, 0,   // 75
    0, 2, 2, 2, 0, 0, 0, 2,   // 76
    0, 2, 2, 0, 2, 2, 0, 0,   // 77
    0, 2, 2, 0, 2, 0, 2, 0,   // 78
    0, 2, 2, 0, 2, 0, 0, 2,   // 79
    0, 2, 2, 0, 0, 2, 2, 0,   // 80
    0, 2, 2, 0, 0, 2, 0, 2,   // 81
    0, 2, 2, 0, 0, 0, 2, 2,   // 82
    0, 2, 0, 2, 2, 2, 0, 0,   // 83
    0, 2, 0, 2, 2, 0, 2, 0,   // 84
    0, 2, 0, 2, 2, 0, 0, 2,   // 85
    0, 2, 0, 2, 0, 2, 2, 0,   // 86
    0, 2, 0, 2, 0, 2, 0, 2,   // 87
    0, 2, 0, 2, 0, 0, 2, 2,   // 88
    0, 2, 0, 0, 2, 2, 2, 0,   // 89
    0, 2, 0, 0, 2, 2, 0, 2,   // 90
    0, 2, 0, 0, 2, 0, 2, 2,   // 91
    0, 2, 0, 0, 0, 2, 2, 2,   // 92
    0, 0, 2, 2, 2, 2, 0, 0,   // 93
    0, 0, 2, 2, 2, 0, 2, 0,   // 94
    0, 0, 2, 2, 2, 0, 0, 2,   // 95
    0, 0, 2, 2, 0, 2, 2, 0,   // 96
    0, 0, 2, 2, 0, 2, 0, 2,   // 97
    0, 0, 2, 2, 0, 0, 2, 2,   // 98
    0, 0, 2, 0, 2, 2, 2, 0,   // 99
    0, 0, 2, 0, 2, 2, 0, 2,   // 100
    0, 0, 2, 0, 2, 0, 2, 2,   // 101
    0, 0, 2, 0, 0, 2, 2, 2,   // 102
    0, 0, 0, 2, 2, 2, 2, 0,   // 103
    0, 0, 0, 2, 2, 2, 0, 2,   // 104
    0, 0, 0, 2, 2, 0, 2, 2,   // 105
    0, 0, 0, 2, 0, 2, 2, 2,   // 106
    0, 0, 0, 0, 2, 2, 2, 2,   // 107
    3, 1, 1, 1, 1, 1, 1, 1,   // 108
    1, 3, 1, 1, 1, 1, 1, 1,   // 109
    1, 1, 3, 1, 1, 1, 1, 1,   // 110
    1, 1, 1, 3, 1, 1, 1, 1,   // 111
    1, 1, 1, 1, 3, 1, 1, 1,   // 112
    1, 1, 1, 1, 1, 3, 1, 1,   // 113
    1, 1, 1, 1, 1, 1, 3, 1,   // 114
    1, 1, 1, 1, 1, 1, 1, 3,   // 115
    2, 2, 2, 2, 2, 2, 0, 0,   // 116
    2, 2, 2, 2, 2, 0, 2, 0,   // 117
    2, 2, 2, 2, 2, 0, 0, 2,   // 118
    2, 2, 2, 2, 0, 2, 2, 0,   // 119
    2, 2, 2, 2, 0, 2, 0, 2,   // 120
    2, 2, 2, 2, 0, 0, 2, 2,   // 121
    2, 2, 2, 0, 2, 2, 2, 0,   // 122
    2, 2, 2, 0, 2, 2, 0, 2,   // 123
    2, 2, 2, 0, 2, 0, 2, 2,   // 124
    2, 2, 2, 0, 0, 2, 2, 2,   // 125
    2, 2, 0, 2, 2, 2, 2, 0,   // 126
    2, 2, 0, 2, 2, 2, 0, 2,   // 127
    2, 2, 0, 2, 2, 0, 2, 2,   // 128
    2, 2, 0, 2, 0, 2, 2, 2,   // 129
    2, 2, 0, 0, 2, 2, 2, 2,   // 130
    2, 0, 2, 2, 2, 2, 2, 0,   // 131
    2, 0, 2, 2, 2, 2, 0, 2,   // 132
    2, 0, 2, 2, 2, 0, 2, 2,   // 133
    2, 0, 2, 2, 0, 2, 2, 2,   // 134
    2, 0, 2, 0, 2, 2, 2, 2,   // 135
    2, 0, 0, 2, 2, 2, 2, 2,   // 136
    0, 2, 2, 2, 2, 2, 2, 0,   // 137
    0, 2, 2, 2, 2, 2, 0, 2,   // 138
    0, 2, 2, 2, 2, 0, 2, 2,   // 139
    0, 2, 2, 2, 0, 2, 2, 2,   // 140
    0, 2, 2, 0, 2, 2, 2, 2,   // 141
    0, 2, 0, 2, 2, 2, 2, 2,   // 142
    0, 0, 2, 2, 2, 2, 2, 2,   // 143
    3, 3, 1, 1, 1, 1, 1, 1,   // 144
    3, 1, 3, 1, 1, 1, 1, 1,   // 145
    3, 1, 1, 3, 1, 1, 1, 1,   // 146
    3, 1, 1, 1, 3, 1, 1, 1,   // 147
    3, 1, 1, 1, 1, 3, 1, 1,   // 148
    3, 1, 1, 1, 1, 1, 3, 1,   // 149
    3, 1, 1, 1, 1, 1, 1, 3,   // 150
    1, 3, 3, 1, 1, 1, 1, 1,   // 151
    1, 3, 1, 3, 1, 1, 1, 1,   // 152
    1, 3, 1, 1, 3, 1, 1, 1,   // 153
    1, 3, 1, 1, 1, 3, 1, 1,   // 154
    1, 3, 1, 1, 1, 1, 3, 1,   // 155
    1, 3, 1, 1, 1, 1, 1, 3,   // 156
    1, 1, 3, 3, 1, 1, 1, 1,   // 157
    1, 1, 3, 1, 3, 1, 1, 1,   // 158
    1, 1, 3, 1, 1, 3, 1, 1,   // 159
    1, 1, 3, 1, 1, 1, 3, 1,   // 160
    1, 1, 3, 1, 1, 1, 1, 3,   // 161
    1, 1, 1, 3, 3, 1, 1, 1,   // 162
    1, 1, 1, 3, 1, 3, 1, 1,   // 163
    1, 1, 1, 3, 1, 1, 3, 1,   // 164
    1, 1, 1, 3, 1, 1, 1, 3,   // 165
    1, 1, 1, 1, 3, 3, 1, 1,   // 166
    1, 1, 1, 1, 3, 1, 3, 1,   // 167
    1, 1, 1, 1, 3, 1, 1, 3,   // 168
    1, 1, 1, 1, 1, 3, 3, 1,   // 169
    1, 1, 1, 1, 1, 3, 1, 3,   // 170
    1, 1, 1, 1, 1, 1, 3, 3,   // 171
    4, 2, 0, 2, 0, 0, 0, 0,   // 172
    4, 2, 0, 0, 0, 2, 0, 0,   // 173
    4, 2, 0, 0, 0, 0, 0, 2,   // 174
    4, 0, 2, 0, 2, 0, 0, 0,   // 175
    4, 0, 2, 0, 0, 0, 2, 0,   // 176
    4, 0, 0, 2, 0, 2, 0, 0,   // 177
    4, 0, 0, 2, 0, 0, 0, 2,   // 178
    4, 0, 0, 0, 2, 0, 2, 0,   // 179
    4, 0, 0, 0, 0, 2, 0, 2,   // 180
    2, 4, 0, 2, 0, 0, 0, 0,   // 181
    2, 4, 0, 0, 0, 2, 0, 0,   // 182
    2, 4, 0, 0, 0, 0, 0, 2,   // 183
    0, 4, 2, 2, 0, 0, 0, 0,   // 184
    0, 4, 2, 0, 0, 2, 0, 0,   // 185
    0, 4, 2, 0, 0, 0, 0, 2,   // 186
    0, 4, 0, 2, 2, 0, 0, 0,   // 187
    0, 4, 0, 2, 0, 0, 2, 0,   // 188
    0, 4, 0, 0, 2, 2, 0, 0,   // 189
    0, 4, 0, 0, 2, 0, 0, 2,   // 190
    0, 4, 0, 0, 0, 2, 2, 0,   // 191
    0, 4, 0, 0, 0, 0, 2, 2,   // 192
    2, 0, 4, 0, 2, 0, 0, 0,   // 193
    2, 0, 4, 0, 0, 0, 2, 0,   // 194
    0, 2, 4, 2, 0, 0, 0, 0,   // 195
    0, 2, 4, 0, 0, 2, 0, 0,   // 196
    0, 2, 4, 0, 0, 0, 0, 2,   // 197
    0, 0, 4, 2, 0, 2, 0, 0,   // 198
    0, 0, 4, 2, 0, 0, 0, 2,   // 199
    0, 0, 4, 0, 2, 0, 2, 0,   // 200
    0, 0, 4, 0, 0, 2, 0, 2,   // 201
    2, 2, 0, 4, 0, 0, 0, 0,   // 202
    2, 0, 0, 4, 0, 2, 0, 0,   // 203
    2, 0, 0, 4, 0, 0, 0, 2,   // 204
    0, 2, 2, 4, 0, 0, 0, 0,   // 205
    0, 2, 0, 4, 2, 0, 0, 0,   // 206
    0, 2, 0, 4, 0, 0, 2, 0,   // 207
    0, 0, 2, 4, 0, 2, 0, 0,   // 208
    0, 0, 2, 4, 0, 0, 0, 2,   // 209
    0, 0, 0, 4, 2, 2, 0, 0,   // 210
    0, 0, 0, 4, 2, 0, 0, 2,   // 211
    0, 0, 0, 4, 0, 2, 2, 0,   // 212
    0, 0, 0, 4, 0, 0, 2, 2,   // 213
    2, 0, 2, 0, 4, 0, 0, 0,   // 214
    2, 0, 0, 0, 4, 0, 2, 0,   // 215
    0, 2, 0, 2, 4, 0, 0, 0,   // 216
    0, 2, 0, 0, 4, 2, 0, 0,   // 217
    0, 2, 0, 0, 4, 0, 0, 2,   // 218
    0, 0, 2, 0, 4, 0, 2, 0,   // 219
    0, 0, 0, 2, 4, 2, 0, 0,   // 220
    0, 0, 0, 2, 4, 0, 0, 2,   // 221
    0, 0, 0, 0, 4, 2, 0, 2,   // 222
    2, 2, 0, 0, 0, 4, 0, 0,   // 223
    2, 0, 0, 2, 0, 4, 0, 0,   // 224
    2, 0, 0, 0, 0, 4, 0, 2,   // 225
    0, 2, 2, 0, 0, 4, 0, 0,   // 226
    0, 2, 0, 0, 2, 4, 0, 0,   // 227
    0, 2, 0, 0, 0, 4, 2, 0,   // 228
    0, 0, 2, 2, 0, 4, 0, 0,   // 229
    0, 0, 2, 0, 0, 4, 0, 2,   // 230
    0, 0, 0, 2, 2, 4, 0, 0,   // 231
    0, 0, 0, 2, 0, 4, 2, 0,   // 232
    0, 0, 0, 0, 2, 4, 0, 2,   // 233
    0, 0, 0, 0, 0, 4, 2, 2,   // 234
    2, 0, 2, 0, 0, 0, 4, 0,   // 235
    2, 0, 0, 0, 2, 0, 4, 0,   // 236
    0, 2, 0, 2, 0, 0, 4, 0,   // 237
    0, 2, 0, 0, 0, 2, 4, 0,   // 238
    0, 2, 0, 0, 0, 0, 4, 2,   // 239
    0, 0, 2, 0, 2, 0, 4, 0,   // 240
    0, 0, 0, 2, 0, 2, 4, 0,   // 241
    0, 0, 0, 2, 0, 0, 4, 2,   // 242
    0, 0, 0, 0, 0, 2, 4, 2,   // 243
    2, 2, 0, 0, 0, 0, 0, 4,   // 244
    2, 0, 0, 2, 0, 0, 0, 4,   // 245
    2, 0, 0, 0, 0, 2, 0, 4,   // 246
    0, 2, 2, 0, 0, 0, 0, 4,   // 247
    0, 2, 0, 0, 2, 0, 0, 4,   // 248
    0, 2, 0, 0, 0, 0, 2, 4,   // 249
    0, 0, 2, 2, 0, 0, 0, 4,   // 250
    0, 0, 2, 0, 0, 2, 0, 4,   // 251
    0, 0, 0, 2, 2, 0, 0, 4,   // 252
    0, 0, 0, 2, 0, 0, 2, 4,   // 253
    0, 0, 0, 0, 2, 2, 0, 4,   // 254
    0, 0, 0, 0, 0, 2, 2, 4,   // 255
};

// 8 consecutive weights idx0..idx0+7 (idx0 % 8 == 0) of a superblock payload `pl` (even byte address) as floats, the code's centre removed
template <int CODE>
inline void sk_load8(device const uchar* pl, int idx0, thread float* q) {
    if (CODE == 8) {
        device const ushort* p = (device const ushort*)(pl + idx0);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const char2 c = as_type<char2>(p[i]);
            q[2 * i] = float(c.x);
            q[2 * i + 1] = float(c.y);
        }
        return;
    }
    if (CODE == 7) {
        const ushort pr = *(device const ushort*)(pl + 2 * (idx0 >> 3));
        const uint idx = pr & 255u, sg = pr >> 8;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float m = float(E8P_TAB[idx * 8 + j]);
            q[j] = ((sg >> j) & 1u) ? -m : m;
        }
        return;
    }
    if (CODE == 1) {
        // weights idx0..idx0+7 live in at most three bytes: 5b .. 5b + 4
        const int b0 = idx0 / 5, r0 = idx0 - b0 * 5;
        uint v[3];
#pragma unroll
        for (int k = 0; k < 3; ++k) v[k] = pl[b0 + k < 52 ? b0 + k : 51];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int i = r0 + j, k = i / 5, d = i - k * 5;
            const uint p3 = d == 0 ? 1u : d == 1 ? 3u : d == 2 ? 9u : d == 3 ? 27u : 81u;
            q[j] = float(int((v[k] / p3) % 3u) - 1);
        }
        return;
    }
    if (CODE == 2 || CODE == 3) {
        const ushort u = *(device const ushort*)(pl + (idx0 >> 2));
#pragma unroll
        for (int j = 0; j < 8; ++j) q[j] = float((u >> (2 * j)) & 3);
        if (CODE == 3) {
            const uint hb = pl[64 + (idx0 >> 3)];
#pragma unroll
            for (int j = 0; j < 8; ++j) q[j] += float(((hb >> j) & 1u) << 2);
        }
        const float half_ = CODE == 2 ? 1.5f : 3.5f;
#pragma unroll
        for (int j = 0; j < 8; ++j) q[j] -= half_;
        return;
    }
    device const ushort* p = (device const ushort*)(pl + (idx0 >> 1));
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint u = p[i];
        q[4 * i + 0] = float(u & 15u);
        q[4 * i + 1] = float((u >> 4) & 15u);
        q[4 * i + 2] = float((u >> 8) & 15u);
        q[4 * i + 3] = float((u >> 12) & 15u);
    }
    if (CODE == 5) {
        const uint hb = pl[128 + (idx0 >> 3)];
#pragma unroll
        for (int j = 0; j < 8; ++j) q[j] += float(((hb >> j) & 1u) << 4);
    } else if (CODE == 6) {
        const uint h = *(device const ushort*)(pl + 128 + (idx0 >> 2));
#pragma unroll
        for (int j = 0; j < 8; ++j) q[j] += float(((h >> (2 * j)) & 3u) << 4);
    }
    const float half_ = CODE == 4 ? 7.5f : CODE == 5 ? 15.5f : 31.5f;
#pragma unroll
    for (int j = 0; j < 8; ++j) q[j] -= half_;
}

inline float sk_eff(device const uchar* blk, int g) {
    const float Dh = float(as_type<half>(*(device const ushort*)blk));
    return Dh * (float(blk[2 + g]) / 255.0f);
}

// a simdgroup computes NT token dot products of one weight row (nsb superblocks); x rows are K floats apart
template <int CODE, int NT>
inline void sk_row_dot(device const uchar* rowp, int nsb, device const float* x, int K, int N, int t0, uint lane, thread float* acc) {
    const int g = lane >> 3, in_g = (lane & 7) * 8, idx0 = g * 64 + in_g;
    constexpr int SBB = sk_sb_bytes(CODE);
    for (int sb = 0; sb < nsb; ++sb) {
        device const uchar* blk = rowp + sb * SBB;
        const float eff = sk_eff(blk, g);
        float q[8];
        sk_load8<CODE>(blk + 6, idx0, q);
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (t0 + t >= N) break;
            device const float4* xp = (device const float4*)(x + (ulong)(t0 + t) * K + sb * 256 + idx0);
            const float4 xa = xp[0], xb = xp[1];
            float s = q[0] * xa.x;
            s += q[1] * xa.y; s += q[2] * xa.z; s += q[3] * xa.w;
            s += q[4] * xb.x; s += q[5] * xb.y; s += q[6] * xb.z; s += q[7] * xb.w;
            acc[t] += eff * s;
        }
    }
}

// out[t][row] (+)= W_row . x_t.  grid (ceil(rows / 4), ceil(N / NT)), 128 threads (4 rows, one simdgroup each)
template <int CODE, int NT>
kernel void sk_gemv(device const uchar* W [[buffer(0)]], device const float* x [[buffer(1)]], device float* out [[buffer(2)]],
                    constant int& rows [[buffer(3)]], constant int& K [[buffer(4)]], constant int& N [[buffer(5)]],
                    constant int& out_stride [[buffer(6)]], constant int& accumulate [[buffer(7)]],
                    uint2 gid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const int row = int(gid.x) * 4 + int(tid >> 5);
    if (row >= rows) return;
    const uint lane = tid & 31;
    const int t0 = int(gid.y) * NT, nsb = K >> 8;
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
    sk_row_dot<CODE, NT>(W + (ulong)row * nsb * sk_sb_bytes(CODE), nsb, x, K, N, t0, lane, acc);
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = simd_sum(acc[t]);
    if (lane == 0) {
#pragma unroll
        for (int t = 0; t < NT; ++t)
            if (t0 + t < N) {
                device float* o = out + (ulong)(t0 + t) * out_stride + row;
                *o = accumulate ? *o + acc[t] : acc[t];
            }
    }
}

#define SK_INST(C, NT) template [[host_name("sk_gemv_" #C "_" #NT)]] kernel void sk_gemv<C, NT>(device const uchar*, device const float*, device float*, constant int&, constant int&, constant int&, constant int&, constant int&, uint2, uint);
SK_INST(1, 1) SK_INST(1, 4) SK_INST(1, 16)
SK_INST(2, 1) SK_INST(2, 4) SK_INST(2, 16)
SK_INST(3, 1) SK_INST(3, 4) SK_INST(3, 16)
SK_INST(4, 1) SK_INST(4, 4) SK_INST(4, 16)
SK_INST(5, 1) SK_INST(5, 4) SK_INST(5, 16)
SK_INST(6, 1) SK_INST(6, 4) SK_INST(6, 16)
SK_INST(7, 1) SK_INST(7, 4) SK_INST(7, 16)
SK_INST(8, 1) SK_INST(8, 4) SK_INST(8, 16)
