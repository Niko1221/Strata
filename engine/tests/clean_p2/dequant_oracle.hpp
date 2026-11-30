#pragma once
#include <cstdint>
namespace cp2 {
enum { OQ2_0, OQ8_0, OQ4_0, OQ5_0, OQ5_1, OIQ4_NL, OQ6_K, OQ4_K, OQ5_K, OQ3_K, OIQ4_XS };
void oracle_block(int type, const uint8_t* b, float* out);
float oracle_fp16(uint16_t h);
float oracle_bf16(uint16_t h);
void oracle_f16_row(const uint8_t* p, float* out, int n);
void oracle_bf16_row(const uint8_t* p, float* out, int n);
void oracle_f32_row(const uint8_t* p, float* out, int n);
void oracle_scale_min(int j, const uint8_t* q, uint8_t& d, uint8_t& m);
int oracle_kvalue(int i);
}  // namespace cp2
