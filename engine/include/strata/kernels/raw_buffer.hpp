// include/strata/kernels/raw_buffer.hpp - buffer-resource ("raw buffer") loads for gfx11, used by STRATA_HIP_RAW_BUFFER_WEIGHTS
// (rdna_mmvq.cu: the weight reads of the RDNA decode GEMVs).  The descriptor layout is taken from the AMD ISA documentation.
//
// A buffer load takes a 4-dword descriptor (base, size, flags) in scalar registers and a per-lane byte offset: the address is base + offset
// with the bounds check done by the hardware (offset >= size reads 0), the offset is a plain 32-bit VGPR (no 64-bit address arithmetic per
// load), and the load counts against vmcnt only, as global_load does.
//
// The ROCm 6.2 clang of the Windows SDK (19.0.0git) has no __builtin_amdgcn_make_buffer_rsrc; the LLVM intrinsic reached through an asm
// label compiles there and emits buffer_load_b32 / b64 / b128.  A newer compiler may use the builtin with the same descriptor words.
#pragma once
#include <cstdint>

namespace strata::kernels::rawbuf {

struct Rsrc { uint32_t w[4]; };

/// the fourth descriptor word for gfx11 (DST_SEL_XYZW, a 32-bit raw format, bounds check by num_records in bytes): 0x31004000, the value
/// Composable Kernel uses for gfx11 / gfx12 (taken from memory of that header, not re-read); gfx103x used 0x31014000.  A wrong word shows
/// as zeros or a fault in rdna_rawbuf_parity.
constexpr uint32_t kGfx11Word3 = 0x31004000u;
constexpr uint32_t kGfx10Word3 = 0x31014000u;

/// descriptor of [base, base + bytes): word0 = base low, word1 = base bits 47:32 (stride 0 in 63:48), word2 = size in bytes, word3 = flags
inline Rsrc make_rsrc(uint64_t base, uint32_t bytes, uint32_t word3 = kGfx11Word3) {
    return Rsrc{{(uint32_t) (base & 0xffffffffu), (uint32_t) ((base >> 32) & 0xffffu), bytes, word3}};
}

/// the cache-policy operand (aux): glc = 1, slc = 2, dlc = 4 on gfx10 / gfx11; slc marks a streamed (read once) line
constexpr int kAuxNone = 0, kAuxGlc = 1, kAuxSlc = 2, kAuxDlc = 4;

/// Sub-dword reads for STRATA_HIP_RAW_BUFFER_WEIGHTS (rdna_mmvq.cu `WRd`): a byte or an even 16-bit field at byte offset `off` of a block of `blk` bytes is read as
/// one dword that holds it and shifted (little endian).  The dword starts at off & ~3, except that it is pulled back to blk - 4 when it would end after the block
/// (blk % 4 == 2: Q6_K 210 reads its fp16 at 208, IQ3_S 110 its scale byte at 109): the loads NEVER touch a byte outside the block, so the last row of a weight
/// allocation is read inside the allocation (a descriptor "+4 pad" is not memory: reading the dword at 208 would touch 2 bytes past the end of the allocation
/// and fault when the allocation ends on a page boundary).  The pulled-back dword starts at a 2-byte boundary, as every block of
/// those strides does (blocks 2-byte aligned, the parity run reads such dwords already).  Host testable (raw_buffer_test); the device code calls the same functions.
#if defined(__HIPCC__)
#define STRATA_RB_HD __host__ __device__
#else
#define STRATA_RB_HD
#endif
STRATA_RB_HD constexpr int rb_dword_start(int off, int blk) { return (off & ~3) < blk - 4 ? (off & ~3) : blk - 4; }
STRATA_RB_HD constexpr uint32_t rb_byte_of(uint32_t dw, int off, int start) { return (dw >> (8 * (off - start))) & 0xffu; }
STRATA_RB_HD constexpr uint32_t rb_u16_of(uint32_t dw, int off, int start) { return (dw >> (8 * (off - start))) & 0xffffu; }

// (spelled with the attribute: this header may be included before hip_runtime.h, which defines __forceinline__)
#if defined(__HIPCC__)
typedef int rb_v2i __attribute__((ext_vector_type(2)));
typedef int rb_v4i __attribute__((ext_vector_type(4)));
typedef int rb_rsrc_t __attribute__((ext_vector_type(4)));
extern "C" __device__ int strata_rb_load_i32(rb_rsrc_t, int voffset, int soffset, int aux) __asm("llvm.amdgcn.raw.buffer.load.i32");
extern "C" __device__ rb_v2i strata_rb_load_v2i32(rb_rsrc_t, int voffset, int soffset, int aux) __asm("llvm.amdgcn.raw.buffer.load.v2i32");
extern "C" __device__ rb_v4i strata_rb_load_v4i32(rb_rsrc_t, int voffset, int soffset, int aux) __asm("llvm.amdgcn.raw.buffer.load.v4i32");

__device__ inline __attribute__((always_inline)) rb_rsrc_t rb_vec(const Rsrc& r) { return rb_rsrc_t{(int) r.w[0], (int) r.w[1], (int) r.w[2], (int) r.w[3]}; }
__device__ inline __attribute__((always_inline)) int rb_load32(const Rsrc& r, int byte_off, int aux = 0) { return strata_rb_load_i32(rb_vec(r), byte_off, 0, aux); }
__device__ inline __attribute__((always_inline)) rb_v2i rb_load64(const Rsrc& r, int byte_off, int aux = 0) { return strata_rb_load_v2i32(rb_vec(r), byte_off, 0, aux); }
__device__ inline __attribute__((always_inline)) rb_v4i rb_load128(const Rsrc& r, int byte_off, int aux = 0) { return strata_rb_load_v4i32(rb_vec(r), byte_off, 0, aux); }
#endif

}  // namespace strata::kernels::rawbuf
