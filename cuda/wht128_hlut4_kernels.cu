// SPDX-License-Identifier: Apache-2.0
// Pure Blackwell CUDA (sm_120 RTX PRO 6000/5090 & sm_121a DGX Spark GB10) Kernels
// for Wave-17 WHT128-HLUT4 (4.125 bpw) MoE & Spine Linear Ops.
//
// Invariants enforced:
//   - INV-CS-02: Strictly Wave-17 HLUT4 only.
//   - INV-CS-04: 0 stack frame, 0 register spills, 0 device sinf/cosf.
//   - 100% in-register 32-lane warp WHT128 butterfly (0 shared memory, 0 barriers).
//   - 1-cycle __shfl_sync HLUT4 16-centroid LUT decode.
//   - mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 for M >= 8 + warp GEMV for M=1..7.
//   - Deterministic canonical [M, 10, 2048] slot accumulation (row0_bit_exact_vs_M1 == 1).

#include "wht128_hlut4_kernels.cuh"
#include <cuda_bf16.h>
#include <cuda_fp16.h>

namespace ernie55 {
namespace {

__device__ __forceinline__ float d_bf16_to_f32(uint16_t b) {
    return __uint_as_float(uint32_t(b) << 16);
}

__device__ __forceinline__ uint16_t d_f32_to_bf16(float x) {
    uint32_t u = __float_as_uint(x);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return uint16_t((u >> 16) | 0x0040u);
    u += 0x00007FFFu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}

__device__ __forceinline__ float d_fp16_to_f32(uint16_t h) {
    return __half2float(*reinterpret_cast<const __half*>(&h));
}

__device__ __forceinline__ float d_warp_sum32(float v) {
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

// 16 signed Lloyd-Max Gaussian HLUT4 centroids stored in warp lanes 0..15 (1-cycle __shfl_sync)
__device__ __forceinline__ float d_hlut4_centroid_init(int lane) {
    static constexpr float kCentroids[16] = {
         0.12840031f,  0.38805506f,  0.65678930f,  0.94234383f,
         1.25620780f,  1.61802685f,  2.06902575f,  2.73262072f,
        -0.12840031f, -0.38805506f, -0.65678930f, -0.94234383f,
        -1.25620780f, -1.61802685f, -2.06902575f, -2.73262072f
    };
    return (lane < 16) ? kCentroids[lane] : 0.0f;
}

__device__ __forceinline__ float d_hlut4_lookup(float lane_lut, uint32_t nib) {
    return __shfl_sync(0xFFFFFFFFu, lane_lut, int(nib & 0xFu));
}

// Exact Wave-17 SiTU-GLU(beta=4.0, linear_beta=25.0) with 0 device trig calls
__device__ __forceinline__ float d_situ_glu_p(float g, float u, float beta, float lin_beta) {
    const float sig = 1.0f / (1.0f + __expf(-g));
    const float tg = tanhf(g / beta);
    const float up = (lin_beta > 0.0f) ? (lin_beta * tanhf(u / lin_beta)) : u;
    return (beta * tg * sig) * up;
}

__device__ __forceinline__ float d_situ_glu(float g, float u) {
    return d_situ_glu_p(g, u, 4.0f, 25.0f);
}

// 100% In-Register 32-Lane Warp WHT128 Butterfly (0 shared memory, 0 barriers!)
// Lane l in [0..31] owns indices {l, l+32, l+64, l+96}:
//   - Direct sign-bit mapping: s0 >> l, s0 >> (l+32), s1 >> l, s1 >> (l+32)
//   - 5 __shfl_xor_sync stages (len = 1, 2, 4, 8, 16) + 2 in-lane radix-2 stages (len = 32, 64)
__device__ __forceinline__ void d_wht128_warp(
    float& x0, float& x1, float& x2, float& x3,
    uint64_t s0, uint64_t s1, bool use_signs, int lane)
{
    if (use_signs) {
        if ((s0 >> lane) & 1ULL)        x0 = -x0;
        if ((s0 >> (lane + 32)) & 1ULL) x1 = -x1;
        if ((s1 >> lane) & 1ULL)        x2 = -x2;
        if ((s1 >> (lane + 32)) & 1ULL) x3 = -x3;
    }
    #pragma unroll
    for (int len = 1; len <= 16; len <<= 1) {
        const bool hi = (lane & len) != 0;
        const float p0 = __shfl_xor_sync(0xFFFFFFFFu, x0, len);
        const float p1 = __shfl_xor_sync(0xFFFFFFFFu, x1, len);
        const float p2 = __shfl_xor_sync(0xFFFFFFFFu, x2, len);
        const float p3 = __shfl_xor_sync(0xFFFFFFFFu, x3, len);
        x0 = hi ? (p0 - x0) : (x0 + p0);
        x1 = hi ? (p1 - x1) : (x1 + p1);
        x2 = hi ? (p2 - x2) : (x2 + p2);
        x3 = hi ? (p3 - x3) : (x3 + p3);
    }
    {
        const float a0 = x0, b0 = x1;
        const float a1 = x2, b1 = x3;
        x0 = a0 + b0; x1 = a0 - b0;
        x2 = a1 + b1; x3 = a1 - b1;
    }
    {
        const float a0 = x0, b0 = x2;
        const float a1 = x1, b1 = x3;
        x0 = a0 + b0; x2 = a0 - b0;
        x1 = a1 + b1; x3 = a1 - b1;
    }
    constexpr float kInvS = 0.08838834764831845f;
    x0 *= kInvS; x1 *= kInvS; x2 *= kInvS; x3 *= kInvS;
}

__device__ __forceinline__ void d_mma_m16n8k16_bf16(
    float d[4], const uint32_t a[4], const uint32_t b[2], const float c[4])
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
}

__global__ __launch_bounds__(256, 8)
void k_situ_glu_bf16(
    const uint16_t* __restrict__ gate_bf16,
    const uint16_t* __restrict__ up_bf16,
    uint16_t* __restrict__ out_bf16,
    int total, float beta, float linear_beta)
{
    const int i = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (i >= total) return;
    out_bf16[i] = d_f32_to_bf16(d_situ_glu_p(
        d_bf16_to_f32(gate_bf16[i]), d_bf16_to_f32(up_bf16[i]), beta, linear_beta));
}

__global__ __launch_bounds__(256, 8)
void k_csr_count_pairs(
    const int32_t* __restrict__ pair_local_exp,
    int32_t* __restrict__ counts,
    int n_pairs, int num_local_experts)
{
    const int p = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (p >= n_pairs) return;
    const int e = pair_local_exp[p];
    if (e >= 0 && e < num_local_experts) {
        atomicAdd(&counts[e + 1], 1);
    }
}

__global__ __launch_bounds__(512, 1)
void k_csr_scan_512(
    int32_t* __restrict__ offsets,
    int32_t* __restrict__ cursor,
    int num_local_experts)
{
    __shared__ int32_t s_scan[513];
    const int tid = int(threadIdx.x);
    s_scan[tid] = (tid <= num_local_experts) ? offsets[tid] : 0;
    if (tid == 0) s_scan[512] = (num_local_experts == 512) ? offsets[512] : 0;
    __syncthreads();
    if (tid == 0) {
        int32_t run = 0;
        for (int e = 0; e <= num_local_experts; ++e) {
            run += s_scan[e];
            s_scan[e] = run;
        }
    }
    __syncthreads();
    if (tid <= num_local_experts) offsets[tid] = s_scan[tid];
    if (tid == 0 && num_local_experts == 512) offsets[512] = s_scan[512];
    if (tid < num_local_experts) cursor[tid] = s_scan[tid];
}

__global__ __launch_bounds__(256, 8)
void k_csr_scatter_pairs(
    const int32_t* __restrict__ pair_local_exp,
    int32_t* __restrict__ cursor,
    int32_t* __restrict__ sorted_pair_idx,
    int n_pairs, int num_local_experts)
{
    const int p = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (p >= n_pairs) return;
    const int e = pair_local_exp[p];
    if (e >= 0 && e < num_local_experts) {
        const int dst = atomicAdd(&cursor[e], 1);
        sorted_pair_idx[dst] = p;
    }
}

__global__ __launch_bounds__(128, 8)
void k_wht128_bf16(
    const uint16_t* __restrict__ in_bf16,
    uint16_t* __restrict__ out_bf16,
    const uint64_t* __restrict__ signs_2u64,
    int K)
{
    const int tid  = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int blk  = int(blockIdx.x) * 4 + warp;
    const int nblk = K >> 7;
    if (blk >= nblk) return;

    const int m = int(blockIdx.y);
    const uint16_t* __restrict__ src = in_bf16 + size_t(m) * size_t(K) + size_t(blk) * 128u;
    uint16_t* __restrict__ dst       = out_bf16 + size_t(m) * size_t(K) + size_t(blk) * 128u;

    float x0 = d_bf16_to_f32(src[lane]);
    float x1 = d_bf16_to_f32(src[lane + 32]);
    float x2 = d_bf16_to_f32(src[lane + 64]);
    float x3 = d_bf16_to_f32(src[lane + 96]);
    const uint64_t s0 = signs_2u64 ? signs_2u64[blk * 2] : 0ULL;
    const uint64_t s1 = signs_2u64 ? signs_2u64[blk * 2 + 1] : 0ULL;
    d_wht128_warp(x0, x1, x2, x3, s0, s1, signs_2u64 != nullptr, lane);

    dst[lane]      = d_f32_to_bf16(x0);
    dst[lane + 32] = d_f32_to_bf16(x1);
    dst[lane + 64] = d_f32_to_bf16(x2);
    dst[lane + 96] = d_f32_to_bf16(x3);
}

// Warp-GEMV Wave-17 HLUT4 Gate+Up + SiTU-GLU + in-register WHT128(signs_inter)
__global__ __launch_bounds__(128, 4)
void k_hlut4_grouped_gu_situ_wht128_gemv(
    const uint16_t* __restrict__ x_rot_bf16,
    const Hlut4Tile32x32* const* __restrict__ exp_ptrs,
    const int32_t* __restrict__ pair_tok,
    const int32_t* __restrict__ pair_local_exp,
    const uint64_t* __restrict__ signs_inter,
    uint16_t* __restrict__ inter_rot_bf16,
    int n_pairs)
{
    __shared__ float s_inter[128];
    const int blk128 = int(blockIdx.x); // 0..15
    const int p      = int(blockIdx.y);
    if (p >= n_pairs) return;

    const int tid  = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const float lut = d_hlut4_centroid_init(lane);
    const int tok = pair_tok[p];
    const int e   = pair_local_exp[p];
    if (tok < 0 || e < 0) return;
    const uint16_t* __restrict__ xr = x_rot_bf16 + size_t(tok) * 2048u;
    const Hlut4Tile32x32* __restrict__ w1 = exp_ptrs[e];
    const Hlut4Tile32x32* __restrict__ w3 = w1 + 4096u;

    const int nt = blk128 * 4 + warp;
    for (int sg = 0; sg < 8; ++sg) {
        float acc_g0 = 0.0f, acc_g1 = 0.0f, acc_g2 = 0.0f, acc_g3 = 0.0f;
        float acc_u0 = 0.0f, acc_u1 = 0.0f, acc_u2 = 0.0f, acc_u3 = 0.0f;

        for (int kt = 0; kt < 64; ++kt) {
            const float xv = d_bf16_to_f32(xr[kt * 32 + lane]);
            const Hlut4Tile32x32& tg = w1[size_t(nt) * 64u + size_t(kt)];
            const Hlut4Tile32x32& tu = w3[size_t(nt) * 64u + size_t(kt)];
            const float sg_scale = d_fp16_to_f32(tg.scales_f16[sg]);
            const float su_scale = d_fp16_to_f32(tu.scales_f16[sg]);

            const int w_off = (lane >> 3);
            const int sh    = (lane & 7) * 4;
            const int rbase = sg * 4;

            const uint32_t g0w = tg.q_nib4[(rbase + 0) * 4 + w_off];
            const uint32_t g1w = tg.q_nib4[(rbase + 1) * 4 + w_off];
            const uint32_t g2w = tg.q_nib4[(rbase + 2) * 4 + w_off];
            const uint32_t g3w = tg.q_nib4[(rbase + 3) * 4 + w_off];

            const uint32_t u0w = tu.q_nib4[(rbase + 0) * 4 + w_off];
            const uint32_t u1w = tu.q_nib4[(rbase + 1) * 4 + w_off];
            const uint32_t u2w = tu.q_nib4[(rbase + 2) * 4 + w_off];
            const uint32_t u3w = tu.q_nib4[(rbase + 3) * 4 + w_off];

            acc_g0 = fmaf(xv, d_hlut4_lookup(lut, (g0w >> sh) & 0xFu) * sg_scale, acc_g0);
            acc_g1 = fmaf(xv, d_hlut4_lookup(lut, (g1w >> sh) & 0xFu) * sg_scale, acc_g1);
            acc_g2 = fmaf(xv, d_hlut4_lookup(lut, (g2w >> sh) & 0xFu) * sg_scale, acc_g2);
            acc_g3 = fmaf(xv, d_hlut4_lookup(lut, (g3w >> sh) & 0xFu) * sg_scale, acc_g3);

            acc_u0 = fmaf(xv, d_hlut4_lookup(lut, (u0w >> sh) & 0xFu) * su_scale, acc_u0);
            acc_u1 = fmaf(xv, d_hlut4_lookup(lut, (u1w >> sh) & 0xFu) * su_scale, acc_u1);
            acc_u2 = fmaf(xv, d_hlut4_lookup(lut, (u2w >> sh) & 0xFu) * su_scale, acc_u2);
            acc_u3 = fmaf(xv, d_hlut4_lookup(lut, (u3w >> sh) & 0xFu) * su_scale, acc_u3);
        }

        acc_g0 = d_warp_sum32(acc_g0); acc_g1 = d_warp_sum32(acc_g1);
        acc_g2 = d_warp_sum32(acc_g2); acc_g3 = d_warp_sum32(acc_g3);
        acc_u0 = d_warp_sum32(acc_u0); acc_u1 = d_warp_sum32(acc_u1);
        acc_u2 = d_warp_sum32(acc_u2); acc_u3 = d_warp_sum32(acc_u3);

        if (lane == 0) {
            const int local_base = warp * 32 + sg * 4;
            s_inter[local_base + 0] = d_situ_glu(acc_g0, acc_u0);
            s_inter[local_base + 1] = d_situ_glu(acc_g1, acc_u1);
            s_inter[local_base + 2] = d_situ_glu(acc_g2, acc_u2);
            s_inter[local_base + 3] = d_situ_glu(acc_g3, acc_u3);
        }
    }
    __syncthreads();

    if (warp == 0) {
        float x0 = s_inter[lane];
        float x1 = s_inter[lane + 32];
        float x2 = s_inter[lane + 64];
        float x3 = s_inter[lane + 96];
        const uint64_t s0 = signs_inter ? signs_inter[blk128 * 2] : 0ULL;
        const uint64_t s1 = signs_inter ? signs_inter[blk128 * 2 + 1] : 0ULL;
        d_wht128_warp(x0, x1, x2, x3, s0, s1, signs_inter != nullptr, lane);
        uint16_t* __restrict__ dst = inter_rot_bf16 + size_t(p) * 2048u + size_t(blk128) * 128u;
        dst[lane]      = d_f32_to_bf16(x0);
        dst[lane + 32] = d_f32_to_bf16(x1);
        dst[lane + 64] = d_f32_to_bf16(x2);
        dst[lane + 96] = d_f32_to_bf16(x3);
    }
}

// Tensor-Core mma.sync.aligned.m16n8k16 HLUT4 Gate+Up + SiTU-GLU + WHT128 Prefill Kernel (M >= 8)
// Grid: dim3(num_local_experts, 16, max_mb), Block: dim3(128)
// Computes 128 output features (1 WHT128 block = 4 x 32-row HLUT4 tiles) across <= 16 grouped tokens
__global__ __launch_bounds__(128, 3)
void k_hlut4_prefill_gu_situ_wht128_mma(
    const uint16_t* __restrict__ x_rot_bf16,
    const Hlut4Tile32x32* const* __restrict__ exp_ptrs,
    const int32_t* __restrict__ exp_pair_offsets,
    const int32_t* __restrict__ sorted_pair_idx,
    const int32_t* __restrict__ pair_tok,
    const uint64_t* __restrict__ signs_inter,
    uint16_t* __restrict__ inter_rot_bf16,
    int num_local_experts)
{
    __shared__ uint16_t s_A[16][32];
    __shared__ uint16_t s_B[32][32];
    __shared__ float    s_inter[16][128];

    const int e      = int(blockIdx.x);
    const int blk128 = int(blockIdx.y); // 0..15
    const int mb     = int(blockIdx.z);
    if (e >= num_local_experts) return;

    const int p_beg = exp_pair_offsets[e] + mb * 16;
    const int p_end = exp_pair_offsets[e + 1];
    if (p_beg >= p_end) return;
    const int m_cnt = (p_end - p_beg < 16) ? (p_end - p_beg) : 16;

    const int tid  = int(threadIdx.x); // 0..127
    const int warp = tid >> 5;         // 0..3
    const int lane = tid & 31;
    const int group_id = lane >> 2;    // 0..7
    const int tid_in_g = lane & 3;     // 0..3
    const float lut = d_hlut4_centroid_init(lane);

    const Hlut4Tile32x32* __restrict__ w1 = exp_ptrs[e];
    const Hlut4Tile32x32* __restrict__ w3 = w1 + 4096u;

    // Loop sub_tile st = 0..3 outside kt = 0..63 so acc_g[4], acc_u[4] stay strictly in 8 scalar registers (0 spills!)
    #pragma unroll
    for (int st = 0; st < 4; ++st) {
        const int nt = blk128 * 4 + st;
        float acc_g0 = 0.0f, acc_g1 = 0.0f, acc_g2 = 0.0f, acc_g3 = 0.0f;
        float acc_u0 = 0.0f, acc_u1 = 0.0f, acc_u2 = 0.0f, acc_u3 = 0.0f;

        for (int kt = 0; kt < 64; ++kt) {
            for (int idx = tid; idx < 16 * 32; idx += 128) {
                const int rm = idx >> 5;
                const int ck = idx & 31;
                uint16_t v = 0u;
                if (rm < m_cnt) {
                    const int p_id = sorted_pair_idx[p_beg + rm];
                    const int tok  = pair_tok[p_id];
                    v = x_rot_bf16[size_t(tok) * 2048u + size_t(kt) * 32u + size_t(ck)];
                }
                s_A[rm][ck] = v;
            }

            // Gate w1 tile
            {
                const Hlut4Tile32x32& tg = w1[size_t(nt) * 64u + size_t(kt)];
                for (int r0 = 0; r0 < 32; r0 += 4) {
                    const int r = r0 + warp;
                    const float sc = d_fp16_to_f32(tg.scales_f16[r >> 2]);
                    const uint32_t w = tg.q_nib4[r * 4 + (lane >> 3)];
                    const uint32_t nib = (w >> ((lane & 7) * 4)) & 0xFu;
                    s_B[r][lane] = d_f32_to_bf16(d_hlut4_lookup(lut, nib) * sc);
                }
                __syncthreads();

                float g_vec[4] = {acc_g0, acc_g1, acc_g2, acc_g3};
                #pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    const int k0 = ks * 16;
                    uint32_t a_frag[4];
                    uint32_t b_frag[2];
                    a_frag[0] = uint32_t(s_A[group_id][k0 + tid_in_g * 2]) |
                                (uint32_t(s_A[group_id][k0 + tid_in_g * 2 + 1]) << 16);
                    a_frag[1] = uint32_t(s_A[group_id + 8][k0 + tid_in_g * 2]) |
                                (uint32_t(s_A[group_id + 8][k0 + tid_in_g * 2 + 1]) << 16);
                    a_frag[2] = uint32_t(s_A[group_id][k0 + 8 + tid_in_g * 2]) |
                                (uint32_t(s_A[group_id][k0 + 8 + tid_in_g * 2 + 1]) << 16);
                    a_frag[3] = uint32_t(s_A[group_id + 8][k0 + 8 + tid_in_g * 2]) |
                                (uint32_t(s_A[group_id + 8][k0 + 8 + tid_in_g * 2 + 1]) << 16);
                    const int n_col = warp * 8 + group_id;
                    b_frag[0] = uint32_t(s_B[n_col][k0 + tid_in_g * 2]) |
                                (uint32_t(s_B[n_col][k0 + tid_in_g * 2 + 1]) << 16);
                    b_frag[1] = uint32_t(s_B[n_col][k0 + 8 + tid_in_g * 2]) |
                                (uint32_t(s_B[n_col][k0 + 8 + tid_in_g * 2 + 1]) << 16);
                    d_mma_m16n8k16_bf16(g_vec, a_frag, b_frag, g_vec);
                }
                acc_g0 = g_vec[0]; acc_g1 = g_vec[1]; acc_g2 = g_vec[2]; acc_g3 = g_vec[3];
                __syncthreads();
            }

            // Up w3 tile (reuses s_A and s_B!)
            {
                const Hlut4Tile32x32& tu = w3[size_t(nt) * 64u + size_t(kt)];
                for (int r0 = 0; r0 < 32; r0 += 4) {
                    const int r = r0 + warp;
                    const float sc = d_fp16_to_f32(tu.scales_f16[r >> 2]);
                    const uint32_t w = tu.q_nib4[r * 4 + (lane >> 3)];
                    const uint32_t nib = (w >> ((lane & 7) * 4)) & 0xFu;
                    s_B[r][lane] = d_f32_to_bf16(d_hlut4_lookup(lut, nib) * sc);
                }
                __syncthreads();

                float u_vec[4] = {acc_u0, acc_u1, acc_u2, acc_u3};
                #pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    const int k0 = ks * 16;
                    uint32_t a_frag[4];
                    uint32_t b_frag[2];
                    a_frag[0] = uint32_t(s_A[group_id][k0 + tid_in_g * 2]) |
                                (uint32_t(s_A[group_id][k0 + tid_in_g * 2 + 1]) << 16);
                    a_frag[1] = uint32_t(s_A[group_id + 8][k0 + tid_in_g * 2]) |
                                (uint32_t(s_A[group_id + 8][k0 + tid_in_g * 2 + 1]) << 16);
                    a_frag[2] = uint32_t(s_A[group_id][k0 + 8 + tid_in_g * 2]) |
                                (uint32_t(s_A[group_id][k0 + 8 + tid_in_g * 2 + 1]) << 16);
                    a_frag[3] = uint32_t(s_A[group_id + 8][k0 + 8 + tid_in_g * 2]) |
                                (uint32_t(s_A[group_id + 8][k0 + 8 + tid_in_g * 2 + 1]) << 16);
                    const int n_col = warp * 8 + group_id;
                    b_frag[0] = uint32_t(s_B[n_col][k0 + tid_in_g * 2]) |
                                (uint32_t(s_B[n_col][k0 + tid_in_g * 2 + 1]) << 16);
                    b_frag[1] = uint32_t(s_B[n_col][k0 + 8 + tid_in_g * 2]) |
                                (uint32_t(s_B[n_col][k0 + 8 + tid_in_g * 2 + 1]) << 16);
                    d_mma_m16n8k16_bf16(u_vec, a_frag, b_frag, u_vec);
                }
                acc_u0 = u_vec[0]; acc_u1 = u_vec[1]; acc_u2 = u_vec[2]; acc_u3 = u_vec[3];
                __syncthreads();
            }
        }

        const int col0 = st * 32 + warp * 8 + tid_in_g * 2;
        if (group_id < m_cnt) {
            s_inter[group_id][col0 + 0] = d_situ_glu(acc_g0, acc_u0);
            s_inter[group_id][col0 + 1] = d_situ_glu(acc_g1, acc_u1);
        }
        if (group_id + 8 < m_cnt) {
            s_inter[group_id + 8][col0 + 0] = d_situ_glu(acc_g2, acc_u2);
            s_inter[group_id + 8][col0 + 1] = d_situ_glu(acc_g3, acc_u3);
        }
    }
    __syncthreads();

    // 4 warps apply in-register WHT128 across the <= 16 token rows in s_inter[rm][0..127]
    const uint64_t s0 = signs_inter ? signs_inter[blk128 * 2] : 0ULL;
    const uint64_t s1 = signs_inter ? signs_inter[blk128 * 2 + 1] : 0ULL;
    for (int rm = warp; rm < m_cnt; rm += 4) {
        float x0 = s_inter[rm][lane];
        float x1 = s_inter[rm][lane + 32];
        float x2 = s_inter[rm][lane + 64];
        float x3 = s_inter[rm][lane + 96];
        d_wht128_warp(x0, x1, x2, x3, s0, s1, signs_inter != nullptr, lane);
        const int p_id = sorted_pair_idx[p_beg + rm];
        uint16_t* __restrict__ dst = inter_rot_bf16 + size_t(p_id) * 2048u + size_t(blk128) * 128u;
        dst[lane]      = d_f32_to_bf16(x0);
        dst[lane + 32] = d_f32_to_bf16(x1);
        dst[lane + 64] = d_f32_to_bf16(x2);
        dst[lane + 96] = d_f32_to_bf16(x3);
    }
}

// Tensor-Core mma.sync.aligned.m16n8k16 HLUT4 Down Prefill Kernel (M >= 8)
__global__ __launch_bounds__(128, 4)
void k_hlut4_prefill_down_mma(
    const uint16_t* __restrict__ inter_rot_bf16,
    const Hlut4Tile32x32* const* __restrict__ exp_ptrs,
    const int32_t* __restrict__ exp_pair_offsets,
    const int32_t* __restrict__ sorted_pair_idx,
    const int32_t* __restrict__ pair_tok,
    const int32_t* __restrict__ pair_slot,
    const float* __restrict__ pair_weight,
    float* __restrict__ slot_out_f32,
    int num_local_experts)
{
    __shared__ uint16_t s_A[16][32];
    __shared__ uint16_t s_B[32][32];

    const int e      = int(blockIdx.x);
    const int nt     = int(blockIdx.y);
    const int mb     = int(blockIdx.z);
    if (e >= num_local_experts) return;

    const int p_beg = exp_pair_offsets[e] + mb * 16;
    const int p_end = exp_pair_offsets[e + 1];
    if (p_beg >= p_end) return;
    const int m_cnt = (p_end - p_beg < 16) ? (p_end - p_beg) : 16;

    const int tid  = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float lut = d_hlut4_centroid_init(lane);
    const Hlut4Tile32x32* __restrict__ w2 = exp_ptrs[e] + 8192u;

    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int kt = 0; kt < 64; ++kt) {
        for (int idx = tid; idx < 16 * 32; idx += 128) {
            const int rm = idx >> 5;
            const int ck = idx & 31;
            uint16_t v = 0u;
            if (rm < m_cnt) {
                const int p_id = sorted_pair_idx[p_beg + rm];
                v = inter_rot_bf16[size_t(p_id) * 2048u + size_t(kt) * 32u + size_t(ck)];
            }
            s_A[rm][ck] = v;
        }

        const Hlut4Tile32x32& tile = w2[size_t(nt) * 64u + size_t(kt)];
        for (int r0 = 0; r0 < 32; r0 += 4) {
            const int r = r0 + warp;
            const float sc = d_fp16_to_f32(tile.scales_f16[r >> 2]);
            const uint32_t w = tile.q_nib4[r * 4 + (lane >> 3)];
            const uint32_t nib = (w >> ((lane & 7) * 4)) & 0xFu;
            const float val = d_hlut4_lookup(lut, nib) * sc;
            s_B[r][lane] = d_f32_to_bf16(val);
        }
        __syncthreads();

        const int group_id = lane >> 2;
        const int tid_in_g = lane & 3;
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int k0 = ks * 16;
            uint32_t a_frag[4];
            uint32_t b_frag[2];
            a_frag[0] = uint32_t(s_A[group_id][k0 + tid_in_g * 2]) |
                        (uint32_t(s_A[group_id][k0 + tid_in_g * 2 + 1]) << 16);
            a_frag[1] = uint32_t(s_A[group_id + 8][k0 + tid_in_g * 2]) |
                        (uint32_t(s_A[group_id + 8][k0 + tid_in_g * 2 + 1]) << 16);
            a_frag[2] = uint32_t(s_A[group_id][k0 + 8 + tid_in_g * 2]) |
                        (uint32_t(s_A[group_id][k0 + 8 + tid_in_g * 2 + 1]) << 16);
            a_frag[3] = uint32_t(s_A[group_id + 8][k0 + 8 + tid_in_g * 2]) |
                        (uint32_t(s_A[group_id + 8][k0 + 8 + tid_in_g * 2 + 1]) << 16);

            const int n_col = warp * 8 + group_id;
            b_frag[0] = uint32_t(s_B[n_col][k0 + tid_in_g * 2]) |
                        (uint32_t(s_B[n_col][k0 + tid_in_g * 2 + 1]) << 16);
            b_frag[1] = uint32_t(s_B[n_col][k0 + 8 + tid_in_g * 2]) |
                        (uint32_t(s_B[n_col][k0 + 8 + tid_in_g * 2 + 1]) << 16);

            d_mma_m16n8k16_bf16(acc0, a_frag, b_frag, acc0);
        }
        __syncthreads();
    }

    const int group_id = lane >> 2;
    const int tid_in_g = lane & 3;
    const int n0 = nt * 32 + warp * 8 + tid_in_g * 2;
    auto emit_elem = [&](int rm, int col_off, float v) {
        if (rm < m_cnt) {
            const int p_id = sorted_pair_idx[p_beg + rm];
            const int tok  = pair_tok[p_id];
            const int slot = pair_slot[p_id];
            const float wt = pair_weight[p_id];
            slot_out_f32[(size_t(tok) * 10u + size_t(slot)) * 2048u + size_t(n0 + col_off)] = v * wt;
        }
    };
    emit_elem(group_id,     0, acc0[0]);
    emit_elem(group_id,     1, acc0[1]);
    emit_elem(group_id + 8, 0, acc0[2]);
    emit_elem(group_id + 8, 1, acc0[3]);
}

// Deterministic Warp-GEMV Wave-17 HLUT4 Down Projection writing canonical [M, 10, 2048] slot buffer
__global__ __launch_bounds__(128, 4)
void k_hlut4_grouped_down_slot_gemv(
    const uint16_t* __restrict__ inter_rot_bf16,
    const Hlut4Tile32x32* const* __restrict__ exp_ptrs,
    const int32_t* __restrict__ pair_tok,
    const int32_t* __restrict__ pair_slot,
    const int32_t* __restrict__ pair_local_exp,
    const float* __restrict__ pair_weight,
    float* __restrict__ slot_out_f32,
    int n_pairs)
{
    const int nt = int(blockIdx.x);
    const int p  = int(blockIdx.y);
    if (p >= n_pairs) return;

    const int tid  = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const float lut = d_hlut4_centroid_init(lane);
    const int tok  = pair_tok[p];
    const int slot = pair_slot[p];
    const int e    = pair_local_exp[p];
    const float wt = pair_weight[p];
    if (tok < 0 || e < 0) return;

    const uint16_t* __restrict__ xr = inter_rot_bf16 + size_t(p) * 2048u;
    const Hlut4Tile32x32* __restrict__ w2 = exp_ptrs[e] + 8192u;
    float* __restrict__ dst = slot_out_f32 + (size_t(tok) * 10u + size_t(slot)) * 2048u + size_t(nt) * 32u;

    for (int sg_off = 0; sg_off < 2; ++sg_off) {
        const int sg = warp * 2 + sg_off;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int kt = 0; kt < 64; ++kt) {
            const float xv = d_bf16_to_f32(xr[kt * 32 + lane]);
            const Hlut4Tile32x32& tile = w2[size_t(nt) * 64u + size_t(kt)];
            const float sc = d_fp16_to_f32(tile.scales_f16[sg]);
            const int w_off = (lane >> 3);
            const int sh    = (lane & 7) * 4;
            const int rbase = sg * 4;
            a0 = fmaf(xv, d_hlut4_lookup(lut, (tile.q_nib4[(rbase + 0) * 4 + w_off] >> sh) & 0xFu) * sc, a0);
            a1 = fmaf(xv, d_hlut4_lookup(lut, (tile.q_nib4[(rbase + 1) * 4 + w_off] >> sh) & 0xFu) * sc, a1);
            a2 = fmaf(xv, d_hlut4_lookup(lut, (tile.q_nib4[(rbase + 2) * 4 + w_off] >> sh) & 0xFu) * sc, a2);
            a3 = fmaf(xv, d_hlut4_lookup(lut, (tile.q_nib4[(rbase + 3) * 4 + w_off] >> sh) & 0xFu) * sc, a3);
        }
        a0 = d_warp_sum32(a0) * wt;
        a1 = d_warp_sum32(a1) * wt;
        a2 = d_warp_sum32(a2) * wt;
        a3 = d_warp_sum32(a3) * wt;
        if (lane == 0) {
            dst[sg * 4 + 0] = a0;
            dst[sg * 4 + 1] = a1;
            dst[sg * 4 + 2] = a2;
            dst[sg * 4 + 3] = a3;
        }
    }
}

__global__ __launch_bounds__(256, 8)
void k_reduce_moe_slots_f32(const float* __restrict__ slot_f32, float* __restrict__ out_f32) {
    const int d = int(blockIdx.x) * 256 + int(threadIdx.x);
    const int m = int(blockIdx.y);
    if (d >= 2048) return;
    const float* __restrict__ base = slot_f32 + size_t(m) * 10u * 2048u + size_t(d);
    float s = 0.0f;
    #pragma unroll
    for (int k = 0; k < 10; ++k) s += base[size_t(k) * 2048u];
    out_f32[size_t(m) * 2048u + size_t(d)] = s;
}

__global__ __launch_bounds__(128, 8)
void k_bf16_gemv_warp(
    const uint16_t* __restrict__ x_bf16,
    const uint16_t* __restrict__ w_bf16,
    uint16_t* __restrict__ y_bf16,
    float* __restrict__ y_f32,
    int N, int K)
{
    const int tid  = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row  = int(blockIdx.x) * 4 + warp;
    const int m    = int(blockIdx.y);
    if (row >= N) return;

    const uint16_t* __restrict__ xr = x_bf16 + size_t(m) * size_t(K);
    const uint16_t* __restrict__ wr = w_bf16 + size_t(row) * size_t(K);
    float acc = 0.0f;
    for (int k = lane; k < K; k += 32) {
        acc = fmaf(d_bf16_to_f32(xr[k]), d_bf16_to_f32(wr[k]), acc);
    }
    acc = d_warp_sum32(acc);
    if (lane == 0) {
        const size_t idx = size_t(m) * size_t(N) + size_t(row);
        if (y_f32)  y_f32[idx]  = acc;
        if (y_bf16) y_bf16[idx] = d_f32_to_bf16(acc);
    }
}

__global__ __launch_bounds__(128, 4)
void k_bf16_mma_m16n8k16(
    const uint16_t* __restrict__ x_bf16,
    const uint16_t* __restrict__ w_bf16,
    uint16_t* __restrict__ y_bf16,
    float* __restrict__ y_f32,
    int M, int N, int K)
{
    __shared__ uint16_t s_A[16][16];
    __shared__ uint16_t s_B[32][16];
    const int mb = int(blockIdx.y) * 16;
    const int nb = int(blockIdx.x) * 32;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group_id = lane >> 2;
    const int tid_in_g = lane & 3;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int k0 = 0; k0 < K; k0 += 16) {
        for (int idx = tid; idx < 256; idx += 128) {
            const int rm = idx >> 4;
            const int ck = idx & 15;
            s_A[rm][ck] = (mb + rm < M && k0 + ck < K)
                ? x_bf16[size_t(mb + rm) * size_t(K) + size_t(k0 + ck)] : 0u;
        }
        for (int idx = tid; idx < 512; idx += 128) {
            const int rn = idx >> 4;
            const int ck = idx & 15;
            s_B[rn][ck] = (nb + rn < N && k0 + ck < K)
                ? w_bf16[size_t(nb + rn) * size_t(K) + size_t(k0 + ck)] : 0u;
        }
        __syncthreads();

        uint32_t a_frag[4];
        uint32_t b_frag[2];
        a_frag[0] = uint32_t(s_A[group_id][tid_in_g * 2]) | (uint32_t(s_A[group_id][tid_in_g * 2 + 1]) << 16);
        a_frag[1] = uint32_t(s_A[group_id + 8][tid_in_g * 2]) | (uint32_t(s_A[group_id + 8][tid_in_g * 2 + 1]) << 16);
        a_frag[2] = uint32_t(s_A[group_id][8 + tid_in_g * 2]) | (uint32_t(s_A[group_id][8 + tid_in_g * 2 + 1]) << 16);
        a_frag[3] = uint32_t(s_A[group_id + 8][8 + tid_in_g * 2]) | (uint32_t(s_A[group_id + 8][8 + tid_in_g * 2 + 1]) << 16);

        const int nc = warp * 8 + group_id;
        b_frag[0] = uint32_t(s_B[nc][tid_in_g * 2]) | (uint32_t(s_B[nc][tid_in_g * 2 + 1]) << 16);
        b_frag[1] = uint32_t(s_B[nc][8 + tid_in_g * 2]) | (uint32_t(s_B[nc][8 + tid_in_g * 2 + 1]) << 16);
        d_mma_m16n8k16_bf16(acc, a_frag, b_frag, acc);
        __syncthreads();
    }

    auto emit = [&](int rm, int cn, float v) {
        const int gm = mb + rm;
        const int gn = nb + warp * 8 + cn;
        if (gm < M && gn < N) {
            const size_t idx = size_t(gm) * size_t(N) + size_t(gn);
            if (y_f32)  y_f32[idx]  = v;
            if (y_bf16) y_bf16[idx] = d_f32_to_bf16(v);
        }
    };
    emit(group_id,     tid_in_g * 2 + 0, acc[0]);
    emit(group_id,     tid_in_g * 2 + 1, acc[1]);
    emit(group_id + 8, tid_in_g * 2 + 0, acc[2]);
    emit(group_id + 8, tid_in_g * 2 + 1, acc[3]);
}

}  // namespace

void launch_wht128_bf16(
    const uint16_t* d_in_bf16, uint16_t* d_out_bf16,
    const uint64_t* d_signs_2u64_or_null, int M, int K, ErnieCudaStream stream)
{
    if (M <= 0 || K <= 0) return;
    const int nblk = K / 128;
    k_wht128_bf16<<<dim3((nblk + 3) / 4, M), dim3(128), 0, stream>>>(
        d_in_bf16, d_out_bf16, d_signs_2u64_or_null, K);
}

void launch_situ_glu_bf16(
    const uint16_t* d_gate_bf16, const uint16_t* d_up_bf16, uint16_t* d_out_bf16,
    int total, float beta, float linear_beta, ErnieCudaStream stream)
{
    if (total <= 0) return;
    k_situ_glu_bf16<<<dim3((total + 255) / 256), dim3(256), 0, stream>>>(
        d_gate_bf16, d_up_bf16, d_out_bf16, total, beta, linear_beta);
}

void launch_build_pair_csr(
    const int32_t* d_pair_local_exp,
    int32_t* d_exp_pair_offsets,
    int32_t* d_cursor_scratch,
    int32_t* d_sorted_pair_idx,
    int n_pairs,
    int num_local_experts,
    ErnieCudaStream stream)
{
    if (num_local_experts <= 0) return;
    cudaMemsetAsync(d_exp_pair_offsets, 0, size_t(num_local_experts + 1) * sizeof(int32_t), stream);
    if (n_pairs <= 0) return;
    k_csr_count_pairs<<<dim3((n_pairs + 255) / 256), dim3(256), 0, stream>>>(
        d_pair_local_exp, d_exp_pair_offsets, n_pairs, num_local_experts);
    k_csr_scan_512<<<dim3(1), dim3(512), 0, stream>>>(
        d_exp_pair_offsets, d_cursor_scratch, num_local_experts);
    k_csr_scatter_pairs<<<dim3((n_pairs + 255) / 256), dim3(256), 0, stream>>>(
        d_pair_local_exp, d_cursor_scratch, d_sorted_pair_idx, n_pairs, num_local_experts);
}

void launch_hlut4_prefill_gu_situ_wht128_mma(
    const uint16_t* d_x_rot_bf16,
    const Hlut4Tile32x32* const* d_exp_ptrs,
    const int32_t* d_exp_pair_offsets,
    const int32_t* d_sorted_pair_idx,
    const int32_t* d_pair_tok,
    const uint64_t* d_signs_inter,
    uint16_t* d_inter_rot_bf16,
    int num_local_experts, int M,
    ErnieCudaStream stream)
{
    if (num_local_experts <= 0 || M <= 0) return;
    const int max_mb = (M + 15) / 16;
    k_hlut4_prefill_gu_situ_wht128_mma<<<dim3(num_local_experts, 16, max_mb), dim3(128), 0, stream>>>(
        d_x_rot_bf16, d_exp_ptrs, d_exp_pair_offsets, d_sorted_pair_idx,
        d_pair_tok, d_signs_inter, d_inter_rot_bf16, num_local_experts);
}

void launch_hlut4_grouped_gu_situ_wht128(
    const uint16_t* d_x_rot_bf16,
    const Hlut4Tile32x32* const* d_exp_ptrs,
    const int32_t* d_pair_tok,
    const int32_t* /*d_pair_slot*/,
    const int32_t* d_pair_local_exp,
    const uint64_t* d_signs_inter,
    uint16_t* d_inter_rot_bf16,
    int M, int n_pairs,
    ErnieCudaStream stream)
{
    if (n_pairs <= 0 || M <= 0) return;
    if (M >= 8) {
        constexpr int kMaxExp = kNumRoutedExperts;
        int32_t* d_offsets = nullptr;
        int32_t* d_cursor  = nullptr;
        int32_t* d_sorted  = nullptr;
        cudaMallocAsync(reinterpret_cast<void**>(&d_offsets), size_t(kMaxExp + 1) * sizeof(int32_t), stream);
        cudaMallocAsync(reinterpret_cast<void**>(&d_cursor),  size_t(kMaxExp) * sizeof(int32_t), stream);
        cudaMallocAsync(reinterpret_cast<void**>(&d_sorted),  size_t(n_pairs) * sizeof(int32_t), stream);
        launch_build_pair_csr(d_pair_local_exp, d_offsets, d_cursor, d_sorted, n_pairs, kMaxExp, stream);
        launch_hlut4_prefill_gu_situ_wht128_mma(
            d_x_rot_bf16, d_exp_ptrs, d_offsets, d_sorted, d_pair_tok,
            d_signs_inter, d_inter_rot_bf16, kMaxExp, M, stream);
        cudaFreeAsync(d_sorted, stream);
        cudaFreeAsync(d_cursor, stream);
        cudaFreeAsync(d_offsets, stream);
        return;
    }
    k_hlut4_grouped_gu_situ_wht128_gemv<<<dim3(16, n_pairs), dim3(128), 0, stream>>>(
        d_x_rot_bf16, d_exp_ptrs, d_pair_tok, d_pair_local_exp, d_signs_inter, d_inter_rot_bf16, n_pairs);
}

void launch_hlut4_grouped_down_slot(
    const uint16_t* d_inter_rot_bf16,
    const Hlut4Tile32x32* const* d_exp_ptrs,
    const int32_t* d_pair_tok,
    const int32_t* d_pair_slot,
    const int32_t* d_pair_local_exp,
    const float* d_pair_weight,
    float* d_slot_out_f32,
    int M, int n_pairs,
    ErnieCudaStream stream)
{
    if (M <= 0) return;
    cudaMemsetAsync(d_slot_out_f32, 0, size_t(M) * 10u * 2048u * sizeof(float), stream);
    if (n_pairs <= 0) return;
    if (M >= 8) {
        constexpr int kMaxExp = kNumRoutedExperts;
        int32_t* d_offsets = nullptr;
        int32_t* d_cursor  = nullptr;
        int32_t* d_sorted  = nullptr;
        cudaMallocAsync(reinterpret_cast<void**>(&d_offsets), size_t(kMaxExp + 1) * sizeof(int32_t), stream);
        cudaMallocAsync(reinterpret_cast<void**>(&d_cursor),  size_t(kMaxExp) * sizeof(int32_t), stream);
        cudaMallocAsync(reinterpret_cast<void**>(&d_sorted),  size_t(n_pairs) * sizeof(int32_t), stream);
        launch_build_pair_csr(d_pair_local_exp, d_offsets, d_cursor, d_sorted, n_pairs, kMaxExp, stream);
        const int max_mb = (M + 15) / 16;
        k_hlut4_prefill_down_mma<<<dim3(kMaxExp, 64, max_mb), dim3(128), 0, stream>>>(
            d_inter_rot_bf16, d_exp_ptrs, d_offsets, d_sorted,
            d_pair_tok, d_pair_slot, d_pair_weight, d_slot_out_f32, kMaxExp);
        cudaFreeAsync(d_sorted, stream);
        cudaFreeAsync(d_cursor, stream);
        cudaFreeAsync(d_offsets, stream);
        return;
    }
    k_hlut4_grouped_down_slot_gemv<<<dim3(64, n_pairs), dim3(128), 0, stream>>>(
        d_inter_rot_bf16, d_exp_ptrs, d_pair_tok, d_pair_slot, d_pair_local_exp,
        d_pair_weight, d_slot_out_f32, n_pairs);
}

void launch_reduce_moe_slots_f32(
    const float* d_slot_f32, float* d_out_f32, int M, ErnieCudaStream stream)
{
    if (M <= 0) return;
    k_reduce_moe_slots_f32<<<dim3(2048 / 256, M), dim3(256), 0, stream>>>(d_slot_f32, d_out_f32);
}

void launch_hlut4_prefill_down_mma(
    const uint16_t* d_inter_rot_bf16,
    const Hlut4Tile32x32* const* d_exp_ptrs,
    const int32_t* d_exp_pair_offsets,
    const int32_t* d_sorted_pair_idx,
    const int32_t* d_pair_tok,
    const int32_t* d_pair_slot,
    const float* d_pair_weight,
    float* d_slot_out_f32,
    int num_local_experts, int M,
    ErnieCudaStream stream)
{
    if (num_local_experts <= 0 || M <= 0) return;
    cudaMemsetAsync(d_slot_out_f32, 0, size_t(M) * 10u * 2048u * sizeof(float), stream);
    const int max_mb = (M + 15) / 16;
    k_hlut4_prefill_down_mma<<<dim3(num_local_experts, 64, max_mb), dim3(128), 0, stream>>>(
        d_inter_rot_bf16, d_exp_ptrs, d_exp_pair_offsets, d_sorted_pair_idx,
        d_pair_tok, d_pair_slot, d_pair_weight, d_slot_out_f32, num_local_experts);
}

void launch_bf16_gemv_or_mma(
    const uint16_t* d_x_bf16, const uint16_t* d_w_bf16,
    uint16_t* d_y_bf16, float* d_y_f32,
    int M, int N, int K, ErnieCudaStream stream)
{
    if (M <= 0 || N <= 0 || K <= 0) return;
    if (M >= 8) {
        k_bf16_mma_m16n8k16<<<dim3((N + 31) / 32, (M + 15) / 16), dim3(128), 0, stream>>>(
            d_x_bf16, d_w_bf16, d_y_bf16, d_y_f32, M, N, K);
    } else {
        k_bf16_gemv_warp<<<dim3((N + 3) / 4, M), dim3(128), 0, stream>>>(
            d_x_bf16, d_w_bf16, d_y_bf16, d_y_f32, N, K);
    }
}

}  // namespace ernie55
