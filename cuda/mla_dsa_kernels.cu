// SPDX-License-Identifier: Apache-2.0
// Pure Blackwell CUDA (sm_120 & sm_121a) Kernels for mHC, HCA (Cut W17.5 M<=8),
// MLA + CP2 Striped 64-Token KV + Online-Softmax LSE Combine, FlashIndexer & Suite 64 2D RoPE.
// Strictly INV-CS-02 (Wave-17 HLUT4) and INV-CS-04 (0 spills, 0 stack frame, 0 device sinf/cosf).

#include "mla_dsa_kernels.cuh"
#include <cuda_bf16.h>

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

__device__ __forceinline__ float d_sigmoid(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ uint4 d_pack_bf16x8(
    float f0, float f1, float f2, float f3, float f4, float f5, float f6, float f7) {
    return make_uint4(
        uint32_t(d_f32_to_bf16(f0)) | (uint32_t(d_f32_to_bf16(f1)) << 16),
        uint32_t(d_f32_to_bf16(f2)) | (uint32_t(d_f32_to_bf16(f3)) << 16),
        uint32_t(d_f32_to_bf16(f4)) | (uint32_t(d_f32_to_bf16(f5)) << 16),
        uint32_t(d_f32_to_bf16(f6)) | (uint32_t(d_f32_to_bf16(f7)) << 16));
}

__device__ __forceinline__ float d_dot8_bf16_u4(uint4 a, uint4 b) {
    float s = d_bf16_to_f32(uint16_t(a.x & 0xFFFFu)) * d_bf16_to_f32(uint16_t(b.x & 0xFFFFu));
    s = fmaf(d_bf16_to_f32(uint16_t(a.x >> 16)), d_bf16_to_f32(uint16_t(b.x >> 16)), s);
    s = fmaf(d_bf16_to_f32(uint16_t(a.y & 0xFFFFu)), d_bf16_to_f32(uint16_t(b.y & 0xFFFFu)), s);
    s = fmaf(d_bf16_to_f32(uint16_t(a.y >> 16)), d_bf16_to_f32(uint16_t(b.y >> 16)), s);
    s = fmaf(d_bf16_to_f32(uint16_t(a.z & 0xFFFFu)), d_bf16_to_f32(uint16_t(b.z & 0xFFFFu)), s);
    s = fmaf(d_bf16_to_f32(uint16_t(a.z >> 16)), d_bf16_to_f32(uint16_t(b.z >> 16)), s);
    s = fmaf(d_bf16_to_f32(uint16_t(a.w & 0xFFFFu)), d_bf16_to_f32(uint16_t(b.w & 0xFFFFu)), s);
    s = fmaf(d_bf16_to_f32(uint16_t(a.w >> 16)), d_bf16_to_f32(uint16_t(b.w >> 16)), s);
    return s;
}

__device__ __forceinline__ uint32_t d_f32_to_ord(float f) {
    uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ __forceinline__ int32_t d_cp2_global_tok(int cp_rank, int32_t lslot) {
    return ((lslot >> 6) << 7) | ((cp_rank & 1) << 6) | (lslot & 63);
}

__device__ __forceinline__ float d_warp_sum32(float v) {
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
}

__device__ __forceinline__ float d_block_sum256(float v, float* s_w8) {
    const int tid = int(threadIdx.x);
    v = d_warp_sum32(v);
    if ((tid & 31) == 0) s_w8[tid >> 5] = v;
    __syncthreads();
    float total = 0.0f;
    if (tid < 32) {
        total = (tid < 8) ? s_w8[tid] : 0.0f;
        total = d_warp_sum32(total);
        if (tid == 0) s_w8[0] = total;
    }
    __syncthreads();
    return s_w8[0];
}

// Suite 64 zero-trig 2D RoPE angle reconstruction from FP64->FP32 host tables
__device__ __forceinline__ void d_rope2d_lookup(
    int32_t pos, int pair_idx,
    const float* __restrict__ cos_hi, const float* __restrict__ sin_hi,
    const float* __restrict__ cos_lo, const float* __restrict__ sin_lo,
    float& out_c, float& out_s)
{
    const int hi = (pos >> 10) & 1023;
    const int lo = pos & 1023;
    const float ch = cos_hi[hi * 32 + pair_idx];
    const float sh = sin_hi[hi * 32 + pair_idx];
    const float cl = cos_lo[lo * 32 + pair_idx];
    const float sl = sin_lo[lo * 32 + pair_idx];
    out_c = fmaf(ch, cl, -(sh * sl));
    out_s = fmaf(sh, cl,   ch * sl);
}

__device__ __forceinline__ bool d_tree_attends8(uint64_t mask_8x8, int m, int j) {
    if (m < 0 || m >= 8 || j < 0 || j >= 8) return false;
    return ((mask_8x8 >> (m * 8 + j)) & 1ULL) != 0ULL;
}

// 32-lane warp WHT128 without sign vector (used by DSA FlashIndexer iq/ik)
__device__ __forceinline__ void d_wht128_nosign_warp(float& x0, float& x1, float& x2, float& x3, int lane) {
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
    { const float a = x0, b = x1; x0 = a + b; x1 = a - b; }
    { const float a = x2, b = x3; x2 = a + b; x3 = a - b; }
    { const float a = x0, b = x2; x0 = a + b; x2 = a - b; }
    { const float a = x1, b = x3; x1 = a + b; x3 = a - b; }
    constexpr float kInvS = 0.08838834764831845f;
    x0 *= kInvS; x1 *= kInvS; x2 *= kInvS; x3 *= kInvS;
}

__global__ __launch_bounds__(256, 4)
void k_rmsnorm_bf16(const uint16_t* __restrict__ in_bf16, const uint16_t* __restrict__ w_bf16,
                    uint16_t* __restrict__ out_bf16, int D, float eps)
{
    __shared__ float s_w[8];
    const int m = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const uint16_t* __restrict__ xr = in_bf16 + size_t(m) * size_t(D);
    uint16_t* __restrict__ yr = out_bf16 + size_t(m) * size_t(D);

    float ss = 0.0f;
    for (int d = tid; d < D; d += 256) {
        const float v = d_bf16_to_f32(xr[d]);
        ss = fmaf(v, v, ss);
    }
    const float tot = d_block_sum256(ss, s_w);
    const float inv = rsqrtf(tot / float(D) + eps);
    for (int d = tid; d < D; d += 256) {
        yr[d] = d_f32_to_bf16(d_bf16_to_f32(xr[d]) * inv * d_bf16_to_f32(w_bf16[d]));
    }
}

__global__ __launch_bounds__(256, 8)
void k_add_bf16_inplace(uint16_t* __restrict__ dst, const uint16_t* __restrict__ src, int total) {
    const int i = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (i < total) dst[i] = d_f32_to_bf16(d_bf16_to_f32(dst[i]) + d_bf16_to_f32(src[i]));
}

__global__ __launch_bounds__(256, 8)
void k_sigmoid_mul_bf16(uint16_t* __restrict__ x, const uint16_t* __restrict__ g, int total) {
    const int i = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (i < total) {
        x[i] = d_f32_to_bf16(d_bf16_to_f32(x[i]) * d_sigmoid(d_bf16_to_f32(g[i])));
    }
}

__global__ __launch_bounds__(256, 8)
void k_multimax_f32(float* __restrict__ logits, int V,
                    const float* __restrict__ r4, const float* __restrict__ t4)
{
    const int v = int(blockIdx.x) * 256 + int(threadIdx.x);
    const int m = int(blockIdx.y);
    if (v >= V) return;
    float x = logits[size_t(m) * size_t(V) + size_t(v)];
    if (isinf(x) && x < 0.0f) return;
    const float a = fmaxf(0.0f, r4[0] - x);
    const float b = fmaxf(0.0f, x - r4[1]);
    const float c = fmaxf(0.0f, r4[2] - x);
    const float d = fmaxf(0.0f, x - r4[3]);
    float y = __fadd_rn(x, __fmul_rn(t4[0], a));
    y = __fadd_rn(y, __fmul_rn(t4[1], b));
    y = __fadd_rn(y, __fmul_rn(t4[2], __fmul_rn(c, c)));
    y = __fadd_rn(y, __fmul_rn(t4[3], __fmul_rn(d, d)));
    logits[size_t(m) * size_t(V) + size_t(v)] = y;
}

__global__ __launch_bounds__(256, 4)
void k_argmax_f32(const float* __restrict__ logits, int32_t* __restrict__ out_id, int V) {
    __shared__ float s_val[256];
    __shared__ int32_t s_idx[256];
    const int m = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const float* __restrict__ row = logits + size_t(m) * size_t(V);
    float bv = -1e38f;
    int32_t bi = 0;
    for (int i = tid; i < V; i += 256) {
        const float v = row[i];
        if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
    }
    s_val[tid] = bv;
    s_idx[tid] = bi;
    __syncthreads();
    for (int s = 128; s >= 1; s >>= 1) {
        if (tid < s) {
            if (s_val[tid + s] > s_val[tid] || (s_val[tid + s] == s_val[tid] && s_idx[tid + s] < s_idx[tid])) {
                s_val[tid] = s_val[tid + s];
                s_idx[tid] = s_idx[tid + s];
            }
        }
        __syncthreads();
    }
    if (tid == 0) out_id[m] = s_idx[0];
}

__device__ __forceinline__ void d_mhc_sinkhorn_in_lds(
    const float* s_mixes24, const float* hc_scale3, const float* hc_base24,
    float* s_pre4, float* s_post4, float* s_cm16, float hc_eps)
{
    for (int j = 0; j < 4; ++j) {
        s_pre4[j]  = d_sigmoid(s_mixes24[j]     * hc_scale3[0] + hc_base24[j])     + hc_eps;
        s_post4[j] = d_sigmoid(s_mixes24[4 + j] * hc_scale3[1] + hc_base24[4 + j]) * 2.0f;
    }
    for (int i = 0; i < 4; ++i) {
        float rmax = -1e30f;
        for (int j = 0; j < 4; ++j) {
            const float v = s_mixes24[8 + i * 4 + j] * hc_scale3[2] + hc_base24[8 + i * 4 + j];
            s_cm16[i * 4 + j] = v;
            if (v > rmax) rmax = v;
        }
        float rsum = 0.0f;
        for (int j = 0; j < 4; ++j) {
            const float e = __expf(s_cm16[i * 4 + j] - rmax);
            s_cm16[i * 4 + j] = e;
            rsum += e;
        }
        const float inv_r = 1.0f / rsum;
        for (int j = 0; j < 4; ++j) s_cm16[i * 4 + j] = s_cm16[i * 4 + j] * inv_r + hc_eps;
    }
    for (int j = 0; j < 4; ++j) {
        const float cs = s_cm16[0 * 4 + j] + s_cm16[1 * 4 + j] + s_cm16[2 * 4 + j] + s_cm16[3 * 4 + j];
        const float inv = 1.0f / (cs + hc_eps);
        for (int i = 0; i < 4; ++i) s_cm16[i * 4 + j] *= inv;
    }
    for (int it = 0; it < 19; ++it) {
        for (int i = 0; i < 4; ++i) {
            const float rs = s_cm16[i * 4 + 0] + s_cm16[i * 4 + 1] + s_cm16[i * 4 + 2] + s_cm16[i * 4 + 3];
            const float inv = 1.0f / (rs + hc_eps);
            for (int j = 0; j < 4; ++j) s_cm16[i * 4 + j] *= inv;
        }
        for (int j = 0; j < 4; ++j) {
            const float cs = s_cm16[0 * 4 + j] + s_cm16[1 * 4 + j] + s_cm16[2 * 4 + j] + s_cm16[3 * 4 + j];
            const float inv = 1.0f / (cs + hc_eps);
            for (int i = 0; i < 4; ++i) s_cm16[i * 4 + j] *= inv;
        }
    }
}

__global__ __launch_bounds__(256, 4)
void k_mhc_pre_broadcast_norm(
    const uint16_t* __restrict__ embed_bf16, const float* __restrict__ fn_24x16384,
    const float* __restrict__ hc_scale3, const float* __restrict__ hc_base24,
    const uint16_t* __restrict__ norm_w_bf16,
    uint16_t* __restrict__ res_out_bf16, float* __restrict__ post_mix, float* __restrict__ comb_mix,
    uint16_t* __restrict__ layer_in_bf16, int H, float rms_eps, float hc_eps)
{
    __shared__ float s_w[8];
    __shared__ float s_mixes[24];
    __shared__ float s_pre[4];
    __shared__ float s_post[4];
    __shared__ float s_cm[16];
    const int m = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const uint16_t* __restrict__ xr = embed_bf16 + size_t(m) * size_t(H);
    uint16_t* __restrict__ rr = res_out_bf16 + size_t(m) * size_t(4 * H);

    float ss = 0.0f;
    for (int d = tid; d < H; d += 256) {
        const uint16_t b = xr[d];
        const float v = d_bf16_to_f32(b);
        ss = fmaf(v, v, ss);
        rr[0 * H + d] = b; rr[1 * H + d] = b; rr[2 * H + d] = b; rr[3 * H + d] = b;
    }
    const float tot_ss = d_block_sum256(ss, s_w);
    const float inv_rms = 1.0f / (sqrtf(tot_ss / float(H)) + rms_eps);

    const int hc_dim = 4 * H;
    for (int row = warp; row < 24; row += 8) {
        const float* __restrict__ frow = fn_24x16384 + size_t(row) * size_t(hc_dim);
        float acc = 0.0f;
        for (int d = lane; d < H; d += 32) {
            const float xv = d_bf16_to_f32(xr[d]);
            const float fsum = frow[0 * H + d] + frow[1 * H + d] + frow[2 * H + d] + frow[3 * H + d];
            acc = fmaf(xv, fsum, acc);
        }
        acc = d_warp_sum32(acc);
        if (lane == 0) s_mixes[row] = acc * inv_rms;
    }
    __syncthreads();

    if (tid == 0) {
        d_mhc_sinkhorn_in_lds(s_mixes, hc_scale3, hc_base24, s_pre, s_post, s_cm, hc_eps);
        for (int j = 0; j < 4; ++j) post_mix[m * 4 + j] = s_post[j];
        for (int k = 0; k < 16; ++k) comb_mix[m * 16 + k] = s_cm[k];
    }
    __syncthreads();

    const float psum = s_pre[0] + s_pre[1] + s_pre[2] + s_pre[3];
    uint16_t* __restrict__ yr = layer_in_bf16 + size_t(m) * size_t(H);
    float lss = 0.0f;
    for (int d = tid; d < H; d += 256) {
        const uint16_t vb = d_f32_to_bf16(psum * d_bf16_to_f32(xr[d]));
        yr[d] = vb;
        const float vf = d_bf16_to_f32(vb);
        lss = fmaf(vf, vf, lss);
    }
    if (norm_w_bf16 != nullptr) {
        const float ltot = d_block_sum256(lss, s_w);
        const float n_inv = rsqrtf(ltot / float(H) + rms_eps);
        for (int d = tid; d < H; d += 256) {
            yr[d] = d_f32_to_bf16(d_bf16_to_f32(yr[d]) * n_inv * d_bf16_to_f32(norm_w_bf16[d]));
        }
    }
}

__global__ __launch_bounds__(256, 4)
void k_mhc_pre_norm(
    const uint16_t* __restrict__ res_bf16, const float* __restrict__ raw_mixes_Mx24,
    const float* __restrict__ hc_scale3, const float* __restrict__ hc_base24,
    const uint16_t* __restrict__ norm_w_bf16,
    float* __restrict__ post_mix, float* __restrict__ comb_mix,
    uint16_t* __restrict__ layer_in_bf16, int H, float rms_eps, float hc_eps)
{
    __shared__ float s_w[8];
    __shared__ float s_mixes[24];
    __shared__ float s_pre[4];
    __shared__ float s_post[4];
    __shared__ float s_cm[16];
    const int m = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int hc_dim = 4 * H;
    const uint16_t* __restrict__ rr = res_bf16 + size_t(m) * size_t(hc_dim);

    float ss = 0.0f;
    for (int i = tid; i < hc_dim; i += 256) {
        const float v = d_bf16_to_f32(rr[i]);
        ss = fmaf(v, v, ss);
    }
    const float tot_ss = d_block_sum256(ss, s_w);
    const float inv_rms = 1.0f / (sqrtf(tot_ss / float(hc_dim)) + rms_eps);

    if (tid < 24) s_mixes[tid] = raw_mixes_Mx24[size_t(m) * 24u + size_t(tid)] * inv_rms;
    __syncthreads();

    if (tid == 0) {
        d_mhc_sinkhorn_in_lds(s_mixes, hc_scale3, hc_base24, s_pre, s_post, s_cm, hc_eps);
        for (int j = 0; j < 4; ++j) post_mix[m * 4 + j] = s_post[j];
        for (int k = 0; k < 16; ++k) comb_mix[m * 16 + k] = s_cm[k];
    }
    __syncthreads();

    const float p0 = s_pre[0], p1 = s_pre[1], p2 = s_pre[2], p3 = s_pre[3];
    uint16_t* __restrict__ yr = layer_in_bf16 + size_t(m) * size_t(H);
    float lss = 0.0f;
    for (int d = tid; d < H; d += 256) {
        float v = p0 * d_bf16_to_f32(rr[0 * H + d]);
        v = fmaf(p1, d_bf16_to_f32(rr[1 * H + d]), v);
        v = fmaf(p2, d_bf16_to_f32(rr[2 * H + d]), v);
        v = fmaf(p3, d_bf16_to_f32(rr[3 * H + d]), v);
        const uint16_t vb = d_f32_to_bf16(v);
        yr[d] = vb;
        const float vf = d_bf16_to_f32(vb);
        lss = fmaf(vf, vf, lss);
    }
    if (norm_w_bf16 != nullptr) {
        const float ltot = d_block_sum256(lss, s_w);
        const float n_inv = rsqrtf(ltot / float(H) + rms_eps);
        for (int d = tid; d < H; d += 256) {
            yr[d] = d_f32_to_bf16(d_bf16_to_f32(yr[d]) * n_inv * d_bf16_to_f32(norm_w_bf16[d]));
        }
    }
}

__global__ __launch_bounds__(128, 8)
void k_mhc_post_update(
    const uint16_t* __restrict__ sublayer_bf16, const uint16_t* __restrict__ res_in_bf16,
    const float* __restrict__ post_mix, const float* __restrict__ comb_mix,
    uint16_t* __restrict__ res_out_bf16, int H)
{
    const int m = int(blockIdx.y);
    const int d = int(blockIdx.x) * 128 + int(threadIdx.x);
    if (d >= H) return;
    const float x = d_bf16_to_f32(sublayer_bf16[size_t(m) * size_t(H) + size_t(d)]);
    const uint16_t* __restrict__ ri = res_in_bf16 + size_t(m) * size_t(4 * H);
    uint16_t* __restrict__ ro = res_out_bf16 + size_t(m) * size_t(4 * H);
    const float r0 = d_bf16_to_f32(ri[0 * H + d]);
    const float r1 = d_bf16_to_f32(ri[1 * H + d]);
    const float r2 = d_bf16_to_f32(ri[2 * H + d]);
    const float r3 = d_bf16_to_f32(ri[3 * H + d]);
    const float* __restrict__ pm = post_mix + size_t(m) * 4u;
    const float* __restrict__ cm = comb_mix + size_t(m) * 16u;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float acc = fmaf(cm[3 * 4 + j], r3,
                          fmaf(cm[2 * 4 + j], r2,
                          fmaf(cm[1 * 4 + j], r1,
                          fmaf(cm[0 * 4 + j], r0, pm[j] * x))));
        ro[j * H + d] = d_f32_to_bf16(acc);
    }
}

__global__ __launch_bounds__(256, 4)
void k_mhc_head_contract(
    const uint16_t* __restrict__ res_bf16, const float* __restrict__ hc_head_fn,
    const float* __restrict__ hc_head_scale, const float* __restrict__ hc_head_base,
    const uint16_t* __restrict__ final_norm_w, uint16_t* __restrict__ out_bf16,
    int H, float rms_eps, float hc_eps)
{
    __shared__ float s_w[8];
    __shared__ float s_pre[4];
    const int m = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int hc_dim = 4 * H;
    const uint16_t* __restrict__ rr = res_bf16 + size_t(m) * size_t(hc_dim);

    float ss = 0.0f;
    for (int i = tid; i < hc_dim; i += 256) {
        const float v = d_bf16_to_f32(rr[i]);
        ss = fmaf(v, v, ss);
    }
    const float tot_ss = d_block_sum256(ss, s_w);
    const float rsqrt_v = rsqrtf(tot_ss / float(hc_dim) + rms_eps);

    if (warp < 4) {
        const float* __restrict__ frow = hc_head_fn + size_t(warp) * size_t(hc_dim);
        float dot = 0.0f;
        for (int i = lane; i < hc_dim; i += 32) dot = fmaf(d_bf16_to_f32(rr[i]), frow[i], dot);
        dot = d_warp_sum32(dot);
        if (lane == 0) s_pre[warp] = d_sigmoid(dot * rsqrt_v * hc_head_scale[0] + hc_head_base[warp]) + hc_eps;
    }
    __syncthreads();

    const float p0 = s_pre[0], p1 = s_pre[1], p2 = s_pre[2], p3 = s_pre[3];
    uint16_t* __restrict__ yr = out_bf16 + size_t(m) * size_t(H);
    float lss = 0.0f;
    for (int d = tid; d < H; d += 256) {
        float v = p0 * d_bf16_to_f32(rr[0 * H + d]);
        v = fmaf(p1, d_bf16_to_f32(rr[1 * H + d]), v);
        v = fmaf(p2, d_bf16_to_f32(rr[2 * H + d]), v);
        v = fmaf(p3, d_bf16_to_f32(rr[3 * H + d]), v);
        const uint16_t vb = d_f32_to_bf16(v);
        yr[d] = vb;
        const float vf = d_bf16_to_f32(vb);
        lss = fmaf(vf, vf, lss);
    }
    if (final_norm_w != nullptr) {
        const float ltot = d_block_sum256(lss, s_w);
        const float n_inv = rsqrtf(ltot / float(H) + rms_eps);
        for (int d = tid; d < H; d += 256) {
            yr[d] = d_f32_to_bf16(d_bf16_to_f32(yr[d]) * n_inv * d_bf16_to_f32(final_norm_w[d]));
        }
    }
}

// ---- HCA Kernels ----
__global__ __launch_bounds__(256, 4)
void k_hca_q_qknorm_rope(
    uint16_t* __restrict__ q_bf16, const int32_t* __restrict__ pos_ids,
    const float* __restrict__ cos_hi, const float* __restrict__ sin_hi,
    const float* __restrict__ cos_lo, const float* __restrict__ sin_lo,
    int n_heads, float eps)
{
    __shared__ float s_w[8];
    const int h = int(blockIdx.x);
    const int m = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const int pos = pos_ids[m];
    uint16_t* __restrict__ qh = q_bf16 + (size_t(m) * size_t(n_heads) + size_t(h)) * 512u;

    const float v0 = d_bf16_to_f32(qh[tid * 2]);
    const float v1 = d_bf16_to_f32(qh[tid * 2 + 1]);
    const float tot = d_block_sum256(fmaf(v0, v0, v1 * v1), s_w);
    const float inv = rsqrtf(tot * (1.0f / 512.0f) + eps);
    float n0 = v0 * inv, n1 = v1 * inv;
    if (tid >= 224) {
        float c, s;
        d_rope2d_lookup(pos, tid - 224, cos_hi, sin_hi, cos_lo, sin_lo, c, s);
        const float r0 = fmaf(n0, c, -(n1 * s));
        const float r1 = fmaf(n1, c,   n0 * s);
        n0 = r0; n1 = r1;
    }
    qh[tid * 2] = d_f32_to_bf16(n0);
    qh[tid * 2 + 1] = d_f32_to_bf16(n1);
}

__global__ __launch_bounds__(256, 8)
void k_hca_kv_rope_swa_insert(
    const uint16_t* __restrict__ kv_bf16, const int32_t* __restrict__ pos_ids,
    const float* __restrict__ cos_hi, const float* __restrict__ sin_hi,
    const float* __restrict__ cos_lo, const float* __restrict__ sin_lo,
    uint16_t* __restrict__ swa_ring_bf16, int32_t kv_slot_base)
{
    const int m = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int pos = pos_ids[m];
    const int kv_slot = (kv_slot_base >= 0) ? (kv_slot_base + m) : pos;
    const uint16_t* __restrict__ src = kv_bf16 + size_t(m) * 512u;
    uint16_t* __restrict__ dst = swa_ring_bf16 + size_t(kv_slot & 255) * 512u;

    float v0 = d_bf16_to_f32(src[tid * 2]);
    float v1 = d_bf16_to_f32(src[tid * 2 + 1]);
    if (tid >= 224) {
        float c, s;
        d_rope2d_lookup(pos, tid - 224, cos_hi, sin_hi, cos_lo, sin_lo, c, s);
        const float r0 = fmaf(v0, c, -(v1 * s));
        const float r1 = fmaf(v1, c,   v0 * s);
        v0 = r0; v1 = r1;
    }
    dst[tid * 2] = d_f32_to_bf16(v0);
    dst[tid * 2 + 1] = d_f32_to_bf16(v1);
}

__global__ __launch_bounds__(256, 8)
void k_hca_compressor_save_state(
    const float* __restrict__ wkv_f32, const float* __restrict__ wgate_f32,
    const float* __restrict__ ape_128x512, const int32_t* __restrict__ pos_ids,
    float* __restrict__ state_kv, float* __restrict__ state_score, int32_t kv_slot_base)
{
    const int m = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int r_ape = pos_ids[m] & 127;
    const int r_dst = ((kv_slot_base >= 0) ? (kv_slot_base + m) : pos_ids[m]) & 127;
    for (int d = tid; d < 512; d += 256) {
        state_kv[r_dst * 512 + d]    = wkv_f32[size_t(m) * 512u + size_t(d)];
        state_score[r_dst * 512 + d] = wgate_f32[size_t(m) * 512u + size_t(d)] + ape_128x512[r_ape * 512 + d];
    }
}

__global__ __launch_bounds__(256, 4)
void k_hca_compressor_reduce_norm_rope(
    const float* __restrict__ state_kv, const float* __restrict__ state_score,
    const uint16_t* __restrict__ comp_norm_w,
    const float* __restrict__ cos_hi, const float* __restrict__ sin_hi,
    const float* __restrict__ cos_lo, const float* __restrict__ sin_lo,
    int32_t compressed_pos, uint16_t* __restrict__ comp_kv_dst_bf16, float eps)
{
    __shared__ float s_comp[512];
    __shared__ float s_w[8];
    const int tid = int(threadIdx.x);
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int d = tid + pass * 256;
        float mx = -1e30f;
        for (int r = 0; r < 128; ++r) mx = fmaxf(mx, state_score[r * 512 + d]);
        float esum = 0.0f, acc = 0.0f;
        for (int r = 0; r < 128; ++r) {
            const float w = __expf(state_score[r * 512 + d] - mx);
            esum += w;
            acc = fmaf(w, state_kv[r * 512 + d], acc);
        }
        s_comp[d] = acc / esum;
    }
    __syncthreads();

    const float v0 = s_comp[tid * 2], v1 = s_comp[tid * 2 + 1];
    const float tot = d_block_sum256(fmaf(v0, v0, v1 * v1), s_w);
    const float inv = rsqrtf(tot * (1.0f / 512.0f) + eps);
    float n0 = v0 * inv * d_bf16_to_f32(comp_norm_w[tid * 2]);
    float n1 = v1 * inv * d_bf16_to_f32(comp_norm_w[tid * 2 + 1]);
    if (tid >= 224) {
        float c, s;
        d_rope2d_lookup(compressed_pos, tid - 224, cos_hi, sin_hi, cos_lo, sin_lo, c, s);
        const float r0 = fmaf(n0, c, -(n1 * s));
        const float r1 = fmaf(n1, c,   n0 * s);
        n0 = r0; n1 = r1;
    }
    comp_kv_dst_bf16[tid * 2] = d_f32_to_bf16(n0);
    comp_kv_dst_bf16[tid * 2 + 1] = d_f32_to_bf16(n1);
}

// 32-lane warp HCA Attention (16 dims/lane = 512 dims) with Cut W17.5 M<=8 tree mask
__global__ __launch_bounds__(32, 8)
void k_hca_attn_c128_swa_sink_batch(
    const uint16_t* __restrict__ q_bf16,
    const uint16_t* __restrict__ comp_kv_bf16,
    const uint16_t* __restrict__ swa_ring_bf16,
    const float* __restrict__ attn_sink,
    uint16_t* __restrict__ out_bf16,
    int n_heads, int32_t pos0, int M, int num_comp,
    uint64_t tree_mask_8x8, uint32_t tree_pos_pack)
{
    const int h = int(blockIdx.x);
    const int m = int(blockIdx.y);
    const int lane = int(threadIdx.x); // 0..31 -> 16 dims/lane
    const bool t_on = (tree_mask_8x8 != 0ULL);
    const int32_t q_eff_pos = (!t_on) ? (pos0 + m) : (pos0 + int32_t((tree_pos_pack >> (m * 4)) & 0xFu));

    const uint16_t* __restrict__ qh = q_bf16 + (size_t(m) * size_t(n_heads) + size_t(h)) * 512u + size_t(lane) * 16u;
    float q[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) q[i] = d_bf16_to_f32(qh[i]);
    constexpr float kScale = 0.04419417382415922f;

    float m_max = -1e30f, l_sum = 0.0f;
    float o[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) o[i] = 0.0f;

    auto step_kv = [&](const uint16_t* __restrict__ kv_base) {
        const uint16_t* __restrict__ kv = kv_base + size_t(lane) * 16u;
        float k[16];
        float dp = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            k[i] = d_bf16_to_f32(kv[i]);
            dp = fmaf(q[i], k[i], dp);
        }
        const float score = d_warp_sum32(dp) * kScale;
        const float m_new = fmaxf(m_max, score);
        const float alpha = __expf(m_max - m_new);
        const float p = __expf(score - m_new);
        #pragma unroll
        for (int i = 0; i < 16; ++i) o[i] = fmaf(o[i], alpha, p * k[i]);
        l_sum = fmaf(l_sum, alpha, p);
        m_max = m_new;
    };

    for (int b = 0; b < num_comp; ++b) step_kv(comp_kv_bf16 + size_t(b) * 512u);

    const int swa_start = (q_eff_pos >= 127) ? (q_eff_pos - 127) : 0;
    const int p_end = (!t_on) ? (pos0 + m) : (pos0 + M - 1);
    for (int kp = swa_start; kp <= p_end; ++kp) {
        if (t_on && kp >= pos0) {
            if (!d_tree_attends8(tree_mask_8x8, m, kp - pos0)) continue;
        }
        step_kv(swa_ring_bf16 + size_t(kp & 255) * 512u);
    }

    const float sink = attn_sink[h];
    const float m_tot = fmaxf(m_max, sink);
    const float sc = __expf(m_max - m_tot);
    const float denom = l_sum * sc + __expf(sink - m_tot);
    const float inv_d = sc / denom;

    uint16_t* __restrict__ dst = out_bf16 + (size_t(m) * size_t(n_heads) + size_t(h)) * 512u + size_t(lane) * 16u;
    #pragma unroll
    for (int i = 0; i < 16; ++i) dst[i] = d_f32_to_bf16(o[i] * inv_d);
}

__global__ __launch_bounds__(256, 4)
void k_hca_vha_invrope(
    const uint16_t* __restrict__ o_in, const float* __restrict__ vha_m,
    const int32_t* __restrict__ pos_ids,
    const float* __restrict__ cos_hi, const float* __restrict__ sin_hi,
    const float* __restrict__ cos_lo, const float* __restrict__ sin_lo,
    uint16_t* __restrict__ o_out, int total_heads, int head_begin, int head_count)
{
    const int h_loc = int(blockIdx.x);
    const int m = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    if (h_loc >= head_count) return;
    const int h = head_begin + h_loc;
    const int pos = pos_ids[m];
    const uint16_t* __restrict__ tok_in = o_in + size_t(m) * size_t(total_heads) * 512u;
    const float* __restrict__ mrow = vha_m + size_t(h) * size_t(total_heads);

    float y0 = 0.0f, y1 = 0.0f;
    for (int g = 0; g < total_heads; ++g) {
        const float w = mrow[g];
        y0 = fmaf(w, d_bf16_to_f32(tok_in[size_t(g) * 512u + size_t(tid * 2)]),     y0);
        y1 = fmaf(w, d_bf16_to_f32(tok_in[size_t(g) * 512u + size_t(tid * 2 + 1)]), y1);
    }
    if (tid >= 224) {
        float c, s;
        d_rope2d_lookup(pos, tid - 224, cos_hi, sin_hi, cos_lo, sin_lo, c, s);
        const float r0 = fmaf(y0, c,   y1 * s);
        const float r1 = fmaf(y1, c, -(y0 * s));
        y0 = r0; y1 = r1;
    }
    uint16_t* __restrict__ dst = o_out + (size_t(m) * size_t(head_count) + size_t(h_loc)) * 512u;
    dst[tid * 2] = d_f32_to_bf16(y0);
    dst[tid * 2 + 1] = d_f32_to_bf16(y1);
}

// ---- MLA + CP2 Striped 64-Token KV Kernels ----
__global__ __launch_bounds__(256, 4)
void k_dsa_mla_kv_norm_rope_append_cp2(
    uint16_t* __restrict__ q_bf16,
    const uint16_t* __restrict__ kv_a_raw_576,
    const uint16_t* __restrict__ kv_a_norm_w,
    const int32_t* __restrict__ pos_ids,
    const float* __restrict__ cos_hi, const float* __restrict__ sin_hi,
    const float* __restrict__ cos_lo, const float* __restrict__ sin_lo,
    uint16_t* __restrict__ local_mla_kv_bf16,
    int n_heads, int cp_rank, int cp_world, int max_local_kv, float eps, int32_t kv_slot_base)
{
    __shared__ float s_w[8];
    const int which = int(blockIdx.x);
    const int m = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const int pos = pos_ids[m];

    if (which < n_heads) {
        if (tid < 32) {
            uint16_t* __restrict__ qr = q_bf16 + (size_t(m) * size_t(n_heads) + size_t(which)) * 256u + 192u;
            float c, s;
            d_rope2d_lookup(pos, tid, cos_hi, sin_hi, cos_lo, sin_lo, c, s);
            const float x0 = d_bf16_to_f32(qr[tid * 2]);
            const float x1 = d_bf16_to_f32(qr[tid * 2 + 1]);
            qr[tid * 2]     = d_f32_to_bf16(fmaf(x0, c, -(x1 * s)));
            qr[tid * 2 + 1] = d_f32_to_bf16(fmaf(x1, c,   x0 * s));
        }
    } else if (pos >= 0) {
        const int32_t kv_slot = (kv_slot_base >= 0) ? (kv_slot_base + m) : pos;
        const int owner = (cp_world > 1) ? ((kv_slot >> 6) & 1) : 0;
        if (owner != cp_rank) return;
        const int32_t lslot = (cp_world > 1) ? (((kv_slot >> 7) << 6) | (kv_slot & 63)) : kv_slot;
        if (lslot >= max_local_kv) return;

        const uint16_t* __restrict__ src = kv_a_raw_576 + size_t(m) * 576u;
        const float v0 = d_bf16_to_f32(src[tid * 2]);
        const float v1 = d_bf16_to_f32(src[tid * 2 + 1]);
        const float tot = d_block_sum256(fmaf(v0, v0, v1 * v1), s_w);
        const float inv = rsqrtf(tot * (1.0f / 512.0f) + eps);
        uint16_t* __restrict__ dst = local_mla_kv_bf16 + size_t(lslot) * 576u;
        dst[tid * 2]     = d_f32_to_bf16(v0 * inv * d_bf16_to_f32(kv_a_norm_w[tid * 2]));
        dst[tid * 2 + 1] = d_f32_to_bf16(v1 * inv * d_bf16_to_f32(kv_a_norm_w[tid * 2 + 1]));
        if (tid < 32) {
            float c, s;
            d_rope2d_lookup(pos, tid, cos_hi, sin_hi, cos_lo, sin_lo, c, s);
            const float x0 = d_bf16_to_f32(src[512 + tid * 2]);
            const float x1 = d_bf16_to_f32(src[512 + tid * 2 + 1]);
            dst[512 + tid * 2]     = d_f32_to_bf16(fmaf(x0, c, -(x1 * s)));
            dst[512 + tid * 2 + 1] = d_f32_to_bf16(fmaf(x1, c,   x0 * s));
        }
    }
}

// Computes partial online-softmax (O_r [M, n_heads, 512] F32, m_r [M, n_heads], l_r [M, n_heads])
// over local CP2 striped 64-token KV blocks.
__global__ __launch_bounds__(32, 8)
void k_dsa_mla_cp2_partial(
    const uint16_t* __restrict__ q_abs_bf16,
    const uint16_t* __restrict__ local_mla_kv,
    const int32_t* __restrict__ sel_indices_or_null,
    const int32_t* __restrict__ sel_counts_or_null,
    float* __restrict__ partial_o_f32,
    float* __restrict__ partial_m_f32,
    float* __restrict__ partial_l_f32,
    int n_heads, int32_t pos0, int M, int stride_sel,
    int cp_rank, int cp_world, uint64_t tree_mask_8x8)
{
    const int h = int(blockIdx.x);
    const int m = int(blockIdx.y);
    const int lane = int(threadIdx.x); // 0..31 -> 16 kv_c + 2 k_pe
    const bool t_on = (tree_mask_8x8 != 0ULL);

    const uint16_t* __restrict__ qh = q_abs_bf16 + (size_t(m) * size_t(n_heads) + size_t(h)) * 576u;
    float q[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) q[i] = d_bf16_to_f32(qh[lane * 16 + i]);
    const float qpe0 = d_bf16_to_f32(qh[512 + lane * 2]);
    const float qpe1 = d_bf16_to_f32(qh[512 + lane * 2 + 1]);
    constexpr float kScale = 0.0625f;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float o[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) o[i] = 0.0f;

    auto step_local_tok = [&](int32_t lslot) {
        const uint16_t* __restrict__ kv = local_mla_kv + size_t(lslot) * 576u;
        float k[16];
        float dp = qpe0 * d_bf16_to_f32(kv[512 + lane * 2]) + qpe1 * d_bf16_to_f32(kv[512 + lane * 2 + 1]);
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            k[i] = d_bf16_to_f32(kv[lane * 16 + i]);
            dp = fmaf(q[i], k[i], dp);
        }
        const float score = d_warp_sum32(dp) * kScale;
        const float m_new = fmaxf(m_max, score);
        const float alpha = __expf(m_max - m_new);
        const float p = __expf(score - m_new);
        #pragma unroll
        for (int i = 0; i < 16; ++i) o[i] = fmaf(o[i], alpha, p * k[i]);
        l_sum = fmaf(l_sum, alpha, p);
        m_max = m_new;
    };

    if (sel_indices_or_null != nullptr && sel_counts_or_null != nullptr) {
        const int32_t* __restrict__ sel = sel_indices_or_null + size_t(m) * size_t(stride_sel);
        const int n_sel = sel_counts_or_null[m];
        for (int i = 0; i < n_sel; ++i) {
            const int32_t tok = sel[i];
            if (tok < 0) continue;
            if (!t_on) {
                if (tok > pos0 + m) continue;
            } else {
                if (tok >= pos0 + M) continue;
                if (tok >= pos0 && !d_tree_attends8(tree_mask_8x8, m, tok - pos0)) continue;
            }
            if (cp_world > 1 && ((tok >> 6) & 1) != cp_rank) continue;
            const int32_t lslot = (cp_world > 1) ? (((tok >> 7) << 6) | (tok & 63)) : tok;
            step_local_tok(lslot);
        }
    } else {
        const int32_t tok_end = (!t_on) ? (pos0 + m) : (pos0 + M - 1);
        for (int32_t tok = 0; tok <= tok_end; ++tok) {
            if (t_on && tok >= pos0 && !d_tree_attends8(tree_mask_8x8, m, tok - pos0)) continue;
            if (cp_world > 1 && ((tok >> 6) & 1) != cp_rank) continue;
            const int32_t lslot = (cp_world > 1) ? (((tok >> 7) << 6) | (tok & 63)) : tok;
            step_local_tok(lslot);
        }
    }

    float* __restrict__ po = partial_o_f32 + (size_t(m) * size_t(n_heads) + size_t(h)) * 512u + size_t(lane) * 16u;
    #pragma unroll
    for (int i = 0; i < 16; ++i) po[i] = o[i];
    if (lane == 0) {
        partial_m_f32[size_t(m) * size_t(n_heads) + size_t(h)] = m_max;
        partial_l_f32[size_t(m) * size_t(n_heads) + size_t(h)] = l_sum;
    }
}

__global__ __launch_bounds__(256, 4)
void k_cp2_lse_combine(
    const float* __restrict__ o0, const float* __restrict__ m0, const float* __restrict__ l0,
    const float* __restrict__ o1, const float* __restrict__ m1, const float* __restrict__ l1,
    const float* __restrict__ attn_sink,
    uint16_t* __restrict__ o_out_bf16,
    int total_heads, int head_begin, int head_count)
{
    const int h_loc = int(blockIdx.x);
    const int m     = int(blockIdx.y);
    const int d     = int(threadIdx.x); // 0..255 -> 2 dims/thread = 512
    if (h_loc >= head_count) return;
    const int h = head_begin + h_loc;
    const size_t hm = size_t(m) * size_t(total_heads) + size_t(h);

    const bool has1 = (o1 != nullptr && m1 != nullptr && l1 != nullptr);
    const float mv0 = m0[hm], lv0 = l0[hm];
    const float mv1 = has1 ? m1[hm] : -1e30f;
    const float lv1 = has1 ? l1[hm] : 0.0f;
    const float sink = attn_sink[h];
    float m_tot = sink;
    if (lv0 > 0.0f) m_tot = fmaxf(m_tot, mv0);
    if (lv1 > 0.0f) m_tot = fmaxf(m_tot, mv1);

    const float a0 = (lv0 > 0.0f) ? __expf(mv0 - m_tot) : 0.0f;
    const float a1 = (lv1 > 0.0f) ? __expf(mv1 - m_tot) : 0.0f;
    const float denom = a0 * lv0 + a1 * lv1 + __expf(sink - m_tot);
    const float inv_d = 1.0f / denom;

    const size_t off0 = hm * 512u + size_t(d * 2);
    const size_t out_off = (size_t(m) * size_t(head_count) + size_t(h_loc)) * 512u + size_t(d * 2);
    const float o1_0 = has1 ? o1[off0 + 0] : 0.0f;
    const float o1_1 = has1 ? o1[off0 + 1] : 0.0f;
    const float y0 = (a0 * o0[off0 + 0] + a1 * o1_0) * inv_d;
    const float y1 = (a0 * o0[off0 + 1] + a1 * o1_1) * inv_d;
    o_out_bf16[out_off + 0] = d_f32_to_bf16(y0);
    o_out_bf16[out_off + 1] = d_f32_to_bf16(y1);
}

// ---- FlashIndexer Kernels ----
__global__ __launch_bounds__(128, 4)
void k_dsa_indexer_prep_neox_wht128_cp2(
    uint16_t* __restrict__ iq_bf16, const uint16_t* __restrict__ ik_raw_bf16,
    const uint16_t* __restrict__ knorm_w, const uint16_t* __restrict__ knorm_b,
    const int32_t* __restrict__ pos_ids,
    const float* __restrict__ cos_hi, const float* __restrict__ sin_hi,
    const float* __restrict__ cos_lo, const float* __restrict__ sin_lo,
    uint16_t* __restrict__ local_ik_cache_bf16, int cp_rank, int cp_world, int max_local_kv, int32_t kv_slot_base)
{
    __shared__ float s_x[128];
    __shared__ float s_w[4];
    const int which = int(blockIdx.x);
    const int m = int(blockIdx.y);
    const int tid = int(threadIdx.x); // 0..127
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int pos = pos_ids[m];

    if (which < 64) {
        uint16_t* __restrict__ qh = iq_bf16 + (size_t(m) * 64u + size_t(which)) * 128u;
        s_x[tid] = d_bf16_to_f32(qh[tid]);
        __syncthreads();
        if (tid < 32) {
            float c, s;
            d_rope2d_lookup(pos, tid, cos_hi, sin_hi, cos_lo, sin_lo, c, s);
            const float x0 = s_x[tid], x1 = s_x[tid + 32];
            s_x[tid]      = fmaf(x0, c, -(x1 * s));
            s_x[tid + 32] = fmaf(x1, c,   x0 * s);
        }
        __syncthreads();
        if (warp == 0) {
            float x0 = s_x[lane], x1 = s_x[lane + 32], x2 = s_x[lane + 64], x3 = s_x[lane + 96];
            d_wht128_nosign_warp(x0, x1, x2, x3, lane);
            qh[lane] = d_f32_to_bf16(x0); qh[lane + 32] = d_f32_to_bf16(x1);
            qh[lane + 64] = d_f32_to_bf16(x2); qh[lane + 96] = d_f32_to_bf16(x3);
        }
    } else if (pos >= 0) {
        const float v = d_bf16_to_f32(ik_raw_bf16[size_t(m) * 128u + size_t(tid)]);
        float mu = d_warp_sum32(v);
        if (lane == 0) s_w[warp] = mu;
        __syncthreads();
        const float mean = (s_w[0] + s_w[1] + s_w[2] + s_w[3]) * (1.0f / 128.0f);
        const float diff = v - mean;
        float var = d_warp_sum32(diff * diff);
        if (lane == 0) s_w[warp] = var;
        __syncthreads();
        const float inv = rsqrtf((s_w[0] + s_w[1] + s_w[2] + s_w[3]) * (1.0f / 128.0f) + 1e-6f);
        s_x[tid] = fmaf(diff * inv, d_bf16_to_f32(knorm_w[tid]), d_bf16_to_f32(knorm_b[tid]));
        __syncthreads();
        if (tid < 32) {
            float c, s;
            d_rope2d_lookup(pos, tid, cos_hi, sin_hi, cos_lo, sin_lo, c, s);
            const float x0 = s_x[tid], x1 = s_x[tid + 32];
            s_x[tid]      = fmaf(x0, c, -(x1 * s));
            s_x[tid + 32] = fmaf(x1, c,   x0 * s);
        }
        __syncthreads();
        const int32_t kv_slot = (kv_slot_base >= 0) ? (kv_slot_base + m) : pos;
        const int owner = (cp_world > 1) ? ((kv_slot >> 6) & 1) : 0;
        if (owner != cp_rank) return;
        const int32_t lslot = (cp_world > 1) ? (((kv_slot >> 7) << 6) | (kv_slot & 63)) : kv_slot;
        if (lslot >= max_local_kv) return;
        if (warp == 0) {
            float x0 = s_x[lane], x1 = s_x[lane + 32], x2 = s_x[lane + 64], x3 = s_x[lane + 96];
            d_wht128_nosign_warp(x0, x1, x2, x3, lane);
            uint16_t* __restrict__ dst = local_ik_cache_bf16 + size_t(lslot) * 128u;
            dst[lane] = d_f32_to_bf16(x0); dst[lane + 32] = d_f32_to_bf16(x1);
            dst[lane + 64] = d_f32_to_bf16(x2); dst[lane + 96] = d_f32_to_bf16(x3);
        }
    }
}

__global__ __launch_bounds__(64, 4)
void k_flashindexer_select_heads(
    const float* __restrict__ gate_logits_f32, const float* __restrict__ bias_f32,
    const uint16_t* __restrict__ iq_bf16, const uint16_t* __restrict__ iw_bf16,
    uint16_t* __restrict__ q_sel_bf16, float* __restrict__ w_sel_f32)
{
    __shared__ float s_gate[64];
    __shared__ float s_score[64];
    __shared__ float s_w[64];
    __shared__ int   s_idx[8];
    const int m = int(blockIdx.x);
    const int tid = int(threadIdx.x);

    const float g = gate_logits_f32[size_t(m) * 64u + size_t(tid)];
    s_gate[tid]  = g;
    s_score[tid] = g + bias_f32[tid];
    s_w[tid]     = d_bf16_to_f32(iw_bf16[size_t(m) * 64u + size_t(tid)]);
    __syncthreads();

    if (tid == 0) {
        for (int k = 0; k < 8; ++k) {
            float bv = -1e38f;
            int bi = 0;
            for (int h = 0; h < 64; ++h) {
                if (s_score[h] > bv) { bv = s_score[h]; bi = h; }
            }
            s_idx[k] = bi;
            w_sel_f32[size_t(m) * 8u + size_t(k)] = s_w[bi] * s_gate[bi];
            s_score[bi] = -1e38f;
        }
    }
    __syncthreads();

    const uint16_t* __restrict__ q_src_m = iq_bf16 + size_t(m) * 64u * 128u;
    uint16_t* __restrict__ q_dst_m = q_sel_bf16 + size_t(m) * 8u * 128u;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int h = s_idx[k];
        q_dst_m[size_t(k) * 128u + size_t(tid * 2)]     = q_src_m[size_t(h) * 128u + size_t(tid * 2)];
        q_dst_m[size_t(k) * 128u + size_t(tid * 2 + 1)] = q_src_m[size_t(h) * 128u + size_t(tid * 2 + 1)];
    }
}

__global__ __launch_bounds__(128, 4)
void k_dsa_indexer_score_topk8_cp2(
    const uint16_t* __restrict__ q_sel_bf16, const float* __restrict__ w_sel_f32,
    const uint16_t* __restrict__ local_ik_cache_bf16, float* __restrict__ local_scores_f32,
    int n_local_hist, int stride_scores,
    int32_t pos0, int M, int cp_rank, int cp_world, uint64_t tree_mask_8x8)
{
    const int tid  = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int tok  = int(blockIdx.x) * 4 + warp;
    const int m    = int(blockIdx.y);
    if (tok >= n_local_hist || m >= M) return;

    const int32_t gtok = (cp_world > 1) ? d_cp2_global_tok(cp_rank, tok) : tok;
    const bool t_on = (tree_mask_8x8 != 0ULL);
    const bool eligible = (!t_on)
        ? (gtok <= pos0 + m)
        : (gtok < pos0 || (gtok < pos0 + M && d_tree_attends8(tree_mask_8x8, m, gtok - pos0)));
    if (!eligible) {
        if (lane == 0) local_scores_f32[size_t(m) * size_t(stride_scores) + size_t(tok)] = -1e30f;
        return;
    }

    const uint16_t* __restrict__ kt = local_ik_cache_bf16 + size_t(tok) * 128u + size_t(lane) * 4u;
    const float k0 = d_bf16_to_f32(kt[0]), k1 = d_bf16_to_f32(kt[1]);
    const float k2 = d_bf16_to_f32(kt[2]), k3 = d_bf16_to_f32(kt[3]);
    constexpr float kWScale = 0.011048543456039806f;

    const uint16_t* __restrict__ qm = q_sel_bf16 + size_t(m) * 8u * 128u;
    const float* __restrict__ wm = w_sel_f32 + size_t(m) * 8u;
    float total = 0.0f;
    #pragma unroll
    for (int h = 0; h < 8; ++h) {
        const uint16_t* __restrict__ qh = qm + size_t(h) * 128u + size_t(lane) * 4u;
        float dp = fmaf(d_bf16_to_f32(qh[0]), k0,
                   fmaf(d_bf16_to_f32(qh[1]), k1,
                   fmaf(d_bf16_to_f32(qh[2]), k2, d_bf16_to_f32(qh[3]) * k3)));
        dp = d_warp_sum32(dp);
        if (lane == 0) total = fmaf(wm[h] * kWScale, fmaxf(0.0f, dp), total);
    }
    if (lane == 0) local_scores_f32[size_t(m) * size_t(stride_scores) + size_t(tok)] = total;
}

__global__ __launch_bounds__(256, 2)
void k_dsa_select_topk2048_cp2_local(
    const float* __restrict__ local_scores_f32,
    float* __restrict__ top_scores_f32,
    int32_t* __restrict__ top_gtok_i32,
    int32_t* __restrict__ top_cnt_i32,
    int32_t pos0, int n_local_hist, int stride_scores,
    int cp_rank, int cp_world, uint64_t tree_mask_8x8, uint32_t tree_pos_pack)
{
    __shared__ uint32_t s_hist[2048];
    __shared__ uint32_t s_meta[6];
    __shared__ uint32_t s_wgt[8];
    __shared__ uint32_t s_weq[8];

    const int m    = int(blockIdx.x);
    const int tid  = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const bool t_on = (tree_mask_8x8 != 0ULL);
    const int32_t q_eff_pos = (!t_on) ? (pos0 + m) : (pos0 + int32_t((tree_pos_pack >> (m * 4)) & 0xFu));
    const int32_t swa_start = (q_eff_pos >= 127) ? (q_eff_pos - 127) : 0;

    int n_hist = 0;
    if (cp_world <= 1) {
        n_hist = (swa_start < n_local_hist) ? swa_start : n_local_hist;
    } else {
        const int32_t q = swa_start >> 7;
        const int32_t rem = swa_start & 127;
        const int32_t extra = (cp_rank == 0) ? ((rem < 64) ? rem : 64) : ((rem > 64) ? (rem - 64) : 0);
        const int32_t loc_cnt = q * 64 + extra;
        n_hist = (loc_cnt < n_local_hist) ? loc_cnt : n_local_hist;
    }
    if (n_hist < 0) n_hist = 0;

    const float* __restrict__ sc = local_scores_f32 + size_t(m) * size_t(stride_scores);
    float* __restrict__ dst_s = top_scores_f32 + size_t(m) * 2048u;
    int32_t* __restrict__ dst_g = top_gtok_i32 + size_t(m) * 2048u;

    if (n_hist <= 2048) {
        for (int i = tid; i < n_hist; i += 256) {
            dst_s[i] = sc[i];
            dst_g[i] = (cp_world > 1) ? d_cp2_global_tok(cp_rank, i) : i;
        }
        if (tid == 0) top_cnt_i32[m] = n_hist;
        return;
    }

    for (int b = tid; b < 2048; b += 256) s_hist[b] = 0u;
    __syncthreads();
    for (int i = tid; i < n_hist; i += 256) atomicAdd(&s_hist[d_f32_to_ord(sc[i]) >> 21], 1u);
    __syncthreads();
    if (tid == 0) {
        uint32_t above = 0u, b1 = 0u;
        for (int b = 2047; b >= 0; --b) {
            const uint32_t c = s_hist[b];
            if (above + c >= 2048u) { b1 = uint32_t(b); break; }
            above += c;
        }
        s_meta[0] = b1;
        s_meta[1] = 2048u - above;
    }
    __syncthreads();
    const uint32_t b1 = s_meta[0], need1 = s_meta[1];

    for (int b = tid; b < 2048; b += 256) s_hist[b] = 0u;
    __syncthreads();
    for (int i = tid; i < n_hist; i += 256) {
        const uint32_t u = d_f32_to_ord(sc[i]);
        if ((u >> 21) == b1) atomicAdd(&s_hist[(u >> 10) & 2047u], 1u);
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t above = 0u, b2 = 0u;
        for (int b = 2047; b >= 0; --b) {
            const uint32_t c = s_hist[b];
            if (above + c >= need1) { b2 = uint32_t(b); break; }
            above += c;
        }
        s_meta[2] = b2;
        s_meta[3] = need1 - above;
    }
    __syncthreads();
    const uint32_t p22 = (b1 << 11) | s_meta[2], need2 = s_meta[3];

    for (int b = tid; b < 1024; b += 256) s_hist[b] = 0u;
    __syncthreads();
    for (int i = tid; i < n_hist; i += 256) {
        const uint32_t u = d_f32_to_ord(sc[i]);
        if ((u >> 10) == p22) atomicAdd(&s_hist[u & 1023u], 1u);
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t above = 0u, b3 = 0u;
        for (int b = 1023; b >= 0; --b) {
            const uint32_t c = s_hist[b];
            if (above + c >= need2) { b3 = uint32_t(b); break; }
            above += c;
        }
        s_meta[4] = (p22 << 10) | b3;
        s_meta[5] = need2 - above;
    }
    __syncthreads();
    const uint32_t thresh_u = s_meta[4], need_eq = s_meta[5], total_gt = 2048u - need_eq;
    const uint32_t below_m = (lane > 0) ? ((1u << lane) - 1u) : 0u;
    uint32_t gt_so_far = 0u, eq_so_far = 0u;

    for (int base = 0; base < n_hist; base += 256) {
        const int i = base + tid;
        bool is_gt = false, is_eq = false;
        float val = 0.0f;
        if (i < n_hist) {
            val = sc[i];
            const uint32_t u = d_f32_to_ord(val);
            is_gt = (u > thresh_u);
            is_eq = (u == thresh_u);
        }
        const uint32_t m_gt = __ballot_sync(0xFFFFFFFFu, is_gt);
        const uint32_t m_eq = __ballot_sync(0xFFFFFFFFu, is_eq);
        if (lane == 0) {
            s_wgt[warp] = uint32_t(__popc(m_gt));
            s_weq[warp] = uint32_t(__popc(m_eq));
        }
        __syncthreads();
        uint32_t wg_off = 0u, we_off = 0u;
        for (int w = 0; w < warp; ++w) { wg_off += s_wgt[w]; we_off += s_weq[w]; }
        if (is_gt) {
            const uint32_t gi = gt_so_far + wg_off + uint32_t(__popc(m_gt & below_m));
            if (gi < total_gt) {
                dst_s[gi] = val;
                dst_g[gi] = (cp_world > 1) ? d_cp2_global_tok(cp_rank, i) : i;
            }
        }
        if (is_eq) {
            const uint32_t ei = eq_so_far + we_off + uint32_t(__popc(m_eq & below_m));
            if (ei < need_eq) {
                dst_s[total_gt + ei] = val;
                dst_g[total_gt + ei] = (cp_world > 1) ? d_cp2_global_tok(cp_rank, i) : i;
            }
        }
        uint32_t sum_gt = 0u, sum_eq = 0u;
        #pragma unroll
        for (int w = 0; w < 8; ++w) { sum_gt += s_wgt[w]; sum_eq += s_weq[w]; }
        gt_so_far += sum_gt;
        eq_so_far += sum_eq;
        __syncthreads();
    }
    if (tid == 0) top_cnt_i32[m] = 2048;
}

__global__ __launch_bounds__(256, 2)
void k_dsa_merge_cp2_topk2048(
    const float* __restrict__ gathered_scores_f32,
    const int32_t* __restrict__ gathered_gtok_i32,
    const int32_t* __restrict__ gathered_cnt_i32,
    int32_t* __restrict__ sel_indices_i32,
    int32_t* __restrict__ sel_counts_i32,
    int M, int cp_world, int32_t pos0, int stride_sel,
    uint64_t tree_mask_8x8, uint32_t tree_pos_pack)
{
    __shared__ uint32_t s_hist[2048];
    __shared__ uint32_t s_meta[6];
    __shared__ uint32_t s_wgt[8];
    __shared__ uint32_t s_weq[8];

    const int m    = int(blockIdx.x);
    const int tid  = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int cnt0 = gathered_cnt_i32[m];
    const int cnt1 = (cp_world > 1) ? gathered_cnt_i32[M + m] : 0;
    const int tot  = cnt0 + cnt1;

    const float* __restrict__ sc0 = gathered_scores_f32 + size_t(m) * 2048u;
    const float* __restrict__ sc1 = (cp_world > 1) ? (gathered_scores_f32 + (size_t(M) + size_t(m)) * 2048u) : sc0;
    const int32_t* __restrict__ gk0 = gathered_gtok_i32 + size_t(m) * 2048u;
    const int32_t* __restrict__ gk1 = (cp_world > 1) ? (gathered_gtok_i32 + (size_t(M) + size_t(m)) * 2048u) : gk0;

    int32_t* __restrict__ dst = sel_indices_i32 + size_t(m) * size_t(stride_sel);
    int n_hist_out = 0;

    if (tot <= 2048) {
        for (int i = tid; i < tot; i += 256) {
            dst[i] = (i < cnt0) ? gk0[i] : gk1[i - cnt0];
        }
        n_hist_out = tot;
    } else {
        auto get_sc = [&](int i) -> float { return (i < cnt0) ? sc0[i] : sc1[i - cnt0]; };
        auto get_gk = [&](int i) -> int32_t { return (i < cnt0) ? gk0[i] : gk1[i - cnt0]; };

        for (int b = tid; b < 2048; b += 256) s_hist[b] = 0u;
        __syncthreads();
        for (int i = tid; i < tot; i += 256) atomicAdd(&s_hist[d_f32_to_ord(get_sc(i)) >> 21], 1u);
        __syncthreads();
        if (tid == 0) {
            uint32_t above = 0u, b1 = 0u;
            for (int b = 2047; b >= 0; --b) {
                const uint32_t c = s_hist[b];
                if (above + c >= 2048u) { b1 = uint32_t(b); break; }
                above += c;
            }
            s_meta[0] = b1; s_meta[1] = 2048u - above;
        }
        __syncthreads();
        const uint32_t b1 = s_meta[0], need1 = s_meta[1];

        for (int b = tid; b < 2048; b += 256) s_hist[b] = 0u;
        __syncthreads();
        for (int i = tid; i < tot; i += 256) {
            const uint32_t u = d_f32_to_ord(get_sc(i));
            if ((u >> 21) == b1) atomicAdd(&s_hist[(u >> 10) & 2047u], 1u);
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t above = 0u, b2 = 0u;
            for (int b = 2047; b >= 0; --b) {
                const uint32_t c = s_hist[b];
                if (above + c >= need1) { b2 = uint32_t(b); break; }
                above += c;
            }
            s_meta[2] = b2; s_meta[3] = need1 - above;
        }
        __syncthreads();
        const uint32_t p22 = (b1 << 11) | s_meta[2], need2 = s_meta[3];

        for (int b = tid; b < 1024; b += 256) s_hist[b] = 0u;
        __syncthreads();
        for (int i = tid; i < tot; i += 256) {
            const uint32_t u = d_f32_to_ord(get_sc(i));
            if ((u >> 10) == p22) atomicAdd(&s_hist[u & 1023u], 1u);
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t above = 0u, b3 = 0u;
            for (int b = 1023; b >= 0; --b) {
                const uint32_t c = s_hist[b];
                if (above + c >= need2) { b3 = uint32_t(b); break; }
                above += c;
            }
            s_meta[4] = (p22 << 10) | b3; s_meta[5] = need2 - above;
        }
        __syncthreads();
        const uint32_t thresh_u = s_meta[4], need_eq = s_meta[5], total_gt = 2048u - need_eq;
        const uint32_t below_m = (lane > 0) ? ((1u << lane) - 1u) : 0u;
        uint32_t gt_so_far = 0u, eq_so_far = 0u;

        for (int base = 0; base < tot; base += 256) {
            const int i = base + tid;
            bool is_gt = false, is_eq = false;
            if (i < tot) {
                const uint32_t u = d_f32_to_ord(get_sc(i));
                is_gt = (u > thresh_u);
                is_eq = (u == thresh_u);
            }
            const uint32_t m_gt = __ballot_sync(0xFFFFFFFFu, is_gt);
            const uint32_t m_eq = __ballot_sync(0xFFFFFFFFu, is_eq);
            if (lane == 0) {
                s_wgt[warp] = uint32_t(__popc(m_gt));
                s_weq[warp] = uint32_t(__popc(m_eq));
            }
            __syncthreads();
            uint32_t wg_off = 0u, we_off = 0u;
            for (int w = 0; w < warp; ++w) { wg_off += s_wgt[w]; we_off += s_weq[w]; }
            if (is_gt) {
                const uint32_t gi = gt_so_far + wg_off + uint32_t(__popc(m_gt & below_m));
                if (gi < total_gt) dst[gi] = get_gk(i);
            }
            if (is_eq) {
                const uint32_t ei = eq_so_far + we_off + uint32_t(__popc(m_eq & below_m));
                if (ei < need_eq) dst[total_gt + ei] = get_gk(i);
            }
            uint32_t sum_gt = 0u, sum_eq = 0u;
            #pragma unroll
            for (int w = 0; w < 8; ++w) { sum_gt += s_wgt[w]; sum_eq += s_weq[w]; }
            gt_so_far += sum_gt; eq_so_far += sum_eq;
            __syncthreads();
        }
        n_hist_out = 2048;
    }

    const bool t_on = (tree_mask_8x8 != 0ULL);
    const int32_t q_eff_pos = (!t_on) ? (pos0 + m) : (pos0 + int32_t((tree_pos_pack >> (m * 4)) & 0xFu));
    const int32_t swa_start = (q_eff_pos >= 127) ? (q_eff_pos - 127) : 0;
    const int32_t p_end = (!t_on) ? (pos0 + m) : (pos0 + M - 1);
    int swa_len = (p_end >= swa_start) ? (p_end - swa_start + 1) : 0;
    if (swa_len > stride_sel) swa_len = stride_sel;
    if (n_hist_out + swa_len > stride_sel) n_hist_out = stride_sel - swa_len;
    __syncthreads();
    for (int k = tid; k < swa_len; k += 256) dst[n_hist_out + k] = swa_start + k;
    if (tid == 0) sel_counts_i32[m] = n_hist_out + swa_len;
}

__global__ __launch_bounds__(256, 8)
void k_embed_lookup_bf16(
    const uint16_t* __restrict__ embed_shard, const int32_t* __restrict__ ids,
    uint16_t* __restrict__ out_bf16, int H, int vocab_begin, int vocab_local)
{
    const int m = int(blockIdx.y);
    const int d = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (d >= H) return;
    const int32_t tid_tok = ids[m];
    const int32_t local_id = tid_tok - vocab_begin;
    out_bf16[size_t(m) * size_t(H) + size_t(d)] =
        (local_id >= 0 && local_id < vocab_local)
        ? embed_shard[size_t(local_id) * size_t(H) + size_t(d)] : uint16_t(0u);
}

__global__ __launch_bounds__(256, 8)
void k_f32_to_bf16(const float* __restrict__ in_f32, uint16_t* __restrict__ out_bf16, int total) {
    const int i = int(blockIdx.x) * 256 + int(threadIdx.x);
    const int n8 = total >> 3;
    if (i < n8) {
        const float4 a = reinterpret_cast<const float4*>(in_f32)[i * 2];
        const float4 b = reinterpret_cast<const float4*>(in_f32)[i * 2 + 1];
        reinterpret_cast<uint4*>(out_bf16)[i] = d_pack_bf16x8(a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w);
    } else if (i == n8) {
        for (int k = n8 * 8; k < total; ++k) out_bf16[k] = d_f32_to_bf16(in_f32[k]);
    }
}

__global__ __launch_bounds__(256, 4)
void k_rmsnorm_f32_to_bf16(const float* __restrict__ in_f32, const uint16_t* __restrict__ w_bf16,
                           uint16_t* __restrict__ out_bf16, int D, float eps) {
    __shared__ float s_w[8];
    const int m = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const float* __restrict__ xr = in_f32 + size_t(m) * size_t(D);
    uint16_t* __restrict__ yr = out_bf16 + size_t(m) * size_t(D);
    float ss = 0.0f;
    for (int d = tid; d < D; d += 256) {
        const float v = xr[d];
        ss = fmaf(v, v, ss);
    }
    const float tot = d_block_sum256(ss, s_w);
    const float inv = rsqrtf(tot / float(D) + eps);
    for (int d = tid; d < D; d += 256) {
        yr[d] = d_f32_to_bf16(xr[d] * inv * d_bf16_to_f32(w_bf16[d]));
    }
}

__global__ __launch_bounds__(256, 8)
void k_fill_iota_i32(int32_t* __restrict__ out, int count, int32_t start_val) {
    const int i = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (i < count) out[i] = start_val + i;
}

__global__ __launch_bounds__(256, 8)
void k_scatter_allgather_heads_bf16(
    const uint16_t* __restrict__ tp_buf, uint16_t* __restrict__ dst_bf16,
    int tp_size, int M, int h_loc, int head_dim)
{
    const int r   = int(blockIdx.z);
    const int m   = int(blockIdx.y);
    const int idx = int(blockIdx.x) * 256 + int(threadIdx.x);
    const int row_elems = h_loc * head_dim;
    if (r >= tp_size || m >= M || idx >= row_elems) return;
    const size_t src_off = ((size_t(r) * size_t(M) + size_t(m)) * size_t(row_elems)) + size_t(idx);
    const size_t dst_off = (size_t(m) * size_t(tp_size) + size_t(r)) * size_t(row_elems) + size_t(idx);
    dst_bf16[dst_off] = tp_buf[src_off];
}

__global__ __launch_bounds__(256, 4)
void k_bf16_x_f32_w_gemm(
    const uint16_t* __restrict__ x_bf16,
    const float* __restrict__ w_f32,
    float* __restrict__ y_f32,
    int N, int K)
{
    const int tid  = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n    = int(blockIdx.x) * 8 + warp;
    const int m    = int(blockIdx.y);
    if (n >= N) return;

    const uint16_t* __restrict__ xr = x_bf16 + size_t(m) * size_t(K);
    const float* __restrict__ wr    = w_f32 + size_t(n) * size_t(K);
    float acc = 0.0f;
    if ((K & 7) == 0) {
        const int k8 = K >> 3;
        const uint4* __restrict__ x4 = reinterpret_cast<const uint4*>(xr);
        const float4* __restrict__ w4 = reinterpret_cast<const float4*>(wr);
        for (int j = lane; j < k8; j += 32) {
            const uint4 xv  = x4[j];
            const float4 wa = w4[j * 2 + 0];
            const float4 wb = w4[j * 2 + 1];
            acc = fmaf(d_bf16_to_f32(uint16_t(xv.x & 0xFFFFu)), wa.x, acc);
            acc = fmaf(d_bf16_to_f32(uint16_t(xv.x >> 16)),     wa.y, acc);
            acc = fmaf(d_bf16_to_f32(uint16_t(xv.y & 0xFFFFu)), wa.z, acc);
            acc = fmaf(d_bf16_to_f32(uint16_t(xv.y >> 16)),     wa.w, acc);
            acc = fmaf(d_bf16_to_f32(uint16_t(xv.z & 0xFFFFu)), wb.x, acc);
            acc = fmaf(d_bf16_to_f32(uint16_t(xv.z >> 16)),     wb.y, acc);
            acc = fmaf(d_bf16_to_f32(uint16_t(xv.w & 0xFFFFu)), wb.z, acc);
            acc = fmaf(d_bf16_to_f32(uint16_t(xv.w >> 16)),     wb.w, acc);
        }
    } else {
        for (int k = lane; k < K; k += 32) {
            acc = fmaf(d_bf16_to_f32(xr[k]), wr[k], acc);
        }
    }
    acc = d_warp_sum32(acc);
    if (lane == 0) y_f32[size_t(m) * size_t(N) + size_t(n)] = acc;
}

template <int M_STATIC>
__global__ __launch_bounds__(256, 2)
void k_dsa_q_absorb_uk_ws(
    const uint16_t* __restrict__ q_bf16,
    const uint16_t* __restrict__ kv_b_bf16,
    uint16_t* __restrict__ q_abs_bf16,
    int n_heads)
{
    const int h = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    __shared__ float s_qn[M_STATIC][192];
    if (tid < 192) {
        #pragma unroll
        for (int m = 0; m < M_STATIC; ++m) {
            s_qn[m][tid] = d_bf16_to_f32(q_bf16[(size_t(m) * size_t(n_heads) + size_t(h)) * 256u + size_t(tid)]);
        }
    }
    __syncthreads();

    const uint16_t* __restrict__ wuk = kv_b_bf16 + size_t(h) * 448u * 512u;
    for (int pass = 0; pass < 2; ++pass) {
        const int r = tid + pass * 256;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
        for (int d = 0; d < 192; ++d) {
            const float wv = d_bf16_to_f32(wuk[size_t(d) * 512u + size_t(r)]);
            a0 = fmaf(s_qn[0][d], wv, a0);
            if constexpr (M_STATIC > 1) a1 = fmaf(s_qn[1][d], wv, a1);
            if constexpr (M_STATIC > 2) a2 = fmaf(s_qn[2][d], wv, a2);
            if constexpr (M_STATIC > 3) a3 = fmaf(s_qn[3][d], wv, a3);
            if constexpr (M_STATIC > 4) a4 = fmaf(s_qn[4][d], wv, a4);
            if constexpr (M_STATIC > 5) a5 = fmaf(s_qn[5][d], wv, a5);
            if constexpr (M_STATIC > 6) a6 = fmaf(s_qn[6][d], wv, a6);
            if constexpr (M_STATIC > 7) a7 = fmaf(s_qn[7][d], wv, a7);
        }
        q_abs_bf16[(size_t(0) * size_t(n_heads) + size_t(h)) * 576u + size_t(r)] = d_f32_to_bf16(a0);
        if constexpr (M_STATIC > 1) q_abs_bf16[(size_t(1) * size_t(n_heads) + size_t(h)) * 576u + size_t(r)] = d_f32_to_bf16(a1);
        if constexpr (M_STATIC > 2) q_abs_bf16[(size_t(2) * size_t(n_heads) + size_t(h)) * 576u + size_t(r)] = d_f32_to_bf16(a2);
        if constexpr (M_STATIC > 3) q_abs_bf16[(size_t(3) * size_t(n_heads) + size_t(h)) * 576u + size_t(r)] = d_f32_to_bf16(a3);
        if constexpr (M_STATIC > 4) q_abs_bf16[(size_t(4) * size_t(n_heads) + size_t(h)) * 576u + size_t(r)] = d_f32_to_bf16(a4);
        if constexpr (M_STATIC > 5) q_abs_bf16[(size_t(5) * size_t(n_heads) + size_t(h)) * 576u + size_t(r)] = d_f32_to_bf16(a5);
        if constexpr (M_STATIC > 6) q_abs_bf16[(size_t(6) * size_t(n_heads) + size_t(h)) * 576u + size_t(r)] = d_f32_to_bf16(a6);
        if constexpr (M_STATIC > 7) q_abs_bf16[(size_t(7) * size_t(n_heads) + size_t(h)) * 576u + size_t(r)] = d_f32_to_bf16(a7);
    }
    if (tid < 64) {
        #pragma unroll
        for (int m = 0; m < M_STATIC; ++m) {
            q_abs_bf16[(size_t(m) * size_t(n_heads) + size_t(h)) * 576u + 512u + size_t(tid)] =
                q_bf16[(size_t(m) * size_t(n_heads) + size_t(h)) * 256u + 192u + size_t(tid)];
        }
    }
}

template <int M_STATIC>
__global__ __launch_bounds__(256, 4)
void k_dsa_o_project_uv_ws(
    const uint16_t* __restrict__ o_lat_bf16,
    const uint16_t* __restrict__ kv_b_bf16,
    uint16_t* __restrict__ o_v_bf16,
    int n_heads)
{
    const int tid  = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d    = int(blockIdx.x) * 8 + warp; // 0..255
    const int h    = int(blockIdx.y);            // 0..n_heads-1
    if (d >= 256) return;

    const uint4* __restrict__ wptr = reinterpret_cast<const uint4*>(
        kv_b_bf16 + (size_t(h) * 448u + 192u + size_t(d)) * 512u);
    const uint4 w0 = wptr[lane];
    const uint4 w1 = wptr[lane + 32];

    auto proj_row = [&](int m) {
        const uint4* __restrict__ xptr = reinterpret_cast<const uint4*>(
            o_lat_bf16 + (size_t(m) * size_t(n_heads) + size_t(h)) * 512u);
        const float s = d_warp_sum32(d_dot8_bf16_u4(xptr[lane], w0) + d_dot8_bf16_u4(xptr[lane + 32], w1));
        if (lane == 0) o_v_bf16[(size_t(m) * size_t(n_heads) + size_t(h)) * 256u + size_t(d)] = d_f32_to_bf16(s);
    };
    proj_row(0);
    if constexpr (M_STATIC > 1) proj_row(1);
    if constexpr (M_STATIC > 2) proj_row(2);
    if constexpr (M_STATIC > 3) proj_row(3);
    if constexpr (M_STATIC > 4) proj_row(4);
    if constexpr (M_STATIC > 5) proj_row(5);
    if constexpr (M_STATIC > 6) proj_row(6);
    if constexpr (M_STATIC > 7) proj_row(7);
}

__global__ __launch_bounds__(256, 4)
void k_dsa_vha_lrga(
    const uint16_t* __restrict__ o_in,
    const float* __restrict__ vha_m,
    const uint16_t* __restrict__ gate_bf16,
    uint16_t* __restrict__ out_bf16,
    int total_heads, int head_begin, int head_count)
{
    const int h_loc = int(blockIdx.x);
    const int m     = int(blockIdx.y);
    const int d     = int(threadIdx.x); // 0..255
    if (h_loc >= head_count) return;
    const int h = head_begin + h_loc;
    const uint16_t* __restrict__ tok  = o_in + size_t(m) * size_t(total_heads) * 256u;
    const float* __restrict__ mrow    = vha_m + size_t(h) * size_t(total_heads);
    float y = 0.0f;
    for (int g = 0; g < total_heads; ++g) {
        y = fmaf(mrow[g], d_bf16_to_f32(tok[size_t(g) * 256u + size_t(d)]), y);
    }
    const size_t idx = (size_t(m) * size_t(head_count) + size_t(h_loc)) * 256u + size_t(d);
    out_bf16[idx] = d_f32_to_bf16(y * d_sigmoid(d_bf16_to_f32(gate_bf16[idx])));
}

template <int M_STATIC>
__global__ __launch_bounds__(256, 4)
void k_hca_grouped_wo_a_lrga_ws(
    const uint16_t* __restrict__ o_bf16,
    const uint16_t* __restrict__ wo_a_bf16,
    const uint16_t* __restrict__ gate_bf16,
    uint16_t* __restrict__ z_out_bf16,
    int n_groups, int o_lora_rank)
{
    const int tid  = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r    = int(blockIdx.x) * 8 + warp;
    const int g    = int(blockIdx.y);
    if (r >= o_lora_rank) return;

    const size_t x_tok_stride = size_t(n_groups) * 4096u;
    const uint4* __restrict__ w4 = reinterpret_cast<const uint4*>(
        wo_a_bf16 + (size_t(g) * size_t(o_lora_rank) + size_t(r)) * 4096u);
    const uint4* __restrict__ x0 = reinterpret_cast<const uint4*>(o_bf16 + size_t(0) * x_tok_stride + size_t(g) * 4096u);
    const uint4* __restrict__ x1 = (M_STATIC > 1) ? reinterpret_cast<const uint4*>(o_bf16 + size_t(1) * x_tok_stride + size_t(g) * 4096u) : x0;
    const uint4* __restrict__ x2 = (M_STATIC > 2) ? reinterpret_cast<const uint4*>(o_bf16 + size_t(2) * x_tok_stride + size_t(g) * 4096u) : x0;
    const uint4* __restrict__ x3 = (M_STATIC > 3) ? reinterpret_cast<const uint4*>(o_bf16 + size_t(3) * x_tok_stride + size_t(g) * 4096u) : x0;
    const uint4* __restrict__ x4 = (M_STATIC > 4) ? reinterpret_cast<const uint4*>(o_bf16 + size_t(4) * x_tok_stride + size_t(g) * 4096u) : x0;
    const uint4* __restrict__ x5 = (M_STATIC > 5) ? reinterpret_cast<const uint4*>(o_bf16 + size_t(5) * x_tok_stride + size_t(g) * 4096u) : x0;
    const uint4* __restrict__ x6 = (M_STATIC > 6) ? reinterpret_cast<const uint4*>(o_bf16 + size_t(6) * x_tok_stride + size_t(g) * 4096u) : x0;
    const uint4* __restrict__ x7 = (M_STATIC > 7) ? reinterpret_cast<const uint4*>(o_bf16 + size_t(7) * x_tok_stride + size_t(g) * 4096u) : x0;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    for (int k8 = lane; k8 < 512; k8 += 32) {
        const uint4 wv = w4[k8];
        a0 += d_dot8_bf16_u4(x0[k8], wv);
        if constexpr (M_STATIC > 1) a1 += d_dot8_bf16_u4(x1[k8], wv);
        if constexpr (M_STATIC > 2) a2 += d_dot8_bf16_u4(x2[k8], wv);
        if constexpr (M_STATIC > 3) a3 += d_dot8_bf16_u4(x3[k8], wv);
        if constexpr (M_STATIC > 4) a4 += d_dot8_bf16_u4(x4[k8], wv);
        if constexpr (M_STATIC > 5) a5 += d_dot8_bf16_u4(x5[k8], wv);
        if constexpr (M_STATIC > 6) a6 += d_dot8_bf16_u4(x6[k8], wv);
        if constexpr (M_STATIC > 7) a7 += d_dot8_bf16_u4(x7[k8], wv);
    }
    a0 = d_warp_sum32(a0);
    if constexpr (M_STATIC > 1) a1 = d_warp_sum32(a1);
    if constexpr (M_STATIC > 2) a2 = d_warp_sum32(a2);
    if constexpr (M_STATIC > 3) a3 = d_warp_sum32(a3);
    if constexpr (M_STATIC > 4) a4 = d_warp_sum32(a4);
    if constexpr (M_STATIC > 5) a5 = d_warp_sum32(a5);
    if constexpr (M_STATIC > 6) a6 = d_warp_sum32(a6);
    if constexpr (M_STATIC > 7) a7 = d_warp_sum32(a7);

    if (lane == 0) {
        const size_t o_stride = size_t(n_groups * o_lora_rank);
        const size_t col = size_t(g * o_lora_rank + r);
        auto emit = [&](int m, float acc) {
            const size_t idx = size_t(m) * o_stride + col;
            z_out_bf16[idx] = d_f32_to_bf16(acc * d_sigmoid(d_bf16_to_f32(gate_bf16[idx])));
        };
        emit(0, a0);
        if constexpr (M_STATIC > 1) emit(1, a1);
        if constexpr (M_STATIC > 2) emit(2, a2);
        if constexpr (M_STATIC > 3) emit(3, a3);
        if constexpr (M_STATIC > 4) emit(4, a4);
        if constexpr (M_STATIC > 5) emit(5, a5);
        if constexpr (M_STATIC > 6) emit(6, a6);
        if constexpr (M_STATIC > 7) emit(7, a7);
    }
}

__global__ __launch_bounds__(256, 4)
void k_split_sigmoid_top10_route(
    const float* __restrict__ logits_2E,
    const float* __restrict__ corr_bias,
    const float* __restrict__ scale_param,
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    int max_expert)
{
    __shared__ float s_scores[512];
    __shared__ float s_sel[512];
    __shared__ float s_val[256];
    __shared__ int32_t s_idx[256];
    const int m = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const float* __restrict__ row = logits_2E + size_t(m) * 1024u;

    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int e = tid + pass * 256;
        const float sc = d_sigmoid(row[e]) + d_sigmoid(row[512 + e]);
        s_scores[e] = sc;
        s_sel[e]    = (e < max_expert) ? (sc + corr_bias[e]) : -1e38f;
    }
    __syncthreads();

    float w_sum = 0.0f;
    int32_t* __restrict__ oids = topk_ids + size_t(m) * 10u;
    float* __restrict__ ows = topk_weights + size_t(m) * 10u;

    for (int k = 0; k < 10; ++k) {
        float bv = s_sel[tid];
        int32_t bi = tid;
        const float v2 = s_sel[tid + 256];
        if (v2 > bv) { bv = v2; bi = tid + 256; }
        s_val[tid] = bv;
        s_idx[tid] = bi;
        __syncthreads();
        for (int s = 128; s >= 1; s >>= 1) {
            if (tid < s) {
                if (s_val[tid + s] > s_val[tid] || (s_val[tid + s] == s_val[tid] && s_idx[tid + s] < s_idx[tid])) {
                    s_val[tid] = s_val[tid + s];
                    s_idx[tid] = s_idx[tid + s];
                }
            }
            __syncthreads();
        }
        if (tid == 0) {
            const int32_t win = s_idx[0];
            oids[k] = win;
            const float w = s_scores[win];
            ows[k] = w;
            w_sum += w;
            s_sel[win] = -1e38f;
        }
        __syncthreads();
    }
    if (tid == 0) {
        const float inv = 1.0f / fmaxf(w_sum, 1e-20f);
        for (int k = 0; k < 10; ++k) {
            ows[k] = (ows[k] * inv) * scale_param[oids[k]];
        }
    }
}

__global__ __launch_bounds__(256, 8)
void k_ep_prepare_pairs(
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    const uint16_t* __restrict__ slot_to_raw_or_null,
    int32_t* __restrict__ pair_tok,
    int32_t* __restrict__ pair_slot,
    int32_t* __restrict__ pair_local_exp,
    float* __restrict__ pair_weight,
    int total_pairs, int topk, int exp_begin, int exp_end)
{
    const int p = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (p >= total_pairs) return;
    const int tok  = p / topk;
    const int slot = p - tok * topk;
    int eid = topk_ids[p];
    if (slot_to_raw_or_null != nullptr && eid >= 0 && eid < 512) {
        eid = int(slot_to_raw_or_null[eid]);
    }
    pair_tok[p]  = tok;
    pair_slot[p] = slot;
    if (eid >= exp_begin && eid < exp_end) {
        pair_local_exp[p] = eid - exp_begin;
        pair_weight[p]    = topk_weights[p];
    } else {
        pair_local_exp[p] = -1;
        pair_weight[p]    = 0.0f;
    }
}

__global__ __launch_bounds__(256, 8)
void k_mhc_mean4_bf16(const uint16_t* __restrict__ res_4xH, uint16_t* __restrict__ out_H, int H) {
    const int m = int(blockIdx.y);
    const int h = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (h >= H) return;
    const uint16_t* __restrict__ r = res_4xH + size_t(m) * size_t(4 * H);
    const float s = d_bf16_to_f32(r[h])
                  + d_bf16_to_f32(r[H + h])
                  + d_bf16_to_f32(r[2 * H + h])
                  + d_bf16_to_f32(r[3 * H + h]);
    out_H[size_t(m) * size_t(H) + size_t(h)] = d_f32_to_bf16(0.25f * s);
}

__global__ __launch_bounds__(256, 8)
void k_dspark_swa_ring_write(
    const uint16_t* __restrict__ kv_norm_bf16,
    const int32_t* __restrict__ pos_ids,
    const float* __restrict__ cos_hi, const float* __restrict__ sin_hi,
    const float* __restrict__ cos_lo, const float* __restrict__ sin_lo,
    uint16_t* __restrict__ swa_ring_256)
{
    const int m   = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int32_t pos = pos_ids[m];
    if (pos < 0) return;
    const uint16_t* __restrict__ src = kv_norm_bf16 + size_t(m) * 512u;
    uint16_t* __restrict__ dst       = swa_ring_256 + size_t(pos & 255) * 512u;
    float v0 = d_bf16_to_f32(src[tid * 2]);
    float v1 = d_bf16_to_f32(src[tid * 2 + 1]);
    if (tid >= 224) {
        float c, s;
        d_rope2d_lookup(pos, tid - 224, cos_hi, sin_hi, cos_lo, sin_lo, c, s);
        const float r0 = fmaf(v0, c, -(v1 * s));
        const float r1 = fmaf(v1, c,   v0 * s);
        v0 = r0; v1 = r1;
    }
    dst[tid * 2]     = d_f32_to_bf16(v0);
    dst[tid * 2 + 1] = d_f32_to_bf16(v1);
}

__global__ __launch_bounds__(256, 8)
void k_dspark_broadcast_noise_and_pos(
    const uint16_t* __restrict__ noise_emb,
    uint16_t* __restrict__ x_in,
    int32_t* __restrict__ pos_ids,
    int32_t pos0, int B, int H)
{
    const int bx  = int(blockIdx.x);
    const int by  = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    if (bx == 0 && by == 0) {
        for (int i = tid; i < B; i += 256) pos_ids[i] = pos0 + i;
    }
    const int dst_row = by + 1;
    if (dst_row < B) {
        const int h8  = H >> 3;
        const int idx = bx * 256 + tid;
        if (idx < h8) {
            const uint4* __restrict__ src8 = reinterpret_cast<const uint4*>(noise_emb);
            uint4* __restrict__ dst8       = reinterpret_cast<uint4*>(x_in + size_t(dst_row) * size_t(H));
            dst8[idx] = src8[idx];
        }
    }
}

__global__ __launch_bounds__(32, 8)
void k_dspark_swa_noncausal_block_attn(
    const uint16_t* __restrict__ q_bf16,
    const uint16_t* __restrict__ swa_ring_256,
    const float* __restrict__ attn_sink,
    uint16_t* __restrict__ out_bf16,
    int n_heads, int32_t query_pos0, int K, int sliding_window)
{
    const int h    = int(blockIdx.x);
    const int qi   = int(blockIdx.y);
    const int lane = int(threadIdx.x); // 0..31 -> 16 dims/lane = 512 dims
    const uint16_t* __restrict__ qh = q_bf16 + (size_t(qi) * size_t(n_heads) + size_t(h)) * 512u + size_t(lane) * 16u;
    float q[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) q[i] = d_bf16_to_f32(qh[i]);
    constexpr float kScale = 0.04419417382415922f;

    const int32_t q_pos = query_pos0 + qi;
    const int32_t p_beg = (q_pos - sliding_window + 1 > 0) ? (q_pos - sliding_window + 1) : 0;
    const int32_t p_end = query_pos0 + K;

    float m_max = attn_sink ? attn_sink[h] : -1e30f;
    float l_sum = attn_sink ? 1.0f : 0.0f;
    float o[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) o[i] = 0.0f;

    for (int32_t p = p_beg; p < p_end; ++p) {
        const uint16_t* __restrict__ kv = swa_ring_256 + size_t(p & 255) * 512u + size_t(lane) * 16u;
        float k[16];
        float dp = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            k[i] = d_bf16_to_f32(kv[i]);
            dp = fmaf(q[i], k[i], dp);
        }
        const float score = d_warp_sum32(dp) * kScale;
        const float m_new = (score > m_max) ? score : m_max;
        const float alpha = __expf(m_max - m_new);
        const float beta  = __expf(score - m_new);
        l_sum = fmaf(l_sum, alpha, beta);
        #pragma unroll
        for (int i = 0; i < 16; ++i) o[i] = fmaf(o[i], alpha, beta * k[i]);
        m_max = m_new;
    }
    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    uint16_t* __restrict__ dst = out_bf16 + (size_t(qi) * size_t(n_heads) + size_t(h)) * 512u + size_t(lane) * 16u;
    #pragma unroll
    for (int i = 0; i < 16; ++i) dst[i] = d_f32_to_bf16(o[i] * inv_l);
}

__global__ __launch_bounds__(256, 8)
void k_dspark_add_bias_multimax_f32(
    const float* __restrict__ base_logits, const float* __restrict__ bias,
    const float* __restrict__ r, const float* __restrict__ t,
    float* __restrict__ out_logits, int V)
{
    const int v = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (v >= V) return;
    const float bx = base_logits[v];
    if (isinf(bx) && bx < 0.0f) { out_logits[v] = bx; return; }
    float x = bx + (bias ? bias[v] : 0.0f);
    if (r != nullptr && t != nullptr) {
        const float a = fmaxf(0.0f, r[0] - x);
        const float b = fmaxf(0.0f, x - r[1]);
        const float c = fmaxf(0.0f, r[2] - x);
        const float d = fmaxf(0.0f, x - r[3]);
        float y = __fadd_rn(x, __fmul_rn(t[0], a));
        y = __fadd_rn(y, __fmul_rn(t[1], b));
        y = __fadd_rn(y, __fmul_rn(t[2], __fmul_rn(c, c)));
        y = __fadd_rn(y, __fmul_rn(t[3], __fmul_rn(d, d)));
        x = y;
    }
    out_logits[v] = x;
}

__global__ __launch_bounds__(256, 4)
void k_dspark_markov_bias_multimax_bf16(
    const uint16_t* __restrict__ me_bf16,
    const uint16_t* __restrict__ w2_VxR_bf16,
    const float* __restrict__ base_logits,
    const float* __restrict__ r, const float* __restrict__ t,
    float* __restrict__ out_logits, int V, int R)
{
    __shared__ uint4 s_me[128]; // up to R=1024 BF16 (2 KiB)
    const int tid = int(threadIdx.x);
    const int R8  = R >> 3;
    const bool fast_u4 = ((R & 7) == 0 && R8 <= 128);
    if (fast_u4) {
        const uint4* __restrict__ me4 = reinterpret_cast<const uint4*>(me_bf16);
        for (int j = tid; j < R8; j += 256) s_me[j] = me4[j];
        __syncthreads();
    }

    const int warp = tid >> 5; // 8 warps/block -> 8 vocab rows/block
    const int lane = tid & 31;
    const int v = int(blockIdx.x) * 8 + warp;
    if (v >= V) return;

    const float bx = base_logits[v];
    if (isinf(bx) && bx < 0.0f) {
        if (lane == 0) out_logits[v] = bx;
        return;
    }

    const uint16_t* __restrict__ w_row = w2_VxR_bf16 + size_t(v) * size_t(R);
    float acc = 0.0f;
    if (fast_u4) {
        const uint4* __restrict__ w4 = reinterpret_cast<const uint4*>(w_row);
        for (int j = lane; j < R8; j += 32) acc += d_dot8_bf16_u4(s_me[j], w4[j]);
    } else {
        for (int ri = lane; ri < R; ri += 32) {
            acc = fmaf(d_bf16_to_f32(w_row[ri]), d_bf16_to_f32(me_bf16[ri]), acc);
        }
    }
    acc = d_warp_sum32(acc);
    if (lane == 0) {
        float x = bx + acc;
        if (r != nullptr && t != nullptr) {
            const float a = fmaxf(0.0f, r[0] - x);
            const float b = fmaxf(0.0f, x - r[1]);
            const float c = fmaxf(0.0f, r[2] - x);
            const float d = fmaxf(0.0f, x - r[3]);
            float y = __fadd_rn(x, __fmul_rn(t[0], a));
            y = __fadd_rn(y, __fmul_rn(t[1], b));
            y = __fadd_rn(y, __fmul_rn(t[2], __fmul_rn(c, c)));
            y = __fadd_rn(y, __fmul_rn(t[3], __fmul_rn(d, d)));
            x = y;
        }
        out_logits[v] = x;
    }
}

__global__ __launch_bounds__(256, 4)
void k_dspark_markov_embed_lookup(
    const uint16_t* __restrict__ markov_w1_T_shard, int32_t prev_token_id,
    int vocab_begin, int vocab_local, int R, uint16_t* __restrict__ me_out_bf16)
{
    const int r = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (r >= R) return;
    const int32_t lid = prev_token_id - vocab_begin;
    me_out_bf16[r] = (lid >= 0 && lid < vocab_local)
        ? markov_w1_T_shard[size_t(lid) * size_t(R) + size_t(r)] : uint16_t(0u);
}

__global__ __launch_bounds__(256, 4)
void k_dspark_conf_proj_f32(
    const uint16_t* __restrict__ head_hidden_bf16, const uint16_t* __restrict__ me_bf16,
    const float* __restrict__ conf_proj_w, int H, int R, float* __restrict__ conf_out_f32)
{
    __shared__ float s_w[8];
    const int tid = int(threadIdx.x);
    float acc = 0.0f;
    for (int d = tid; d < H; d += 256) {
        acc = fmaf(conf_proj_w[d], d_bf16_to_f32(head_hidden_bf16[d]), acc);
    }
    for (int r = tid; r < R; r += 256) {
        acc = fmaf(conf_proj_w[H + r], d_bf16_to_f32(me_bf16[r]), acc);
    }
    const float tot = d_block_sum256(acc, s_w);
    if (tid == 0) conf_out_f32[0] = d_sigmoid(tot);
}

}  // namespace

void launch_rmsnorm_bf16(const uint16_t* d_in_bf16, const uint16_t* d_w_bf16, uint16_t* d_out_bf16,
                         int M, int D, float eps, ErnieCudaStream stream) {
    if (M <= 0 || D <= 0) return;
    k_rmsnorm_bf16<<<dim3(M), dim3(256), 0, stream>>>(d_in_bf16, d_w_bf16, d_out_bf16, D, eps);
}

void launch_add_bf16_inplace(uint16_t* d_dst, const uint16_t* d_src, int total, ErnieCudaStream stream) {
    if (total <= 0) return;
    k_add_bf16_inplace<<<dim3((total + 255) / 256), dim3(256), 0, stream>>>(d_dst, d_src, total);
}

void launch_sigmoid_mul_bf16(uint16_t* d_x, const uint16_t* d_g, int total, ErnieCudaStream stream) {
    if (total <= 0) return;
    k_sigmoid_mul_bf16<<<dim3((total + 255) / 256), dim3(256), 0, stream>>>(d_x, d_g, total);
}

void launch_multimax_f32(float* d_logits, int M, int V, const float* d_ranges4, const float* d_ts4, ErnieCudaStream stream) {
    if (M <= 0 || V <= 0 || d_logits == nullptr || d_ranges4 == nullptr || d_ts4 == nullptr) return;
    k_multimax_f32<<<dim3((V + 255) / 256, M), dim3(256), 0, stream>>>(d_logits, V, d_ranges4, d_ts4);
}

void launch_argmax_f32(const float* d_logits, int32_t* d_out_id, int M, int V, ErnieCudaStream stream) {
    if (M <= 0 || V <= 0) return;
    k_argmax_f32<<<dim3(M), dim3(256), 0, stream>>>(d_logits, d_out_id, V);
}

void launch_mhc_pre_broadcast_norm(
    const uint16_t* d_embed_bf16, const float* d_fn_24x16384,
    const float* d_hc_scale3, const float* d_hc_base24, const uint16_t* d_norm_w_bf16,
    uint16_t* d_res_out_bf16, float* d_post_mix, float* d_comb_mix, uint16_t* d_layer_in_bf16,
    int M, int H, float rms_eps, float hc_eps, ErnieCudaStream stream) {
    if (M <= 0) return;
    k_mhc_pre_broadcast_norm<<<dim3(M), dim3(256), 0, stream>>>(
        d_embed_bf16, d_fn_24x16384, d_hc_scale3, d_hc_base24, d_norm_w_bf16,
        d_res_out_bf16, d_post_mix, d_comb_mix, d_layer_in_bf16, H, rms_eps, hc_eps);
}

void launch_mhc_pre_norm(
    const uint16_t* d_res_bf16, const float* d_raw_mixes_Mx24,
    const float* d_hc_scale3, const float* d_hc_base24, const uint16_t* d_norm_w_bf16,
    float* d_post_mix, float* d_comb_mix, uint16_t* d_layer_in_bf16,
    int M, int H, float rms_eps, float hc_eps, ErnieCudaStream stream) {
    if (M <= 0) return;
    k_mhc_pre_norm<<<dim3(M), dim3(256), 0, stream>>>(
        d_res_bf16, d_raw_mixes_Mx24, d_hc_scale3, d_hc_base24, d_norm_w_bf16,
        d_post_mix, d_comb_mix, d_layer_in_bf16, H, rms_eps, hc_eps);
}

void launch_mhc_post_update(
    const uint16_t* d_sublayer_bf16, const uint16_t* d_res_in_bf16,
    const float* d_post_mix, const float* d_comb_mix, uint16_t* d_res_out_bf16,
    int M, int H, ErnieCudaStream stream) {
    if (M <= 0) return;
    k_mhc_post_update<<<dim3((H + 127) / 128, M), dim3(128), 0, stream>>>(
        d_sublayer_bf16, d_res_in_bf16, d_post_mix, d_comb_mix, d_res_out_bf16, H);
}

void launch_mhc_head_contract(
    const uint16_t* d_res_bf16, const float* d_hc_head_fn,
    const float* d_hc_head_scale, const float* d_hc_head_base, const uint16_t* d_final_norm_w,
    uint16_t* d_out_bf16, int M, int H, float rms_eps, float hc_eps, ErnieCudaStream stream) {
    if (M <= 0) return;
    k_mhc_head_contract<<<dim3(M), dim3(256), 0, stream>>>(
        d_res_bf16, d_hc_head_fn, d_hc_head_scale, d_hc_head_base, d_final_norm_w,
        d_out_bf16, H, rms_eps, hc_eps);
}

void launch_hca_q_qknorm_rope(
    uint16_t* d_q_bf16, const int32_t* d_pos_ids, const Rope2DTableGpu& rope,
    int M, int n_heads, float eps, ErnieCudaStream stream) {
    if (M <= 0 || n_heads <= 0) return;
    k_hca_q_qknorm_rope<<<dim3(n_heads, M), dim3(256), 0, stream>>>(
        d_q_bf16, d_pos_ids, rope.d_cos_hi, rope.d_sin_hi, rope.d_cos_lo, rope.d_sin_lo, n_heads, eps);
}

void launch_hca_kv_rope_swa_insert(
    const uint16_t* d_kv_bf16, const int32_t* d_pos_ids, const Rope2DTableGpu& rope,
    uint16_t* d_swa_ring_bf16, int M, int32_t kv_slot_base, ErnieCudaStream stream) {
    if (M <= 0) return;
    k_hca_kv_rope_swa_insert<<<dim3(M), dim3(256), 0, stream>>>(
        d_kv_bf16, d_pos_ids, rope.d_cos_hi, rope.d_sin_hi, rope.d_cos_lo, rope.d_sin_lo,
        d_swa_ring_bf16, kv_slot_base);
}

void launch_hca_compressor_save_state(
    const float* d_wkv_f32, const float* d_wgate_f32, const float* d_ape_128x512,
    const int32_t* d_pos_ids, float* d_state_kv, float* d_state_score,
    int M, int32_t kv_slot_base, ErnieCudaStream stream) {
    if (M <= 0) return;
    k_hca_compressor_save_state<<<dim3(M), dim3(256), 0, stream>>>(
        d_wkv_f32, d_wgate_f32, d_ape_128x512, d_pos_ids, d_state_kv, d_state_score, kv_slot_base);
}

void launch_hca_compressor_reduce_norm_rope(
    const float* d_state_kv, const float* d_state_score, const uint16_t* d_comp_norm_w,
    const Rope2DTableGpu& rope, int32_t compressed_pos, uint16_t* d_comp_kv_dst_bf16,
    float eps, ErnieCudaStream stream) {
    k_hca_compressor_reduce_norm_rope<<<dim3(1), dim3(256), 0, stream>>>(
        d_state_kv, d_state_score, d_comp_norm_w, rope.d_cos_hi, rope.d_sin_hi,
        rope.d_cos_lo, rope.d_sin_lo, compressed_pos, d_comp_kv_dst_bf16, eps);
}

void launch_hca_attn_c128_swa_sink_batch(
    const uint16_t* d_q_bf16, const uint16_t* d_comp_kv_bf16, const uint16_t* d_swa_ring_bf16,
    const float* d_attn_sink, uint16_t* d_out_bf16,
    int n_heads, int32_t pos0, int M, int num_comp,
    uint64_t tree_mask_8x8, uint32_t tree_pos_pack, ErnieCudaStream stream) {
    if (M <= 0 || n_heads <= 0) return;
    k_hca_attn_c128_swa_sink_batch<<<dim3(n_heads, M), dim3(32), 0, stream>>>(
        d_q_bf16, d_comp_kv_bf16, d_swa_ring_bf16, d_attn_sink, d_out_bf16,
        n_heads, pos0, M, num_comp, tree_mask_8x8, tree_pos_pack);
}

void launch_hca_vha_invrope(
    const uint16_t* d_o_in, const float* d_vha_m, const int32_t* d_pos_ids,
    const Rope2DTableGpu& rope, uint16_t* d_o_out,
    int M, int total_heads, int head_begin, int head_count, ErnieCudaStream stream) {
    if (M <= 0 || head_count <= 0) return;
    k_hca_vha_invrope<<<dim3(head_count, M), dim3(256), 0, stream>>>(
        d_o_in, d_vha_m, d_pos_ids, rope.d_cos_hi, rope.d_sin_hi,
        rope.d_cos_lo, rope.d_sin_lo, d_o_out, total_heads, head_begin, head_count);
}

void launch_hca_grouped_wo_a_lrga(
    const uint16_t* d_o_bf16, const uint16_t* d_wo_a_bf16, const uint16_t* d_gate_bf16,
    uint16_t* d_z_out_bf16, int M, int n_groups, int o_lora_rank, ErnieCudaStream stream) {
    if (M <= 0 || n_groups <= 0 || o_lora_rank <= 0) return;
    const dim3 grid((o_lora_rank + 7) / 8, n_groups);
    for (int m0 = 0; m0 < M; m0 += 8) {
        const int cur = (M - m0 < 8) ? (M - m0) : 8;
        const uint16_t* xo = d_o_bf16 + size_t(m0) * size_t(n_groups) * 4096u;
        const uint16_t* go = d_gate_bf16 + size_t(m0) * size_t(n_groups) * size_t(o_lora_rank);
        uint16_t* zo       = d_z_out_bf16 + size_t(m0) * size_t(n_groups) * size_t(o_lora_rank);
        switch (cur) {
            case 1: k_hca_grouped_wo_a_lrga_ws<1><<<grid, dim3(256), 0, stream>>>(xo, d_wo_a_bf16, go, zo, n_groups, o_lora_rank); break;
            case 2: k_hca_grouped_wo_a_lrga_ws<2><<<grid, dim3(256), 0, stream>>>(xo, d_wo_a_bf16, go, zo, n_groups, o_lora_rank); break;
            case 3: k_hca_grouped_wo_a_lrga_ws<3><<<grid, dim3(256), 0, stream>>>(xo, d_wo_a_bf16, go, zo, n_groups, o_lora_rank); break;
            case 4: k_hca_grouped_wo_a_lrga_ws<4><<<grid, dim3(256), 0, stream>>>(xo, d_wo_a_bf16, go, zo, n_groups, o_lora_rank); break;
            case 5: k_hca_grouped_wo_a_lrga_ws<5><<<grid, dim3(256), 0, stream>>>(xo, d_wo_a_bf16, go, zo, n_groups, o_lora_rank); break;
            case 6: k_hca_grouped_wo_a_lrga_ws<6><<<grid, dim3(256), 0, stream>>>(xo, d_wo_a_bf16, go, zo, n_groups, o_lora_rank); break;
            case 7: k_hca_grouped_wo_a_lrga_ws<7><<<grid, dim3(256), 0, stream>>>(xo, d_wo_a_bf16, go, zo, n_groups, o_lora_rank); break;
            default: k_hca_grouped_wo_a_lrga_ws<8><<<grid, dim3(256), 0, stream>>>(xo, d_wo_a_bf16, go, zo, n_groups, o_lora_rank); break;
        }
    }
}

void launch_embed_lookup_bf16(
    const uint16_t* d_embed_shard_bf16, const int32_t* d_ids, uint16_t* d_out_bf16,
    int M, int H, int vocab_begin, int vocab_local, ErnieCudaStream stream) {
    if (M <= 0 || H <= 0) return;
    k_embed_lookup_bf16<<<dim3((H + 255) / 256, M), dim3(256), 0, stream>>>(
        d_embed_shard_bf16, d_ids, d_out_bf16, H, vocab_begin, vocab_local);
}

void launch_f32_to_bf16(const float* d_in_f32, uint16_t* d_out_bf16, int total, ErnieCudaStream stream) {
    if (total <= 0) return;
    const int n8 = (total + 7) / 8;
    k_f32_to_bf16<<<dim3((n8 + 255) / 256), dim3(256), 0, stream>>>(d_in_f32, d_out_bf16, total);
}

void launch_rmsnorm_f32_to_bf16(
    const float* d_in_f32, const uint16_t* d_w_bf16, uint16_t* d_out_bf16,
    int M, int D, float eps, ErnieCudaStream stream) {
    if (M <= 0 || D <= 0) return;
    k_rmsnorm_f32_to_bf16<<<dim3(M), dim3(256), 0, stream>>>(d_in_f32, d_w_bf16, d_out_bf16, D, eps);
}

void launch_fill_iota_i32(int32_t* d_out, int count, int32_t start_val, ErnieCudaStream stream) {
    if (count <= 0) return;
    k_fill_iota_i32<<<dim3((count + 255) / 256), dim3(256), 0, stream>>>(d_out, count, start_val);
}

void launch_scatter_allgather_heads_bf16(
    const uint16_t* d_tp_buf_bf16, uint16_t* d_dst_bf16,
    int tp_size, int M, int h_loc, int head_dim, ErnieCudaStream stream) {
    if (tp_size <= 0 || M <= 0 || h_loc <= 0 || head_dim <= 0) return;
    const int row_elems = h_loc * head_dim;
    k_scatter_allgather_heads_bf16<<<dim3((row_elems + 255) / 256, M, tp_size), dim3(256), 0, stream>>>(
        d_tp_buf_bf16, d_dst_bf16, tp_size, M, h_loc, head_dim);
}

void launch_bf16_x_f32_w_gemm(
    const uint16_t* d_x_bf16, const float* d_w_f32, float* d_y_f32,
    int M, int N, int K, ErnieCudaStream stream) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    k_bf16_x_f32_w_gemm<<<dim3((N + 7) / 8, M), dim3(256), 0, stream>>>(
        d_x_bf16, d_w_f32, d_y_f32, N, K);
}

void launch_dsa_mla_kv_norm_rope_append_cp2(
    uint16_t* d_q_bf16, const uint16_t* d_kv_a_raw_576, const uint16_t* d_kv_a_norm_w,
    const int32_t* d_pos_ids, const Rope2DTableGpu& rope,
    uint16_t* d_local_mla_kv_bf16, int M, int n_heads,
    int cp_rank, int cp_world, int max_local_kv, float eps, ErnieCudaStream stream,
    int32_t kv_slot_base) {
    if (M <= 0) return;
    k_dsa_mla_kv_norm_rope_append_cp2<<<dim3(n_heads + 1, M), dim3(256), 0, stream>>>(
        d_q_bf16, d_kv_a_raw_576, d_kv_a_norm_w, d_pos_ids,
        rope.d_cos_hi, rope.d_sin_hi, rope.d_cos_lo, rope.d_sin_lo,
        d_local_mla_kv_bf16, n_heads, cp_rank, cp_world, max_local_kv, eps, kv_slot_base);
}

void launch_dsa_q_absorb_uk(
    const uint16_t* d_q_bf16, const uint16_t* d_kv_b_bf16,
    uint16_t* d_q_abs_bf16, int M, int n_heads, ErnieCudaStream stream) {
    if (M <= 0 || n_heads <= 0) return;
    for (int m0 = 0; m0 < M; m0 += 8) {
        const int cur = (M - m0 < 8) ? (M - m0) : 8;
        const uint16_t* qp = d_q_bf16 + size_t(m0) * size_t(n_heads) * 256u;
        uint16_t* dp       = d_q_abs_bf16 + size_t(m0) * size_t(n_heads) * 576u;
        switch (cur) {
            case 1: k_dsa_q_absorb_uk_ws<1><<<dim3(n_heads), dim3(256), 0, stream>>>(qp, d_kv_b_bf16, dp, n_heads); break;
            case 2: k_dsa_q_absorb_uk_ws<2><<<dim3(n_heads), dim3(256), 0, stream>>>(qp, d_kv_b_bf16, dp, n_heads); break;
            case 3: k_dsa_q_absorb_uk_ws<3><<<dim3(n_heads), dim3(256), 0, stream>>>(qp, d_kv_b_bf16, dp, n_heads); break;
            case 4: k_dsa_q_absorb_uk_ws<4><<<dim3(n_heads), dim3(256), 0, stream>>>(qp, d_kv_b_bf16, dp, n_heads); break;
            case 5: k_dsa_q_absorb_uk_ws<5><<<dim3(n_heads), dim3(256), 0, stream>>>(qp, d_kv_b_bf16, dp, n_heads); break;
            case 6: k_dsa_q_absorb_uk_ws<6><<<dim3(n_heads), dim3(256), 0, stream>>>(qp, d_kv_b_bf16, dp, n_heads); break;
            case 7: k_dsa_q_absorb_uk_ws<7><<<dim3(n_heads), dim3(256), 0, stream>>>(qp, d_kv_b_bf16, dp, n_heads); break;
            default: k_dsa_q_absorb_uk_ws<8><<<dim3(n_heads), dim3(256), 0, stream>>>(qp, d_kv_b_bf16, dp, n_heads); break;
        }
    }
}

void launch_dsa_mla_cp2_partial(
    const uint16_t* d_q_abs_bf16, const uint16_t* d_local_mla_kv,
    const int32_t* d_sel_indices_or_null, const int32_t* d_sel_counts_or_null,
    float* d_partial_o_f32, float* d_partial_m_f32, float* d_partial_l_f32,
    int n_heads, int32_t pos0, int M, int stride_sel,
    int cp_rank, int cp_world,
    uint64_t tree_mask_8x8, uint32_t /*tree_pos_pack*/, ErnieCudaStream stream) {
    if (M <= 0 || n_heads <= 0) return;
    k_dsa_mla_cp2_partial<<<dim3(n_heads, M), dim3(32), 0, stream>>>(
        d_q_abs_bf16, d_local_mla_kv, d_sel_indices_or_null, d_sel_counts_or_null,
        d_partial_o_f32, d_partial_m_f32, d_partial_l_f32,
        n_heads, pos0, M, stride_sel, cp_rank, cp_world, tree_mask_8x8);
}

void launch_cp2_lse_combine(
    const float* d_o0_f32, const float* d_m0_f32, const float* d_l0_f32,
    const float* d_o1_f32, const float* d_m1_f32, const float* d_l1_f32,
    const float* d_attn_sink, uint16_t* d_o_out_bf16,
    int M, int total_heads, int head_begin, int head_count, ErnieCudaStream stream) {
    if (M <= 0 || head_count <= 0) return;
    k_cp2_lse_combine<<<dim3(head_count, M), dim3(256), 0, stream>>>(
        d_o0_f32, d_m0_f32, d_l0_f32, d_o1_f32, d_m1_f32, d_l1_f32,
        d_attn_sink, d_o_out_bf16, total_heads, head_begin, head_count);
}

void launch_dsa_o_project_uv(
    const uint16_t* d_o_lat_bf16, const uint16_t* d_kv_b_bf16,
    uint16_t* d_o_v_bf16, int M, int n_heads, ErnieCudaStream stream) {
    if (M <= 0 || n_heads <= 0) return;
    const dim3 grid(32, n_heads);
    for (int m0 = 0; m0 < M; m0 += 8) {
        const int cur = (M - m0 < 8) ? (M - m0) : 8;
        const uint16_t* op = d_o_lat_bf16 + size_t(m0) * size_t(n_heads) * 512u;
        uint16_t* vp       = d_o_v_bf16 + size_t(m0) * size_t(n_heads) * 256u;
        switch (cur) {
            case 1: k_dsa_o_project_uv_ws<1><<<grid, dim3(256), 0, stream>>>(op, d_kv_b_bf16, vp, n_heads); break;
            case 2: k_dsa_o_project_uv_ws<2><<<grid, dim3(256), 0, stream>>>(op, d_kv_b_bf16, vp, n_heads); break;
            case 3: k_dsa_o_project_uv_ws<3><<<grid, dim3(256), 0, stream>>>(op, d_kv_b_bf16, vp, n_heads); break;
            case 4: k_dsa_o_project_uv_ws<4><<<grid, dim3(256), 0, stream>>>(op, d_kv_b_bf16, vp, n_heads); break;
            case 5: k_dsa_o_project_uv_ws<5><<<grid, dim3(256), 0, stream>>>(op, d_kv_b_bf16, vp, n_heads); break;
            case 6: k_dsa_o_project_uv_ws<6><<<grid, dim3(256), 0, stream>>>(op, d_kv_b_bf16, vp, n_heads); break;
            case 7: k_dsa_o_project_uv_ws<7><<<grid, dim3(256), 0, stream>>>(op, d_kv_b_bf16, vp, n_heads); break;
            default: k_dsa_o_project_uv_ws<8><<<grid, dim3(256), 0, stream>>>(op, d_kv_b_bf16, vp, n_heads); break;
        }
    }
}

void launch_dsa_vha_lrga(
    const uint16_t* d_o_in, const float* d_vha_m, const uint16_t* d_gate_bf16,
    uint16_t* d_out_bf16, int M, int total_heads, int head_begin, int head_count,
    ErnieCudaStream stream) {
    if (M <= 0 || head_count <= 0) return;
    k_dsa_vha_lrga<<<dim3(head_count, M), dim3(256), 0, stream>>>(
        d_o_in, d_vha_m, d_gate_bf16, d_out_bf16, total_heads, head_begin, head_count);
}

void launch_dsa_indexer_prep_neox_wht128_cp2(
    uint16_t* d_iq_bf16, const uint16_t* d_ik_raw_bf16,
    const uint16_t* d_knorm_w, const uint16_t* d_knorm_b,
    const int32_t* d_pos_ids, const Rope2DTableGpu& rope,
    uint16_t* d_local_ik_cache_bf16, int M, int cp_rank, int cp_world, int max_local_kv,
    ErnieCudaStream stream, int32_t kv_slot_base) {
    if (M <= 0) return;
    k_dsa_indexer_prep_neox_wht128_cp2<<<dim3(65, M), dim3(128), 0, stream>>>(
        d_iq_bf16, d_ik_raw_bf16, d_knorm_w, d_knorm_b, d_pos_ids,
        rope.d_cos_hi, rope.d_sin_hi, rope.d_cos_lo, rope.d_sin_lo,
        d_local_ik_cache_bf16, cp_rank, cp_world, max_local_kv, kv_slot_base);
}

void launch_flashindexer_select_heads(
    const float* d_gate_logits_f32, const float* d_bias_f32,
    const uint16_t* d_iq_bf16, const uint16_t* d_iw_bf16,
    uint16_t* d_q_sel_bf16, float* d_w_sel_f32, int M, ErnieCudaStream stream) {
    if (M <= 0) return;
    k_flashindexer_select_heads<<<dim3(M), dim3(64), 0, stream>>>(
        d_gate_logits_f32, d_bias_f32, d_iq_bf16, d_iw_bf16, d_q_sel_bf16, d_w_sel_f32);
}

void launch_dsa_indexer_score_topk8_cp2(
    const uint16_t* d_q_sel_bf16, const float* d_w_sel_f32,
    const uint16_t* d_local_ik_cache_bf16, float* d_local_scores_f32,
    int M, int n_local_hist, int stride_scores,
    int32_t pos0, int cp_rank, int cp_world, uint64_t tree_mask_8x8,
    ErnieCudaStream stream) {
    if (M <= 0 || n_local_hist <= 0) return;
    k_dsa_indexer_score_topk8_cp2<<<dim3((n_local_hist + 3) / 4, M), dim3(128), 0, stream>>>(
        d_q_sel_bf16, d_w_sel_f32, d_local_ik_cache_bf16, d_local_scores_f32,
        n_local_hist, stride_scores, pos0, M, cp_rank, cp_world, tree_mask_8x8);
}

void launch_dsa_select_topk2048_cp2_local(
    const float* d_local_scores_f32,
    float* d_top_scores_f32, int32_t* d_top_gtok_i32, int32_t* d_top_cnt_i32,
    int M, int32_t pos0, int n_local_hist, int stride_scores,
    int cp_rank, int cp_world, uint64_t tree_mask_8x8, uint32_t tree_pos_pack,
    ErnieCudaStream stream) {
    if (M <= 0) return;
    k_dsa_select_topk2048_cp2_local<<<dim3(M), dim3(256), 0, stream>>>(
        d_local_scores_f32, d_top_scores_f32, d_top_gtok_i32, d_top_cnt_i32,
        pos0, n_local_hist, stride_scores, cp_rank, cp_world, tree_mask_8x8, tree_pos_pack);
}

void launch_dsa_merge_cp2_topk2048(
    const float* d_gathered_scores_f32, const int32_t* d_gathered_gtok_i32, const int32_t* d_gathered_cnt_i32,
    int32_t* d_sel_indices_i32, int32_t* d_sel_counts_i32,
    int M, int cp_world, int32_t pos0, int stride_sel,
    uint64_t tree_mask_8x8, uint32_t tree_pos_pack,
    ErnieCudaStream stream) {
    if (M <= 0) return;
    k_dsa_merge_cp2_topk2048<<<dim3(M), dim3(256), 0, stream>>>(
        d_gathered_scores_f32, d_gathered_gtok_i32, d_gathered_cnt_i32,
        d_sel_indices_i32, d_sel_counts_i32,
        M, cp_world, pos0, stride_sel, tree_mask_8x8, tree_pos_pack);
}

void launch_split_sigmoid_top10_route(
    const float* d_logits_2E, const float* d_corr_bias, const float* d_scale_param,
    int32_t* d_topk_ids, float* d_topk_weights, int M, int max_expert, ErnieCudaStream stream) {
    if (M <= 0) return;
    k_split_sigmoid_top10_route<<<dim3(M), dim3(256), 0, stream>>>(
        d_logits_2E, d_corr_bias, d_scale_param, d_topk_ids, d_topk_weights, max_expert);
}

void launch_ep_prepare_pairs(
    const int32_t* d_topk_ids, const float* d_topk_weights,
    const uint16_t* d_slot_to_raw_or_null,
    int32_t* d_pair_tok, int32_t* d_pair_slot, int32_t* d_pair_local_exp, float* d_pair_weight,
    int M, int topk, int exp_begin, int exp_end, ErnieCudaStream stream) {
    const int total = M * topk;
    if (total <= 0) return;
    k_ep_prepare_pairs<<<dim3((total + 255) / 256), dim3(256), 0, stream>>>(
        d_topk_ids, d_topk_weights, d_slot_to_raw_or_null,
        d_pair_tok, d_pair_slot, d_pair_local_exp, d_pair_weight,
        total, topk, exp_begin, exp_end);
}

void launch_mhc_mean4_bf16(
    const uint16_t* d_res_4xH, uint16_t* d_out_H, int M, int H, ErnieCudaStream stream) {
    if (M <= 0 || H <= 0) return;
    k_mhc_mean4_bf16<<<dim3((H + 255) / 256, M), dim3(256), 0, stream>>>(d_res_4xH, d_out_H, H);
}

void launch_dspark_swa_ring_write(
    const uint16_t* d_kv_norm_bf16, const int32_t* d_pos_ids, const Rope2DTableGpu& rope,
    uint16_t* d_swa_ring_256, int M, ErnieCudaStream stream) {
    if (M <= 0) return;
    k_dspark_swa_ring_write<<<dim3(M), dim3(256), 0, stream>>>(
        d_kv_norm_bf16, d_pos_ids, rope.d_cos_hi, rope.d_sin_hi, rope.d_cos_lo, rope.d_sin_lo,
        d_swa_ring_256);
}

void launch_dspark_broadcast_noise_and_pos(
    const uint16_t* d_noise_emb, uint16_t* d_x_in, int32_t* d_pos_ids,
    int32_t pos0, int B, int H, ErnieCudaStream stream) {
    if (B <= 0 || H <= 0) return;
    const int gx = ((H >> 3) + 255) / 256;
    const int gy = (B > 1) ? (B - 1) : 1;
    k_dspark_broadcast_noise_and_pos<<<dim3(gx, gy), dim3(256), 0, stream>>>(
        d_noise_emb, d_x_in, d_pos_ids, pos0, B, H);
}

void launch_dspark_swa_noncausal_block_attn(
    const uint16_t* d_q_bf16, const uint16_t* d_swa_ring_256, const float* d_attn_sink,
    uint16_t* d_out_bf16, int n_heads, int32_t query_pos0, int K, int sliding_window,
    ErnieCudaStream stream) {
    if (K <= 0 || n_heads <= 0) return;
    k_dspark_swa_noncausal_block_attn<<<dim3(n_heads, K), dim3(32), 0, stream>>>(
        d_q_bf16, d_swa_ring_256, d_attn_sink, d_out_bf16,
        n_heads, query_pos0, K, sliding_window);
}

void launch_dspark_add_bias_multimax_f32(
    const float* d_base_logits, const float* d_bias,
    const float* d_ranges4, const float* d_ts4,
    float* d_out_logits, int V, ErnieCudaStream stream) {
    if (V <= 0) return;
    k_dspark_add_bias_multimax_f32<<<dim3((V + 255) / 256), dim3(256), 0, stream>>>(
        d_base_logits, d_bias, d_ranges4, d_ts4, d_out_logits, V);
}

void launch_dspark_markov_bias_multimax_bf16(
    const uint16_t* d_me_bf16, const uint16_t* d_w2_VxR_bf16,
    const float* d_base_logits, const float* d_ranges4, const float* d_ts4,
    float* d_out_logits, int V, int R, ErnieCudaStream stream) {
    if (V <= 0 || R <= 0) return;
    k_dspark_markov_bias_multimax_bf16<<<dim3((V + 7) / 8), dim3(256), 0, stream>>>(
        d_me_bf16, d_w2_VxR_bf16, d_base_logits, d_ranges4, d_ts4, d_out_logits, V, R);
}

void launch_dspark_markov_embed_and_conf(
    const uint16_t* d_markov_w1_T_shard, int32_t prev_token_id,
    int vocab_begin, int vocab_local, int R,
    const uint16_t* d_head_hidden_bf16, const float* d_conf_proj_w, int H,
    uint16_t* d_me_out_bf16, float* d_conf_out_f32, ErnieCudaStream stream) {
    if (R > 0 && d_markov_w1_T_shard != nullptr && d_me_out_bf16 != nullptr) {
        k_dspark_markov_embed_lookup<<<dim3((R + 255) / 256), dim3(256), 0, stream>>>(
            d_markov_w1_T_shard, prev_token_id, vocab_begin, vocab_local, R, d_me_out_bf16);
    }
    if (d_conf_out_f32 != nullptr && d_conf_proj_w != nullptr && d_head_hidden_bf16 != nullptr && d_me_out_bf16 != nullptr) {
        k_dspark_conf_proj_f32<<<dim3(1), dim3(256), 0, stream>>>(
            d_head_hidden_bf16, d_me_out_bf16, d_conf_proj_w, H, R, d_conf_out_f32);
    }
}

}  // namespace ernie55
