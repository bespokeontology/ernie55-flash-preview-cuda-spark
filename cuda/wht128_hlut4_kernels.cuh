// SPDX-License-Identifier: Apache-2.0
#pragma once
// Host-Callable C++17 Interfaces for Blackwell (sm_120 & sm_121a) WHT128-HLUT4 Kernels
// Strictly INV-CS-02 Wave-17 HLUT4 (4.125 bpw) ONLY.

#include "ernie55_config.hpp"
#include <cstdint>

#if (defined(ERNIE55_ENABLE_CUDA) && ERNIE55_ENABLE_CUDA) || defined(__CUDACC__)
#include <cuda_runtime.h>
using ErnieCudaStream = cudaStream_t;
#else
using ErnieCudaStream = void*;
#endif

namespace ernie55 {

// Apply in-register 32-lane warp WHT128 (+ optional sign vector) to BF16 rows [M, K]
void launch_wht128_bf16(
    const uint16_t* d_in_bf16,
    uint16_t* d_out_bf16,
    const uint64_t* d_signs_2u64_or_null,
    int M, int K,
    ErnieCudaStream stream);

// Elementwise SiTU-GLU(beta, linear_beta) on BF16 tensors [total]
void launch_situ_glu_bf16(
    const uint16_t* d_gate_bf16,
    const uint16_t* d_up_bf16,
    uint16_t* d_out_bf16,
    int total,
    float beta,
    float linear_beta,
    ErnieCudaStream stream);

// Pure-CUDA stream-ordered CSR bucket builder for grouped MoE MMA prefill
void launch_build_pair_csr(
    const int32_t* d_pair_local_exp,    // [n_pairs]
    int32_t* d_exp_pair_offsets,        // [num_local_experts + 1]
    int32_t* d_cursor_scratch,          // [num_local_experts]
    int32_t* d_sorted_pair_idx,         // [n_pairs]
    int n_pairs,
    int num_local_experts,
    ErnieCudaStream stream);

// Prefill MMA (mma.sync.aligned.m16n8k16) HLUT4 Gate+Up + SiTU-GLU + WHT128 for grouped CSR buckets (M >= 8)
void launch_hlut4_prefill_gu_situ_wht128_mma(
    const uint16_t* d_x_rot_bf16,       // [M, 2048]
    const Hlut4Tile32x32* const* d_exp_ptrs, // [num_local_experts]
    const int32_t* d_exp_pair_offsets,  // [num_local_experts + 1]
    const int32_t* d_sorted_pair_idx,   // [n_pairs]
    const int32_t* d_pair_tok,          // [n_pairs]
    const uint64_t* d_signs_inter,      // [32]
    uint16_t* d_inter_rot_bf16,         // [n_pairs, 2048]
    int num_local_experts, int M,
    ErnieCudaStream stream);

// Wave-17 HLUT4 grouped Gate+Up + SiTU-GLU(4.0, 25.0) + WHT128(signs_inter)
// Dispatches warp GEMV for M<8 decode (row0 bit-exact vs M=1) and mma.sync.aligned.m16n8k16 for M>=8.
void launch_hlut4_grouped_gu_situ_wht128(
    const uint16_t* d_x_rot_bf16,       // [M, 2048]
    const Hlut4Tile32x32* const* d_exp_ptrs, // [num_local_experts] device pointers to 3*4096 tiles
    const int32_t* d_pair_tok,          // [n_pairs]
    const int32_t* d_pair_slot,         // [n_pairs] (0..9)
    const int32_t* d_pair_local_exp,    // [n_pairs]
    const uint64_t* d_signs_inter,      // [32] (16 blocks x 2 u64)
    uint16_t* d_inter_rot_bf16,         // [n_pairs, 2048]
    int M, int n_pairs,
    ErnieCudaStream stream);

// Wave-17 HLUT4 Down projection writing canonical [M, 10, 2048] FP32 slot buffer (0 atomicAdd -> row0 bit-exact!)
// Zeroes d_slot_out_f32 prior to accumulation; dispatches warp GEMV for M<8 and mma.sync for M>=8.
void launch_hlut4_grouped_down_slot(
    const uint16_t* d_inter_rot_bf16,   // [n_pairs, 2048]
    const Hlut4Tile32x32* const* d_exp_ptrs,
    const int32_t* d_pair_tok,          // [n_pairs]
    const int32_t* d_pair_slot,         // [n_pairs]
    const int32_t* d_pair_local_exp,    // [n_pairs]
    const float* d_pair_weight,         // [n_pairs]
    float* d_slot_out_f32,              // [M, 10, 2048]
    int M, int n_pairs,
    ErnieCudaStream stream);

// Deterministic canonical slot reduction: sums slots 0..9 in fixed order -> [M, 2048] FP32
void launch_reduce_moe_slots_f32(
    const float* d_slot_f32,            // [M, 10, 2048]
    float* d_out_f32,                   // [M, 2048]
    int M,
    ErnieCudaStream stream);

// Prefill MMA (mma.sync.aligned.m16n8k16) HLUT4 Down projection for grouped CSR buckets (M >= 8)
void launch_hlut4_prefill_down_mma(
    const uint16_t* d_inter_rot_bf16,   // [n_pairs, 2048]
    const Hlut4Tile32x32* const* d_exp_ptrs,
    const int32_t* d_exp_pair_offsets,  // [num_local_experts + 1]
    const int32_t* d_sorted_pair_idx,   // [n_pairs]
    const int32_t* d_pair_tok,          // [n_pairs]
    const int32_t* d_pair_slot,         // [n_pairs]
    const float* d_pair_weight,         // [n_pairs]
    float* d_slot_out_f32,              // [M, 10, 2048]
    int num_local_experts, int M,
    ErnieCudaStream stream);

// Spine BF16 GEMV (M<8) / mma.sync.aligned.m16n8k16 (M>=8) linear projection: Y[M,N] = X[M,K] * W[N,K]^T
void launch_bf16_gemv_or_mma(
    const uint16_t* d_x_bf16,           // [M, K]
    const uint16_t* d_w_bf16,           // [N, K]
    uint16_t* d_y_bf16,                 // [M, N] (may be null if d_y_f32 != null)
    float* d_y_f32,                     // [M, N] (optional FP32 output)
    int M, int N, int K,
    ErnieCudaStream stream);

}  // namespace ernie55
