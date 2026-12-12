// SPDX-License-Identifier: Apache-2.0
#pragma once
// Host-Callable C++17 Interfaces for Blackwell (sm_120 & sm_121a) mHC, HCA, MLA+CP2, FlashIndexer & Suite 64 RoPE
// Strictly INV-CS-02 Wave-17 HLUT4 ONLY (Cut W17.5 M<=8 mask_8x8, 0 device sinf/cosf).

#include "ernie55_config.hpp"
#include "wht128_hlut4_kernels.cuh"
#include <cstdint>

namespace ernie55 {

struct Rope2DTableGpu {
    float* d_cos_hi = nullptr; // [1024, 32]
    float* d_sin_hi = nullptr; // [1024, 32]
    float* d_cos_lo = nullptr; // [1024, 32]
    float* d_sin_lo = nullptr; // [1024, 32]
};

// CP2 64-token striped DSA KV mapping:
//   owner_rank(tok) = (tok >> 6) & 1
//   local_slot(tok) = ((tok >> 7) << 6) | (tok & 63)
inline constexpr int cp2_owner_rank(int32_t tok) noexcept {
    return (tok >> 6) & 1;
}
inline constexpr int32_t cp2_local_slot(int32_t tok) noexcept {
    return ((tok >> 7) << 6) | (tok & 63);
}

void launch_rmsnorm_bf16(
    const uint16_t* d_in_bf16, const uint16_t* d_w_bf16, uint16_t* d_out_bf16,
    int M, int D, float eps, ErnieCudaStream stream);

void launch_add_bf16_inplace(uint16_t* d_dst, const uint16_t* d_src, int total, ErnieCudaStream stream);
void launch_sigmoid_mul_bf16(uint16_t* d_x, const uint16_t* d_g, int total, ErnieCudaStream stream);
void launch_multimax_f32(float* d_logits, int M, int V, const float* d_ranges4, const float* d_ts4, ErnieCudaStream stream);
void launch_argmax_f32(const float* d_logits, int32_t* d_out_id, int M, int V, ErnieCudaStream stream);

// mHC (hc_mult = 4, sinkhorn = 20)
void launch_mhc_pre_broadcast_norm(
    const uint16_t* d_embed_bf16, const float* d_fn_24x16384,
    const float* d_hc_scale3, const float* d_hc_base24, const uint16_t* d_norm_w_bf16,
    uint16_t* d_res_out_bf16, float* d_post_mix, float* d_comb_mix, uint16_t* d_layer_in_bf16,
    int M, int H, float rms_eps, float hc_eps, ErnieCudaStream stream);

void launch_mhc_pre_norm(
    const uint16_t* d_res_bf16, const float* d_raw_mixes_Mx24,
    const float* d_hc_scale3, const float* d_hc_base24, const uint16_t* d_norm_w_bf16,
    float* d_post_mix, float* d_comb_mix, uint16_t* d_layer_in_bf16,
    int M, int H, float rms_eps, float hc_eps, ErnieCudaStream stream);

void launch_mhc_post_update(
    const uint16_t* d_sublayer_bf16, const uint16_t* d_res_in_bf16,
    const float* d_post_mix, const float* d_comb_mix, uint16_t* d_res_out_bf16,
    int M, int H, ErnieCudaStream stream);

void launch_mhc_head_contract(
    const uint16_t* d_res_bf16, const float* d_hc_head_fn,
    const float* d_hc_head_scale, const float* d_hc_head_base, const uint16_t* d_final_norm_w,
    uint16_t* d_out_bf16, int M, int H, float rms_eps, float hc_eps, ErnieCudaStream stream);

// HCA (37 backbone + 3 DSpark SWA) with Cut W17.5 M<=8 mask_8x8
void launch_hca_q_qknorm_rope(
    uint16_t* d_q_bf16, const int32_t* d_pos_ids, const Rope2DTableGpu& rope,
    int M, int n_heads, float eps, ErnieCudaStream stream);

void launch_hca_kv_rope_swa_insert(
    const uint16_t* d_kv_bf16, const int32_t* d_pos_ids, const Rope2DTableGpu& rope,
    uint16_t* d_swa_ring_bf16, int M, int32_t kv_slot_base, ErnieCudaStream stream);

void launch_hca_compressor_save_state(
    const float* d_wkv_f32, const float* d_wgate_f32, const float* d_ape_128x512,
    const int32_t* d_pos_ids, float* d_state_kv, float* d_state_score,
    int M, int32_t kv_slot_base, ErnieCudaStream stream);

void launch_hca_compressor_reduce_norm_rope(
    const float* d_state_kv, const float* d_state_score, const uint16_t* d_comp_norm_w,
    const Rope2DTableGpu& rope, int32_t compressed_pos, uint16_t* d_comp_kv_dst_bf16,
    float eps, ErnieCudaStream stream);

void launch_hca_attn_c128_swa_sink_batch(
    const uint16_t* d_q_bf16, const uint16_t* d_comp_kv_bf16, const uint16_t* d_swa_ring_bf16,
    const float* d_attn_sink, uint16_t* d_out_bf16,
    int n_heads, int32_t pos0, int M, int num_comp,
    uint64_t tree_mask_8x8, uint32_t tree_pos_pack, ErnieCudaStream stream);

void launch_hca_vha_invrope(
    const uint16_t* d_o_in, const float* d_vha_m, const int32_t* d_pos_ids,
    const Rope2DTableGpu& rope, uint16_t* d_o_out,
    int M, int total_heads, int head_begin, int head_count, ErnieCudaStream stream);

void launch_hca_grouped_wo_a_lrga(
    const uint16_t* d_o_bf16, const uint16_t* d_wo_a_bf16, const uint16_t* d_gate_bf16,
    uint16_t* d_z_out_bf16, int M, int n_groups, int o_lora_rank, ErnieCudaStream stream);

// General Tensor & Collective Layout Helpers
void launch_embed_lookup_bf16(
    const uint16_t* d_embed_shard_bf16, const int32_t* d_ids, uint16_t* d_out_bf16,
    int M, int H, int vocab_begin, int vocab_local, ErnieCudaStream stream);

void launch_f32_to_bf16(
    const float* d_in_f32, uint16_t* d_out_bf16, int total, ErnieCudaStream stream);

void launch_rmsnorm_f32_to_bf16(
    const float* d_in_f32, const uint16_t* d_w_bf16, uint16_t* d_out_bf16,
    int M, int D, float eps, ErnieCudaStream stream);

void launch_fill_iota_i32(
    int32_t* d_out, int count, int32_t start_val, ErnieCudaStream stream);

void launch_scatter_allgather_heads_bf16(
    const uint16_t* d_tp_buf_bf16, uint16_t* d_dst_bf16,
    int tp_size, int M, int h_loc, int head_dim, ErnieCudaStream stream);

void launch_bf16_x_f32_w_gemm(
    const uint16_t* d_x_bf16, const float* d_w_f32, float* d_y_f32,
    int M, int N, int K, ErnieCudaStream stream);

// MLA + CP2 Striped 64-Token KV + Online-Softmax LSE Combine
void launch_dsa_mla_kv_norm_rope_append_cp2(
    uint16_t* d_q_bf16, const uint16_t* d_kv_a_raw_576, const uint16_t* d_kv_a_norm_w,
    const int32_t* d_pos_ids, const Rope2DTableGpu& rope,
    uint16_t* d_local_mla_kv_bf16, int M, int n_heads,
    int cp_rank, int cp_world, int max_local_kv, float eps, ErnieCudaStream stream,
    int32_t kv_slot_base = -1);

void launch_dsa_q_absorb_uk(
    const uint16_t* d_q_bf16, const uint16_t* d_kv_b_bf16,
    uint16_t* d_q_abs_bf16, int M, int n_heads, ErnieCudaStream stream);

// Computes partial attention (O_r [M, n_heads, 512] F32, m_r [M, n_heads] F32, l_r [M, n_heads] F32)
// over this rank's local striped 64-token KV blocks (either dense causal/tree or selected indices).
void launch_dsa_mla_cp2_partial(
    const uint16_t* d_q_abs_bf16,         // [M, n_heads, 576]
    const uint16_t* d_local_mla_kv,       // [max_local_kv, 576]
    const int32_t* d_sel_indices_or_null, // [M, stride_sel] global token IDs (or null for dense causal)
    const int32_t* d_sel_counts_or_null,  // [M]
    float* d_partial_o_f32,               // [M, n_heads, 512]
    float* d_partial_m_f32,               // [M, n_heads]
    float* d_partial_l_f32,               // [M, n_heads]
    int n_heads, int32_t pos0, int M, int stride_sel,
    int cp_rank, int cp_world,
    uint64_t tree_mask_8x8, uint32_t tree_pos_pack,
    ErnieCudaStream stream);

// Combines Rank 0 & Rank 1 (O_r, m_r, l_r) after ncclAllGather + attn_sink -> O_out_bf16 [M, head_count, 512]
void launch_cp2_lse_combine(
    const float* d_o0_f32, const float* d_m0_f32, const float* d_l0_f32,
    const float* d_o1_f32, const float* d_m1_f32, const float* d_l1_f32,
    const float* d_attn_sink,
    uint16_t* d_o_out_bf16,
    int M, int total_heads, int head_begin, int head_count,
    ErnieCudaStream stream);

void launch_dsa_o_project_uv(
    const uint16_t* d_o_lat_bf16, const uint16_t* d_kv_b_bf16,
    uint16_t* d_o_v_bf16, int M, int n_heads, ErnieCudaStream stream);

void launch_dsa_vha_lrga(
    const uint16_t* d_o_in, const float* d_vha_m, const uint16_t* d_gate_bf16,
    uint16_t* d_out_bf16, int M, int total_heads, int head_begin, int head_count,
    ErnieCudaStream stream);

// FlashIndexer (Top-8 of 64 DSA Heads + Top-2048 Tokens)
void launch_dsa_indexer_prep_neox_wht128_cp2(
    uint16_t* d_iq_bf16, const uint16_t* d_ik_raw_bf16,
    const uint16_t* d_knorm_w, const uint16_t* d_knorm_b,
    const int32_t* d_pos_ids, const Rope2DTableGpu& rope,
    uint16_t* d_local_ik_cache_bf16, int M, int cp_rank, int cp_world, int max_local_kv,
    ErnieCudaStream stream, int32_t kv_slot_base = -1);

void launch_flashindexer_select_heads(
    const float* d_gate_logits_f32, const float* d_bias_f32,
    const uint16_t* d_iq_bf16, const uint16_t* d_iw_bf16,
    uint16_t* d_q_sel_bf16, float* d_w_sel_f32, int M, ErnieCudaStream stream);

void launch_dsa_indexer_score_topk8_cp2(
    const uint16_t* d_q_sel_bf16, const float* d_w_sel_f32,
    const uint16_t* d_local_ik_cache_bf16, float* d_local_scores_f32,
    int M, int n_local_hist, int stride_scores,
    int32_t pos0, int cp_rank, int cp_world, uint64_t tree_mask_8x8,
    ErnieCudaStream stream);

void launch_dsa_select_topk2048_cp2_local(
    const float* d_local_scores_f32,
    float* d_top_scores_f32, int32_t* d_top_gtok_i32, int32_t* d_top_cnt_i32,
    int M, int32_t pos0, int n_local_hist, int stride_scores,
    int cp_rank, int cp_world, uint64_t tree_mask_8x8, uint32_t tree_pos_pack,
    ErnieCudaStream stream);

void launch_dsa_merge_cp2_topk2048(
    const float* d_gathered_scores_f32, const int32_t* d_gathered_gtok_i32, const int32_t* d_gathered_cnt_i32,
    int32_t* d_sel_indices_i32, int32_t* d_sel_counts_i32,
    int M, int cp_world, int32_t pos0, int stride_sel,
    uint64_t tree_mask_8x8, uint32_t tree_pos_pack,
    ErnieCudaStream stream);

// MoE Split-Feature Sigmoid Top-10 Routing & EP2 Pair Preparation
void launch_split_sigmoid_top10_route(
    const float* d_logits_2E, const float* d_corr_bias, const float* d_scale_param,
    int32_t* d_topk_ids, float* d_topk_weights, int M, int max_expert, ErnieCudaStream stream);

void launch_ep_prepare_pairs(
    const int32_t* d_topk_ids, const float* d_topk_weights,
    const uint16_t* d_slot_to_raw_or_null,
    int32_t* d_pair_tok, int32_t* d_pair_slot, int32_t* d_pair_local_exp, float* d_pair_weight,
    int M, int topk, int exp_begin, int exp_end, ErnieCudaStream stream);

// 3-Layer DSpark Speculative Drafting & mHC Mean-4 Contract
void launch_mhc_mean4_bf16(
    const uint16_t* d_res_4xH, uint16_t* d_out_H, int M, int H, ErnieCudaStream stream);

void launch_dspark_swa_ring_write(
    const uint16_t* d_kv_norm_bf16, const int32_t* d_pos_ids, const Rope2DTableGpu& rope,
    uint16_t* d_swa_ring_256, int M, ErnieCudaStream stream);

void launch_dspark_broadcast_noise_and_pos(
    const uint16_t* d_noise_emb, uint16_t* d_x_in, int32_t* d_pos_ids,
    int32_t pos0, int B, int H, ErnieCudaStream stream);

void launch_dspark_swa_noncausal_block_attn(
    const uint16_t* d_q_bf16, const uint16_t* d_swa_ring_256, const float* d_attn_sink,
    uint16_t* d_out_bf16, int n_heads, int32_t query_pos0, int K, int sliding_window,
    ErnieCudaStream stream);

void launch_dspark_add_bias_multimax_f32(
    const float* d_base_logits, const float* d_bias,
    const float* d_ranges4, const float* d_ts4,
    float* d_out_logits, int V, ErnieCudaStream stream);

void launch_dspark_markov_bias_multimax_bf16(
    const uint16_t* d_me_bf16, const uint16_t* d_w2_VxR_bf16,
    const float* d_base_logits, const float* d_ranges4, const float* d_ts4,
    float* d_out_logits, int V, int R, ErnieCudaStream stream);

void launch_dspark_markov_embed_and_conf(
    const uint16_t* d_markov_w1_T_shard, int32_t prev_token_id,
    int vocab_begin, int vocab_local, int R,
    const uint16_t* d_head_hidden_bf16, const float* d_conf_proj_w, int H,
    uint16_t* d_me_out_bf16, float* d_conf_out_f32, ErnieCudaStream stream);

}  // namespace ernie55
