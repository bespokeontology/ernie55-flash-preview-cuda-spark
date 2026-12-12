// SPDX-License-Identifier: Apache-2.0
// Pure-C++17 / Blackwell CUDA (sm_120 & sm_121a) TP2+EP2+CP2 Runtime for ERNIE-5.5-Flash-Preview
// Strictly INV-CS-02 Wave-17 WHT128-HLUT4 (4.125 bpw) + Cut W17.5 M<=8 + Suite 64 1M RoPE.

#include "ernie55_cuda_runtime.hpp"
#include "mla_dsa_kernels.cuh"
#include "wht128_hlut4_kernels.cuh"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <thread>

#if defined(ERNIE55_ENABLE_CUDA) && ERNIE55_ENABLE_CUDA
#include <cuda_runtime.h>
#include <nccl.h>
#endif

namespace fs = std::filesystem;

namespace ernie55 {

CudaRankMemoryLedger estimate_wave17_rank_ledger(int tp_size, int max_kv, bool uma_direct) noexcept {
    CudaRankMemoryLedger l;
    l.tp_size = (tp_size <= 1) ? 1 : 2;
    l.uma_direct = uma_direct;

    // 1. Wave-17 packed_spine total = 19,769,226,752 B (18.4115 GiB) -> TP2 shards attention, dense L00, embed/lm_head
    const uint64_t spine_total = 19'769'226'752ULL;
    l.spine_bytes = (l.tp_size == 2) ? (spine_total / 2ULL + 16ULL * 1024ULL * 1024ULL) : spine_total;

    // 2. Wave-17 45 MoE layers x 512 experts x 6,488,064 B = 149,485,178,880 B (139.2189 GiB) -> EP2 = 256/layer/rank
    const uint64_t exp_per_rank = (l.tp_size == 2) ? 256ULL : 512ULL;
    l.moe_hlut4_bytes = uint64_t(kNumMoeTotalWithDspark) * exp_per_rank * kHlut4ExpertBytes;

    // 3. 1M lossless BF16 KV:
    //    - 6 DSA layers: max_kv * (576 + 128) * 2 B across CP2 (half tokens/rank)
    //    - 37 HCA layers: (max_kv / 128) * 512 * 2 B + 256 * 512 * 2 B ring
    //    - 3 DSpark SWA layers: 256 * 512 * 2 B
    const uint64_t dsa_kv_total = 6ULL * uint64_t(max_kv) * (576ULL + 128ULL) * 2ULL;
    const uint64_t hca_comp_bytes = 37ULL * (uint64_t(max_kv / 128) * 512ULL * 2ULL + 256ULL * 512ULL * 2ULL);
    const uint64_t dspark_kv = 3ULL * 256ULL * 512ULL * 2ULL;
    l.kv_bf16_bytes = (l.tp_size == 2) ? (dsa_kv_total / 2ULL + hca_comp_bytes + dspark_kv)
                                       : (dsa_kv_total + hca_comp_bytes + dspark_kv);

    // 4. Suite 64 FP32 RoPE tables (~512 KiB) + NCCL rings & activation scratch
    l.rope_scratch_bytes = 2'040'109'465ULL;
    l.total_bytes = l.spine_bytes + l.moe_hlut4_bytes + l.kv_bf16_bytes + l.rope_scratch_bytes;
    return l;
}

namespace {

inline constexpr int kMaxMChunk    = 64;
inline constexpr int kMaxAttnSlice = 16;
inline constexpr int kDsaSelStride = 2192; // Top-2048 + SWA-128 + Tree<=8

inline int cp2_local_count(int cp_rank, int cp_world, int32_t seq_limit) noexcept {
    if (seq_limit <= 0) return 0;
    if (cp_world <= 1) return int(seq_limit);
    const int32_t q = seq_limit >> 7;
    const int32_t rem = seq_limit & 127;
    const int32_t extra = (cp_rank == 0) ? std::min<int32_t>(rem, 64) : std::max<int32_t>(0, rem - 64);
    return int(q * 64 + extra);
}

enum class CtrlOp : uint32_t {
    kForward      = 1,
    kResetKv      = 2,
    kDsparkDraft  = 3,
    kDsparkCommit = 4,
    kCompactTree  = 5,
    kShutdown     = 99,
};

struct CtrlHeader {
    uint32_t op = 0;
    int32_t  i0 = 0;
    int32_t  i1 = 0;
    int32_t  i2 = 0;
    int32_t  i3 = 0;
    uint32_t flags = 0;
    uint64_t tree_mask_8x8 = 0;
    uint32_t tree_pos_pack = 0;
    float    f0 = 0.0f; // temperature / rep_pen
    float    f1 = 0.0f; // top_p
    float    f2 = 0.0f; // repetition_penalty
    int32_t  i4 = 0;    // top_k
    uint32_t pad = 0;
};

struct CtrlStepSync {
    int32_t next_tok = 0;
    int32_t stop_now = 0;
};

#if defined(ERNIE55_ENABLE_CUDA) && ERNIE55_ENABLE_CUDA
inline void cuda_chk(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
    }
}

inline void nccl_chk(ncclResult_t res, const char* what) {
    if (res != ncclSuccess) {
        throw std::runtime_error(std::string(what) + ": " + ncclGetErrorString(res));
    }
}

inline void launch_bf16_gemm_mma(
    const uint16_t* x, const uint16_t* w, float* y_f32, uint16_t* y_bf16,
    int M, int N, int K, ErnieCudaStream s) {
    launch_bf16_gemv_or_mma(x, w, y_bf16, y_f32, M, N, K, s);
}

bool send_exact(int fd, const void* buf, size_t n) noexcept {
    const uint8_t* p = static_cast<const uint8_t*>(buf);
    size_t sent = 0;
    while (sent < n) {
        const ssize_t r = ::send(fd, p + sent, n - sent, MSG_NOSIGNAL);
        if (r <= 0) return false;
        sent += size_t(r);
    }
    return true;
}

bool recv_exact(int fd, void* buf, size_t n) noexcept {
    uint8_t* p = static_cast<uint8_t*>(buf);
    size_t got = 0;
    while (got < n) {
        const ssize_t r = ::recv(fd, p + got, n - got, 0);
        if (r <= 0) return false;
        got += size_t(r);
    }
    return true;
}

int bootstrap_ctrl_and_nccl(const std::string& addr, int port, int rank, ncclUniqueId& uid) {
    if (rank == 0) {
        nccl_chk(ncclGetUniqueId(&uid), "ncclGetUniqueId");
        int sfd = ::socket(AF_INET, SOCK_STREAM, 0);
        if (sfd < 0) throw std::runtime_error("nccl/ctrl bootstrap socket failed");
        int one = 1;
        ::setsockopt(sfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
        sockaddr_in sa{};
        sa.sin_family = AF_INET;
        sa.sin_port = htons(uint16_t(port));
        sa.sin_addr.s_addr = INADDR_ANY;
        if (::bind(sfd, reinterpret_cast<sockaddr*>(&sa), sizeof(sa)) != 0 || ::listen(sfd, 4) != 0) {
            ::close(sfd);
            throw std::runtime_error("nccl/ctrl bootstrap bind/listen failed");
        }
        int cfd = ::accept(sfd, nullptr, nullptr);
        ::close(sfd);
        if (cfd < 0) throw std::runtime_error("nccl/ctrl bootstrap accept failed");
        ::setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
        if (!send_exact(cfd, &uid, sizeof(uid))) {
            ::close(cfd);
            throw std::runtime_error("nccl/ctrl send uid failed");
        }
        return cfd;
    }

    for (int attempt = 0; attempt < 120; ++attempt) {
        int sfd = ::socket(AF_INET, SOCK_STREAM, 0);
        if (sfd < 0) continue;
        sockaddr_in sa{};
        sa.sin_family = AF_INET;
        sa.sin_port = htons(uint16_t(port));
        if (::inet_pton(AF_INET, addr.c_str(), &sa.sin_addr) == 1 &&
            ::connect(sfd, reinterpret_cast<sockaddr*>(&sa), sizeof(sa)) == 0) {
            int one = 1;
            ::setsockopt(sfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
            if (recv_exact(sfd, &uid, sizeof(uid))) {
                return sfd;
            }
        }
        ::close(sfd);
        std::this_thread::sleep_for(std::chrono::milliseconds(500));
    }
    throw std::runtime_error("nccl/ctrl bootstrap connect timeout to rank 0");
}
#endif

struct MhcDeviceWeights {
    float* d_fn_24x16384 = nullptr;
    float* d_scale3      = nullptr;
    float* d_base24      = nullptr;
};

struct MoeDeviceWeights {
    uint16_t* d_fc1_lat     = nullptr; // [2048, 4096] BF16
    uint16_t* d_fc2_lat     = nullptr; // [4096, 2048] BF16
    uint16_t* d_lat_norm    = nullptr; // [2048] BF16
    uint16_t* d_sh_w1       = nullptr; // [2048, 4096] BF16
    uint16_t* d_sh_w3       = nullptr; // [2048, 4096] BF16
    uint16_t* d_sh_w2       = nullptr; // [4096, 2048] BF16
    float*    d_router_w01  = nullptr; // [1024, 4096] F32
    float*    d_corr_bias   = nullptr; // [512] F32
    float*    d_scale_param = nullptr; // [512] F32
};

struct HcaAttnDeviceWeights {
    uint16_t* d_q_down    = nullptr; // [1024, 4096] BF16
    uint16_t* d_q_norm    = nullptr; // [1024] BF16
    uint16_t* d_q_up_tp   = nullptr; // [h_loc*512, 1024] BF16
    uint16_t* d_kv_proj   = nullptr; // [512, 4096] BF16
    uint16_t* d_kv_norm   = nullptr; // [512] BF16
    uint16_t* d_comp_wkv  = nullptr; // [512, 4096] BF16 (nullptr for DSpark SWA)
    uint16_t* d_comp_wgate= nullptr; // [512, 4096] BF16
    uint16_t* d_comp_norm = nullptr; // [512] BF16
    float*    d_comp_ape  = nullptr; // [128, 512] F32
    float*    d_vha_m     = nullptr; // [64, 64] F32
    float*    d_attn_sink = nullptr; // [64] F32
    uint16_t* d_wo_a_tp   = nullptr; // [g_loc, 1024, 4096] BF16
    uint16_t* d_gate_tp   = nullptr; // [g_loc*1024, 1024] BF16
    uint16_t* d_o_proj_tp = nullptr; // [4096, g_loc*1024] BF16
};

struct DsaAttnDeviceWeights {
    uint16_t* d_q_a           = nullptr; // [1024, 4096] BF16
    uint16_t* d_q_a_norm      = nullptr; // [1024] BF16
    uint16_t* d_q_b_tp        = nullptr; // [h_loc*256, 1024] BF16
    uint16_t* d_kv_a          = nullptr; // [576, 4096] BF16
    uint16_t* d_kv_a_norm     = nullptr; // [512] BF16
    uint16_t* d_kv_b_tp       = nullptr; // [h_loc*448, 512] BF16
    uint16_t* d_idx_wq_b      = nullptr; // [8192, 1024] BF16
    uint16_t* d_idx_wk        = nullptr; // [128, 4096] BF16
    uint16_t* d_idx_kn_w      = nullptr; // [128] BF16
    uint16_t* d_idx_kn_b      = nullptr; // [128] BF16
    uint16_t* d_idx_w_proj    = nullptr; // [64, 4096] BF16
    uint16_t* d_fi_gate       = nullptr; // [64, 4096] BF16
    float*    d_fi_bias       = nullptr; // [64] F32
    float*    d_vha_m         = nullptr; // [64, 64] F32
    float*    d_attn_sink     = nullptr; // [64] F32
    uint16_t* d_gate_tp       = nullptr; // [h_loc*256, 1024] BF16
    uint16_t* d_o_proj_tp     = nullptr; // [4096, h_loc*256] BF16
};

struct BackboneLayerDevice {
    bool is_dsa = false;
    bool is_dense = false;
    int  hca_idx = -1;
    int  dsa_idx = -1;
    int  moe_idx = -1; // 0..41 for L01..42

    MhcDeviceWeights attn_mhc;
    MhcDeviceWeights mlp_mhc;
    uint16_t* d_in_norm   = nullptr;
    uint16_t* d_post_norm = nullptr;

    HcaAttnDeviceWeights hca;
    DsaAttnDeviceWeights dsa;

    // L00 Dense (TP2 sharded)
    uint16_t* d_dense_gate_tp = nullptr; // [inter_loc, 4096] BF16
    uint16_t* d_dense_up_tp   = nullptr; // [inter_loc, 4096] BF16
    uint16_t* d_dense_down_tp = nullptr; // [4096, inter_loc] BF16

    MoeDeviceWeights moe;

    // HCA compressor state (resident per HCA layer)
    float* d_hca_state_kv = nullptr; // [128, 512] F32
    float* d_hca_state_sc = nullptr; // [128, 512] F32
};

struct DSparkLayerDevice {
    MhcDeviceWeights attn_mhc;
    MhcDeviceWeights mlp_mhc;
    uint16_t* d_in_norm   = nullptr;
    uint16_t* d_post_norm = nullptr;
    HcaAttnDeviceWeights swa;
    MoeDeviceWeights moe;
    int moe_idx = -1; // 42, 43, 44
};

}  // namespace

struct Ernie55CudaRuntime::Impl {
    Ernie55CudaRuntimeOptions opt;
    Ernie55ModelConfig cfg;
    Ernie55Tokenizer tok;
    CudaRankMemoryLedger ledger;
    NgramSuffixIndex ngram_idx;
    DSparkHeadsCpu dspark_cpu;
    bool ready = false;
    bool has_dspark_weights = false;
    bool router_perm_present = false;
    int seq_len = 0;
    std::atomic<size_t> live_prefill_fresh{0};
    PrefillProgressCallback prefill_cb;
    DraftMethod draft_method = DraftMethod::kDSpark;

    // Geometry resolved at init
    int tp_size      = 1;
    int tp_rank      = 0;
    int cp_world     = 1;
    int cp_rank      = 0;
    int ep_world     = 1;
    int ep_rank      = 0;
    int vocab_local  = kVocabSize;
    int vocab_begin  = 0;
    int exp_per_rank = kNumRoutedExperts;
    int exp_begin    = 0;
    int exp_end      = kNumRoutedExperts;
    int max_local_kv = kMaxPositionEmbeddings;

    // Suite 64 FP64->FP32 RoPE tables (host + GPU)
    Rope2DTableHost h_rope_hca;
    Rope2DTableHost h_rope_dsa;
    Rope2DTableGpu  d_rope_hca;
    Rope2DTableGpu  d_rope_dsa;

    // Control socket for TP2+EP2+CP2 lockstep (Rank 0 <-> Rank 1)
    int ctrl_fd = -1;

    // Shared spine weights
    std::vector<void*> device_allocs;
    uint16_t* d_embed_tp         = nullptr;
    uint16_t* d_lm_head_tp       = nullptr;
    uint16_t* d_final_norm       = nullptr;
    float*    d_hc_head_fn       = nullptr;
    float*    d_hc_head_scale    = nullptr;
    float*    d_hc_head_base     = nullptr;
    float*    d_multimax_ranges  = nullptr;
    float*    d_multimax_ts      = nullptr;

    // DSpark spine weights
    uint16_t* d_dspark_main_proj   = nullptr;
    uint16_t* d_dspark_main_norm   = nullptr;
    uint16_t* d_dspark_norm        = nullptr;
    float*    d_dspark_hc_fn       = nullptr;
    float*    d_dspark_hc_scale    = nullptr;
    float*    d_dspark_hc_base     = nullptr;
    uint16_t* d_dspark_markov_w1_T_tp = nullptr;
    uint16_t* d_dspark_markov_w2_tp   = nullptr;
    float*    d_dspark_conf_proj_w = nullptr;
    uint16_t* d_dspark_noise_emb   = nullptr;

    std::vector<BackboneLayerDevice> backbone;
    std::vector<DSparkLayerDevice>   dspark_layers;

    // Expert HLUT4 slabs (45 layers x exp_per_rank experts)
    std::vector<Hlut4Tile32x32*>  d_layer_experts;
    std::vector<Hlut4Tile32x32**> d_layer_exp_ptrs;
    std::vector<uint64_t*>        d_layer_signs_in;
    std::vector<uint64_t*>        d_layer_signs_inter;

    // KV caches
    std::vector<uint16_t*> d_dsa_mla_kv;      // 6 DSA layers
    std::vector<uint16_t*> d_dsa_ik_cache;    // 6 DSA layers
    std::vector<uint16_t*> d_hca_comp_kv;     // 37 HCA layers
    std::vector<uint16_t*> d_hca_swa_ring;    // 37 HCA layers
    std::vector<uint16_t*> d_dspark_swa_ring; // 3 DSpark layers

    // Reusable activation & collective scratch
    int32_t*  d_tok_ids          = nullptr;
    int32_t*  d_pos_ids          = nullptr;
    uint16_t* d_res_a            = nullptr;
    uint16_t* d_res_b            = nullptr;
    float*    d_raw_mixes        = nullptr;
    float*    d_post_mix         = nullptr;
    float*    d_comb_mix         = nullptr;
    uint16_t* d_x_in             = nullptr;
    uint16_t* d_sub_out          = nullptr;
    uint16_t* d_x_tmp            = nullptr;
    float*    d_sub_f32          = nullptr;
    uint16_t* d_tp_scratch_bf16  = nullptr;

    // Attention scratch
    uint16_t* d_q_down           = nullptr;
    uint16_t* d_hca_q_tp         = nullptr;
    uint16_t* d_hca_kv_tmp       = nullptr;
    float*    d_comp_wkv_f32     = nullptr;
    float*    d_comp_wgate_f32   = nullptr;
    uint16_t* d_hca_o_tp         = nullptr;
    uint16_t* d_hca_o_full       = nullptr;
    uint16_t* d_hca_gate_tp      = nullptr;
    uint16_t* d_hca_z_tp         = nullptr;

    uint16_t* d_dsa_kv_a_raw     = nullptr;
    uint16_t* d_dsa_q_tp         = nullptr;
    uint16_t* d_dsa_gate_tp      = nullptr;
    uint16_t* d_dsa_q_abs_tp     = nullptr;
    uint16_t* d_dsa_q_abs_full   = nullptr;
    uint16_t* d_dsa_iq           = nullptr;
    uint16_t* d_dsa_ik_raw       = nullptr;
    uint16_t* d_dsa_iw           = nullptr;
    float*    d_dsa_igate_f32    = nullptr;
    uint16_t* d_dsa_q_sel        = nullptr;
    float*    d_dsa_w_sel        = nullptr;
    float*    d_dsa_local_scores = nullptr;
    float*    d_dsa_top_sc_loc   = nullptr;
    int32_t*  d_dsa_top_gk_loc   = nullptr;
    int32_t*  d_dsa_top_cnt_loc  = nullptr;
    float*    d_dsa_top_sc_all   = nullptr;
    int32_t*  d_dsa_top_gk_all   = nullptr;
    int32_t*  d_dsa_top_cnt_all  = nullptr;
    int32_t*  d_dsa_sel_idx      = nullptr;
    int32_t*  d_dsa_sel_cnt      = nullptr;
    float*    d_dsa_po_loc       = nullptr;
    float*    d_dsa_pm_loc       = nullptr;
    float*    d_dsa_pl_loc       = nullptr;
    float*    d_dsa_po_all       = nullptr;
    float*    d_dsa_pm_all       = nullptr;
    float*    d_dsa_pl_all       = nullptr;
    uint16_t* d_dsa_o_lat_tp     = nullptr;
    uint16_t* d_dsa_ov_tp        = nullptr;
    uint16_t* d_dsa_ov_full      = nullptr;
    uint16_t* d_dsa_out_tp       = nullptr;

    // Dense & MoE scratch
    uint16_t* d_dense_g          = nullptr;
    uint16_t* d_dense_u          = nullptr;
    float*    d_moe_router_f32   = nullptr;
    int32_t*  d_moe_topk_ids     = nullptr;
    float*    d_moe_topk_wt      = nullptr;
    int32_t*  d_pair_tok         = nullptr;
    int32_t*  d_pair_slot        = nullptr;
    int32_t*  d_pair_local_exp   = nullptr;
    float*    d_pair_wt          = nullptr;
    int32_t*  d_exp_offsets      = nullptr;
    int32_t*  d_exp_cursor       = nullptr;
    int32_t*  d_sorted_pair_idx  = nullptr;
    uint16_t* d_x_lat            = nullptr;
    uint16_t* d_x_rot            = nullptr;
    uint16_t* d_inter_rot        = nullptr;
    float*    d_slot_out_f32     = nullptr;
    float*    d_moe_lat_f32      = nullptr;
    uint16_t* d_sh_g             = nullptr;
    uint16_t* d_sh_u             = nullptr;
    uint16_t* d_sh_act           = nullptr;
    uint16_t* d_sh_out           = nullptr;

    // Head, Logits & DSpark scratch
    uint16_t* d_dspark_aux_cat         = nullptr;
    uint16_t* d_dspark_x_head          = nullptr;
    uint16_t* d_dspark_me_bf16         = nullptr;
    float*    d_dspark_conf_f32        = nullptr;
    float*    d_logits_tp_f32          = nullptr;
    float*    d_logits_gather_f32      = nullptr;
    float*    d_logits_full_f32        = nullptr;
    float*    d_dspark_base_logits_tp  = nullptr;
    float*    d_dspark_step_logits_tp  = nullptr;
    float*    d_dspark_step_logits     = nullptr;
    int32_t*  d_argmax_id              = nullptr;

#if defined(ERNIE55_ENABLE_CUDA) && ERNIE55_ENABLE_CUDA
    cudaStream_t stream = nullptr;
    ncclComm_t nccl_comm = nullptr;
    bool has_nccl = false;
#endif

    template <typename T>
    T* dev_malloc(size_t count) {
        if (count == 0) return nullptr;
#if defined(ERNIE55_ENABLE_CUDA) && ERNIE55_ENABLE_CUDA
        void* p = nullptr;
        cuda_chk(cudaMalloc(&p, count * sizeof(T)), "cudaMalloc");
        device_allocs.push_back(p);
        return static_cast<T*>(p);
#else
        (void)count;
        return nullptr;
#endif
    }

    template <typename T>
    T* upload_host_vec(const std::vector<T>& v) {
        if (v.empty()) return nullptr;
        T* d = dev_malloc<T>(v.size());
#if defined(ERNIE55_ENABLE_CUDA) && ERNIE55_ENABLE_CUDA
        cuda_chk(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice), "upload_host_vec");
#endif
        return d;
    }

    uint16_t* upload_st_bf16(const SafetensorsDirectReader& sr, const std::string& name,
                             DirectStagingSlab& slab, uint64_t sub_off = 0, uint64_t sub_bytes = UINT64_MAX) {
        if (!sr.contains(name)) return nullptr;
        const auto& meta = sr.at(name);
        const uint64_t avail = (sub_off < meta.byte_size()) ? (meta.byte_size() - sub_off) : 0ULL;
        const uint64_t nbytes = (sub_bytes == UINT64_MAX) ? avail : std::min(avail, sub_bytes);
        uint16_t* d = dev_malloc<uint16_t>(size_t(nbytes / sizeof(uint16_t)));
#if defined(ERNIE55_ENABLE_CUDA) && ERNIE55_ENABLE_CUDA
        sr.stream_tensor_to_device(name, slab, d, stream, sub_off, nbytes);
#else
        (void)slab;
#endif
        return d;
    }

    // Upload columns [col_off .. col_off + col_cnt) of row-major [rows, cols_total] BF16 tensor
    uint16_t* upload_st_bf16_col_shard(const SafetensorsDirectReader& sr, const std::string& name,
                                       DirectStagingSlab& slab, size_t rows, size_t cols_total,
                                       size_t col_off, size_t col_cnt) {
        if (!sr.contains(name)) return nullptr;
        if (col_off == 0 && col_cnt == cols_total) {
            return upload_st_bf16(sr, name, slab);
        }
        std::vector<uint8_t> raw = sr.read_tensor_host(name, slab);
        const uint16_t* src = reinterpret_cast<const uint16_t*>(raw.data());
        std::vector<uint16_t> packed(rows * col_cnt);
        for (size_t r = 0; r < rows; ++r) {
            std::memcpy(packed.data() + r * col_cnt,
                        src + r * cols_total + col_off,
                        col_cnt * sizeof(uint16_t));
        }
        return upload_host_vec(packed);
    }

    float* upload_st_f32(const SafetensorsDirectReader& sr, const std::string& name,
                         DirectStagingSlab& slab, uint64_t sub_off = 0, uint64_t sub_bytes = UINT64_MAX) {
        if (!sr.contains(name)) return nullptr;
        const auto& meta = sr.at(name);
        const uint64_t avail = (sub_off < meta.byte_size()) ? (meta.byte_size() - sub_off) : 0ULL;
        const uint64_t nbytes = (sub_bytes == UINT64_MAX) ? avail : std::min(avail, sub_bytes);
        if (meta.dtype == "F32") {
            float* d = dev_malloc<float>(size_t(nbytes / sizeof(float)));
#if defined(ERNIE55_ENABLE_CUDA) && ERNIE55_ENABLE_CUDA
            sr.stream_tensor_to_device(name, slab, d, stream, sub_off, nbytes);
#else
            (void)slab;
#endif
            return d;
        }
        std::vector<uint8_t> raw = sr.read_tensor_host(name, slab, sub_off, nbytes);
        const size_t n = raw.size() / sizeof(uint16_t);
        const uint16_t* bf = reinterpret_cast<const uint16_t*>(raw.data());
        std::vector<float> f32(n);
        for (size_t i = 0; i < n; ++i) f32[i] = bf16_to_f32(bf[i]);
        return upload_host_vec(f32);
    }

    void upload_rope_table(const Rope2DTableHost& h, Rope2DTableGpu& g) {
        const size_t n = 1024u * 32u;
        g.d_cos_hi = dev_malloc<float>(n);
        g.d_sin_hi = dev_malloc<float>(n);
        g.d_cos_lo = dev_malloc<float>(n);
        g.d_sin_lo = dev_malloc<float>(n);
#if defined(ERNIE55_ENABLE_CUDA) && ERNIE55_ENABLE_CUDA
        const size_t bytes = n * sizeof(float);
        cuda_chk(cudaMemcpy(g.d_cos_hi, h.cos_hi.data(), bytes, cudaMemcpyHostToDevice), "upload cos_hi");
        cuda_chk(cudaMemcpy(g.d_sin_hi, h.sin_hi.data(), bytes, cudaMemcpyHostToDevice), "upload sin_hi");
        cuda_chk(cudaMemcpy(g.d_cos_lo, h.cos_lo.data(), bytes, cudaMemcpyHostToDevice), "upload cos_lo");
        cuda_chk(cudaMemcpy(g.d_sin_lo, h.sin_lo.data(), bytes, cudaMemcpyHostToDevice), "upload sin_lo");
#else
        (void)h;
#endif
    }

    void load_mhc(const SafetensorsDirectReader& sr, const std::string& pfx,
                  DirectStagingSlab& slab, MhcDeviceWeights& dst) {
        dst.d_fn_24x16384 = upload_st_f32(sr, pfx + ".mapping_proj.weight", slab);
        dst.d_scale3      = upload_st_f32(sr, pfx + ".hc_scale3", slab);
        dst.d_base24      = upload_st_f32(sr, pfx + ".bias", slab);
    }

    void load_moe(const SafetensorsDirectReader& sr, const std::string& pfx,
                  DirectStagingSlab& slab, MoeDeviceWeights& dst) {
        dst.d_fc1_lat     = upload_st_bf16(sr, pfx + "moe.fc1_lat", slab);
        dst.d_fc2_lat     = upload_st_bf16(sr, pfx + "moe.fc2_lat", slab);
        dst.d_lat_norm    = upload_st_bf16(sr, pfx + "moe.lat_norm", slab);
        dst.d_sh_w1       = upload_st_bf16(sr, pfx + "moe.sh_w1", slab);
        dst.d_sh_w3       = upload_st_bf16(sr, pfx + "moe.sh_w3", slab);
        dst.d_sh_w2       = upload_st_bf16(sr, pfx + "moe.sh_w2", slab);
        dst.d_router_w01  = upload_st_f32(sr, pfx + "moe.router_w01", slab);
        dst.d_corr_bias   = upload_st_f32(sr, pfx + "moe.corr_bias", slab);
        dst.d_scale_param = upload_st_f32(sr, pfx + "moe.scale_param", slab);
    }

    void load_hca(const SafetensorsDirectReader& sr, const std::string& pfx,
                  DirectStagingSlab& slab, HcaAttnDeviceWeights& dst, bool with_compressor) {
        const int h_loc = kHcaNumHeads / tp_size;
        const int g_loc = kHcaOGroups / tp_size;
        const size_t q_up_rows_loc = size_t(h_loc) * size_t(kHcaHeadDim);
        const size_t q_up_off = uint64_t(tp_rank) * q_up_rows_loc * size_t(kHcaQLoraRank) * 2ULL;
        const size_t q_up_bytes = q_up_rows_loc * size_t(kHcaQLoraRank) * 2ULL;

        const size_t wo_a_off = uint64_t(tp_rank) * size_t(g_loc) * size_t(kHcaOLoraRank) * size_t(kHiddenSize) * 2ULL;
        const size_t wo_a_bytes = size_t(g_loc) * size_t(kHcaOLoraRank) * size_t(kHiddenSize) * 2ULL;

        const size_t gate_off = uint64_t(tp_rank) * size_t(g_loc) * size_t(kHcaOLoraRank) * size_t(kHcaQLoraRank) * 2ULL;
        const size_t gate_bytes = size_t(g_loc) * size_t(kHcaOLoraRank) * size_t(kHcaQLoraRank) * 2ULL;

        dst.d_q_down  = upload_st_bf16(sr, pfx + "attn.q_down", slab);
        dst.d_q_norm  = upload_st_bf16(sr, pfx + "attn.q_norm", slab);
        dst.d_q_up_tp = upload_st_bf16(sr, pfx + "attn.q_up", slab, q_up_off, q_up_bytes);
        dst.d_kv_proj = upload_st_bf16(sr, pfx + "attn.kv_proj", slab);
        dst.d_kv_norm = upload_st_bf16(sr, pfx + "attn.kv_norm", slab);
        if (with_compressor) {
            dst.d_comp_wkv   = upload_st_bf16(sr, pfx + "attn.comp_wkv", slab);
            dst.d_comp_wgate = upload_st_bf16(sr, pfx + "attn.comp_wgate", slab);
            dst.d_comp_norm  = upload_st_bf16(sr, pfx + "attn.comp_norm", slab);
            dst.d_comp_ape   = upload_st_f32(sr, pfx + "attn.comp_ape", slab);
        }
        dst.d_vha_m     = upload_st_f32(sr, pfx + "attn.vha_m", slab);
        dst.d_attn_sink = upload_st_f32(sr, pfx + "attn.attn_sink", slab);
        dst.d_wo_a_tp   = upload_st_bf16(sr, pfx + "attn.wo_a", slab, wo_a_off, wo_a_bytes);
        dst.d_gate_tp   = upload_st_bf16(sr, pfx + "attn.gate_proj", slab, gate_off, gate_bytes);
        dst.d_o_proj_tp = upload_st_bf16_col_shard(
            sr, pfx + "attn.o_proj", slab,
            kHiddenSize, size_t(kHcaOGroups) * size_t(kHcaOLoraRank),
            size_t(tp_rank) * size_t(g_loc) * size_t(kHcaOLoraRank),
            size_t(g_loc) * size_t(kHcaOLoraRank));
    }

    void load_dsa(const SafetensorsDirectReader& sr, DirectStagingSlab& slab, DsaAttnDeviceWeights& dst) {
        const int h_loc = kDsaNumHeads / tp_size;
        const size_t qb_off   = uint64_t(tp_rank) * size_t(h_loc) * size_t(kDsaQkHeadDim) * size_t(kDsaQLoraRank) * 2ULL;
        const size_t qb_bytes = size_t(h_loc) * size_t(kDsaQkHeadDim) * size_t(kDsaQLoraRank) * 2ULL;

        const size_t kvb_rows_loc = size_t(h_loc) * size_t(kDsaQkNopeHeadDim + kDsaVHeadDim); // h_loc * 448
        const size_t kvb_off   = uint64_t(tp_rank) * kvb_rows_loc * size_t(kDsaKvLoraRank) * 2ULL;
        const size_t kvb_bytes = kvb_rows_loc * size_t(kDsaKvLoraRank) * 2ULL;

        const size_t gate_off   = uint64_t(tp_rank) * size_t(h_loc) * size_t(kDsaVHeadDim) * size_t(kDsaQLoraRank) * 2ULL;
        const size_t gate_bytes = size_t(h_loc) * size_t(kDsaVHeadDim) * size_t(kDsaQLoraRank) * 2ULL;

        dst.d_q_a        = upload_st_bf16(sr, "attn.q_a", slab);
        dst.d_q_a_norm   = upload_st_bf16(sr, "attn.q_a_norm", slab);
        dst.d_q_b_tp     = upload_st_bf16(sr, "attn.q_b", slab, qb_off, qb_bytes);
        dst.d_kv_a       = upload_st_bf16(sr, "attn.kv_a", slab);
        dst.d_kv_a_norm  = upload_st_bf16(sr, "attn.kv_a_norm", slab);
        dst.d_kv_b_tp    = upload_st_bf16(sr, "attn.kv_b", slab, kvb_off, kvb_bytes);
        dst.d_idx_wq_b   = upload_st_bf16(sr, "attn.idx_wq_b", slab);
        dst.d_idx_wk     = upload_st_bf16(sr, "attn.idx_wk", slab);
        dst.d_idx_kn_w   = upload_st_bf16(sr, "attn.idx_kn_w", slab);
        dst.d_idx_kn_b   = upload_st_bf16(sr, "attn.idx_kn_b", slab);
        dst.d_idx_w_proj = upload_st_bf16(sr, "attn.idx_w_proj", slab);
        dst.d_fi_gate    = upload_st_bf16(sr, "attn.flashindexer_gate", slab);
        dst.d_fi_bias    = upload_st_f32(sr,  "attn.flashindexer_bias", slab);
        dst.d_vha_m      = upload_st_f32(sr,  "attn.vha_m", slab);
        dst.d_attn_sink  = upload_st_f32(sr,  "attn.attn_sink", slab);
        dst.d_gate_tp    = upload_st_bf16(sr, "attn.gate_proj", slab, gate_off, gate_bytes);
        dst.d_o_proj_tp  = upload_st_bf16_col_shard(
            sr, "attn.o_proj", slab,
            kHiddenSize, size_t(kDsaNumHeads) * size_t(kDsaVHeadDim),
            size_t(tp_rank) * size_t(h_loc) * size_t(kDsaVHeadDim),
            size_t(h_loc) * size_t(kDsaVHeadDim));
    }

    void free_all() noexcept {
#if defined(ERNIE55_ENABLE_CUDA) && ERNIE55_ENABLE_CUDA
        if (tp_size > 1 && tp_rank == 0 && ctrl_fd >= 0) {
            CtrlHeader h{};
            h.op = uint32_t(CtrlOp::kShutdown);
            (void)send_exact(ctrl_fd, &h, sizeof(h));
        }
#endif
        if (ctrl_fd >= 0) {
            ::close(ctrl_fd);
            ctrl_fd = -1;
        }
#if defined(ERNIE55_ENABLE_CUDA) && ERNIE55_ENABLE_CUDA
        for (void* p : device_allocs) {
            if (p) (void)cudaFree(p);
        }
        device_allocs.clear();
        if (has_nccl && nccl_comm) {
            (void)ncclCommDestroy(nccl_comm);
            nccl_comm = nullptr;
            has_nccl = false;
        }
        if (stream) {
            (void)cudaStreamDestroy(stream);
            stream = nullptr;
        }
#endif
    }

#if defined(ERNIE55_ENABLE_CUDA) && ERNIE55_ENABLE_CUDA
    void collective_allreduce_bf16(uint16_t* buf, size_t count) {
        if (tp_size <= 1 || !has_nccl || count == 0) return;
        nccl_chk(ncclAllReduce(buf, buf, count, ncclBfloat16, ncclSum, nccl_comm, stream), "ncclAllReduce bf16");
    }

    void collective_allreduce_f32(float* buf, size_t count) {
        if (tp_size <= 1 || !has_nccl || count == 0) return;
        nccl_chk(ncclAllReduce(buf, buf, count, ncclFloat, ncclSum, nccl_comm, stream), "ncclAllReduce f32");
    }

    void collective_allgather_bf16(const uint16_t* sendbuf, uint16_t* recvbuf, size_t send_count) {
        if (tp_size <= 1 || !has_nccl || send_count == 0) return;
        nccl_chk(ncclAllGather(sendbuf, recvbuf, send_count, ncclBfloat16, nccl_comm, stream), "ncclAllGather bf16");
    }

    void collective_allgather_f32(const float* sendbuf, float* recvbuf, size_t send_count) {
        if (tp_size <= 1 || !has_nccl || send_count == 0) return;
        nccl_chk(ncclAllGather(sendbuf, recvbuf, send_count, ncclFloat, nccl_comm, stream), "ncclAllGather f32");
    }

    void collective_allgather_i32(const int32_t* sendbuf, int32_t* recvbuf, size_t send_count) {
        if (tp_size <= 1 || !has_nccl || send_count == 0) return;
        nccl_chk(ncclAllGather(sendbuf, recvbuf, send_count, ncclInt32, nccl_comm, stream), "ncclAllGather i32");
    }

    void run_mhc_pre(uint16_t* d_res, const MhcDeviceWeights& mhc, uint16_t* d_norm_w, int M) {
        launch_bf16_x_f32_w_gemm(d_res, mhc.d_fn_24x16384, d_raw_mixes, M, 24, kHcDim, stream);
        launch_mhc_pre_norm(d_res, d_raw_mixes, mhc.d_scale3, mhc.d_base24, d_norm_w,
                            d_post_mix, d_comb_mix, d_x_in, M, kHiddenSize,
                            cfg.rms_norm_eps, cfg.hc_eps, stream);
    }

    void run_hca_layer(const HcaAttnDeviceWeights& w,
                       uint16_t* d_comp_kv, uint16_t* d_swa_ring,
                       float* d_state_kv, float* d_state_sc,
                       const Rope2DTableGpu& rope,
                       int32_t pos0, int M, bool with_comp, bool noncausal_dspark,
                       uint64_t tree_mask, uint32_t tree_pos_pack)
    {
        const int h_loc = kHcaNumHeads / tp_size;
        const int g_loc = kHcaOGroups / tp_size;
        const int32_t kv_slot_base = (tree_mask != 0ULL) ? pos0 : -1;

        launch_bf16_gemm_mma(d_x_in, w.d_q_down, nullptr, d_q_down, M, kHcaQLoraRank, kHiddenSize, stream);
        launch_rmsnorm_bf16(d_q_down, w.d_q_norm, d_q_down, M, kHcaQLoraRank, cfg.rms_norm_eps, stream);

        launch_bf16_gemm_mma(d_x_in, w.d_kv_proj, nullptr, d_hca_kv_tmp, M, kHcaKvLoraRank, kHiddenSize, stream);
        launch_rmsnorm_bf16(d_hca_kv_tmp, w.d_kv_norm, d_hca_kv_tmp, M, kHcaKvLoraRank, cfg.rms_norm_eps, stream);

        launch_bf16_gemm_mma(d_q_down, w.d_q_up_tp, nullptr, d_hca_q_tp, M, h_loc * kHcaHeadDim, kHcaQLoraRank, stream);
        launch_hca_q_qknorm_rope(d_hca_q_tp, d_pos_ids, rope, M, h_loc, cfg.rms_norm_eps, stream);

        if (noncausal_dspark) {
            launch_dspark_swa_ring_write(d_hca_kv_tmp, d_pos_ids, rope, d_swa_ring, M, stream);
            launch_dspark_swa_noncausal_block_attn(
                d_hca_q_tp, d_swa_ring, w.d_attn_sink + tp_rank * h_loc, d_hca_o_tp,
                h_loc, pos0, M, cfg.sliding_window, stream);
        } else {
            if (with_comp && w.d_comp_wkv != nullptr) {
                launch_bf16_gemm_mma(d_x_in, w.d_comp_wkv, d_comp_wkv_f32, nullptr, M, kHcaKvLoraRank, kHiddenSize, stream);
                launch_bf16_gemm_mma(d_x_in, w.d_comp_wgate, d_comp_wgate_f32, nullptr, M, kHcaKvLoraRank, kHiddenSize, stream);
            }

            if (tree_mask != 0ULL) {
                // Tree decode M <= 8 writes SWA slots [pos0 .. pos0 + M - 1] cleanly
                launch_hca_kv_rope_swa_insert(d_hca_kv_tmp, d_pos_ids, rope, d_swa_ring, M, kv_slot_base, stream);
                if (with_comp && w.d_comp_wkv != nullptr) {
                    launch_hca_compressor_save_state(d_comp_wkv_f32, d_comp_wgate_f32, w.d_comp_ape, d_pos_ids,
                                                     d_state_kv, d_state_sc, M, kv_slot_base, stream);
                }
                const int num_comp = pos0 / kHcaCompressRatio;
                launch_hca_attn_c128_swa_sink_batch(
                    d_hca_q_tp, d_comp_kv, d_swa_ring, w.d_attn_sink + tp_rank * h_loc, d_hca_o_tp,
                    h_loc, pos0, M, num_comp, tree_mask, tree_pos_pack, stream);
            } else {
                // Linear tokens: split at 128-token compressor boundaries so compressed blocks stay strictly up to date
                int off = 0;
                while (off < M) {
                    const int32_t cur_pos = pos0 + off;
                    const int until_comp = kHcaCompressRatio - (cur_pos & (kHcaCompressRatio - 1));
                    const int sub = std::min(M - off, until_comp);
                    launch_hca_kv_rope_swa_insert(
                        d_hca_kv_tmp + size_t(off) * kHcaHeadDim, d_pos_ids + off, rope,
                        d_swa_ring, sub, -1, stream);
                    if (with_comp && w.d_comp_wkv != nullptr) {
                        launch_hca_compressor_save_state(
                            d_comp_wkv_f32 + size_t(off) * kHcaHeadDim,
                            d_comp_wgate_f32 + size_t(off) * kHcaHeadDim,
                            w.d_comp_ape, d_pos_ids + off,
                            d_state_kv, d_state_sc, sub, -1, stream);
                    }
                    const int num_comp = cur_pos / kHcaCompressRatio;
                    launch_hca_attn_c128_swa_sink_batch(
                        d_hca_q_tp + size_t(off) * size_t(h_loc) * kHcaHeadDim,
                        d_comp_kv, d_swa_ring, w.d_attn_sink + tp_rank * h_loc,
                        d_hca_o_tp + size_t(off) * size_t(h_loc) * kHcaHeadDim,
                        h_loc, cur_pos, sub, num_comp, 0ULL, 0u, stream);
                    if (with_comp && w.d_comp_norm != nullptr && ((cur_pos + sub) & (kHcaCompressRatio - 1)) == 0) {
                        const int32_t comp_idx = (cur_pos + sub - 1) / kHcaCompressRatio;
                        const int32_t comp_pos = comp_idx * kHcaCompressRatio;
                        launch_hca_compressor_reduce_norm_rope(
                            d_state_kv, d_state_sc, w.d_comp_norm, rope, comp_pos,
                            d_comp_kv + size_t(comp_idx) * kHcaHeadDim, cfg.rms_norm_eps, stream);
                    }
                    off += sub;
                }
            }
        }

        uint16_t* o_full = d_hca_o_tp;
        if (tp_size > 1) {
            collective_allgather_bf16(d_hca_o_tp, d_tp_scratch_bf16, size_t(M) * size_t(h_loc) * kHcaHeadDim);
            launch_scatter_allgather_heads_bf16(d_tp_scratch_bf16, d_hca_o_full, tp_size, M, h_loc, kHcaHeadDim, stream);
            o_full = d_hca_o_full;
        }
        launch_hca_vha_invrope(o_full, w.d_vha_m, d_pos_ids, rope, d_hca_q_tp,
                               M, kHcaNumHeads, tp_rank * h_loc, h_loc, stream);
        launch_bf16_gemm_mma(d_q_down, w.d_gate_tp, nullptr, d_hca_gate_tp,
                             M, g_loc * kHcaOLoraRank, kHcaQLoraRank, stream);
        launch_hca_grouped_wo_a_lrga(d_hca_q_tp, w.d_wo_a_tp, d_hca_gate_tp, d_hca_z_tp,
                                     M, g_loc, kHcaOLoraRank, stream);
        launch_bf16_gemm_mma(d_hca_z_tp, w.d_o_proj_tp, d_sub_f32, nullptr,
                             M, kHiddenSize, g_loc * kHcaOLoraRank, stream);
        collective_allreduce_f32(d_sub_f32, size_t(M) * kHiddenSize);
        launch_f32_to_bf16(d_sub_f32, d_sub_out, M * kHiddenSize, stream);
    }

    void run_dsa_layer(const DsaAttnDeviceWeights& w,
                       uint16_t* d_local_mla_kv, uint16_t* d_local_ik_cache,
                       int32_t pos0, int M, uint64_t tree_mask, uint32_t tree_pos_pack)
    {
        const int h_loc = kDsaNumHeads / tp_size;
        const int32_t kv_slot_base = (tree_mask != 0ULL) ? pos0 : -1;

        launch_bf16_gemm_mma(d_x_in, w.d_q_a, nullptr, d_q_down, M, kDsaQLoraRank, kHiddenSize, stream);
        launch_rmsnorm_bf16(d_q_down, w.d_q_a_norm, d_q_down, M, kDsaQLoraRank, cfg.rms_norm_eps, stream);
        launch_bf16_gemm_mma(d_x_in, w.d_kv_a, nullptr, d_dsa_kv_a_raw, M, kDsaKvLoraRank + kDsaQkRopeHeadDim, kHiddenSize, stream);

        // Indexer prep
        launch_bf16_gemm_mma(d_q_down, w.d_idx_wq_b, nullptr, d_dsa_iq, M, kDsaIndexNumHeads * kDsaIndexHeadDim, kDsaQLoraRank, stream);
        launch_bf16_gemm_mma(d_x_in, w.d_idx_wk, nullptr, d_dsa_ik_raw, M, kDsaIndexHeadDim, kHiddenSize, stream);
        launch_bf16_gemm_mma(d_x_in, w.d_idx_w_proj, nullptr, d_dsa_iw, M, kDsaIndexNumHeads, kHiddenSize, stream);
        if (w.d_fi_gate != nullptr) {
            launch_bf16_gemm_mma(d_x_in, w.d_fi_gate, d_dsa_igate_f32, nullptr, M, kDsaIndexNumHeads, kHiddenSize, stream);
        }
        launch_dsa_indexer_prep_neox_wht128_cp2(
            d_dsa_iq, d_dsa_ik_raw, w.d_idx_kn_w, w.d_idx_kn_b, d_pos_ids, d_rope_dsa,
            d_local_ik_cache, M, cp_rank, cp_world, max_local_kv, stream, kv_slot_base);

        // MLA Q_b + KV append + absorb W_UK
        launch_bf16_gemm_mma(d_q_down, w.d_q_b_tp, nullptr, d_dsa_q_tp, M, h_loc * kDsaQkHeadDim, kDsaQLoraRank, stream);
        launch_bf16_gemm_mma(d_q_down, w.d_gate_tp, nullptr, d_dsa_gate_tp, M, h_loc * kDsaVHeadDim, kDsaQLoraRank, stream);
        launch_dsa_mla_kv_norm_rope_append_cp2(
            d_dsa_q_tp, d_dsa_kv_a_raw, w.d_kv_a_norm, d_pos_ids, d_rope_dsa,
            d_local_mla_kv, M, h_loc, cp_rank, cp_world, max_local_kv, cfg.rms_norm_eps, stream, kv_slot_base);
        launch_dsa_q_absorb_uk(d_dsa_q_tp, w.d_kv_b_tp, d_dsa_q_abs_tp, M, h_loc, stream);

        uint16_t* q_abs_full = d_dsa_q_abs_tp;
        if (tp_size > 1) {
            collective_allgather_bf16(d_dsa_q_abs_tp, d_tp_scratch_bf16, size_t(M) * size_t(h_loc) * 576u);
            launch_scatter_allgather_heads_bf16(d_tp_scratch_bf16, d_dsa_q_abs_full, tp_size, M, h_loc, 576, stream);
            q_abs_full = d_dsa_q_abs_full;
        }

        const bool use_indexer_any = opt.enable_flashindexer && cfg.enable_flashindexer &&
                                     w.d_fi_gate != nullptr && w.d_fi_bias != nullptr &&
                                     (pos0 + M - 1 >= kDsaSelStride);
        if (use_indexer_any) {
            launch_flashindexer_select_heads(d_dsa_igate_f32, w.d_fi_bias, d_dsa_iq, d_dsa_iw,
                                             d_dsa_q_sel, d_dsa_w_sel, M, stream);
        }

        const int n_local_hist = std::min(max_local_kv, cp2_local_count(cp_rank, cp_world, pos0 + M));

        for (int m0 = 0; m0 < M; m0 += kMaxAttnSlice) {
            const int mcur = std::min(kMaxAttnSlice, M - m0);
            const int32_t cur_pos0 = pos0 + m0;
            const bool need_sparse = use_indexer_any && (cur_pos0 + mcur - 1 >= kDsaSelStride);
            const int32_t* sel_idx = nullptr;
            const int32_t* sel_cnt = nullptr;
            if (need_sparse && n_local_hist > 0) {
                launch_dsa_indexer_score_topk8_cp2(
                    d_dsa_q_sel + size_t(m0) * 8u * 128u,
                    d_dsa_w_sel + size_t(m0) * 8u,
                    d_local_ik_cache, d_dsa_local_scores,
                    mcur, n_local_hist, n_local_hist,
                    cur_pos0, cp_rank, cp_world, (m0 == 0 && mcur == M) ? tree_mask : 0ULL, stream);
                launch_dsa_select_topk2048_cp2_local(
                    d_dsa_local_scores, d_dsa_top_sc_loc, d_dsa_top_gk_loc, d_dsa_top_cnt_loc,
                    mcur, cur_pos0, n_local_hist, n_local_hist,
                    cp_rank, cp_world, (m0 == 0 && mcur == M) ? tree_mask : 0ULL, tree_pos_pack, stream);
                if (cp_world > 1) {
                    collective_allgather_f32(d_dsa_top_sc_loc, d_dsa_top_sc_all, size_t(mcur) * 2048u);
                    collective_allgather_i32(d_dsa_top_gk_loc, d_dsa_top_gk_all, size_t(mcur) * 2048u);
                    collective_allgather_i32(d_dsa_top_cnt_loc, d_dsa_top_cnt_all, size_t(mcur));
                    launch_dsa_merge_cp2_topk2048(
                        d_dsa_top_sc_all, d_dsa_top_gk_all, d_dsa_top_cnt_all,
                        d_dsa_sel_idx, d_dsa_sel_cnt,
                        mcur, cp_world, cur_pos0, kDsaSelStride,
                        (m0 == 0 && mcur == M) ? tree_mask : 0ULL, tree_pos_pack, stream);
                } else {
                    launch_dsa_merge_cp2_topk2048(
                        d_dsa_top_sc_loc, d_dsa_top_gk_loc, d_dsa_top_cnt_loc,
                        d_dsa_sel_idx, d_dsa_sel_cnt,
                        mcur, 1, cur_pos0, kDsaSelStride,
                        (m0 == 0 && mcur == M) ? tree_mask : 0ULL, tree_pos_pack, stream);
                }
                sel_idx = d_dsa_sel_idx;
                sel_cnt = d_dsa_sel_cnt;
            }

            launch_dsa_mla_cp2_partial(
                q_abs_full + size_t(m0) * size_t(kDsaNumHeads) * 576u,
                d_local_mla_kv, sel_idx, sel_cnt,
                d_dsa_po_loc, d_dsa_pm_loc, d_dsa_pl_loc,
                kDsaNumHeads, cur_pos0, mcur, kDsaSelStride,
                cp_rank, cp_world, (m0 == 0 && mcur == M) ? tree_mask : 0ULL, tree_pos_pack, stream);

            if (cp_world > 1) {
                const size_t o_elems = size_t(mcur) * size_t(kDsaNumHeads) * 512u;
                const size_t h_elems = size_t(mcur) * size_t(kDsaNumHeads);
                collective_allgather_f32(d_dsa_po_loc, d_dsa_po_all, o_elems);
                collective_allgather_f32(d_dsa_pm_loc, d_dsa_pm_all, h_elems);
                collective_allgather_f32(d_dsa_pl_loc, d_dsa_pl_all, h_elems);
                launch_cp2_lse_combine(
                    d_dsa_po_all, d_dsa_pm_all, d_dsa_pl_all,
                    d_dsa_po_all + o_elems, d_dsa_pm_all + h_elems, d_dsa_pl_all + h_elems,
                    w.d_attn_sink,
                    d_dsa_o_lat_tp + size_t(m0) * size_t(h_loc) * 512u,
                    mcur, kDsaNumHeads, tp_rank * h_loc, h_loc, stream);
            } else {
                launch_cp2_lse_combine(
                    d_dsa_po_loc, d_dsa_pm_loc, d_dsa_pl_loc,
                    nullptr, nullptr, nullptr,
                    w.d_attn_sink,
                    d_dsa_o_lat_tp + size_t(m0) * size_t(h_loc) * 512u,
                    mcur, kDsaNumHeads, 0, h_loc, stream);
            }
        }

        launch_dsa_o_project_uv(d_dsa_o_lat_tp, w.d_kv_b_tp, d_dsa_ov_tp, M, h_loc, stream);
        uint16_t* ov_full = d_dsa_ov_tp;
        if (tp_size > 1) {
            collective_allgather_bf16(d_dsa_ov_tp, d_tp_scratch_bf16, size_t(M) * size_t(h_loc) * kDsaVHeadDim);
            launch_scatter_allgather_heads_bf16(d_tp_scratch_bf16, d_dsa_ov_full, tp_size, M, h_loc, kDsaVHeadDim, stream);
            ov_full = d_dsa_ov_full;
        }
        launch_dsa_vha_lrga(ov_full, w.d_vha_m, d_dsa_gate_tp, d_dsa_out_tp,
                            M, kDsaNumHeads, tp_rank * h_loc, h_loc, stream);
        launch_bf16_gemm_mma(d_dsa_out_tp, w.d_o_proj_tp, d_sub_f32, nullptr,
                             M, kHiddenSize, h_loc * kDsaVHeadDim, stream);
        collective_allreduce_f32(d_sub_f32, size_t(M) * kHiddenSize);
        launch_f32_to_bf16(d_sub_f32, d_sub_out, M * kHiddenSize, stream);
    }

    void run_moe_layer(int moe_idx, const MoeDeviceWeights& m, int M) {
        // Shared expert (replicated)
        launch_bf16_gemm_mma(d_x_in, m.d_sh_w1, nullptr, d_sh_g, M, kMoeInterSize, kHiddenSize, stream);
        launch_bf16_gemm_mma(d_x_in, m.d_sh_w3, nullptr, d_sh_u, M, kMoeInterSize, kHiddenSize, stream);
        launch_situ_glu_bf16(d_sh_g, d_sh_u, d_sh_act, M * kMoeInterSize, cfg.situ_beta, cfg.situ_linear_beta, stream);
        launch_bf16_gemm_mma(d_sh_act, m.d_sh_w2, nullptr, d_sh_out, M, kHiddenSize, kMoeInterSize, stream);

        // Routed experts (EP2 + WHT128-HLUT4)
        launch_bf16_x_f32_w_gemm(d_x_in, m.d_router_w01, d_moe_router_f32, M, 2 * kNumRoutedExperts, kHiddenSize, stream);
        launch_split_sigmoid_top10_route(d_moe_router_f32, m.d_corr_bias, m.d_scale_param,
                                         d_moe_topk_ids, d_moe_topk_wt, M, kNumRoutedExperts, stream);
        launch_ep_prepare_pairs(d_moe_topk_ids, d_moe_topk_wt, nullptr,
                                d_pair_tok, d_pair_slot, d_pair_local_exp, d_pair_wt,
                                M, kTopKExperts, exp_begin, exp_end, stream);

        launch_bf16_gemm_mma(d_x_in, m.d_fc1_lat, nullptr, d_x_lat, M, kLatentDim, kHiddenSize, stream);
        launch_wht128_bf16(d_x_lat, d_x_rot, d_layer_signs_in[size_t(moe_idx)], M, kLatentDim, stream);

        const int num_pairs = M * kTopKExperts;
        if (M >= 8) {
            launch_build_pair_csr(d_pair_local_exp, d_exp_offsets, d_exp_cursor, d_sorted_pair_idx,
                                  num_pairs, exp_per_rank, stream);
            launch_hlut4_prefill_gu_situ_wht128_mma(
                d_x_rot, d_layer_exp_ptrs[size_t(moe_idx)], d_exp_offsets, d_sorted_pair_idx,
                d_pair_tok, d_layer_signs_inter[size_t(moe_idx)], d_inter_rot,
                exp_per_rank, M, stream);
            launch_hlut4_prefill_down_mma(
                d_inter_rot, d_layer_exp_ptrs[size_t(moe_idx)], d_exp_offsets, d_sorted_pair_idx,
                d_pair_tok, d_pair_slot, d_pair_wt, d_slot_out_f32,
                exp_per_rank, M, stream);
        } else {
            launch_hlut4_grouped_gu_situ_wht128(
                d_x_rot, d_layer_exp_ptrs[size_t(moe_idx)],
                d_pair_tok, d_pair_slot, d_pair_local_exp,
                d_layer_signs_inter[size_t(moe_idx)], d_inter_rot,
                M, num_pairs, stream);
            launch_hlut4_grouped_down_slot(
                d_inter_rot, d_layer_exp_ptrs[size_t(moe_idx)],
                d_pair_tok, d_pair_slot, d_pair_local_exp, d_pair_wt,
                d_slot_out_f32, M, num_pairs, stream);
        }
        launch_reduce_moe_slots_f32(d_slot_out_f32, d_moe_lat_f32, M, stream);
        collective_allreduce_f32(d_moe_lat_f32, size_t(M) * kLatentDim);
        launch_rmsnorm_f32_to_bf16(d_moe_lat_f32, m.d_lat_norm, d_x_lat, M, kLatentDim, cfg.rms_norm_eps, stream);
        launch_bf16_gemm_mma(d_x_lat, m.d_fc2_lat, nullptr, d_sub_out, M, kHiddenSize, kLatentDim, stream);
        launch_add_bf16_inplace(d_sub_out, d_sh_out, M * kHiddenSize, stream);
    }

    void compute_lm_head_and_multimax(const uint16_t* d_hidden_bf16, int M, float* d_tp_out, float* d_full_out) {
        launch_bf16_gemm_mma(d_hidden_bf16, d_lm_head_tp, d_tp_out, nullptr, M, vocab_local, kHiddenSize, stream);
        if (tp_size > 1) {
            if (M == 1) {
                collective_allgather_f32(d_tp_out, d_full_out, size_t(vocab_local));
            } else {
                collective_allgather_f32(d_tp_out, d_logits_gather_f32, size_t(M) * size_t(vocab_local));
                launch_scatter_allgather_heads_bf16(
                    reinterpret_cast<const uint16_t*>(d_logits_gather_f32),
                    reinterpret_cast<uint16_t*>(d_full_out),
                    tp_size, M, 1, vocab_local * 2, stream);
            }
        } else if (d_tp_out != d_full_out) {
            cuda_chk(cudaMemcpyAsync(d_full_out, d_tp_out, size_t(M) * size_t(vocab_local) * sizeof(float),
                                     cudaMemcpyDeviceToDevice, stream), "copy tp1 logits");
        }
        launch_multimax_f32(d_full_out, M, cfg.vocab_size, d_multimax_ranges, d_multimax_ts, stream);
    }
#endif

    void forward_backbone_local(
        const int32_t* tok_ids, int M, int32_t pos0,
        std::vector<float>* out_logits_MxV,
        const TreeSpecPlan* tree_plan,
        bool only_last_logits,
        bool capture_dspark_aux)
    {
        if (M <= 0) return;
        const size_t V = size_t(cfg.vocab_size);
        if (out_logits_MxV) {
            const int rows = only_last_logits ? 1 : M;
            out_logits_MxV->assign(size_t(rows) * V, 0.0f);
        }
#if defined(ERNIE55_ENABLE_CUDA) && ERNIE55_ENABLE_CUDA
        const TreeSpecPlan* active_tree = (tree_plan && tree_plan->active() && M <= TreeSpecPlan::kMaxSlots) ? tree_plan : nullptr;
        const uint64_t tree_mask = active_tree ? active_tree->mask_8x8 : 0ULL;
        const uint32_t tree_pos_pk = active_tree ? active_tree->pack_pos_offsets(pos0, M) : 0u;

        for (int off = 0; off < M; off += kMaxMChunk) {
            const int cur = std::min(kMaxMChunk, M - off);
            const int32_t cur_pos0 = pos0 + off;
            const bool is_last_chunk = (off + cur == M);
            const uint64_t chunk_tmask = (active_tree && off == 0 && cur == M) ? tree_mask : 0ULL;
            const uint32_t chunk_tpk   = (chunk_tmask != 0ULL) ? tree_pos_pk : 0u;

            std::array<int32_t, kMaxMChunk> h_pos{};
            for (int i = 0; i < cur; ++i) {
                h_pos[size_t(i)] = (chunk_tmask != 0ULL) ? active_tree->pos[size_t(i)] : (cur_pos0 + i);
            }
            cuda_chk(cudaMemcpyAsync(d_tok_ids, tok_ids + off, size_t(cur) * sizeof(int32_t),
                                     cudaMemcpyHostToDevice, stream), "H2D tok_ids");
            cuda_chk(cudaMemcpyAsync(d_pos_ids, h_pos.data(), size_t(cur) * sizeof(int32_t),
                                     cudaMemcpyHostToDevice, stream), "H2D pos_ids");

            launch_embed_lookup_bf16(d_embed_tp, d_tok_ids, d_x_in, cur, kHiddenSize, vocab_begin, vocab_local, stream);
            collective_allreduce_bf16(d_x_in, size_t(cur) * kHiddenSize);

            const auto& L0 = backbone[0];
            launch_mhc_pre_broadcast_norm(
                d_x_in, L0.attn_mhc.d_fn_24x16384, L0.attn_mhc.d_scale3, L0.attn_mhc.d_base24,
                L0.d_in_norm, d_res_a, d_post_mix, d_comb_mix, d_x_in,
                cur, kHiddenSize, cfg.rms_norm_eps, cfg.hc_eps, stream);

            for (int l = 0; l < cfg.num_hidden_layers; ++l) {
                const auto& L = backbone[size_t(l)];
                if (l > 0) run_mhc_pre(d_res_a, L.attn_mhc, L.d_in_norm, cur);

                if (L.is_dsa) {
                    run_dsa_layer(L.dsa, d_dsa_mla_kv[size_t(L.dsa_idx)], d_dsa_ik_cache[size_t(L.dsa_idx)],
                                  cur_pos0, cur, chunk_tmask, chunk_tpk);
                } else {
                    run_hca_layer(L.hca, d_hca_comp_kv[size_t(L.hca_idx)], d_hca_swa_ring[size_t(L.hca_idx)],
                                  L.d_hca_state_kv, L.d_hca_state_sc, d_rope_hca,
                                  cur_pos0, cur, true, false, chunk_tmask, chunk_tpk);
                }
                launch_mhc_post_update(d_sub_out, d_res_a, d_post_mix, d_comb_mix, d_res_b, cur, kHiddenSize, stream);

                run_mhc_pre(d_res_b, L.mlp_mhc, L.d_post_norm, cur);
                if (L.is_dense) {
                    const int inter_loc = cfg.intermediate_size / tp_size;
                    launch_bf16_gemm_mma(d_x_in, L.d_dense_gate_tp, nullptr, d_dense_g, cur, inter_loc, kHiddenSize, stream);
                    launch_bf16_gemm_mma(d_x_in, L.d_dense_up_tp, nullptr, d_dense_u, cur, inter_loc, kHiddenSize, stream);
                    launch_situ_glu_bf16(d_dense_g, d_dense_u, d_dense_g, cur * inter_loc,
                                         cfg.situ_beta, cfg.situ_linear_beta, stream);
                    launch_bf16_gemm_mma(d_dense_g, L.d_dense_down_tp, d_sub_f32, nullptr, cur, kHiddenSize, inter_loc, stream);
                    collective_allreduce_f32(d_sub_f32, size_t(cur) * kHiddenSize);
                    launch_f32_to_bf16(d_sub_f32, d_sub_out, cur * kHiddenSize, stream);
                } else {
                    run_moe_layer(L.moe_idx, L.moe, cur);
                }
                launch_mhc_post_update(d_sub_out, d_res_b, d_post_mix, d_comb_mix, d_res_a, cur, kHiddenSize, stream);

                if (capture_dspark_aux && has_dspark_weights && d_dspark_aux_cat && is_last_chunk) {
                    const size_t n_ds = cfg.dspark_target_layer_ids.size();
                    for (size_t fi = 0; fi < n_ds; ++fi) {
                        if (cfg.dspark_target_layer_ids[fi] == l) {
                            launch_mhc_mean4_bf16(d_res_a, d_x_tmp, cur, kHiddenSize, stream);
                            cuda_chk(cudaMemcpy2DAsync(
                                d_dspark_aux_cat + fi * kHiddenSize,
                                n_ds * kHiddenSize * sizeof(uint16_t),
                                d_x_tmp,
                                kHiddenSize * sizeof(uint16_t),
                                kHiddenSize * sizeof(uint16_t),
                                size_t(cur), cudaMemcpyDeviceToDevice, stream), "D2D dspark aux");
                        }
                    }
                }
            }

            if (out_logits_MxV != nullptr && (!only_last_logits || is_last_chunk)) {
                launch_mhc_head_contract(d_res_a, d_hc_head_fn, d_hc_head_scale, d_hc_head_base,
                                         d_final_norm, d_x_in, cur, kHiddenSize, cfg.rms_norm_eps, cfg.hc_eps, stream);
                if (only_last_logits) {
                    const uint16_t* last_h = d_x_in + size_t(cur - 1) * kHiddenSize;
                    compute_lm_head_and_multimax(last_h, 1, d_logits_tp_f32, d_logits_full_f32);
                    if (tp_rank == 0) {
                        cuda_chk(cudaMemcpyAsync(out_logits_MxV->data(), d_logits_full_f32,
                                                 V * sizeof(float), cudaMemcpyDeviceToHost, stream), "D2H last logits");
                    }
                } else {
                    compute_lm_head_and_multimax(d_x_in, cur, d_logits_tp_f32, d_logits_full_f32);
                    if (tp_rank == 0) {
                        cuda_chk(cudaMemcpyAsync(out_logits_MxV->data() + size_t(off) * V, d_logits_full_f32,
                                                 size_t(cur) * V * sizeof(float), cudaMemcpyDeviceToHost, stream), "D2H logits");
                    }
                }
                cuda_chk(cudaStreamSynchronize(stream), "forward_backbone logits sync");
            }
        }
#else
        (void)tok_ids; (void)pos0; (void)tree_plan; (void)only_last_logits; (void)capture_dspark_aux;
#endif
    }

    void commit_dspark_context_kv_local(int n_commit, int32_t pos0) {
        if (!has_dspark_weights || n_commit <= 0) return;
#if defined(ERNIE55_ENABLE_CUDA) && ERNIE55_ENABLE_CUDA
        const int n_ds = int(dspark_layers.size());
        launch_fill_iota_i32(d_pos_ids, n_commit, pos0, stream);
        launch_bf16_gemm_mma(d_dspark_aux_cat, d_dspark_main_proj, nullptr, d_sub_out,
                             n_commit, kHiddenSize, n_ds * kHiddenSize, stream);
        launch_rmsnorm_bf16(d_sub_out, d_dspark_main_norm, d_x_in, n_commit, kHiddenSize, cfg.rms_norm_eps, stream);
        for (int i = 0; i < n_ds; ++i) {
            const auto& DL = dspark_layers[size_t(i)];
            if (!d_dspark_swa_ring[size_t(i)]) continue;
            launch_bf16_gemm_mma(d_x_in, DL.swa.d_kv_proj, nullptr, d_hca_kv_tmp, n_commit, kHcaKvLoraRank, kHiddenSize, stream);
            launch_rmsnorm_bf16(d_hca_kv_tmp, DL.swa.d_kv_norm, d_hca_kv_tmp, n_commit, kHcaKvLoraRank, cfg.rms_norm_eps, stream);
            launch_dspark_swa_ring_write(d_hca_kv_tmp, d_pos_ids, d_rope_dsa, d_dspark_swa_ring[size_t(i)], n_commit, stream);
        }
#else
        (void)pos0;
#endif
    }

    void compact_tree_branch_kv_local(int32_t pos0, int root_slot, int b_off, int n_b_used) {
        if (n_b_used <= 0 || b_off <= root_slot + 1) return;
#if defined(ERNIE55_ENABLE_CUDA) && ERNIE55_ENABLE_CUDA
        for (int l = 0; l < cfg.num_hidden_layers; ++l) {
            const auto& L = backbone[size_t(l)];
            if (!L.is_dsa) {
                uint16_t* swa = d_hca_swa_ring[size_t(L.hca_idx)];
                for (int j = 0; j < n_b_used; ++j) {
                    const int32_t src_pos = pos0 + b_off + j;
                    const int32_t dst_pos = pos0 + root_slot + 1 + j;
                    const size_t s_swa = size_t(src_pos & 255);
                    const size_t d_swa = size_t(dst_pos & 255);
                    const size_t s_st  = size_t(src_pos & 127);
                    const size_t d_st  = size_t(dst_pos & 127);
                    cuda_chk(cudaMemcpyAsync(swa + d_swa * 512u, swa + s_swa * 512u,
                                             512u * sizeof(uint16_t), cudaMemcpyDeviceToDevice, stream), "compact hca swa");
                    cuda_chk(cudaMemcpyAsync(L.d_hca_state_kv + d_st * 512u, L.d_hca_state_kv + s_st * 512u,
                                             512u * sizeof(float), cudaMemcpyDeviceToDevice, stream), "compact hca state_kv");
                    cuda_chk(cudaMemcpyAsync(L.d_hca_state_sc + d_st * 512u, L.d_hca_state_sc + s_st * 512u,
                                             512u * sizeof(float), cudaMemcpyDeviceToDevice, stream), "compact hca state_sc");
                    if (L.hca.d_comp_norm && ((dst_pos + 1) & (kHcaCompressRatio - 1)) == 0) {
                        const int32_t comp_idx = dst_pos / kHcaCompressRatio;
                        const int32_t comp_pos = comp_idx * kHcaCompressRatio;
                        launch_hca_compressor_reduce_norm_rope(
                            L.d_hca_state_kv, L.d_hca_state_sc, L.hca.d_comp_norm, d_rope_hca,
                            comp_pos, d_hca_comp_kv[size_t(L.hca_idx)] + size_t(comp_idx) * 512u,
                            cfg.rms_norm_eps, stream);
                    }
                }
            } else {
                uint16_t* mla = d_dsa_mla_kv[size_t(L.dsa_idx)];
                uint16_t* ik  = d_dsa_ik_cache[size_t(L.dsa_idx)];
                for (int j = 0; j < n_b_used; ++j) {
                    const int32_t src_pos = pos0 + b_off + j;
                    const int32_t dst_pos = pos0 + root_slot + 1 + j;
                    const int s_own = (cp_world > 1) ? cp2_owner_rank(src_pos) : 0;
                    const int d_own = (cp_world > 1) ? cp2_owner_rank(dst_pos) : 0;
                    const int32_t s_ls = (cp_world > 1) ? cp2_local_slot(src_pos) : src_pos;
                    const int32_t d_ls = (cp_world > 1) ? cp2_local_slot(dst_pos) : dst_pos;
                    if (s_own == d_own) {
                        if (s_own == cp_rank) {
                            cuda_chk(cudaMemcpyAsync(mla + size_t(d_ls) * 576u, mla + size_t(s_ls) * 576u,
                                                     576u * sizeof(uint16_t), cudaMemcpyDeviceToDevice, stream), "compact dsa mla");
                            cuda_chk(cudaMemcpyAsync(ik + size_t(d_ls) * 128u, ik + size_t(s_ls) * 128u,
                                                     128u * sizeof(uint16_t), cudaMemcpyDeviceToDevice, stream), "compact dsa ik");
                        }
                    } else if (has_nccl) {
                        nccl_chk(ncclGroupStart(), "compact cp2 group start");
                        if (cp_rank == s_own) {
                            nccl_chk(ncclSend(mla + size_t(s_ls) * 576u, 576u, ncclBfloat16, d_own, nccl_comm, stream), "compact send mla");
                            nccl_chk(ncclSend(ik + size_t(s_ls) * 128u, 128u, ncclBfloat16, d_own, nccl_comm, stream), "compact send ik");
                        } else if (cp_rank == d_own) {
                            nccl_chk(ncclRecv(mla + size_t(d_ls) * 576u, 576u, ncclBfloat16, s_own, nccl_comm, stream), "compact recv mla");
                            nccl_chk(ncclRecv(ik + size_t(d_ls) * 128u, 128u, ncclBfloat16, s_own, nccl_comm, stream), "compact recv ik");
                        }
                        nccl_chk(ncclGroupEnd(), "compact cp2 group end");
                    }
                }
            }
        }
        if (has_dspark_weights && d_dspark_aux_cat) {
            const size_t row_elems = size_t(cfg.dspark_target_layer_ids.size()) * kHiddenSize;
            for (int j = 0; j < n_b_used; ++j) {
                cuda_chk(cudaMemcpyAsync(
                    d_dspark_aux_cat + size_t(root_slot + 1 + j) * row_elems,
                    d_dspark_aux_cat + size_t(b_off + j) * row_elems,
                    row_elems * sizeof(uint16_t), cudaMemcpyDeviceToDevice, stream), "compact dspark aux");
            }
        }
#else
        (void)pos0; (void)root_slot; (void)b_off; (void)n_b_used;
#endif
    }

    DSparkHeadsCpu::DraftProposal run_dspark_draft_block_local(
        int32_t anchor_tok, int32_t pos0, int B, const SamplingParams& sp, std::mt19937_64& rng,
        bool allow_tree, const std::vector<int32_t>* rep_gen_toks)
    {
        DSparkHeadsCpu::DraftProposal out;
        if (!has_dspark_weights || B <= 0) return out;
#if defined(ERNIE55_ENABLE_CUDA) && ERNIE55_ENABLE_CUDA
        const int V = cfg.vocab_size;
        const int R = std::max(1, cfg.dspark_markov_rank);
        const int n_ds = int(dspark_layers.size());
        const int32_t safe_anchor = std::clamp(anchor_tok, 0, V - 1);

        cuda_chk(cudaMemcpyAsync(d_tok_ids, &safe_anchor, sizeof(int32_t), cudaMemcpyHostToDevice, stream), "H2D ds anchor");
        launch_embed_lookup_bf16(d_embed_tp, d_tok_ids, d_x_in, 1, kHiddenSize, vocab_begin, vocab_local, stream);
        collective_allreduce_bf16(d_x_in, kHiddenSize);
        launch_dspark_broadcast_noise_and_pos(d_dspark_noise_emb, d_x_in, d_pos_ids, pos0, B, kHiddenSize, stream);

        for (int i = 0; i < n_ds; ++i) {
            const auto& DL = dspark_layers[size_t(i)];
            if (i == 0) {
                launch_mhc_pre_broadcast_norm(
                    d_x_in, DL.attn_mhc.d_fn_24x16384, DL.attn_mhc.d_scale3, DL.attn_mhc.d_base24,
                    DL.d_in_norm, d_res_a, d_post_mix, d_comb_mix, d_x_in,
                    B, kHiddenSize, cfg.rms_norm_eps, cfg.hc_eps, stream);
            } else {
                run_mhc_pre(d_res_a, DL.attn_mhc, DL.d_in_norm, B);
            }
            run_hca_layer(DL.swa, nullptr, d_dspark_swa_ring[size_t(i)], nullptr, nullptr,
                          d_rope_dsa, pos0, B, false, true, 0ULL, 0u);
            launch_mhc_post_update(d_sub_out, d_res_a, d_post_mix, d_comb_mix, d_res_b, B, kHiddenSize, stream);

            run_mhc_pre(d_res_b, DL.mlp_mhc, DL.d_post_norm, B);
            run_moe_layer(DL.moe_idx, DL.moe, B);
            launch_mhc_post_update(d_sub_out, d_res_b, d_post_mix, d_comb_mix, d_res_a, B, kHiddenSize, stream);
        }

        launch_mhc_head_contract(d_res_a, d_dspark_hc_fn, d_dspark_hc_scale, d_dspark_hc_base,
                                 nullptr, d_dspark_x_head, B, kHiddenSize, cfg.rms_norm_eps, cfg.hc_eps, stream);
        launch_rmsnorm_bf16(d_dspark_x_head, d_dspark_norm, d_x_in, B, kHiddenSize, cfg.rms_norm_eps, stream);
        launch_bf16_gemm_mma(d_x_in, d_lm_head_tp, d_dspark_base_logits_tp, nullptr, B, vocab_local, kHiddenSize, stream);

        out.draft_tokens.reserve(size_t(B));
        out.draft_sparse.reserve(size_t(B));
        out.step_confidences.reserve(size_t(B));

        const float conf_tau = (opt.dspark_conf_tau > 0.0f) ? opt.dspark_conf_tau : 0.0f;
        const bool want_conf = (conf_tau > 0.0f && d_dspark_conf_proj_w != nullptr);
        std::vector<float> h_logits(size_t(V), 0.0f);
        std::vector<int32_t> draft_rep_extra;

        auto eval_step = [&](int step_b, int32_t prev_t, float* conf_out) {
            launch_dspark_markov_embed_and_conf(
                d_dspark_markov_w1_T_tp, prev_t, vocab_begin, vocab_local, R,
                nullptr, nullptr, kHiddenSize, d_dspark_me_bf16, nullptr, stream);
            collective_allreduce_bf16(d_dspark_me_bf16, size_t(R));
            if (want_conf && conf_out) {
                launch_dspark_markov_embed_and_conf(
                    nullptr, 0, 0, 0, R,
                    d_dspark_x_head + size_t(step_b) * kHiddenSize, d_dspark_conf_proj_w, kHiddenSize,
                    d_dspark_me_bf16, d_dspark_conf_f32, stream);
            }
            launch_dspark_markov_bias_multimax_bf16(
                d_dspark_me_bf16, d_dspark_markov_w2_tp,
                d_dspark_base_logits_tp + size_t(step_b) * size_t(vocab_local),
                d_multimax_ranges, d_multimax_ts,
                d_dspark_step_logits_tp, vocab_local, R, stream);
            const float* step_logits = d_dspark_step_logits_tp;
            if (tp_size > 1) {
                collective_allgather_f32(d_dspark_step_logits_tp, d_dspark_step_logits, size_t(vocab_local));
                step_logits = d_dspark_step_logits;
            }
            if (tp_rank == 0) {
                if (want_conf && conf_out) {
                    cuda_chk(cudaMemcpyAsync(conf_out, d_dspark_conf_f32, sizeof(float), cudaMemcpyDeviceToHost, stream), "D2H conf");
                }
                cuda_chk(cudaMemcpyAsync(h_logits.data(), step_logits, size_t(V) * sizeof(float),
                                         cudaMemcpyDeviceToHost, stream), "D2H ds step logits");
            }
            cuda_chk(cudaStreamSynchronize(stream), "ds step sync");
        };

        int32_t prev_tok = safe_anchor;
        float cum_survival = 1.0f;
        int32_t tree_b0_tok = -1;

        for (int b = 0; b < B; ++b) {
            float conf_b = 1.0f;
            eval_step(b, prev_tok, &conf_b);

            CtrlStepSync sync_pkt{};
            if (tp_rank == 0) {
                cum_survival *= conf_b;
                if (b > 0 && want_conf && cum_survival < conf_tau) {
                    sync_pkt.stop_now = 1;
                } else {
                    if (rep_gen_toks && !rep_gen_toks->empty()) {
                        apply_generated_repetition_penalty(h_logits.data(), V, *rep_gen_toks, sp.repetition_penalty);
                    }
                    if (!draft_rep_extra.empty()) {
                        apply_generated_repetition_penalty(h_logits.data(), V, draft_rep_extra, sp.repetition_penalty);
                    }
                    if (allow_tree && b == 0 && B >= 4) {
                        int32_t top1_i = 0, top2_i = 1;
                        float top1_v = -1e30f, top2_v = -1e30f;
                        for (int vi = 0; vi < V; ++vi) {
                            const float lv = h_logits[size_t(vi)];
                            if (lv > top1_v) {
                                top2_v = top1_v; top2_i = top1_i;
                                top1_v = lv; top1_i = vi;
                            } else if (lv > top2_v) {
                                top2_v = lv; top2_i = vi;
                            }
                        }
                        if ((top1_v - top2_v) <= 1.8f && top2_i != top1_i) {
                            tree_b0_tok = top2_i;
                        }
                    }
                    SparseProbs qb;
                    const float eff_t = (sp.draft_sample_method == DraftSampleMethod::kProbabilistic && sp.temperature > 1e-6f)
                                        ? sp.temperature : 0.0f;
                    logits_to_sparse_probs_fast(h_logits.data(), V, eff_t, sp.top_k, sp.top_p, qb);
                    const int32_t tok_b = sample_from_sparse_probs(qb, rng);
                    out.draft_tokens.push_back(tok_b);
                    out.draft_sparse.push_back(std::move(qb));
                    out.step_confidences.push_back(conf_b);
                    draft_rep_extra.push_back(tok_b);
                    sync_pkt.next_tok = tok_b;
                    sync_pkt.stop_now = 0;
                }
                if (tp_size > 1 && ctrl_fd >= 0) {
                    if (!send_exact(ctrl_fd, &sync_pkt, sizeof(sync_pkt))) {
                        throw std::runtime_error("send ds step sync failed");
                    }
                }
            } else if (tp_size > 1 && ctrl_fd >= 0) {
                if (!recv_exact(ctrl_fd, &sync_pkt, sizeof(sync_pkt))) {
                    throw std::runtime_error("recv ds step sync failed");
                }
            }

            if (sync_pkt.stop_now) break;
            prev_tok = sync_pkt.next_tok;
        }

        // Optional Cut W17.5 Branch B rollout from b=0 runner-up (1 + K_a + K_b <= 8)
        int32_t b_cnt = (tp_rank == 0 && tree_b0_tok >= 0 && int(out.draft_tokens.size()) >= 3)
                        ? std::min(2, (TreeSpecPlan::kMaxSlots - 1) - int(out.draft_tokens.size())) : 0;
        if (tp_size > 1 && ctrl_fd >= 0) {
            if (tp_rank == 0) {
                CtrlStepSync pkt{tree_b0_tok, b_cnt};
                (void)send_exact(ctrl_fd, &pkt, sizeof(pkt));
            } else {
                CtrlStepSync pkt{};
                if (recv_exact(ctrl_fd, &pkt, sizeof(pkt))) {
                    tree_b0_tok = pkt.next_tok;
                    b_cnt = pkt.stop_now;
                }
            }
        }
        if (b_cnt > 0 && tree_b0_tok >= 0) {
            if (tp_rank == 0) {
                out.branch_b_root = 0;
                out.branch_b_tokens.push_back(tree_b0_tok);
            }
            int32_t prev_b = tree_b0_tok;
            for (int jb = 1; jb < b_cnt && jb < B; ++jb) {
                float dummy_c = 1.0f;
                eval_step(jb, prev_b, &dummy_c);
                CtrlStepSync bpkt{};
                if (tp_rank == 0) {
                    if (rep_gen_toks && !rep_gen_toks->empty()) {
                        apply_generated_repetition_penalty(h_logits.data(), V, *rep_gen_toks, sp.repetition_penalty);
                    }
                    if (!out.branch_b_tokens.empty()) {
                        apply_generated_repetition_penalty(h_logits.data(), V, out.branch_b_tokens, sp.repetition_penalty);
                    }
                    SparseProbs qb;
                    const float eff_t = (sp.draft_sample_method == DraftSampleMethod::kProbabilistic && sp.temperature > 1e-6f)
                                        ? sp.temperature : 0.0f;
                    logits_to_sparse_probs_fast(h_logits.data(), V, eff_t, sp.top_k, sp.top_p, qb);
                    const int32_t tok_b = sample_from_sparse_probs(qb, rng);
                    out.branch_b_tokens.push_back(tok_b);
                    out.branch_b_sparse.push_back(std::move(qb));
                    bpkt.next_tok = tok_b;
                    if (tp_size > 1 && ctrl_fd >= 0) (void)send_exact(ctrl_fd, &bpkt, sizeof(bpkt));
                } else if (tp_size > 1 && ctrl_fd >= 0) {
                    (void)recv_exact(ctrl_fd, &bpkt, sizeof(bpkt));
                }
                prev_b = bpkt.next_tok;
            }
        }
        return out;
#else
        (void)anchor_tok; (void)pos0; (void)B; (void)sp; (void)rng; (void)allow_tree; (void)rep_gen_toks;
        return out;
#endif
    }
};

Ernie55CudaRuntime::Ernie55CudaRuntime() : impl_(std::make_unique<Impl>()) {}
Ernie55CudaRuntime::~Ernie55CudaRuntime() { shutdown(); }

void Ernie55CudaRuntime::init(const Ernie55CudaRuntimeOptions& opt) {
    shutdown();
    impl_->opt = opt;
    impl_->tp_size = (opt.tp_size <= 1) ? 1 : 2;
    impl_->tp_rank = std::clamp(opt.rank, 0, impl_->tp_size - 1);
    impl_->cp_world = impl_->tp_size;
    impl_->cp_rank  = impl_->tp_rank;
    impl_->ep_world = impl_->tp_size;
    impl_->ep_rank  = impl_->tp_rank;

    const fs::path wroot(opt.weight_root);
    const fs::path cfg_path = fs::exists(wroot / "config.json") ? (wroot / "config.json") : (wroot / "meta/config.json");
    impl_->cfg = Ernie55ModelConfig::load_json(cfg_path.string());
    impl_->cfg.validate_compat();

    const fs::path tok_path = fs::exists(wroot / "tokenizer.json") ? (wroot / "tokenizer.json") : (wroot / "meta/tokenizer.json");
    const fs::path tcfg_path = fs::exists(wroot / "tokenizer_config.json") ? (wroot / "tokenizer_config.json") : (wroot / "meta/tokenizer_config.json");
    impl_->tok.load(tok_path.string(), fs::exists(tcfg_path) ? tcfg_path.string() : "");

    impl_->vocab_local = impl_->cfg.vocab_size / impl_->tp_size;
    impl_->vocab_begin = impl_->tp_rank * impl_->vocab_local;
    if (impl_->tp_rank + 1 == impl_->tp_size) {
        impl_->vocab_local = impl_->cfg.vocab_size - impl_->vocab_begin;
    }
    impl_->exp_per_rank = kNumRoutedExperts / impl_->ep_world;
    impl_->exp_begin    = impl_->ep_rank * impl_->exp_per_rank;
    impl_->exp_end      = (impl_->ep_rank + 1 == impl_->ep_world) ? kNumRoutedExperts : (impl_->exp_begin + impl_->exp_per_rank);
    impl_->max_local_kv = (opt.max_kv + impl_->cp_world - 1) / impl_->cp_world;

    // Suite 64 FP64->FP32 RoPE tables on host
    impl_->h_rope_hca = Rope2DTableHost::build_from_inv_freq_f64(
        compute_hca_yarn_inv_freq_f64(kHcaRopeHeadDim, impl_->cfg.compress_rope_theta,
                                      impl_->cfg.yarn_factor, impl_->cfg.yarn_orig_max_pos,
                                      impl_->cfg.yarn_beta_fast, impl_->cfg.yarn_beta_slow));
    impl_->h_rope_dsa = Rope2DTableHost::build_from_inv_freq_f64(
        compute_dsa_inv_freq_f64(kDsaQkRopeHeadDim, impl_->cfg.rope_theta));

    const bool uma_direct = resolve_uma_direct_mode(opt.uma_direct, opt.device_id);
    impl_->ledger = estimate_wave17_rank_ledger(impl_->tp_size, opt.max_kv, uma_direct);
    impl_->ledger.rank = impl_->tp_rank;

    if (opt.draft_mode == "none") impl_->draft_method = DraftMethod::kNone;
    else impl_->draft_method = impl_->cfg.has_bundled_dspark() ? DraftMethod::kDSpark : DraftMethod::kEcho;

    // Optional router_perm.bin audit (EP2 keeps contiguous raw order for 50/50 load balance & sequential DMA)
    const fs::path perm_path = wroot / "router_perm.bin";
    if (fs::is_regular_file(perm_path)) {
        std::ifstream pfs(perm_path, std::ios::binary);
        uint32_t magic = 0, nl = 0;
        pfs.read(reinterpret_cast<char*>(&magic), 4);
        pfs.read(reinterpret_cast<char*>(&nl), 4);
        if (magic == 0x50524D35u && nl == uint32_t(kTotalLayersWithDspark)) {
            impl_->router_perm_present = true;
        }
    }

#if defined(ERNIE55_ENABLE_CUDA) && ERNIE55_ENABLE_CUDA
    cuda_chk(cudaSetDevice(opt.device_id), "cudaSetDevice");
    cuda_chk(cudaStreamCreateWithFlags(&impl_->stream, cudaStreamNonBlocking), "cudaStreamCreateWithFlags");

    if (impl_->tp_size > 1) {
        ncclUniqueId uid{};
        impl_->ctrl_fd = bootstrap_ctrl_and_nccl(opt.master_addr, opt.master_port, impl_->tp_rank, uid);
        nccl_chk(ncclCommInitRank(&impl_->nccl_comm, impl_->tp_size, uid, impl_->tp_rank), "ncclCommInitRank");
        impl_->has_nccl = true;
    }

    impl_->upload_rope_table(impl_->h_rope_hca, impl_->d_rope_hca);
    impl_->upload_rope_table(impl_->h_rope_dsa, impl_->d_rope_dsa);

    DirectStagingSlab slab(DirectStagingSlab::kDefaultChunkBytes, !uma_direct);

    // 1. Load Wave-17 packed_spine/spine_shared.safetensors
    const fs::path spine_shared = wroot / "packed_spine/spine_shared.safetensors";
    if (fs::exists(spine_shared)) {
        SafetensorsDirectReader sr(spine_shared.string());
        const uint64_t v_off   = uint64_t(impl_->vocab_begin) * uint64_t(kHiddenSize) * 2ULL;
        const uint64_t v_bytes = uint64_t(impl_->vocab_local) * uint64_t(kHiddenSize) * 2ULL;
        impl_->d_embed_tp   = impl_->upload_st_bf16(sr, "model.embed_tokens.weight", slab, v_off, v_bytes);
        impl_->d_lm_head_tp = impl_->upload_st_bf16(sr, "lm_head.weight", slab, v_off, v_bytes);
        impl_->d_final_norm = impl_->upload_st_bf16(sr, "model.norm.weight", slab);
        impl_->d_hc_head_fn    = impl_->upload_st_f32(sr, "model.mhc_contract.hc_head_fn", slab);
        impl_->d_hc_head_scale = impl_->upload_st_f32(sr, "model.mhc_contract.hc_head_scale", slab);
        impl_->d_hc_head_base  = impl_->upload_st_f32(sr, "model.mhc_contract.hc_head_base", slab);
        impl_->d_multimax_ranges = impl_->upload_st_f32(sr, "model.lm_head.multimax_ranges", slab);
        impl_->d_multimax_ts     = impl_->upload_st_f32(sr, "model.lm_head.multimax_ts", slab);

        if (sr.contains("model.embed_tokens.weight")) {
            const int nid = std::clamp(impl_->cfg.dspark_noise_token_id, 0, impl_->cfg.vocab_size - 1);
            impl_->d_dspark_noise_emb = impl_->upload_st_bf16(
                sr, "model.embed_tokens.weight", slab,
                uint64_t(nid) * kHiddenSize * 2ULL, kHiddenSize * 2ULL);
        }
    }

    // 2. Load 43 backbone spine shards (packed_spine/spine_layer_00..42.safetensors)
    impl_->backbone.resize(size_t(impl_->cfg.num_hidden_layers));
    int hca_counter = 0;
    int dsa_counter = 0;
    for (int l = 0; l < impl_->cfg.num_hidden_layers; ++l) {
        auto& L = impl_->backbone[size_t(l)];
        L.is_dsa   = impl_->cfg.is_dsa_layer(l);
        L.is_dense = (l < impl_->cfg.first_k_dense_replace);
        if (L.is_dsa) L.dsa_idx = dsa_counter++;
        else {
            L.hca_idx = hca_counter++;
            L.d_hca_state_kv = impl_->dev_malloc<float>(size_t(kHcaCompressRatio) * kHcaHeadDim);
            L.d_hca_state_sc = impl_->dev_malloc<float>(size_t(kHcaCompressRatio) * kHcaHeadDim);
            cuda_chk(cudaMemset(L.d_hca_state_kv, 0, size_t(kHcaCompressRatio) * kHcaHeadDim * sizeof(float)), "zero st_kv");
            cuda_chk(cudaMemset(L.d_hca_state_sc, 0, size_t(kHcaCompressRatio) * kHcaHeadDim * sizeof(float)), "zero st_sc");
        }
        if (!L.is_dense) L.moe_idx = l - impl_->cfg.first_k_dense_replace;

        char lfname[128];
        std::snprintf(lfname, sizeof(lfname), "packed_spine/spine_layer_%02d.safetensors", l);
        const fs::path lpath = wroot / lfname;
        if (!fs::exists(lpath)) continue;

        SafetensorsDirectReader sr(lpath.string());
        impl_->load_mhc(sr, "attn_mhc", slab, L.attn_mhc);
        impl_->load_mhc(sr, "mlp_mhc", slab, L.mlp_mhc);
        L.d_in_norm   = impl_->upload_st_bf16(sr, "input_layernorm.weight", slab);
        L.d_post_norm = impl_->upload_st_bf16(sr, "post_attention_layernorm.weight", slab);

        if (L.is_dsa) {
            impl_->load_dsa(sr, slab, L.dsa);
        } else {
            impl_->load_hca(sr, "", slab, L.hca, true);
        }

        if (L.is_dense) {
            const int inter_loc = impl_->cfg.intermediate_size / impl_->tp_size;
            const uint64_t g_off = uint64_t(impl_->tp_rank) * size_t(inter_loc) * kHiddenSize * 2ULL;
            const uint64_t g_bytes = size_t(inter_loc) * kHiddenSize * 2ULL;
            L.d_dense_gate_tp = impl_->upload_st_bf16(sr, "mlp.gate", slab, g_off, g_bytes);
            L.d_dense_up_tp   = impl_->upload_st_bf16(sr, "mlp.up", slab, g_off, g_bytes);
            L.d_dense_down_tp = impl_->upload_st_bf16_col_shard(
                sr, "mlp.down", slab, kHiddenSize, impl_->cfg.intermediate_size,
                size_t(impl_->tp_rank) * size_t(inter_loc), size_t(inter_loc));
        } else {
            impl_->load_moe(sr, "", slab, L.moe);
        }
    }

    // 3. Load 3-layer DSpark spine (packed_spine/spine_dspark.safetensors)
    const fs::path dspath = wroot / "packed_spine/spine_dspark.safetensors";
    if (fs::exists(dspath) && impl_->cfg.has_bundled_dspark()) {
        SafetensorsDirectReader sr(dspath.string());
        const int n_ds = impl_->cfg.num_dspark_layers();
        const int R = std::max(1, impl_->cfg.dspark_markov_rank);
        impl_->d_dspark_main_proj = impl_->upload_st_bf16(sr, "dspark.main_proj", slab);
        impl_->d_dspark_main_norm = impl_->upload_st_bf16(sr, "dspark.main_norm", slab);
        impl_->d_dspark_norm      = impl_->upload_st_bf16(sr, "dspark.norm", slab);
        impl_->d_dspark_hc_fn     = impl_->upload_st_f32(sr, "dspark.hc_head_fn", slab);
        impl_->d_dspark_hc_scale  = impl_->upload_st_f32(sr, "dspark.hc_head_scale", slab);
        impl_->d_dspark_hc_base   = impl_->upload_st_f32(sr, "dspark.hc_head_base", slab);

        const uint64_t m_off   = uint64_t(impl_->vocab_begin) * uint64_t(R) * 2ULL;
        const uint64_t m_bytes = uint64_t(impl_->vocab_local) * uint64_t(R) * 2ULL;
        impl_->d_dspark_markov_w1_T_tp = impl_->upload_st_bf16(sr, "dspark.markov_w1_T", slab, m_off, m_bytes);
        impl_->d_dspark_markov_w2_tp   = impl_->upload_st_bf16(sr, "dspark.markov_w2", slab, m_off, m_bytes);
        impl_->d_dspark_conf_proj_w    = impl_->upload_st_f32(sr, "dspark.conf_proj_w", slab);

        impl_->dspark_layers.resize(size_t(n_ds));
        for (int i = 0; i < n_ds; ++i) {
            auto& DL = impl_->dspark_layers[size_t(i)];
            const std::string pfx = "dspark.layers." + std::to_string(i) + ".";
            DL.moe_idx     = (impl_->cfg.num_hidden_layers - impl_->cfg.first_k_dense_replace) + i; // 42, 43, 44
            impl_->load_mhc(sr, pfx + "attn_mhc", slab, DL.attn_mhc);
            impl_->load_mhc(sr, pfx + "mlp_mhc", slab, DL.mlp_mhc);
            DL.d_in_norm   = impl_->upload_st_bf16(sr, pfx + "input_layernorm.weight", slab);
            DL.d_post_norm = impl_->upload_st_bf16(sr, pfx + "post_attention_layernorm.weight", slab);
            impl_->load_hca(sr, pfx, slab, DL.swa, false);
            impl_->load_moe(sr, pfx, slab, DL.moe);
        }
        impl_->has_dspark_weights = (impl_->d_dspark_main_proj != nullptr && impl_->d_dspark_markov_w2_tp != nullptr);
    }

    // 4. Stream Wave-17 HLUT4 expert shards (45 layers, EP2 = 256 experts/layer/rank) + pointer tables
    impl_->d_layer_experts.assign(kNumMoeTotalWithDspark, nullptr);
    impl_->d_layer_exp_ptrs.assign(kNumMoeTotalWithDspark, nullptr);
    impl_->d_layer_signs_in.assign(kNumMoeTotalWithDspark, nullptr);
    impl_->d_layer_signs_inter.assign(kNumMoeTotalWithDspark, nullptr);

    std::vector<const Hlut4Tile32x32*> h_ptrs(size_t(impl_->exp_per_rank));
    for (int ml = 0; ml < kNumMoeTotalWithDspark; ++ml) {
        char fname[128];
        std::snprintf(fname, sizeof(fname), "experts_hlut4/hlut4_layer_%02d.safetensors", ml + 1);
        fs::path lpath = wroot / fname;
        if (!fs::exists(lpath)) {
            std::snprintf(fname, sizeof(fname), "experts_hlut4/hlut4_layer_%02d.bin", ml + 1);
            lpath = wroot / fname;
        }
        if (!fs::exists(lpath)) continue;

        Hlut4Tile32x32* d_exp = impl_->dev_malloc<Hlut4Tile32x32>(size_t(impl_->exp_per_rank) * 3u * kExpProjTiles);
        impl_->d_layer_experts[size_t(ml)] = d_exp;

        for (int e = 0; e < impl_->exp_per_rank; ++e) {
            h_ptrs[size_t(e)] = d_exp + size_t(e) * 3u * kExpProjTiles;
        }
        Hlut4Tile32x32** d_ptrs = impl_->dev_malloc<Hlut4Tile32x32*>(size_t(impl_->exp_per_rank));
        cuda_chk(cudaMemcpy(d_ptrs, h_ptrs.data(), size_t(impl_->exp_per_rank) * sizeof(Hlut4Tile32x32*),
                            cudaMemcpyHostToDevice), "upload exp ptrs");
        impl_->d_layer_exp_ptrs[size_t(ml)] = d_ptrs;

        Ernie55Hlut4LayerHeader hdr{};
        stream_hlut4_layer_ep2(lpath.string(), impl_->ep_rank, impl_->ep_world, slab, hdr,
            [&](const uint8_t* chunk, size_t bytes, uint64_t dst_off) {
                uint8_t* dst = reinterpret_cast<uint8_t*>(d_exp) + dst_off;
                cuda_chk(cudaMemcpyAsync(dst, chunk, bytes, cudaMemcpyHostToDevice, impl_->stream), "hlut4 H2D");
                cuda_chk(cudaStreamSynchronize(impl_->stream), "hlut4 sync");
            }, false);

        impl_->d_layer_signs_in[size_t(ml)] = impl_->dev_malloc<uint64_t>(kLatentDim / 64);
        impl_->d_layer_signs_inter[size_t(ml)] = impl_->dev_malloc<uint64_t>(kMoeInterSize / 64);
        cuda_chk(cudaMemcpy(impl_->d_layer_signs_in[size_t(ml)], hdr.signs_in, sizeof(hdr.signs_in), cudaMemcpyHostToDevice), "signs_in");
        cuda_chk(cudaMemcpy(impl_->d_layer_signs_inter[size_t(ml)], hdr.signs_inter, sizeof(hdr.signs_inter), cudaMemcpyHostToDevice), "signs_inter");
    }

    // 5. Allocate 1M lossless BF16 KV caches
    for (int i = 0; i < dsa_counter; ++i) {
        impl_->d_dsa_mla_kv.push_back(impl_->dev_malloc<uint16_t>(size_t(impl_->max_local_kv) * 576u));
        impl_->d_dsa_ik_cache.push_back(impl_->dev_malloc<uint16_t>(size_t(impl_->max_local_kv) * 128u));
    }
    for (int i = 0; i < hca_counter; ++i) {
        impl_->d_hca_comp_kv.push_back(impl_->dev_malloc<uint16_t>(size_t(opt.max_kv / kHcaCompressRatio) * kHcaHeadDim));
        impl_->d_hca_swa_ring.push_back(impl_->dev_malloc<uint16_t>(256u * kHcaHeadDim));
    }
    for (size_t i = 0; i < impl_->dspark_layers.size(); ++i) {
        uint16_t* d_ring = impl_->dev_malloc<uint16_t>(256u * kHcaHeadDim);
        cuda_chk(cudaMemset(d_ring, 0, 256u * kHcaHeadDim * sizeof(uint16_t)), "zero dspark swa");
        impl_->d_dspark_swa_ring.push_back(d_ring);
    }

    // 6. Reusable activation & collective scratch buffers (~105 MiB total)
    const int h_loc_hca = kHcaNumHeads / impl_->tp_size;
    const int g_loc_hca = kHcaOGroups / impl_->tp_size;
    const int h_loc_dsa = kDsaNumHeads / impl_->tp_size;
    const int inter_loc = impl_->cfg.intermediate_size / impl_->tp_size;
    const int R_ds = std::max(1, impl_->cfg.dspark_markov_rank);

    impl_->d_tok_ids         = impl_->dev_malloc<int32_t>(kMaxMChunk);
    impl_->d_pos_ids         = impl_->dev_malloc<int32_t>(kMaxMChunk);
    impl_->d_res_a           = impl_->dev_malloc<uint16_t>(size_t(kMaxMChunk) * kHcDim);
    impl_->d_res_b           = impl_->dev_malloc<uint16_t>(size_t(kMaxMChunk) * kHcDim);
    impl_->d_raw_mixes       = impl_->dev_malloc<float>(size_t(kMaxMChunk) * 24u);
    impl_->d_post_mix        = impl_->dev_malloc<float>(size_t(kMaxMChunk) * 4u);
    impl_->d_comb_mix        = impl_->dev_malloc<float>(size_t(kMaxMChunk) * 16u);
    impl_->d_x_in            = impl_->dev_malloc<uint16_t>(size_t(kMaxMChunk) * kHiddenSize);
    impl_->d_sub_out         = impl_->dev_malloc<uint16_t>(size_t(kMaxMChunk) * kHiddenSize);
    impl_->d_x_tmp           = impl_->dev_malloc<uint16_t>(size_t(kMaxMChunk) * kHiddenSize);
    impl_->d_sub_f32         = impl_->dev_malloc<float>(size_t(kMaxMChunk) * kHiddenSize);
    impl_->d_tp_scratch_bf16 = impl_->dev_malloc<uint16_t>(size_t(impl_->tp_size) * kMaxMChunk * kDsaNumHeads * 576u);

    impl_->d_q_down          = impl_->dev_malloc<uint16_t>(size_t(kMaxMChunk) * kHcaQLoraRank);
    impl_->d_hca_q_tp        = impl_->dev_malloc<uint16_t>(size_t(kMaxMChunk) * size_t(h_loc_hca) * kHcaHeadDim);
    impl_->d_hca_kv_tmp      = impl_->dev_malloc<uint16_t>(size_t(kMaxMChunk) * kHcaKvLoraRank);
    impl_->d_comp_wkv_f32    = impl_->dev_malloc<float>(size_t(kMaxMChunk) * kHcaKvLoraRank);
    impl_->d_comp_wgate_f32  = impl_->dev_malloc<float>(size_t(kMaxMChunk) * kHcaKvLoraRank);
    impl_->d_hca_o_tp        = impl_->dev_malloc<uint16_t>(size_t(kMaxMChunk) * size_t(h_loc_hca) * kHcaHeadDim);
    impl_->d_hca_o_full      = impl_->dev_malloc<uint16_t>(size_t(kMaxMChunk) * kHcaNumHeads * kHcaHeadDim);
    impl_->d_hca_gate_tp     = impl_->dev_malloc<uint16_t>(size_t(kMaxMChunk) * size_t(g_loc_hca) * kHcaOLoraRank);
    impl_->d_hca_z_tp        = impl_->dev_malloc<uint16_t>(size_t(kMaxMChunk) * size_t(g_loc_hca) * kHcaOLoraRank);

    impl_->d_dsa_kv_a_raw    = impl_->dev_malloc<uint16_t>(size_t(kMaxMChunk) * (kDsaKvLoraRank + kDsaQkRopeHeadDim));
    impl_->d_dsa_q_tp        = impl_->dev_malloc<uint16_t>(size_t(kMaxMChunk) * size_t(h_loc_dsa) * kDsaQkHeadDim);
    impl_->d_dsa_gate_tp     = impl_->dev_malloc<uint16_t>(size_t(kMaxMChunk) * size_t(h_loc_dsa) * kDsaVHeadDim);
    impl_->d_dsa_q_abs_tp    = impl_->dev_malloc<uint16_t>(size_t(kMaxMChunk) * size_t(h_loc_dsa) * 576u);
    impl_->d_dsa_q_abs_full  = impl_->dev_malloc<uint16_t>(size_t(kMaxMChunk) * kDsaNumHeads * 576u);
    impl_->d_dsa_iq          = impl_->dev_malloc<uint16_t>(size_t(kMaxMChunk) * kDsaIndexNumHeads * kDsaIndexHeadDim);
    impl_->d_dsa_ik_raw      = impl_->dev_malloc<uint16_t>(size_t(kMaxMChunk) * kDsaIndexHeadDim);
    impl_->d_dsa_iw          = impl_->dev_malloc<uint16_t>(size_t(kMaxMChunk) * kDsaIndexNumHeads);
    impl_->d_dsa_igate_f32   = impl_->dev_malloc<float>(size_t(kMaxMChunk) * kDsaIndexNumHeads);
    impl_->d_dsa_q_sel       = impl_->dev_malloc<uint16_t>(size_t(kMaxMChunk) * 8u * kDsaIndexHeadDim);
    impl_->d_dsa_w_sel       = impl_->dev_malloc<float>(size_t(kMaxMChunk) * 8u);
    impl_->d_dsa_local_scores= impl_->dev_malloc<float>(size_t(kMaxAttnSlice) * size_t(impl_->max_local_kv));
    impl_->d_dsa_top_sc_loc  = impl_->dev_malloc<float>(size_t(kMaxAttnSlice) * 2048u);
    impl_->d_dsa_top_gk_loc  = impl_->dev_malloc<int32_t>(size_t(kMaxAttnSlice) * 2048u);
    impl_->d_dsa_top_cnt_loc = impl_->dev_malloc<int32_t>(kMaxAttnSlice);
    impl_->d_dsa_top_sc_all  = impl_->dev_malloc<float>(size_t(impl_->cp_world) * kMaxAttnSlice * 2048u);
    impl_->d_dsa_top_gk_all  = impl_->dev_malloc<int32_t>(size_t(impl_->cp_world) * kMaxAttnSlice * 2048u);
    impl_->d_dsa_top_cnt_all = impl_->dev_malloc<int32_t>(size_t(impl_->cp_world) * kMaxAttnSlice);
    impl_->d_dsa_sel_idx     = impl_->dev_malloc<int32_t>(size_t(kMaxAttnSlice) * kDsaSelStride);
    impl_->d_dsa_sel_cnt     = impl_->dev_malloc<int32_t>(kMaxAttnSlice);
    impl_->d_dsa_po_loc      = impl_->dev_malloc<float>(size_t(kMaxAttnSlice) * kDsaNumHeads * 512u);
    impl_->d_dsa_pm_loc      = impl_->dev_malloc<float>(size_t(kMaxAttnSlice) * kDsaNumHeads);
    impl_->d_dsa_pl_loc      = impl_->dev_malloc<float>(size_t(kMaxAttnSlice) * kDsaNumHeads);
    impl_->d_dsa_po_all      = impl_->dev_malloc<float>(size_t(impl_->cp_world) * kMaxAttnSlice * kDsaNumHeads * 512u);
    impl_->d_dsa_pm_all      = impl_->dev_malloc<float>(size_t(impl_->cp_world) * kMaxAttnSlice * kDsaNumHeads);
    impl_->d_dsa_pl_all      = impl_->dev_malloc<float>(size_t(impl_->cp_world) * kMaxAttnSlice * kDsaNumHeads);
    impl_->d_dsa_o_lat_tp    = impl_->dev_malloc<uint16_t>(size_t(kMaxMChunk) * size_t(h_loc_dsa) * 512u);
    impl_->d_dsa_ov_tp       = impl_->dev_malloc<uint16_t>(size_t(kMaxMChunk) * size_t(h_loc_dsa) * kDsaVHeadDim);
    impl_->d_dsa_ov_full     = impl_->dev_malloc<uint16_t>(size_t(kMaxMChunk) * kDsaNumHeads * kDsaVHeadDim);
    impl_->d_dsa_out_tp      = impl_->dev_malloc<uint16_t>(size_t(kMaxMChunk) * size_t(h_loc_dsa) * kDsaVHeadDim);

    impl_->d_dense_g         = impl_->dev_malloc<uint16_t>(size_t(kMaxMChunk) * size_t(inter_loc));
    impl_->d_dense_u         = impl_->dev_malloc<uint16_t>(size_t(kMaxMChunk) * size_t(inter_loc));
    impl_->d_moe_router_f32  = impl_->dev_malloc<float>(size_t(kMaxMChunk) * 2u * kNumRoutedExperts);
    impl_->d_moe_topk_ids    = impl_->dev_malloc<int32_t>(size_t(kMaxMChunk) * kTopKExperts);
    impl_->d_moe_topk_wt     = impl_->dev_malloc<float>(size_t(kMaxMChunk) * kTopKExperts);
    impl_->d_pair_tok        = impl_->dev_malloc<int32_t>(size_t(kMaxMChunk) * kTopKExperts);
    impl_->d_pair_slot       = impl_->dev_malloc<int32_t>(size_t(kMaxMChunk) * kTopKExperts);
    impl_->d_pair_local_exp  = impl_->dev_malloc<int32_t>(size_t(kMaxMChunk) * kTopKExperts);
    impl_->d_pair_wt         = impl_->dev_malloc<float>(size_t(kMaxMChunk) * kTopKExperts);
    impl_->d_exp_offsets     = impl_->dev_malloc<int32_t>(kNumRoutedExperts + 1);
    impl_->d_exp_cursor      = impl_->dev_malloc<int32_t>(kNumRoutedExperts);
    impl_->d_sorted_pair_idx = impl_->dev_malloc<int32_t>(size_t(kMaxMChunk) * kTopKExperts);
    impl_->d_x_lat           = impl_->dev_malloc<uint16_t>(size_t(kMaxMChunk) * kLatentDim);
    impl_->d_x_rot           = impl_->dev_malloc<uint16_t>(size_t(kMaxMChunk) * kLatentDim);
    impl_->d_inter_rot       = impl_->dev_malloc<uint16_t>(size_t(kMaxMChunk) * kTopKExperts * kMoeInterSize);
    impl_->d_slot_out_f32    = impl_->dev_malloc<float>(size_t(kMaxMChunk) * kTopKExperts * kLatentDim);
    impl_->d_moe_lat_f32     = impl_->dev_malloc<float>(size_t(kMaxMChunk) * kLatentDim);
    impl_->d_sh_g            = impl_->dev_malloc<uint16_t>(size_t(kMaxMChunk) * kMoeInterSize);
    impl_->d_sh_u            = impl_->dev_malloc<uint16_t>(size_t(kMaxMChunk) * kMoeInterSize);
    impl_->d_sh_act          = impl_->dev_malloc<uint16_t>(size_t(kMaxMChunk) * kMoeInterSize);
    impl_->d_sh_out          = impl_->dev_malloc<uint16_t>(size_t(kMaxMChunk) * kHiddenSize);

    const size_t n_ds_t = std::max<size_t>(1, impl_->cfg.dspark_target_layer_ids.size());
    impl_->d_dspark_aux_cat        = impl_->dev_malloc<uint16_t>(size_t(kMaxMChunk) * n_ds_t * kHiddenSize);
    impl_->d_dspark_x_head         = impl_->dev_malloc<uint16_t>(size_t(TreeSpecPlan::kMaxSlots) * kHiddenSize);
    impl_->d_dspark_me_bf16        = impl_->dev_malloc<uint16_t>(size_t(R_ds));
    impl_->d_dspark_conf_f32       = impl_->dev_malloc<float>(1);
    impl_->d_logits_tp_f32         = impl_->dev_malloc<float>(size_t(kMaxMChunk) * size_t(impl_->vocab_local));
    impl_->d_logits_gather_f32     = impl_->dev_malloc<float>(size_t(impl_->tp_size) * kMaxMChunk * size_t(impl_->vocab_local));
    impl_->d_logits_full_f32       = impl_->dev_malloc<float>(size_t(kMaxMChunk) * size_t(impl_->cfg.vocab_size));
    impl_->d_dspark_base_logits_tp = impl_->dev_malloc<float>(size_t(TreeSpecPlan::kMaxSlots) * size_t(impl_->vocab_local));
    impl_->d_dspark_step_logits_tp = impl_->dev_malloc<float>(size_t(impl_->vocab_local));
    impl_->d_dspark_step_logits    = impl_->dev_malloc<float>(size_t(impl_->cfg.vocab_size));
    impl_->d_argmax_id             = impl_->dev_malloc<int32_t>(TreeSpecPlan::kMaxSlots);
#endif

    impl_->ready = true;
}

void Ernie55CudaRuntime::shutdown() noexcept {
    if (impl_) {
        impl_->free_all();
        impl_->ready = false;
        impl_->seq_len = 0;
    }
}

bool Ernie55CudaRuntime::initialized() const noexcept { return impl_->ready; }
const Ernie55ModelConfig& Ernie55CudaRuntime::model_config() const noexcept { return impl_->cfg; }
const Ernie55Tokenizer& Ernie55CudaRuntime::tokenizer() const noexcept { return impl_->tok; }
const CudaRankMemoryLedger& Ernie55CudaRuntime::memory_ledger() const noexcept { return impl_->ledger; }
DraftMethod Ernie55CudaRuntime::active_draft_method() const noexcept { return impl_->draft_method; }
int Ernie55CudaRuntime::max_kv() const noexcept { return impl_->opt.max_kv; }
int Ernie55CudaRuntime::current_seq_len() const noexcept { return impl_->seq_len; }

void Ernie55CudaRuntime::reset_kv() {
    impl_->seq_len = 0;
    impl_->ngram_idx.reset();
    impl_->live_prefill_fresh.store(0, std::memory_order_relaxed);
#if defined(ERNIE55_ENABLE_CUDA) && ERNIE55_ENABLE_CUDA
    if (impl_->ready && impl_->tp_size > 1 && impl_->tp_rank == 0 && impl_->ctrl_fd >= 0) {
        CtrlHeader h{};
        h.op = uint32_t(CtrlOp::kResetKv);
        (void)send_exact(impl_->ctrl_fd, &h, sizeof(h));
    }
    for (const auto& L : impl_->backbone) {
        if (L.d_hca_state_kv) (void)cudaMemsetAsync(L.d_hca_state_kv, 0, size_t(kHcaCompressRatio) * kHcaHeadDim * sizeof(float), impl_->stream);
        if (L.d_hca_state_sc) (void)cudaMemsetAsync(L.d_hca_state_sc, 0, size_t(kHcaCompressRatio) * kHcaHeadDim * sizeof(float), impl_->stream);
    }
    for (uint16_t* d_ring : impl_->d_dspark_swa_ring) {
        if (d_ring) (void)cudaMemsetAsync(d_ring, 0, 256u * kHcaHeadDim * sizeof(uint16_t), impl_->stream);
    }
#endif
}

void Ernie55CudaRuntime::set_prefill_progress_callback(PrefillProgressCallback cb) {
    impl_->prefill_cb = std::move(cb);
}

size_t Ernie55CudaRuntime::live_prefill_fresh_tokens() const noexcept {
    return impl_->live_prefill_fresh.load(std::memory_order_relaxed);
}

void Ernie55CudaRuntime::prefill_tokens_chunked(
    const std::vector<int32_t>& tok_ids, int chunk_size, std::vector<float>& out_last_logits)
{
    if (!impl_->ready) throw std::runtime_error("Ernie55CudaRuntime not initialized");
    const size_t n = tok_ids.size();
    const int cs = std::clamp(chunk_size, 1, kMaxMChunk);
    const size_t dspark_tail = std::min<size_t>(n, 256u); // >= sliding_window (128), covers full 256-slot DSpark SWA ring
    if (impl_->prefill_cb) impl_->prefill_cb(n, 0, 0, 0.0);

    size_t done = 0;
    while (done < n) {
        const auto t0 = std::chrono::steady_clock::now();
        const int take = int(std::min<size_t>(size_t(cs), n - done));
        const bool last_chunk = (done + size_t(take) == n);
        const bool need_dspark_commit = impl_->has_dspark_weights && (done + size_t(take) > n - dspark_tail);
#if defined(ERNIE55_ENABLE_CUDA) && ERNIE55_ENABLE_CUDA
        if (impl_->tp_size > 1 && impl_->tp_rank == 0 && impl_->ctrl_fd >= 0) {
            CtrlHeader h{};
            h.op = uint32_t(CtrlOp::kForward);
            h.i0 = take;
            h.i1 = impl_->seq_len;
            h.flags = (last_chunk ? 1u : 0u) | (need_dspark_commit ? 2u : 0u) | 4u; // bit2=only_last
            if (!send_exact(impl_->ctrl_fd, &h, sizeof(h)) ||
                !send_exact(impl_->ctrl_fd, tok_ids.data() + done, size_t(take) * sizeof(int32_t))) {
                throw std::runtime_error("send prefill forward cmd failed");
            }
        }
#endif
        std::vector<float> chunk_logits;
        impl_->forward_backbone_local(
            tok_ids.data() + done, take, impl_->seq_len,
            last_chunk ? &chunk_logits : nullptr,
            nullptr, true, need_dspark_commit);
        if (need_dspark_commit) {
            // Commit trailing prefill slices into DSpark SWA ring (covering full 256-slot / 128-SWA window)
#if defined(ERNIE55_ENABLE_CUDA) && ERNIE55_ENABLE_CUDA
            if (impl_->tp_size > 1 && impl_->tp_rank == 0 && impl_->ctrl_fd >= 0) {
                CtrlHeader hc{};
                hc.op = uint32_t(CtrlOp::kDsparkCommit);
                hc.i0 = take;
                hc.i1 = impl_->seq_len;
                (void)send_exact(impl_->ctrl_fd, &hc, sizeof(hc));
            }
#endif
            impl_->commit_dspark_context_kv_local(take, impl_->seq_len);
        }
        impl_->ngram_idx.ingest(tok_ids.data() + done, size_t(take));
        impl_->seq_len += take;
        done += size_t(take);
        impl_->live_prefill_fresh.store(done, std::memory_order_relaxed);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (impl_->prefill_cb) impl_->prefill_cb(n, 0, done, ms);
        if (last_chunk && !chunk_logits.empty()) {
            out_last_logits = std::move(chunk_logits);
        }
    }
}

void Ernie55CudaRuntime::forward_tokens(
    const int32_t* tok_ids, int M, int32_t pos0, std::vector<float>& out_logits_MxV)
{
    if (!impl_->ready) throw std::runtime_error("Ernie55CudaRuntime not initialized");
#if defined(ERNIE55_ENABLE_CUDA) && ERNIE55_ENABLE_CUDA
    if (M > 0 && impl_->tp_size > 1 && impl_->tp_rank == 0 && impl_->ctrl_fd >= 0) {
        CtrlHeader h{};
        h.op = uint32_t(CtrlOp::kForward);
        h.i0 = M;
        h.i1 = pos0;
        h.flags = 1u | 2u; // want_logits, all rows, capture aux
        if (!send_exact(impl_->ctrl_fd, &h, sizeof(h)) ||
            !send_exact(impl_->ctrl_fd, tok_ids, size_t(M) * sizeof(int32_t))) {
            throw std::runtime_error("send forward_tokens cmd failed");
        }
    }
#endif
    impl_->forward_backbone_local(tok_ids, M, pos0, &out_logits_MxV, nullptr, false, true);
}

void Ernie55CudaRuntime::generate_stream(
    const std::vector<int32_t>& prompt_ids,
    int max_new_tokens,
    const SamplingParams& sp,
    const std::vector<int32_t>& extra_stop_ids,
    const std::atomic<bool>* cancel_flag,
    const TokenCallback& on_token,
    GenerateStats& out_stats)
{
    out_stats = GenerateStats{};
    out_stats.prompt_tokens = int(prompt_ids.size());
    out_stats.draft_used = impl_->draft_method;
    if (!impl_->ready) throw std::runtime_error("Ernie55CudaRuntime not initialized");

    const auto t_start = std::chrono::steady_clock::now();
    reset_kv();
    std::vector<float> logits;
    if (!prompt_ids.empty()) {
        prefill_tokens_chunked(prompt_ids, impl_->opt.prefill_chunk, logits);
    } else {
        logits.assign(size_t(impl_->cfg.vocab_size), 0.0f);
    }

    const auto t_first = std::chrono::steady_clock::now();
    out_stats.ttft_ms = std::chrono::duration<double, std::milli>(t_first - t_start).count();
    if (max_new_tokens <= 0) {
        out_stats.finish_reason = "length";
        return;
    }

    std::mt19937_64 rng(sp.seed);
    const int V = impl_->cfg.vocab_size;
    std::vector<uint64_t> gen_seen((size_t(V) + 63u) / 64u, 0ULL);
    std::vector<int32_t> generated_unique;
    generated_unique.reserve(size_t(std::max(1, max_new_tokens)));

    auto record_generated = [&](int32_t t) {
        if (t >= 0 && t < V) {
            const size_t w = size_t(t) >> 6;
            const uint64_t bit = 1ULL << (uint32_t(t) & 63u);
            if ((gen_seen[w] & bit) == 0ULL) {
                gen_seen[w] |= bit;
                generated_unique.push_back(t);
            }
        }
    };
    auto is_seen = [&](int32_t t) -> bool {
        if (t < 0 || t >= V) return false;
        return (gen_seen[size_t(t) >> 6] & (1ULL << (uint32_t(t) & 63u))) != 0ULL;
    };
    auto is_stop = [&](int32_t id) -> bool {
        if (impl_->tok.loaded() && impl_->tok.is_eos_token(id)) return true;
        for (int s : impl_->cfg.eos_token_ids) if (id == s) return true;
        for (int32_t s : extra_stop_ids) if (id == s) return true;
        return false;
    };

    // Sample first generated token from prefill last-token logits
    apply_generated_repetition_penalty(logits.data(), V, generated_unique, sp.repetition_penalty);
    SparseProbs first_sp;
    logits_to_sparse_probs_fast(logits.data(), V, sp.temperature, sp.top_k, sp.top_p, first_sp);
    int32_t cur_tok = sample_from_sparse_probs(first_sp, rng);
    record_generated(cur_tok);
    impl_->ngram_idx.push_token(cur_tok);
    ++out_stats.generated_tokens;

    {
        const std::string piece = impl_->tok.loaded() ? impl_->tok.decode_single(cur_tok, true) : "";
        if (on_token && !on_token(cur_tok, piece)) {
            out_stats.finish_reason = "abort";
            return;
        }
        if (is_stop(cur_tok)) {
            out_stats.finish_reason = "stop";
            return;
        }
        if (out_stats.generated_tokens >= max_new_tokens || impl_->seq_len >= impl_->opt.max_kv) {
            out_stats.finish_reason = "length";
            return;
        }
    }

    int sa_cooldown = 0;
    const int ds_B_cfg = std::clamp(impl_->opt.dspark_block_size, 1, TreeSpecPlan::kMaxSlots - 1);
    std::vector<float> verify_logits;
    std::vector<SparseProbs> verify_sparse;

    while (out_stats.generated_tokens < max_new_tokens && impl_->seq_len < impl_->opt.max_kv) {
        if (cancel_flag && cancel_flag->load(std::memory_order_relaxed)) {
            out_stats.finish_reason = "abort";
            break;
        }

        const int rem_tok = max_new_tokens - out_stats.generated_tokens;
        const int rem_kv  = impl_->opt.max_kv - impl_->seq_len;
        const int hca_safe_k = (kHcaCompressRatio - 2) - (impl_->seq_len % kHcaCompressRatio);
        const int B_max = std::min({ds_B_cfg, TreeSpecPlan::kMaxSlots - 1, rem_tok, std::max(0, rem_kv - 1)});
        const bool allow_tree = (B_max >= 4) && (hca_safe_k >= 4);

        DSparkHeadsCpu::DraftProposal prop;
        bool used_sa = false;
        if (impl_->draft_method != DraftMethod::kNone && B_max > 0) {
            int32_t sa_draft[TreeSpecPlan::kMaxSlots]{};
            int sa_k = 0;
            if (sa_cooldown == 0) {
                sa_k = impl_->ngram_idx.probe_with_cur(cur_tok, B_max, sa_draft);
            } else {
                --sa_cooldown;
            }
            if (sa_k > 0) {
                used_sa = true;
                prop.draft_tokens.assign(sa_draft, sa_draft + sa_k);
                prop.draft_sparse.resize(size_t(sa_k));
                for (int j = 0; j < sa_k; ++j) prop.draft_sparse[size_t(j)].items = {{sa_draft[j], 1.0f}};
            } else if (impl_->has_dspark_weights) {
#if defined(ERNIE55_ENABLE_CUDA) && ERNIE55_ENABLE_CUDA
                if (impl_->tp_size > 1 && impl_->tp_rank == 0 && impl_->ctrl_fd >= 0) {
                    CtrlHeader h{};
                    h.op = uint32_t(CtrlOp::kDsparkDraft);
                    h.i0 = impl_->seq_len;
                    h.i1 = cur_tok;
                    h.i2 = B_max;
                    h.i3 = allow_tree ? 1 : 0; // allow_tree
                    h.i4 = sp.top_k;
                    h.f0 = sp.temperature;
                    h.f1 = sp.top_p;
                    h.f2 = sp.repetition_penalty;
                    h.flags = (sp.draft_sample_method == DraftSampleMethod::kProbabilistic) ? 1u : 0u;
                    (void)send_exact(impl_->ctrl_fd, &h, sizeof(h));
                }
#endif
                prop = impl_->run_dspark_draft_block_local(
                    cur_tok, impl_->seq_len, B_max, sp, rng, allow_tree, &generated_unique);
            }
        }

        const int K_a = int(prop.draft_tokens.size());
        int K_b = int(prop.branch_b_tokens.size());
        if (K_b > 0 && hca_safe_k < K_a + K_b) {
            K_b = std::max(0, std::min(K_b, hca_safe_k - K_a));
            prop.branch_b_tokens.resize(size_t(K_b));
            if (K_b > 1 && int(prop.branch_b_sparse.size()) > K_b - 1) {
                prop.branch_b_sparse.resize(size_t(K_b - 1));
            } else if (K_b <= 1) {
                prop.branch_b_sparse.clear();
            }
        }
        const int root = prop.branch_b_root;
        const int b_off = 1 + K_a;
        const bool use_tree = (K_b > 0 && root >= 0 && root <= K_a &&
                               b_off + K_b <= TreeSpecPlan::kMaxSlots &&
                               (b_off + K_b - 1) <= hca_safe_k);

        std::vector<int32_t> verify_in;
        verify_in.reserve(size_t(1 + K_a + (use_tree ? K_b : 0)));
        verify_in.push_back(cur_tok);
        for (int32_t t : prop.draft_tokens) verify_in.push_back(t);
        if (use_tree) {
            for (int32_t t : prop.branch_b_tokens) verify_in.push_back(t);
        }

        const int M_ver = int(verify_in.size());
        TreeSpecPlan tree_plan;
        const TreeSpecPlan* tree_ptr = nullptr;
        if (use_tree) {
            tree_plan.clear();
            tree_plan.branch_a_len = b_off;
            tree_plan.branch_b_off = b_off;
            tree_plan.branch_b_len = K_b;
            tree_plan.branch_b_root_slot = root;
            tree_plan.mask_8x8 = TreeSpecPlan::two_branch_mask(b_off, root, b_off, K_b);
            tree_plan.tok[0] = cur_tok;
            tree_plan.pos[0] = impl_->seq_len;
            tree_plan.parent[0] = -1;
            for (int j = 0; j < K_a; ++j) {
                tree_plan.tok[1 + j] = prop.draft_tokens[size_t(j)];
                tree_plan.pos[1 + j] = impl_->seq_len + 1 + j;
                tree_plan.parent[1 + j] = int8_t(j);
            }
            for (int j = 0; j < K_b; ++j) {
                tree_plan.tok[b_off + j] = prop.branch_b_tokens[size_t(j)];
                tree_plan.pos[b_off + j] = impl_->seq_len + root + 1 + j;
                tree_plan.parent[b_off + j] = int8_t(j == 0 ? root : (b_off + j - 1));
            }
            tree_ptr = &tree_plan;
        }

        const int32_t step_pos0 = impl_->seq_len;
#if defined(ERNIE55_ENABLE_CUDA) && ERNIE55_ENABLE_CUDA
        if (impl_->tp_size > 1 && impl_->tp_rank == 0 && impl_->ctrl_fd >= 0) {
            CtrlHeader h{};
            h.op = uint32_t(CtrlOp::kForward);
            h.i0 = M_ver;
            h.i1 = step_pos0;
            h.flags = 1u | 2u | (use_tree ? 8u : 0u);
            h.tree_mask_8x8 = use_tree ? tree_plan.mask_8x8 : 0ULL;
            h.tree_pos_pack = use_tree ? tree_plan.pack_pos_offsets(step_pos0, M_ver) : 0u;
            if (!send_exact(impl_->ctrl_fd, &h, sizeof(h)) ||
                !send_exact(impl_->ctrl_fd, verify_in.data(), size_t(M_ver) * sizeof(int32_t))) {
                throw std::runtime_error("send tree verify forward cmd failed");
            }
        }
#endif
        impl_->forward_backbone_local(verify_in.data(), M_ver, step_pos0, &verify_logits, tree_ptr, false, true);

        verify_sparse.resize(size_t(M_ver));
        std::vector<int32_t> extra_rp;
        for (int r = 0; r < M_ver; ++r) {
            float* row_l = verify_logits.data() + size_t(r) * size_t(V);
            apply_generated_repetition_penalty(row_l, V, generated_unique, sp.repetition_penalty);
            extra_rp.clear();
            auto add_extra = [&](int32_t pt) {
                if (pt >= 0 && pt < V && !is_seen(pt) &&
                    std::find(extra_rp.begin(), extra_rp.end(), pt) == extra_rp.end()) {
                    extra_rp.push_back(pt);
                }
            };
            if (!use_tree || r < b_off) {
                for (int j = 0; j < r && j < K_a; ++j) add_extra(prop.draft_tokens[size_t(j)]);
            } else {
                for (int j = 0; j < root && j < K_a; ++j) add_extra(prop.draft_tokens[size_t(j)]);
                const int bj_max = r - b_off;
                for (int j = 0; j <= bj_max && j < K_b; ++j) add_extra(prop.branch_b_tokens[size_t(j)]);
            }
            if (!extra_rp.empty()) {
                apply_generated_repetition_penalty(row_l, V, extra_rp, sp.repetition_penalty);
            }
            logits_to_sparse_probs_fast(row_l, V, sp.temperature, sp.top_k, sp.top_p, verify_sparse[size_t(r)]);
        }

        std::vector<SparseProbs> sp_a(verify_sparse.begin(), verify_sparse.begin() + size_t(K_a + 1));
        auto vr = DSparkHeadsCpu::verify_speculative_from_target_sparse(prop.draft_tokens, prop.draft_sparse, sp_a, sp, rng);

        bool branch_b_won = false;
        int n_b_used = 0;
        if (use_tree && vr.n_draft_accepted == root && vr.n_draft_accepted < K_a &&
            !vr.accepted_and_bonus.empty() && vr.accepted_and_bonus.back() == prop.branch_b_tokens[0]) {
            branch_b_won = true;
            std::vector<int32_t> b_cont;
            std::vector<SparseProbs> b_sp_d;
            for (int j = 1; j < K_b; ++j) {
                b_cont.push_back(prop.branch_b_tokens[size_t(j)]);
                if (j - 1 < int(prop.branch_b_sparse.size())) b_sp_d.push_back(prop.branch_b_sparse[size_t(j - 1)]);
                else b_sp_d.push_back(SparseProbs{{{prop.branch_b_tokens[size_t(j)], 1.0f}}});
            }
            std::vector<SparseProbs> sp_b(verify_sparse.begin() + size_t(b_off),
                                          verify_sparse.begin() + size_t(b_off + K_b));
            auto vr_b = DSparkHeadsCpu::verify_speculative_from_target_sparse(b_cont, b_sp_d, sp_b, sp, rng);
            for (int32_t bt : vr_b.accepted_and_bonus) vr.accepted_and_bonus.push_back(bt);
            n_b_used = 1 + vr_b.n_draft_accepted;
#if defined(ERNIE55_ENABLE_CUDA) && ERNIE55_ENABLE_CUDA
            if (impl_->tp_size > 1 && impl_->tp_rank == 0 && impl_->ctrl_fd >= 0) {
                CtrlHeader hc{};
                hc.op = uint32_t(CtrlOp::kCompactTree);
                hc.i0 = step_pos0;
                hc.i1 = root;
                hc.i2 = b_off;
                hc.i3 = n_b_used;
                (void)send_exact(impl_->ctrl_fd, &hc, sizeof(hc));
            }
#endif
            impl_->compact_tree_branch_kv_local(step_pos0, root, b_off, n_b_used);
        }

        const int total_acc = branch_b_won ? (root + n_b_used) : vr.n_draft_accepted;
        const int n_commit  = total_acc + 1;
        if (used_sa) {
            sa_cooldown = int(impl_->ngram_idx.sa_gate_step(uint32_t(std::max(0, total_acc)), uint32_t(std::max(1, K_a))));
        }
        ++out_stats.spec_steps;
        out_stats.spec_drafted  += uint64_t(K_a + (branch_b_won ? K_b : 0));
        out_stats.spec_accepted += uint64_t(total_acc);

        if (impl_->has_dspark_weights) {
#if defined(ERNIE55_ENABLE_CUDA) && ERNIE55_ENABLE_CUDA
            if (impl_->tp_size > 1 && impl_->tp_rank == 0 && impl_->ctrl_fd >= 0) {
                CtrlHeader hc{};
                hc.op = uint32_t(CtrlOp::kDsparkCommit);
                hc.i0 = n_commit;
                hc.i1 = step_pos0;
                (void)send_exact(impl_->ctrl_fd, &hc, sizeof(hc));
            }
#endif
            impl_->commit_dspark_context_kv_local(n_commit, step_pos0);
        }
        impl_->seq_len = step_pos0 + n_commit;

        bool cont = true;
        for (size_t i = 0; i < vr.accepted_and_bonus.size(); ++i) {
            if (out_stats.generated_tokens >= max_new_tokens) {
                out_stats.finish_reason = "length";
                cont = false;
                break;
            }
            const int32_t t = vr.accepted_and_bonus[i];
            record_generated(t);
            impl_->ngram_idx.push_token(t);
            ++out_stats.generated_tokens;
            cur_tok = t;

            const std::string piece = impl_->tok.loaded() ? impl_->tok.decode_single(t, true) : "";
            if (on_token && !on_token(t, piece)) {
                out_stats.finish_reason = "abort";
                cont = false;
                break;
            }
            if (is_stop(t)) {
                out_stats.finish_reason = "stop";
                cont = false;
                break;
            }
        }
        if (!cont) break;
        if (out_stats.generated_tokens >= max_new_tokens || impl_->seq_len >= impl_->opt.max_kv) {
            out_stats.finish_reason = "length";
            break;
        }
    }

    const double dec_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t_first).count();
    out_stats.decode_ms = dec_ms;
    out_stats.decode_tok_s = (dec_ms > 0.0) ? (double(out_stats.generated_tokens) / (dec_ms * 1e-3)) : 0.0;
}

void Ernie55CudaRuntime::run_worker_loop(const std::atomic<bool>* cancel_flag) {
#if defined(ERNIE55_ENABLE_CUDA) && ERNIE55_ENABLE_CUDA
    if (impl_->tp_size > 1 && impl_->tp_rank > 0 && impl_->ctrl_fd >= 0) {
        std::mt19937_64 dummy_rng(0);
        std::vector<int32_t> tok_buf;
        std::vector<float> dummy_logits;
        while (!cancel_flag || !cancel_flag->load(std::memory_order_relaxed)) {
            CtrlHeader h{};
            if (!recv_exact(impl_->ctrl_fd, &h, sizeof(h))) break;
            const CtrlOp op = static_cast<CtrlOp>(h.op);
            if (op == CtrlOp::kShutdown) {
                break;
            } else if (op == CtrlOp::kResetKv) {
                impl_->seq_len = 0;
                impl_->ngram_idx.reset();
                for (const auto& L : impl_->backbone) {
                    if (L.d_hca_state_kv) (void)cudaMemsetAsync(L.d_hca_state_kv, 0, size_t(kHcaCompressRatio) * kHcaHeadDim * sizeof(float), impl_->stream);
                    if (L.d_hca_state_sc) (void)cudaMemsetAsync(L.d_hca_state_sc, 0, size_t(kHcaCompressRatio) * kHcaHeadDim * sizeof(float), impl_->stream);
                }
                for (uint16_t* d_ring : impl_->d_dspark_swa_ring) {
                    if (d_ring) (void)cudaMemsetAsync(d_ring, 0, 256u * kHcaHeadDim * sizeof(uint16_t), impl_->stream);
                }
            } else if (op == CtrlOp::kForward) {
                const int M = h.i0;
                const int32_t pos0 = h.i1;
                tok_buf.resize(size_t(std::max(1, M)));
                if (M > 0 && !recv_exact(impl_->ctrl_fd, tok_buf.data(), size_t(M) * sizeof(int32_t))) break;
                TreeSpecPlan tplan;
                const TreeSpecPlan* tptr = nullptr;
                if ((h.flags & 8u) != 0u && M <= TreeSpecPlan::kMaxSlots) {
                    tplan.clear();
                    tplan.mask_8x8 = h.tree_mask_8x8;
                    for (int i = 0; i < M; ++i) {
                        tplan.pos[size_t(i)] = pos0 + int32_t((h.tree_pos_pack >> (i * 4)) & 0xFu);
                        tplan.tok[size_t(i)] = tok_buf[size_t(i)];
                    }
                    tptr = &tplan;
                }
                const bool want_logits = (h.flags & 1u) != 0u;
                const bool cap_aux     = (h.flags & 2u) != 0u;
                const bool only_last   = (h.flags & 4u) != 0u;
                impl_->forward_backbone_local(
                    tok_buf.data(), M, pos0,
                    want_logits ? &dummy_logits : nullptr,
                    tptr, only_last, cap_aux);
                impl_->seq_len = std::max(impl_->seq_len, pos0 + M);
            } else if (op == CtrlOp::kDsparkDraft) {
                SamplingParams sp;
                sp.temperature = h.f0;
                sp.top_p = h.f1;
                sp.repetition_penalty = h.f2;
                sp.top_k = h.i4;
                sp.draft_sample_method = (h.flags & 1u) ? DraftSampleMethod::kProbabilistic : DraftSampleMethod::kGreedy;
                (void)impl_->run_dspark_draft_block_local(
                    h.i1, h.i0, h.i2, sp, dummy_rng, h.i3 != 0, nullptr);
            } else if (op == CtrlOp::kDsparkCommit) {
                impl_->commit_dspark_context_kv_local(h.i0, h.i1);
                impl_->seq_len = h.i1 + h.i0;
            } else if (op == CtrlOp::kCompactTree) {
                impl_->compact_tree_branch_kv_local(h.i0, h.i1, h.i2, h.i3);
            }
        }
        return;
    }
#endif
    while (!cancel_flag || !cancel_flag->load(std::memory_order_relaxed)) {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
}

JsonValue Ernie55CudaRuntime::metrics_json() const {
    JsonValue j = JsonValue::make_object();
    j.set("engine", JsonValue::make_string("ernie55-flash-preview-cuda-spark"));
    j.set("version", JsonValue::make_string("v1.0.0-cuda-sm120-sm121a-tp2"));
    j.set("quant", JsonValue::make_string("WHT128-HLUT4"));
    j.set("host_simd", JsonValue::make_string(host_simd_arch_name()));
    j.set("tp_size", JsonValue::make_int(impl_->tp_size));
    j.set("rank", JsonValue::make_int(impl_->ledger.rank));
    j.set("uma_direct", JsonValue::make_bool(impl_->ledger.uma_direct));
    j.set("has_dspark", JsonValue::make_bool(impl_->has_dspark_weights));
    j.set("router_perm_present", JsonValue::make_bool(impl_->router_perm_present));
    j.set("max_kv", JsonValue::make_int(impl_->opt.max_kv));
    j.set("seq_len", JsonValue::make_int(impl_->seq_len));
    j.set("prefill_chunk", JsonValue::make_int(impl_->opt.prefill_chunk));
    j.set("spine_gib", JsonValue::make_double(double(impl_->ledger.spine_bytes) / double(1ULL << 30)));
    j.set("moe_hlut4_gib", JsonValue::make_double(double(impl_->ledger.moe_hlut4_bytes) / double(1ULL << 30)));
    j.set("kv_bf16_gib", JsonValue::make_double(double(impl_->ledger.kv_bf16_bytes) / double(1ULL << 30)));
    j.set("rope_scratch_gib", JsonValue::make_double(double(impl_->ledger.rope_scratch_bytes) / double(1ULL << 30)));
    j.set("total_rank_gib", JsonValue::make_double(double(impl_->ledger.total_bytes) / double(1ULL << 30)));
    j.set("tree_max_slots", JsonValue::make_int(TreeSpecPlan::kMaxSlots));
    return j;
}

}  // namespace ernie55
