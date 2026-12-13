// SPDX-License-Identifier: Apache-2.0
#pragma once
// Pure-C++17 / Blackwell CUDA (sm_120 & sm_121a) TP2+EP2+CP2 Runtime for ERNIE-5.5-Flash-Preview
// Strictly INV-CS-02 Wave-17 WHT128-HLUT4 (4.125 bpw) + Cut W17.5 M=8 + Suite 64 1M RoPE.

#include "ernie55_config.hpp"
#include "ernie55_dspark.hpp"
#include "ernie55_ngram_lookahead.hpp"
#include "ernie55_tokenizer.hpp"
#include "ernie55_tree_spec.hpp"
#include "safetensors_direct.hpp"

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace ernie55 {

struct Ernie55CudaRuntimeOptions {
    std::string weight_root   = "./checkpoints/active";
    int  max_kv               = kMaxPositionEmbeddings; // 1,048,576
    int  prefill_chunk        = 2048;
    int  tp_size              = 2;    // 2 (TP2+EP2+CP2) or 1 (single-rank 1x RTX 5090 / 1x DGX Spark)
    int  rank                 = 0;
    int  device_id            = 0;
    std::string master_addr   = "127.0.0.1";
    int  master_port          = 29552;
    UmaDirectMode uma_direct  = UmaDirectMode::kAuto;
    int  dspark_block_size    = 5;
    float dspark_conf_tau     = 0.0f;
    bool enable_flashindexer  = true;
    std::string draft_mode    = "auto"; // "auto", "dspark", "none"
};

struct CudaRankMemoryLedger {
    uint64_t spine_bytes        = 0;
    uint64_t moe_hlut4_bytes    = 0;
    uint64_t kv_bf16_bytes      = 0;
    uint64_t rope_scratch_bytes = 0;
    uint64_t total_bytes        = 0;
    bool     uma_direct         = false;
    int      rank               = 0;
    int      tp_size            = 2;
};

struct GenerateStats {
    int    prompt_tokens        = 0;
    int    cached_prefix_tokens = 0;
    int    generated_tokens     = 0;
    double ttft_ms              = 0.0;
    double decode_ms            = 0.0;
    double decode_tok_s         = 0.0;
    uint64_t spec_steps         = 0;
    uint64_t spec_drafted       = 0;
    uint64_t spec_accepted      = 0;
    DraftMethod draft_used      = DraftMethod::kNone;
    std::string finish_reason   = "stop";
};

using TokenCallback = std::function<bool(int32_t tok_id, const std::string& piece)>;
using PrefillProgressCallback = std::function<void(size_t prompt_total, size_t cached_prefix, size_t fresh_done, double chunk_ms)>;

// Compute exact per-rank Wave-17 TP2+EP2+CP2 memory ledger (static model & KV geometry)
CudaRankMemoryLedger estimate_wave17_rank_ledger(int tp_size, int max_kv, bool uma_direct) noexcept;

class Ernie55CudaRuntime {
public:
    Ernie55CudaRuntime();
    ~Ernie55CudaRuntime();
    Ernie55CudaRuntime(const Ernie55CudaRuntime&) = delete;
    Ernie55CudaRuntime& operator=(const Ernie55CudaRuntime&) = delete;

    void init(const Ernie55CudaRuntimeOptions& opt);
    void shutdown() noexcept;

    bool initialized() const noexcept;
    const Ernie55ModelConfig& model_config() const noexcept;
    const Ernie55Tokenizer& tokenizer() const noexcept;
    const CudaRankMemoryLedger& memory_ledger() const noexcept;
    DraftMethod active_draft_method() const noexcept;
    int max_kv() const noexcept;
    int current_seq_len() const noexcept;

    void reset_kv();
    void set_prefill_progress_callback(PrefillProgressCallback cb);
    size_t live_prefill_fresh_tokens() const noexcept;

    void prefill_tokens_chunked(const std::vector<int32_t>& tok_ids, int chunk_size,
                                std::vector<float>& out_last_logits);
    void forward_tokens(const int32_t* tok_ids, int M, int32_t pos0,
                        std::vector<float>& out_logits_MxV);

    void generate_stream(
        const std::vector<int32_t>& prompt_ids,
        int max_new_tokens,
        const SamplingParams& sp,
        const std::vector<int32_t>& extra_stop_ids,
        const std::atomic<bool>* cancel_flag,
        const TokenCallback& on_token,
        GenerateStats& out_stats);

    // Worker-rank loop (Rank 1..tp_size-1) driven over NCCL/TCP control channel from Rank 0
    void run_worker_loop(const std::atomic<bool>* cancel_flag);

    JsonValue metrics_json() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace ernie55
