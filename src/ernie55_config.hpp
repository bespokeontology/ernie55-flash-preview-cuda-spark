// SPDX-License-Identifier: Apache-2.0
#pragma once
// Pure-C++17 Wave-17 ERNIE-5.5-Flash-Preview Architectural Constants, HLUT4 Tile Geometry,
// FP64->FP32 RoPE Builders (Suite 64), and Reference Math Primitives.
// Strictly locked to Wave-17 WHT128-HLUT4 (INV-CS-02).

#include "ernie55_json.hpp"
#include "platform_simd.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace ernie55 {

// ---- Exact Wave-17 ERNIE-5.5-Flash-Preview Constants ----
inline constexpr int kHiddenSize              = 4096;
inline constexpr int kNumHiddenLayers         = 43;       // L00..L42
inline constexpr int kNumDsparkLayers         = 3;        // L43..L45 (model.mtp.0..2)
inline constexpr int kTotalLayersWithDspark   = 46;       // 43 backbone + 3 DSpark
inline constexpr int kFirstKDenseReplace      = 1;        // L00 dense FFN; L01..L45 MoE
inline constexpr int kNumMoeBackboneLayers    = 42;       // L01..L42
inline constexpr int kNumMoeTotalWithDspark   = 45;       // L01..L45
inline constexpr int kDenseInterSize          = 14336;    // L00 dense SiTU-GLU MLP
inline constexpr int kVocabSize               = 201216;
inline constexpr int kMaxPositionEmbeddings   = 1048576;  // 1M context
inline constexpr int kFlashIndexerTopKHeads   = 8;
inline constexpr int kDsparkSwaRingSize       = 256;
inline constexpr int kDsparkNoiseTokenIdDef   = 1024;
inline constexpr int kDsparkBlockSizeDef      = 7;
inline constexpr int kDsparkMarkovRankDef     = 256;

// ---- mHC Manifold-Constrained Hyper-Connections ----
inline constexpr int   kHcMult                = 4;
inline constexpr int   kHcMult2               = kHcMult * kHcMult;            // 16
inline constexpr int   kHcMult3               = kHcMult * (2 + kHcMult);      // 24
inline constexpr int   kHcDim                 = kHcMult * kHiddenSize;        // 16384
inline constexpr int   kHcSinkhornIters       = 20;
inline constexpr float kHcEps                 = 1e-6f;
inline constexpr float kHcPostAlpha           = 2.0f;
inline constexpr float kRmsNormEps            = 1e-6f;

// ---- Hybrid Attention: 37 HCA + 6 Backbone mqa_dsa + 3 DSpark SWA ----
inline constexpr int   kHcaNumHeads           = 64;
inline constexpr int   kHcaHeadDim            = 512;
inline constexpr int   kHcaNopeHeadDim        = 448;
inline constexpr int   kHcaRopeHeadDim        = 64;
inline constexpr int   kHcaQLoraRank          = 1024;
inline constexpr int   kHcaKvLoraRank         = 512;
inline constexpr int   kHcaOGroups            = 8;
inline constexpr int   kHcaOLoraRank          = 1024;
inline constexpr int   kHcaCompressRatio      = 128;
inline constexpr int   kSlidingWindow         = 128;
inline constexpr double kHcaCompressRopeTheta = 160000.0;
inline constexpr double kHcaYarnFactor        = 16.0;
inline constexpr int   kHcaYarnOrigMaxPos     = 65536;
inline constexpr double kHcaYarnBetaFast      = 32.0;
inline constexpr double kHcaYarnBetaSlow      = 1.0;

// ---- mqa_dsa (MLA + Lightning Indexer DSA) ----
inline constexpr int   kDsaNumHeads           = 64;
inline constexpr int   kDsaQLoraRank          = 1024;
inline constexpr int   kDsaKvLoraRank         = 512;
inline constexpr int   kDsaQkNopeHeadDim      = 192;
inline constexpr int   kDsaQkRopeHeadDim      = 64;
inline constexpr int   kDsaQkHeadDim          = 256;
inline constexpr int   kDsaVHeadDim           = 256;
inline constexpr int   kDsaIndexNumHeads      = 64;
inline constexpr int   kDsaIndexHeadDim       = 128;
inline constexpr int   kDsaIndexTopK          = 2048;
inline constexpr double kDsaRopeTheta         = 8000000.0;
inline constexpr int   kVhaRank               = 16;

// ---- Latent MoE (SiTU-GLU) ----
inline constexpr int   kNumRoutedExperts      = 512;
inline constexpr int   kTopKExperts           = 10;
inline constexpr int   kNumSharedExperts      = 1;
inline constexpr int   kMoeLatentSize         = 2048;
inline constexpr int   kLatentDim             = kMoeLatentSize;
inline constexpr int   kMoeInterSize          = 2048;
inline constexpr int   kTotalBackboneExperts  = kNumMoeBackboneLayers * kNumRoutedExperts; // 21,504
inline constexpr int   kTotalExpertsWithDspark= kNumMoeTotalWithDspark * kNumRoutedExperts; // 23,040
inline constexpr float kSituBeta              = 4.0f;
inline constexpr float kSituLinearBeta        = 25.0f;

// ---- Wave-17 WHT128-HLUT4 Tile & Shard Geometry (4.125 bpw) ----
inline constexpr int      kWhtBlock             = 128;
inline constexpr float    kInvSqrt128           = 0.08838834764831844655f;
inline constexpr int      kTileDim              = 32;
inline constexpr int      kHlut4TileBytes       = 528;     // 512 B q_nib4[128] + 16 B scales_f16[8]
inline constexpr size_t   kExpProjTiles         = (kMoeInterSize / 32) * (kMoeLatentSize / 32); // 4,096
inline constexpr uint64_t kHlut4ProjBytes       = kExpProjTiles * uint64_t(kHlut4TileBytes);    // 2,162,688 B
inline constexpr uint64_t kHlut4ExpertBytes     = 3ULL * kHlut4ProjBytes;                       // 6,488,064 B
inline constexpr uint64_t kHlut4LayerFileBytes  = 4096ULL + uint64_t(kNumRoutedExperts) * kHlut4ExpertBytes; // 3,321,892,864 B

static_assert(kHlut4ExpertBytes == 6'488'064ULL, "Wave-17 HLUT4 expert must be 6,488,064 B");
static_assert(kHlut4LayerFileBytes == 3'321'892'864ULL, "Wave-17 HLUT4 layer file must be 3,321,892,864 B");

inline constexpr uint32_t kErnie55Hlut4ShardMagic   = 0x34483545u; // 'E5H4'
inline constexpr uint32_t kErnie55Hlut4ShardVersion = 1u;

struct alignas(16) Hlut4Tile32x32 {
    uint32_t q_nib4[128];    // 512 B: 4-bit signed nibble [sign<<3 | mag(0..7)], 4 words/row (8 cols/word)
    uint16_t scales_f16[8];  // 16 B: FP16 RMS scale per 4x32 = 128-weight group
};
static_assert(sizeof(Hlut4Tile32x32) == kHlut4TileBytes, "Hlut4Tile32x32 must be 528 B");
static_assert(alignof(Hlut4Tile32x32) == 16, "Hlut4Tile32x32 alignment must be 16 B");

struct alignas(4096) Ernie55Hlut4LayerHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t layer_idx;
    uint32_t num_experts;
    uint32_t latent_dim;
    uint32_t moe_inter_dim;
    uint32_t tiles_per_proj;
    uint32_t ldlq_used;
    uint64_t signs_in[kLatentDim / 64];
    uint64_t signs_inter[kMoeInterSize / 64];
    double   avg_sqnr_db;
    double   hessian_cond_in;
    double   hessian_cond_inter;
    double   rarebal_lambda;
    uint32_t header_crc32c;
    uint32_t payload_crc32c;
    uint8_t  pad[4096 - (8 * 4 + 64 * 8 + 4 * 8 + 2 * 4)];
};
static_assert(sizeof(Ernie55Hlut4LayerHeader) == 4096, "Ernie55Hlut4LayerHeader must be 4096 B");

inline constexpr std::array<int, kTotalLayersWithDspark> kDefaultCompressRatios = {
    128, 128, 128, 128, 128, 128, 128, -2,
    128, 128, 128, 128, 128, 128, -2,
    128, 128, 128, 128, 128, 128, -2,
    128, 128, 128, 128, 128, 128, -2,
    128, 128, 128, 128, 128, 128, -2,
    128, 128, 128, 128, 128, 128, -2,
    128, 128, 128
};

struct Ernie55ModelConfig {
    std::string model_type = "ernie5_5_moe";
    int vocab_size = kVocabSize;
    int hidden_size = kHiddenSize;
    int num_hidden_layers = kNumHiddenLayers;
    int first_k_dense_replace = kFirstKDenseReplace;
    int intermediate_size = kDenseInterSize;
    int moe_latent_size = kMoeLatentSize;
    int moe_intermediate_size = kMoeInterSize;
    int n_routed_experts = kNumRoutedExperts;
    int num_experts_per_tok = kTopKExperts;
    int n_shared_experts = kNumSharedExperts;
    int hc_mult = kHcMult;
    int hc_sinkhorn_iters = kHcSinkhornIters;
    float hc_eps = kHcEps;
    float rms_norm_eps = kRmsNormEps;
    float situ_beta = kSituBeta;
    float situ_linear_beta = kSituLinearBeta;
    int sliding_window = kSlidingWindow;
    int index_topk = kDsaIndexTopK;
    int max_position_embeddings = kMaxPositionEmbeddings;
    int bos_token_id = 1;
    int pad_token_id = 0;
    std::vector<int> eos_token_ids = {2, 8};
    double rope_theta = kDsaRopeTheta;
    double compress_rope_theta = kHcaCompressRopeTheta;
    double yarn_factor = kHcaYarnFactor;
    int yarn_orig_max_pos = kHcaYarnOrigMaxPos;
    double yarn_beta_fast = kHcaYarnBetaFast;
    double yarn_beta_slow = kHcaYarnBetaSlow;
    std::vector<int> compress_ratios{kDefaultCompressRatios.begin(), kDefaultCompressRatios.end()};
    std::vector<int> dspark_target_layer_ids = {40, 41, 42};
    int  dspark_noise_token_id = kDsparkNoiseTokenIdDef;
    int  dspark_markov_rank    = kDsparkMarkovRankDef;
    int  dspark_block_size     = kDsparkBlockSizeDef;
    bool enable_confidence_head = true;
    bool enable_flashindexer    = true;

    bool has_bundled_dspark() const noexcept {
        return !dspark_target_layer_ids.empty() && num_hidden_layers > int(dspark_target_layer_ids.size());
    }
    int num_dspark_layers() const noexcept {
        return has_bundled_dspark() ? int(dspark_target_layer_ids.size()) : 0;
    }
    bool is_dsa_layer(int l) const noexcept {
        return l >= 0 && l < int(compress_ratios.size()) && compress_ratios[size_t(l)] <= 0;
    }

    static Ernie55ModelConfig load_json(const std::string& path) {
        std::ifstream ifs(path);
        if (!ifs) throw std::runtime_error("Cannot open config.json: " + path);
        std::ostringstream ss;
        ss << ifs.rdbuf();
        JsonValue root = JsonParser::parse(ss.str());
        Ernie55ModelConfig c;
        if (root.has("model_type")) c.model_type = root.get("model_type").as_string();
        if (root.has("vocab_size")) c.vocab_size = int(root.get("vocab_size").as_int());
        if (root.has("hidden_size")) c.hidden_size = int(root.get("hidden_size").as_int());
        if (root.has("num_hidden_layers")) c.num_hidden_layers = int(root.get("num_hidden_layers").as_int());
        if (root.has("first_k_dense_replace")) c.first_k_dense_replace = int(root.get("first_k_dense_replace").as_int());
        if (root.has("intermediate_size")) c.intermediate_size = int(root.get("intermediate_size").as_int());
        if (root.has("moe_latent_size")) c.moe_latent_size = int(root.get("moe_latent_size").as_int());
        if (root.has("moe_intermediate_size")) c.moe_intermediate_size = int(root.get("moe_intermediate_size").as_int());
        if (root.has("n_routed_experts")) c.n_routed_experts = int(root.get("n_routed_experts").as_int());
        if (root.has("num_experts_per_tok")) c.num_experts_per_tok = int(root.get("num_experts_per_tok").as_int());
        if (root.has("n_shared_experts")) c.n_shared_experts = int(root.get("n_shared_experts").as_int());
        if (root.has("hc_mult")) c.hc_mult = int(root.get("hc_mult").as_int());
        if (root.has("hc_sinkhorn_iters")) c.hc_sinkhorn_iters = int(root.get("hc_sinkhorn_iters").as_int());
        if (root.has("hc_eps")) c.hc_eps = float(root.get("hc_eps").as_double());
        if (root.has("rms_norm_eps")) c.rms_norm_eps = float(root.get("rms_norm_eps").as_double());
        if (root.has("activation_situ_beta")) c.situ_beta = float(root.get("activation_situ_beta").as_double());
        if (root.has("activation_situ_linear_beta")) c.situ_linear_beta = float(root.get("activation_situ_linear_beta").as_double());
        if (root.has("sliding_window")) c.sliding_window = int(root.get("sliding_window").as_int());
        if (root.has("index_topk")) c.index_topk = int(root.get("index_topk").as_int());
        if (root.has("max_position_embeddings")) c.max_position_embeddings = int(root.get("max_position_embeddings").as_int());
        if (root.has("bos_token_id")) c.bos_token_id = int(root.get("bos_token_id").as_int());
        if (root.has("pad_token_id")) c.pad_token_id = int(root.get("pad_token_id").as_int());
        if (root.has("rope_theta")) c.rope_theta = root.get("rope_theta").as_double();
        if (root.has("compress_rope_theta")) c.compress_rope_theta = root.get("compress_rope_theta").as_double();
        if (root.has("rope_scaling") && root.get("rope_scaling").is_object()) {
            const auto& rs = root.get("rope_scaling");
            if (rs.has("factor")) c.yarn_factor = rs.get("factor").as_double();
            if (rs.has("original_max_position_embeddings")) c.yarn_orig_max_pos = int(rs.get("original_max_position_embeddings").as_int());
            if (rs.has("beta_fast")) c.yarn_beta_fast = rs.get("beta_fast").as_double();
            if (rs.has("beta_slow")) c.yarn_beta_slow = rs.get("beta_slow").as_double();
        }
        if (root.has("compress_ratios") && root.get("compress_ratios").is_array()) {
            c.compress_ratios.clear();
            for (const auto& v : root.get("compress_ratios").arr_val) c.compress_ratios.push_back(int(v.as_int()));
        }
        if (root.has("dspark_target_layer_ids") && root.get("dspark_target_layer_ids").is_array()) {
            c.dspark_target_layer_ids.clear();
            for (const auto& v : root.get("dspark_target_layer_ids").arr_val) c.dspark_target_layer_ids.push_back(int(v.as_int()));
        }
        if (root.has("dspark_noise_token_id")) c.dspark_noise_token_id = int(root.get("dspark_noise_token_id").as_int());
        if (root.has("dspark_markov_rank")) c.dspark_markov_rank = int(root.get("dspark_markov_rank").as_int());
        if (root.has("dspark_block_size")) c.dspark_block_size = int(root.get("dspark_block_size").as_int());
        if (root.has("enable_confidence_head")) c.enable_confidence_head = root.get("enable_confidence_head").as_bool();
        if (root.has("enable_flashindexer")) c.enable_flashindexer = root.get("enable_flashindexer").as_bool();
        return c;
    }

    void validate_compat() const {
        if (model_type != "ernie5_5_moe") throw std::runtime_error("Unsupported model_type: " + model_type);
        if (hidden_size != kHiddenSize) throw std::runtime_error("hidden_size mismatch");
        if (moe_latent_size != kMoeLatentSize || moe_intermediate_size != kMoeInterSize)
            throw std::runtime_error("MoE latent/inter size mismatch");
        if (n_routed_experts != kNumRoutedExperts || num_experts_per_tok != kTopKExperts)
            throw std::runtime_error("MoE expert count/topk mismatch");
        if (hc_mult != kHcMult) throw std::runtime_error("mHC hc_mult mismatch");
    }
};

// ---- Scalar Conversions & Reference Primitives ----
inline uint16_t f32_to_bf16_rne(float x) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return uint16_t((u >> 16) | 0x0040u);
    u += 0x00007FFFu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}

inline float bf16_to_f32(uint16_t b) noexcept {
    uint32_t u = uint32_t(b) << 16;
    float x = 0.0f;
    std::memcpy(&x, &u, 4);
    return x;
}

inline uint16_t f32_to_fp16_rne(float x) noexcept {
    uint32_t f = 0;
    std::memcpy(&f, &x, 4);
    const uint32_t sign = (f >> 16) & 0x8000u;
    int32_t exp = int32_t((f >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = f & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return uint16_t(sign);
        mant |= 0x00800000u;
        const int shift = 14 - exp;
        const uint32_t half_bit = 1u << (shift - 1);
        const uint32_t mask = (1u << shift) - 1u;
        uint32_t h = mant >> shift;
        if ((mant & mask) > half_bit || ((mant & mask) == half_bit && (h & 1u))) ++h;
        return uint16_t(sign | h);
    }
    if (exp >= 31) return uint16_t(sign | 0x7BFFu);
    uint32_t h = uint32_t(exp << 10) | (mant >> 13);
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) {
        ++h;
        if ((h & 0x7C00u) == 0x7C00u) return uint16_t(sign | 0x7BFFu);
    }
    return uint16_t(sign | h);
}

inline float fp16_to_f32(uint16_t h) noexcept {
    const uint32_t sgn = uint32_t(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t man = h & 0x03FFu;
    uint32_t u = 0;
    if (exp == 0u) {
        if (man == 0u) u = sgn;
        else {
            uint32_t m = man, e = 113u;
            while ((m & 0x0400u) == 0u) { m <<= 1; --e; }
            u = sgn | (e << 23) | ((m & 0x03FFu) << 13);
        }
    } else if (exp == 31u) {
        u = sgn | 0x7F800000u | (man << 13);
    } else {
        u = sgn | ((exp + 112u) << 23) | (man << 13);
    }
    float x = 0.0f;
    std::memcpy(&x, &u, 4);
    return x;
}

inline float ernie55_situ_glu(float g, float u,
                              float beta = kSituBeta,
                              float linear_beta = kSituLinearBeta) noexcept {
    const float sig = 1.0f / (1.0f + std::exp(-g));
    const float gate = beta * std::tanh(g / beta) * sig;
    const float up = (linear_beta > 0.0f) ? (linear_beta * std::tanh(u / linear_beta)) : u;
    return gate * up;
}

inline float ernie55_multimax_scalar(float x, const float r[4], const float t[4]) noexcept {
    if (std::isinf(x) && x < 0.0f) return x;
    auto relu = [](float v) noexcept -> float { return (v <= 0.0f) ? 0.0f : v; };
    const float a = relu(r[0] - x);
    const float b = relu(x - r[1]);
    const float c = relu(r[2] - x);
    const float d = relu(x - r[3]);
    float y = x + t[0] * a;
    y = y + t[1] * b;
    y = y + t[2] * (c * c);
    y = y + t[3] * (d * d);
    return y;
}

inline void wht128_block(float* v, const uint64_t* signs_2u64) noexcept {
    if (signs_2u64 != nullptr) {
        const uint64_t s0 = signs_2u64[0], s1 = signs_2u64[1];
        for (int i = 0; i < 64; ++i) if ((s0 >> i) & 1ULL) v[i] = -v[i];
        for (int i = 0; i < 64; ++i) if ((s1 >> i) & 1ULL) v[64 + i] = -v[64 + i];
    }
    for (int len = 1; len < 128; len <<= 1) {
        const int step = len << 1;
        for (int base = 0; base < 128; base += step) {
            for (int j = 0; j < len; ++j) {
                const float a = v[base + j];
                const float b = v[base + j + len];
                v[base + j] = a + b;
                v[base + j + len] = a - b;
            }
        }
    }
    for (int i = 0; i < 128; ++i) v[i] *= kInvSqrt128;
}

inline std::vector<uint64_t> make_wht_signs(int K, uint64_t seed) {
    const int nblk = K / kWhtBlock;
    std::vector<uint64_t> s(size_t(nblk) * 2u, 0ULL);
    uint64_t st = seed;
    auto splitmix64 = [&]() -> uint64_t {
        uint64_t z = (st += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    };
    for (size_t i = 0; i < s.size(); ++i) s[i] = splitmix64();
    return s;
}

struct LloydMax16Solution {
    std::array<double, 8> levels{};
    std::array<double, 7> thresholds{};
    double mse = 0.0;
};

inline const LloydMax16Solution& hlut4_lloyd_max() {
    static const LloydMax16Solution sol = []() {
        auto gpdf = [](double x) noexcept -> double {
            static const double kInvSqrt2Pi = 1.0 / std::sqrt(2.0 * std::acos(-1.0));
            return kInvSqrt2Pi * std::exp(-0.5 * x * x);
        };
        auto gcdf = [](double x) noexcept -> double { return 0.5 * std::erfc(-x / std::sqrt(2.0)); };
        auto pos_q = [&](double p) noexcept -> double {
            const double target = 0.5 * (1.0 + p);
            double lo = 0.0, hi = 1.0;
            while (gcdf(hi) < target) hi *= 2.0;
            for (int it = 0; it < 256; ++it) {
                double mid = 0.5 * (lo + hi);
                if (gcdf(mid) < target) lo = mid; else hi = mid;
                if (hi - lo <= 1e-15) break;
            }
            return 0.5 * (lo + hi);
        };
        LloydMax16Solution s;
        for (int i = 0; i < 8; ++i) s.levels[size_t(i)] = pos_q((double(i) + 0.5) / 8.0);
        for (int it = 0; it < 4000; ++it) {
            for (int i = 0; i < 7; ++i) s.thresholds[size_t(i)] = 0.5 * (s.levels[size_t(i)] + s.levels[size_t(i + 1)]);
            double max_delta = 0.0;
            for (int i = 0; i < 8; ++i) {
                const double a = (i == 0) ? 0.0 : s.thresholds[size_t(i - 1)];
                const bool inf_b = (i == 7);
                const double b = inf_b ? 1e308 : s.thresholds[size_t(i)];
                const double pb = inf_b ? 1.0 : gcdf(b);
                const double fb = inf_b ? 0.0 : gpdf(b);
                const double pa = gcdf(a);
                const double fa = gpdf(a);
                const double mass = 2.0 * (pb - pa);
                const double first = 2.0 * (fa - fb);
                const double c = (mass > 1e-30) ? (first / mass) : s.levels[size_t(i)];
                max_delta = std::max(max_delta, std::abs(c - s.levels[size_t(i)]));
                s.levels[size_t(i)] = c;
            }
            if (max_delta <= 1e-13) break;
        }
        for (int i = 0; i < 7; ++i) s.thresholds[size_t(i)] = 0.5 * (s.levels[size_t(i)] + s.levels[size_t(i + 1)]);
        double sq = 0.0;
        for (int i = 0; i < 8; ++i) {
            const double a = (i == 0) ? 0.0 : s.thresholds[size_t(i - 1)];
            const bool inf_b = (i == 7);
            const double b = inf_b ? 1e308 : s.thresholds[size_t(i)];
            const double pb = inf_b ? 1.0 : gcdf(b);
            const double pa = gcdf(a);
            const double mass = 2.0 * (pb - pa);
            sq += mass * s.levels[size_t(i)] * s.levels[size_t(i)];
        }
        s.mse = 1.0 - sq;
        return s;
    }();
    return sol;
}

inline std::array<float, 16> hlut4_lut16_f32() noexcept {
    const auto& s = hlut4_lloyd_max();
    std::array<float, 16> lut{};
    for (int i = 0; i < 8; ++i) {
        lut[size_t(i)]     = float(s.levels[size_t(i)]);
        lut[size_t(8 + i)] = -float(s.levels[size_t(i)]);
    }
    return lut;
}

inline uint32_t hlut4_quant_mag(double z, const LloydMax16Solution& sol) noexcept {
    if (z >= sol.thresholds[3]) {
        if (z >= sol.thresholds[5]) return (z >= sol.thresholds[6]) ? 7u : 6u;
        return (z >= sol.thresholds[4]) ? 5u : 4u;
    } else {
        if (z >= sol.thresholds[1]) return (z >= sol.thresholds[2]) ? 3u : 2u;
        return (z >= sol.thresholds[0]) ? 1u : 0u;
    }
}

inline void hlut4_set_nibble(Hlut4Tile32x32& tile, int r, int c, uint32_t mag, uint32_t sign) noexcept {
    const int widx = r * 4 + (c >> 3);
    const int sh = (c & 7) * 4;
    const uint32_t nib = ((sign & 1u) << 3) | (mag & 7u);
    tile.q_nib4[widx] = (tile.q_nib4[widx] & ~(0xFu << sh)) | (nib << sh);
}

inline float hlut4_dequant_elem(const Hlut4Tile32x32& tile, int r, int c, const float lut16[16]) noexcept {
    const uint32_t nib = (tile.q_nib4[r * 4 + (c >> 3)] >> ((c & 7) * 4)) & 0xFu;
    const float s = fp16_to_f32(tile.scales_f16[r >> 2]);
    return lut16[nib] * s;
}

// ---- Suite 64 FP64->FP32 RoPE Inv-Freq Builders ----
inline std::vector<double> compute_dsa_inv_freq_f64(int rope_dim = kDsaQkRopeHeadDim,
                                                    double theta = kDsaRopeTheta) {
    const int half = rope_dim / 2;
    std::vector<double> inv(size_t(half), 0.0);
    for (int i = 0; i < half; ++i) {
        inv[size_t(i)] = 1.0 / std::pow(theta, double(2 * i) / double(rope_dim));
    }
    return inv;
}

inline std::vector<double> compute_hca_yarn_inv_freq_f64(
    int rope_dim = kHcaRopeHeadDim,
    double theta = kHcaCompressRopeTheta,
    double factor = kHcaYarnFactor,
    int orig_max_pos = kHcaYarnOrigMaxPos,
    double beta_fast = kHcaYarnBetaFast,
    double beta_slow = kHcaYarnBetaSlow)
{
    const int half = rope_dim / 2;
    constexpr double kTwoPi = 6.283185307179586476925286766559;
    auto find_corr_dim = [&](double num_rot) -> double {
        return double(rope_dim) * std::log(double(orig_max_pos) / (num_rot * kTwoPi)) / (2.0 * std::log(theta));
    };
    double low = std::floor(find_corr_dim(beta_fast));
    double high = std::ceil(find_corr_dim(beta_slow));
    low = std::max(low, 0.0);
    high = std::min(high, double(rope_dim - 1));
    if (std::abs(low - high) < 1e-6) high += 0.001;

    std::vector<double> inv(size_t(half), 0.0);
    for (int i = 0; i < half; ++i) {
        const double pos_freq = std::pow(theta, double(2 * i) / double(rope_dim));
        const double inv_extrap = 1.0 / pos_freq;
        const double inv_interp = 1.0 / (factor * pos_freq);
        double ramp = (double(i) - low) / (high - low);
        ramp = std::max(0.0, std::min(1.0, ramp));
        const double extrap_mask = 1.0 - ramp;
        inv[size_t(i)] = inv_interp * (1.0 - extrap_mask) + inv_extrap * extrap_mask;
    }
    return inv;
}

struct Rope2DTableHost {
    std::vector<float> cos_hi; // [1024, 32]
    std::vector<float> sin_hi; // [1024, 32]
    std::vector<float> cos_lo; // [1024, 32]
    std::vector<float> sin_lo; // [1024, 32]

    static Rope2DTableHost build_from_inv_freq_f64(const std::vector<double>& inv_freq) {
        Rope2DTableHost t;
        t.cos_hi.assign(1024u * 32u, 0.0f);
        t.sin_hi.assign(1024u * 32u, 0.0f);
        t.cos_lo.assign(1024u * 32u, 0.0f);
        t.sin_lo.assign(1024u * 32u, 0.0f);
        const int half = std::min<int>(32, int(inv_freq.size()));
        for (int hi = 0; hi < 1024; ++hi) {
            const double p_hi = double(hi) * 1024.0;
            for (int j = 0; j < half; ++j) {
                const double ang = p_hi * inv_freq[size_t(j)];
                t.cos_hi[size_t(hi) * 32u + size_t(j)] = float(std::cos(ang));
                t.sin_hi[size_t(hi) * 32u + size_t(j)] = float(std::sin(ang));
            }
        }
        for (int lo = 0; lo < 1024; ++lo) {
            const double p_lo = double(lo);
            for (int j = 0; j < half; ++j) {
                const double ang = p_lo * inv_freq[size_t(j)];
                t.cos_lo[size_t(lo) * 32u + size_t(j)] = float(std::cos(ang));
                t.sin_lo[size_t(lo) * 32u + size_t(j)] = float(std::sin(ang));
            }
        }
        return t;
    }

    inline void eval(int32_t pos, int pair_idx, float& out_c, float& out_s) const noexcept {
        const int hi = (pos >> 10) & 1023;
        const int lo = pos & 1023;
        const float ch = cos_hi[size_t(hi) * 32u + size_t(pair_idx)];
        const float sh = sin_hi[size_t(hi) * 32u + size_t(pair_idx)];
        const float cl = cos_lo[size_t(lo) * 32u + size_t(pair_idx)];
        const float sl = sin_lo[size_t(lo) * 32u + size_t(pair_idx)];
        out_c = ch * cl - sh * sl;
        out_s = sh * cl + ch * sl;
    }
};

// ---- Exact mHC Reference ----
struct MhcPreOut {
    std::array<float, kHcMult> pre_mix{};
    std::array<float, kHcMult> post_mix{};
    std::array<float, kHcMult2> comb_mix{};
    std::vector<float> layer_input;
};

inline MhcPreOut ernie55_mhc_pre_ref(
    const float* residual_4xH,
    const float* fn_24x16384,
    const float hc_scale[3],
    const float hc_base[kHcMult3],
    const float* norm_w,
    int H = kHiddenSize,
    float rms_eps = kRmsNormEps,
    float hc_eps = kHcEps,
    float post_alpha = kHcPostAlpha,
    int sinkhorn_iters = kHcSinkhornIters)
{
    const int hc_dim = kHcMult * H;
    double sq = 0.0;
    for (int i = 0; i < hc_dim; ++i) sq += double(residual_4xH[i]) * double(residual_4xH[i]);
    const float rms = 1.0f / (std::sqrt(float(sq / double(hc_dim))) + rms_eps);

    std::array<float, kHcMult3> mixes{};
    for (int m = 0; m < kHcMult3; ++m) {
        double acc = 0.0;
        const float* row = fn_24x16384 + size_t(m) * size_t(hc_dim);
        for (int i = 0; i < hc_dim; ++i) acc += double(residual_4xH[i]) * double(row[i]);
        mixes[size_t(m)] = float(acc) * rms;
    }
    auto sigmoid = [](float x) noexcept -> float { return 1.0f / (1.0f + std::exp(-x)); };
    MhcPreOut out;
    for (int j = 0; j < kHcMult; ++j) {
        out.pre_mix[size_t(j)]  = sigmoid(mixes[size_t(j)] * hc_scale[0] + hc_base[j]) + hc_eps;
        out.post_mix[size_t(j)] = sigmoid(mixes[size_t(kHcMult + j)] * hc_scale[1] + hc_base[kHcMult + j]) * post_alpha;
    }
    float cm[kHcMult][kHcMult];
    for (int i = 0; i < kHcMult; ++i) {
        float rmax = -1e30f;
        for (int j = 0; j < kHcMult; ++j) {
            cm[i][j] = mixes[size_t(2 * kHcMult + i * kHcMult + j)] * hc_scale[2] + hc_base[2 * kHcMult + i * kHcMult + j];
            if (cm[i][j] > rmax) rmax = cm[i][j];
        }
        float rsum = 0.0f;
        for (int j = 0; j < kHcMult; ++j) { cm[i][j] = std::exp(cm[i][j] - rmax); rsum += cm[i][j]; }
        for (int j = 0; j < kHcMult; ++j) cm[i][j] = cm[i][j] / rsum + hc_eps;
    }
    auto col_norm = [&]() {
        for (int j = 0; j < kHcMult; ++j) {
            float csum = 0.0f;
            for (int i = 0; i < kHcMult; ++i) csum += cm[i][j];
            const float inv = 1.0f / (csum + hc_eps);
            for (int i = 0; i < kHcMult; ++i) cm[i][j] *= inv;
        }
    };
    auto row_norm = [&]() {
        for (int i = 0; i < kHcMult; ++i) {
            float rsum = 0.0f;
            for (int j = 0; j < kHcMult; ++j) rsum += cm[i][j];
            const float inv = 1.0f / (rsum + hc_eps);
            for (int j = 0; j < kHcMult; ++j) cm[i][j] *= inv;
        }
    };
    col_norm();
    for (int it = 0; it < sinkhorn_iters - 1; ++it) { row_norm(); col_norm(); }
    for (int i = 0; i < kHcMult; ++i)
        for (int j = 0; j < kHcMult; ++j)
            out.comb_mix[size_t(i * kHcMult + j)] = cm[i][j];

    out.layer_input.assign(size_t(H), 0.0f);
    double lsq = 0.0;
    for (int d = 0; d < H; ++d) {
        float v = 0.0f;
        for (int s = 0; s < kHcMult; ++s) v += out.pre_mix[size_t(s)] * residual_4xH[size_t(s * H + d)];
        const float vb = bf16_to_f32(f32_to_bf16_rne(v));
        out.layer_input[size_t(d)] = vb;
        lsq += double(vb) * double(vb);
    }
    if (norm_w != nullptr) {
        const float inv_r = 1.0f / std::sqrt(float(lsq / double(H)) + rms_eps);
        for (int d = 0; d < H; ++d) out.layer_input[size_t(d)] = bf16_to_f32(f32_to_bf16_rne(out.layer_input[size_t(d)] * inv_r * norm_w[d]));
    }
    return out;
}

inline void ernie55_mhc_post_ref(
    const float* sublayer_x,
    const float* residual_4xH,
    const float post_mix[kHcMult],
    const float comb_mix[kHcMult2],
    float* residual_out_4xH,
    int H = kHiddenSize) noexcept
{
    for (int j = 0; j < kHcMult; ++j) {
        for (int d = 0; d < H; ++d) {
            float acc = post_mix[j] * sublayer_x[d];
            for (int i = 0; i < kHcMult; ++i) acc += comb_mix[i * kHcMult + j] * residual_4xH[i * H + d];
            residual_out_4xH[j * H + d] = bf16_to_f32(f32_to_bf16_rne(acc));
        }
    }
}

inline void ernie55_mhc_head_ref(
    const float* residual_4xH,
    const float* hc_head_fn_4x16384,
    float hc_head_scale,
    const float hc_head_base[kHcMult],
    float* out_H,
    int H = kHiddenSize,
    float rms_eps = kRmsNormEps,
    float hc_eps = kHcEps) noexcept
{
    const int hc_dim = kHcMult * H;
    double sq = 0.0;
    for (int i = 0; i < hc_dim; ++i) sq += double(residual_4xH[i]) * double(residual_4xH[i]);
    const float rsqrt_v = 1.0f / std::sqrt(float(sq / double(hc_dim)) + rms_eps);
    float w[kHcMult];
    for (int m = 0; m < kHcMult; ++m) {
        double dot = 0.0;
        const float* row = hc_head_fn_4x16384 + size_t(m) * size_t(hc_dim);
        for (int i = 0; i < hc_dim; ++i) dot += double(residual_4xH[i]) * double(row[i]);
        const float z = float(dot) * rsqrt_v * hc_head_scale + hc_head_base[m];
        w[m] = 1.0f / (1.0f + std::exp(-z)) + hc_eps;
    }
    for (int d = 0; d < H; ++d) {
        float acc = 0.0f;
        for (int m = 0; m < kHcMult; ++m) acc += w[m] * residual_4xH[m * H + d];
        out_H[d] = bf16_to_f32(f32_to_bf16_rne(acc));
    }
}

}  // namespace ernie55
