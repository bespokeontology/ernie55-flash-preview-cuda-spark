// SPDX-License-Identifier: Apache-2.0
#pragma once
// Pure-C++17 Exact Speculative Decoding Engine for ERNIE-5.5-Flash-Preview (Wave-17 DSpark + Cut W17.5 M=8).

#include "ernie55_config.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace ernie55 {

enum class DraftMethod : uint8_t {
    kNone   = 0,
    kEcho   = 1,
    kDSpark = 2,
};

enum class DraftSampleMethod : uint8_t {
    kGreedy        = 0,
    kProbabilistic = 1,
};

struct SamplingParams {
    float temperature        = 0.0f;
    float top_p              = 1.0f;
    int   top_k              = 0;
    float repetition_penalty = 1.0f;
    uint64_t seed            = 42ULL;
    DraftSampleMethod draft_sample_method = DraftSampleMethod::kProbabilistic;
};

struct SparseProbs {
    std::vector<std::pair<int32_t, float>> items;

    float prob_of(int32_t tok) const noexcept {
        for (const auto& kv : items) {
            if (kv.first == tok) return kv.second;
        }
        return 0.0f;
    }
};

inline int32_t sample_from_sparse_probs(const SparseProbs& sp, std::mt19937_64& rng) noexcept {
    if (sp.items.empty()) return 0;
    if (sp.items.size() == 1u) return sp.items[0].first;
    std::uniform_real_distribution<double> ud(0.0, 1.0);
    const double u = ud(rng);
    double cdf = 0.0;
    for (const auto& kv : sp.items) {
        cdf += double(kv.second);
        if (u <= cdf) return kv.first;
    }
    return sp.items.back().first;
}

inline void apply_generated_repetition_penalty(
    float* logits, int V,
    const std::vector<int32_t>& generated_only_tokens,
    float penalty) noexcept
{
    if (!logits || V <= 0 || penalty <= 1.0f + 1e-6f || generated_only_tokens.empty()) return;
    std::vector<uint64_t> seen_bits((size_t(V) + 63u) / 64u, 0ULL);
    for (int32_t tid : generated_only_tokens) {
        if (tid < 0 || tid >= V) continue;
        const size_t word = size_t(tid) >> 6;
        const uint64_t mask = 1ULL << (uint32_t(tid) & 63u);
        if ((seen_bits[word] & mask) != 0ULL) continue;
        seen_bits[word] |= mask;
        float& v = logits[tid];
        if (!std::isfinite(v)) continue;
        v = (v < 0.0f) ? (v * penalty) : (v / penalty);
    }
}

inline void logits_to_sparse_probs_fast(
    const float* logits, int V,
    float temperature, int top_k, float top_p,
    SparseProbs& out)
{
    out.items.clear();
    if (V <= 0) return;

    if (temperature <= 1e-6f) {
        int best = 0;
        float best_v = -std::numeric_limits<float>::infinity();
        for (int i = 0; i < V; ++i) {
            const float v = logits[i];
            if (v > best_v) { best_v = v; best = i; }
        }
        out.items.emplace_back(best, 1.0f);
        return;
    }

    float max_l = -std::numeric_limits<float>::infinity();
    for (int i = 0; i < V; ++i) {
        const float v = logits[i];
        if (std::isfinite(v) && v > max_l) max_l = v;
    }
    if (!std::isfinite(max_l)) {
        out.items.emplace_back(0, 1.0f);
        return;
    }

    const float inv_t = 1.0f / temperature;
    const float cut = max_l - 22.0f * temperature;
    out.items.reserve(256);
    double sum = 0.0;
    for (int i = 0; i < V; ++i) {
        const float v = logits[i];
        if (v > cut && std::isfinite(v)) {
            const float e = std::exp((v - max_l) * inv_t);
            sum += double(e);
            out.items.emplace_back(i, e);
        }
    }
    if (out.items.empty() || sum <= 0.0) {
        int best = int(std::max_element(logits, logits + V) - logits);
        out.items.clear();
        out.items.emplace_back(best, 1.0f);
        return;
    }

    const float inv_sum = float(1.0 / sum);
    for (auto& kv : out.items) kv.second *= inv_sum;

    const bool do_topk = (top_k > 0 && top_k < V);
    const bool do_topp = (top_p > 0.0f && top_p < 1.0f);
    if (!do_topk && !do_topp) return;

    size_t w = 0;
    for (size_t i = 0; i < out.items.size(); ++i) {
        if (out.items[i].second > 1e-9f) out.items[w++] = out.items[i];
    }
    out.items.resize(w);
    if (out.items.empty()) {
        int best = int(std::max_element(logits, logits + V) - logits);
        out.items.emplace_back(best, 1.0f);
        return;
    }

    auto cmp = [](const std::pair<int32_t, float>& a, const std::pair<int32_t, float>& b) {
        return a.second > b.second;
    };
    if (do_topk && int(out.items.size()) > top_k) {
        std::nth_element(out.items.begin(), out.items.begin() + top_k, out.items.end(), cmp);
        out.items.resize(size_t(top_k));
    }
    std::sort(out.items.begin(), out.items.end(), cmp);

    size_t keep_n = out.items.size();
    if (do_topp) {
        double cum = 0.0;
        keep_n = 0;
        for (size_t k = 0; k < out.items.size(); ++k) {
            cum += double(out.items[k].second);
            ++keep_n;
            if (cum >= double(top_p)) break;
        }
    }
    out.items.resize(keep_n);
    double nsum = 0.0;
    for (const auto& kv : out.items) nsum += double(kv.second);
    const float inv_n = (nsum > 0.0) ? float(1.0 / nsum) : 0.0f;
    for (auto& kv : out.items) kv.second *= inv_n;
}

struct DSparkHeadsCpu {
    int vocab_size       = 0;
    int hidden_size      = 0;
    int markov_rank      = 0;
    int block_size       = 7;
    int noise_token_id   = 1024;
    bool has_confidence  = false;
    float conf_stop_tau  = 0.35f;

    std::vector<float> markov_w1_T;
    std::vector<float> markov_w2;
    std::vector<float> conf_proj_w;
    float conf_proj_b = 0.0f;

    float multimax_ranges[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float multimax_ts[4]     = {0.0f, 0.0f, 0.0f, 0.0f};
    bool  has_multimax       = false;

    void markov_embed(int32_t prev_token_id, float* out_rank) const noexcept {
        if (prev_token_id < 0 || prev_token_id >= vocab_size || markov_rank <= 0) {
            std::fill(out_rank, out_rank + markov_rank, 0.0f);
            return;
        }
        const float* row = markov_w1_T.data() + size_t(prev_token_id) * size_t(markov_rank);
        std::memcpy(out_rank, row, size_t(markov_rank) * sizeof(float));
    }

    void add_markov_bias_and_multimax(const float* m_emb, float* logits_inout) const noexcept {
        const int V = vocab_size;
        const int R = markov_rank;
        #pragma omp parallel for schedule(static) if(V >= 8192)
        for (int v = 0; v < V; ++v) {
            float x = logits_inout[v];
            if (std::isinf(x) && x < 0.0f) continue;
            if (R > 0 && !markov_w2.empty()) {
                const float* w2 = markov_w2.data() + size_t(v) * size_t(R);
                float bias = 0.0f;
                for (int r = 0; r < R; ++r) bias += w2[r] * m_emb[r];
                x += bias;
            }
            if (has_multimax) x = ernie55_multimax_scalar(x, multimax_ranges, multimax_ts);
            logits_inout[v] = x;
        }
    }

    float compute_confidence(const float* head_hidden, const float* m_emb) const noexcept {
        if (!has_confidence || int(conf_proj_w.size()) < hidden_size + markov_rank) return 1.0f;
        double acc = double(conf_proj_b);
        for (int d = 0; d < hidden_size; ++d) acc += double(conf_proj_w[size_t(d)]) * double(head_hidden[d]);
        for (int r = 0; r < markov_rank; ++r) acc += double(conf_proj_w[size_t(hidden_size + r)]) * double(m_emb[r]);
        return float(1.0 / (1.0 + std::exp(-acc)));
    }

    struct DraftProposal {
        std::vector<int32_t> draft_tokens;
        std::vector<SparseProbs> draft_sparse;
        std::vector<float> step_confidences;
        std::vector<int32_t> branch_b_tokens;
        std::vector<SparseProbs> branch_b_sparse;
        int branch_b_root = 0;
    };

    DraftProposal propose_block(
        int32_t anchor_token,
        const float* head_hiddens_BxH,
        const float* base_logits_BxV,
        int B,
        const SamplingParams& sp,
        std::mt19937_64& rng) const
    {
        DraftProposal out;
        out.draft_tokens.reserve(size_t(B));
        out.draft_sparse.reserve(size_t(B));
        out.step_confidences.reserve(size_t(B));

        std::vector<float> m_emb(size_t(std::max(1, markov_rank)), 0.0f);
        std::vector<float> logits_b(static_cast<size_t>(vocab_size));
        int32_t prev_tok = anchor_token;
        float cum_survival = 1.0f;

        for (int b = 0; b < B; ++b) {
            markov_embed(prev_tok, m_emb.data());
            const float conf = compute_confidence(head_hiddens_BxH + size_t(b) * size_t(hidden_size), m_emb.data());
            cum_survival *= conf;
            if (b > 0 && has_confidence && cum_survival < conf_stop_tau) break;

            std::memcpy(logits_b.data(), base_logits_BxV + size_t(b) * size_t(vocab_size),
                        size_t(vocab_size) * sizeof(float));
            add_markov_bias_and_multimax(m_emb.data(), logits_b.data());

            SparseProbs q_b;
            const bool prob_mode = (sp.draft_sample_method == DraftSampleMethod::kProbabilistic && sp.temperature > 1e-6f);
            logits_to_sparse_probs_fast(logits_b.data(), vocab_size,
                                        prob_mode ? sp.temperature : 0.0f,
                                        sp.top_k, sp.top_p, q_b);
            const int32_t tok = sample_from_sparse_probs(q_b, rng);
            out.draft_tokens.push_back(tok);
            out.draft_sparse.push_back(std::move(q_b));
            out.step_confidences.push_back(conf);
            prev_tok = tok;
        }
        return out;
    }

    struct VerifyResult {
        std::vector<int32_t> accepted_and_bonus;
        int n_draft_accepted = 0;
    };

    static VerifyResult verify_speculative_sparse(
        const std::vector<int32_t>& draft_tokens,
        const std::vector<SparseProbs>& draft_sparse,
        const float* target_logits_Kp1xV,
        int V,
        const SamplingParams& sp,
        std::mt19937_64& rng)
    {
        VerifyResult vr;
        const int K = int(draft_tokens.size());
        const bool probabilistic = (sp.draft_sample_method == DraftSampleMethod::kProbabilistic &&
                                    sp.temperature > 1e-6f &&
                                    int(draft_sparse.size()) == K);
        std::uniform_real_distribution<double> ud(0.0, 1.0);
        SparseProbs p_b;

        for (int b = 0; b < K; ++b) {
            logits_to_sparse_probs_fast(target_logits_Kp1xV + size_t(b) * size_t(V),
                                        V, sp.temperature, sp.top_k, sp.top_p, p_b);
            const int32_t d_tok = draft_tokens[size_t(b)];
            if (!probabilistic) {
                const int32_t t_tok = p_b.items.empty() ? 0 : p_b.items[0].first;
                if (d_tok == t_tok) {
                    vr.accepted_and_bonus.push_back(d_tok);
                    ++vr.n_draft_accepted;
                    continue;
                }
                vr.accepted_and_bonus.push_back(t_tok);
                return vr;
            }

            const auto& q_b = draft_sparse[size_t(b)];
            const double p_d = double(p_b.prob_of(d_tok));
            const double q_d = double(q_b.prob_of(d_tok));
            const double accept_prob = (q_d <= 1e-30) ? (p_d > 0.0 ? 1.0 : 0.0) : std::min(1.0, p_d / q_d);
            if (ud(rng) <= accept_prob) {
                vr.accepted_and_bonus.push_back(d_tok);
                ++vr.n_draft_accepted;
                continue;
            }

            SparseProbs resid;
            resid.items.reserve(p_b.items.size());
            double rsum = 0.0;
            for (const auto& kv : p_b.items) {
                const float diff = kv.second - q_b.prob_of(kv.first);
                if (diff > 0.0f) {
                    resid.items.emplace_back(kv.first, diff);
                    rsum += double(diff);
                }
            }
            if (rsum > 1e-12) {
                const float inv_r = float(1.0 / rsum);
                for (auto& kv : resid.items) kv.second *= inv_r;
                vr.accepted_and_bonus.push_back(sample_from_sparse_probs(resid, rng));
            } else {
                vr.accepted_and_bonus.push_back(sample_from_sparse_probs(p_b, rng));
            }
            return vr;
        }

        logits_to_sparse_probs_fast(target_logits_Kp1xV + size_t(K) * size_t(V),
                                    V, sp.temperature, sp.top_k, sp.top_p, p_b);
        vr.accepted_and_bonus.push_back(sample_from_sparse_probs(p_b, rng));
        return vr;
    }

    static VerifyResult verify_speculative_from_target_sparse(
        const std::vector<int32_t>& draft_tokens,
        const std::vector<SparseProbs>& draft_sparse,
        const std::vector<SparseProbs>& target_sparse_Kp1,
        const SamplingParams& sp,
        std::mt19937_64& rng)
    {
        VerifyResult vr;
        const int K = int(draft_tokens.size());
        const bool probabilistic = (sp.draft_sample_method == DraftSampleMethod::kProbabilistic &&
                                    sp.temperature > 1e-6f &&
                                    int(draft_sparse.size()) == K);
        std::uniform_real_distribution<double> ud(0.0, 1.0);

        for (int b = 0; b < K; ++b) {
            const auto& p_b = target_sparse_Kp1[size_t(b)];
            const int32_t d_tok = draft_tokens[size_t(b)];
            if (!probabilistic) {
                const int32_t t_tok = p_b.items.empty() ? 0 : p_b.items[0].first;
                if (d_tok == t_tok) {
                    vr.accepted_and_bonus.push_back(d_tok);
                    ++vr.n_draft_accepted;
                    continue;
                }
                vr.accepted_and_bonus.push_back(t_tok);
                return vr;
            }

            const auto& q_b = draft_sparse[size_t(b)];
            const double p_d = double(p_b.prob_of(d_tok));
            const double q_d = double(q_b.prob_of(d_tok));
            const double accept_prob = (q_d <= 1e-30) ? (p_d > 0.0 ? 1.0 : 0.0) : std::min(1.0, p_d / q_d);
            if (ud(rng) <= accept_prob) {
                vr.accepted_and_bonus.push_back(d_tok);
                ++vr.n_draft_accepted;
                continue;
            }

            SparseProbs resid;
            resid.items.reserve(p_b.items.size());
            double rsum = 0.0;
            for (const auto& kv : p_b.items) {
                const float diff = kv.second - q_b.prob_of(kv.first);
                if (diff > 0.0f) {
                    resid.items.emplace_back(kv.first, diff);
                    rsum += double(diff);
                }
            }
            if (rsum > 1e-12) {
                const float inv_r = float(1.0 / rsum);
                for (auto& kv : resid.items) kv.second *= inv_r;
                vr.accepted_and_bonus.push_back(sample_from_sparse_probs(resid, rng));
            } else {
                vr.accepted_and_bonus.push_back(sample_from_sparse_probs(p_b, rng));
            }
            return vr;
        }

        if (!target_sparse_Kp1.empty() && size_t(K) < target_sparse_Kp1.size()) {
            vr.accepted_and_bonus.push_back(sample_from_sparse_probs(target_sparse_Kp1[size_t(K)], rng));
        }
        return vr;
    }
};

}  // namespace ernie55
