// SPDX-License-Identifier: Apache-2.0
// Pure-C++17 / CUDA Gate-0 Unit Verification Suite (Suites C01..C12 + Suite 64)
// for bespokeontology/ernie55-flash-preview-cuda-spark (v1.0.0-cuda-sm120-sm121a-tp2).
// Strictly INV-CS-02 Wave-17 WHT128-HLUT4 + Cut W17.5 M=8 + Suite 64 FP64->FP32 1M RoPE.

#include "ernie55_config.hpp"
#include "ernie55_dspark.hpp"
#include "ernie55_ngram_lookahead.hpp"
#include "ernie55_tree_spec.hpp"
#include "ernie55_cuda_runtime.hpp"
#include "platform_simd.hpp"
#include "safetensors_direct.hpp"
#include "mla_dsa_kernels.cuh"
#include "wht128_hlut4_kernels.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(ERNIE55_ENABLE_CUDA) && ERNIE55_ENABLE_CUDA
#include <cuda_runtime.h>
#endif

namespace fs = std::filesystem;

namespace {

int g_pass = 0;
int g_fail = 0;

void check(const char* name, bool cond, const std::string& detail = "") {
    if (cond) {
        ++g_pass;
        std::printf("[PASS] %s%s%s\n", name, detail.empty() ? "" : " — ", detail.c_str());
    } else {
        ++g_fail;
        std::fprintf(stderr, "[FAIL] %s%s%s\n", name, detail.empty() ? "" : " — ", detail.c_str());
    }
}

void write_test_safetensors(const fs::path& p, const std::string& tname, const std::vector<uint8_t>& payload) {
    const std::string hdr_json = "{\"" + tname + "\":{\"dtype\":\"U8\",\"shape\":[" +
        std::to_string(payload.size()) + "],\"data_offsets\":[0," + std::to_string(payload.size()) + "]}}";
    uint64_t hlen = uint64_t(hdr_json.size());
    std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
    ofs.write(reinterpret_cast<const char*>(&hlen), 8);
    ofs.write(hdr_json.data(), std::streamsize(hdr_json.size()));
    ofs.write(reinterpret_cast<const char*>(payload.data()), std::streamsize(payload.size()));
}

}  // namespace

int main(int argc, char** argv) {
    using namespace ernie55;
    bool cpu_only = false;
#if !(defined(ERNIE55_ENABLE_CUDA) && ERNIE55_ENABLE_CUDA)
    cpu_only = true;
#endif
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--cpu-only") cpu_only = true;
    }

    std::printf("=== ERNIE-5.5 CUDA/Spark Unit Verification (arch=%s, mode=%s) ===\n",
                host_simd_arch_name(), cpu_only ? "cpu-host" : "cuda+host");

    // ---- C01: Wave-17 HLUT4 Geometry & INV-CS-02 Ledger Check ----
    {
        const auto led = estimate_wave17_rank_ledger(2, kMaxPositionEmbeddings, true);
        const double total_gib = double(led.total_bytes) / double(1ULL << 30);
        const bool ok_bytes = (sizeof(Hlut4Tile32x32) == 528) &&
                              (sizeof(Ernie55Hlut4LayerHeader) == 4096) &&
                              (kHlut4ExpertBytes == 6'488'064ULL) &&
                              (kHlut4LayerFileBytes == 3'321'892'864ULL) &&
                              (TreeSpecPlan::kMaxSlots == 8) &&
                              (total_gib <= 94.0);
        char buf[160];
        std::snprintf(buf, sizeof(buf), "rank_gib=%.2f GiB (<=94.0 GiB), expert=%llu B, tree_M=%d",
                      total_gib, (unsigned long long)kHlut4ExpertBytes, TreeSpecPlan::kMaxSlots);
        check("C01_Wave17_HLUT4_Geometry_And_Ledger", ok_bytes, buf);
    }

    // ---- C02: platform_simd.hpp Hardware CRC32C == Software CRC32C & GF(2) Combine ----
    {
        std::mt19937 rng(1337u);
        std::vector<uint8_t> data(16385u);
        for (auto& b : data) b = uint8_t(rng() & 0xFFu);
        const uint32_t sw = crc32c_sw_update(0u, data.data(), data.size());
        const uint32_t hw = crc32c_hw_update(0u, data.data(), data.size());
        const size_t split = 5433u;
        const uint32_t c1 = crc32c_hw_update(0u, data.data(), split);
        const uint32_t c2 = crc32c_hw_update(0u, data.data() + split, data.size() - split);
        const uint32_t comb = crc32c_combine(c1, c2, data.size() - split);

        // Also test simd_bf16_to_f32 / simd_f32_to_bf16_rne parity
        std::vector<float> vf(257), vf_rt(257);
        std::vector<uint16_t> vb(257);
        for (size_t i = 0; i < vf.size(); ++i) vf[i] = std::sin(float(i) * 0.13f) * 3.5f;
        simd_f32_to_bf16_rne(vf.data(), vb.data(), vf.size());
        simd_bf16_to_f32(vb.data(), vf_rt.data(), vf.size());
        bool bf_ok = true;
        for (size_t i = 0; i < vf.size(); ++i) {
            if (vb[i] != f32_to_bf16_rne(vf[i]) || vf_rt[i] != bf16_to_f32(vb[i])) bf_ok = false;
        }
        check("C02_SIMD_CRC32C_Combine_And_BF16", (sw == hw) && (comb == sw) && bf_ok,
              std::string(host_simd_arch_name()) + " crc32c=0x" +
              [&]{ char b[16]; std::snprintf(b, sizeof(b), "%08x", hw); return std::string(b); }());
    }

    // ---- C03: safetensors_direct.cpp Chunked pread + POSIX_FADV_DONTNEED + UMA-Direct ----
    {
        const fs::path tmp = fs::temp_directory_path() / "ernie55_c03_test.safetensors";
        std::vector<uint8_t> payload(300000u);
        for (size_t i = 0; i < payload.size(); ++i) payload[i] = uint8_t((i * 131u + 7u) & 0xFFu);
        write_test_safetensors(tmp, "test.weight", payload);

        DirectStagingSlab slab(65536u, false); // 64 KiB test slab forces 5 chunked pread passes!
        SafetensorsDirectReader sr(tmp.string());
        std::vector<uint8_t> got = sr.read_tensor_host("test.weight", slab);
        sr.close();
        std::error_code ec;
        fs::remove(tmp, ec);

        const bool eq = (got.size() == payload.size()) && (std::memcmp(got.data(), payload.data(), payload.size()) == 0);
        check("C03_SafetensorsDirect_Chunked_Pread", eq, "300000 B across 5x64KiB chunks exact");
    }

    // ---- C04 & C05: Host WHT128 Orthonormality & HLUT4 Lloyd-Max Quant/Dequant ----
    {
        const auto signs = make_wht_signs(128, 0x123456789ABCDEF0ULL);
        std::vector<float> x(128), y(128);
        double e_in = 0.0;
        for (int i = 0; i < 128; ++i) {
            x[size_t(i)] = std::cos(double(i) * 0.27);
            y[size_t(i)] = x[size_t(i)];
            e_in += double(x[size_t(i)]) * double(x[size_t(i)]);
        }
        wht128_block(y.data(), signs.data());
        double e_out = 0.0;
        for (int i = 0; i < 128; ++i) e_out += double(y[size_t(i)]) * double(y[size_t(i)]);
        const double rel_e = std::abs(e_out - e_in) / e_in;

        const auto lut16 = hlut4_lut16_f32();
        const auto& sol = hlut4_lloyd_max();
        Hlut4Tile32x32 tile{};
        tile.scales_f16[0] = f32_to_fp16_rne(1.0f);
        for (uint32_t c = 0; c < 16; ++c) {
            const uint32_t sgn = (c >= 8) ? 1u : 0u;
            const uint32_t mag = c & 7u;
            hlut4_set_nibble(tile, 0, int(c), mag, sgn);
        }
        bool lut_ok = true;
        for (uint32_t c = 0; c < 16; ++c) {
            const float dv = hlut4_dequant_elem(tile, 0, int(c), lut16.data());
            if (std::abs(dv - lut16[c]) > 1e-6f) lut_ok = false;
        }
        check("C04_C05_WHT128_Orthonorm_And_HLUT4_LUT16", (rel_e < 1e-5) && lut_ok && (sol.mse < 0.015),
              "energy_err=" + std::to_string(rel_e) + ", mse=" + std::to_string(sol.mse));
    }

    // ---- C07: SiTU-GLU(4.0, 25.0) & MultiMax ----
    {
        const float y0 = ernie55_situ_glu(1.25f, -0.75f, 4.0f, 25.0f);
        const float expected = (4.0f * std::tanh(1.25f / 4.0f) / (1.0f + std::exp(-1.25f))) *
                               (25.0f * std::tanh(-0.75f / 25.0f));
        const float r[4] = {-2.0f, 2.0f, -5.0f, 5.0f};
        const float t[4] = {0.1f, 0.2f, 0.05f, 0.05f};
        const float mm = ernie55_multimax_scalar(6.0f, r, t);
        check("C07_SiTU_GLU_And_MultiMax", std::abs(y0 - expected) < 1e-6f && std::abs(mm - (6.0f + 0.8f + 0.05f)) < 1e-5f);
    }

    // ---- C08: mHC Reference Parity ----
    {
        const int H = 64;
        std::vector<float> res(4u * size_t(H), 0.5f);
        std::vector<float> fn(24u * 4u * size_t(H), 0.01f);
        float sc[3] = {1.0f, 1.0f, 1.0f};
        float bs[24]{};
        auto out = ernie55_mhc_pre_ref(res.data(), fn.data(), sc, bs, nullptr, H);
        // Sinkhorn-Knopp doubly stochastic check
        bool ds_ok = true;
        for (int i = 0; i < 4; ++i) {
            float rs = 0.0f, cs = 0.0f;
            for (int j = 0; j < 4; ++j) { rs += out.comb_mix[size_t(i * 4 + j)]; cs += out.comb_mix[size_t(j * 4 + i)]; }
            if (std::abs(rs - 1.0f) > 1e-3f || std::abs(cs - 1.0f) > 1e-3f) ds_ok = false;
        }
        check("C08_mHC_Sinkhorn20_DoublyStochastic", ds_ok);
    }

    // ---- C09: Cut W17.5 M=8 Tree Mask Parity ----
    {
        TreeSpecPlan plan;
        plan.branch_a_len = 5;
        plan.branch_b_root_slot = 1;
        plan.branch_b_off = 5;
        plan.branch_b_len = 3;
        plan.mask_8x8 = TreeSpecPlan::two_branch_mask(5, 1, 5, 3);
        const bool ok_a = plan.attends(4, 0) && plan.attends(4, 4) && !plan.attends(3, 4);
        const bool ok_b = plan.attends(5, 0) && plan.attends(5, 1) && !plan.attends(5, 2) &&
                          plan.attends(7, 1) && plan.attends(7, 5) && plan.attends(7, 7) && !plan.attends(7, 3);
        TreeSpecPlan plan_r0;
        plan_r0.branch_a_len = 6;
        plan_r0.branch_b_root_slot = 0;
        plan_r0.branch_b_off = 6;
        plan_r0.branch_b_len = 2;
        plan_r0.mask_8x8 = TreeSpecPlan::two_branch_mask(6, 0, 6, 2);
        const bool ok_r0 = plan_r0.attends(6, 0) && !plan_r0.attends(6, 1) && plan_r0.attends(6, 6) &&
                           plan_r0.attends(7, 0) && !plan_r0.attends(7, 1) && plan_r0.attends(7, 6) && plan_r0.attends(7, 7);
        check("C09_CutW17_5_M8_TwoBranch_TreeMask", ok_a && ok_b && ok_r0 && plan.active() && plan_r0.active());
    }

    // ---- C10: CP2 Striped 64-Token KV Mapping & Online-Softmax LSE Combine Parity ----
    {
        // Verify striped 64-tok ownership across 0..255
        bool map_ok = true;
        for (int32_t tok = 0; tok < 256; ++tok) {
            const int r = cp2_owner_rank(tok);
            const int32_t s = cp2_local_slot(tok);
            if (r != ((tok / 64) & 1)) map_ok = false;
            if (s != ((tok / 128) * 64 + (tok % 64))) map_ok = false;
        }
        // Verify online-softmax LSE combine across CP2 split matches unsharded TP1 exact
        std::mt19937 rng(42u);
        std::uniform_real_distribution<float> ud(-1.5f, 1.5f);
        const int L = 192, D = 64;
        std::vector<float> scores(static_cast<size_t>(L)), V(static_cast<size_t>(L) * static_cast<size_t>(D));
        for (int t = 0; t < L; ++t) {
            scores[size_t(t)] = ud(rng);
            for (int d = 0; d < D; ++d) V[size_t(t) * size_t(D) + size_t(d)] = ud(rng);
        }
        const float sink = -0.25f;

        // Unsharded TP1 reference
        float m_ref = sink;
        for (int t = 0; t < L; ++t) m_ref = std::max(m_ref, scores[size_t(t)]);
        float l_ref = std::exp(sink - m_ref);
        std::vector<float> o_ref(size_t(D), 0.0f);
        for (int t = 0; t < L; ++t) {
            const float p = std::exp(scores[size_t(t)] - m_ref);
            l_ref += p;
            for (int d = 0; d < D; ++d) o_ref[size_t(d)] += p * V[size_t(t) * size_t(D) + size_t(d)];
        }
        for (int d = 0; d < D; ++d) o_ref[size_t(d)] /= l_ref;

        // CP2 rank 0 and rank 1 partial online-softmax + LSE combine
        float mr[2] = {-1e30f, -1e30f}, lr[2] = {0.0f, 0.0f};
        std::vector<float> orv[2] = {std::vector<float>(size_t(D), 0.0f), std::vector<float>(size_t(D), 0.0f)};
        for (int t = 0; t < L; ++t) {
            const int r = cp2_owner_rank(t);
            const float sc = scores[size_t(t)];
            const float mn = std::max(mr[r], sc);
            const float alpha = std::exp(mr[r] - mn);
            const float p = std::exp(sc - mn);
            for (int d = 0; d < D; ++d) orv[r][size_t(d)] = orv[r][size_t(d)] * alpha + p * V[size_t(t) * size_t(D) + size_t(d)];
            lr[r] = lr[r] * alpha + p;
            mr[r] = mn;
        }
        const float m_tot = std::max(std::max(mr[0], mr[1]), sink);
        const float a0 = std::exp(mr[0] - m_tot), a1 = std::exp(mr[1] - m_tot);
        const float denom = a0 * lr[0] + a1 * lr[1] + std::exp(sink - m_tot);
        double dot = 0.0, n0 = 0.0, n1 = 0.0;
        for (int d = 0; d < D; ++d) {
            const float oc = (a0 * orv[0][size_t(d)] + a1 * orv[1][size_t(d)]) / denom;
            dot += double(oc) * double(o_ref[size_t(d)]);
            n0 += double(oc) * double(oc);
            n1 += double(o_ref[size_t(d)]) * double(o_ref[size_t(d)]);
        }
        const double cos_sim = dot / std::sqrt(n0 * n1);
        check("C10_CP2_Striped64_LSE_Combine", map_ok && cos_sim >= 0.999999,
              "cos=" + std::to_string(cos_sim));
    }

    // ---- C12: NgramSuffixIndex 1M + Generated-Only rep_penalty + DSpark Sparse Verify ----
    {
        NgramSuffixIndex idx;
        std::vector<int32_t> seq = {10, 20, 30, 40, 50, 60, 70, 80, 99, 100, 101, 10, 20, 30, 40, 50, 60, 70};
        idx.ingest(seq.data(), seq.size());
        int32_t draft[8]{};
        const int k = idx.probe_with_cur(80, 7, draft);
        const bool sa_ok = (k == 7 && draft[0] == 99 && draft[1] == 100 && draft[2] == 101 && draft[3] == 10);

        // Generated-only repetition_penalty check: prompt tokens untouched, duplicates penalized at most once!
        float logits[16];
        for (int i = 0; i < 16; ++i) logits[i] = 2.0f;
        logits[7] = -2.0f;
        std::vector<int32_t> gen_only = {5, 5, 5, 7, 5};
        apply_generated_repetition_penalty(logits, 16, gen_only, 2.0f);
        const bool rep_ok = (std::abs(logits[5] - 1.0f) < 1e-6f)
                         && (std::abs(logits[7] + 4.0f) < 1e-6f)
                         && (std::abs(logits[3] - 2.0f) < 1e-6f);
        check("C12_Ngram1M_And_GeneratedOnly_RepPenalty", sa_ok && rep_ok);
    }

    // ---- Suite 64: Exhaustive FP64->FP32 1M RoPE Anti-Aliasing Across pos = 524,288 .. 1,048,575 ----
    {
        const auto inv_hca = compute_hca_yarn_inv_freq_f64();
        const auto inv_dsa = compute_dsa_inv_freq_f64();
        const auto tbl_hca = Rope2DTableHost::build_from_inv_freq_f64(inv_hca);
        const auto tbl_dsa = Rope2DTableHost::build_from_inv_freq_f64(inv_dsa);

        double max_abs_err_hca = 0.0;
        double max_abs_err_dsa = 0.0;
        double min_chord0 = 10.0, max_chord0 = -10.0;

        for (int32_t pos = 524288; pos < 1048576; ++pos) {
            // Check pair 0 step chord on HCA (and full error on sampled/all pairs)
            float ch0 = 0.0f, sh0 = 0.0f, ch1 = 0.0f, sh1 = 0.0f;
            tbl_hca.eval(pos, 0, ch0, sh0);
            if (pos + 1 < 1048576) {
                tbl_hca.eval(pos + 1, 0, ch1, sh1);
                const double chord = std::hypot(double(ch1) - double(ch0), double(sh1) - double(sh0));
                if (chord < min_chord0) min_chord0 = chord;
                if (chord > max_chord0) max_chord0 = chord;
            }
            for (int j = 0; j < 32; ++j) {
                float c_h = 0.0f, s_h = 0.0f, c_d = 0.0f, s_d = 0.0f;
                tbl_hca.eval(pos, j, c_h, s_h);
                tbl_dsa.eval(pos, j, c_d, s_d);
                const double ang_h = double(pos) * inv_hca[size_t(j)];
                const double ang_d = double(pos) * inv_dsa[size_t(j)];
                max_abs_err_hca = std::max(max_abs_err_hca, std::max(std::abs(double(c_h) - std::cos(ang_h)),
                                                                     std::abs(double(s_h) - std::sin(ang_h))));
                max_abs_err_dsa = std::max(max_abs_err_dsa, std::max(std::abs(double(c_d) - std::cos(ang_d)),
                                                                     std::abs(double(s_d) - std::sin(ang_d))));
            }
        }
        const double max_err = std::max(max_abs_err_hca, max_abs_err_dsa);
        const bool ok_s64 = (max_err <= 2.0e-6) && (min_chord0 >= 0.95) && (max_chord0 <= 0.97);
        char buf[160];
        std::snprintf(buf, sizeof(buf), "max_abs_err=%.3e (<=2e-6), pair0_chord=[%.5f, %.5f]",
                      max_err, min_chord0, max_chord0);
        check("Suite64_1M_RoPE_AntiAliasing_524288_1048575", ok_s64, buf);
    }

#if defined(ERNIE55_ENABLE_CUDA) && ERNIE55_ENABLE_CUDA
    if (!cpu_only) {
        auto cu_alloc = [](size_t bytes) -> void* {
            void* p = nullptr;
            if (cudaMalloc(&p, bytes) != cudaSuccess) throw std::runtime_error("cudaMalloc failed in verify_unit");
            return p;
        };

        // 1. C04_CUDA_WarpWHT128_BitFidelity
        {
            const int M = 8, K = 128;
            std::vector<uint16_t> h_in(size_t(M) * size_t(K)), h_out(size_t(M) * size_t(K));
            for (int i = 0; i < M * K; ++i) h_in[size_t(i)] = f32_to_bf16_rne(std::sin(float(i) * 0.17f));
            auto* d_in  = static_cast<uint16_t*>(cu_alloc(h_in.size() * 2));
            auto* d_out = static_cast<uint16_t*>(cu_alloc(h_out.size() * 2));
            cudaMemcpy(d_in, h_in.data(), h_in.size() * 2, cudaMemcpyHostToDevice);
            launch_wht128_bf16(d_in, d_out, nullptr, M, K, nullptr);
            cudaDeviceSynchronize();
            cudaMemcpy(h_out.data(), d_out, h_out.size() * 2, cudaMemcpyDeviceToHost);
            double max_d = 0.0;
            for (int m = 0; m < M; ++m) {
                std::vector<float> ref(128);
                for (int k = 0; k < 128; ++k) ref[size_t(k)] = bf16_to_f32(h_in[size_t(m * 128 + k)]);
                wht128_block(ref.data(), nullptr);
                for (int k = 0; k < 128; ++k) {
                    max_d = std::max(max_d, double(std::abs(bf16_to_f32(h_out[size_t(m * 128 + k)]) - ref[size_t(k)])));
                }
            }
            cudaFree(d_in);
            cudaFree(d_out);
            check("C04_CUDA_WarpWHT128_BitFidelity", max_d <= 0.05, "max_bf16_diff=" + std::to_string(max_d));
        }

        // 2. C05_CUDA_SiTU_GLU_BitFidelity
        {
            const int N = 512;
            std::vector<uint16_t> h_g(N), h_u(N), h_o(N);
            for (int i = 0; i < N; ++i) {
                h_g[size_t(i)] = f32_to_bf16_rne(float(i - 256) * 0.03f);
                h_u[size_t(i)] = f32_to_bf16_rne(std::cos(float(i) * 0.1f));
            }
            auto* d_g = static_cast<uint16_t*>(cu_alloc(N * 2));
            auto* d_u = static_cast<uint16_t*>(cu_alloc(N * 2));
            auto* d_o = static_cast<uint16_t*>(cu_alloc(N * 2));
            cudaMemcpy(d_g, h_g.data(), N * 2, cudaMemcpyHostToDevice);
            cudaMemcpy(d_u, h_u.data(), N * 2, cudaMemcpyHostToDevice);
            launch_situ_glu_bf16(d_g, d_u, d_o, N, kSituBeta, kSituLinearBeta, nullptr);
            cudaDeviceSynchronize();
            cudaMemcpy(h_o.data(), d_o, N * 2, cudaMemcpyDeviceToHost);
            double max_d = 0.0;
            for (int i = 0; i < N; ++i) {
                const float ref = ernie55_situ_glu(bf16_to_f32(h_g[size_t(i)]), bf16_to_f32(h_u[size_t(i)]),
                                                   kSituBeta, kSituLinearBeta);
                max_d = std::max(max_d, double(std::abs(bf16_to_f32(h_o[size_t(i)]) - ref)));
            }
            cudaFree(d_g); cudaFree(d_u); cudaFree(d_o);
            check("C05_CUDA_SiTU_GLU_BitFidelity", max_d <= 0.15, "max_bf16_diff=" + std::to_string(max_d));
        }

        // 3. C06_CUDA_BF16_MMA_And_HLUT4_GEMV_vs_MMA
        {
            // (a) BF16 m16n8k16 GEMM vs exact CPU dot product
            const int M = 16, N = 32, K = 64;
            std::vector<uint16_t> hx(size_t(M) * K), hw(size_t(N) * K);
            for (size_t i = 0; i < hx.size(); ++i) hx[i] = f32_to_bf16_rne(0.25f * std::sin(float(i) * 0.07f));
            for (size_t i = 0; i < hw.size(); ++i) hw[i] = f32_to_bf16_rne(0.25f * std::cos(float(i) * 0.05f));
            auto* dx = static_cast<uint16_t*>(cu_alloc(hx.size() * 2));
            auto* dw = static_cast<uint16_t*>(cu_alloc(hw.size() * 2));
            auto* dy = static_cast<float*>(cu_alloc(size_t(M) * N * 4));
            cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice);
            cudaMemcpy(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice);
            launch_bf16_gemv_or_mma(dx, dw, nullptr, dy, M, N, K, nullptr);
            cudaDeviceSynchronize();
            std::vector<float> hy(size_t(M) * N);
            cudaMemcpy(hy.data(), dy, hy.size() * 4, cudaMemcpyDeviceToHost);
            double max_gemm = 0.0;
            for (int m = 0; m < M; ++m) {
                for (int n = 0; n < N; ++n) {
                    float acc = 0.0f;
                    for (int k = 0; k < K; ++k) {
                        acc += bf16_to_f32(hx[size_t(m) * K + k]) * bf16_to_f32(hw[size_t(n) * K + k]);
                    }
                    max_gemm = std::max(max_gemm, double(std::abs(hy[size_t(m) * N + n] - acc)));
                }
            }
            cudaFree(dx); cudaFree(dw); cudaFree(dy);

            // (b) Synthetic HLUT4 1-expert M=10 MMA path vs repeated M=1 GEMV path parity
            const int n_exp = 1;
            const int n_tok = 10;
            const int n_pairs = n_tok;
            std::vector<Hlut4Tile32x32> h_tiles(3u * kExpProjTiles);
            std::memset(h_tiles.data(), 0, h_tiles.size() * sizeof(Hlut4Tile32x32));
            for (size_t t = 0; t < h_tiles.size(); ++t) {
                for (int g = 0; g < 8; ++g) h_tiles[t].scales_f16[g] = 0x3000u; // ~0.125 FP16
                for (int w = 0; w < 128; ++w) h_tiles[t].q_nib4[w] = 0x19191919u;
            }
            auto* d_exp_blob = static_cast<Hlut4Tile32x32*>(cu_alloc(h_tiles.size() * sizeof(Hlut4Tile32x32)));
            cudaMemcpy(d_exp_blob, h_tiles.data(), h_tiles.size() * sizeof(Hlut4Tile32x32), cudaMemcpyHostToDevice);
            const Hlut4Tile32x32* h_ptrs[1] = {d_exp_blob};
            auto* d_exp_ptrs = static_cast<const Hlut4Tile32x32**>(cu_alloc(sizeof(Hlut4Tile32x32*)));
            cudaMemcpy(d_exp_ptrs, h_ptrs, sizeof(Hlut4Tile32x32*), cudaMemcpyHostToDevice);

            std::vector<uint16_t> h_xrot(size_t(n_tok) * kLatentDim);
            for (size_t i = 0; i < h_xrot.size(); ++i) h_xrot[i] = f32_to_bf16_rne(0.1f * std::sin(float(i) * 0.01f));
            std::vector<int32_t> h_ptok(n_pairs), h_pslot(n_pairs, 0), h_pexp(n_pairs, 0);
            std::vector<float> h_pwt(n_pairs, 1.0f);
            for (int p = 0; p < n_pairs; ++p) h_ptok[p] = p;

            auto* d_xrot = static_cast<uint16_t*>(cu_alloc(h_xrot.size() * 2));
            auto* d_ptok = static_cast<int32_t*>(cu_alloc(n_pairs * 4));
            auto* d_pslot = static_cast<int32_t*>(cu_alloc(n_pairs * 4));
            auto* d_pexp = static_cast<int32_t*>(cu_alloc(n_pairs * 4));
            auto* d_pwt  = static_cast<float*>(cu_alloc(n_pairs * 4));
            auto* d_off  = static_cast<int32_t*>(cu_alloc((n_exp + 1) * 4));
            auto* d_cur  = static_cast<int32_t*>(cu_alloc(n_exp * 4));
            auto* d_sp   = static_cast<int32_t*>(cu_alloc(n_pairs * 4));
            auto* d_inter= static_cast<uint16_t*>(cu_alloc(size_t(n_pairs) * kMoeInterSize * 2));
            auto* d_slot = static_cast<float*>(cu_alloc(size_t(n_tok) * 10u * kLatentDim * 4));
            auto* d_out_mma  = static_cast<float*>(cu_alloc(size_t(n_tok) * kLatentDim * 4));
            auto* d_out_gemv = static_cast<float*>(cu_alloc(size_t(n_tok) * kLatentDim * 4));

            cudaMemcpy(d_xrot, h_xrot.data(), h_xrot.size() * 2, cudaMemcpyHostToDevice);
            cudaMemcpy(d_ptok, h_ptok.data(), n_pairs * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(d_pslot, h_pslot.data(), n_pairs * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(d_pexp, h_pexp.data(), n_pairs * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(d_pwt, h_pwt.data(), n_pairs * 4, cudaMemcpyHostToDevice);

            // MMA path (M=10 >= 8)
            launch_build_pair_csr(d_pexp, d_off, d_cur, d_sp, n_pairs, n_exp, nullptr);
            launch_hlut4_prefill_gu_situ_wht128_mma(d_xrot, d_exp_ptrs, d_off, d_sp, d_ptok, nullptr, d_inter, n_exp, n_tok, nullptr);
            launch_hlut4_prefill_down_mma(d_inter, d_exp_ptrs, d_off, d_sp, d_ptok, d_pslot, d_pwt, d_slot, n_exp, n_tok, nullptr);
            launch_reduce_moe_slots_f32(d_slot, d_out_mma, n_tok, nullptr);

            // GEMV path (per token M=1 < 8)
            for (int t = 0; t < n_tok; ++t) {
                int32_t z = 0;
                cudaMemcpy(d_ptok, &z, 4, cudaMemcpyHostToDevice);
                launch_hlut4_grouped_gu_situ_wht128(d_xrot + size_t(t) * kLatentDim, d_exp_ptrs, d_ptok, d_pslot, d_pexp, nullptr, d_inter, 1, 1, nullptr);
                launch_hlut4_grouped_down_slot(d_inter, d_exp_ptrs, d_ptok, d_pslot, d_pexp, d_pwt, d_slot, 1, 1, nullptr);
                launch_reduce_moe_slots_f32(d_slot, d_out_gemv + size_t(t) * kLatentDim, 1, nullptr);
            }
            cudaDeviceSynchronize();
            std::vector<float> h_mma(size_t(n_tok) * kLatentDim), h_gemv(size_t(n_tok) * kLatentDim);
            cudaMemcpy(h_mma.data(), d_out_mma, h_mma.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(h_gemv.data(), d_out_gemv, h_gemv.size() * 4, cudaMemcpyDeviceToHost);
            double max_hm = 0.0;
            for (size_t i = 0; i < h_mma.size(); ++i) max_hm = std::max(max_hm, double(std::abs(h_mma[i] - h_gemv[i])));

            cudaFree(d_exp_blob); cudaFree(d_exp_ptrs); cudaFree(d_xrot); cudaFree(d_ptok); cudaFree(d_pslot);
            cudaFree(d_pexp); cudaFree(d_pwt); cudaFree(d_off); cudaFree(d_cur); cudaFree(d_sp);
            cudaFree(d_inter); cudaFree(d_slot); cudaFree(d_out_mma); cudaFree(d_out_gemv);

            check("C06_CUDA_BF16_MMA_And_HLUT4_GEMV_vs_MMA", (max_gemm <= 0.05) && (max_hm <= 0.25),
                  "gemm_diff=" + std::to_string(max_gemm) + ", hlut4_diff=" + std::to_string(max_hm));
        }

        // 4. C08_C10_C11_C12_CUDA_Suite64_Live_Pipeline
        {
            // Upload both Suite 64 RoPE tables to GPU and test live DSA KV + CP2 LSE + FlashIndexer + DSpark SWA/Markov
            const auto inv_hca = compute_hca_yarn_inv_freq_f64();
            const auto inv_dsa = compute_dsa_inv_freq_f64();
            const auto tbl_hca = Rope2DTableHost::build_from_inv_freq_f64(inv_hca);
            const auto tbl_dsa = Rope2DTableHost::build_from_inv_freq_f64(inv_dsa);

            auto upload_rope = [&](const Rope2DTableHost& h) -> Rope2DTableGpu {
                Rope2DTableGpu g;
                const size_t n = 1024u * 32u;
                g.d_cos_hi = static_cast<float*>(cu_alloc(n * 4));
                g.d_sin_hi = static_cast<float*>(cu_alloc(n * 4));
                g.d_cos_lo = static_cast<float*>(cu_alloc(n * 4));
                g.d_sin_lo = static_cast<float*>(cu_alloc(n * 4));
                cudaMemcpy(g.d_cos_hi, h.cos_hi.data(), n * 4, cudaMemcpyHostToDevice);
                cudaMemcpy(g.d_sin_hi, h.sin_hi.data(), n * 4, cudaMemcpyHostToDevice);
                cudaMemcpy(g.d_cos_lo, h.cos_lo.data(), n * 4, cudaMemcpyHostToDevice);
                cudaMemcpy(g.d_sin_lo, h.sin_lo.data(), n * 4, cudaMemcpyHostToDevice);
                return g;
            };
            Rope2DTableGpu r_hca = upload_rope(tbl_hca);
            Rope2DTableGpu r_dsa = upload_rope(tbl_dsa);

            // Verify live device HCA Q RoPE at Suite 64 boundary pos = 524,288 .. 524,351 and 1,048,512 .. 1,048,575
            auto* d_q  = static_cast<uint16_t*>(cu_alloc(64u * 512u * 2));
            auto* d_ps = static_cast<int32_t*>(cu_alloc(64u * 4));
            std::vector<uint16_t> hq(64u * 512u, 0u);
            std::vector<int32_t> hps(64u);
            double max_cu_rope_err = 0.0;
            for (int32_t base : {524288, 1048512}) {
                for (int m = 0; m < 64; ++m) {
                    hps[size_t(m)] = base + m;
                    std::fill(hq.begin() + size_t(m) * 512u, hq.begin() + size_t(m + 1) * 512u, f32_to_bf16_rne(1.0f));
                    hq[size_t(m) * 512u + 0u]   = f32_to_bf16_rne(1.41421356f); // sqrt(2) compensates dim 449 = 0.0 -> sum_sq == 512 (rms == 1.0)
                    hq[size_t(m) * 512u + 448u] = f32_to_bf16_rne(1.0f);
                    hq[size_t(m) * 512u + 449u] = f32_to_bf16_rne(0.0f);
                }
                cudaMemcpy(d_q, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
                cudaMemcpy(d_ps, hps.data(), hps.size() * 4, cudaMemcpyHostToDevice);
                launch_hca_q_qknorm_rope(d_q, d_ps, r_hca, 64, 1, 1e-6f, nullptr);
                cudaDeviceSynchronize();
                cudaMemcpy(hq.data(), d_q, hq.size() * 2, cudaMemcpyDeviceToHost);
                for (int m = 0; m < 64; ++m) {
                    float c_ref = 0.0f, s_ref = 0.0f;
                    tbl_hca.eval(base + m, 0, c_ref, s_ref);
                    max_cu_rope_err = std::max(max_cu_rope_err, double(std::abs(bf16_to_f32(hq[size_t(m) * 512u + 448u]) - c_ref)));
                    max_cu_rope_err = std::max(max_cu_rope_err, double(std::abs(bf16_to_f32(hq[size_t(m) * 512u + 449u]) - s_ref)));
                }
            }
            check("Suite64_CUDA_Device_RoPE_1M", max_cu_rope_err <= 0.02, "max_err=" + std::to_string(max_cu_rope_err));

            // Verify FlashIndexer CP2 local select + merge determinism (M=2, pos0=2500 -> n_local_hist=1254 per rank)
            const int M_fi = 2;
            const int n_hist = 1280;
            std::vector<float> h_sc0(size_t(M_fi) * n_hist), h_sc1(size_t(M_fi) * n_hist);
            for (int m = 0; m < M_fi; ++m) {
                for (int i = 0; i < n_hist; ++i) {
                    h_sc0[size_t(m) * n_hist + size_t(i)] = std::sin(float(i * 7 + m * 31));
                    h_sc1[size_t(m) * n_hist + size_t(i)] = std::cos(float(i * 5 + m * 17));
                }
            }
            auto* d_sc0  = static_cast<float*>(cu_alloc(size_t(M_fi) * n_hist * 4));
            auto* d_sc1  = static_cast<float*>(cu_alloc(size_t(M_fi) * n_hist * 4));
            auto* d_tsc  = static_cast<float*>(cu_alloc(2u * M_fi * 2048u * 4));
            auto* d_tgk  = static_cast<int32_t*>(cu_alloc(2u * M_fi * 2048u * 4));
            auto* d_tcnt = static_cast<int32_t*>(cu_alloc(2u * M_fi * 4));
            auto* d_sel  = static_cast<int32_t*>(cu_alloc(size_t(M_fi) * 2192u * 4));
            auto* d_scnt = static_cast<int32_t*>(cu_alloc(size_t(M_fi) * 4));
            cudaMemcpy(d_sc0, h_sc0.data(), h_sc0.size() * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(d_sc1, h_sc1.data(), h_sc1.size() * 4, cudaMemcpyHostToDevice);
            launch_dsa_select_topk2048_cp2_local(d_sc0, d_tsc, d_tgk, d_tcnt, M_fi, 2500, n_hist, n_hist, 0, 2, 0ULL, 0u, nullptr);
            launch_dsa_select_topk2048_cp2_local(d_sc1, d_tsc + size_t(M_fi) * 2048u, d_tgk + size_t(M_fi) * 2048u, d_tcnt + M_fi, M_fi, 2500, n_hist, n_hist, 1, 2, 0ULL, 0u, nullptr);
            launch_dsa_merge_cp2_topk2048(d_tsc, d_tgk, d_tcnt, d_sel, d_scnt, M_fi, 2, 2500, 2192, 0ULL, 0u, nullptr);
            cudaDeviceSynchronize();
            std::vector<int32_t> h_scnt(M_fi);
            cudaMemcpy(h_scnt.data(), d_scnt, size_t(M_fi) * 4, cudaMemcpyDeviceToHost);
            check("C11_CUDA_FlashIndexer_Top2048_CP2", h_scnt[0] == 2176 && h_scnt[1] == 2176,
                  "cnt0=" + std::to_string(h_scnt[0]) + ", cnt1=" + std::to_string(h_scnt[1]));

            // Exercise remaining kernels (CP2 LSE null-safe, DSpark SWA, Markov MultiMax, MoE Top10, mHC mean4) cleanly for cuobjdump resource coverage
            auto* d_l0 = static_cast<float*>(cu_alloc(64u * 512u * 4));
            auto* d_m0 = static_cast<float*>(cu_alloc(64u * 4));
            auto* d_sum0 = static_cast<float*>(cu_alloc(64u * 4));
            auto* d_sink = static_cast<float*>(cu_alloc(64u * 4));
            cudaMemset(d_l0, 0, 64u * 512u * 4);
            cudaMemset(d_m0, 0, 64u * 4);
            cudaMemset(d_sum0, 0, 64u * 4);
            cudaMemset(d_sink, 0, 64u * 4);
            launch_cp2_lse_combine(d_l0, d_m0, d_sum0, nullptr, nullptr, nullptr, d_sink, d_q, 1, 64, 0, 64, nullptr);

            auto* d_ring = static_cast<uint16_t*>(cu_alloc(256u * 512u * 2));
            cudaMemset(d_ring, 0, 256u * 512u * 2);
            launch_dspark_swa_ring_write(d_q, d_ps, r_dsa, d_ring, 4, nullptr);
            launch_dspark_swa_noncausal_block_attn(d_q, d_ring, d_sink, d_q, 1, 0, 4, 128, nullptr);

            auto* d_r4 = static_cast<float*>(cu_alloc(4 * 4));
            auto* d_t4 = static_cast<float*>(cu_alloc(4 * 4));
            auto* d_lg = static_cast<float*>(cu_alloc(256 * 4));
            cudaMemset(d_r4, 0, 16); cudaMemset(d_t4, 0, 16); cudaMemset(d_lg, 0, 1024);
            launch_multimax_f32(d_lg, 1, 256, d_r4, d_t4, nullptr);
            launch_multimax_f32(d_lg, 1, 256, nullptr, d_t4, nullptr);
            launch_multimax_f32(d_lg, 1, 256, d_r4, nullptr, nullptr);
            launch_dspark_add_bias_multimax_f32(d_lg, d_lg, d_r4, d_t4, d_lg, 256, nullptr);
            launch_dspark_markov_bias_multimax_bf16(d_q, d_q, d_lg, d_r4, d_t4, d_lg, 64, 64, nullptr);
            launch_mhc_mean4_bf16(d_q, d_q, 1, 256, nullptr);
            cudaDeviceSynchronize();
            check("C10_C12_CUDA_CP2_NullSafe_And_DSpark_SWA_Run", cudaGetLastError() == cudaSuccess);

            cudaFree(r_hca.d_cos_hi); cudaFree(r_hca.d_sin_hi); cudaFree(r_hca.d_cos_lo); cudaFree(r_hca.d_sin_lo);
            cudaFree(r_dsa.d_cos_hi); cudaFree(r_dsa.d_sin_hi); cudaFree(r_dsa.d_cos_lo); cudaFree(r_dsa.d_sin_lo);
            cudaFree(d_q); cudaFree(d_ps); cudaFree(d_sc0); cudaFree(d_sc1);
            cudaFree(d_tsc); cudaFree(d_tgk); cudaFree(d_tcnt); cudaFree(d_sel); cudaFree(d_scnt);
            cudaFree(d_l0); cudaFree(d_m0); cudaFree(d_sum0); cudaFree(d_sink);
            cudaFree(d_ring); cudaFree(d_r4); cudaFree(d_t4); cudaFree(d_lg);
        }
    }
#endif

    std::printf("=== UNIT SUMMARY: %d PASS, %d FAIL ===\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
