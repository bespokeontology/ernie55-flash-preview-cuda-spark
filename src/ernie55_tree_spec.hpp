// SPDX-License-Identifier: Apache-2.0
#pragma once
// Wave-17 Cut W17.5: compact 2-branch M <= 8 speculative verification tree plan.
// Strictly INV-CS-02 locked to Wave-17 (mask_8x8 only).
// Default mask_8x8 == 0 means standard linear causal (0 overhead on linear decode).
// Each slot i writes its KV to temporary slot pos0 + i; hca_safe_k >= M - 1 guarantees
// pos0 + (M - 1) <= 126 mod 128, so a tree step NEVER crosses a 128-token HCA compressor boundary.

#include <cstdint>

namespace ernie55 {

struct TreeSpecPlan {
    static constexpr int kMaxSlots = 8;

    int32_t  tok[kMaxSlots]     = {};
    int32_t  pos[kMaxSlots]     = {};
    int8_t   parent[kMaxSlots]  = {};
    uint64_t mask_8x8           = 0u;
    int      branch_a_len       = 0;
    int      branch_b_off       = 0;
    int      branch_b_len       = 0;
    int      branch_b_root_slot = 0;

    void clear() noexcept {
        for (int i = 0; i < kMaxSlots; ++i) { tok[i] = 0; pos[i] = 0; parent[i] = -1; }
        mask_8x8 = 0u;
        branch_a_len = 0;
        branch_b_off = 0;
        branch_b_len = 0;
        branch_b_root_slot = 0;
    }

    bool active() const noexcept { return mask_8x8 != 0ULL; }

    static uint64_t linear_causal_mask(int m) noexcept {
        uint64_t msk = 0u;
        for (int i = 0; i < m && i < kMaxSlots; ++i)
            for (int j = 0; j <= i && j < kMaxSlots; ++j) msk |= (1ULL << (i * kMaxSlots + j));
        return msk;
    }

    static uint64_t two_branch_mask(int branch_a_len, int root, int branch_b_off, int branch_b_len) noexcept {
        uint64_t msk = 0u;
        for (int i = 0; i < kMaxSlots; ++i) {
            const bool in_a = (i < branch_a_len);
            const bool in_b = (i >= branch_b_off && i < branch_b_off + branch_b_len);
            if (!in_a && !in_b) continue;
            if (in_a) {
                for (int j = 0; j <= i && j < branch_a_len; ++j) msk |= (1ULL << (i * kMaxSlots + j));
            } else {
                for (int j = 0; j <= root && j < branch_a_len; ++j) msk |= (1ULL << (i * kMaxSlots + j));
                for (int j = branch_b_off; j <= i && j < kMaxSlots; ++j) msk |= (1ULL << (i * kMaxSlots + j));
            }
        }
        return msk;
    }

    uint32_t pack_pos_offsets(int32_t pos0, int m) const noexcept {
        uint32_t packed = 0u;
        for (int i = 0; i < m && i < kMaxSlots; ++i) {
            int32_t d = pos[i] - pos0;
            if (d < 0) d = 0;
            if (d > 15) d = 15;
            packed |= (uint32_t(d) << (i * 4));
        }
        return packed;
    }

    bool attends(int i, int j) const noexcept {
        if (i < 0 || j < 0 || i >= kMaxSlots || j >= kMaxSlots) return false;
        return ((mask_8x8 >> (i * kMaxSlots + j)) & 1ULL) != 0ULL;
    }
};

}  // namespace ernie55
