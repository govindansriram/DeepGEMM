#pragma once

#include <algorithm>

#include <deep_jit/utils/env.hpp>

#include "sm100.hpp"
#include "../../utils/exception.hpp"
#include "../../utils/math.hpp"

namespace deep_gemm {

// Tile configuration of the 1-SM MXFP8 teaching kernel (`sm100_mxfp8_gemm_1sm.cuh`).
// Everything except `block_n` and `num_stages` is fixed by the kernel itself.
struct MXFP8Gemm1SMConfig {
    int block_m;
    int block_n;
    int block_k;

    // Scale factor block sizes (UTCCP copies in units of 128 rows)
    int sf_block_m;
    int sf_block_n;

    int num_stages;
    int smem_size;
    int num_threads;
};

struct SM100MXFP8Gemm1SMHeuristics {
    static constexpr int kBlockM = 128;         // The UMMA M of a 1-SM MMA
    static constexpr int kBlockK = 128;         // 4 x UMMA K=32, one packed SF word per row
    static constexpr int kGranK = 32;           // MX block size
    static constexpr int kNumThreads = 256;     // 4 non-epilogue warps + 4 epilogue warps

    // Shared memory per pipeline stage: A tile, B tile, and the (UTCCP-padded) packed scales of both
    static int get_smem_per_stage(const int& block_n) {
        const int sf_block_m = align(kBlockM, 128);
        const int sf_block_n = align(block_n, 128);
        return kBlockM * kBlockK + block_n * kBlockK +
               (sf_block_m + sf_block_n) * static_cast<int>(sizeof(int));
    }

    // Fixed shared memory: per-stage barriers (full, sf_full, empty) + the TMEM-full barrier + the TMEM pointer
    static int get_smem_fixed(const int& num_stages) {
        return 8 * (3 * num_stages + 1) + 4;
    }

    static MXFP8Gemm1SMConfig get_config(const int& m, const int& n, const int& k) {
        // Block N: 128 by default. Override with `DG_MXFP8_1SM_BLOCK_N=64/128/256` to experiment
        int block_n = 128;
        if (const auto override_block_n = deep_jit::get_env<int>("DG_MXFP8_1SM_BLOCK_N"); override_block_n != 0) {
            DG_HOST_ASSERT(override_block_n == 64 or override_block_n == 128 or override_block_n == 256);
            block_n = override_block_n;
        }

        // As many stages as fit.
        // NOTES: this also keeps the kernel at one CTA per SM, which the tensor memory allocation relies on
        const int smem_per_stage = get_smem_per_stage(block_n);
        int num_stages = (SM100ArchSpec::smem_capacity - get_smem_fixed(0)) / smem_per_stage;
        while (num_stages > 1 and get_smem_fixed(num_stages) + num_stages * smem_per_stage > SM100ArchSpec::smem_capacity)
            -- num_stages;
        DG_HOST_ASSERT(num_stages >= 2);

        // A pipeline deeper than the K loop is pointless, but harmless
        const int smem_size = get_smem_fixed(num_stages) + num_stages * smem_per_stage;
        return {
            kBlockM, block_n, kBlockK,
            align(kBlockM, 128), align(block_n, 128),
            num_stages, smem_size, kNumThreads
        };
    }
};

} // namespace deep_gemm
