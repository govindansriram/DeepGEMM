#pragma once

#include <format>
#include <torch/python.h>

#include "../../runtime/runtime.hpp"
#include "../../utils/exception.hpp"
#include "../../utils/math.hpp"
#include "../heuristics/sm100_mxfp8_gemm_1sm.hpp"

#include "runtime_utils.hpp"

namespace deep_gemm {

// Host side of `sm100_mxfp8_gemm_1sm_impl`: renders the kernel instantiation, JIT-compiles it (cached on disk by
// the source text), and launches it
class SM100MXFP8Gemm1SMRuntime final {
public:
    struct Args {
        int m, n, k;
        std::string compiled_dims;
        MXFP8Gemm1SMConfig config;
        deep_jit::cuda::LaunchOptions options;

        void* d;
        int ld_d;
        CUtensorMap tensor_map_a;
        CUtensorMap tensor_map_b;
        CUtensorMap tensor_map_sfa;
        CUtensorMap tensor_map_sfb;
    };

    static void compile_and_launch(const Args& args) {
        // NOTES: a dimension that is not listed in `compiled_dims` is passed as 0, i.e. "read it at runtime"
        const auto kernel = jit->compile("sm100_mxfp8_gemm_1sm", std::format(R"(
#include <deep_gemm/impls/sm100_mxfp8_gemm_1sm.cuh>

using namespace deep_gemm;

static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&sm100_mxfp8_gemm_1sm_impl<
        {}, {}, {},
        {}, {}
    >);
}};
)",
            get_compiled_dim(args.m, 'm', args.compiled_dims),
            get_compiled_dim(args.n, 'n', args.compiled_dims),
            get_compiled_dim(args.k, 'k', args.compiled_dims),
            args.config.block_n, args.config.num_stages));

        // Launch. The argument order and types must match the kernel signature
        jit->launch(
            kernel, args.options,
            args.m, args.n, args.k,
            args.d, args.ld_d,
            args.tensor_map_a, args.tensor_map_b,
            args.tensor_map_sfa, args.tensor_map_sfb
        );
    }
};

// `a`, `b`: FP8 E4M3, K-major. `sfa`, `sfb`: packed UE8M0 scales (int32), already in the TMA-aligned MN-major layout
// (see `docs/scaling-factor-format.md`). `d`: BF16, row-major.
static void sm100_mxfp8_gemm_1sm(const torch::Tensor& a, const torch::Tensor& sfa,
                                 const torch::Tensor& b, const torch::Tensor& sfb,
                                 const torch::Tensor& d,
                                 const int& m, const int& n, const int& k,
                                 const std::string& compiled_dims) {
    using Heuristics = SM100MXFP8Gemm1SMHeuristics;
    const auto config = Heuristics::get_config(m, n, k);

    // TMA descriptors. A/B tiles use the 128B swizzle: one atom = one row of `block_k` FP8 elements
    constexpr int kSwizzleMode = 128;
    const auto tensor_map_a = make_tma_a_desc(cute::UMMA::Major::K, a, m, k,
                                              config.block_m, config.block_k,
                                              static_cast<int>(a.stride(-2)), 1, kSwizzleMode);
    const auto tensor_map_b = make_tma_b_desc(cute::UMMA::Major::K, b, n, k,
                                              config.block_n, config.block_k,
                                              static_cast<int>(b.stride(-2)), 1, kSwizzleMode);

    // Scales: a `[packed_sf_k, mn]` int32 tensor (`mn` contiguous), box = `sf_block_mn` x 1 (one packed word per row per k-block)
    const int sf_block_k = config.block_k / (Heuristics::kGranK * 4);
    const auto tensor_map_sfa = make_tma_sf_desc(cute::UMMA::Major::MN, sfa, m, k,
                                                 config.sf_block_m, Heuristics::kGranK, 1, 0, 0, false,
                                                 sf_block_k, static_cast<int>(sfa.stride(-1)));
    const auto tensor_map_sfb = make_tma_sf_desc(cute::UMMA::Major::MN, sfb, n, k,
                                                 config.sf_block_n, Heuristics::kGranK, 1, 0, 0, false,
                                                 sf_block_k, static_cast<int>(sfb.stride(-1)));

    // One CTA per output tile
    SM100MXFP8Gemm1SMRuntime::compile_and_launch({
        .m = m, .n = n, .k = k,
        .compiled_dims = compiled_dims,
        .config = config,
        .options = {
            .num_smem_bytes = config.smem_size,
            .grid_dim = dim3(ceil_div(n, config.block_n), ceil_div(m, config.block_m), 1),
            .block_dim = dim3(config.num_threads, 1, 1),
            .cluster_dim = dim3(1, 1, 1),
        },
        .d = d.data_ptr(),
        .ld_d = static_cast<int>(d.stride(-2)),
        .tensor_map_a = tensor_map_a,
        .tensor_map_b = tensor_map_b,
        .tensor_map_sfa = tensor_map_sfa,
        .tensor_map_sfb = tensor_map_sfb
    });
}

} // namespace deep_gemm
