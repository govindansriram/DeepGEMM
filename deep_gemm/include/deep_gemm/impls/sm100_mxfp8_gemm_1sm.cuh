#pragma once
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunknown-attributes"

// =====================================================================================================
// A teaching kernel: dense MXFP8 GEMM on one SM (`cta_group::1`), SM100 (Blackwell).
//
//      D[M, N] (bf16)  =  A[M, K] (e4m3, K-major)  @  B[N, K]^T (e4m3, K-major)
//
// with MX block scaling: every 32 consecutive K-elements of a row of A (or of B) share one UE8M0 scale
// (a pure power of two, stored as one byte). The scales are applied *inside* the tensor core
// (`tcgen05.mma ... kind::mxf8f6f4.block_scale`), so the mainloop never multiplies scales by hand.
//
// This is deliberately the smallest kernel that still contains every ingredient of the "real" one
// (`sm100_fp8_fp4_gemm_1d1d.cuh`). What was removed, and where to find it again:
//   - 2-CTA clusters / TMA multicast  -> `kNumMulticast`, `cta_group::2` MMA in the original
//   - persistent scheduling           -> `sched::Scheduler` in the original (here: one tile per CTA)
//   - accumulator double buffering    -> `kNumEpilogueStages` in the original (here: one TMEM stage)
//   - TMA-store epilogue              -> `epilogue::sm100_store_cd` (here: direct global stores)
//   - grouped / swap-AB / FP4 / bias / alpha / FP8 output variants
//
// ---- Tile shape --------------------------------------------------------------------------------------
//   kBlockM = 128 (the UMMA M of a 1-SM MMA), kBlockN = template parameter, kBlockK = 128.
//   One kBlockK step = 4 MMAs of K = 32; each MMA consumes exactly one 32-wide scale per row.
//
// ---- Warp roles (256 threads) ------------------------------------------------------------------------
//   warp 0       : TMA producer. Loads A, B (swizzled FP8 tiles) and SFA, SFB (packed scales).
//   warp 1       : MMA issuer. One elected thread issues UTCCP (scales: smem -> TMEM) and `tcgen05.mma`.
//   warp 2       : scale transposer (also allocates TMEM). Reshuffles scales in smem into the layout that
//                  the UTCCP copy instruction requires.
//   warp 3       : idle
//   warps 4 - 7  : epilogue. TMEM -> registers -> bf16 -> global memory.
//
// ---- The per-stage handshake (the part worth staring at) ---------------------------------------------
//
//   producer                      transposer                        MMA issuer
//   --------                      ----------                        ----------
//   wait(empty[s])
//   TMA SFA,SFB -> sf_full[s]
//   TMA A,B     -> full[s]
//                                 wait(sf_full[s])
//                                 transpose SFA,SFB in smem
//                                 arrive(full[s])    (32 lanes)
//                                                                    wait(full[s])   <- A, B and SF ready
//                                                                    UTCCP SFA,SFB: smem -> TMEM
//                                                                    4 x tcgen05.mma (accumulate in TMEM)
//                                                                    commit -> empty[s]   (frees the stage)
//                                                                    (last k-block) commit -> tmem_full
//                                                                                          epilogue wakes up
//
//   `full[s]` therefore counts 1 + 32 arrivals: the producer's `arrive_and_expect_tx` (which also waits
//   for the A/B bytes) plus one arrival per lane of the transposer warp.
//
// ---- Tensor memory (TMEM) map, in 32-bit columns ----------------------------------------------------
//   [ 0, kBlockN)                         fp32 accumulator, 128 lanes (= rows of the tile)
//   [kBlockN, +kSFBlockM / 32)            scales of A for the *current* k-block (4 columns)
//   [.., +kSFBlockN / 32)                 scales of B for the *current* k-block
//   One 32-bit TMEM word holds the 4 scale bytes of one row for the 4 K-groups of a k-block; the MMA picks
//   the byte through `sf_id` (see `make_runtime_instr_desc_with_sf_id`).
// =====================================================================================================

// Scales come in MN major not K major for easier TMA loads
// Add group_k_tiles 

#include <cuda_bf16.h>

#include <cute/arch/tmem_allocator_sm100.hpp>
#include <cutlass/arch/barrier.h>
#include <cutlass/numeric_types.h>

#include <deep_gemm/common/exception.cuh>
#include <deep_gemm/common/math.cuh>
#include <deep_gemm/common/tma_copy.cuh>
#include <deep_gemm/common/utils.cuh>
#include <deep_gemm/mma/sm100.cuh>
#include <deep_gemm/ptx/ld_st.cuh>
#include <deep_gemm/ptx/tcgen05.cuh>
#include <deep_gemm/ptx/utils.cuh>

namespace deep_gemm {

// NOTES: `kShape*` are compile-time problem sizes, or 0 for "read the runtime argument"
template <uint32_t kShapeM, uint32_t kShapeN, uint32_t kShapeK,
          uint32_t kBlockN, uint32_t kNumStages>
CUTLASS_GLOBAL void __launch_bounds__(256, 1)
sm100_mxfp8_gemm_1sm_impl(uint32_t shape_m, uint32_t shape_n, uint32_t shape_k,
                          cutlass::bfloat16_t* gmem_d, uint32_t ld_d,
                          const __grid_constant__ cute::TmaDescriptor tensor_map_a,
                          const __grid_constant__ cute::TmaDescriptor tensor_map_b,
                          const __grid_constant__ cute::TmaDescriptor tensor_map_sfa,
                          const __grid_constant__ cute::TmaDescriptor tensor_map_sfb) {
#if (defined(__CUDA_ARCH__) and (__CUDA_ARCH__ >= 1000)) or defined(__CLION_IDE__)
    using BarrierType = cutlass::arch::ClusterTransactionBarrier;
    using TmemAllocatorType = cute::TMEM::Allocator1Sm;
    using ADType = cutlass::float_e4m3_t;
    using BDType = cutlass::float_e4m3_t;

    // ---- Configs ------------------------------------------------------------------------------------
    // Both A and B are k major matrices
    constexpr auto kMatrixMajor = cute::UMMA::Major::K;

    // MMA: a 1-SM `tcgen05.mma` computes a 128 x kUmmaN tile, consuming kUmmaK = 32 elements of K
    constexpr uint32_t kBlockM = 128;
    constexpr uint32_t kBlockK = 128;
    constexpr uint32_t kUmmaM = kBlockM;
    constexpr uint32_t kUmmaN = kBlockN;
    constexpr uint32_t kUmmaK = 32;
    DG_STATIC_ASSERT(kBlockN % 32 == 0 and 32 <= kBlockN and kBlockN <= 256, "Invalid block N");
    DG_STATIC_ASSERT(kBlockK % kUmmaK == 0, "Block K must be divisible by UMMA K");

    // Shared memory swizzling: a 128-element FP8 row is exactly one 128-byte swizzle atom,
    // so a stage tile is `kBlockM` rows of one atom each, and the K axis never needs a second atom
    constexpr uint32_t kSwizzleMode = 128;
    DG_STATIC_ASSERT(kSwizzleMode == kBlockK * sizeof(ADType), "K-major swizzle must span exactly kBlockK");

    // Scale factors. The GMEM format is `int32` = 4 packed UE8M0 bytes = scales of 4 consecutive K-groups of 32,
    // i.e. one int32 per row per 128 K, which is exactly one k-block. Hence `kSFBlockK == 1`.
    // UTCCP copies in units of 128 rows, so row counts are rounded up to 128.
    constexpr uint32_t kGranK = 32;
    constexpr uint32_t kNumUTCCPAlignedElems = 128;
    constexpr uint32_t kSFBlockM = math::constexpr_align(kBlockM, kNumUTCCPAlignedElems);
    constexpr uint32_t kSFBlockN = math::constexpr_align(kBlockN, kNumUTCCPAlignedElems);
    constexpr uint32_t kSFBlockK = kBlockK / (kGranK * 4);
    DG_STATIC_ASSERT(kSFBlockK == 1, "This kernel assumes one packed SF word per k-block");

    // Tensor memory columns
    constexpr uint32_t kNumAccumTmemCols = kUmmaN;

    // A: https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-mma-scale-factor-a-layout-1x
    // B: https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-mma-scale-factor-b-layout-1x

    // How to read the layout map. Every column is one 32bit column in TMEM. Scale factors are 8 bit so we can fit
    // at most 4 scales per column. All Scale factors in a single column per lane are consecutive, i.e are scales for
    // consecutive values in smem. Scale factors rows do not span the 128 lanes of TMEM instead all 128 rows are reprented
    // in 32 row pairs, I.E the stride between columns is 32 rows, while the stride between rows is 1. This gets replicated
    // across TMEM when copying from SMEM. When reading layouts different colors signal what one UMMA will read when its 
    // its processing scale data.

    constexpr uint32_t kNumSFATmemCols = kSFBlockM / 32;
    constexpr uint32_t kNumSFBTmemCols = kSFBlockN / 32;
    constexpr uint32_t kTmemStartColOfSFA = kNumAccumTmemCols;
    constexpr uint32_t kTmemStartColOfSFB = kTmemStartColOfSFA + kNumSFATmemCols;
    constexpr uint32_t kNumTmemCols = utils::get_num_aligned_tmem_cols<kNumAccumTmemCols + kNumSFATmemCols + kNumSFBTmemCols>();
    DG_STATIC_ASSERT(32 <= kNumTmemCols and kNumTmemCols <= 512, "Invalid tensor memory columns");

    // Threads: warps 0-3 do producer / MMA / transpose work, warps 4-7 are the epilogue
    constexpr uint32_t kNumNonEpilogueThreads = 128;
    constexpr uint32_t kNumEpilogueThreads = 128;
    DG_STATIC_ASSERT(kNumEpilogueThreads == kBlockM, "One epilogue thread per accumulator row");

    // ---- Shared memory layout -----------------------------------------------------------------------
    // NOTES: a and b tiles must be 1024-byte aligned for the 128B swizzle pattern (8 rows x 128 B)
    struct alignas(1024) SharedStorage {
        ADType a[kNumStages][kBlockM * kBlockK];
        BDType b[kNumStages][kBlockN * kBlockK];
        uint32_t sfa[kNumStages][kSFBlockM * kSFBlockK];
        uint32_t sfb[kNumStages][kSFBlockN * kSFBlockK];
        BarrierType full_barriers[kNumStages];      // A, B arrived and SFs were transposed
        BarrierType sf_full_barriers[kNumStages];   // SFs arrived (before transposition)
        BarrierType empty_barriers[kNumStages];     // The MMA no longer reads this stage
        BarrierType tmem_full_barrier;              // The accumulator is complete
        uint32_t tmem_ptr;                      // Written by the TMEM allocator
    };
    DG_STATIC_ASSERT(sizeof(ADType[kBlockM * kBlockK]) % 1024 == 0 and
                     sizeof(BDType[kBlockN * kBlockK]) % 1024 == 0, "Stage tiles must keep 1024B alignment");
    extern __shared__ __align__(1024) uint8_t smem_buffer[];
    auto& smem = *reinterpret_cast<SharedStorage*>(smem_buffer);

    // ---- Setup --------------------------------------------------------------------------------------
    const auto warp_idx = cutlass::canonical_warp_idx_sync();
    const auto lane_idx = ptx::get_lane_idx();
    const auto epilogue_warp_idx = warp_idx - kNumNonEpilogueThreads / 32;

    // Prefetch TMA descriptors at the very beginning
    if (warp_idx == 0) {
        cute::prefetch_tma_descriptor(&tensor_map_a);
        cute::prefetch_tma_descriptor(&tensor_map_b);
        cute::prefetch_tma_descriptor(&tensor_map_sfa);
        cute::prefetch_tma_descriptor(&tensor_map_sfb);
    }

    // Overwrite shape constants if the compiler gives
    shape_m = kShapeM != 0 ? kShapeM : shape_m;
    shape_n = kShapeN != 0 ? kShapeN : shape_n;
    shape_k = kShapeK != 0 ? kShapeK : shape_k;

    // One output tile per CTA (no persistence): `blockIdx.x` walks N so that CTAs which are
    // adjacent in launch order share the same A tile in L2
    const uint32_t m_block_idx = blockIdx.y;
    const uint32_t n_block_idx = blockIdx.x;
    const uint32_t num_k_blocks = math::ceil_div(shape_k, kBlockK);

    if (warp_idx == 1 and cute::elect_one_sync()) {
        #pragma unroll
        for (uint32_t i = 0; i < kNumStages; ++ i) {
            smem.sf_full_barriers[i].init(1);                       // 1 TMA producer arrival
            smem.empty_barriers[i].init(1);                         // 1 MMA commit
            smem.full_barriers[i].init(1 + 32 * kSFBlockK);        // 1 TMA producer + 32 transposer lanes
        }
        smem.tmem_full_barrier.init(1);                             // 1 MMA commit

        // Make initialized barrier visible in async proxy
        cutlass::arch::fence_barrier_init();
    } else if (warp_idx == 2) {
        // Allocate tensor memory (warp-wide instruction)
        TmemAllocatorType().allocate(kNumTmemCols, &smem.tmem_ptr);
    }
    __syncthreads();

    // Wait for the primary kernel when launched with programmatic dependent launch (no-op otherwise)
    cudaGridDependencySynchronize();

    // The TMEM base address chosen by the allocator (column offsets below are relative to it)
    const uint32_t tmem_base = ptx::ld_shared(&smem.tmem_ptr);

    // Pipeline position, tracked independently by each role (each warp runs its own copy)
    uint32_t stage_idx = 0, phase = 0;
    auto advance_pipeline = [&](uint32_t& k_block_idx) {
        ++ k_block_idx;

        // Flip the phase only after wrapping around to the first stage
        stage_idx = stage_idx == kNumStages - 1 ? 0 : stage_idx + 1;
        phase ^= stage_idx == 0;
    };

    // ---- Role dispatch ------------------------------------------------------------------------------
    if (warp_idx == 0 and cute::elect_one_sync()) {
        // ======== TMA producer ========
        constexpr uint32_t kNumABBytesPerStage = (kBlockM + kBlockN) * kBlockK * sizeof(ADType);
        constexpr uint32_t kNumSFBytesPerStage = (kSFBlockM + kSFBlockN) * kSFBlockK * sizeof(uint32_t);

        for (uint32_t k_block_idx = 0; k_block_idx < num_k_blocks; advance_pipeline(k_block_idx)) {
            // Wait until the MMA released this stage (the first lap passes immediately: `phase ^ 1`)
            smem.empty_barriers[stage_idx].wait(phase ^ 1);

            // Scale factors first, so that the transposer can work while A/B are still in flight.
            // The SF tensor is `[packed_sf_k, mn]` with `mn` contiguous, hence (inner = mn, outer = k)
            tma::copy<kSFBlockM, kSFBlockK, 0>(&tensor_map_sfa, &smem.sf_full_barriers[stage_idx], smem.sfa[stage_idx],
                                                 m_block_idx * kBlockM, k_block_idx * kSFBlockK);
            tma::copy<kSFBlockN, kSFBlockK, 0>(&tensor_map_sfb, &smem.sf_full_barriers[stage_idx], smem.sfb[stage_idx],
                                                 n_block_idx * kBlockN, k_block_idx * kSFBlockK);
            smem.sf_full_barriers[stage_idx].arrive_and_expect_tx(kNumSFBytesPerStage);

            // A and B tiles: box = (kBlockK inner, rows outer), 128B swizzled
            tma::copy<kBlockK, kBlockM, kSwizzleMode, ADType>(&tensor_map_a, &smem.full_barriers[stage_idx], smem.a[stage_idx],
                                                                 k_block_idx * kBlockK, m_block_idx * kBlockM);
            tma::copy<kBlockK, kBlockN, kSwizzleMode, BDType>(&tensor_map_b, &smem.full_barriers[stage_idx], smem.b[stage_idx],
                                                                 k_block_idx * kBlockK, n_block_idx * kBlockN);
            smem.full_barriers[stage_idx].arrive_and_expect_tx(kNumABBytesPerStage);
        }
    } else if (warp_idx == 1) {
        // ======== MMA issuer ========
        // Instruction descriptor: operand types, MMA shape, majorness. The scale-factor ids are patched in per MMA.
        auto instr_desc = cute::UMMA::make_instr_desc_block_scaled<ADType, BDType, float, cutlass::float_ue8m0_t,
                                                                   kUmmaM, kUmmaN, kMatrixMajor, kMatrixMajor>();
        auto sf_desc = mma::sm100::make_sf_desc(nullptr);

        for (uint32_t k_block_idx = 0; k_block_idx < num_k_blocks; advance_pipeline(k_block_idx)) {
            // Wait A/B TMA arrival and scale transposition
            smem.full_barriers[stage_idx].wait(phase);
            ptx::tcgen05_after_thread_sync();

            if (cute::elect_one_sync()) {
                // Copy this stage's scales from shared memory into tensor memory (UTCCP).
                // NOTES: `tcgen05.cp` and `tcgen05.mma` issued by one thread execute in order, so overwriting the
                //        same TMEM columns for every k-block is safe: it lands after the previous k-block's MMAs read them
                #pragma unroll
                for (uint32_t i = 0; i < kSFBlockM / kNumUTCCPAlignedElems; ++ i) {
                    mma::sm100::replace_smem_desc_addr(sf_desc, smem.sfa[stage_idx] + i * kNumUTCCPAlignedElems);
                    cute::SM100_UTCCP_4x32dp128bit_1cta::copy(sf_desc, tmem_base + kTmemStartColOfSFA + i * 4);
                }
                #pragma unroll
                for (uint32_t i = 0; i < kSFBlockN / kNumUTCCPAlignedElems; ++ i) {
                    mma::sm100::replace_smem_desc_addr(sf_desc, smem.sfb[stage_idx] + i * kNumUTCCPAlignedElems);
                    cute::SM100_UTCCP_4x32dp128bit_1cta::copy(sf_desc, tmem_base + kTmemStartColOfSFB + i * 4);
                }

                // One k-block = kBlockK / kUmmaK MMAs. MMA number `j` consumes K in [32 j, 32 j + 32), whose scale is
                // byte `j` of the packed SF word, so `sf_id = j` for both operands
                #pragma unroll
                for (uint32_t umma_k_idx = 0; umma_k_idx < kBlockK / kUmmaK; ++ umma_k_idx) {
                    const auto runtime_instr_desc = mma::sm100::make_runtime_instr_desc_with_sf_id(instr_desc, umma_k_idx, umma_k_idx);

                    // Shared memory descriptors, advanced along K inside the swizzle atom (+32 bytes per kUmmaK)
                    const auto a_desc = mma::sm100::make_umma_desc<kMatrixMajor, kBlockM, kBlockK, kSwizzleMode>(
                        smem.a[stage_idx], 0, umma_k_idx * kUmmaK);
                    const auto b_desc = mma::sm100::make_umma_desc<kMatrixMajor, kBlockN, kBlockK, kSwizzleMode>(
                        smem.b[stage_idx], 0, umma_k_idx * kUmmaK);

                    // The very first MMA of the tile overwrites the accumulator, all later ones accumulate
                    const uint32_t accumulate = (k_block_idx > 0 or umma_k_idx > 0) ? 1 : 0;
                    ptx::SM100_MMA_MXF8F6F4_SS::fma(a_desc, b_desc, tmem_base, accumulate, runtime_instr_desc,
                                                    tmem_base + kTmemStartColOfSFA, tmem_base + kTmemStartColOfSFB);
                }
            }
            __syncwarp();

            // Commit: the mbarrier is arrived once all previously issued MMAs / copies have finished reading smem.
            // NOTES: `umma_arrive` elects one lane internally. No explicit `tcgen05.fence::before_thread_sync` is needed,
            //        as it is implied by `tcgen05.commit`
            cutlass::arch::umma_arrive(reinterpret_cast<uint64_t*>(&smem.empty_barriers[stage_idx]));
            if (k_block_idx == num_k_blocks - 1)
                cutlass::arch::umma_arrive(reinterpret_cast<uint64_t*>(&smem.tmem_full_barrier));
            __syncwarp();
        }
    } else if (warp_idx == 2) {

        auto sfa_ptr = cute::make_smem_ptr(&smem.sfa[0][0]);
        auto sfb_ptr = cute::make_smem_ptr(&smem.sfb[0][0]);

        cute::Tensor pre_t_sfa_tensor = cute::make_tensor(
            sfa_ptr,
            cute::make_layout(
                make_shape(cute::Int<kNumStages>(), cute::Int<kSFBlockM>(), cute::_1{}), cute::LayoutRight{}
            )
        );

        cute::Tensor pre_t_sfb_tensor = cute::make_tensor(
            sfb_ptr,
            cute::make_layout(
                make_shape(cute::Int<kNumStages>(), cute::Int<kSFBlockN>(), cute::_1{}), cute::LayoutRight{}
            )
        );

        cute::Tensor post_t_sfa_tensor = cute::make_tensor(
            sfa_ptr,
            cute::make_layout(
                make_shape(cute::Int<kNumStages>(), cute::Int<32>(), cute::Int<kSFBlockM / 32>()), cute::LayoutRight{}
            )
        );

        // The smem layout in which data will be copied to TMEM
        // Tiles of 32x4 matrices stacked across columns
        cute::Tensor post_t_sfb_tensor = cute::make_tensor(
            sfb_ptr,
            cute::make_layout(
                cute::make_shape(cute::Int<kNumStages>{}, cute::Int<32>{},
                                 cute::make_shape(cute::Int<kNumUTCCPAlignedElems / 32>{},
                                                  cute::Int<kSFBlockN / kNumUTCCPAlignedElems>{})),
                cute::make_stride(cute::Int<kSFBlockN>{}, cute::Int<kNumUTCCPAlignedElems / 32>{},
                                  cute::make_stride(cute::Int<1>{}, cute::Int<kNumUTCCPAlignedElems>{}))
            )
        );

        // NOTES: `cute::Tensor x = ...` only deduces from another tensor, shapes and layouts are plain `auto`
        using cute::_;
        constexpr auto pre_tiler = cute::make_shape(cute::Int<kNumUTCCPAlignedElems>{}, cute::Int<kSFBlockK>{});
        constexpr auto post_tiler = cute::make_shape(cute::Int<32>{}, cute::Int<kNumUTCCPAlignedElems / 32>{});
        constexpr auto tv_layout = cute::make_layout(cute::make_shape(cute::Int<32>{}, cute::Int<1>{}));

        // Transposes, in place, every 128-scale group of the current stage for one operand. `pre_tensor` is the TMA
        // row order view and `post_tensor` the UTCCP order view of the same words, both indexed as (stage, ...)
        auto transpose_groups = [&](const auto& pre_tensor, const auto& post_tensor) {
            cute::Tensor pre_tile = pre_tensor(stage_idx, _, _);
            cute::Tensor post_tile = post_tensor(stage_idx, _, _);

            // Slice into 128-scale groups: pre (128, 1, groups), post (32 lanes, 4 columns, groups)
            cute::Tensor pre_sliced = cute::local_tile(pre_tile, pre_tiler, cute::make_coord(_, 0));
            cute::Tensor post_sliced = cute::local_tile(post_tile, post_tiler, cute::make_coord(0, _));

            // One iteration per 128-row group (the last mode of the slices): 1 for SFA, `kSFBlockN / 128` for SFB
            #pragma unroll
            for (uint32_t group_idx = 0; group_idx < cute::size<2>(pre_sliced); ++ group_idx) {
                // NOTES: `local_tile` flattens its result to (tile modes..., `_` modes), so the group is the last mode
                cute::Tensor pre_group = pre_sliced(_, _, group_idx);      // (128, 1): scales in TMA row order
                cute::Tensor post_group = post_sliced(_, _, group_idx);    // (32 lanes, 4 columns) in UTCCP order

                // Each lane's share. pre: elements `lane + 32 * i`, post: coordinates `(lane, i)` = word `4 * lane + i`
                cute::Tensor pre_thr = cute::local_partition(pre_group, tv_layout, lane_idx);
                cute::Tensor post_thr = cute::local_partition(post_group, tv_layout, lane_idx);

                // `pre` and `post` alias the same words, so stage through registers:
                // every lane reads, the warp syncs, then every lane writes
                cute::Tensor frag = cute::make_fragment_like(post_thr);
                cute::copy(pre_thr, frag);
                __syncwarp();
                cute::copy(frag, post_thr);
            }
        };

        for (uint32_t k_block_idx = 0; k_block_idx < num_k_blocks; advance_pipeline(k_block_idx)) {
            smem.sf_full_barriers[stage_idx].wait(phase);

            transpose_groups(pre_t_sfa_tensor, post_t_sfa_tensor);    // SFA: one group (`kBlockM` is 128)
            transpose_groups(pre_t_sfb_tensor, post_t_sfb_tensor);    // SFB: one or two groups, depending on `kSFBlockN`

            // Make the generic-proxy shared memory writes visible to the async proxy (UTCCP) before signalling
            cutlass::arch::fence_view_async_shared();
            smem.full_barriers[stage_idx].arrive(0u);
        }
    } else if (warp_idx >= kNumNonEpilogueThreads / 32) {
        // ======== Epilogue: TMEM -> registers -> bf16 -> global memory ========
        // A warp may only touch the TMEM lanes of its quadrant (`warp_idx % 4`), which matches `epilogue_warp_idx`
        // here, so thread `lane` of warp `w` owns accumulator row `32 * w + lane`. The hardware ignores the lane bits
        // of the address given to `tcgen05.ld`, so only the column offset is needed.
        smem.tmem_full_barrier.wait(0);
        ptx::tcgen05_after_thread_sync();

        const uint32_t row_idx = m_block_idx * kBlockM + epilogue_warp_idx * 32 + lane_idx;
        constexpr uint32_t kNumElemsPerLoad = 32;

        // D as a (rows, columns) tensor of bf16. `ld_d` is a multiple of 8, so every 8-element vector is 16-byte aligned
        cute::Tensor mD = cute::make_tensor(cute::make_gmem_ptr(gmem_d), cute::make_shape(shape_m, shape_n),
                                            cute::make_stride(static_cast<uint64_t>(ld_d), cute::Int<1>{}));

        #pragma unroll
        for (uint32_t col = 0; col < kBlockN; col += kNumElemsPerLoad) {
            // Load 32 consecutive fp32 accumulators of this thread's row, into a register fragment
            cute::Tensor values = cute::make_tensor<uint32_t>(cute::Int<kNumElemsPerLoad>{});
            [&]<size_t... Is>(cute::index_sequence<Is...>) {
                cute::SM100_TMEM_LOAD_32dp32b32x::copy(tmem_base + col, values(Is)...);
            }(cute::make_index_sequence<kNumElemsPerLoad>{});
            cutlass::arch::fence_view_async_tmem_load();

            // Convert to bf16: 32 fp32 values -> 32 bf16 values, two at a time
            cute::Tensor acc = cute::recast<float>(values);                                  // same registers, as fp32
            cute::Tensor out = cute::make_tensor<cutlass::bfloat16_t>(cute::Int<kNumElemsPerLoad>{});
            cute::Tensor out_pairs = cute::recast<__nv_bfloat162>(out);
            #pragma unroll
            for (uint32_t i = 0; i < kNumElemsPerLoad / 2; ++ i)
                out_pairs(i) = __floats2bfloat162_rn(acc(2 * i), acc(2 * i + 1));

            cute::Tensor gD = cute::local_tile(mD(row_idx, cute::_), cute::Int<kNumElemsPerLoad>{},
                                               (n_block_idx * kBlockN + col) / kNumElemsPerLoad);


            cute::Tensor gD_vecs = cute::zipped_divide(gD, cute::Int<8>{});                  // ((8), 4): mode 0 is one vector
            cute::Tensor rD_vecs = cute::zipped_divide(out, cute::Int<8>{});
            #pragma unroll
            for (uint32_t i = 0; i < cute::size<1>(gD_vecs); ++ i) {
                if (row_idx < shape_m and n_block_idx * kBlockN + col + i * 8 < shape_n) {
                    cute::Tensor src_vec = rD_vecs(cute::_, i);
                    cute::Tensor dst_vec = gD_vecs(cute::_, i);
                    cute::copy_aligned(src_vec, dst_vec);                                    // CuTe picks the vector width
                }
            }
        }

        // All TMEM reads are done
        ptx::tcgen05_before_thread_sync();
    }

    // ---- Teardown -----------------------------------------------------------------------------------
    __syncthreads();

    // Deallocate tensor memory (warp-wide instruction)
    if (warp_idx == 0) {
        ptx::tcgen05_after_thread_sync();
        TmemAllocatorType().free(tmem_base, kNumTmemCols);
    }

#else
    if (blockIdx.x == 0 and threadIdx.x == 0)
        DG_DEVICE_ASSERT(false and "This kernel only support sm_100f");
#endif
}

};  // namespace deep_gemm

#pragma clang diagnostic pop
