import os
import sys
import torch

import deep_gemm
from deep_gemm.utils import per_token_cast_to_fp8
from deep_gemm.utils.math import cast_back_from_fp8
from deep_gemm.testing import assert_check, bench_kineto, calc_diff, count_bytes, get_arch_major


def quantize_mxfp8(x: torch.Tensor):
    # MXFP8: E4M3 data + one power-of-two (UE8M0) scale per 32 elements along K.
    # Returns `(data, float32 scales of shape [rows, K / 32])`. The library packs and transposes the
    # scales into the layout the tensor cores want
    return per_token_cast_to_fp8(x, use_ue8m0=True, gran_k=32)


def reference(a, b):
    # Dequantize and multiply in fp32, so the only difference left is the kernel's own arithmetic
    a_f32 = cast_back_from_fp8(*a, gran_k=32)
    b_f32 = cast_back_from_fp8(*b, gran_k=32)
    return (a_f32 @ b_f32.t()).to(torch.bfloat16)


def test_correctness() -> None:
    print('Testing MXFP8 1SM GEMM correctness:')
    torch.manual_seed(0)
    # (m, n, k): single tile, multi-tile, partial M / N tiles, K = one k-block, deep K, skinny M
    shapes = [
        (128, 128, 128),
        (128, 128, 4096),
        (256, 512, 256),
        (1000, 2112, 1024),
        (4096, 4096, 4096),
        (192, 4096, 7168),
        (1, 4096, 512),
        (33, 24, 384),         # N smaller than one store chunk (N % 32 != 0)
        (200, 168, 256),       # N % 32 == 8
    ]
    # `DG_MXFP8_1SM_BLOCK_N` selects the tile width. Every width must give the same answer
    for block_n in (128, 64, 256):
        os.environ['DG_MXFP8_1SM_BLOCK_N'] = str(block_n)
        for m, n, k in shapes:
            a = torch.randn((m, k), device='cuda', dtype=torch.bfloat16)
            b = torch.randn((n, k), device='cuda', dtype=torch.bfloat16)
            a_q, b_q = quantize_mxfp8(a), quantize_mxfp8(b)

            d = torch.empty((m, n), device='cuda', dtype=torch.bfloat16)
            deep_gemm.mxfp8_gemm_1sm_nt(a_q, b_q, d)

            ref = reference(a_q, b_q)
            diff = calc_diff(d, ref)
            print(f' > {block_n=:3}, {m=:5}, {n=:5}, {k=:5}: diff={float(diff):.2e}')
            assert_check(diff < 1e-3, f'MXFP8 1SM GEMM mismatch for {block_n=}, {m=}, {n=}, {k=}: {diff=}')
    del os.environ['DG_MXFP8_1SM_BLOCK_N']


def test_matches_generic_kernel() -> None:
    # The library's own SM100 FP8 kernel can run the same recipe, which makes a good cross-check
    print('Cross-checking against `fp8_gemm_nt` with recipe (1, 32) x (1, 32):')
    torch.manual_seed(1)
    m, n, k = 2048, 4096, 2048
    a = torch.randn((m, k), device='cuda', dtype=torch.bfloat16)
    b = torch.randn((n, k), device='cuda', dtype=torch.bfloat16)
    a_q, b_q = quantize_mxfp8(a), quantize_mxfp8(b)

    d = torch.empty((m, n), device='cuda', dtype=torch.bfloat16)
    deep_gemm.mxfp8_gemm_1sm_nt(a_q, b_q, d)
    try:
        d_ref = torch.empty_like(d)
        deep_gemm.fp8_gemm_nt(a_q, b_q, d_ref, recipe_a=(1, 32), recipe_b=(1, 32))
    except Exception as e:  # The generic kernel may reject this recipe: informative only
        print(f' > skipped, the generic kernel raised: {type(e).__name__}: {str(e).splitlines()[0]}')
        return
    diff = calc_diff(d, d_ref)
    print(f' > diff vs generic kernel: {float(diff):.2e}')
    assert_check(diff < 1e-4, f'Mismatch vs generic kernel: {diff=}')


def test_performance() -> None:
    print('Benchmarking MXFP8 1SM GEMM:')
    for m, n, k in ((4096, 4096, 4096), (8192, 8192, 8192), (4096, 7168, 16384)):
        a = torch.randn((m, k), device='cuda', dtype=torch.bfloat16)
        b = torch.randn((n, k), device='cuda', dtype=torch.bfloat16)
        a_q, b_q = quantize_mxfp8(a), quantize_mxfp8(b)
        d = torch.empty((m, n), device='cuda', dtype=torch.bfloat16)

        # Pre-transform the scales once, like a real deployment, so only the GEMM is timed
        sfa = deep_gemm.transform_sf_into_required_layout(a_q[1], m, k, (1, 32))
        sfb = deep_gemm.transform_sf_into_required_layout(b_q[1], n, k, (1, 32))
        fn = lambda: deep_gemm.mxfp8_gemm_1sm_nt((a_q[0], sfa), (b_q[0], sfb), d)
        fn()
        t = bench_kineto(fn, 'sm100_mxfp8_gemm_1sm_impl')
        print(f' > {m=:5}, {n=:5}, {k=:5}: {t * 1e6:7.1f} us, {2 * m * n * k / t / 1e12:7.1f} TFLOPS, '
              f'{count_bytes(a_q[0], b_q[0], d) / 1e9 / t:6.0f} GB/s')


if __name__ == '__main__':
    torch.manual_seed(0)
    if get_arch_major() != 10:
        print('This kernel needs an SM100 GPU')
        sys.exit(0)

    test_correctness()
    test_matches_generic_kernel()
    test_performance()
