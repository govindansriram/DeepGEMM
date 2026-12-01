import os
import sys
import torch

import deep_gemm
from deep_gemm.utils import per_token_cast_to_fp8
from deep_gemm.utils.math import cast_back_from_fp8
from deep_gemm.testing import (
    assert_bitwise_equal, assert_check, bench_kineto, calc_diff, count_bytes, get_arch_major,
)


def quantize_mxfp8(x: torch.Tensor):
    # MXFP8: E4M3 data + one power-of-two (UE8M0) scale per 32 elements along K.
    # Returns `(data, float32 scales of shape [rows, K / 32])`. The library packs and transposes the
    # scales into the layout the tensor cores want
    return per_token_cast_to_fp8(x, use_ue8m0=True, gran_k=32)


def make_varied_input(rows: int, k: int) -> torch.Tensor:
    # Plain `torch.randn` produces the same UE8M0 scale (`2^-7`) for >91% of 32-element blocks.
    # Combine a wide per-row power-of-two scale (catches row-mapping / transpose / 2nd-SFB-group bugs
    # with no K-axis cancellation) with a moderate per-K-group scale (varies all 4 `sf_id` bytes and
    # K-blocks without large terms drowning out small ones in FP32 accumulation).
    row_exp = torch.randint(-5, 6, (rows, 1), device='cuda')
    k_exp = torch.randint(-2, 3, (rows, k // 32), device='cuda')
    scales = torch.exp2((row_exp + k_exp).float()).repeat_interleave(32, dim=1)
    return (torch.randn((rows, k), device='cuda', dtype=torch.float32) * scales).to(torch.bfloat16)


def reference(a, b):
    # Dequantize and multiply in fp32, so the only difference left is the kernel's own arithmetic
    a_f32 = cast_back_from_fp8(*a, gran_k=32)
    b_f32 = cast_back_from_fp8(*b, gran_k=32)
    return (a_f32 @ b_f32.t()).to(torch.bfloat16)


def check_output(d: torch.Tensor, a_q, b_q, label: str):
    # Compare against the dequantized fp32 reference:
    #   1. All outputs must be finite (catches unwritten `NaN`-poisoned boundary elements).
    #   2. Tight global `calc_diff < 1e-5` (there is no quantization noise between `d` and `ref`).
    #   3. Scale-invariant per-element check (<= 2 BF16 ULP + FP32 accumulation bound proportional to
    #      `||a_i||_2 * ||b_j||_2`), so a corrupted row or boundary column cannot hide in a large matrix.
    a_f32 = cast_back_from_fp8(*a_q, gran_k=32)
    b_f32 = cast_back_from_fp8(*b_q, gran_k=32)
    ref = (a_f32 @ b_f32.t()).to(torch.bfloat16)

    assert_check(torch.isfinite(d).all(), f'Non-finite output (unwritten/overflow) for {label}')

    diff = float(calc_diff(d, ref))
    assert_check(diff < 1e-5, f'MXFP8 1SM GEMM global diff mismatch for {label}: {diff=:.2e}')

    elem_scale = a_f32.norm(dim=1, keepdim=True) * b_f32.norm(dim=1, keepdim=True).t()
    err = (d.float() - ref.float()).abs()
    tol = 0.016 * ref.float().abs() + 1e-4 * elem_scale
    bad = err > tol
    if bad.any():
        worst_flat = (err / tol.clamp_min(1e-30)).argmax().item()
        r, c = divmod(worst_flat, d.size(1))
        assert_check(
            False,
            f'MXFP8 1SM GEMM element mismatch for {label}: {bad.sum().item()}/{d.numel()} bad, '
            f'worst at ({r}, {c}): d={d[r, c].item()}, ref={ref[r, c].item()}, '
            f'err={err[r, c].item():.3e}, tol={tol[r, c].item():.3e}',
        )
    max_ratio = float((err / tol.clamp_min(1e-30)).max())
    return diff, max_ratio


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
            a = make_varied_input(m, k)
            b = make_varied_input(n, k)
            a_q, b_q = quantize_mxfp8(a), quantize_mxfp8(b)

            # Poison `d` with NaN so any skipped epilogue store is caught immediately
            d = torch.full((m, n), float('nan'), device='cuda', dtype=torch.bfloat16)
            deep_gemm.mxfp8_gemm_1sm_nt(a_q, b_q, d)

            diff, max_ratio = check_output(d, a_q, b_q, f'{block_n=}, {m=}, {n=}, {k=}')
            print(f' > {block_n=:3}, {m=:5}, {n=:5}, {k=:5}: diff={diff:.2e}, max_err/tol={max_ratio:.3f}')
    del os.environ['DG_MXFP8_1SM_BLOCK_N']


def test_scale_layout() -> None:
    # Direct scale tests (bypassing `quantize_mxfp8`):
    #   A) Exact 1.0 FP8 payload with prime-patterned UE8M0 scales isolating each `sf_id` (0..3) and a
    #      ring-buffer-wrapped K-block; output is an exact power of two -> bitwise-equal check.
    #   B) Independent random FP8 data + independent random UE8M0 scales across all tile widths.
    print('Testing MXFP8 1SM GEMM scale layout (sf_id, transpose, UTCCP, independent scales):')
    torch.manual_seed(2)
    # m=160 (>128), n=280 (>256 -> hits 2nd 128-row SFB group for block_n=256, plus partial N),
    # k=1280 (10 k-blocks -> wraps `num_stages` for block_n=64/128/256).
    m, n, k = 160, 280, 1280
    num_groups = k // 32

    rows = torch.arange(m, device='cuda')[:, None]
    cols = torch.arange(n, device='cuda')[:, None]
    groups = torch.arange(num_groups, device='cuda')[None, :]
    sfa = torch.exp2((((rows * 3 + groups * 5) % 9) - 4).float())
    sfb = torch.exp2((((cols * 7 + groups * 11) % 7) - 3).float())
    b_ones = torch.ones((n, k), device='cuda', dtype=torch.float8_e4m3fn)

    prev = os.environ.get('DG_MXFP8_1SM_BLOCK_N')
    try:
        for block_n in (128, 64, 256):
            os.environ['DG_MXFP8_1SM_BLOCK_N'] = str(block_n)
            for g in (0, 1, 2, 3, num_groups - 1):
                a_mask = torch.zeros((m, k), device='cuda', dtype=torch.float8_e4m3fn)
                a_mask[:, g * 32:(g + 1) * 32] = 1.0
                d = torch.full((m, n), float('nan'), device='cuda', dtype=torch.bfloat16)
                deep_gemm.mxfp8_gemm_1sm_nt((a_mask, sfa), (b_ones, sfb), d)
                ref = reference((a_mask, sfa), (b_ones, sfb))
                assert_bitwise_equal(d, ref, f'scale isolation {block_n=}, k_group={g}')

            a_fp8 = torch.randn((m, k), device='cuda', dtype=torch.float32).to(torch.float8_e4m3fn)
            b_fp8 = torch.randn((n, k), device='cuda', dtype=torch.float32).to(torch.float8_e4m3fn)
            rand_sfa = torch.exp2((torch.randint(-5, 6, (m, 1), device='cuda') +
                                   torch.randint(-2, 3, (m, num_groups), device='cuda')).float())
            rand_sfb = torch.exp2((torch.randint(-5, 6, (n, 1), device='cuda') +
                                   torch.randint(-2, 3, (n, num_groups), device='cuda')).float())
            d = torch.full((m, n), float('nan'), device='cuda', dtype=torch.bfloat16)
            deep_gemm.mxfp8_gemm_1sm_nt((a_fp8, rand_sfa), (b_fp8, rand_sfb), d)
            diff, max_ratio = check_output(d, (a_fp8, rand_sfa), (b_fp8, rand_sfb), f'independent scales {block_n=}')
            print(f' > {block_n=:3}: sf_id/wrap bitwise OK; independent scales diff={diff:.2e}, max_err/tol={max_ratio:.3f}')
    finally:
        if prev is None:
            os.environ.pop('DG_MXFP8_1SM_BLOCK_N', None)
        else:
            os.environ['DG_MXFP8_1SM_BLOCK_N'] = prev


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
    test_scale_layout()
    test_matches_generic_kernel()
    test_performance()
