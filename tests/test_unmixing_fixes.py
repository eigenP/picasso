"""Regression tests verifying principled fixes in picasso.unmixing."""

from __future__ import annotations

import numpy as np
import pytest

from picasso.unmixing import (
    _downscale_local_any,
    _downscale_local_mean,
    compute_unmixing_matrix,
    mutual_information,
    select_representative_pixels,
)


def _normalized_residual(U_est: np.ndarray, M_true: np.ndarray) -> np.ndarray:
    R = U_est @ M_true
    diag = np.diag(R)
    return R / diag[:, None]


def test_stokes_cascade_allows_positive_offdiagonals():
    """Verify 3-channel & 4-channel Stokes cascades recover positive U_true entries."""
    rng = np.random.default_rng(123)
    n_pixels = 25_000

    # 3-channel cascade: 0 -> 1 -> 2 with zero direct 0 -> 2 bleed (U_true[2, 0] > 0)
    s3 = rng.gamma(2.0, 2.0, size=(3, n_pixels))
    M3 = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.45, 1.0, 0.0],
            [0.0, 0.45, 1.0],
        ],
        dtype=np.float64,
    )
    mixed3 = (M3 @ s3).reshape(3, n_pixels, 1)

    for m_theo in (None, M3):
        U_est3 = compute_unmixing_matrix(
            list(mixed3),
            quantile=0.0,
            max_samples=n_pixels,
            theoretical_mixing_matrix=m_theo,
        )
        assert U_est3[2, 0] > 0.12, f"Expected positive U[2, 0], got {U_est3[2, 0]}"
        R3 = _normalized_residual(U_est3, M3)
        off3 = ~np.eye(3, dtype=bool)
        assert np.mean(np.abs(R3[off3])) < 0.03

    # 4-channel cascade with weak direct + multi-hop spillover
    s4 = rng.gamma(2.0, 2.0, size=(4, n_pixels))
    M4 = np.array(
        [
            [1.0, 0.05, 0.0, 0.0],
            [0.40, 1.0, 0.05, 0.0],
            [0.08, 0.40, 1.0, 0.05],
            [0.01, 0.08, 0.40, 1.0],
        ],
        dtype=np.float64,
    )
    mixed4 = (M4 @ s4).reshape(4, n_pixels, 1)
    U_est4 = compute_unmixing_matrix(list(mixed4), quantile=0.0, max_samples=n_pixels)
    R4 = _normalized_residual(U_est4, M4)
    off4 = ~np.eye(4, dtype=bool)
    assert U_est4[2, 0] > 0.03
    assert np.mean(np.abs(R4[off4])) < 0.03


def test_independent_channel_scale_equivariance_and_gain_mismatch():
    """Verify U(D I) == D U(I) D^-1 and recovery when M_eff > 1.0 under gain mismatch."""
    rng = np.random.default_rng(456)
    n_pixels = 20_000
    s1 = rng.gamma(2.0, 2.0, n_pixels)
    s2 = rng.gamma(2.0, 2.0, n_pixels)
    M = np.array([[1.0, 0.0], [0.30, 1.0]], dtype=np.float64)
    mixed = M @ np.stack([s1, s2])

    # Apply 10x detector gain to channel 2 -> M_eff[1, 0] = 3.0 > 1.0
    D = np.diag([1.0, 10.0])
    gained = (D @ mixed).reshape(2, n_pixels, 1)
    U_gain = compute_unmixing_matrix(list(gained), quantile=0.0, max_samples=n_pixels)
    assert np.isclose(U_gain[1, 0], -3.0, atol=0.25)
    assert np.isclose(U_gain[0, 1], 0.0, atol=0.03)

    # 3-channel independent diagonal scale equivariance (10x span, M_eff[1, 0] = 1.2 > 1.0)
    s3 = rng.gamma(2.0, 2.0, size=(3, n_pixels))
    M3 = np.array(
        [
            [1.0, 0.2, 0.05],
            [0.3, 1.0, 0.25],
            [0.05, 0.3, 1.0],
        ],
        dtype=np.float64,
    )
    base3 = (M3 @ s3).reshape(3, n_pixels, 1)
    scales3 = np.array([0.5, 2.0, 5.0], dtype=np.float64)
    D3 = np.diag(scales3)
    D3_inv = np.diag(1.0 / scales3)

    U_base3 = compute_unmixing_matrix(list(base3), quantile=0.0, max_samples=n_pixels)
    U_scaled3 = compute_unmixing_matrix(
        list((D3 @ base3.reshape(3, -1)).reshape(3, n_pixels, 1)),
        quantile=0.0,
        max_samples=n_pixels,
    )
    expected3 = D3 @ U_base3 @ D3_inv
    np.testing.assert_allclose(U_scaled3, expected3, rtol=0.08, atol=0.08)


def test_uint16_saturation_masking_preserved_with_downscale():
    """Verify saturated uint16 pixels remain masked when downscale is active."""
    # 1. Unit check: single 65535 pixel in one 2x2 block excludes the entire downscaled block
    img0 = np.full((4, 4), 1_000, dtype=np.uint16)
    img1 = np.full((4, 4), 2_000, dtype=np.uint16)
    img0[0, 0] = 65535
    sat_ds = _downscale_local_any(img0 == 65535, (2, 2))
    assert sat_ds.shape == (2, 2)
    assert bool(sat_ds[0, 0]) is True
    assert int(sat_ds.sum()) == 1

    ds_imgs = [_downscale_local_mean(img0, (2, 2)), _downscale_local_mean(img1, (2, 2))]
    selected = select_representative_pixels(
        ds_imgs,
        quantile=0.0,
        min_samples=0,
        saturated_mask=sat_ds,
    )
    assert selected.shape[1] == 3

    # 2. End-to-end check on 256x256 (128x128 blocks repeated 2x2) with 5% single-pixel uint16 saturation
    rng = np.random.default_rng(789)
    s0_blk = rng.gamma(2.0, 1.0, size=(128, 128)) + 0.1
    s1_blk = rng.gamma(2.0, 1.0, size=(128, 128)) + 0.1
    s0 = np.repeat(np.repeat(s0_blk, 2, axis=0), 2, axis=1)
    s1 = np.repeat(np.repeat(s1_blk, 2, axis=0), 2, axis=1)
    M = np.array([[1.0, 0.10], [0.35, 1.0]], dtype=np.float64)

    m0 = s0 + 0.10 * s1
    m1 = 0.35 * s0 + s1
    scale = 45_000.0 / max(float(m0.max()), float(m1.max()))
    q0 = np.clip(np.rint(m0 * scale), 0, 65535).astype(np.uint16)
    q1 = np.clip(np.rint(m1 * scale), 0, 65535).astype(np.uint16)

    n_blocks = 128 * 128
    sat_blocks = rng.choice(n_blocks, size=int(0.05 * n_blocks), replace=False)
    by = sat_blocks // 128
    bx = sat_blocks % 128
    q0[2 * by, 2 * bx] = 65535

    U_ds = compute_unmixing_matrix(
        [q0, q1],
        downscale=2,
        quantile=0.0,
        max_iters=200,
    )
    R_ds = _normalized_residual(U_ds, M)
    off = ~np.eye(2, dtype=bool)
    assert np.mean(np.abs(R_ds[off])) < 0.05


@pytest.mark.parametrize("method", ["marginal_entropy", "mutual_information"])
def test_hot_pixel_outlier_immunity(method: str):
    """Verify isolated 20x hot-pixel outliers do not collapse unmixing."""
    rng = np.random.default_rng(1010)
    n_pixels = 20_000
    s0 = rng.gamma(2.0, 1.5, n_pixels) + 0.2
    s1 = rng.gamma(2.0, 1.5, n_pixels) + 0.2
    M = np.array([[1.0, 0.10], [0.30, 1.0]], dtype=np.float64)
    mixed = M @ np.stack([s0, s1])

    for c in range(2):
        idx = rng.choice(n_pixels, size=10, replace=False)
        mixed[c, idx] = 20.0 * float(np.max(mixed[c]))

    U_est = compute_unmixing_matrix(
        list(mixed.reshape(2, n_pixels, 1)),
        quantile=0.0,
        max_samples=n_pixels,
        method=method,
    )
    assert np.isclose(U_est[1, 0], -0.30, atol=0.05)
    assert np.isclose(U_est[0, 1], -0.10, atol=0.05)


def test_physics_bound_convergence_without_stalls():
    """Verify constrained optimization terminates cleanly without max_iters stalls."""
    rng = np.random.default_rng(2020)
    n_pixels = 15_000
    shared = rng.gamma(2.0, 1.0, n_pixels) + 0.1
    M_true = np.array([[1.0, 0.05], [0.20, 1.0]], dtype=np.float64)
    mixed = (M_true @ np.stack([shared, shared])).reshape(2, n_pixels, 1)

    mats = compute_unmixing_matrix(
        list(mixed),
        quantile=0.0,
        max_samples=n_pixels,
        max_iters=200,
        return_iters=True,
        theoretical_mixing_matrix=M_true,
    )
    assert mats.shape[0] < 50, f"Expected early bound convergence, took {mats.shape[0]} iters"
    assert np.isclose(mats[-1][1, 0], -0.20, atol=0.02)
    assert np.isclose(mats[-1][0, 1], -0.05, atol=0.02)


def test_sparse_quantile_collider_bias_eliminated():
    """Verify quantile=0.95 matches quantile=0.0 in both full-budget and subsampled regimes."""
    rng = np.random.default_rng(3030)
    n_pixels = 40_000
    s0 = np.where(rng.random(n_pixels) < 0.35, rng.gamma(2.0, 2.0, n_pixels), 0.0) + rng.normal(
        0.5, 0.05, n_pixels
    )
    s1 = np.where(rng.random(n_pixels) < 0.35, rng.gamma(2.0, 2.0, n_pixels), 0.0) + rng.normal(
        0.5, 0.05, n_pixels
    )
    s0 = np.clip(s0, 0.01, None)
    s1 = np.clip(s1, 0.01, None)
    M = np.array([[1.0, 0.10], [0.35, 1.0]], dtype=np.float64)
    mixed = list((M @ np.stack([s0, s1])).reshape(2, n_pixels, 1))

    for max_s in (50_000, 25_000):
        U_q0 = compute_unmixing_matrix(mixed, quantile=0.0, max_samples=max_s)
        U_q95 = compute_unmixing_matrix(mixed, quantile=0.95, max_samples=max_s)
        np.testing.assert_allclose(U_q95, U_q0, atol=0.05)
        assert np.isclose(U_q95[1, 0], -0.35, atol=0.05)


def test_mutual_information_nonnegative_and_constant_guard():
    """Verify Law of Total Probability keeps MI >= 0 and handles constant inputs safely."""
    rng = np.random.default_rng(4040)
    x = rng.random(5_000)
    y = rng.random(5_000)
    mi_rand = mutual_information(x, y, bins=100)
    assert np.isfinite(mi_rand)
    assert mi_rand >= 0.0

    const = np.ones(1_000, dtype=np.float64) * 42.0
    mi_const = mutual_information(const, y[:1_000], bins=50)
    assert mi_const == 0.0

    # Constant channels in compute_unmixing_matrix should safely yield Identity
    U_const = compute_unmixing_matrix(
        [np.ones((32, 32)) * 10.0, rng.random((32, 32))],
        quantile=0.0,
        min_samples=100,
    )
    np.testing.assert_allclose(U_const, np.eye(2), atol=1e-12)
