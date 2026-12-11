"""Quantitative evaluation metrics for spectral unmixing benchmarks."""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
import numpy.typing as npt

from picasso.unmixing import apply_unmixing_matrix


def true_unmixing_matrix(mixing_matrix: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Compute exact row-normalized unmixing matrix ``U_true`` (diagonal = 1.0)."""
    M = np.asarray(mixing_matrix, dtype=np.float64)
    M_inv = np.linalg.inv(M)
    diag = np.diag(M_inv)
    safe_diag = np.where(np.abs(diag) > 1e-12, diag, 1.0)
    return M_inv / safe_diag[:, None]


def residual_mixing_matrix(
    U_est: npt.NDArray[np.float64],
    M_true: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """Compute normalized residual mixing ``R = row_norm(U_est @ M_true)``.

    Off-diagonal entry ``R[i, j]`` is the remaining fractional bleed-through of
    dye ``j`` in unmixed channel ``i``: positive values indicate under-unmixing
    (ghost signal), and negative values indicate over-unmixing (carved holes).
    """
    R = np.asarray(U_est, dtype=np.float64) @ np.asarray(M_true, dtype=np.float64)
    diag = np.diag(R)
    safe_diag = np.where(np.abs(diag) > 1e-12, diag, 1.0)
    return R / safe_diag[:, None]


def count_positive_offdiagonals(
    matrix: npt.NDArray[np.float64],
    tol: float = 1e-4,
) -> int:
    """Count strictly positive off-diagonal entries above ``tol``."""
    mat = np.asarray(matrix, dtype=np.float64)
    off_mask = ~np.eye(mat.shape[0], dtype=bool)
    return int(np.sum(mat[off_mask] > tol))


def _safe_pearson(a: npt.NDArray[np.float64], b: npt.NDArray[np.float64]) -> float:
    a_flat = np.asarray(a, dtype=np.float64).ravel()
    b_flat = np.asarray(b, dtype=np.float64).ravel()
    a_c = a_flat - float(a_flat.mean())
    b_c = b_flat - float(b_flat.mean())
    denom = float(np.sqrt(np.dot(a_c, a_c) * np.dot(b_c, b_c)))
    if denom <= 1e-15:
        return 0.0
    return float(np.clip(np.dot(a_c, b_c) / denom, -1.0, 1.0))


def evaluate_unmixing(
    U_est: npt.NDArray[np.float64],
    M_true: npt.NDArray[np.float64],
    observed: Sequence[npt.NDArray[Any]],
    ground_truth: Sequence[npt.NDArray[np.float64]],
    *,
    camera_offset: float | Sequence[float] = 0.0,
    noise_sigma: float = 0.0,
    runtime_s: float = 0.0,
    n_iters: int | None = None,
    max_iters: int | None = None,
) -> dict[str, Any]:
    """Evaluate unmixing matrix accuracy, residual crosstalk, and image recovery."""
    U = np.asarray(U_est, dtype=np.float64)
    M = np.asarray(M_true, dtype=np.float64)
    n_channels = M.shape[0]
    off_mask = ~np.eye(n_channels, dtype=bool)

    U_true = true_unmixing_matrix(M)
    R_raw = U @ M
    R = residual_mixing_matrix(U, M)

    u_off_diff = np.abs(U[off_mask] - U_true[off_mask])
    u_offdiag_mae = float(np.mean(u_off_diff))
    u_offdiag_max_err = float(np.max(u_off_diff))

    r_off = R[off_mask]
    residual_crosstalk_mae = float(np.mean(np.abs(r_off)))
    residual_crosstalk_max = float(np.max(np.abs(r_off)))
    residual_crosstalk_signed_mean = float(np.mean(r_off))

    initial_crosstalk_mae = float(np.mean(np.abs(M[off_mask])))
    if initial_crosstalk_mae > 1e-9:
        bleedthrough_suppression_db: float | None = float(
            20.0 * math.log10(initial_crosstalk_mae / max(residual_crosstalk_mae, 1e-6))
        )
    else:
        bleedthrough_suppression_db = None

    # Apply unmixing matrix to observed channels
    unmixed = apply_unmixing_matrix(observed, U)

    if isinstance(camera_offset, (int, float)):
        offset_vec = np.full(n_channels, float(camera_offset), dtype=np.float64)
    else:
        offset_vec = np.asarray(camera_offset, dtype=np.float64)
    unmixed_offset = U @ offset_vec

    pearson_before: list[float] = []
    pearson_after: list[float] = []
    nrmse_after: list[float] = []
    neg_tail_fracs: list[float] = []

    for i in range(n_channels):
        gt_i = np.asarray(ground_truth[i], dtype=np.float64)
        obs_i = np.asarray(observed[i], dtype=np.float64)
        unm_i = np.asarray(unmixed[i], dtype=np.float64)

        pearson_before.append(_safe_pearson(obs_i, gt_i))
        pearson_after.append(_safe_pearson(unm_i, gt_i))

        gain_i = float(R_raw[i, i])
        if abs(gain_i) <= 1e-12:
            gain_i = 1.0
        aligned_i = (unm_i - float(unmixed_offset[i])) / gain_i
        gt_std = float(gt_i.std())
        rmse_i = float(np.sqrt(np.mean((aligned_i - gt_i) ** 2)))
        nrmse_after.append(float(rmse_i / (gt_std + 1e-12)))

        # Shift-to-negative over-unmixing metric (see docs/notes.md)
        gt_i_max = float(gt_i.max())
        neg_thresh = (
            -3.0 * float(noise_sigma)
            if noise_sigma > 0.0
            else -1e-6 * max(gt_i_max, 1.0)
        )
        for j in range(n_channels):
            if i == j or M[i, j] <= 0.01:
                continue
            gt_j = np.asarray(ground_truth[j], dtype=np.float64)
            gt_j_max = float(gt_j.max())
            mask = (gt_i < 0.05 * gt_i_max) & (gt_j > 0.40 * gt_j_max)
            if int(np.sum(mask)) > 0:
                frac = float(np.mean(aligned_i[mask] < neg_thresh))
                neg_tail_fracs.append(frac)

    overunmix_neg_tail_frac = (
        float(np.mean(neg_tail_fracs)) if neg_tail_fracs else 0.0
    )

    hit_max_iters = bool(
        n_iters is not None and max_iters is not None and n_iters >= max_iters
    )

    return {
        "u_offdiag_mae": u_offdiag_mae,
        "u_offdiag_max_err": u_offdiag_max_err,
        "residual_crosstalk_mae": residual_crosstalk_mae,
        "residual_crosstalk_max": residual_crosstalk_max,
        "residual_crosstalk_signed_mean": residual_crosstalk_signed_mean,
        "initial_crosstalk_mae": initial_crosstalk_mae,
        "bleedthrough_suppression_db": bleedthrough_suppression_db,
        "mean_pearson_r_before": float(np.mean(pearson_before)),
        "mean_pearson_r_after": float(np.mean(pearson_after)),
        "min_pearson_r_after": float(np.min(pearson_after)),
        "pearson_r_after_per_channel": [float(x) for x in pearson_after],
        "mean_nrmse_after": float(np.mean(nrmse_after)),
        "overunmix_neg_tail_frac": overunmix_neg_tail_frac,
        "runtime_s": float(runtime_s),
        "n_iters": int(n_iters) if n_iters is not None else None,
        "max_iters": int(max_iters) if max_iters is not None else None,
        "hit_max_iters": hit_max_iters,
        "n_positive_u_true_entries": count_positive_offdiagonals(U_true),
        "U_est": [[float(v) for v in row] for row in U.tolist()],
        "U_true": [[float(v) for v in row] for row in U_true.tolist()],
        "M_true": [[float(v) for v in row] for row in M.tolist()],
        "R": [[float(v) for v in row] for row in R.tolist()],
    }
