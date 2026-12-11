"""Realistic synthetic benchmark scenarios for picasso spectral unmixing."""

from __future__ import annotations

import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
import numpy.typing as npt
import scipy
import fast_histogram

_BENCH_DIR = str(Path(__file__).resolve().parent)
if _BENCH_DIR not in sys.path:
    sys.path.insert(0, _BENCH_DIR)

from metrics import evaluate_unmixing, residual_mixing_matrix  # noqa: E402
from picasso.unmixing import compute_unmixing_matrix  # noqa: E402
from synthetic_data import (  # noqa: E402
    make_colocalized_pair,
    make_filaments,
    make_fluorophore_panel,
    make_membranes_and_nuclei_exclusive,
    make_multichannel_morphologies,
    make_nuclei,
    make_sparse_pair,
    simulate_acquisition,
)


def _run_case(
    *,
    scenario: str,
    params: dict[str, Any],
    sim: dict[str, Any],
    downscale: int | tuple[int, ...] | None = None,
    max_iters: int = 200,
    step_mult: float = 0.1,
    quantile: float = 0.95,
    max_samples: int | float = 100_000,
    min_samples: int = 1_000,
    theoretical_mixing_matrix: npt.NDArray[np.float64] | None = None,
    method: str = "marginal_entropy",
    record_trajectory: bool = False,
) -> dict[str, Any]:
    observed = sim["observed"]
    t0 = time.perf_counter()
    mats = compute_unmixing_matrix(
        observed,
        downscale=downscale,
        max_iters=max_iters,
        step_mult=step_mult,
        verbose=False,
        return_iters=True,
        max_samples=max_samples,
        min_samples=min_samples,
        quantile=quantile,
        theoretical_mixing_matrix=theoretical_mixing_matrix,
        method=method,
    )
    runtime_s = time.perf_counter() - t0
    U_est = np.asarray(mats[-1], dtype=np.float64)
    n_iters = int(mats.shape[0])

    metrics = evaluate_unmixing(
        U_est,
        sim["M_true"],
        observed,
        sim["ground_truth"],
        camera_offset=sim["camera_offset"],
        noise_sigma=sim["noise_sigma"],
        runtime_s=runtime_s,
        n_iters=n_iters,
        max_iters=max_iters,
    )

    if record_trajectory:
        off_mask = ~np.eye(sim["M_true"].shape[0], dtype=bool)
        traj = []
        for mat in mats:
            r_mat = residual_mixing_matrix(np.asarray(mat, dtype=np.float64), sim["M_true"])
            traj.append(float(np.mean(np.abs(r_mat[off_mask]))))
        metrics["trajectory_residual_mae"] = traj

    record: dict[str, Any] = {
        "scenario": scenario,
        **params,
        **metrics,
    }
    return record


def suite_1_bleedthrough_sweep() -> list[dict[str, Any]]:
    """Sweep 2-channel mixing strength across library default q=0.95 vs q=0.0."""
    rng_morph = np.random.default_rng(101)
    s1 = make_nuclei((256, 256), rng=rng_morph)
    s2 = make_filaments((256, 256), rng=rng_morph)

    regimes = [
        ("identity (0.00 / 0.00)", 0.00, 0.00),
        ("very_weak_asym (0.05 / 0.00)", 0.05, 0.00),
        ("weak_asym (0.15 / 0.00)", 0.15, 0.00),
        ("moderate_asym (0.30 / 0.00)", 0.30, 0.00),
        ("strong_asym (0.50 / 0.00)", 0.50, 0.00),
        ("moderate_sym (0.20 / 0.20)", 0.20, 0.20),
        ("mixed_asym (0.40 / 0.10)", 0.40, 0.10),
        ("strong_sym (0.50 / 0.50)", 0.50, 0.50),
        ("very_strong_sym (0.70 / 0.60)", 0.70, 0.60),
        ("extreme_sym (0.80 / 0.75)", 0.80, 0.75),
    ]

    results: list[dict[str, Any]] = []
    for idx, (label, m10, m01) in enumerate(regimes):
        M = np.array([[1.0, m01], [m10, 1.0]], dtype=np.float64)
        sim = simulate_acquisition(
            [s1, s2],
            M,
            rng=np.random.default_rng(1000 + idx),
            peak_photons=5000.0,
            psf_sigma=1.2,
            read_noise_e=2.5,
            camera_offset=100.0,
        )
        for q in (0.95, 0.0):
            results.append(
                _run_case(
                    scenario=label,
                    params={
                        "regime": label,
                        "m10": float(m10),
                        "m01": float(m01),
                        "quantile": float(q),
                    },
                    sim=sim,
                    quantile=q,
                    max_iters=200,
                )
            )
    return results


def suite_2_quantile_and_sparsity() -> list[dict[str, Any]]:
    """Sweep biological fill fraction x quantile to measure Union Mask collider bias."""
    fill_fractions = [0.01, 0.03, 0.10, 0.25, 0.50]
    quantiles = [0.0, 0.50, 0.80, 0.90, 0.95]
    M = np.array([[1.0, 0.10], [0.35, 1.0]], dtype=np.float64)

    results: list[dict[str, Any]] = []
    for f_idx, fill in enumerate(fill_fractions):
        s1, s2 = make_sparse_pair(
            (256, 256),
            rng=np.random.default_rng(2000 + f_idx),
            fill_fraction=fill,
        )
        actual_fill_0 = float(np.mean(s1 > 0.05 * max(float(s1.max()), 1e-12)))
        actual_fill_1 = float(np.mean(s2 > 0.05 * max(float(s2.max()), 1e-12)))
        sim = simulate_acquisition(
            [s1, s2],
            M,
            rng=np.random.default_rng(2100 + f_idx),
            peak_photons=5000.0,
            psf_sigma=1.2,
            read_noise_e=2.5,
            camera_offset=100.0,
        )
        for q in quantiles:
            results.append(
                _run_case(
                    scenario=f"fill={fill:.2f}, q={q:.2f}",
                    params={
                        "fill_fraction": float(fill),
                        "actual_fill_ch0": actual_fill_0,
                        "actual_fill_ch1": actual_fill_1,
                        "quantile": float(q),
                    },
                    sim=sim,
                    quantile=q,
                    max_iters=200,
                )
            )
    return results


def suite_3_snr_and_dynamic_range() -> list[dict[str, Any]]:
    """Sweep photon SNR + downscaling, Floodlight/Candle ratio, and channel gain mismatch."""
    rng_morph = np.random.default_rng(301)
    s1 = make_nuclei((256, 256), rng=rng_morph)
    s2 = make_filaments((256, 256), rng=rng_morph)
    results: list[dict[str, Any]] = []

    # 3a: Low-photon SNR vs spatial downscaling
    M_snr = np.array([[1.0, 0.10], [0.30, 1.0]], dtype=np.float64)
    for p_idx, photons in enumerate([30, 100, 300, 1000, 5000, 25000]):
        sim = simulate_acquisition(
            [s1, s2],
            M_snr,
            rng=np.random.default_rng(3100 + p_idx),
            peak_photons=float(photons),
            psf_sigma=1.2,
            read_noise_e=2.5,
            camera_offset=100.0,
        )
        for ds in (None, 2, 4):
            results.append(
                _run_case(
                    scenario=f"snr_{photons}_ds={ds}",
                    params={
                        "sub_suite": "snr_downscale",
                        "peak_photons": float(photons),
                        "downscale": ds if ds is not None else 1,
                        "quantile": 0.0,
                    },
                    sim=sim,
                    downscale=ds,
                    quantile=0.0,
                    max_iters=200,
                )
            )

    # 3b: Floodlight and Candle (asymmetric channel brightness ratios)
    M_fc = np.array([[1.0, 0.0], [0.15, 1.0]], dtype=np.float64)
    dye1_peak = 50_000.0
    for r_idx, dye2_peak in enumerate([50_000, 5_000, 1_000, 500, 200, 100, 50]):
        sim = simulate_acquisition(
            [s1, s2],
            M_fc,
            rng=np.random.default_rng(3200 + r_idx),
            peak_photons=[dye1_peak, float(dye2_peak)],
            psf_sigma=1.2,
            read_noise_e=2.5,
            camera_offset=100.0,
        )
        ratio = dye1_peak / float(dye2_peak)
        for q in (0.0, 0.95):
            results.append(
                _run_case(
                    scenario=f"floodlight_{int(ratio)}:1_q={q:.2f}",
                    params={
                        "sub_suite": "floodlight_candle",
                        "dye1_photons": dye1_peak,
                        "dye2_photons": float(dye2_peak),
                        "brightness_ratio": float(ratio),
                        "quantile": float(q),
                    },
                    sim=sim,
                    quantile=q,
                    max_iters=200,
                )
            )

    # 3c: Channel detector gain mismatch causing effective M_eff[1, 0] > 1.0
    M_gain = np.array([[1.0, 0.0], [0.30, 1.0]], dtype=np.float64)
    for g_idx, ch2_gain in enumerate([1.0, 2.0, 5.0, 10.0]):
        sim = simulate_acquisition(
            [s1, s2],
            M_gain,
            rng=np.random.default_rng(3300 + g_idx),
            peak_photons=5000.0,
            psf_sigma=1.2,
            read_noise_e=2.5,
            camera_offset=100.0,
            channel_gains=[1.0, float(ch2_gain)],
        )
        results.append(
            _run_case(
                scenario=f"gain_ch2={ch2_gain}x",
                params={
                    "sub_suite": "gain_mismatch",
                    "ch2_gain": float(ch2_gain),
                    "effective_m10": float(sim["M_true"][1, 0]),
                    "quantile": 0.0,
                },
                sim=sim,
                quantile=0.0,
                max_iters=200,
            )
        )

    return results


def suite_4_colocalization_and_physics() -> list[dict[str, Any]]:
    """Evaluate biological co-localization vs unconstrained & physics-constrained bounds."""
    coloc_fracs = [0.0, 0.10, 0.25, 0.50, 0.75, 1.0]
    M_true = np.array([[1.0, 0.05], [0.20, 1.0]], dtype=np.float64)
    off_mask = ~np.eye(2, dtype=bool)

    M_loose = M_true.copy()
    M_loose[off_mask] *= 1.2
    M_under = M_true.copy()
    M_under[off_mask] *= 0.7

    modes = [
        ("unconstrained", None),
        ("physics_exact", M_true),
        ("physics_loose_1.2x", M_loose),
        ("physics_underest_0.7x", M_under),
    ]

    results: list[dict[str, Any]] = []
    for c_idx, rho in enumerate(coloc_fracs):
        s1, s2 = make_colocalized_pair(
            (256, 256),
            rng=np.random.default_rng(4000 + c_idx),
            colocalization_fraction=rho,
        )
        sim = simulate_acquisition(
            [s1, s2],
            M_true,
            rng=np.random.default_rng(4100 + c_idx),
            peak_photons=5000.0,
            psf_sigma=1.2,
            read_noise_e=2.5,
            camera_offset=100.0,
        )
        for mode_name, m_theo in modes:
            results.append(
                _run_case(
                    scenario=f"rho={rho:.2f}_{mode_name}",
                    params={
                        "colocalization_fraction": float(rho),
                        "mode": mode_name,
                        "quantile": 0.0,
                    },
                    sim=sim,
                    quantile=0.0,
                    max_iters=200,
                    theoretical_mixing_matrix=m_theo,
                )
            )
    return results


def suite_5_multichannel_cascades() -> list[dict[str, Any]]:
    """Test C=3,4,6 Stokes-shift spectral cascades vs all-negative-inverse symmetric matrices."""
    results: list[dict[str, Any]] = []

    # 5a: Realistic Stokes-shifted fluorophore cascades (U_true has positive off-diagonals)
    for n_ch in (3, 4, 6):
        panel = make_fluorophore_panel(n_ch)
        M_spec = panel["mixing_matrix"]
        morphs = make_multichannel_morphologies(
            n_ch, shape=(256, 256), rng=np.random.default_rng(5000 + n_ch)
        )
        sim = simulate_acquisition(
            morphs,
            M_spec,
            rng=np.random.default_rng(5100 + n_ch),
            peak_photons=5000.0,
            psf_sigma=1.2,
            read_noise_e=2.5,
            camera_offset=100.0,
        )
        configs = [
            ("unconstrained_q0", None, 0.0),
            ("physics_exact_q0", M_spec, 0.0),
            ("unconstrained_q95", None, 0.95),
        ]
        for mode_name, m_theo, q in configs:
            results.append(
                _run_case(
                    scenario=f"stokes_C{n_ch}_{mode_name}",
                    params={
                        "sub_suite": "stokes_cascade",
                        "n_channels": int(n_ch),
                        "mode": mode_name,
                        "quantile": float(q),
                    },
                    sim=sim,
                    quantile=q,
                    max_iters=200,
                    theoretical_mixing_matrix=m_theo,
                )
            )

    # 5b: Symmetric diagonally-dominant mixing where U_true has all-negative off-diagonals
    sym_specs = [(3, 0.35), (4, 0.25)]
    for n_ch, off_val in sym_specs:
        M_sym = np.full((n_ch, n_ch), off_val, dtype=np.float64)
        np.fill_diagonal(M_sym, 1.0)
        morphs = make_multichannel_morphologies(
            n_ch, shape=(256, 256), rng=np.random.default_rng(5200 + n_ch)
        )
        sim = simulate_acquisition(
            morphs,
            M_sym,
            rng=np.random.default_rng(5300 + n_ch),
            peak_photons=5000.0,
            psf_sigma=1.2,
            read_noise_e=2.5,
            camera_offset=100.0,
        )
        for mode_name, m_theo in (("unconstrained_q0", None), ("physics_exact_q0", M_sym)):
            results.append(
                _run_case(
                    scenario=f"symmetric_C{n_ch}_{mode_name}",
                    params={
                        "sub_suite": "symmetric_all_neg_inv",
                        "n_channels": int(n_ch),
                        "mode": mode_name,
                        "quantile": 0.0,
                    },
                    sim=sim,
                    quantile=0.0,
                    max_iters=200,
                    theoretical_mixing_matrix=m_theo,
                )
            )

    return results


def suite_6_artifacts_and_compartments() -> list[dict[str, Any]]:
    """Test mutually exclusive compartments, offset/autofluorescence, saturation, and hot pixels."""
    results: list[dict[str, Any]] = []

    # 6a: Mutually exclusive compartments (Voronoi membranes vs nuclei)
    mem, nuc = make_membranes_and_nuclei_exclusive(
        (256, 256), rng=np.random.default_rng(6001)
    )
    for b_idx, m10 in enumerate([0.0, 0.15, 0.35]):
        M_ex = np.array([[1.0, 0.0], [m10, 1.0]], dtype=np.float64)
        sim = simulate_acquisition(
            [mem, nuc],
            M_ex,
            rng=np.random.default_rng(6100 + b_idx),
            peak_photons=5000.0,
            psf_sigma=1.0,
            read_noise_e=2.5,
            camera_offset=100.0,
        )
        for q in (0.0, 0.95):
            results.append(
                _run_case(
                    scenario=f"exclusive_m10={m10:.2f}_q={q:.2f}",
                    params={
                        "sub_suite": "mutually_exclusive",
                        "m10": float(m10),
                        "quantile": float(q),
                    },
                    sim=sim,
                    quantile=q,
                    max_iters=200,
                )
            )

    # Common base structures for 6b, 6c, 6d
    rng_base = np.random.default_rng(6002)
    s1 = make_nuclei((256, 256), rng=rng_base)
    s2 = make_filaments((256, 256), rng=rng_base)
    M_std = np.array([[1.0, 0.05], [0.25, 1.0]], dtype=np.float64)

    # 6b: Camera offset invariance & shared spatially varying autofluorescence
    for o_idx, offset in enumerate([0.0, 100.0, 1000.0]):
        sim = simulate_acquisition(
            [s1, s2],
            M_std,
            rng=np.random.default_rng(6200 + o_idx),
            peak_photons=5000.0,
            psf_sigma=1.2,
            read_noise_e=2.5,
            camera_offset=offset,
            autofluorescence_frac=0.0,
        )
        results.append(
            _run_case(
                scenario=f"offset={int(offset)}",
                params={
                    "sub_suite": "camera_offset",
                    "camera_offset": float(offset),
                    "autofluorescence_frac": 0.0,
                    "quantile": 0.0,
                },
                sim=sim,
                quantile=0.0,
                max_iters=200,
            )
        )

    for a_idx, af_frac in enumerate([0.0, 0.05, 0.15, 0.30]):
        sim = simulate_acquisition(
            [s1, s2],
            M_std,
            rng=np.random.default_rng(6300 + a_idx),
            peak_photons=5000.0,
            psf_sigma=1.2,
            read_noise_e=2.5,
            camera_offset=100.0,
            autofluorescence_frac=af_frac,
            autofluor_weights=[1.0, 1.0],
        )
        results.append(
            _run_case(
                scenario=f"autofluor={af_frac:.2f}",
                params={
                    "sub_suite": "autofluorescence",
                    "camera_offset": 100.0,
                    "autofluorescence_frac": float(af_frac),
                    "quantile": 0.0,
                },
                sim=sim,
                quantile=0.0,
                max_iters=200,
            )
        )

    # 6c: uint16 saturation with and without downscale=2
    M_sat = np.array([[1.0, 0.05], [0.30, 1.0]], dtype=np.float64)
    for sat_idx, sat_frac in enumerate([0.0, 0.005, 0.02, 0.05]):
        sim = simulate_acquisition(
            [s1, s2],
            M_sat,
            rng=np.random.default_rng(6400 + sat_idx),
            peak_photons=5000.0,
            psf_sigma=1.2,
            read_noise_e=2.5,
            camera_offset=100.0,
            quantize_uint16=True,
            saturation_fraction=sat_frac,
        )
        for ds in (None, 2):
            results.append(
                _run_case(
                    scenario=f"uint16_sat={sat_frac:.3f}_ds={ds}",
                    params={
                        "sub_suite": "saturation_uint16",
                        "saturation_fraction": float(sat_frac),
                        "actual_sat_fraction": float(sim["saturated_fraction_actual"]),
                        "downscale": ds if ds is not None else 1,
                        "quantile": 0.0,
                    },
                    sim=sim,
                    downscale=ds,
                    quantile=0.0,
                    max_iters=200,
                )
            )

    # 6d: Hot-pixel outlier collapse (marginal_entropy vs mutual_information)
    for hp_idx, n_hp in enumerate([0, 1, 5, 25]):
        sim = simulate_acquisition(
            [s1, s2],
            M_sat,
            rng=np.random.default_rng(6500 + hp_idx),
            peak_photons=5000.0,
            psf_sigma=1.2,
            read_noise_e=2.5,
            camera_offset=100.0,
            n_hot_pixels=n_hp,
            hot_pixel_mult=20.0,
        )
        for meth in ("marginal_entropy", "mutual_information"):
            results.append(
                _run_case(
                    scenario=f"hot_pixels={n_hp}_{meth}",
                    params={
                        "sub_suite": "hot_pixels",
                        "n_hot_pixels": int(n_hp),
                        "method": meth,
                        "quantile": 0.0,
                    },
                    sim=sim,
                    quantile=0.0,
                    max_iters=150,
                    method=meth,
                )
            )

    return results


def suite_7_methods_and_scaling() -> list[dict[str, Any]]:
    """Compare optimization methods across image size, channel count, and step_mult trajectories."""
    results: list[dict[str, Any]] = []
    M_2 = np.array([[1.0, 0.15], [0.35, 1.0]], dtype=np.float64)

    # 7a: Image size scaling (128 to 1024)
    for s_idx, size in enumerate([128, 256, 512, 1024]):
        rng_m = np.random.default_rng(7000 + s_idx)
        c1 = make_nuclei((size, size), rng=rng_m)
        c2 = make_filaments((size, size), rng=rng_m)
        sim = simulate_acquisition(
            [c1, c2],
            M_2,
            rng=np.random.default_rng(7100 + s_idx),
            peak_photons=5000.0,
            psf_sigma=1.2,
            read_noise_e=2.5,
            camera_offset=100.0,
        )
        for meth in ("marginal_entropy", "mutual_information"):
            results.append(
                _run_case(
                    scenario=f"size_{size}_{meth}",
                    params={
                        "sub_suite": "size_scaling",
                        "image_size": int(size),
                        "n_pixels": int(size * size),
                        "method": meth,
                        "quantile": 0.0,
                    },
                    sim=sim,
                    quantile=0.0,
                    max_samples=100_000,
                    max_iters=150,
                    method=meth,
                )
            )

    # 7b: Channel count scaling (C=2, 3, 4, 6)
    for n_ch in (2, 3, 4, 6):
        panel = make_fluorophore_panel(n_ch)
        morphs = make_multichannel_morphologies(
            n_ch, shape=(256, 256), rng=np.random.default_rng(7200 + n_ch)
        )
        sim = simulate_acquisition(
            morphs,
            panel["mixing_matrix"],
            rng=np.random.default_rng(7300 + n_ch),
            peak_photons=5000.0,
            psf_sigma=1.2,
            read_noise_e=2.5,
            camera_offset=100.0,
        )
        for meth in ("marginal_entropy", "mutual_information"):
            cap_iters = 60 if (meth == "mutual_information" and n_ch >= 4) else 150
            results.append(
                _run_case(
                    scenario=f"channels_{n_ch}_{meth}",
                    params={
                        "sub_suite": "channel_scaling",
                        "n_channels": int(n_ch),
                        "method": meth,
                        "quantile": 0.0,
                    },
                    sim=sim,
                    quantile=0.0,
                    max_iters=cap_iters,
                    method=meth,
                )
            )

    # 7c: Step multiplier convergence trajectories
    rng_t = np.random.default_rng(7400)
    t1 = make_nuclei((256, 256), rng=rng_t)
    t2 = make_filaments((256, 256), rng=rng_t)
    M_traj = np.array([[1.0, 0.20], [0.40, 1.0]], dtype=np.float64)
    sim_traj = simulate_acquisition(
        [t1, t2],
        M_traj,
        rng=np.random.default_rng(7401),
        peak_photons=5000.0,
        psf_sigma=1.2,
        read_noise_e=2.5,
        camera_offset=100.0,
    )
    for sm in (0.05, 0.10, 0.25, 0.50):
        results.append(
            _run_case(
                scenario=f"step_mult={sm:.2f}",
                params={
                    "sub_suite": "step_mult_trajectories",
                    "step_mult": float(sm),
                    "method": "marginal_entropy",
                    "quantile": 0.0,
                },
                sim=sim_traj,
                quantile=0.0,
                step_mult=sm,
                max_iters=150,
                record_trajectory=True,
            )
        )

    return results


SUITE_REGISTRY: dict[str, tuple[str, Callable[[], list[dict[str, Any]]]]] = {
    "suite_1_bleedthrough_sweep": (
        "2-channel bleed-through sweep (q=0.95 vs q=0.0)",
        suite_1_bleedthrough_sweep,
    ),
    "suite_2_quantile_and_sparsity": (
        "Sparsity x quantile grid (Union Mask collider bias)",
        suite_2_quantile_and_sparsity,
    ),
    "suite_3_snr_and_dynamic_range": (
        "Low-SNR downscaling, Floodlight/Candle ratios, and channel gain mismatch",
        suite_3_snr_and_dynamic_range,
    ),
    "suite_4_colocalization_and_physics": (
        "Biological co-localization vs physics bounds",
        suite_4_colocalization_and_physics,
    ),
    "suite_5_multichannel_cascades": (
        "Multi-channel C=3,4,6 Stokes-shift cascades vs symmetric mixing",
        suite_5_multichannel_cascades,
    ),
    "suite_6_artifacts_and_compartments": (
        "Mutually exclusive compartments, offsets/autofluorescence, saturation, and hot pixels",
        suite_6_artifacts_and_compartments,
    ),
    "suite_7_methods_and_scaling": (
        "marginal_entropy vs mutual_information scaling and step_mult convergence",
        suite_7_methods_and_scaling,
    ),
}


def _git_commit_short() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(Path(__file__).resolve().parent.parent),
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return "unknown"


def run_all_suites(
    selected_suites: list[str] | None = None,
    progress_callback: Callable[[str, list[dict[str, Any]], float], None] | None = None,
) -> dict[str, Any]:
    """Execute selected (or all) benchmark suites and return full structured payload."""
    suite_keys = list(SUITE_REGISTRY.keys()) if not selected_suites else selected_suites
    for key in suite_keys:
        if key not in SUITE_REGISTRY:
            raise ValueError(f"Unknown benchmark suite: {key!r}")

    t_start = time.perf_counter()
    suites_out: dict[str, dict[str, Any]] = {}
    total_runs = 0

    for key in suite_keys:
        description, fn = SUITE_REGISTRY[key]
        t_s = time.perf_counter()
        records = fn()
        dur_s = time.perf_counter() - t_s
        total_runs += len(records)
        suites_out[key] = {
            "description": description,
            "duration_s": float(dur_s),
            "n_runs": len(records),
            "records": records,
        }
        if progress_callback is not None:
            progress_callback(key, records, dur_s)

    total_runtime_s = time.perf_counter() - t_start
    metadata = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_commit_short(),
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "fast_histogram_version": getattr(fast_histogram, "__version__", "unknown"),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count() or 1,
        "total_runs": total_runs,
        "total_runtime_s": float(total_runtime_s),
    }
    return {
        "metadata": metadata,
        "suites": suites_out,
    }
