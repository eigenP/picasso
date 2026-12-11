import marimo

__generated_with = "0.20.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import json
    import sys
    from pathlib import Path

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd

    _nb_dir = mo.notebook_dir() if hasattr(mo, "notebook_dir") else None
    if _nb_dir is not None:
        BENCH_DIR = Path(_nb_dir).resolve()
    elif "__file__" in globals():
        BENCH_DIR = Path(globals()["__file__"]).resolve().parent
    elif (Path.cwd() / "benchmarks" / "scenarios.py").exists():
        BENCH_DIR = (Path.cwd() / "benchmarks").resolve()
    else:
        BENCH_DIR = Path.cwd().resolve()

    if str(BENCH_DIR) not in sys.path:
        sys.path.insert(0, str(BENCH_DIR))

    from metrics import evaluate_unmixing
    from picasso.unmixing import apply_unmixing_matrix, compute_unmixing_matrix
    from scenarios import run_all_suites
    from synthetic_data import (
        make_colocalized_pair,
        make_filaments,
        make_fluorophore_panel,
        make_nuclei,
        simulate_acquisition,
    )

    return (
        BENCH_DIR,
        apply_unmixing_matrix,
        compute_unmixing_matrix,
        evaluate_unmixing,
        json,
        make_colocalized_pair,
        make_filaments,
        make_fluorophore_panel,
        make_nuclei,
        mo,
        np,
        pd,
        plt,
        run_all_suites,
        simulate_acquisition,
    )


@app.cell
def _(BENCH_DIR, mo):
    RESULTS_PATH = BENCH_DIR / "results" / "benchmark_results.json"

    run_bench_btn = mo.ui.run_button(
        label="Run all 7 benchmark suites now (writes benchmark_results.json)"
    )
    reload_btn = mo.ui.refresh(label="Reload cached JSON")

    mo.vstack(
        [
            mo.md(
                """
                # Picasso Spectral Unmixing — Synthetic Benchmark Report

                Quantitative evaluation of [`picasso`](https://github.com/eigenP/picasso) across
                realistic fluorescence microscopy scenarios: bleed-through regimes, foreground sparsity,
                photon-noise limits, asymmetric brightness ("Floodlight & Candle"), channel gain mismatch,
                biological co-localization, multi-channel Stokes-shift cascades, mutually exclusive
                compartments, autofluorescence, `uint16` saturation, hot pixels, and optimizer scaling.
                """
            ),
            mo.hstack([run_bench_btn, reload_btn], justify="start"),
        ]
    )
    return RESULTS_PATH, reload_btn, run_bench_btn


@app.cell
def _(RESULTS_PATH, json, mo, reload_btn, run_all_suites, run_bench_btn):
    _refresh_tick = reload_btn.value
    _ = _refresh_tick

    if run_bench_btn.value:
        benchmark_data = run_all_suites()
        RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
        _tmp_path = RESULTS_PATH.with_suffix(".json.tmp")
        _tmp_path.write_text(json.dumps(benchmark_data, indent=2), encoding="utf-8")
        _tmp_path.replace(RESULTS_PATH)
    elif RESULTS_PATH.exists():
        benchmark_data = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    else:
        benchmark_data = None

    mo.stop(
        benchmark_data is None,
        mo.callout(
            mo.md(
                f"No cached benchmark results found at `{RESULTS_PATH}`.\n\n"
                "Run `python3 benchmarks/run_benchmarks.py` from the repository root, "
                "or click **Run all 7 benchmark suites now** above. "
                "(The **Interactive Live Unmixing Sandbox** at the bottom works immediately without cached results.)"
            ),
            kind="warn",
        ),
    )
    return (benchmark_data,)


@app.cell
def _(benchmark_data, mo, np, pd):
    _meta = benchmark_data["metadata"]
    suites = benchmark_data["suites"]

    _all_records = [
        _rec
        for _suite in suites.values()
        for _rec in _suite["records"]
    ]
    _total_stalls = sum(1 for _r in _all_records if _r.get("hit_max_iters"))
    _median_r_mae = float(np.median([_r["residual_crosstalk_mae"] for _r in _all_records]))
    _median_pearson = float(np.median([_r["mean_pearson_r_after"] for _r in _all_records]))

    _summary_rows = []
    for _key, _suite in suites.items():
        _recs = _suite["records"]
        _summary_rows.append(
            {
                "Suite": _key,
                "Description": _suite["description"],
                "Runs": _suite["n_runs"],
                "Duration (s)": round(float(_suite["duration_s"]), 2),
                "Median |R_off|": round(
                    float(np.median([_r["residual_crosstalk_mae"] for _r in _recs])), 4
                ),
                "Max |R_off|": round(
                    float(np.max([_r["residual_crosstalk_max"] for _r in _recs])), 4
                ),
                "Median Pearson r": round(
                    float(np.median([_r["mean_pearson_r_after"] for _r in _recs])), 4
                ),
                "Max-Iter Stalls": sum(1 for _r in _recs if _r.get("hit_max_iters")),
            }
        )
    _summary_df = pd.DataFrame(_summary_rows)

    _stats = mo.hstack(
        [
            mo.stat(
                label="Total Benchmark Runs",
                value=str(_meta["total_runs"]),
                caption=f"{len(suites)} suites in {_meta['total_runtime_s']:.1f}s",
            ),
            mo.stat(
                label="Median Residual Crosstalk |R_off|",
                value=f"{_median_r_mae:.4f}",
                caption="Lower is better (0.000 = exact)",
            ),
            mo.stat(
                label="Median Unmixed Pearson r",
                value=f"{_median_pearson:.4f}",
                caption="Higher is better (1.000 = exact)",
            ),
            mo.stat(
                label="Max-Iter Stalls",
                value=str(_total_stalls),
                caption="Runs reaching max_iters without converging",
            ),
        ],
        widths="equal",
    )

    mo.vstack(
        [
            mo.md(
                f"""
                ## Executive Summary
                **Commit:** `{_meta.get('git_commit', 'unknown')}` |
                **Timestamp (UTC):** `{_meta.get('timestamp_utc', '')}` |
                **Python:** `{_meta.get('python_version', '')}` |
                **NumPy:** `{_meta.get('numpy_version', '')}` |
                **SciPy:** `{_meta.get('scipy_version', '')}`
                """
            ),
            _stats,
            mo.ui.table(_summary_df, selection=None),
        ]
    )
    return (suites,)


@app.cell
def _(
    apply_unmixing_matrix,
    compute_unmixing_matrix,
    make_filaments,
    make_nuclei,
    mo,
    np,
    pd,
    plt,
    simulate_acquisition,
    suites,
):
    _df1 = pd.DataFrame(suites["suite_1_bleedthrough_sweep"]["records"])
    _regimes = list(dict.fromkeys(_df1["regime"].tolist()))
    _x = np.arange(len(_regimes))

    _fig1, _axes1 = plt.subplots(1, 2, figsize=(13, 4.5))
    for _q, _color, _marker in ((0.95, "#d62728", "o"), (0.0, "#1f77b4", "s")):
        _sub = _df1[_df1["quantile"] == _q].set_index("regime").loc[_regimes]
        _axes1[0].plot(
            _x,
            _sub["residual_crosstalk_mae"],
            marker=_marker,
            color=_color,
            linewidth=2,
            label=f"quantile={_q:.2f}" + (" (default)" if _q == 0.95 else " (all pixels)"),
        )
        _axes1[1].plot(
            _x,
            _sub["residual_crosstalk_signed_mean"],
            marker=_marker,
            color=_color,
            linewidth=2,
            label=f"quantile={_q:.2f}",
        )

    _axes1[0].set_title("Suite 1: Residual Crosstalk MAE across Mixing Regimes")
    _axes1[0].set_ylabel("Mean |R_offdiag|")
    _axes1[0].set_xticks(_x)
    _axes1[0].set_xticklabels([_r.split(" ")[0] for _r in _regimes], rotation=35, ha="right")
    _axes1[0].grid(alpha=0.3)
    _axes1[0].legend()

    _axes1[1].axhline(0.0, color="black", linestyle="--", linewidth=1)
    _axes1[1].set_title("Signed Residual Bias (>0 = Under-Unmixed Ghost)")
    _axes1[1].set_ylabel("Mean R_offdiag (signed)")
    _axes1[1].set_xticks(_x)
    _axes1[1].set_xticklabels([_r.split(" ")[0] for _r in _regimes], rotation=35, ha="right")
    _axes1[1].grid(alpha=0.3)
    _axes1[1].legend()
    _fig1.tight_layout()

    # Visual 2D microscopy comparison on a representative asymmetric regime
    _rng_vis = np.random.default_rng(101)
    _gt1 = make_nuclei((256, 256), rng=_rng_vis)
    _gt2 = make_filaments((256, 256), rng=_rng_vis)
    _M_vis = np.array([[1.0, 0.10], [0.40, 1.0]], dtype=np.float64)
    _sim_vis = simulate_acquisition(
        [_gt1, _gt2],
        _M_vis,
        rng=np.random.default_rng(1999),
        peak_photons=5000.0,
        psf_sigma=1.2,
        read_noise_e=2.5,
        camera_offset=100.0,
    )
    _U_95 = compute_unmixing_matrix(_sim_vis["observed"], quantile=0.95, max_iters=200)
    _U_00 = compute_unmixing_matrix(_sim_vis["observed"], quantile=0.0, max_iters=200)
    _unm_95 = apply_unmixing_matrix(_sim_vis["observed"], _U_95)
    _unm_00 = apply_unmixing_matrix(_sim_vis["observed"], _U_00)

    _off_95 = (_U_95 @ np.array(_sim_vis["camera_offset"]))[1]
    _off_00 = (_U_00 @ np.array(_sim_vis["camera_offset"]))[1]
    _gain_95 = (_U_95 @ _M_vis)[1, 1]
    _gain_00 = (_U_00 @ _M_vis)[1, 1]
    _rec2_95 = (_unm_95[1] - _off_95) / _gain_95
    _rec2_00 = (_unm_00[1] - _off_00) / _gain_00
    _gt2_ph = _sim_vis["ground_truth"][1]

    _fig_vis, _ax_v = plt.subplots(2, 4, figsize=(14, 7))
    _panels = [
        (_sim_vis["ground_truth"][0], "GT Ch1 (Nuclei)", "magma", (0, 5000)),
        (_gt2_ph, "GT Ch2 (Filaments)", "viridis", (0, 5000)),
        (_sim_vis["observed"][0] - 100.0, "Mixed Ch1", "magma", (0, 5500)),
        (_sim_vis["observed"][1] - 100.0, "Mixed Ch2 (40% Ch1 bleed)", "viridis", (0, 5500)),
        (np.clip(_rec2_95, 0, None), f"Unmixed Ch2 (q=0.95)\nU[1,0]={_U_95[1,0]:.3f}", "viridis", (0, 5000)),
        (np.clip(_rec2_00, 0, None), f"Unmixed Ch2 (q=0.00)\nU[1,0]={_U_00[1,0]:.3f}", "viridis", (0, 5000)),
        (_rec2_95 - _gt2_ph, "Error (q=0.95 - GT Ch2)", "RdBu_r", (-1500, 1500)),
        (_rec2_00 - _gt2_ph, "Error (q=0.00 - GT Ch2)", "RdBu_r", (-1500, 1500)),
    ]
    for _idx, (_img, _title, _cmap, _clim) in enumerate(_panels):
        _ax = _ax_v[_idx // 4, _idx % 4]
        _im = _ax.imshow(_img, cmap=_cmap, vmin=_clim[0], vmax=_clim[1])
        _ax.set_title(_title, fontsize=9)
        _ax.axis("off")
        _fig_vis.colorbar(_im, ax=_ax, fraction=0.046, pad=0.04)
    _fig_vis.suptitle("Visual Microscopy Gallery: Mixed (0.40 / 0.10) — q=0.95 vs q=0.0", fontsize=11)
    _fig_vis.tight_layout()

    mo.vstack(
        [
            mo.md("## Suite 1: Bleed-Through Sweep & Visual Microscopy Gallery"),
            _fig1,
            _fig_vis,
        ]
    )
    return


@app.cell
def _(mo, np, pd, plt, suites):
    _df2 = pd.DataFrame(suites["suite_2_quantile_and_sparsity"]["records"])
    _piv_signed = _df2.pivot(
        index="fill_fraction", columns="quantile", values="residual_crosstalk_signed_mean"
    )
    _piv_mae = _df2.pivot(
        index="fill_fraction", columns="quantile", values="residual_crosstalk_mae"
    )

    _fig2, _axes2 = plt.subplots(1, 2, figsize=(12, 4.5))
    _vmax = max(0.05, float(np.max(np.abs(_piv_signed.values))))
    _im0 = _axes2[0].imshow(_piv_signed.values, cmap="RdBu_r", vmin=-_vmax, vmax=_vmax, aspect="auto")
    _axes2[0].set_title("Signed Residual Crosstalk (fill x quantile)")
    _fig2.colorbar(_im0, ax=_axes2[0], label="Mean R_offdiag (+ = under-unmixed)")

    _im1 = _axes2[1].imshow(_piv_mae.values, cmap="magma_r", vmin=0.0, aspect="auto")
    _axes2[1].set_title("Absolute Residual Crosstalk MAE (fill x quantile)")
    _fig2.colorbar(_im1, ax=_axes2[1], label="Mean |R_offdiag|")

    for _ax, _piv in ((_axes2[0], _piv_signed), (_axes2[1], _piv_mae)):
        _ax.set_xticks(range(len(_piv.columns)))
        _ax.set_xticklabels([f"{_c:.2f}" for _c in _piv.columns])
        _ax.set_yticks(range(len(_piv.index)))
        _ax.set_yticklabels([f"{_r:.2f}" for _r in _piv.index])
        _ax.set_xlabel("quantile")
        _ax.set_ylabel("Foreground fill_fraction")
        for _i in range(len(_piv.index)):
            for _j in range(len(_piv.columns)):
                _val = float(_piv.values[_i, _j])
                _ax.text(_j, _i, f"{_val:.3f}", ha="center", va="center", color="black", fontsize=8)

    _fig2.tight_layout()
    mo.vstack(
        [
            mo.md(
                """
                ## Suite 2: Sparsity × Quantile (Union Mask Collider Bias)
                Keeping only pixels where *either* channel exceeds `quantile` removes the joint background
                bulk, creating an L-shaped selection region (Berkson's paradox) that biases unmixing
                coefficients downward (positive residual ghost).
                """
            ),
            _fig2,
        ]
    )
    return


@app.cell
def _(mo, pd, plt, suites):
    _df3 = pd.DataFrame(suites["suite_3_snr_and_dynamic_range"]["records"])
    _df3_snr = _df3[_df3["sub_suite"] == "snr_downscale"]
    _df3_fc = _df3[_df3["sub_suite"] == "floodlight_candle"]
    _df3_gain = _df3[_df3["sub_suite"] == "gain_mismatch"]

    _fig3, _axes3 = plt.subplots(1, 3, figsize=(15, 4.5))

    # 3a: SNR vs downscale
    for _ds in sorted(_df3_snr["downscale"].unique()):
        _sub = _df3_snr[_df3_snr["downscale"] == _ds].sort_values("peak_photons")
        _lbl = "No downscale" if int(_ds) == 1 else f"downscale={int(_ds)}"
        _axes3[0].semilogx(
            _sub["peak_photons"], _sub["residual_crosstalk_mae"], marker="o", linewidth=2, label=_lbl
        )
    _axes3[0].set_title("3a: Photon SNR vs Spatial Downscaling")
    _axes3[0].set_xlabel("Peak Photons / px")
    _axes3[0].set_ylabel("Residual Crosstalk MAE")
    _axes3[0].grid(alpha=0.3)
    _axes3[0].legend()

    # 3b: Floodlight & Candle
    for _q in sorted(_df3_fc["quantile"].unique()):
        _sub = _df3_fc[_df3_fc["quantile"] == _q].sort_values("brightness_ratio")
        _axes3[1].semilogx(
            _sub["brightness_ratio"],
            _sub["residual_crosstalk_mae"],
            marker="s",
            linewidth=2,
            label=f"Residual MAE (q={_q:.2f})",
        )
    _axes3[1].set_title("3b: Floodlight & Candle (Dye1=50k vs Dye2)")
    _axes3[1].set_xlabel("Brightness Ratio (Dye1 / Dye2)")
    _axes3[1].set_ylabel("Residual Crosstalk MAE")
    _axes3[1].grid(alpha=0.3)
    _axes3[1].legend()

    # 3c: Gain mismatch
    _sub_g = _df3_gain.sort_values("effective_m10")
    _est_m10 = [-float(_u[1][0]) for _u in _sub_g["U_est"]]
    _true_m10 = _sub_g["effective_m10"].tolist()
    _axes3[2].plot(_true_m10, _est_m10, marker="o", linewidth=2, color="#9467bd", label="Estimated -U[1,0]")
    _axes3[2].plot([0, max(_true_m10)], [0, max(_true_m10)], "k--", linewidth=1, label="Ideal (y = x)")
    _axes3[2].axhline(1.0, color="#d62728", linestyle=":", linewidth=1.5, label="Hardcoded upper_bound=1.0")
    _axes3[2].set_title("3c: Detector Gain Mismatch (M_eff > 1.0)")
    _axes3[2].set_xlabel("Effective Bleed M_eff[1, 0]")
    _axes3[2].set_ylabel("Recovered -U[1, 0]")
    _axes3[2].grid(alpha=0.3)
    _axes3[2].legend()

    _fig3.tight_layout()
    mo.vstack(
        [
            mo.md("## Suite 3: SNR Limits, Floodlight & Candle, and Channel Gain Mismatch"),
            _fig3,
        ]
    )
    return


@app.cell
def _(mo, pd, plt, suites):
    _df4 = pd.DataFrame(suites["suite_4_colocalization_and_physics"]["records"])
    _modes = ["unconstrained", "physics_exact", "physics_loose_1.2x", "physics_underest_0.7x"]
    _colors = {
        "unconstrained": "#d62728",
        "physics_exact": "#2ca02c",
        "physics_loose_1.2x": "#1f77b4",
        "physics_underest_0.7x": "#ff7f0e",
    }

    _fig4, _axes4 = plt.subplots(1, 3, figsize=(15, 4.5))
    for _m in _modes:
        _sub = _df4[_df4["mode"] == _m].sort_values("colocalization_fraction")
        _axes4[0].plot(
            _sub["colocalization_fraction"],
            _sub["residual_crosstalk_signed_mean"],
            marker="o",
            linewidth=2,
            color=_colors[_m],
            label=_m,
        )
        _axes4[1].plot(
            _sub["colocalization_fraction"],
            _sub["overunmix_neg_tail_frac"],
            marker="s",
            linewidth=2,
            color=_colors[_m],
            label=_m,
        )
        _axes4[2].plot(
            _sub["colocalization_fraction"],
            _sub["n_iters"],
            marker="^",
            linewidth=2,
            color=_colors[_m],
            label=_m,
        )

    _axes4[0].axhline(0.0, color="black", linestyle="--", linewidth=1)
    _axes4[0].set_title("Signed Residual (<0 = Over-Unmixed)")
    _axes4[0].set_xlabel("Biological Co-localization Fraction")
    _axes4[0].set_ylabel("Mean R_offdiag")
    _axes4[0].grid(alpha=0.3)
    _axes4[0].legend(fontsize=8)

    _axes4[1].set_title("Shift-to-Negative Over-Unmixing Tail")
    _axes4[1].set_xlabel("Biological Co-localization Fraction")
    _axes4[1].set_ylabel("Fraction < -3*sigma")
    _axes4[1].grid(alpha=0.3)

    _axes4[2].set_title("Iterations Used (Bound Stalls Hit 200)")
    _axes4[2].set_xlabel("Biological Co-localization Fraction")
    _axes4[2].set_ylabel("n_iters")
    _axes4[2].grid(alpha=0.3)

    _fig4.tight_layout()
    mo.vstack(
        [
            mo.md("## Suite 4: Biological Co-localization & Physics-Bound Protection"),
            _fig4,
        ]
    )
    return


@app.cell
def _(make_fluorophore_panel, mo, np, pd, plt, suites):
    _df5 = pd.DataFrame(suites["suite_5_multichannel_cascades"]["records"])
    _panel6 = make_fluorophore_panel(6)
    _wl = _panel6["wavelengths"]

    _fig5_spec, _ax_sp = plt.subplots(figsize=(11, 3.8))
    _cmap_sp = plt.get_cmap("tab10")
    for _idx, (_name, _spec, (_b0, _b1)) in enumerate(
        zip(_panel6["names"], _panel6["spectra"], _panel6["bands"], strict=True)
    ):
        _c = _cmap_sp(_idx)
        _ax_sp.plot(_wl, _spec, color=_c, linewidth=2, label=_name)
        _ax_sp.axvspan(_b0, _b1, color=_c, alpha=0.14)
    _ax_sp.set_xlim(400, 740)
    _ax_sp.set_title("Suite 5: 6-Channel Stokes-Shifted Fluorophore Panel & Collection Bands")
    _ax_sp.set_xlabel("Wavelength (nm)")
    _ax_sp.set_ylabel("Normalized Emission")
    _ax_sp.grid(alpha=0.3)
    _ax_sp.legend(ncol=6, fontsize=8, loc="upper right")
    _fig5_spec.tight_layout()

    # 4-channel Stokes cascade matrix comparison (M_true, U_true, U_est, R)
    _row_c4 = _df5[
        (_df5["sub_suite"] == "stokes_cascade")
        & (_df5["n_channels"] == 4)
        & (_df5["mode"] == "unconstrained_q0")
    ].iloc[0]
    _mats_c4 = [
        (np.array(_row_c4["M_true"]), "M_true (4-ch Stokes)", "YlOrRd", (0.0, 1.0)),
        (np.array(_row_c4["U_true"]), "U_true = row_norm(M^-1)\n(Has positive off-diagonals!)", "RdBu_r", (-0.6, 0.6)),
        (np.array(_row_c4["U_est"]), "U_est (clamped <= 0)", "RdBu_r", (-0.6, 0.6)),
        (np.array(_row_c4["R"]), "Residual R = row_norm(U_est @ M)", "RdBu_r", (-0.4, 0.4)),
    ]
    _fig5_mat, _ax_m = plt.subplots(1, 4, figsize=(15, 4.0))
    for _idx, (_mat, _title, _cmap, (_vmin, _vmax)) in enumerate(_mats_c4):
        _ax = _ax_m[_idx]
        _im = _ax.imshow(_mat, cmap=_cmap, vmin=_vmin, vmax=_vmax)
        _ax.set_title(_title, fontsize=9)
        _ax.set_xticks(range(4))
        _ax.set_yticks(range(4))
        for _r in range(4):
            for _c in range(4):
                _ax.text(_c, _r, f"{_mat[_r, _c]:.3f}", ha="center", va="center", fontsize=8, color="black")
        _fig5_mat.colorbar(_im, ax=_ax, fraction=0.046, pad=0.04)
    _fig5_mat.tight_layout()

    # Summary bar chart comparing Stokes cascade vs Symmetric
    _df5_cmp = _df5[_df5["quantile"] == 0.0].copy()
    _df5_cmp["label"] = _df5_cmp["sub_suite"] + " C=" + _df5_cmp["n_channels"].astype(str) + " (" + _df5_cmp["mode"] + ")"
    _fig5_bar, _ax_b = plt.subplots(figsize=(11, 4.0))
    _y_pos = np.arange(len(_df5_cmp))
    _bar_colors = [
        "#d62728" if _s == "stokes_cascade" else "#2ca02c"
        for _s in _df5_cmp["sub_suite"]
    ]
    _ax_b.barh(_y_pos, _df5_cmp["residual_crosstalk_mae"], color=_bar_colors)
    _ax_b.set_yticks(_y_pos)
    _ax_b.set_yticklabels(_df5_cmp["label"], fontsize=8)
    _ax_b.invert_yaxis()
    _ax_b.set_xlabel("Residual Crosstalk MAE (mean |R_offdiag|)")
    _ax_b.set_title("Stokes Cascade (positive U_true entries clamped) vs Symmetric All-Negative Inverse")
    _ax_b.grid(axis="x", alpha=0.3)
    _fig5_bar.tight_layout()

    mo.vstack(
        [
            mo.md("## Suite 5: Multi-Channel (C=3, 4, 6) Stokes-Shift Cascades"),
            _fig5_spec,
            _fig5_mat,
            _fig5_bar,
        ]
    )
    return


@app.cell
def _(mo, pd, plt, suites):
    _df6 = pd.DataFrame(suites["suite_6_artifacts_and_compartments"]["records"])
    _df6_ex = _df6[_df6["sub_suite"] == "mutually_exclusive"]
    _df6_off = _df6[_df6["sub_suite"] == "camera_offset"]
    _df6_af = _df6[_df6["sub_suite"] == "autofluorescence"]
    _df6_sat = _df6[_df6["sub_suite"] == "saturation_uint16"]
    _df6_hp = _df6[_df6["sub_suite"] == "hot_pixels"]

    _fig6, _axes6 = plt.subplots(2, 2, figsize=(13, 8.5))

    # 6a: Mutually exclusive
    for _q in sorted(_df6_ex["quantile"].unique()):
        _sub = _df6_ex[_df6_ex["quantile"] == _q].sort_values("m10")
        _axes6[0, 0].plot(
            _sub["m10"], _sub["residual_crosstalk_mae"], marker="o", linewidth=2, label=f"q={_q:.2f}"
        )
    _axes6[0, 0].set_title("6a: Mutually Exclusive Voronoi Membranes & Nuclei")
    _axes6[0, 0].set_xlabel("True Bleed M[1, 0]")
    _axes6[0, 0].set_ylabel("Residual Crosstalk MAE")
    _axes6[0, 0].grid(alpha=0.3)
    _axes6[0, 0].legend()

    # 6b: Camera offset & shared autofluorescence
    _axes6[0, 1].plot(
        _df6_af["autofluorescence_frac"] * 100.0,
        _df6_af["residual_crosstalk_mae"],
        marker="s",
        linewidth=2,
        color="#ff7f0e",
        label="Spatially varying autofluorescence (%)",
    )
    _off_max = float(_df6_off["residual_crosstalk_mae"].max())
    _axes6[0, 1].axhline(
        _off_max, color="#1f77b4", linestyle="--", linewidth=1.5, label=f"Max MAE across constant offsets (0..1000): {_off_max:.4f}"
    )
    _axes6[0, 1].set_title("6b: Camera Offset Invariance vs Autofluorescence")
    _axes6[0, 1].set_xlabel("Shared Autofluorescence (% of median signal)")
    _axes6[0, 1].set_ylabel("Residual Crosstalk MAE")
    _axes6[0, 1].grid(alpha=0.3)
    _axes6[0, 1].legend(fontsize=8)

    # 6c: uint16 saturation +/- downscaling
    for _ds in sorted(_df6_sat["downscale"].unique()):
        _sub = _df6_sat[_df6_sat["downscale"] == _ds].sort_values("saturation_fraction")
        _lbl = "No downscale (uint16 masked)" if int(_ds) == 1 else "downscale=2 (float64 bypasses mask)"
        _axes6[1, 0].plot(
            _sub["saturation_fraction"] * 100.0,
            _sub["residual_crosstalk_mae"],
            marker="o",
            linewidth=2,
            label=_lbl,
        )
    _axes6[1, 0].set_title("6c: uint16 Sensor Saturation (+/- Downscaling)")
    _axes6[1, 0].set_xlabel("Saturated Pixels in Ch1 (%)")
    _axes6[1, 0].set_ylabel("Residual Crosstalk MAE")
    _axes6[1, 0].grid(alpha=0.3)
    _axes6[1, 0].legend(fontsize=8)

    # 6d: Hot pixels
    for _meth in ("marginal_entropy", "mutual_information"):
        _sub = _df6_hp[_df6_hp["method"] == _meth].sort_values("n_hot_pixels")
        _axes6[1, 1].plot(
            _sub["n_hot_pixels"],
            _sub["residual_crosstalk_mae"],
            marker="o",
            linewidth=2,
            label=_meth,
        )
    _axes6[1, 1].set_title("6d: Hot-Pixel Outlier Collapse (20x Peak)")
    _axes6[1, 1].set_xlabel("Hot Pixels per Channel")
    _axes6[1, 1].set_ylabel("Residual Crosstalk MAE")
    _axes6[1, 1].grid(alpha=0.3)
    _axes6[1, 1].legend()

    _fig6.tight_layout()
    mo.vstack(
        [
            mo.md("## Suite 6: Real-World Artifacts & Mutually Exclusive Compartments"),
            _fig6,
        ]
    )
    return


@app.cell
def _(mo, pd, plt, suites):
    _df7 = pd.DataFrame(suites["suite_7_methods_and_scaling"]["records"])
    _df7_sz = _df7[_df7["sub_suite"] == "size_scaling"]
    _df7_ch = _df7[_df7["sub_suite"] == "channel_scaling"]
    _df7_tr = _df7[_df7["sub_suite"] == "step_mult_trajectories"]

    _fig7, _axes7 = plt.subplots(1, 3, figsize=(15, 4.5))

    # 7a: Size scaling
    for _meth in ("marginal_entropy", "mutual_information"):
        _sub = _df7_sz[_df7_sz["method"] == _meth].sort_values("image_size")
        _axes7[0].plot(
            _sub["image_size"], _sub["runtime_s"], marker="o", linewidth=2, label=_meth
        )
    _axes7[0].set_title("7a: Runtime vs Image Width (C=2)")
    _axes7[0].set_xlabel("Image Size (N x N)")
    _axes7[0].set_ylabel("Runtime (s)")
    _axes7[0].grid(alpha=0.3)
    _axes7[0].legend()

    # 7b: Channel scaling
    for _meth in ("marginal_entropy", "mutual_information"):
        _sub = _df7_ch[_df7_ch["method"] == _meth].sort_values("n_channels")
        _axes7[1].plot(
            _sub["n_channels"], _sub["runtime_s"], marker="s", linewidth=2, label=_meth
        )
    _axes7[1].set_title("7b: Runtime vs Channel Count (256x256)")
    _axes7[1].set_xlabel("Number of Channels (C)")
    _axes7[1].set_ylabel("Runtime (s)")
    _axes7[1].grid(alpha=0.3)
    _axes7[1].legend()

    # 7c: Step mult trajectories
    for _idx, _row in _df7_tr.sort_values("step_mult").iterrows():
        _traj = _row["trajectory_residual_mae"]
        _axes7[2].plot(
            range(1, len(_traj) + 1),
            _traj,
            linewidth=2,
            label=f"step_mult={_row['step_mult']:.2f} ({len(_traj)} iters)",
        )
    _axes7[2].set_title("7c: Convergence Trajectories by step_mult")
    _axes7[2].set_xlabel("Iteration")
    _axes7[2].set_ylabel("Residual Crosstalk MAE")
    _axes7[2].grid(alpha=0.3)
    _axes7[2].legend(fontsize=8)

    _fig7.tight_layout()
    mo.vstack(
        [
            mo.md("## Suite 7: Optimization Methods, Runtime Scaling & Convergence Trajectories"),
            _fig7,
        ]
    )
    return


@app.cell
def _(mo):
    sb_m10 = mo.ui.slider(start=0.0, stop=0.9, step=0.05, value=0.35, label="Bleed M[1,0] (Ch1 -> Ch2)")
    sb_m01 = mo.ui.slider(start=0.0, stop=0.9, step=0.05, value=0.10, label="Bleed M[0,1] (Ch2 -> Ch1)")
    sb_photons = mo.ui.slider(start=100, stop=20000, step=100, value=5000, label="Peak Photons")
    sb_coloc = mo.ui.slider(start=0.0, stop=1.0, step=0.1, value=0.0, label="Biological Co-localization")
    sb_quantile = mo.ui.slider(start=0.0, stop=0.95, step=0.05, value=0.95, label="Selection Quantile")
    sb_method = mo.ui.dropdown(
        options=["marginal_entropy", "mutual_information"],
        value="marginal_entropy",
        label="Objective Method",
    )
    sb_physics = mo.ui.checkbox(value=False, label="Constrain with exact theoretical_mixing_matrix")

    mo.vstack(
        [
            mo.md(
                """
                ## Interactive Live Unmixing Sandbox
                Experiment interactively with bleed-through, photon noise, biological co-localization,
                pixel selection `quantile`, and physics constraints on a 128×128 synthetic sample.
                """
            ),
            mo.hstack([sb_m10, sb_m01, sb_photons], widths="equal"),
            mo.hstack([sb_coloc, sb_quantile, sb_method, sb_physics], widths="equal"),
        ]
    )
    return sb_coloc, sb_m01, sb_m10, sb_method, sb_photons, sb_physics, sb_quantile


@app.cell
def _(
    apply_unmixing_matrix,
    compute_unmixing_matrix,
    evaluate_unmixing,
    make_colocalized_pair,
    make_filaments,
    make_nuclei,
    mo,
    np,
    plt,
    sb_coloc,
    sb_m01,
    sb_m10,
    sb_method,
    sb_photons,
    sb_physics,
    sb_quantile,
    simulate_acquisition,
):
    import time as _time

    _rng_s = np.random.default_rng(42)
    if float(sb_coloc.value) <= 0.0:
        _c1 = make_nuclei((128, 128), rng=_rng_s)
        _c2 = make_filaments((128, 128), rng=_rng_s)
    else:
        _c1, _c2 = make_colocalized_pair(
            (128, 128), rng=_rng_s, colocalization_fraction=float(sb_coloc.value)
        )

    _M_sb = np.array(
        [[1.0, float(sb_m01.value)], [float(sb_m10.value), 1.0]], dtype=np.float64
    )
    _sim_sb = simulate_acquisition(
        [_c1, _c2],
        _M_sb,
        rng=np.random.default_rng(43),
        peak_photons=float(sb_photons.value),
        psf_sigma=1.1,
        read_noise_e=2.5,
        camera_offset=100.0,
    )

    _t0 = _time.perf_counter()
    _mats_sb = compute_unmixing_matrix(
        _sim_sb["observed"],
        quantile=float(sb_quantile.value),
        method=str(sb_method.value),
        theoretical_mixing_matrix=_M_sb if sb_physics.value else None,
        return_iters=True,
        max_iters=200,
    )
    _dt = _time.perf_counter() - _t0
    _U_sb = np.asarray(_mats_sb[-1], dtype=np.float64)
    _metrics_sb = evaluate_unmixing(
        _U_sb,
        _M_sb,
        _sim_sb["observed"],
        _sim_sb["ground_truth"],
        camera_offset=_sim_sb["camera_offset"],
        noise_sigma=_sim_sb["noise_sigma"],
        runtime_s=_dt,
        n_iters=int(_mats_sb.shape[0]),
        max_iters=200,
    )

    _unm_sb = apply_unmixing_matrix(_sim_sb["observed"], _U_sb)
    _off_sb = _U_sb @ np.asarray(_sim_sb["camera_offset"], dtype=np.float64)
    _gain_sb = (_U_sb @ _M_sb)[1, 1]
    _rec2_sb = (_unm_sb[1] - _off_sb[1]) / (_gain_sb if abs(_gain_sb) > 1e-12 else 1.0)
    _gt2_sb = _sim_sb["ground_truth"][1]
    _mix2_sb = _sim_sb["observed"][1] - _sim_sb["camera_offset"][1]
    _mix1_sb = _sim_sb["observed"][0] - _sim_sb["camera_offset"][0]

    _fig_sb, _ax_sb = plt.subplots(2, 3, figsize=(13, 8))
    _v_hi = max(float(_gt2_sb.max()), 1.0)
    for _col_idx, (_arr, _ttl, _cm, _cl) in enumerate(
        [
            (_gt2_sb, "Ground Truth Ch2", "viridis", (0, _v_hi)),
            (_mix2_sb, "Mixed Ch2 (offset removed)", "viridis", (0, _v_hi * 1.2)),
            (np.clip(_rec2_sb, 0, None), "Unmixed Ch2", "viridis", (0, _v_hi)),
        ]
    ):
        _im = _ax_sb[0, _col_idx].imshow(_arr, cmap=_cm, vmin=_cl[0], vmax=_cl[1])
        _ax_sb[0, _col_idx].set_title(_ttl, fontsize=9)
        _ax_sb[0, _col_idx].axis("off")
        _fig_sb.colorbar(_im, ax=_ax_sb[0, _col_idx], fraction=0.046, pad=0.04)

    _err_lim = max(50.0, 0.35 * _v_hi)
    _im_err = _ax_sb[1, 0].imshow(_rec2_sb - _gt2_sb, cmap="RdBu_r", vmin=-_err_lim, vmax=_err_lim)
    _ax_sb[1, 0].set_title("Residual Error (Unmixed - GT Ch2)", fontsize=9)
    _ax_sb[1, 0].axis("off")
    _fig_sb.colorbar(_im_err, ax=_ax_sb[1, 0], fraction=0.046, pad=0.04)

    # Scatter plot Ch1 vs Ch2
    _flat1 = _mix1_sb.ravel()[::4]
    _flat2 = _mix2_sb.ravel()[::4]
    _ax_sb[1, 1].scatter(_flat1, _flat2, s=3, alpha=0.25, color="#1f77b4", label="Mixed pixels")
    _x_line = np.linspace(0.0, max(float(_flat1.max()), 1.0), 50)
    _ax_sb[1, 1].plot(_x_line, float(sb_m10.value) * _x_line, "k--", linewidth=1.5, label=f"True slope {sb_m10.value:.2f}")
    _ax_sb[1, 1].plot(_x_line, (-_U_sb[1, 0]) * _x_line, "r-", linewidth=1.5, label=f"Est slope {-_U_sb[1,0]:.3f}")
    _ax_sb[1, 1].set_title("Ch1 vs Ch2 Intensity Scatter")
    _ax_sb[1, 1].set_xlabel("Ch1 (offset removed)")
    _ax_sb[1, 1].set_ylabel("Ch2 (offset removed)")
    _ax_sb[1, 1].legend(fontsize=8)
    _ax_sb[1, 1].grid(alpha=0.3)

    # Shift-to-negative histogram
    _low_lim = -0.35 * _v_hi
    _hi_lim = 0.65 * _v_hi
    _ax_sb[1, 2].hist(_rec2_sb.ravel(), bins=80, range=(_low_lim, _hi_lim), color="#2ca02c", alpha=0.75)
    _ax_sb[1, 2].axvline(0.0, color="black", linestyle="--", linewidth=1.2)
    _ax_sb[1, 2].set_title("Unmixed Ch2 Histogram (Shift-to-Negative Check)")
    _ax_sb[1, 2].set_xlabel("Intensity (offset removed)")
    _ax_sb[1, 2].set_ylabel("Pixel Count")
    _ax_sb[1, 2].grid(alpha=0.3)

    _fig_sb.tight_layout()

    _summary_md = mo.md(
        f"""
        **Sandbox Results** (`{_metrics_sb['n_iters']}` iters in `{_metrics_sb['runtime_s']:.3f}s`):
        - `U_est`: `[[1.000, {_U_sb[0,1]:.4f}], [{_U_sb[1,0]:.4f}, 1.000]]` | `U_true`: `[[1.000, {_metrics_sb['U_true'][0][1]:.4f}], [{_metrics_sb['U_true'][1][0]:.4f}, 1.000]]`
        - **Residual Crosstalk MAE:** `{_metrics_sb['residual_crosstalk_mae']:.4f}` | **Signed Bias:** `{_metrics_sb['residual_crosstalk_signed_mean']:+.4f}`
        - **Mean Pearson r:** `{_metrics_sb['mean_pearson_r_before']:.4f}` → **`{_metrics_sb['mean_pearson_r_after']:.4f}`** | **NRMSE:** `{_metrics_sb['mean_nrmse_after']:.4f}` | **Neg-Tail Over-Unmix:** `{_metrics_sb['overunmix_neg_tail_frac']:.3%}`
        """
    )
    mo.vstack([_summary_md, _fig_sb])
    return


if __name__ == "__main__":
    app.run()
