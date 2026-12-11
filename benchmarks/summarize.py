"""Generate a compact GitHub-Flavored Markdown summary from benchmark JSON."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Any


MAX_OUTPUT_CHARS = 35_000


def _fmt_float(val: Any, fmt: str = ".4f", default: str = "—") -> str:
    if val is None:
        return default
    try:
        return format(float(val), fmt)
    except (TypeError, ValueError):
        return default


def _fmt_pct(val: Any, default: str = "—") -> str:
    if val is None:
        return default
    try:
        return f"{float(val) * 100.0:.2f}%"
    except (TypeError, ValueError):
        return default


def _md_table(headers: list[str], rows: list[list[str]]) -> str:
    if not rows:
        return "_No records._"
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return "\n".join(lines)


def _format_suite_1(records: list[dict[str, Any]]) -> str:
    regimes: list[str] = list(dict.fromkeys(r["regime"] for r in records))
    by_key = {(r["regime"], float(r["quantile"])): r for r in records}
    headers = [
        "Regime",
        "q=0.95 |R_off|",
        "q=0.95 signed",
        "q=0.95 U[1,0]",
        "q=0.0 |R_off|",
        "q=0.0 signed",
        "q=0.0 U[1,0]",
    ]
    rows: list[list[str]] = []
    for reg in regimes:
        r95 = by_key.get((reg, 0.95))
        r00 = by_key.get((reg, 0.0))
        u95 = r95["U_est"][1][0] if r95 and "U_est" in r95 else None
        u00 = r00["U_est"][1][0] if r00 and "U_est" in r00 else None
        rows.append(
            [
                f"`{reg}`",
                _fmt_float(r95.get("residual_crosstalk_mae") if r95 else None),
                _fmt_float(r95.get("residual_crosstalk_signed_mean") if r95 else None, "+.4f"),
                _fmt_float(u95),
                _fmt_float(r00.get("residual_crosstalk_mae") if r00 else None),
                _fmt_float(r00.get("residual_crosstalk_signed_mean") if r00 else None, "+.4f"),
                _fmt_float(u00),
            ]
        )
    return "### Suite 1: Bleed-Through Sweep (`q=0.95` vs `q=0.0`)\n\n" + _md_table(headers, rows)


def _format_suite_2(records: list[dict[str, Any]]) -> str:
    fills = sorted({float(r["fill_fraction"]) for r in records})
    quantiles = sorted({float(r["quantile"]) for r in records})
    by_key = {(float(r["fill_fraction"]), float(r["quantile"])): r for r in records}
    headers = ["fill_fraction"] + [f"q={q:.2f}" for q in quantiles]
    rows: list[list[str]] = []
    for fill in fills:
        row = [f"{fill:.2f}"]
        for q in quantiles:
            rec = by_key.get((fill, q))
            if rec is None:
                row.append("—")
            else:
                mae = _fmt_float(rec.get("residual_crosstalk_mae"), ".3f")
                sgn = _fmt_float(rec.get("residual_crosstalk_signed_mean"), "+.3f")
                row.append(f"{mae} ({sgn})")
        rows.append(row)
    return (
        "### Suite 2: Sparsity × Quantile (`|R_off|` and signed `R_off`)\n\n"
        + _md_table(headers, rows)
    )


def _format_suite_3(records: list[dict[str, Any]]) -> str:
    parts: list[str] = ["### Suite 3: SNR Limits, Floodlight & Candle, and Gain Mismatch"]

    # 3a: snr_downscale
    snr_recs = [r for r in records if r.get("sub_suite") == "snr_downscale"]
    if snr_recs:
        photons_list = sorted({float(r["peak_photons"]) for r in snr_recs})
        ds_list = sorted({int(r["downscale"]) for r in snr_recs})
        by_key = {(float(r["peak_photons"]), int(r["downscale"])): r for r in snr_recs}
        headers = ["Peak Photons"] + [f"ds={ds} |R_off|" for ds in ds_list]
        rows = []
        for p in photons_list:
            row = [f"{int(p)}"]
            for ds in ds_list:
                rec = by_key.get((p, ds))
                row.append(_fmt_float(rec.get("residual_crosstalk_mae") if rec else None))
            rows.append(row)
        parts.append("#### 3a: Photon SNR × Spatial Downscale\n\n" + _md_table(headers, rows))

    # 3b: floodlight_candle
    fc_recs = [r for r in records if r.get("sub_suite") == "floodlight_candle"]
    if fc_recs:
        ratios = sorted({float(r["brightness_ratio"]) for r in fc_recs})
        by_key = {(float(r["brightness_ratio"]), float(r["quantile"])): r for r in fc_recs}
        headers = [
            "Ratio (Dye1:Dye2)",
            "q=0.0 |R_off|",
            "q=0.0 Pearson r",
            "q=0.95 |R_off|",
            "q=0.95 Pearson r",
        ]
        rows = []
        for ratio in ratios:
            r0 = by_key.get((ratio, 0.0))
            r95 = by_key.get((ratio, 0.95))
            rows.append(
                [
                    f"{int(round(ratio))}:1",
                    _fmt_float(r0.get("residual_crosstalk_mae") if r0 else None),
                    _fmt_float(r0.get("mean_pearson_r_after") if r0 else None),
                    _fmt_float(r95.get("residual_crosstalk_mae") if r95 else None),
                    _fmt_float(r95.get("mean_pearson_r_after") if r95 else None),
                ]
            )
        parts.append("#### 3b: Floodlight & Candle\n\n" + _md_table(headers, rows))

    # 3c: gain_mismatch
    gain_recs = sorted(
        (r for r in records if r.get("sub_suite") == "gain_mismatch"),
        key=lambda r: float(r["ch2_gain"]),
    )
    if gain_recs:
        headers = [
            "Ch2 Gain",
            "Effective M_eff[1,0]",
            "Recovered -U[1,0]",
            "|R_off|",
            "Iters",
            "Stall",
        ]
        rows = []
        for rec in gain_recs:
            est_m10 = -float(rec["U_est"][1][0]) if "U_est" in rec else None
            rows.append(
                [
                    f"{rec['ch2_gain']:.1f}x",
                    _fmt_float(rec.get("effective_m10")),
                    _fmt_float(est_m10),
                    _fmt_float(rec.get("residual_crosstalk_mae")),
                    str(rec.get("n_iters", "—")),
                    "YES" if rec.get("hit_max_iters") else "no",
                ]
            )
        parts.append("#### 3c: Detector Gain Mismatch\n\n" + _md_table(headers, rows))

    return "\n\n".join(parts)


def _format_suite_4(records: list[dict[str, Any]]) -> str:
    colocs = sorted({float(r["colocalization_fraction"]) for r in records})
    modes = ["unconstrained", "physics_exact", "physics_loose_1.2x", "physics_underest_0.7x"]
    present_modes = [m for m in modes if any(r.get("mode") == m for r in records)]
    by_key = {(float(r["colocalization_fraction"]), r["mode"]): r for r in records}
    headers = ["Co-loc"] + [f"{m} (signed R / neg% / iters)" for m in present_modes]
    rows = []
    for c in colocs:
        row = [f"{c:.2f}"]
        for m in present_modes:
            rec = by_key.get((c, m))
            if rec is None:
                row.append("—")
            else:
                sgn = _fmt_float(rec.get("residual_crosstalk_signed_mean"), "+.3f")
                neg = _fmt_pct(rec.get("overunmix_neg_tail_frac"))
                iters = rec.get("n_iters", "—")
                stall = "*" if rec.get("hit_max_iters") else ""
                row.append(f"{sgn} / {neg} / {iters}{stall}")
        rows.append(row)
    return (
        "### Suite 4: Biological Co-localization & Physics Bounds (`*` = hit max_iters)\n\n"
        + _md_table(headers, rows)
    )


def _format_suite_5(records: list[dict[str, Any]]) -> str:
    headers = [
        "Scenario",
        "Pos U_true",
        "U_offdiag MAE",
        "|R_off|",
        "Max |R_off|",
        "Pearson r",
        "Iters",
    ]
    rows = []
    for rec in records:
        rows.append(
            [
                f"`{rec['scenario']}`",
                str(rec.get("n_positive_u_true_entries", "—")),
                _fmt_float(rec.get("u_offdiag_mae")),
                _fmt_float(rec.get("residual_crosstalk_mae")),
                _fmt_float(rec.get("residual_crosstalk_max")),
                _fmt_float(rec.get("mean_pearson_r_after")),
                str(rec.get("n_iters", "—")),
            ]
        )
    return "### Suite 5: Multi-Channel Cascades & Symmetric Mixing\n\n" + _md_table(headers, rows)


def _format_suite_6(records: list[dict[str, Any]]) -> str:
    parts: list[str] = ["### Suite 6: Compartments, Offsets, Autofluorescence, Saturation & Hot Pixels"]

    # 6a: mutually_exclusive
    ex_recs = [r for r in records if r.get("sub_suite") == "mutually_exclusive"]
    if ex_recs:
        m10s = sorted({float(r["m10"]) for r in ex_recs})
        by_key = {(float(r["m10"]), float(r["quantile"])): r for r in ex_recs}
        headers = ["True M[1,0]", "q=0.0 |R_off|", "q=0.0 U[1,0]", "q=0.95 |R_off|", "q=0.95 U[1,0]"]
        rows = []
        for m10 in m10s:
            r0 = by_key.get((m10, 0.0))
            r95 = by_key.get((m10, 0.95))
            rows.append(
                [
                    f"{m10:.2f}",
                    _fmt_float(r0.get("residual_crosstalk_mae") if r0 else None),
                    _fmt_float(r0["U_est"][1][0] if r0 and "U_est" in r0 else None),
                    _fmt_float(r95.get("residual_crosstalk_mae") if r95 else None),
                    _fmt_float(r95["U_est"][1][0] if r95 and "U_est" in r95 else None),
                ]
            )
        parts.append("#### 6a: Mutually Exclusive Compartments\n\n" + _md_table(headers, rows))

    # 6b: camera_offset & autofluorescence
    off_recs = sorted(
        (r for r in records if r.get("sub_suite") == "camera_offset"),
        key=lambda r: float(r["camera_offset"]),
    )
    af_recs = sorted(
        (r for r in records if r.get("sub_suite") == "autofluorescence"),
        key=lambda r: float(r["autofluorescence_frac"]),
    )
    if off_recs or af_recs:
        headers = ["Sub-suite", "Setting", "|R_off|", "Signed R_off", "Pearson r"]
        rows = []
        for rec in off_recs:
            rows.append(
                [
                    "camera_offset",
                    f"offset={rec['camera_offset']:.0f}",
                    _fmt_float(rec.get("residual_crosstalk_mae")),
                    _fmt_float(rec.get("residual_crosstalk_signed_mean"), "+.4f"),
                    _fmt_float(rec.get("mean_pearson_r_after")),
                ]
            )
        for rec in af_recs:
            rows.append(
                [
                    "autofluorescence",
                    f"af={rec['autofluorescence_frac']:.2f}",
                    _fmt_float(rec.get("residual_crosstalk_mae")),
                    _fmt_float(rec.get("residual_crosstalk_signed_mean"), "+.4f"),
                    _fmt_float(rec.get("mean_pearson_r_after")),
                ]
            )
        parts.append("#### 6b: Camera Offset & Autofluorescence\n\n" + _md_table(headers, rows))

    # 6c: saturation_uint16
    sat_recs = [r for r in records if r.get("sub_suite") == "saturation_uint16"]
    if sat_recs:
        sats = sorted({float(r["saturation_fraction"]) for r in sat_recs})
        by_key = {(float(r["saturation_fraction"]), int(r["downscale"])): r for r in sat_recs}
        headers = ["Target Sat", "Actual Sat", "ds=1 |R_off|", "ds=1 r", "ds=2 |R_off|", "ds=2 r"]
        rows = []
        for sf in sats:
            r1 = by_key.get((sf, 1))
            r2 = by_key.get((sf, 2))
            actual = (r1 or r2 or {}).get("actual_sat_fraction")
            rows.append(
                [
                    _fmt_pct(sf),
                    _fmt_pct(actual),
                    _fmt_float(r1.get("residual_crosstalk_mae") if r1 else None),
                    _fmt_float(r1.get("mean_pearson_r_after") if r1 else None),
                    _fmt_float(r2.get("residual_crosstalk_mae") if r2 else None),
                    _fmt_float(r2.get("mean_pearson_r_after") if r2 else None),
                ]
            )
        parts.append("#### 6c: uint16 Saturation (± Downscale)\n\n" + _md_table(headers, rows))

    # 6d: hot_pixels
    hp_recs = [r for r in records if r.get("sub_suite") == "hot_pixels"]
    if hp_recs:
        hps = sorted({int(r["n_hot_pixels"]) for r in hp_recs})
        by_key = {(int(r["n_hot_pixels"]), r["method"]): r for r in hp_recs}
        headers = [
            "Hot Pixels",
            "marginal_entropy |R_off|",
            "marginal_entropy r",
            "mutual_information |R_off|",
            "mutual_information r",
        ]
        rows = []
        for hp in hps:
            rme = by_key.get((hp, "marginal_entropy"))
            rmi = by_key.get((hp, "mutual_information"))
            rows.append(
                [
                    str(hp),
                    _fmt_float(rme.get("residual_crosstalk_mae") if rme else None),
                    _fmt_float(rme.get("mean_pearson_r_after") if rme else None),
                    _fmt_float(rmi.get("residual_crosstalk_mae") if rmi else None),
                    _fmt_float(rmi.get("mean_pearson_r_after") if rmi else None),
                ]
            )
        parts.append("#### 6d: Hot-Pixel Outliers\n\n" + _md_table(headers, rows))

    return "\n\n".join(parts)


def _format_suite_7(records: list[dict[str, Any]]) -> str:
    parts: list[str] = ["### Suite 7: Optimization Methods, Runtime Scaling & Convergence"]

    # 7a: size_scaling
    sz_recs = [r for r in records if r.get("sub_suite") == "size_scaling"]
    if sz_recs:
        sizes = sorted({int(r["image_size"]) for r in sz_recs})
        by_key = {(int(r["image_size"]), r["method"]): r for r in sz_recs}
        headers = ["Size", "ME Time (s)", "ME |R_off|", "MI Time (s)", "MI |R_off|"]
        rows = []
        for sz in sizes:
            rme = by_key.get((sz, "marginal_entropy"))
            rmi = by_key.get((sz, "mutual_information"))
            rows.append(
                [
                    f"{sz}×{sz}",
                    _fmt_float(rme.get("runtime_s") if rme else None, ".3f"),
                    _fmt_float(rme.get("residual_crosstalk_mae") if rme else None),
                    _fmt_float(rmi.get("runtime_s") if rmi else None, ".3f"),
                    _fmt_float(rmi.get("residual_crosstalk_mae") if rmi else None),
                ]
            )
        parts.append("#### 7a: Image Size Scaling\n\n" + _md_table(headers, rows))

    # 7b: channel_scaling
    ch_recs = [r for r in records if r.get("sub_suite") == "channel_scaling"]
    if ch_recs:
        chs = sorted({int(r["n_channels"]) for r in ch_recs})
        by_key = {(int(r["n_channels"]), r["method"]): r for r in ch_recs}
        headers = ["Channels", "ME Time (s)", "ME |R_off|", "MI Time (s)", "MI |R_off|"]
        rows = []
        for ch in chs:
            rme = by_key.get((ch, "marginal_entropy"))
            rmi = by_key.get((ch, "mutual_information"))
            rows.append(
                [
                    f"C={ch}",
                    _fmt_float(rme.get("runtime_s") if rme else None, ".3f"),
                    _fmt_float(rme.get("residual_crosstalk_mae") if rme else None),
                    _fmt_float(rmi.get("runtime_s") if rmi else None, ".3f"),
                    _fmt_float(rmi.get("residual_crosstalk_mae") if rmi else None),
                ]
            )
        parts.append("#### 7b: Channel Count Scaling\n\n" + _md_table(headers, rows))

    # 7c: step_mult_trajectories
    tr_recs = sorted(
        (r for r in records if r.get("sub_suite") == "step_mult_trajectories"),
        key=lambda r: float(r["step_mult"]),
    )
    if tr_recs:
        headers = ["step_mult", "Final |R_off|", "Iters", "Time (s)", "Stall"]
        rows = [
            [
                f"{rec['step_mult']:.2f}",
                _fmt_float(rec.get("residual_crosstalk_mae")),
                str(rec.get("n_iters", "—")),
                _fmt_float(rec.get("runtime_s"), ".3f"),
                "YES" if rec.get("hit_max_iters") else "no",
            ]
            for rec in tr_recs
        ]
        parts.append("#### 7c: Step Multiplier Convergence\n\n" + _md_table(headers, rows))

    return "\n\n".join(parts)


_SUITE_FORMATTERS = {
    "suite_1_bleedthrough_sweep": _format_suite_1,
    "suite_2_quantile_and_sparsity": _format_suite_2,
    "suite_3_snr_and_dynamic_range": _format_suite_3,
    "suite_4_colocalization_and_physics": _format_suite_4,
    "suite_5_multichannel_cascades": _format_suite_5,
    "suite_6_artifacts_and_compartments": _format_suite_6,
    "suite_7_methods_and_scaling": _format_suite_7,
}


def build_markdown_summary(payload: dict[str, Any], title: str = "Picasso Synthetic Benchmarks") -> str:
    meta = payload.get("metadata", {})
    suites: dict[str, dict[str, Any]] = payload.get("suites", {})
    all_records = [rec for s in suites.values() for rec in s.get("records", [])]

    median_r_mae = (
        statistics.median(float(r["residual_crosstalk_mae"]) for r in all_records)
        if all_records
        else None
    )
    median_pearson = (
        statistics.median(float(r["mean_pearson_r_after"]) for r in all_records)
        if all_records
        else None
    )
    total_stalls = sum(1 for r in all_records if r.get("hit_max_iters"))

    lines: list[str] = [
        f"## {title}",
        "",
        (
            f"**Commit:** `{meta.get('git_commit', 'unknown')}` | "
            f"**UTC:** `{meta.get('timestamp_utc', '')}` | "
            f"**Python:** `{meta.get('python_version', '')}` | "
            f"**NumPy:** `{meta.get('numpy_version', '')}` | "
            f"**SciPy:** `{meta.get('scipy_version', '')}`"
        ),
        (
            f"**Total Runs:** `{meta.get('total_runs', len(all_records))}` | "
            f"**Total Time:** `{_fmt_float(meta.get('total_runtime_s'), '.2f')}s` | "
            f"**Overall Median |R_off|:** `{_fmt_float(median_r_mae)}` | "
            f"**Median Pearson r:** `{_fmt_float(median_pearson)}` | "
            f"**Max-Iter Stalls:** `{total_stalls}`"
        ),
        "",
        "### 7-Suite Overview",
        "",
    ]

    overview_headers = [
        "Suite",
        "Runs",
        "Time (s)",
        "Median |R_off|",
        "Mean |R_off|",
        "Max |R_off|",
        "Median r",
        "Stalls",
    ]
    overview_rows: list[list[str]] = []
    for key, suite in suites.items():
        recs = suite.get("records", [])
        r_maes = [float(r["residual_crosstalk_mae"]) for r in recs]
        r_maxs = [float(r["residual_crosstalk_max"]) for r in recs]
        pearsons = [float(r["mean_pearson_r_after"]) for r in recs]
        stalls = sum(1 for r in recs if r.get("hit_max_iters"))
        overview_rows.append(
            [
                f"`{key}`",
                str(suite.get("n_runs", len(recs))),
                _fmt_float(suite.get("duration_s"), ".2f"),
                _fmt_float(statistics.median(r_maes) if r_maes else None),
                _fmt_float(statistics.fmean(r_maes) if r_maes else None),
                _fmt_float(max(r_maxs) if r_maxs else None),
                _fmt_float(statistics.median(pearsons) if pearsons else None),
                str(stalls),
            ]
        )
    lines.append(_md_table(overview_headers, overview_rows))

    for key, suite in suites.items():
        formatter = _SUITE_FORMATTERS.get(key)
        if formatter is not None:
            lines.append("")
            lines.append(formatter(suite.get("records", [])))

    out = "\n".join(lines).rstrip() + "\n"
    if len(out) > MAX_OUTPUT_CHARS:
        suffix = "\n\n_(Summary truncated to fit PR comment size limit.)_\n"
        out = out[: MAX_OUTPUT_CHARS - len(suffix)] + suffix
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Render compact Markdown summary from picasso benchmark JSON."
    )
    parser.add_argument("input_json", type=Path, help="Path to benchmark_results.json")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to write Markdown output (prints to stdout if omitted).",
    )
    parser.add_argument(
        "--title",
        type=str,
        default="Picasso Synthetic Benchmarks",
        help="Top-level Markdown heading.",
    )
    args = parser.parse_args(argv)

    payload = json.loads(args.input_json.read_text(encoding="utf-8"))
    summary_md = build_markdown_summary(payload, title=args.title)

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(summary_md, encoding="utf-8")
    else:
        sys.stdout.write(summary_md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
