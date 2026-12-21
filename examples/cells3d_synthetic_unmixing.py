# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "marimo",
#     "matplotlib",
#     "numpy",
#     "tifffile",
#     "picasso @ git+https://github.com/eigenP/picasso.git@master ; sys_platform != 'emscripten'",
# ]
# ///

import marimo

__generated_with = "0.26.1"
app = marimo.App(auto_download=["html"])


@app.cell(hide_code=True)
def _():
    import marimo as mo

    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    # PICASSO Spectral Unmixing Demo

    This interactive notebook runs natively and in the browser (marimo WASM) and walks through:

    1. **Blind linear unmixing** on a real two-channel fluorescence z-stack (`cells3d`), exploring bleed-through strength, objective (`marginal_entropy` vs `mutual_information`), spatial downscaling, and pixel-selection quantiles.
    2. **Physics-constrained unmixing** using dye emission spectra (`standardize_spectra` and `compute_theoretical_mixing_matrix`) to prevent over-unmixing when two biological structures genuinely co-localize.

    Boilerplate, UI controls, and plotting helpers are collapsed so the core `picasso` code stays front and center.
    """)


@app.cell(hide_code=True)
async def _():
    import importlib
    import sys

    def in_wasm():
        return sys.platform in ("emscripten", "wasi")

    OWNER, REPO, REF = "eigenP", "picasso", "master"
    if in_wasm():
        # micropip installs wheels only, from CORS-enabled hosts: CI publishes
        # the latest master build to the wasm-wheel branch (build-wasm-wheel.yml)
        GIT_URL = f"https://raw.githubusercontent.com/{OWNER}/{REPO}/wasm-wheel/picasso-0-py3-none-any.whl"
    else:
        GIT_URL = f"git+https://github.com/{OWNER}/{REPO}.git@{REF}"

    def install_local(url):
        import subprocess, sys, shutil

        if shutil.which("uv"):
            try:
                subprocess.check_call([
                    "uv", "pip", "install",
                    "--python", sys.executable,
                    url,
                ])
                return
            except subprocess.CalledProcessError:
                pass  # fall back to pip

        subprocess.check_call([sys.executable, "-m", "pip", "install", url])

    def local_checkout():
        # A source checkout or editable install (code outside site-packages) is a
        # developer's working copy: never replace it with GitHub master. Setting
        # PICASSO_NO_INSTALL also skips the install.
        import importlib.util, os
        if os.environ.get("PICASSO_NO_INSTALL"):
            return True
        spec = importlib.util.find_spec("picasso")
        origin = (spec.origin or "") if spec is not None else ""
        return bool(origin) and not any(d in origin for d in ("site-packages", "dist-packages"))

    def install_github():
        if in_wasm():
            import micropip
            # also install runtime packages marimo may not detect
            return micropip.install([GIT_URL, "tifffile"])
        elif local_checkout():
            print("Using the local picasso checkout; not installing from GitHub.")
        else:
            install_local(GIT_URL)

    res = install_github()
    if res is not None:
        await res

    # Import via importlib so marimo WASM's static AST scanner does not try to
    # install the unrelated `Picasso` package from PyPI before setup finishes.
    _picasso = importlib.import_module("picasso")
    _unmixing = importlib.import_module("picasso.unmixing")
    _spectra = importlib.import_module("picasso.spectra")
    _mixing = importlib.import_module("picasso.mixing")

    apply_unmixing_matrix = _unmixing.apply_unmixing_matrix
    compute_unmixing_matrix = _unmixing.compute_unmixing_matrix
    img_as_float = _unmixing.img_as_float
    standardize_spectra = _spectra.standardize_spectra
    compute_theoretical_mixing_matrix = _mixing.compute_theoretical_mixing_matrix
    print("picasso imported from:", _picasso.__file__)
    return (
        apply_unmixing_matrix,
        compute_theoretical_mixing_matrix,
        compute_unmixing_matrix,
        img_as_float,
        standardize_spectra,
    )


@app.cell(hide_code=True)
def _():
    import time

    import numpy as np
    import numpy.typing as npt
    from matplotlib import pyplot as plt

    def plot_two_images(
        im0: npt.NDArray,
        im1: npt.NDArray,
        *,
        title: str,
        labels: tuple[str, str] = ("Channel 0 (Membrane)", "Channel 1 (Nuclei)"),
        vmax: tuple[float, float] | None = None,
    ):
        fig, axes = plt.subplots(nrows=1, ncols=2, figsize=(7.6, 3.6))
        for idx, (ax, im, label) in enumerate(zip(axes, (im0, im1), labels)):
            v_hi = vmax[idx] if vmax is not None else None
            ax.imshow(im, vmin=0.0, vmax=v_hi, cmap="viridis")
            ax.set_title(label, fontsize=10)
            ax.axis("off")
        fig.suptitle(title, fontsize=11)
        fig.tight_layout()
        return fig

    def plot_convergence(
        mat_iters: npt.NDArray,
        true_a01: float,
        true_a10: float,
    ):
        iters = np.arange(mat_iters.shape[0])
        fig, ax = plt.subplots(figsize=(7.6, 3.2))
        ax.plot(iters, mat_iters[:, 0, 0], label="U[0, 0]", color="#4c78a8", alpha=0.6)
        ax.plot(iters, mat_iters[:, 1, 1], label="U[1, 1]", color="#b279a2", alpha=0.6)
        ax.plot(iters, mat_iters[:, 0, 1], label="U[0, 1] (est)", color="#f58518", linewidth=2)
        ax.plot(iters, mat_iters[:, 1, 0], label="U[1, 0] (est)", color="#54a24b", linewidth=2)
        ax.axhline(
            -true_a01, color="#f58518", linestyle="--", linewidth=1.2,
            label=f"-a01 = {-true_a01:.2f}",
        )
        ax.axhline(
            -true_a10, color="#54a24b", linestyle="--", linewidth=1.2,
            label=f"-a10 = {-true_a10:.2f}",
        )
        ax.set_xlabel("Iteration")
        ax.set_ylabel("Matrix entry")
        ax.set_title("Convergence of unmixing matrix entries")
        ax.grid(True, alpha=0.25)
        ax.legend(ncol=3, fontsize=8.5, loc="best")
        fig.tight_layout()
        return fig

    def plot_spectra(
        wavelengths: npt.NDArray,
        std_spectra: list[npt.NDArray],
        collection_bands: list[tuple[float, float]],
        dye2_peak: float,
    ):
        fig, ax = plt.subplots(figsize=(7.6, 3.0))
        colors = ("#4c78a8", "#e45756")
        names = ("Dye 1 (peak 515 nm)", f"Dye 2 (peak {dye2_peak:.0f} nm)")
        for idx, (lo, hi) in enumerate(collection_bands):
            ax.axvspan(lo, hi, color=colors[idx], alpha=0.14, label=f"Band {idx}: {lo:.0f}-{hi:.0f} nm")
        for spec, color, name in zip(std_spectra, colors, names):
            ax.plot(wavelengths, spec, color=color, linewidth=2, label=name)
        ax.set_xlabel("Wavelength (nm)")
        ax.set_ylabel("Normalized emission")
        ax.set_ylim(0.0, 1.12)
        ax.set_title("Standardized emission spectra and detector collection bands")
        ax.grid(True, alpha=0.25)
        ax.legend(ncol=2, fontsize=8.5, loc="upper right")
        fig.tight_layout()
        return fig

    def plot_coloc_comparison(
        true_ch1: npt.NDArray,
        mixed_ch1: npt.NDArray,
        blind_ch1: npt.NDArray,
        constrained_ch1: npt.NDArray,
        vmax: float,
    ):
        panels = [
            ("True Ch1", true_ch1),
            ("Mixed Ch1", mixed_ch1),
            ("Blind unmixed", blind_ch1),
            ("Physics-constrained", constrained_ch1),
        ]
        fig, axes = plt.subplots(nrows=1, ncols=4, figsize=(11.2, 3.0))
        for ax, (title, im) in zip(axes, panels):
            ax.imshow(im, vmin=0.0, vmax=vmax, cmap="viridis")
            ax.set_title(title, fontsize=10)
            ax.axis("off")
        fig.suptitle("Channel 1 comparison with biological co-localization", fontsize=11)
        fig.tight_layout()
        return fig

    return (
        np,
        plot_coloc_comparison,
        plot_convergence,
        plot_spectra,
        plot_two_images,
        time,
    )


@app.cell(hide_code=True)
def _():
    import asyncio as _asyncio
    import os as _os
    from pathlib import Path as _Path
    import shutil as _shutil
    import sys as _sys
    import urllib.request as _urllib_request
    import warnings as _warnings

    _IN_WASM = _sys.platform in ("emscripten", "wasi")

    def _ensure_directory(filepath):
        path = _Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)

    def _download_file_sync(url: str, dest: _Path, chunk: int = 8192) -> _Path:
        dest = _Path(dest)
        if dest.exists():
            return dest

        _ensure_directory(dest)
        part = dest.with_name(dest.name + ".part")
        try:
            try:
                with _urllib_request.urlopen(url) as response:
                    with open(part, "wb") as f:
                        _shutil.copyfileobj(response, f, length=chunk)
            except Exception as e:
                try:
                    import requests
                except ImportError:
                    _warnings.warn(
                        f"Download with urllib failed: {e}. 'requests' library not found."
                    )
                    raise e
                print(f"urllib failed ({e}), falling back to requests...")
                resp = requests.get(url, stream=True, timeout=30)
                resp.raise_for_status()
                with open(part, "wb") as f:
                    for c in resp.iter_content(chunk_size=chunk):
                        if c:
                            f.write(c)
            _os.replace(part, dest)
        finally:
            if part.exists():
                part.unlink()

        return dest

    async def download_file_async(url: str, dest: _Path, chunk: int = 8192) -> _Path:
        """Download url to dest if it doesn't exist yet; works natively and in Pyodide."""
        dest = _Path(dest)
        if not _IN_WASM:
            return await _asyncio.to_thread(_download_file_sync, url, dest, chunk)
        if dest.exists():
            return dest

        from pyodide.http import pyfetch

        try:
            response = await pyfetch(url)
        except Exception as e:
            raise OSError(
                f"Fetching {url} failed in the browser ({e}). The server must allow "
                "cross-origin requests (send an Access-Control-Allow-Origin header)."
            ) from e
        if not response.ok:
            raise OSError(f"Fetching {url} failed with HTTP {response.status}.")

        _ensure_directory(dest)
        dest.write_bytes(await response.bytes())
        return dest

    return (download_file_async,)


@app.cell(hide_code=True)
async def _(download_file_async):
    # GitLab's API endpoint sends CORS headers (its /-/raw/ URL does not), so this
    # also works in the browser; same file as skimage.data.cells3d()
    _url = "https://gitlab.com/api/v4/projects/scikit-image%2Fdata/repository/files/cells3d.tif/raw?ref=master"
    cells_path = await download_file_async(_url, "./cells3d.tif")
    return (cells_path,)


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## 1. Blind Spectral Unmixing on `cells3d`

    We load a 2-channel fluorescence volume (shape `(Z, C, Y, X)`: membrane and nuclei), apply a synthetic linear mixing matrix, and recover the unmixing matrix using `compute_unmixing_matrix` without knowing the mixing coefficients or dye spectra.
    """)


@app.cell
def _(cells_path):
    from tifffile import imread

    cells = imread(cells_path)
    return (cells,)


@app.cell(hide_code=True)
def _(cells, mo):
    z_slice = mo.ui.slider(
        start=0,
        stop=cells.shape[0] - 1,
        value=cells.shape[0] // 2,
        label="Z-slice",
        show_value=True,
    )
    z_slice
    return (z_slice,)


@app.cell
def _(cells, img_as_float, z_slice):
    initial = img_as_float(cells[z_slice.value, ...])
    return (initial,)


@app.cell(hide_code=True)
def _(initial, np, plot_two_images, z_slice):
    vmax_ch = (
        float(np.percentile(initial[0], 99.9)),
        float(np.percentile(initial[1], 99.9)),
    )
    plot_two_images(
        initial[0],
        initial[1],
        title=f"Initial unmixed channels (z={z_slice.value}, shape={initial.shape})",
        vmax=vmax_ch,
    )
    return (vmax_ch,)


@app.cell(hide_code=True)
def _(mo):
    a01 = mo.ui.slider(
        start=0.0, stop=1.0, step=0.05, value=0.6,
        label="a01 (Ch1 → Ch0)", show_value=True,
    )
    a10 = mo.ui.slider(
        start=0.0, stop=1.0, step=0.05, value=0.7,
        label="a10 (Ch0 → Ch1)", show_value=True,
    )
    method = mo.ui.dropdown(
        options=["marginal_entropy", "mutual_information"],
        value="marginal_entropy",
        label="Objective",
    )
    downscale = mo.ui.dropdown(
        options={"None (1×)": 1, "2×": 2, "4×": 4},
        value="2×",
        label="Downscale",
    )
    quantile = mo.ui.slider(
        start=0.0, stop=0.95, step=0.05, value=0.95,
        label="Quantile", show_value=True,
    )

    mo.vstack([
        mo.hstack([a01, a10], justify="start", gap=2),
        mo.hstack([method, downscale, quantile], justify="start", gap=2),
    ])
    return a01, a10, downscale, method, quantile


@app.cell
def _(a01, a10, initial, np):
    mixing_matrix = np.array([[1.0, a01.value], [a10.value, 1.0]])
    mixed = np.einsum("ij,jkl->ikl", mixing_matrix, initial)
    return mixed, mixing_matrix


@app.cell
def _(compute_unmixing_matrix, downscale, method, mixed, quantile, time):
    _ds = None if downscale.value == 1 else (downscale.value, downscale.value)
    _t0 = time.perf_counter()
    mat_iters = compute_unmixing_matrix(
        mixed,
        downscale=_ds,
        method=method.value,
        quantile=quantile.value,
        return_iters=True,
    )
    elapsed_ms = (time.perf_counter() - _t0) * 1e3
    unmixing_matrix = mat_iters[-1]
    return elapsed_ms, mat_iters, unmixing_matrix


@app.cell
def _(apply_unmixing_matrix, mixed, np, unmixing_matrix):
    unmixed = [
        np.clip(ch, 0.0, 1.0)
        for ch in apply_unmixing_matrix(mixed, unmixing_matrix)
    ]
    return (unmixed,)


@app.cell(hide_code=True)
def _(
    a01,
    a10,
    elapsed_ms,
    mat_iters,
    mixed,
    mixing_matrix,
    mo,
    np,
    plot_convergence,
    plot_two_images,
    unmixed,
    unmixing_matrix,
    vmax_ch,
):
    _u_m = unmixing_matrix @ mixing_matrix
    _u_m_rn = _u_m / np.diag(_u_m)[:, None]

    _summary = mo.md(
        f"""
        | Metric | Value |
        | --- | --- |
        | Mixing matrix `M` | `[[1.000, {mixing_matrix[0, 1]:.3f}], [{mixing_matrix[1, 0]:.3f}, 1.000]]` |
        | Target unmixing off-diagonals | `U[0, 1] = {-a01.value:.3f}`, `U[1, 0] = {-a10.value:.3f}` |
        | Estimated unmixing `U` | `[[{unmixing_matrix[0, 0]:.3f}, {unmixing_matrix[0, 1]:.3f}], [{unmixing_matrix[1, 0]:.3f}, {unmixing_matrix[1, 1]:.3f}]]` |
        | Row-normalized `U @ M` residual | `[[1.000, {_u_m_rn[0, 1]:+.3f}], [{_u_m_rn[1, 0]:+.3f}, 1.000]]` |
        | Iterations / runtime | **{len(mat_iters)}** iters in **{elapsed_ms:.0f} ms** |
        """
    )

    _fig_mixed = plot_two_images(
        mixed[0], mixed[1], title="Artificially mixed", vmax=vmax_ch
    )
    _fig_unmixed = plot_two_images(
        unmixed[0], unmixed[1], title="Blind unmixed", vmax=vmax_ch
    )
    _fig_conv = plot_convergence(mat_iters, a01.value, a10.value)

    mo.vstack([_summary, _fig_mixed, _fig_unmixed, _fig_conv])


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## 2. Physics-Constrained Unmixing for Co-localized Signals

    Blind unmixing assumes channels are statistically independent: if two real structures genuinely co-localize in the sample, unconstrained optimization treats that biological overlap as bleed-through and **over-subtracts** it.

    Passing a theoretical upper bound (`theoretical_mixing_matrix=M_theo`) computed from standardized emission spectra and detector collection bands prevents over-unmixing while still removing optical bleed-through.
    """)


@app.cell(hide_code=True)
def _(mo):
    coloc = mo.ui.slider(
        start=0.0, stop=1.0, step=0.1, value=0.8,
        label="Biological co-localization (Ch0 in Ch1)", show_value=True,
    )
    dye2_peak = mo.ui.slider(
        start=535, stop=600, step=5, value=560,
        label="Dye 2 emission peak (nm)", show_value=True,
    )
    mo.hstack([coloc, dye2_peak], justify="start", gap=2)
    return coloc, dye2_peak


@app.cell
def _(compute_theoretical_mixing_matrix, dye2_peak, np, standardize_spectra):
    wl_grid = np.arange(450.0, 700.0, 1.0)
    spec_dye1 = np.exp(-0.5 * ((wl_grid - 515.0) / 22.0) ** 2)
    spec_dye2 = np.exp(-0.5 * ((wl_grid - dye2_peak.value) / 25.0) ** 2)
    collection_bands = [(495.0, 535.0), (550.0, 600.0)]

    wavelengths, std_spectra = standardize_spectra(
        [(wl_grid, spec_dye1), (wl_grid, spec_dye2)],
        start_wl=450.0,
        end_wl=700.0,
        step=1.0,
    )
    M_theo = compute_theoretical_mixing_matrix(
        wavelengths, std_spectra, collection_bands
    )
    return M_theo, collection_bands, std_spectra, wavelengths


@app.cell(hide_code=True)
def _(collection_bands, dye2_peak, plot_spectra, std_spectra, wavelengths):
    plot_spectra(wavelengths, std_spectra, collection_bands, dye2_peak.value)


@app.cell
def _(
    M_theo,
    apply_unmixing_matrix,
    coloc,
    compute_unmixing_matrix,
    initial,
    np,
):
    # Add genuine biological co-localization of Channel 0 inside Channel 1
    ch0_true = initial[0]
    ch1_true = (initial[1] + coloc.value * initial[0]) / (1.0 + coloc.value)
    coloc_mixed = np.einsum("ij,jkl->ikl", M_theo, np.stack([ch0_true, ch1_true]))

    U_blind = compute_unmixing_matrix(coloc_mixed, downscale=(2, 2))
    U_constrained = compute_unmixing_matrix(
        coloc_mixed, downscale=(2, 2), theoretical_mixing_matrix=M_theo
    )

    unmixed_blind = [
        np.clip(ch, 0.0, 1.0)
        for ch in apply_unmixing_matrix(coloc_mixed, U_blind)
    ]
    unmixed_constrained = [
        np.clip(ch, 0.0, 1.0)
        for ch in apply_unmixing_matrix(coloc_mixed, U_constrained)
    ]
    return (
        U_blind,
        U_constrained,
        ch1_true,
        coloc_mixed,
        unmixed_blind,
        unmixed_constrained,
    )


@app.cell(hide_code=True)
def _(
    M_theo,
    U_blind,
    U_constrained,
    ch1_true,
    coloc_mixed,
    mo,
    np,
    plot_coloc_comparison,
    unmixed_blind,
    unmixed_constrained,
):
    def _pearson(a, b):
        return float(np.corrcoef(a.ravel(), b.ravel())[0, 1])

    _vmax1 = float(np.percentile(ch1_true, 99.9))
    _fig_coloc = plot_coloc_comparison(
        ch1_true,
        coloc_mixed[1],
        unmixed_blind[1],
        unmixed_constrained[1],
        vmax=_vmax1,
    )

    _r_mixed = _pearson(ch1_true, coloc_mixed[1])
    _r_blind = _pearson(ch1_true, unmixed_blind[1])
    _r_const = _pearson(ch1_true, unmixed_constrained[1])

    _table = mo.md(
        f"""
        | Method | Effective bleed subtracted (`-U[1, 0]`) | Theoretical bound (`M_theo[1, 0]`) | Pearson `r` vs true Ch1 |
        | --- | --- | --- | --- |
        | Mixed (unprocessed) | `0.000` | `{M_theo[1, 0]:.3f}` | `{_r_mixed:.4f}` |
        | Blind (`compute_unmixing_matrix`) | `{-U_blind[1, 0]:.3f}` | `{M_theo[1, 0]:.3f}` | `{_r_blind:.4f}` |
        | Physics-constrained (`theoretical_mixing_matrix=M_theo`) | `{-U_constrained[1, 0]:.3f}` | `{M_theo[1, 0]:.3f}` | `{_r_const:.4f}` |
        """
    )

    mo.vstack([_fig_coloc, _table])


if __name__ == "__main__":
    app.run()
