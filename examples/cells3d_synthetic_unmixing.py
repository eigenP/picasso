# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "marimo",
#     "matplotlib",
#     "numpy",
#     "scikit-image",
#     "tifffile",
#     "picasso @ git+https://github.com/eigenP/picasso.git@master ; sys_platform != 'emscripten'",
# ]
# ///

import marimo

__generated_with = "0.20.2"
app = marimo.App(auto_download=["html"])


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell(hide_code=True)
async def _(mo):
    mo.md(
        """
        ## Setup
        Installing `picasso`...
        """
    )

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
            # also install transitive/runtime packages marimo may not detect
            return micropip.install([GIT_URL, "scikit-image", "tifffile"])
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
    apply_unmixing_matrix = _unmixing.apply_unmixing_matrix
    compute_unmixing_matrix = _unmixing.compute_unmixing_matrix
    print("picasso imported from:", _picasso.__file__)
    return apply_unmixing_matrix, compute_unmixing_matrix


@app.cell
def _():
    import numpy.typing as npt
    from matplotlib import pyplot as plt
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure
    from skimage.util import img_as_float

    def plot_two_images(im0: npt.NDArray, im1: npt.NDArray, *, title: str):
        fig, axes = plt.subplots(nrows=1, ncols=2)
        fig: Figure
        ax0: Axes = axes[0]
        ax0.imshow(im0)
        ax0.axis('off')

        ax1: Axes = axes[1]
        ax1.imshow(im1)
        ax1.axis('off')

        fig.suptitle(title)
        fig.tight_layout()
        return fig

    return Axes, Figure, img_as_float, plot_two_images, plt


@app.cell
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


@app.cell
async def _(download_file_async):
    # GitLab's API endpoint sends CORS headers (its /-/raw/ URL does not), so this
    # also works in the browser; same file as skimage.data.cells3d()
    url_to_fetch = "https://gitlab.com/api/v4/projects/scikit-image%2Fdata/repository/files/cells3d.tif/raw?ref=master"
    cells_path = await download_file_async(url_to_fetch, "./cells3d.tif")
    return (cells_path,)


@app.cell
def _(cells_path):
    from skimage.io import imread

    cells = imread(cells_path)
    return (cells,)


@app.cell
def _(cells, img_as_float):
    def get_data():
        data = cells
        z = data.shape[0] // 2
        return img_as_float(data[z, ...])

    initial = get_data()
    return (initial,)


@app.cell
def _(initial, plot_two_images):
    fig_initial = plot_two_images(initial[0], initial[1], title='Initial')
    fig_initial
    return


@app.cell
def _(mo):
    a01 = mo.ui.slider(start=0.0, stop=1.0, step=0.05, value=0.6, label="Mixing Coefficient a01")
    a10 = mo.ui.slider(start=0.0, stop=1.0, step=0.05, value=0.7, label="Mixing Coefficient a10")

    mo.vstack([a01, a10])
    return a01, a10


@app.cell
def _(a01, a10, initial, plot_two_images):
    import numpy as np

    # make up a mixing matrix
    mixing_matrix = np.array([[1.0, a01.value], [a10.value, 1.0]])
    mixed = np.einsum("ij,jkl->ikl", mixing_matrix, initial)

    fig_mixed = plot_two_images(mixed[0], mixed[1], title='Artificially mixed')
    return fig_mixed, mixed, np


@app.cell
def _(fig_mixed):
    fig_mixed
    return


@app.cell
def _(compute_unmixing_matrix, mixed):
    from skimage.transform import downscale_local_mean

    mixed_downscaled = downscale_local_mean(mixed, (1, 2, 2))
    mat_iters = compute_unmixing_matrix(
        mixed_downscaled, verbose=True, return_iters=True
    )
    unmixing_matrix = mat_iters[-1]
    print(unmixing_matrix)
    return mat_iters, unmixing_matrix


@app.cell
def _(apply_unmixing_matrix, mixed, np, plot_two_images, unmixing_matrix):
    unmixed = [np.clip(ch, 0, 1) for ch in apply_unmixing_matrix(mixed, unmixing_matrix)]

    fig_unmixed = plot_two_images(unmixed[0], unmixed[1], title='Unmixed')
    return (fig_unmixed,)


@app.cell
def _(fig_unmixed):
    fig_unmixed
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Oddly, this implementation does not completely get rid of overlap...
    """)
    return


@app.cell
def _(Axes, Figure, mat_iters, plt):
    fig, ax = plt.subplots()
    fig: Figure
    ax: Axes
    ax.plot(mat_iters[:, 0, 0], label='a00')
    ax.plot(mat_iters[:, 0, 1], label='a01')
    ax.plot(mat_iters[:, 1, 0], label='a10')
    ax.plot(mat_iters[:, 1, 1], label='a11')
    fig.legend()
    fig.suptitle("Convergence of coefs")
    fig.tight_layout()
    fig
    return


if __name__ == "__main__":
    app.run()
