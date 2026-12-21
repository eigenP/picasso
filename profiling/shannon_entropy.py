# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "marimo",
#     "matplotlib",
#     "numpy",
#     "perfplot",
# ]
# ///

import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _():
    import marimo as mo

    mo.md(
        """
        # Shannon Entropy Profiling

        Benchmarks NumPy implementations of Shannon entropy across square matrix sizes.
        """
    )
    return (mo,)


@app.cell
def _():
    import matplotlib.pyplot as plt
    import numpy as np
    import numpy.typing as npt
    import perfplot

    return npt, np, perfplot, plt


@app.cell
def _(np, npt):
    def shannon_entropy(a: npt.NDArray) -> npt.NDArray:
        a /= a.sum()
        a = a[np.nonzero(a)]
        return -(a * np.log2(a)).sum()

    def shannon_entropy_ravel(a: npt.NDArray) -> npt.NDArray:
        a = a.ravel()
        a /= a.sum()
        a = a[np.nonzero(a)]
        return -(a * np.log2(a)).sum()

    def shannon_entropy_cache_log(a: npt.NDArray) -> npt.NDArray:
        a = a.ravel()
        a /= a.sum()
        a = a[np.nonzero(a)]
        a *= np.log2(a)
        return -a.sum()

    def shannon_entropy_cache_log_nonzero(a: npt.NDArray) -> npt.NDArray:
        a = a.ravel()
        a /= a.sum()
        a = a[np.nonzero(a != 0)]
        a *= np.log2(a)
        return -a.sum()

    return (
        shannon_entropy,
        shannon_entropy_cache_log,
        shannon_entropy_cache_log_nonzero,
        shannon_entropy_ravel,
    )


@app.cell
def _(
    np,
    perfplot,
    shannon_entropy,
    shannon_entropy_cache_log,
    shannon_entropy_cache_log_nonzero,
    shannon_entropy_ravel,
):
    rng = np.random.default_rng(0)

    out = perfplot.bench(
        setup=lambda n: rng.uniform(low=0, high=1, size=(n, n)),
        kernels=[
            shannon_entropy,
            shannon_entropy_ravel,
            shannon_entropy_cache_log,
            shannon_entropy_cache_log_nonzero,
        ],
        n_range=[2**k for k in range(3, 12)],
        xlabel="side of square matrix",
    )
    return (out,)


@app.cell
def _(out, plt):
    fig, _ax = plt.subplots()
    out.plot()
    fig.tight_layout()
    fig
    return


if __name__ == "__main__":
    app.run()
