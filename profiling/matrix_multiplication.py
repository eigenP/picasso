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
        # Matrix Multiplication Profiling

        Benchmarks `np.tensordot` vs `np.einsum` for applying a `(C, C)` matrix to a `(C, H, W)` image stack.
        """
    )
    return (mo,)


@app.cell
def _():
    import matplotlib.pyplot as plt
    import numpy as np
    import perfplot

    return np, perfplot, plt


@app.cell
def _(np):
    def tensordot(a, b):
        return np.tensordot(a, b, axes=1)

    def einsum(a, b):
        return np.einsum("ij,jkl->ikl", a, b)

    def einsum_opt(a, b):
        return np.einsum("ij,jkl->ikl", a, b, optimize=True)

    rng = np.random.default_rng(0)
    _a1 = rng.uniform(low=0, high=1, size=(10, 10))
    _a2 = rng.uniform(low=0, high=1, size=(10, 20, 30))
    _result = tensordot(_a1, _a2)
    for _f in [einsum, einsum_opt]:
        assert np.allclose(_f(_a1, _a2), _result)

    return einsum, einsum_opt, rng, tensordot


@app.cell
def _(einsum, einsum_opt, np, perfplot, rng, tensordot):
    out = perfplot.bench(
        setup=lambda n: (
            rng.uniform(low=0, high=1, size=(10, 10)),
            rng.uniform(low=0, high=1, size=(10, n, n)),
        ),
        kernels=[tensordot, einsum, einsum_opt],
        n_range=[2**k for k in range(3, 13)],
        xlabel="side of square matrix",
    )
    return (out,)


@app.cell
def _(out, plt):
    fig, _ax = plt.subplots()
    out.plot(logy=True)
    fig.tight_layout()
    fig
    return


if __name__ == "__main__":
    app.run()
