"""Tests for WASM / Pyodide compatibility and the example marimo notebook."""

import ast
import importlib.util
import re
import types
from pathlib import Path

import numpy as np
import pytest

import picasso.unmixing as unmixing
from picasso.unmixing import (
    _histogram1d_numpy,
    _histogram2d_numpy,
    _img_as_float_numpy,
    compute_unmixing_matrix,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLE_NB = REPO_ROOT / "examples" / "cells3d_synthetic_unmixing.py"


def _has_fast_histogram() -> bool:
    return importlib.util.find_spec("fast_histogram") is not None


def _has_skimage() -> bool:
    return importlib.util.find_spec("skimage") is not None


@pytest.mark.skipif(not _has_fast_histogram(), reason="fast_histogram not installed")
def test_histogram1d_numpy_matches_fast_histogram():
    from fast_histogram import histogram1d as fast_h1d

    rng = np.random.default_rng(42)
    x = rng.normal(0.0, 1.0, size=10_000)
    w = rng.uniform(0.1, 3.0, size=10_000)

    # Unweighted and weighted
    np.testing.assert_allclose(
        _histogram1d_numpy(x, 64, (-3.0, 3.0)),
        fast_h1d(x, 64, (-3.0, 3.0)),
    )
    np.testing.assert_allclose(
        _histogram1d_numpy(x, 64, (-3.0, 3.0), weights=w),
        fast_h1d(x, 64, (-3.0, 3.0), weights=w),
    )

    # Boundary values (min included, max excluded) and out-of-range / NaN
    edge = np.array([0.0, 0.25, 0.5, 0.999999, 1.0, -0.1, 1.5, np.nan])
    np.testing.assert_allclose(
        _histogram1d_numpy(edge, 4, (0.0, 1.0)),
        fast_h1d(edge, 4, (0.0, 1.0)),
    )

    # Empty input
    empty = np.array([], dtype=np.float64)
    np.testing.assert_allclose(
        _histogram1d_numpy(empty, 10, (0.0, 1.0)),
        fast_h1d(empty, 10, (0.0, 1.0)),
    )


@pytest.mark.skipif(not _has_fast_histogram(), reason="fast_histogram not installed")
def test_histogram2d_numpy_matches_fast_histogram():
    from fast_histogram import histogram2d as fast_h2d

    rng = np.random.default_rng(123)
    x = rng.uniform(-1.0, 2.0, size=10_000)
    y = rng.uniform(-0.5, 1.5, size=10_000)
    w = rng.uniform(0.2, 2.5, size=10_000)

    # Square and rectangular bins, unweighted and weighted
    for bins in (32, (24, 16)):
        np.testing.assert_allclose(
            _histogram2d_numpy(x, y, bins, ((0.0, 1.0), (0.0, 1.0))),
            fast_h2d(x, y, bins, ((0.0, 1.0), (0.0, 1.0))),
        )
        np.testing.assert_allclose(
            _histogram2d_numpy(x, y, bins, ((0.0, 1.0), (0.0, 1.0)), weights=w),
            fast_h2d(x, y, bins, ((0.0, 1.0), (0.0, 1.0)), weights=w),
        )

    # Boundary and NaN cases
    ex = np.array([0.0, 0.5, 1.0, -0.1, np.nan, 0.2])
    ey = np.array([0.0, 0.5, 0.5, 0.5, 0.5, 1.0])
    np.testing.assert_allclose(
        _histogram2d_numpy(ex, ey, 4, ((0.0, 1.0), (0.0, 1.0))),
        fast_h2d(ex, ey, 4, ((0.0, 1.0), (0.0, 1.0))),
    )

    # Empty input
    empty = np.array([], dtype=np.float64)
    np.testing.assert_allclose(
        _histogram2d_numpy(empty, empty, (5, 7), ((0.0, 1.0), (0.0, 1.0))),
        fast_h2d(empty, empty, (5, 7), ((0.0, 1.0), (0.0, 1.0))),
    )


def test_histogram_fallbacks_flat_and_degenerate():
    assert np.all(_histogram1d_numpy(np.ones(10), 8, (1.0, 1.0)) == 0.0)
    assert _histogram1d_numpy(np.ones(10), 0, (0.0, 1.0)).shape == (0,)
    assert np.all(_histogram2d_numpy(np.ones(10), np.ones(10), (4, 6), ((1.0, 1.0), (0.0, 1.0))) == 0.0)
    assert _histogram2d_numpy(np.ones(10), np.ones(10), (4, 6), ((1.0, 1.0), (0.0, 1.0))).shape == (4, 6)


@pytest.mark.skipif(not _has_skimage(), reason="scikit-image not installed")
@pytest.mark.parametrize(
    "dtype",
    [
        np.bool_,
        np.uint8,
        np.uint16,
        np.uint32,
        np.int8,
        np.int16,
        np.int32,
        np.float16,
        np.float32,
        np.float64,
    ],
)
def test_img_as_float_numpy_matches_skimage(dtype):
    from skimage.util import img_as_float as sk_img_as_float

    if dtype == np.bool_:
        arr = np.array([False, True, False, True], dtype=dtype)
    elif np.issubdtype(dtype, np.unsignedinteger):
        info = np.iinfo(dtype)
        arr = np.array([0, 1, info.max // 2, info.max], dtype=dtype)
    elif np.issubdtype(dtype, np.signedinteger):
        info = np.iinfo(dtype)
        arr = np.array([info.min, -1, 0, 1, info.max], dtype=dtype)
    else:
        arr = np.array([-1.5, 0.0, 0.25, 1.0, 2.5], dtype=dtype)

    got = _img_as_float_numpy(arr)
    exp = sk_img_as_float(arr)
    assert got.dtype == exp.dtype
    np.testing.assert_allclose(got, exp, rtol=1e-6, atol=1e-6)


def test_compute_unmixing_matrix_matches_with_numpy_fallbacks(monkeypatch):
    rng = np.random.default_rng(7)
    s0 = rng.exponential(1.0, size=(64, 64))
    s1 = rng.exponential(1.0, size=(64, 64))
    M = np.array([[1.0, 0.35], [0.45, 1.0]])
    mixed = np.einsum("ij,jkl->ikl", M, np.stack([s0, s1]))

    u_default = compute_unmixing_matrix(mixed, max_iters=60, quantile=0.0)

    monkeypatch.setattr(unmixing, "histogram1d", _histogram1d_numpy)
    monkeypatch.setattr(unmixing, "histogram2d", _histogram2d_numpy)
    monkeypatch.setattr(unmixing, "img_as_float", _img_as_float_numpy)
    u_fallback = compute_unmixing_matrix(mixed, max_iters=60, quantile=0.0)

    np.testing.assert_allclose(u_fallback, u_default, atol=1e-3)


def _local_checkout_fn(path: Path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "local_checkout":
            namespace = {}
            exec(compile(ast.Module([node], type_ignores=[]), str(path), "exec"), namespace)
            return namespace["local_checkout"]
    raise AssertionError(f"{path.name}: setup cell has no local_checkout guard")


def test_example_notebook_setup_cell_and_local_checkout(monkeypatch):
    assert EXAMPLE_NB.exists()
    src = EXAMPLE_NB.read_text(encoding="utf-8")
    local_checkout = _local_checkout_fn(EXAMPLE_NB)
    monkeypatch.delenv("PICASSO_NO_INSTALL", raising=False)

    def spec_at(origin):
        return lambda name: types.SimpleNamespace(origin=origin)

    monkeypatch.setattr(
        importlib.util, "find_spec", spec_at("/home/me/picasso/src/picasso/__init__.py")
    )
    assert local_checkout() is True
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        spec_at("/env/lib/python3.12/site-packages/picasso/__init__.py"),
    )
    assert local_checkout() is False
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    assert local_checkout() is False
    monkeypatch.setenv("PICASSO_NO_INSTALL", "1")
    assert local_checkout() is True

    assert "elif local_checkout():" in src
    assert src.index("micropip.install") < src.index("elif local_checkout():")


def test_example_notebook_wasm_header_and_guards():
    src = EXAMPLE_NB.read_text(encoding="utf-8")
    tree = ast.parse(src)

    # PEP 723 header checks
    assert "sys_platform != 'emscripten'" in src
    assert "picasso @ git+https://github.com/eigenP/picasso.git@master ; sys_platform != 'emscripten'" in src
    assert "[tool.uv.sources]" not in src

    # Avoid missing custom CSS and non-CORS GitLab raw URL
    assert "/usr/local/_marimo/custom.css" not in src
    assert "gitlab.com/api/v4/projects/scikit-image%2Fdata/repository/files/cells3d.tif/raw?ref=master" in src
    assert "gitlab.com/scikit-image/data/-/raw/" not in src

    # Ensure no bare `import picasso` / `from picasso...` AST statements
    # (prevents marimo WASM from installing unrelated PyPI `Picasso==0.0.4`).
    bare_imports = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "picasso" or alias.name.startswith("picasso."):
                    bare_imports.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod == "picasso" or mod.startswith("picasso."):
                bare_imports.append(mod)
    assert not bare_imports, f"Bare picasso imports found: {bare_imports}"

    # Verify dependency lines in PEP 723 block don't pin old incompatible versions
    header_match = re.search(r"# /// script\n(.*?)# ///", src, re.DOTALL)
    assert header_match is not None
    header = header_match.group(1)
    assert "numpy==" not in header
    assert "matplotlib==" not in header
    assert "scikit-image==" not in header
