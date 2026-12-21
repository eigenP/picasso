# Executed inside Pyodide by run_pyodide_tests.mjs, which injects WHEEL and TIFF_URL.
import ast
import sys
from pathlib import Path

import micropip

sys.dont_write_bytecode = True  # /repo is the host checkout mounted via NODEFS

# 1. Core install: verify picasso.unmixing works WITHOUT fast_histogram or scikit-image.
await micropip.install([WHEEL])
assert "fast_histogram" not in sys.modules
assert "skimage" not in sys.modules

import numpy as np
from picasso.unmixing import apply_unmixing_matrix, compute_unmixing_matrix

rng = np.random.default_rng(0)
s0 = rng.exponential(1.0, size=(64, 64))
s1 = rng.exponential(1.0, size=(64, 64))
M_true = np.array([[1.0, 0.3], [0.4, 1.0]])
mixed_core = np.einsum("ij,jkl->ikl", M_true, np.stack([s0, s1]))
U_core = compute_unmixing_matrix(mixed_core, max_iters=50, quantile=0.0, verbose=True)
unmixed_core = apply_unmixing_matrix(mixed_core, U_core)
assert len(unmixed_core) == 2
assert "fast_histogram" not in sys.modules
assert "skimage" not in sys.modules
assert "tqdm" not in sys.modules
print("core WASM import and unmixing OK (no fast_histogram, no skimage, no tqdm):", U_core.tolist())

# 2. Notebook runtime dependencies available in Pyodide.
await micropip.install(["scikit-image", "tifffile", "matplotlib", "pytest"])

# 3. Extract and execute the example notebook's download_file_async helper via pyfetch.
nb_path = Path("/repo/examples/cells3d_synthetic_unmixing.py")
nb_src = nb_path.read_text(encoding="utf-8")
tree = ast.parse(nb_src)

dl_cell = None
for node in tree.body:
    if isinstance(node, ast.FunctionDef) and any(
        isinstance(f, ast.AsyncFunctionDef) and f.name == "download_file_async"
        for f in node.body
    ):
        dl_cell = node
        break
assert dl_cell is not None, "Could not find download_file_async cell in example notebook"

ns = {}
exec(compile(ast.Module(dl_cell.body[:-1], type_ignores=[]), str(nb_path), "exec"), ns)
download_file_async = ns["download_file_async"]

dest = await download_file_async(TIFF_URL, "/tmp/dl/cells3d.tif")
assert Path(dest).exists() and Path(dest).stat().st_size > 0

# Run the notebook's image loading -> mixing -> downscale -> unmixing -> clipping -> plotting steps.
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from skimage.io import imread
from skimage.transform import downscale_local_mean
from skimage.util import img_as_float

cells = imread(dest)
# Uncompressed single-strip multi-page TIFF loads as (N, Y, X) or (Z, C, Y, X)
cells = cells.reshape((-1, 2, cells.shape[-2], cells.shape[-1]))
initial = img_as_float(cells[cells.shape[0] // 2])
mixing_matrix = np.array([[1.0, 0.6], [0.7, 1.0]])
mixed = np.einsum("ij,jkl->ikl", mixing_matrix, initial)
mixed_downscaled = downscale_local_mean(mixed, (1, 2, 2))
mat_iters = compute_unmixing_matrix(mixed_downscaled, verbose=False, return_iters=True)
unmixing_matrix = mat_iters[-1]
unmixed = [np.clip(ch, 0, 1) for ch in apply_unmixing_matrix(mixed, unmixing_matrix)]
assert len(unmixed) == 2 and unmixed[0].shape == initial[0].shape

fig, axes = plt.subplots(nrows=1, ncols=2)
axes[0].imshow(unmixed[0])
axes[1].imshow(unmixed[1])
plt.close(fig)
print("example notebook pipeline in Pyodide OK")

# 4. Run the test suite inside Pyodide.
# Ignore tests that unconditionally fetch cells3d via blocking pooch/urllib sockets.
import pytest

rc = pytest.main([
    "/repo/tests",
    "-q",
    "-p",
    "no:cacheprovider",
    "-rfE",
    "--ignore=/repo/tests/test_physics_constraints.py",
    "--ignore=/repo/tests/test_marginal_entropy.py",
    "--ignore=/repo/tests/wasm",
])
int(rc)
