import math
import sys
from typing import Union, Sequence

import numpy as np
import numpy.typing as npt
def _histogram1d_numpy(
    x: npt.NDArray,
    bins: int,
    range: tuple[float, float],
    weights: Union[npt.NDArray, None] = None,
) -> npt.NDArray:
    """Pure-NumPy fallback matching fast_histogram.histogram1d half-open [xmin, xmax) binning."""
    x_arr = np.asarray(x, dtype=np.float64).ravel()
    n_bins = int(bins)
    xmin, xmax = float(range[0]), float(range[1])
    if n_bins <= 0 or xmax <= xmin or x_arr.size == 0:
        return np.zeros(max(n_bins, 0), dtype=np.float64)

    valid = (x_arr >= xmin) & (x_arr < xmax)
    if not np.any(valid):
        return np.zeros(n_bins, dtype=np.float64)

    xv = x_arr[valid]
    scale = n_bins / (xmax - xmin)
    idx = ((xv - xmin) * scale).astype(np.intp)
    in_bounds = (idx >= 0) & (idx < n_bins)
    if not np.any(in_bounds):
        return np.zeros(n_bins, dtype=np.float64)

    idx_valid = idx[in_bounds]
    if weights is None:
        return np.bincount(idx_valid, minlength=n_bins).astype(np.float64)

    w_arr = np.asarray(weights, dtype=np.float64).ravel()
    wv = w_arr[valid][in_bounds]
    return np.bincount(idx_valid, weights=wv, minlength=n_bins).astype(np.float64)


def _histogram2d_numpy(
    x: npt.NDArray,
    y: npt.NDArray,
    bins: Union[int, Sequence[int]],
    range: Sequence[tuple[float, float]],
    weights: Union[npt.NDArray, None] = None,
) -> npt.NDArray:
    """Pure-NumPy fallback matching fast_histogram.histogram2d half-open binning."""
    x_arr = np.asarray(x, dtype=np.float64).ravel()
    y_arr = np.asarray(y, dtype=np.float64).ravel()
    if isinstance(bins, (int, np.integer)):
        nx = ny = int(bins)
    else:
        nx, ny = int(bins[0]), int(bins[1])
    (xmin, xmax), (ymin, ymax) = (
        (float(range[0][0]), float(range[0][1])),
        (float(range[1][0]), float(range[1][1])),
    )
    if nx <= 0 or ny <= 0 or xmax <= xmin or ymax <= ymin or x_arr.size == 0:
        return np.zeros((max(nx, 0), max(ny, 0)), dtype=np.float64)

    valid = (x_arr >= xmin) & (x_arr < xmax) & (y_arr >= ymin) & (y_arr < ymax)
    if not np.any(valid):
        return np.zeros((nx, ny), dtype=np.float64)

    xv = x_arr[valid]
    yv = y_arr[valid]
    ix = ((xv - xmin) * (nx / (xmax - xmin))).astype(np.intp)
    iy = ((yv - ymin) * (ny / (ymax - ymin))).astype(np.intp)
    in_bounds = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
    if not np.any(in_bounds):
        return np.zeros((nx, ny), dtype=np.float64)

    flat_idx = ix[in_bounds] * ny + iy[in_bounds]
    if weights is None:
        hist = np.bincount(flat_idx, minlength=nx * ny).astype(np.float64)
    else:
        w_arr = np.asarray(weights, dtype=np.float64).ravel()
        wv = w_arr[valid][in_bounds]
        hist = np.bincount(flat_idx, weights=wv, minlength=nx * ny).astype(np.float64)
    return hist.reshape((nx, ny))


def _img_as_float_numpy(
    image: npt.NDArray, force_copy: bool = False
) -> npt.NDArray:
    """Pure-NumPy fallback matching skimage.util.img_as_float dtype scaling."""
    arr = np.asarray(image)
    dtype = arr.dtype
    if dtype.kind == "f":
        return arr.copy() if force_copy else arr
    if dtype == np.bool_:
        return arr.astype(np.float64)
    if dtype.kind == "u":
        imax = float(np.iinfo(dtype).max)
        return arr.astype(np.float64) / imax
    if dtype.kind == "i":
        imax = float(np.iinfo(dtype).max)
        return np.maximum(arr.astype(np.float64) / imax, -1.0)
    raise ValueError(f"Unsupported image dtype: {dtype}")


try:
    from fast_histogram import histogram1d, histogram2d
except ImportError:
    histogram1d = _histogram1d_numpy
    histogram2d = _histogram2d_numpy

from scipy.optimize import minimize_scalar

try:
    from skimage.util import img_as_float
except ImportError:
    img_as_float = _img_as_float_numpy

# tqdm creates a multiprocessing.RLock on init, which marimo's Pyodide WASM
# process adapter rejects with UnsupportedWasmConcurrencyError.
if sys.platform in ("emscripten", "wasi"):
    def tqdm(iterable, *args, **kwargs):
        return iterable
else:
    from tqdm import tqdm


def select_representative_pixels(
    images: Sequence[npt.NDArray],
    quantile: float = 0.95,
    max_samples: Union[float, int] = 100_000,
    min_samples: int = 1_000,
    verbose: bool = False,
    saturated_mask: Union[npt.NDArray, None] = None,
) -> npt.NDArray:
    n_channels = len(images)
    n_pixels = images[0].size

    try:
        image = np.stack(images, axis=0)
    except MemoryError:
        raise MemoryError("Not enough memory to stack the input images. Please provide smaller images or fewer channels.")

    # Flatten the image
    image_flat = image.reshape(n_channels, -1)

    # 1. Saturation Check
    # Identify saturated pixels if the input is integer type
    if np.issubdtype(image.dtype, np.integer):
        max_val = np.iinfo(image.dtype).max
        # Pixel is saturated if ANY channel is saturated
        sat_mask = np.any(image_flat == max_val, axis=0)
    else:
        sat_mask = np.zeros(image_flat.shape[1], dtype=bool)

    if saturated_mask is not None:
        ext_mask = np.asarray(saturated_mask, dtype=bool).ravel()
        if ext_mask.size != image_flat.shape[1]:
            raise ValueError(
                f"saturated_mask size ({ext_mask.size}) must match image pixel count ({image_flat.shape[1]})."
            )
        sat_mask |= ext_mask

    # Filter out saturated pixels
    valid_indices = np.where(~sat_mask)[0]

    if len(valid_indices) == 0:
        if verbose:
            print("Warning: All pixels are saturated.", file=sys.stdout)
        # Fallback: return everything converted to float
        return img_as_float(image_flat)

    # 2. Convert valid pixels to float
    # We only convert the non-saturated pixels to save memory/time
    valid_pixels_raw = image_flat[:, valid_indices]
    valid_pixels = img_as_float(valid_pixels_raw)

    # 3. Background Check
    # Filter out very low intensity (background) pixels based on L2 norm
    intensities = np.linalg.norm(valid_pixels, axis=0)
    # Threshold 1e-6 is heuristic for "near zero"
    background_mask = intensities < 1e-6

    # Keep non-background pixels
    keep_mask = ~background_mask
    valid_pixels = valid_pixels[:, keep_mask]

    if valid_pixels.shape[1] == 0:
        if verbose:
            print(
                "Warning: All non-saturated pixels are background.",
                file=sys.stdout,
            )
        # Fallback: return the saturated-filtered pixels (even if background)
        # or just return empty? Returning empty breaks things downstream.
        # Let's return the non-saturated set.
        return img_as_float(valid_pixels_raw)

    # 4. Top Percentile Selection
    # Select pixels that are in the top percentile for *any* channel (Union Mask)
    # This ensures that when a channel is very bright, we also sample the corresponding
    # spatially-matched pixels in other channels, even if they are relatively dim,
    # which is exactly where the bleed-through lives.
    n_valid = valid_pixels.shape[1]
    selected_mask = np.zeros(n_valid, dtype=bool)

    for c in range(n_channels):
        channel_data = valid_pixels[c, :]
        # Calculate threshold for this channel
        threshold = np.percentile(channel_data, quantile * 100)
        selected_mask |= (channel_data >= threshold)

    high_signal_pixels = valid_pixels[:, selected_mask]
    n_high_signal = high_signal_pixels.shape[1]

    # 5. Subsampling
    # Determine target sample count
    if isinstance(max_samples, float):
        if max_samples <= 1.0:
            # Interpret as a fraction of the ORIGINAL total pixels
            target_samples = int(max_samples * n_pixels)
        else:
            # Float provided as absolute count (e.g. 1e6)
            target_samples = int(max_samples)
    else:
        target_samples = max_samples

    # Ensure minimum samples
    target_samples = max(target_samples, min_samples)

    # 6. Fallback if not enough high signal pixels
    if n_high_signal < min_samples and n_valid > n_high_signal:
        if verbose:
            print(
                f"Warning: Only {n_high_signal} high-signal pixels found (threshold={quantile}). "
                f"Falling back to top {min(n_valid, target_samples)} valid pixels.",
                file=sys.stdout,
            )
        # Select top valid pixels based on max channel intensity
        # We want to fill up to target_samples (or at least min_samples?)
        # Let's target `target_samples` since we are falling back.

        needed = target_samples
        if needed > n_valid:
            needed = n_valid

        # Sort by max intensity
        max_intensities = np.max(valid_pixels, axis=0)
        # We want largest indices
        # usage of argpartition is faster than argsort for top k
        indices = np.argpartition(max_intensities, -needed)[-needed:]
        final_pixels = valid_pixels[:, indices]

    elif n_high_signal > target_samples:
        indices = np.linspace(0, n_high_signal - 1, target_samples, dtype=int)
        final_pixels = high_signal_pixels[:, indices]
        if verbose:
            print(
                f"Subsampled {n_high_signal} high-signal pixels to {target_samples} pixels.",
                file=sys.stdout,
            )
    else:
        final_pixels = high_signal_pixels
        if verbose:
            print(
                f"Using all {n_high_signal} high-signal pixels.",
                file=sys.stdout,
            )

    return final_pixels


def _filter_extreme_outliers(
    pixels: npt.NDArray,
    min_keep: int = 100,
) -> npt.NDArray:
    """Filter isolated extreme outliers (e.g., hot pixels) without truncating sparse signals."""
    n_channels, n_samples = pixels.shape
    if n_samples < 1_000:
        return pixels

    keep = np.ones(n_samples, dtype=bool)
    for c in range(n_channels):
        vals = pixels[c]
        q_lo, q_hi = np.percentile(vals, [0.1, 99.9])
        span = float(q_hi - q_lo)
        if span <= 0.0:
            continue

        hi_thresh = float(q_hi) + 3.0 * span
        outliers_hi = vals > hi_thresh
        if np.any(outliers_hi) and not np.all(outliers_hi):
            non_out_max = float(np.max(vals[~outliers_hi]))
            out_min = float(np.min(vals[outliers_hi]))
            if (out_min - float(q_lo)) >= 3.0 * max(non_out_max - float(q_lo), 0.0):
                keep &= ~outliers_hi

        lo_thresh = float(q_lo) - 3.0 * span
        outliers_lo = vals < lo_thresh
        if np.any(outliers_lo) and not np.all(outliers_lo):
            non_out_min = float(np.min(vals[~outliers_lo]))
            out_max = float(np.max(vals[outliers_lo]))
            if (float(q_hi) - out_max) >= 3.0 * max(float(q_hi) - non_out_min, 0.0):
                keep &= ~outliers_lo

    kept = int(np.sum(keep))
    if kept < n_samples and kept >= max(min_keep, int(0.95 * n_samples)):
        return pixels[:, keep]
    return pixels


def _select_pixels_for_unmixing(
    images: Sequence[npt.NDArray],
    *,
    quantile: float = 0.95,
    max_samples: Union[float, int] = 100_000,
    min_samples: int = 1_000,
    verbose: bool = False,
    saturated_mask: Union[npt.NDArray, None] = None,
) -> tuple[npt.NDArray, Union[npt.NDArray, None]]:
    """Select representative pixels with Horvitz-Thompson stratification when subsampling."""
    n_channels = len(images)
    n_pixels = images[0].size

    try:
        image = np.stack(images, axis=0)
    except MemoryError:
        raise MemoryError(
            "Not enough memory to stack the input images. Please provide smaller images or fewer channels."
        )

    image_flat = image.reshape(n_channels, -1)

    if np.issubdtype(image.dtype, np.integer):
        max_val = np.iinfo(image.dtype).max
        sat_mask = np.any(image_flat == max_val, axis=0)
    else:
        sat_mask = np.zeros(image_flat.shape[1], dtype=bool)

    if saturated_mask is not None:
        ext_mask = np.asarray(saturated_mask, dtype=bool).ravel()
        if ext_mask.size != image_flat.shape[1]:
            raise ValueError(
                f"saturated_mask size ({ext_mask.size}) must match image pixel count ({image_flat.shape[1]})."
            )
        sat_mask |= ext_mask

    valid_indices = np.where(~sat_mask)[0]
    if len(valid_indices) == 0:
        if verbose:
            print("Warning: All pixels are saturated.", file=sys.stdout)
        return img_as_float(image_flat).astype(np.float64), None

    valid_pixels_raw = image_flat[:, valid_indices]
    valid_pixels = img_as_float(valid_pixels_raw).astype(np.float64)

    intensities = np.linalg.norm(valid_pixels, axis=0)
    keep_mask = intensities >= 1e-6
    valid_pixels = valid_pixels[:, keep_mask]

    if valid_pixels.shape[1] == 0:
        if verbose:
            print(
                "Warning: All non-saturated pixels are background.",
                file=sys.stdout,
            )
        return img_as_float(valid_pixels_raw).astype(np.float64), None

    valid_pixels = _filter_extreme_outliers(valid_pixels)
    n_valid = valid_pixels.shape[1]

    if isinstance(max_samples, float):
        if max_samples <= 1.0:
            target_samples = int(max_samples * n_pixels)
        else:
            target_samples = int(max_samples)
    else:
        target_samples = int(max_samples)
    target_samples = max(target_samples, int(min_samples))

    if quantile <= 0.0:
        if n_valid > target_samples:
            indices = np.linspace(0, n_valid - 1, target_samples, dtype=int)
            return valid_pixels[:, indices], None
        return valid_pixels, None

    selected_mask = np.zeros(n_valid, dtype=bool)
    for c in range(n_channels):
        channel_data = valid_pixels[c, :]
        threshold = np.percentile(channel_data, quantile * 100.0)
        selected_mask |= channel_data >= threshold

    hi_idx = np.where(selected_mask)[0]
    lo_idx = np.where(~selected_mask)[0]
    n_hi = int(hi_idx.size)
    n_lo = int(lo_idx.size)

    if n_lo == 0 or n_valid <= target_samples:
        if n_valid > target_samples:
            indices = np.linspace(0, n_valid - 1, target_samples, dtype=int)
            return valid_pixels[:, indices], None
        return valid_pixels, None

    k_hi = min(n_hi, max(target_samples // 2, target_samples - n_lo))
    k_lo = min(n_lo, target_samples - k_hi)
    if k_lo <= 0:
        indices = np.linspace(0, n_valid - 1, target_samples, dtype=int)
        return valid_pixels[:, indices], None

    sel_hi = hi_idx[np.linspace(0, n_hi - 1, k_hi, dtype=int)]
    sel_lo = lo_idx[np.linspace(0, n_lo - 1, k_lo, dtype=int)]

    final_idx = np.concatenate([sel_hi, sel_lo])
    w_hi = float(n_hi) / float(k_hi)
    w_lo = float(n_lo) / float(k_lo)
    weights = np.concatenate([
        np.full(k_hi, w_hi, dtype=np.float64),
        np.full(k_lo, w_lo, dtype=np.float64),
    ])
    return valid_pixels[:, final_idx], np.ascontiguousarray(weights, dtype=np.float64)


def _downscale_local_mean(image: npt.NDArray, factors: tuple[int, ...]) -> npt.NDArray:
    """
    Fast block reduction downscaling using pure NumPy.
    Truncates the remainder if dimensions are not divisible by factors.
    """
    if image.ndim != len(factors):
        raise ValueError(
            f"Downscale factors length ({len(factors)}) must match image dimensions ({image.ndim})."
        )

    # 1. Calculate the new shape, truncating the remainder
    new_shape = tuple(s // f for s, f in zip(image.shape, factors))

    # 2. Crop the image to exactly fit the blocks
    slices = tuple(slice(0, n * f) for n, f in zip(new_shape, factors))
    cropped = image[slices]

    # 3. Reshape to interleave block dimensions
    reshaped_dims = []
    for n, f in zip(new_shape, factors):
        reshaped_dims.extend([n, f])

    reshaped = cropped.reshape(reshaped_dims)

    # 4. Average over the factor axes (which end up at odd indices: 1, 3, 5...)
    axes_to_mean = tuple(range(1, 2 * image.ndim, 2))

    return reshaped.mean(axis=axes_to_mean)


def _downscale_local_any(mask: npt.NDArray, factors: tuple[int, ...]) -> npt.NDArray:
    """Downscale a boolean mask by marking any block containing a True entry."""
    mask_bool = np.asarray(mask, dtype=bool)
    if mask_bool.ndim != len(factors):
        raise ValueError(
            f"Downscale factors length ({len(factors)}) must match image dimensions ({mask_bool.ndim})."
        )

    new_shape = tuple(s // f for s, f in zip(mask_bool.shape, factors))
    slices = tuple(slice(0, n * f) for n, f in zip(new_shape, factors))
    cropped = mask_bool[slices]

    reshaped_dims = []
    for n, f in zip(new_shape, factors):
        reshaped_dims.extend([n, f])

    reshaped = cropped.reshape(reshaped_dims)
    axes_to_any = tuple(range(1, 2 * mask_bool.ndim, 2))
    return reshaped.any(axis=axes_to_any)


def shannon_entropy(a: npt.NDArray) -> float:
    """
    This runs very often, so we should do our best to make this fast.
    See 'profiling/shannon-entropy.ipynb' for why this was chosen
    """
    a = np.asarray(a, dtype=np.float64).ravel()
    total = float(a.sum())
    if total <= 0.0:
        return 0.0
    p = a[a > 0.0] / total
    return float(-np.sum(p * np.log2(p)))


def mutual_information(
    x: npt.NDArray,
    y: npt.NDArray,
    *,
    bins=100,
    weights: Union[npt.NDArray, None] = None,
) -> float:
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    if x.size == 0 or y.size == 0:
        return 0.0

    x_min = float(x.min())
    x_max = float(x.max())
    y_min = float(y.min())
    y_max = float(y.max())
    if x_max <= x_min or y_max <= y_min:
        return 0.0

    if weights is None:
        c_xy = histogram2d(x, y, bins, ((x_min, x_max), (y_min, y_max)))
    else:
        w = np.ascontiguousarray(weights, dtype=np.float64).ravel()
        c_xy = histogram2d(x, y, bins, ((x_min, x_max), (y_min, y_max)), weights=w)

    # Derive marginals directly from the joint histogram to satisfy the Law of Total Probability
    c_x = c_xy.sum(axis=1)
    c_y = c_xy.sum(axis=0)

    h_xy = shannon_entropy(c_xy)
    h_x = shannon_entropy(c_x)
    h_y = shannon_entropy(c_y)

    return max(0.0, h_x + h_y - h_xy)


def regional_mi(x: npt.NDArray, y: npt.NDArray) -> float:
    """
    FIXME not optimized, but doesn't give us better results than regular mi, so not
     worth it at the moment
    """
    x = np.copy(x)
    y = np.copy(y)

    x /= x.max()
    y /= y.max()

    r = 1

    stack = []
    for ri in range(2 * r):
        for rj in range(2 * r):
            stack.append(x[ri : -2 * r + ri, rj : -2 * r + rj])
    for ri in range(2 * r):
        for rj in range(2 * r):
            stack.append(y[ri : -2 * r + ri, rj : -2 * r + rj])
    stack = np.stack(stack)
    stack = np.reshape(stack, (stack.shape[0], -1))

    dim, n_points = stack.shape[:2]
    hdim = dim // 2

    mean = np.mean(stack, axis=1, keepdims=True)
    stack -= mean
    cov = stack @ stack.T / n_points
    h_xy = math.log(np.linalg.det(cov))
    h_x = math.log(np.linalg.det(cov[:hdim, :hdim]))
    h_y = math.log(np.linalg.det(cov[hdim:, hdim:]))
    return h_x + h_y - h_xy


def minimize_mi(
    x: npt.NDArray,
    y: npt.NDArray,
    *,
    init_alpha=0.0,
    bins=100,
    lower_bound: float = 0.0,
    upper_bound: Union[float, None] = None,
    method: str = "marginal_entropy",
    weights: Union[npt.NDArray, None] = None,
) -> float:
    if method not in ("marginal_entropy", "mutual_information"):
        raise ValueError(
            f"Invalid method: {method}. Must be 'marginal_entropy' or 'mutual_information'."
        )

    x_arr = np.asarray(x, dtype=np.float64).ravel()
    y_arr = np.asarray(y, dtype=np.float64).ravel()
    if x_arr.size == 0 or y_arr.size == 0:
        return float(init_alpha)

    if float(x_arr.min()) == float(x_arr.max()) or float(y_arr.min()) == float(y_arr.max()):
        return float(init_alpha)

    w_arr = (
        np.ascontiguousarray(weights, dtype=np.float64).ravel()
        if weights is not None
        else None
    )

    lb = float(lower_bound)
    ub = 1.0 if upper_bound is None else float(upper_bound)

    if ub <= lb:
        return float(lb)

    # Ensure init_alpha is within bounds if bounds are tight
    if init_alpha < lb:
        print(
            f"Warning: init_alpha ({init_alpha}) is below lower_bound ({lb}). Clamping.",
            file=sys.stdout,
        )
        init_alpha = lb
    if init_alpha > ub:
        print(
            f"Warning: init_alpha ({init_alpha}) exceeds upper_bound ({ub}). Clamping.",
            file=sys.stdout,
        )
        init_alpha = ub

    def func(alpha: float) -> float:
        y_new = y_arr - alpha * x_arr
        if method == "marginal_entropy":
            # Compute 1D histogram and its entropy
            y_min = float(y_new.min())
            y_max = float(y_new.max())
            bin_width = (y_max - y_min) / bins

            # To avoid log(0) in degenerate cases where min == max (flat image)
            if bin_width <= 0.0:
                return float("-inf")

            if w_arr is None:
                c_y_new = histogram1d(y_new, bins=bins, range=(y_min, y_max))
            else:
                c_y_new = histogram1d(
                    y_new, bins=bins, range=(y_min, y_max), weights=w_arr
                )

            # Apply bin-width correction so discrete Shannon entropy tracks differential entropy
            h_discrete = shannon_entropy(c_y_new)
            return h_discrete + math.log2(bin_width)
        else:
            return mutual_information(x_arr, y_new, bins=bins, weights=w_arr)

    mi_init = func(init_alpha)

    result = minimize_scalar(
        func,
        bounds=(lb, ub),
        method="bounded",
    )

    alpha_opt = float(result.x)
    mi_opt = float(result.fun)

    if w_arr is None:
        n_eff = float(x_arr.size)
    else:
        w_sum = float(w_arr.sum())
        w_sq = float(np.dot(w_arr, w_arr))
        n_eff = (w_sum * w_sum / w_sq) if w_sq > 0.0 else float(x_arr.size)

    # Apply Miller-Madow statistical bias threshold using effective sample size
    threshold = bins / (2.0 * max(n_eff, 1.0))

    if (mi_init - mi_opt) < threshold:
        return float(init_alpha)

    return alpha_opt


def _project_unmixing_matrix(
    U: npt.NDArray,
    theo_mat: Union[npt.NDArray, None],
) -> Union[tuple[npt.NDArray, npt.NDArray], None]:
    """Project unmixing matrix U onto the physical manifold of non-negative mixing M >= 0."""
    diag_u = np.diag(U)
    if np.any(diag_u <= 1e-12):
        return None
    U_rn = U / diag_u[:, None]

    try:
        if np.linalg.cond(U_rn) > 1e8:
            return None
        A = np.linalg.inv(U_rn)
    except np.linalg.LinAlgError:
        return None

    diag_a = np.diag(A)
    if np.any(diag_a <= 1e-12):
        return None
    M_est = A / diag_a[None, :]

    np.fill_diagonal(M_est, 1.0)
    M_est = np.maximum(M_est, 0.0)

    if theo_mat is not None:
        n_ch = M_est.shape[0]
        for r in range(n_ch):
            for c in range(n_ch):
                if r != c and theo_mat[r, c] >= 0.0:
                    if M_est[r, c] > theo_mat[r, c]:
                        M_est[r, c] = theo_mat[r, c]

    try:
        if np.linalg.cond(M_est) > 1e8:
            return None
        U_proj = np.linalg.inv(M_est)
    except np.linalg.LinAlgError:
        return None

    diag_p = np.diag(U_proj)
    if np.any(diag_p <= 1e-12):
        return None
    U_proj = U_proj / diag_p[:, None]

    try:
        A_proj = np.linalg.inv(U_proj)
    except np.linalg.LinAlgError:
        return None

    return U_proj, A_proj


def compute_unmixing_matrix(
    images: Sequence[npt.NDArray],
    *,
    downscale: Union[int, tuple[int, ...], None] = None,
    max_iters=1_000,
    step_mult=0.1,
    verbose=False,
    return_iters=False,
    max_samples: Union[float, int] = 100_000,
    min_samples: int = 1_000,
    quantile: float = 0.95,
    theoretical_mixing_matrix: Union[npt.NDArray, None] = None,
    method: str = "marginal_entropy",
) -> npt.NDArray:
    n_channels = len(images)

    # Identify integer-saturated pixels BEFORE any downscaling so block averaging does not mask them
    raw_sat_mask = None
    for img in images:
        arr = np.asarray(img)
        if np.issubdtype(arr.dtype, np.integer):
            ch_sat = arr == np.iinfo(arr.dtype).max
            raw_sat_mask = ch_sat if raw_sat_mask is None else (raw_sat_mask | ch_sat)

    downscaled_sat_mask = None
    if downscale is not None:
        if isinstance(downscale, int):
            factors = tuple(downscale for _ in range(images[0].ndim))
        else:
            factors = downscale

        if verbose:
            print(
                f"Downscaling images by factors {factors} before pixel selection...",
                file=sys.stdout,
            )

        processed_images = [_downscale_local_mean(img, factors) for img in images]
        if raw_sat_mask is not None and np.any(raw_sat_mask):
            downscaled_sat_mask = _downscale_local_any(raw_sat_mask, factors)
    else:
        processed_images = images

    # Select representative pixels for unmixing optimization
    image_flat, weights = _select_pixels_for_unmixing(
        processed_images,
        quantile=quantile,
        max_samples=max_samples,
        min_samples=min_samples,
        verbose=verbose,
        saturated_mask=downscaled_sat_mask,
    )

    image_orig = image_flat.copy()
    image = image_orig

    if weights is None:
        n_eff = float(image_flat.shape[1])
    else:
        w_sum = float(np.sum(weights))
        w_sq = float(np.dot(weights, weights))
        n_eff = (w_sum * w_sum / w_sq) if w_sq > 0.0 else float(image_flat.shape[1])

    theo_mat = (
        np.asarray(theoretical_mixing_matrix, dtype=np.float64)
        if theoretical_mixing_matrix is not None
        else None
    )

    # Adaptive binning based on effective sample size
    optimal_bins = int(100 * (max(n_eff, 1.0) / 100_000.0) ** (1 / 3))
    optimal_bins = max(5, min(100, optimal_bins))

    if verbose:
        print(
            f"Using {optimal_bins} bins for mutual information estimation (N_eff={n_eff:.0f})",
            file=sys.stdout,
        )

    mat_cumul = np.eye(n_channels, dtype=float)
    inv_cumul = np.eye(n_channels, dtype=float)

    mats = []
    for _ in tqdm(
        range(max_iters),
        disable=not verbose,
        desc="Unmixing iterations",
        total=max_iters,
        file=sys.stdout,
    ):
        mat = np.eye(n_channels, dtype=float)

        for row in range(n_channels):
            for col in range(n_channels):
                if row == col:
                    continue

                # Exact Sherman-Morrison lower bound keeping implied mixing M_est >= 0 (for C >= 3 cascades)
                if n_channels >= 3:
                    col_r = inv_cumul[:, row]
                    pos = col_r > 1e-12
                    if np.any(pos):
                        lb = -float(np.min(inv_cumul[pos, col] / col_r[pos]))
                        if inv_cumul[col, row] > 1e-12:
                            lb = max(
                                lb, -0.95 * float(inv_cumul[col, col] / inv_cumul[col, row])
                            )
                    else:
                        lb = 0.0
                    lb = min(lb, 0.0)
                else:
                    lb = 0.0

                upper_bound = None
                if theo_mat is not None and theo_mat[row, col] >= 0.0:
                    lhs = inv_cumul[row, row] - theo_mat[row, col] * inv_cumul[col, row]
                    rhs = theo_mat[row, col] * inv_cumul[col, col] - inv_cumul[row, col]
                    if theo_mat[row, col] == 0.0 or (lhs > 1e-12 and rhs <= 1e-12):
                        upper_bound = 0.0
                    elif lhs > 1e-12:
                        rem = rhs / lhs
                        upper_bound = min(rem / max(float(step_mult), 1e-6), 1.0)

                coef = minimize_mi(
                    image[col],
                    image[row],
                    init_alpha=0.0,
                    bins=optimal_bins,
                    lower_bound=lb,
                    upper_bound=upper_bound,
                    method=method,
                    weights=weights,
                )
                mat[row, col] = -step_mult * coef

        if np.allclose(mat, np.eye(n_channels)):
            break

        projected = None
        delta = mat - np.eye(n_channels)
        for step_scale in (1.0, 0.5, 0.25, 0.125):
            cand_mat = np.eye(n_channels) + step_scale * delta
            projected = _project_unmixing_matrix(cand_mat @ mat_cumul, theo_mat)
            if projected is not None:
                break

        if projected is None:
            break

        U_proj, A_proj = projected

        # Terminate when projection clamps all proposed updates (avoids bound stalls)
        if np.allclose(U_proj, mat_cumul, atol=1e-5, rtol=1e-4):
            break

        mat_cumul = U_proj
        inv_cumul = A_proj
        mats.append(mat_cumul.copy())

        # update the next iteration of image
        assert mat_cumul.shape == (n_channels, n_channels)
        image = np.tensordot(mat_cumul, image_orig, axes=1)

    if not mats:
        mats.append(np.eye(n_channels, dtype=float))

    if return_iters:
        return np.stack(mats)
    else:
        return mats[-1]


def apply_unmixing_matrix(
    images: Sequence[npt.NDArray], matrix: npt.NDArray
) -> list[npt.NDArray]:
    """
    Apply unmixing matrix to a sequence of images of arbitrary dimensions.

    Parameters
    ----------
    images : Sequence[npt.NDArray]
        A sequence of image arrays, one per channel. Each array should have the same shape.
    matrix : ndarray
        The unmixing matrix of shape (C, C).

    Returns
    -------
    unmixed_images : list[npt.NDArray]
        A list of unmixed image arrays, one per channel.
    """
    if matrix.shape[1] != len(images):
        raise ValueError(
            f"Matrix input channels ({matrix.shape[1]}) must match number of image "
            f"channels ({len(images)})"
        )

    try:
        image = np.stack(images, axis=0)
    except MemoryError:
        raise MemoryError("Not enough memory to stack the input images. Please provide smaller images or fewer channels.")

    unmixed = np.tensordot(matrix, image, axes=1)

    # Return as a list of individual channel arrays
    return [unmixed[i] for i in range(unmixed.shape[0])]
