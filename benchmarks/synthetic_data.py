"""Self-contained synthetic fluorescence microscopy data generator.

Generates realistic biological morphologies (nuclei, filaments, puncta,
mutually exclusive membrane/nucleus compartments, partially co-localized
objects, controllable sparsity, reticular networks, focal patches), skewed
multi-fluorophore spectral panels via ``picasso.spectra`` and
``picasso.mixing``, and physically faithful acquisition effects (PSF blur,
Poisson shot noise, read noise, camera offset, spatially varying
autofluorescence, per-channel detector gain mismatch, uint16 saturation, and
hot-pixel outliers).
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
import numpy.typing as npt
from scipy.ndimage import gaussian_filter

from picasso.mixing import compute_theoretical_mixing_matrix
from picasso.spectra import standardize_spectra


FLUOROPHORE_CATALOG: list[tuple[str, float, tuple[float, float]]] = [
    ("DAPI-like", 455.0, (430.0, 478.0)),
    ("AF488-like", 508.0, (492.0, 530.0)),
    ("AF546-like", 545.0, (532.0, 568.0)),
    ("AF568-like", 582.0, (570.0, 606.0)),
    ("AF610-like", 620.0, (608.0, 644.0)),
    ("AF647-like", 662.0, (648.0, 690.0)),
]


def _normalize_unit(arr: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    arr = np.clip(np.asarray(arr, dtype=np.float64), 0.0, None)
    max_val = float(arr.max())
    if max_val > 0.0:
        arr = arr / max_val
    return arr


def _stamp_ellipsoid(
    canvas: npt.NDArray[np.float64],
    cy: float,
    cx: float,
    ry: float,
    rx: float,
    theta: float,
    amplitude: float,
    sharpness: float = 2.0,
) -> None:
    height, width = canvas.shape
    rmax = int(math.ceil(max(ry, rx) * 2.2)) + 2
    y0 = max(0, int(math.floor(cy)) - rmax)
    y1 = min(height, int(math.ceil(cy)) + rmax + 1)
    x0 = max(0, int(math.floor(cx)) - rmax)
    x1 = min(width, int(math.ceil(cx)) + rmax + 1)
    if y0 >= y1 or x0 >= x1:
        return

    yy, xx = np.mgrid[y0:y1, x0:x1]
    dy = yy - cy
    dx = xx - cx
    cos_t = math.cos(theta)
    sin_t = math.sin(theta)
    u = (cos_t * dx + sin_t * dy) / max(rx, 1e-6)
    v = (-sin_t * dx + cos_t * dy) / max(ry, 1e-6)
    r2 = u * u + v * v
    profile = amplitude * np.exp(-0.5 * (r2 ** sharpness) * 2.0)
    profile[r2 > 3.2] = 0.0
    canvas[y0:y1, x0:x1] += profile


def make_nuclei(
    shape: tuple[int, int] = (256, 256),
    rng: np.random.Generator | None = None,
    n_nuclei: int = 28,
    radius_range: tuple[float, float] = (8.0, 16.0),
) -> npt.NDArray[np.float64]:
    """Generate smooth ellipsoidal cell nuclei with internal chromatin texture."""
    rng = rng or np.random.default_rng(0)
    height, width = shape
    canvas = np.zeros(shape, dtype=np.float64)
    scale = min(height, width) / 256.0
    r_lo = radius_range[0] * scale
    r_hi = radius_range[1] * scale

    for _ in range(n_nuclei):
        cy = float(rng.uniform(r_hi, max(r_hi + 1.0, height - r_hi)))
        cx = float(rng.uniform(r_hi, max(r_hi + 1.0, width - r_hi)))
        ry = float(rng.uniform(r_lo, r_hi))
        rx = ry * float(rng.uniform(0.75, 1.35))
        theta = float(rng.uniform(0.0, math.pi))
        amp = float(rng.uniform(0.55, 1.0))
        _stamp_ellipsoid(canvas, cy, cx, ry, rx, theta, amp, sharpness=1.6)

    # Chromatin texture inside nuclei
    texture = gaussian_filter(rng.normal(1.0, 0.35, size=shape), sigma=max(1.2, 2.2 * scale))
    texture = np.clip(texture, 0.35, 1.65)
    return _normalize_unit(canvas * texture)


def make_filaments(
    shape: tuple[int, int] = (256, 256),
    rng: np.random.Generator | None = None,
    n_fibers: int = 35,
    width: float = 1.4,
) -> npt.NDArray[np.float64]:
    """Generate curved cytoskeletal filaments via quadratic Bezier curves."""
    rng = rng or np.random.default_rng(1)
    height, width_px = shape
    canvas = np.zeros(shape, dtype=np.float64)
    scale = min(height, width_px) / 256.0
    n_samples = max(120, int(max(height, width_px) * 1.5))
    t = np.linspace(0.0, 1.0, n_samples)[:, None]

    for _ in range(n_fibers):
        p0 = rng.uniform([0.0, 0.0], [height - 1.0, width_px - 1.0])
        p2 = rng.uniform([0.0, 0.0], [height - 1.0, width_px - 1.0])
        mid = 0.5 * (p0 + p2) + rng.normal(0.0, 45.0 * scale, size=2)
        pts = ((1.0 - t) ** 2) * p0 + 2.0 * (1.0 - t) * t * mid + (t ** 2) * p2
        ys = np.rint(pts[:, 0]).astype(int)
        xs = np.rint(pts[:, 1]).astype(int)
        valid = (ys >= 0) & (ys < height) & (xs >= 0) & (xs < width_px)
        amp = float(rng.uniform(0.4, 1.0))
        np.add.at(canvas, (ys[valid], xs[valid]), amp)

    blurred = gaussian_filter(canvas, sigma=max(0.8, width * scale))
    return _normalize_unit(blurred)


def make_puncta(
    shape: tuple[int, int] = (256, 256),
    rng: np.random.Generator | None = None,
    n_spots: int = 180,
    sigma_range: tuple[float, float] = (1.0, 2.2),
) -> npt.NDArray[np.float64]:
    """Generate diffraction-limited vesicular / synaptic puncta."""
    rng = rng or np.random.default_rng(2)
    height, width = shape
    canvas = np.zeros(shape, dtype=np.float64)
    scale = min(height, width) / 256.0
    s_lo = max(0.7, sigma_range[0] * scale)
    s_hi = max(s_lo + 0.2, sigma_range[1] * scale)

    for _ in range(n_spots):
        cy = float(rng.uniform(2.0, max(3.0, height - 3.0)))
        cx = float(rng.uniform(2.0, max(3.0, width - 3.0)))
        sigma = float(rng.uniform(s_lo, s_hi))
        amp = float(np.exp(rng.normal(-0.2, 0.45)))
        _stamp_ellipsoid(canvas, cy, cx, sigma, sigma, 0.0, amp, sharpness=1.0)

    return _normalize_unit(canvas)


def make_membranes_and_nuclei_exclusive(
    shape: tuple[int, int] = (256, 256),
    rng: np.random.Generator | None = None,
    n_cells: int = 24,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Generate mutually exclusive Voronoi plasma membranes and interior nuclei."""
    rng = rng or np.random.default_rng(3)
    height, width = shape
    n_rows = max(2, int(round(math.sqrt(n_cells * height / max(width, 1)))))
    n_cols = max(2, int(round(n_cells / n_rows)))

    cell_h = height / n_rows
    cell_w = width / n_cols
    seeds_y = []
    seeds_x = []
    for r in range(n_rows):
        for c in range(n_cols):
            sy = (r + 0.5 + float(rng.uniform(-0.28, 0.28))) * cell_h
            sx = (c + 0.5 + float(rng.uniform(-0.28, 0.28))) * cell_w
            seeds_y.append(np.clip(sy, 4.0, height - 4.0))
            seeds_x.append(np.clip(sx, 4.0, width - 4.0))

    sy_arr = np.asarray(seeds_y, dtype=np.float64)[:, None, None]
    sx_arr = np.asarray(seeds_x, dtype=np.float64)[:, None, None]
    yy, xx = np.mgrid[0:height, 0:width]
    dists = np.sqrt((yy[None, :, :] - sy_arr) ** 2 + (xx[None, :, :] - sx_arr) ** 2)
    nearest_two = np.partition(dists, 1, axis=0)[:2]
    d1 = nearest_two[0]
    d2 = nearest_two[1]
    margin = d2 - d1

    scale = min(height, width) / 256.0
    membrane_sigma = max(1.2, 2.8 * scale)
    membranes = np.exp(-0.5 * (margin / membrane_sigma) ** 2)
    mem_mod = np.clip(gaussian_filter(rng.normal(1.0, 0.25, size=shape), sigma=4.0 * scale), 0.4, 1.5)
    membranes = membranes * mem_mod

    nuclei = np.zeros(shape, dtype=np.float64)
    nuc_radius = max(3.5, 0.26 * min(cell_h, cell_w))
    for idx in range(len(seeds_y)):
        cy = seeds_y[idx]
        cx = seeds_x[idx]
        ry = nuc_radius * float(rng.uniform(0.75, 1.15))
        rx = nuc_radius * float(rng.uniform(0.75, 1.15))
        theta = float(rng.uniform(0.0, math.pi))
        amp = float(rng.uniform(0.65, 1.0))
        _stamp_ellipsoid(nuclei, cy, cx, ry, rx, theta, amp, sharpness=1.7)

    # Strictly separate compartments so membranes and nuclei are mutually exclusive
    interior_mask = margin > (3.5 * scale)
    nuclei[~interior_mask] = 0.0
    membranes[nuclei > 0.05 * max(float(nuclei.max()), 1e-12)] = 0.0
    return _normalize_unit(membranes), _normalize_unit(nuclei)


def make_colocalized_pair(
    shape: tuple[int, int] = (256, 256),
    rng: np.random.Generator | None = None,
    colocalization_fraction: float = 0.5,
    n_objects: int = 45,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Generate a pair of biological channels with controllable object co-localization."""
    rng = rng or np.random.default_rng(4)
    height, width = shape
    scale = min(height, width) / 256.0
    coloc = float(np.clip(colocalization_fraction, 0.0, 1.0))
    n_shared = int(round(n_objects * coloc))
    n_unique = max(0, n_objects - n_shared)

    ch1 = np.zeros(shape, dtype=np.float64)
    ch2 = np.zeros(shape, dtype=np.float64)
    r_lo = max(2.5, 4.5 * scale)
    r_hi = max(r_lo + 1.0, 11.0 * scale)

    # Shared co-localized objects
    for _ in range(n_shared):
        cy = float(rng.uniform(r_hi, max(r_hi + 1.0, height - r_hi)))
        cx = float(rng.uniform(r_hi, max(r_hi + 1.0, width - r_hi)))
        ry = float(rng.uniform(r_lo, r_hi))
        rx = ry * float(rng.uniform(0.7, 1.4))
        theta = float(rng.uniform(0.0, math.pi))
        amp1 = float(rng.uniform(0.55, 1.0))
        # When colocalization_fraction == 1.0, make structures exactly co-localized
        amp2 = amp1 if coloc >= 1.0 - 1e-9 else amp1 * float(rng.uniform(0.85, 1.15))
        _stamp_ellipsoid(ch1, cy, cx, ry, rx, theta, amp1, sharpness=1.4)
        _stamp_ellipsoid(ch2, cy, cx, ry, rx, theta, amp2, sharpness=1.4)

    # Unique objects per channel
    for target in (ch1, ch2):
        for _ in range(n_unique):
            cy = float(rng.uniform(r_hi, max(r_hi + 1.0, height - r_hi)))
            cx = float(rng.uniform(r_hi, max(r_hi + 1.0, width - r_hi)))
            ry = float(rng.uniform(r_lo, r_hi))
            rx = ry * float(rng.uniform(0.7, 1.4))
            theta = float(rng.uniform(0.0, math.pi))
            amp = float(rng.uniform(0.55, 1.0))
            _stamp_ellipsoid(target, cy, cx, ry, rx, theta, amp, sharpness=1.4)

    return _normalize_unit(ch1), _normalize_unit(ch2)


def make_sparse_pair(
    shape: tuple[int, int] = (256, 256),
    rng: np.random.Generator | None = None,
    fill_fraction: float = 0.05,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Generate two independent sparse blob images matching ``fill_fraction``."""
    rng = rng or np.random.default_rng(5)
    target_fill = float(np.clip(fill_fraction, 0.002, 0.85))
    height, width = shape
    scale = min(height, width) / 256.0
    sigma_lo = max(1.5, 2.8 * scale)
    sigma_hi = max(sigma_lo + 0.5, 5.2 * scale)

    channels: list[npt.NDArray[np.float64]] = []
    for _ in range(2):
        canvas = np.zeros(shape, dtype=np.float64)
        for _step in range(3000):
            cy = float(rng.uniform(2.0, max(3.0, height - 3.0)))
            cx = float(rng.uniform(2.0, max(3.0, width - 3.0)))
            ry = float(rng.uniform(sigma_lo, sigma_hi))
            rx = ry * float(rng.uniform(0.75, 1.35))
            theta = float(rng.uniform(0.0, math.pi))
            amp = float(rng.uniform(0.6, 1.0))
            _stamp_ellipsoid(canvas, cy, cx, ry, rx, theta, amp, sharpness=1.3)
            cur_max = float(canvas.max())
            if cur_max > 0.0 and float(np.mean(canvas > 0.05 * cur_max)) >= target_fill:
                break
        channels.append(_normalize_unit(canvas))

    return channels[0], channels[1]


def make_reticular_network(
    shape: tuple[int, int] = (256, 256),
    rng: np.random.Generator | None = None,
) -> npt.NDArray[np.float64]:
    """Generate a smooth ER-like reticular network via bandpass ridge filtering."""
    rng = rng or np.random.default_rng(6)
    scale = min(shape) / 256.0
    noise = rng.normal(0.0, 1.0, size=shape)
    smooth = gaussian_filter(noise, sigma=max(2.0, 5.0 * scale))
    ridges = np.exp(-0.5 * (smooth / max(float(smooth.std()) * 0.28, 1e-6)) ** 2)
    envelope = gaussian_filter(rng.uniform(0.0, 1.0, size=shape), sigma=max(6.0, 18.0 * scale))
    envelope = np.clip((envelope - float(np.quantile(envelope, 0.25))) * 2.5, 0.0, 1.0)
    return _normalize_unit(ridges * envelope)


def make_focal_patches(
    shape: tuple[int, int] = (256, 256),
    rng: np.random.Generator | None = None,
    n_patches: int = 55,
) -> npt.NDArray[np.float64]:
    """Generate elongated focal-adhesion patches."""
    rng = rng or np.random.default_rng(7)
    height, width = shape
    scale = min(height, width) / 256.0
    canvas = np.zeros(shape, dtype=np.float64)
    for _ in range(n_patches):
        cy = float(rng.uniform(8.0 * scale, max(9.0 * scale, height - 8.0 * scale)))
        cx = float(rng.uniform(8.0 * scale, max(9.0 * scale, width - 8.0 * scale)))
        rx = float(rng.uniform(4.5 * scale, 10.0 * scale))
        ry = float(rng.uniform(1.2 * scale, 2.5 * scale))
        theta = float(rng.uniform(0.0, math.pi))
        amp = float(rng.uniform(0.45, 1.0))
        _stamp_ellipsoid(canvas, cy, cx, ry, rx, theta, amp, sharpness=1.3)
    return _normalize_unit(canvas)


def make_multichannel_morphologies(
    n_channels: int,
    shape: tuple[int, int] = (256, 256),
    rng: np.random.Generator | None = None,
) -> list[npt.NDArray[np.float64]]:
    """Generate ``n_channels`` (up to 6) distinct biological structures."""
    rng = rng or np.random.default_rng(8)
    generators = [
        lambda r: make_nuclei(shape=shape, rng=r),
        lambda r: make_filaments(shape=shape, rng=r),
        lambda r: make_puncta(shape=shape, rng=r),
        lambda r: make_membranes_and_nuclei_exclusive(shape=shape, rng=r)[0],
        lambda r: make_reticular_network(shape=shape, rng=r),
        lambda r: make_focal_patches(shape=shape, rng=r),
    ]
    if n_channels <= len(generators):
        return [generators[i](rng) for i in range(n_channels)]

    channels = [gen(rng) for gen in generators]
    for _ in range(n_channels - len(generators)):
        channels.append(make_puncta(shape=shape, rng=rng, n_spots=140))
    return channels


def make_autofluorescence_field(
    shape: tuple[int, int] = (256, 256),
    rng: np.random.Generator | None = None,
) -> npt.NDArray[np.float64]:
    """Generate smooth spatially varying autofluorescence / vignetting in [0.2, 1.0]."""
    rng = rng or np.random.default_rng(9)
    height, width = shape
    yy, xx = np.mgrid[0:height, 0:width]
    yn = (yy - height * float(rng.uniform(0.3, 0.7))) / max(height, 1)
    xn = (xx - width * float(rng.uniform(0.3, 0.7))) / max(width, 1)
    dome = np.exp(-1.8 * (yn * yn + xn * xn))
    ripples = gaussian_filter(rng.normal(0.0, 1.0, size=shape), sigma=max(height, width) / 8.0)
    ripples = ripples / max(float(np.abs(ripples).max()), 1e-6)
    field = 0.7 * dome + 0.3 * (0.5 + 0.5 * ripples)
    f_min = float(field.min())
    f_max = float(field.max())
    if f_max > f_min:
        field = (field - f_min) / (f_max - f_min)
    else:
        field = np.ones(shape, dtype=np.float64)
    return 0.2 + 0.8 * field


def skewed_emission_spectrum(
    wavelengths: npt.NDArray[np.float64],
    peak_nm: float,
    fwhm_left: float = 14.0,
    fwhm_right: float = 38.0,
    shoulder_offset: float = 30.0,
    shoulder_amp: float = 0.35,
) -> npt.NDArray[np.float64]:
    """Generate a realistic asymmetric fluorescence emission spectrum with red tail."""
    k_fwhm = 2.0 * math.sqrt(2.0 * math.log(2.0))
    sigma_l = fwhm_left / k_fwhm
    sigma_r = fwhm_right / k_fwhm
    sigma = np.where(wavelengths < peak_nm, sigma_l, sigma_r)
    main_band = np.exp(-0.5 * ((wavelengths - peak_nm) / sigma) ** 2)
    vibronic = shoulder_amp * np.exp(
        -0.5 * ((wavelengths - (peak_nm + shoulder_offset)) / (sigma_r * 1.15)) ** 2
    )
    spectrum = main_band + vibronic
    max_val = float(spectrum.max())
    if max_val > 0.0:
        spectrum = spectrum / max_val
    return spectrum


def make_fluorophore_panel(n_channels: int) -> dict[str, Any]:
    """Build a realistic Stokes-shifted fluorophore panel and its mixing matrix."""
    if n_channels < 2 or n_channels > len(FLUOROPHORE_CATALOG):
        raise ValueError(
            f"n_channels must be between 2 and {len(FLUOROPHORE_CATALOG)}, got {n_channels}."
        )

    grid = np.arange(380.0, 801.0, 1.0)
    entries = FLUOROPHORE_CATALOG[:n_channels]
    raw_spectra = [
        (grid, skewed_emission_spectrum(grid, peak_nm))
        for _name, peak_nm, _band in entries
    ]
    wavelengths, standardized = standardize_spectra(
        raw_spectra, start_wl=380.0, end_wl=800.0, step=1.0
    )
    bands = [band for _name, _peak, band in entries]
    names = [name for name, _peak, _band in entries]
    mixing_matrix = compute_theoretical_mixing_matrix(
        wavelengths, standardized, bands
    )
    return {
        "wavelengths": wavelengths,
        "spectra": standardized,
        "names": names,
        "bands": bands,
        "mixing_matrix": mixing_matrix,
    }


def simulate_acquisition(
    clean_sources: Sequence[npt.NDArray[np.float64]],
    mixing_matrix: npt.NDArray[np.float64],
    *,
    rng: np.random.Generator,
    peak_photons: float | Sequence[float] = 5000.0,
    psf_sigma: float = 1.2,
    read_noise_e: float = 2.5,
    camera_offset: float | Sequence[float] = 100.0,
    autofluorescence_frac: float = 0.0,
    autofluor_weights: Sequence[float] | None = None,
    channel_gains: Sequence[float] | None = None,
    quantize_uint16: bool = False,
    saturation_fraction: float = 0.0,
    n_hot_pixels: int = 0,
    hot_pixel_mult: float = 20.0,
) -> dict[str, Any]:
    """Simulate physically realistic multi-channel fluorescence acquisition."""
    n_channels = len(clean_sources)
    M = np.asarray(mixing_matrix, dtype=np.float64)
    if M.shape != (n_channels, n_channels):
        raise ValueError(f"Expected mixing_matrix shape {(n_channels, n_channels)}, got {M.shape}")

    if isinstance(peak_photons, (int, float)):
        peaks = np.full(n_channels, float(peak_photons), dtype=np.float64)
    else:
        peaks = np.asarray(peak_photons, dtype=np.float64)
        if peaks.shape != (n_channels,):
            raise ValueError(f"Expected peak_photons length {n_channels}, got {peaks.shape}")

    if isinstance(camera_offset, (int, float)):
        offsets = np.full(n_channels, float(camera_offset), dtype=np.float64)
    else:
        offsets = np.asarray(camera_offset, dtype=np.float64)
        if offsets.shape != (n_channels,):
            raise ValueError(f"Expected camera_offset length {n_channels}, got {offsets.shape}")

    shape = clean_sources[0].shape

    # 1. Optical PSF blur and photon scaling
    gt_photons: list[npt.NDArray[np.float64]] = []
    for j, src in enumerate(clean_sources):
        arr = np.clip(np.asarray(src, dtype=np.float64), 0.0, None)
        if psf_sigma > 0.0:
            arr = gaussian_filter(arr, sigma=psf_sigma)
        arr_max = float(arr.max())
        if arr_max > 0.0:
            arr = (arr / arr_max) * peaks[j]
        gt_photons.append(arr)

    # 2. Spectral bleed-through mixing
    mixed_photons = np.tensordot(M, np.stack(gt_photons, axis=0), axes=1)

    # 3. Optional spatially varying shared autofluorescence
    if autofluorescence_frac > 0.0:
        af_field = make_autofluorescence_field(shape, rng=rng)
        ref_photons = float(np.median(peaks))
        weights = (
            np.ones(n_channels, dtype=np.float64)
            if autofluor_weights is None
            else np.asarray(autofluor_weights, dtype=np.float64)
        )
        mixed_photons = mixed_photons + (
            autofluorescence_frac * ref_photons * weights[:, None, None] * af_field[None, :, :]
        )

    # 4. Photon shot noise (Poisson)
    noisy = rng.poisson(np.clip(mixed_photons, 0.0, None)).astype(np.float64)

    # 5. Per-channel detector gain / exposure mismatch
    if channel_gains is not None:
        gains = np.asarray(channel_gains, dtype=np.float64)
        if gains.shape != (n_channels,):
            raise ValueError(f"Expected channel_gains length {n_channels}, got {gains.shape}")
    else:
        gains = np.ones(n_channels, dtype=np.float64)

    noisy = noisy * gains[:, None, None]
    gt_adu = [gains[j] * gt_photons[j] for j in range(n_channels)]
    M_eff = (gains[:, None] * M) / gains[None, :]

    # 6. Camera read noise and DC offset
    if read_noise_e > 0.0:
        noisy = noisy + rng.normal(0.0, read_noise_e, size=noisy.shape)
    noisy = noisy + offsets[:, None, None]

    # 7. Optional hot-pixel outliers
    if n_hot_pixels > 0:
        height, width = shape
        n_pix = height * width
        k = min(int(n_hot_pixels), n_pix)
        for c in range(n_channels):
            flat_idx = rng.choice(n_pix, size=k, replace=False)
            ys = flat_idx // width
            xs = flat_idx % width
            ch_max = max(float(noisy[c].max()), 1.0)
            noisy[c, ys, xs] = hot_pixel_mult * ch_max

    # 8. Optional uint16 quantization & sensor saturation
    noise_sigma = float(read_noise_e)
    saturated_fraction_actual = 0.0
    if quantize_uint16 or saturation_fraction > 0.0:
        if saturation_fraction > 0.0:
            q_level = float(np.clip(1.0 - saturation_fraction, 0.0, 1.0))
            thresh = float(np.quantile(noisy[0], q_level))
            if thresh <= 0.0:
                thresh = max(float(noisy.max()), 1.0)
            scale = 65535.0 / thresh
        else:
            global_max = float(noisy.max())
            scale = (50000.0 / global_max) if global_max > 0.0 else 1.0

        quantized = np.clip(np.rint(noisy * scale), 0.0, 65535.0).astype(np.uint16)
        observed = [quantized[c] for c in range(n_channels)]
        gt_out = [g * scale for g in gt_adu]
        offsets_out = [float(o * scale) for o in offsets]
        noise_sigma = float(read_noise_e * scale)
        saturated_fraction_actual = float(np.mean(quantized[0] == 65535))
    else:
        observed = [noisy[c] for c in range(n_channels)]
        gt_out = gt_adu
        offsets_out = [float(o) for o in offsets]

    return {
        "observed": observed,
        "ground_truth": gt_out,
        "M_true": M_eff,
        "camera_offset": offsets_out,
        "noise_sigma": noise_sigma,
        "saturated_fraction_actual": saturated_fraction_actual,
    }
