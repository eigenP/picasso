# Picasso Synthetic Benchmarks

Self-contained realistic synthetic fluorescence microscopy benchmarks for evaluating [`picasso`](../src/picasso/unmixing.py) across optical, biological, and numerical regimes.

These scripts are **benchmarks, not CI unit tests**: they measure empirical accuracy, failure modes, and runtime scaling rather than gating PR merges, so `.github/workflows/test.yml` only runs `pytest tests/`.

## Environment Setup (`marimo` as a dev-only dependency)

`marimo`, `matplotlib`, and `pandas` are declared strictly as development dependencies in `pyproject.toml` (under `[tool.poetry.group.dev.dependencies]` and `[dependency-groups].dev`) and are not required to install or run `picasso`.

Using `uv`:

```bash
uv pip install -e .
uv pip install --group dev
```

Or using Poetry:

```bash
poetry install --with dev
```

## Running the Benchmarks

List all suites:

```bash
python3 benchmarks/run_benchmarks.py --list
```

Run all 7 suites and write `benchmarks/results/benchmark_results.json`:

```bash
python3 benchmarks/run_benchmarks.py
```

Run a subset of suites:

```bash
python3 benchmarks/run_benchmarks.py --suites suite_1_bleedthrough_sweep suite_5_multichannel_cascades
```

## Viewing the Marimo Report

Launch the interactive Marimo report in edit or app mode:

```bash
marimo edit benchmarks/report.py
# or
marimo run benchmarks/report.py
```

Export a standalone static HTML report:

```bash
marimo export html benchmarks/report.py -o benchmarks/results/benchmark_report.html
```

## Running via GitHub Actions

An opt-in CI workflow is provided at [`.github/workflows/benchmarks.yml`](../.github/workflows/benchmarks.yml) (without running on every commit):

- **On a Pull Request:** Add the `run-benchmarks` label to trigger the 7-suite runner (`benchmark_results.json`), generate the Markdown summary (`benchmarks/summarize.py`), export the static Marimo HTML report (`benchmark_report.html`), upload all outputs as workflow artifacts, and post the summary table as a PR comment.
- **Manually (`workflow_dispatch`):** Once on `master`, run the `benchmarks` workflow from the GitHub Actions tab (optionally specifying `suites` or a `pr_number` to comment on).

## Benchmark Suites

1. **`suite_1_bleedthrough_sweep`** — Sweeps 2-channel mixing strengths from identity (`0.00`) to extreme (`0.80 / 0.75`), comparing library default `quantile=0.95` vs `quantile=0.0`.
2. **`suite_2_quantile_and_sparsity`** — Sweeps foreground sparsity (`fill_fraction` `0.01..0.50`) × `quantile` (`0.0..0.95`) to quantify Union Mask collider bias (Berkson's paradox).
3. **`suite_3_snr_and_dynamic_range`** — Sweeps low photon SNR (`30..25,000` photons/px) × spatial `downscale`, asymmetric brightness ("Floodlight & Candle", `1:1` to `1000:1`), and detector gain mismatch ($M_{\text{eff}} > 1.0$).
4. **`suite_4_colocalization_and_physics`** — Sweeps object-level biological co-localization (`0%..100%`) comparing unconstrained unmixing against exact, loose (`1.2×`), and underestimated (`0.7×`) `theoretical_mixing_matrix` bounds.
5. **`suite_5_multichannel_cascades`** — Evaluates realistic $C=3, 4, 6$ Stokes-shift spectral cascades (where $M^{-1}$ requires positive off-diagonals) side-by-side with symmetric all-negative-inverse mixing matrices.
6. **`suite_6_artifacts_and_compartments`** — Tests mutually exclusive Voronoi compartments (membranes vs nuclei), camera offsets, spatially varying shared autofluorescence, `uint16` sensor saturation (± `downscale=2`), and hot-pixel outliers (`marginal_entropy` vs `mutual_information`).
7. **`suite_7_methods_and_scaling`** — Benchmarks `marginal_entropy` vs `mutual_information` across image sizes (`128²..1024²`), channel counts (`C=2..6`), and `step_mult` convergence trajectories.
