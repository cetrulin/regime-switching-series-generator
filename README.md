# ProteuS: A Regime Switching Time-series Generator

[![CI](https://github.com/cetrulin/regime-switching-series-generator/actions/workflows/ci.yml/badge.svg)](https://github.com/cetrulin/regime-switching-series-generator/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

ProteuS generates semi-synthetic financial time series with known ground-truth regime changes (abrupt, gradual, or scheduled via a transition map). Each regime is calibrated by fitting an ARMA-GARCH model with skewed generalized error (`sged`) innovations to an input price series via R's `rugarch` package, and transitions blend active and incoming regime forecasts using linear or logistic (`sig`) weights before reconstructing prices and injecting pre- and post-reconstruction Gaussian and SNR noise.

## Requirements

- **Python 3.10+**
- **R 4.0+** with the [`rugarch`](https://cran.r-project.org/package=rugarch) package installed (`install.packages("rugarch")`). Note that `rpy2` is pinned to `>=3.5.16,<3.6.0` for compatibility with R 4.0 to 4.4 (`rpy2 >= 3.6` requires C API symbol `R_getVar` from R 4.5+).

Install the Python dependencies:

```bash
pip install -r requirements.txt
```

For development (tests and linter):

```bash
pip install -e ".[dev]"
```

## Usage

1. Place the input CSV datasets referenced by `input.files` into `data/` (or point `config.yaml` to your own CSV files and `sim_col` / `index_col` columns).
   - Each CSV only needs an index column (`input.index_col`, default `datetime`) and a numeric price column (`input.sim_col`, default `close`), for example `datetime,close`.
   - The four 1-minute ETF slices referenced as templates in `config.yaml` (`SPY`, `PFF`, `VNQ`, and `BWX`) were extracted from commercial intraday market data whose provider license does not permit redistribution in this repository; supply your own market or synthetic price CSVs with the same column schema.
2. Review `config.yaml`:
   - `params`: stream length (`periods`), number of generated streams (`simulations`), transition weighting (`w_func`: `'sig'` or `'linear'`), white-noise ratio (`white_noise_level`), and either a scheduled `transition_map` (`use_transition_map: True`) or stochastic drift probabilities (`switching_probability`, `abrupt_drift_prob`, `gradual_drift_sharpness`, `abrupt_drift_sharpness`).
   - `input.files`: list of `[model_id, csv_filename, [p, d, q, garch_p, garch_q], selection_prob, multiplier]`. Set `p` to `-1` (for example `[-1, 0, 1, 1, 1]`) to search ARMA-GARCH orders by AIC.
   - `env.r_libs_path`: leave as `null` to use R's default `.libPaths()`, or set a custom R library directory where `rugarch` is installed.
3. Run the generator:

```bash
python -m src.generator --config config.yaml
```

Pass `--seed <int>` (or set `seed` under `params` in `config.yaml`) to fix Python, NumPy, and R random number generators for reproducible runs:

```bash
python -m src.generator --config config.yaml --seed 42
```

Generated CSV files are written to `output/` with the simulated log-returns (`ret_ts`), reconstructed prices (`ts`), noisy variants (`ts_n1_pre`, `ts_n2_pre`, `ts_n1_post`, `ts_n2_post`), and step-by-step regime transition metadata (`n_row`, `new_switch`, `cur_switch`, `current_model_id`, `new_model_id`, `weights`).

## Tests and Linting

Run unit and `rpy2`/`rugarch` integration tests plus Ruff lint/format checks:

```bash
poe lint
poe test
```

Or directly:

```bash
ruff check src tests && ruff format --check src tests
pytest
```

## Reproducibility Notes

- Release [`v1.0.0`](https://github.com/cetrulin/regime-switching-series-generator/releases/tag/v1.0.0) preserves the unmodified 2025 reference codebase accompanying `arXiv:2509.11844`, and [`v0.1.0-archive`](https://github.com/cetrulin/regime-switching-series-generator/releases/tag/v0.1.0-archive) preserves the 2021 PhD thesis notebooks and indicator-selection scripts.
- On the same R and `rugarch` runtime with fixed seeds (`--seed`), the modernized codebase produces bit-exact fitted coefficients, transition metadata, reconstructed prices, and noise series compared with `v1.0.0`, including across all four ETF regimes configured in `config.yaml` (`[3, 0, 25, 4, 4]`, `[12, 0, 1, 1, 5]`, `[9, 0, 5, 1, 4]`, and `[21, 0, 2, 1, 1]`).
- For higher-order GARCH specifications (`garch_p > 1` or `garch_q > 1`), variance stationarity is now checked on the named `omega`, `sum(alpha*)`, and `sum(beta*)` parameters (`omega > 0`, `sum(alpha) + sum(beta) < 1`) rather than `v1.0.0`'s fixed `coef[-5:-2]` positions (which assumed `GARCH(1, 1)`). This does not affect the preconfigured paper orders above, and prevents false rejections or non-stationary acceptances when running automatic AIC grid search (`p = -1`).

## Citation

If you use ProteuS in your research, please cite:

> Andres L. Suarez-Cetrulo, Alejandro Cervantes, David Quintana. *ProteuS: A Generative Approach for Simulating Concept Drift in Financial Markets*. arXiv:2509.11844, 2025. DOI: [10.48550/arXiv.2509.11844](https://doi.org/10.48550/arXiv.2509.11844).

ProteuS was originally introduced in the PhD thesis *Adaptive Algorithms For Classification On High-Frequency Data Streams: Application To Finance* (Universidad Carlos III de Madrid, 2022, [https://hdl.handle.net/10016/35821](https://hdl.handle.net/10016/35821)). See [`CITATION.cff`](CITATION.cff) for machine-readable metadata.
