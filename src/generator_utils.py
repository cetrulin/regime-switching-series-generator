from __future__ import annotations

import multiprocessing
import multiprocessing.pool
from collections.abc import Sequence
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats as scs
import statsmodels.api as sm
import statsmodels.tsa.api as smt
from sklearn.preprocessing import MinMaxScaler

TIME_HORIZON = 1


def sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    """Evaluate the logistic sigmoid 1 / (1 + exp(-x))."""
    return 1.0 / (1.0 + np.exp(-x))


# Precompute 100-point logistic transition lookup table over [-5, 5]
_SIGMOID_GRID = np.linspace(-5.0, 5.0, 100)
_SIGMOID_LUT = sigmoid(_SIGMOID_GRID)


def get_sigmoid() -> np.ndarray:
    """Return the 100-point logistic transition lookup table over [-5, 5]."""
    return _SIGMOID_LUT.copy()


def tsplot(
    y: pd.Series | Sequence[float],
    lags: int | Sequence[int] | None = None,
    figsize: tuple[int, int] = (15, 10),
    style: str = "bmh",
) -> plt.Figure:
    """Plot series values, ACF, PACF, QQ, and probability plots across lags."""
    series = y if isinstance(y, pd.Series) else pd.Series(y)
    with plt.style.context(style):
        # Arrange time-series, ACF, PACF, QQ, and probability subplots on a 3x2 grid
        fig = plt.figure(figsize=figsize)
        layout = (3, 2)
        ts_ax = plt.subplot2grid(layout, (0, 0), colspan=2)
        acf_ax = plt.subplot2grid(layout, (1, 0))
        pacf_ax = plt.subplot2grid(layout, (1, 1))
        qq_ax = plt.subplot2grid(layout, (2, 0))
        pp_ax = plt.subplot2grid(layout, (2, 1))

        series.plot(ax=ts_ax)
        ts_ax.set_title("Time Series Analysis Plots")
        smt.graphics.plot_acf(series, lags=lags, ax=acf_ax, alpha=0.05)
        smt.graphics.plot_pacf(series, lags=lags, ax=pacf_ax, alpha=0.05)
        sm.qqplot(series, line="s", ax=qq_ax)
        qq_ax.set_title("QQ Plot")
        scs.probplot(series, sparams=(series.mean(), series.std()), plot=pp_ax)
        plt.tight_layout()
    return fig


def plot_input(df: pd.DataFrame, title: str) -> None:
    """Render a line plot of an input DataFrame."""
    df.plot(title=title)
    plt.show()
    plt.close()


def plot_results(simulations: pd.Series | np.ndarray | Sequence[float]) -> None:
    """Plot generated simulation trajectories and their terminal distribution."""
    arr = np.asarray(simulations, dtype=float)
    if arr.ndim == 3:
        # Plot multi-path 3D simulation array and histogram of terminal prices
        lines = plt.plot(arr[-1, :, :].T, color="blue", alpha=0.01)
        if lines:
            lines[0].set_label("Simulated paths")
        plt.show()
        plt.close()

        terminal = arr[-1, :, -1]
        print(np.percentile(terminal.T, 5))
        plt.hist(terminal, bins=50)
        plt.title("Distribution of prices")
        plt.show()
        plt.close()
        return

    # Plot 1D generated series and histogram of simulated values
    flat = arr.ravel()
    plt.plot(flat, color="blue", alpha=0.8, label="Simulated series")
    plt.show()
    plt.close()

    if flat.size > 0:
        print(np.percentile(flat, 5))
        plt.hist(flat, bins=min(50, max(10, flat.size // 10)))
        plt.title("Distribution of simulated values")
        plt.show()
        plt.close()


def prepare_raw_series(mode: str, ts: pd.DataFrame) -> pd.Series:
    """Convert raw input prices to log-returns or [0, 1] min-max scaled prices."""
    if mode not in ("returns", "prices"):
        raise ValueError(f"Unsupported parsing_mode {mode!r}; expected 'returns' or 'prices'.")

    scaler = MinMaxScaler().fit(ts)
    print(f"Min: {scaler.data_min_[0]}, Max: {scaler.data_max_[0]}")

    # Compute log-returns for 'returns' mode or [0, 1] min-max scaling for 'prices' mode
    if mode == "returns":
        transformed = pd.DataFrame(np.log(ts / ts.shift(1))).reset_index(drop=True)
    else:
        transformed = pd.DataFrame(scaler.transform(ts)).reset_index(drop=True)

    # First return entry is NaN from the one-step lag and is zero-filled by convention.
    return transformed[transformed.columns[0]].fillna(0.0)


def reconstruct(
    ts: pd.Series | pd.DataFrame | np.ndarray | Sequence[float],
    init_val: float,
) -> pd.Series | pd.DataFrame | np.ndarray:
    """Reconstruct price levels from log-returns anchored at init_val."""
    # Invert cumulative log-returns back to price levels anchored at init_val
    if isinstance(ts, (pd.Series, pd.DataFrame)):
        return init_val * np.exp(ts.cumsum())
    return init_val * np.exp(np.cumsum(ts))


def add_noise(
    noise_level: float,
    ts: Sequence[float] | pd.Series | np.ndarray,
    rng: np.random.Generator | np.random.RandomState | None = None,
) -> tuple[pd.Series, pd.Series]:
    """Return multiplicative Gaussian noise and additive SNR Gaussian noise variants."""
    if noise_level <= -1.0:
        raise ValueError(f"noise_level must be greater than -1.0, got {noise_level}.")

    arr = np.asarray(ts, dtype=float)
    n_obs = len(arr)
    # Convert noise ratio to signal-to-noise ratio (e.g. SNR = 0.4879 for noise_level = 0.05)
    snr = 10.0 * np.log(1.0 + noise_level)

    # Draw N standard normal Gaussian innovations
    if rng is None:
        r = np.random.randn(1, n_obs)
    elif isinstance(rng, np.random.RandomState):
        r = rng.randn(1, n_obs)
    else:
        r = rng.standard_normal((1, n_obs))

    # 1. Multiplicative Gaussian noise proportional to signal magnitude
    ts_n1 = pd.Series((arr + (noise_level * r) * arr)[0])
    # 2. Additive white Gaussian noise scaled by SNR
    ts_n2 = pd.Series((arr + np.sqrt(10.0 ** (-snr / 10.0)) * r)[0])
    return ts_n1, ts_n2


# Non-daemonic worker pool wrapper so fit_models workers can spawn inner parameter-search pools
class NoDaemonProcess(multiprocessing.Process):
    """Process subclass that permits nested worker pools during grid search."""

    @property
    def daemon(self) -> bool:
        return False

    @daemon.setter
    def daemon(self, value: bool) -> None:
        pass


class NoDaemonContext(type(multiprocessing.get_context())):
    Process = NoDaemonProcess


class MyPool(multiprocessing.pool.Pool):
    """Multiprocessing Pool using non-daemonic worker processes."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        kwargs["context"] = NoDaemonContext()
        super().__init__(*args, **kwargs)
