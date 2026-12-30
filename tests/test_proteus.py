from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import pytest
import yaml

matplotlib.use("Agg")

from src import generator as gen
from src import generator_utils as gutils
from src.model import Model


def _has_rugarch() -> bool:
    try:
        from rpy2.robjects.packages import importr

        importr("rugarch")
        return True
    except Exception:
        return False


def _make_synthetic_regime_csv(
    path: Path,
    seed: int,
    n_obs: int = 450,
    drift: float = 0.0002,
    omega: float = 1e-6,
    alpha: float = 0.12,
    beta: float = 0.80,
    ar1: float = 0.15,
    init_price: float = 100.0,
) -> Path:
    """Write a deterministic AR(1)-GARCH(1,1) synthetic close-price CSV."""
    rng = np.random.default_rng(seed)
    returns = np.zeros(n_obs, dtype=float)
    sigma2 = np.zeros(n_obs, dtype=float)
    sigma2[0] = omega / (1.0 - alpha - beta)
    eps_prev = 0.0

    for idx in range(1, n_obs):
        sigma2[idx] = omega + alpha * (eps_prev**2) + beta * sigma2[idx - 1]
        eps = rng.normal(0.0, np.sqrt(sigma2[idx]))
        returns[idx] = drift + ar1 * returns[idx - 1] + eps
        eps_prev = eps

    prices = init_price * np.exp(np.cumsum(returns))
    timestamps = pd.date_range("2020-01-01", periods=n_obs, freq="min")
    df = pd.DataFrame({"datetime": timestamps.astype(str), "close": prices})
    df.to_csv(path, index=False)
    return path


class _DummyForecastModel(Model):
    """Deterministic stub model for pure-Python switching_process tests."""

    def forecast(
        self,
        ts: Any,
        lib_conf: dict[str, Any],
        roll: int = 1000,
        n_steps: int = 1,
    ) -> np.ndarray:
        base = 0.001 * float(self.id)
        return np.full(int(n_steps), base, dtype=float)


def test_prepare_raw_series_returns_and_prices() -> None:
    prices = pd.DataFrame({"close": [100.0, 105.0, 102.9, 110.0]})
    log_ret = gutils.prepare_raw_series("returns", prices)
    assert len(log_ret) == 4
    assert log_ret.iloc[0] == 0.0
    np.testing.assert_allclose(
        log_ret.iloc[1:].to_numpy(),
        np.log([105.0 / 100.0, 102.9 / 105.0, 110.0 / 102.9]),
        rtol=0.0,
        atol=1e-15,
    )

    reconstructed = gutils.reconstruct(log_ret, init_val=100.0)
    np.testing.assert_allclose(reconstructed.to_numpy(), prices["close"].to_numpy(), atol=1e-12)

    scaled = gutils.prepare_raw_series("prices", prices)
    assert scaled.iloc[0] == pytest.approx(0.0)
    assert scaled.iloc[-1] == pytest.approx(1.0)

    with pytest.raises(ValueError, match="Unsupported parsing_mode"):
        gutils.prepare_raw_series("invalid", prices)


def test_sigmoid_and_weight_transitions() -> None:
    lut = gutils.get_sigmoid()
    assert lut.shape == (100,)
    np.testing.assert_allclose(lut + lut[::-1], np.ones(100), atol=1e-15)

    w = gen.reset_weights()
    assert w == (1, 0)

    # Boundary w_old == 1.0 must not raise IndexError in _sigmoid_weights.
    sw_hi = gen._sigmoid_weights(1.0)
    assert np.isclose(sw_hi[0] + sw_hi[1], 1.0)

    # Sharpness below min_sp=0.0002 is clamped to 0.0002.
    w_clamped = gen.update_weights((1.0, 0.0), 1e-6)
    assert w_clamped == pytest.approx((0.9998, 0.0002))

    # Overshoot clamps cleanly to (0.0, 1.0).
    assert gen.update_weights((0.2, 0.8), 0.5) == (0.0, 1.0)


def test_add_noise_reproducibility_and_validation() -> None:
    base = [0.01, -0.02, 0.005, 0.015, -0.01]
    np.random.seed(12345)
    n1_a, n2_a = gutils.add_noise(0.05, base)
    np.random.seed(12345)
    n1_b, n2_b = gutils.add_noise(0.05, base)

    np.testing.assert_array_equal(n1_a.to_numpy(), n1_b.to_numpy())
    np.testing.assert_array_equal(n2_a.to_numpy(), n2_b.to_numpy())

    with pytest.raises(ValueError, match=r"greater than -1\.0"):
        gutils.add_noise(-1.0, base)


def test_transition_map_and_long_window_event_labels() -> None:
    conf: dict[str, Any] = {
        "use_transition_map": True,
        "gradual_drift_sharpness": 0.10,
        "abrupt_drift_sharpness": 0.70,
        "transition_map": [[50, 100, 2], [200, 1000, 3], [5000, 2500, 1]],
    }
    sw, shp, conf, target = gen.start_switch(50, conf)
    assert sw is gen.Switch.PREDEFINED
    assert target == 2
    assert shp[2] == pytest.approx(1.0 / 101.0)

    dummy_m1 = _DummyForecastModel(1, "m1.csv", pd.Series([0.0]), 100.0, 0.5)
    dummy_m2 = _DummyForecastModel(2, "m2.csv", pd.Series([0.0]), 100.0, 0.5)
    ev100 = gen.get_event_dict(50, dummy_m1, dummy_m2, sw, sw, conf, (0.99, 0.01))
    assert ev100["cur_switch"] == "PREDEFINED_100"

    sw_long, _, conf, _ = gen.start_switch(5000, conf)
    ev_long = gen.get_event_dict(5000, dummy_m1, dummy_m2, sw_long, sw_long, conf, (0.99, 0.01))
    assert ev_long["cur_switch"].startswith("PREDEFINED_")

    with pytest.raises(ValueError, match="At least two"):
        gen.get_new_model(1, [[1, "only_one.csv", [1, 0, 1, 1, 1], 1.0, 1]])


def test_statsmodels_arma_grid_search() -> None:
    rng = np.random.default_rng(7)
    n_obs = 250
    series = np.zeros(n_obs)
    noise = rng.normal(0.0, 0.01, size=n_obs)
    for idx in range(1, n_obs):
        series[idx] = 0.45 * series[idx - 1] + noise[idx] + 0.25 * noise[idx - 1]

    best_aic, best_order, best_mdl = gen.get_best_arma_parameters(
        series,
        {"pq_rng": 2, "d_rng": 1},
    )
    assert np.isfinite(best_aic)
    assert best_order is not None
    assert len(best_order) == 3
    assert best_mdl is not None


@pytest.mark.parametrize("w_func", ["sig", "linear"])
@pytest.mark.parametrize("use_map", [True, False])
def test_switching_process_and_export_with_stub_models(
    tmp_path: Path,
    w_func: str,
    use_map: bool,
) -> None:
    models = {
        f"fitted_{idx}": _DummyForecastModel(
            id=idx,
            raw_input_path=f"m{idx}.csv",
            input_ts=pd.Series(np.linspace(-0.01, 0.01, 30)),
            rec_price=100.0 + idx,
            probability=0.5,
            ARMAGARCH_preconf=[1, 0, 1, 1, 1],
            multiplier=1.0,
        )
        for idx in (1, 2, 3)
    }
    for mdl in models.values():
        mdl.set_lags(1, 0, 1, 1, 1)

    params: dict[str, Any] = {
        "periods": 120,
        "switching_probability": 0.08,
        "min_model_len": 2,
        "abrupt_drift_prob": 0.4,
        "gradual_drift_sharpness": 0.15,
        "abrupt_drift_sharpness": 0.70,
        "white_noise_level": 0.05,
        "w_func": w_func,
        "roll_window_size": 25,
        "use_transition_map": use_map,
        "transition_map": [[25, 10, 2], [70, 15, 3]],
    }
    data_conf = {"files": [[1, "a"], [2, "b"], [3, "c"]]}
    ts, rc = gen.switching_process(
        tool_params=params,
        models=models,
        data_config=data_conf,
        armagarch_lib={"lib": "rugarch", "env": None},
        show_plt=False,
        seed=99,
        log_dir=tmp_path / "logs",
    )
    assert len(ts) == 120
    assert not ts.isna().any()

    rc.index = rc["n_row"].astype(int)
    rc = rc.reindex(range(params["periods"])).ffill()
    rc["n_row"] = np.arange(len(rc))

    cols = [
        "n_row",
        "new_switch",
        "cur_switch",
        "current_model_id",
        "new_model_id",
        "weights",
        "ts",
        "ret_ts",
        "ts_n1_pre",
        "ts_n2_pre",
        "ts_n1_post",
        "ts_n2_post",
    ]
    out_csv = gen.prepare_and_export(
        params,
        {"path": str(tmp_path / "out"), "ts_name": "sim_", "cols": cols},
        rc,
        ts,
        reconstruction_price=100.0,
        export_timestamp="test",
    )
    exported = pd.read_csv(out_csv)
    assert list(exported.columns) == cols
    assert len(exported) == 120


def test_prepare_and_export_disambiguates_same_second_collision(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(gen, "timestamp", 1700001234)
    cols = ["n_row", "ts", "ret_ts", "ts_n1_pre", "ts_n2_pre", "ts_n1_post", "ts_n2_post"]
    rc = pd.DataFrame({"n_row": [0, 1, 2]})
    ts = pd.Series([0.001, -0.002, 0.003])
    out_cfg = {"path": str(tmp_path), "ts_name": "timeseries_created_", "cols": cols}
    params = {"white_noise_level": 0.05}

    first = gen.prepare_and_export(params, out_cfg, rc, ts, reconstruction_price=100.0)
    second = gen.prepare_and_export(params, out_cfg, rc, ts, reconstruction_price=100.0)

    assert first.name == "timeseries_created_1700001234.csv"
    assert second.name == "timeseries_created_1700001234_1.csv"
    assert first.exists() and second.exists()


@pytest.mark.skipif(not _has_rugarch(), reason="R with rugarch is required for rpy2 integration")
def test_end_to_end_rugarch_compute_reproducibility(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    data_dir = tmp_path / "data"
    out_dir_a = tmp_path / "out_a"
    out_dir_b = tmp_path / "out_b"
    data_dir.mkdir()

    regimes = [
        (1, 101, 0.0003, 0.10, 0.82, 0.18, 120.0),
        (2, 202, -0.0002, 0.14, 0.78, -0.12, 95.0),
        (3, 303, 0.0001, 0.08, 0.85, 0.10, 110.0),
    ]
    files_cfg = []
    for model_id, rseed, drift, alpha, beta, ar1, p0 in regimes:
        fname = f"regime_{model_id}.csv"
        _make_synthetic_regime_csv(
            data_dir / fname,
            seed=rseed,
            n_obs=500,
            drift=drift,
            alpha=alpha,
            beta=beta,
            ar1=ar1,
            init_price=p0,
        )
        files_cfg.append([model_id, fname, [1, 0, 1, 1, 1], 1.0 / 3.0, 1])

    base_cfg: dict[str, Any] = {
        "params": {
            "periods": 180,
            "switching_probability": 0.05,
            "simulations": 1,
            "min_model_len": 1,
            "abrupt_drift_prob": 0.25,
            "gradual_drift_sharpness": 0.10,
            "abrupt_drift_sharpness": 0.70,
            "white_noise_level": 0.05,
            "w_func": "sig",
            "param_search": "ARMA_GARCH",
            "pq_rng": 1,
            "pq_rng_steps": 1,
            "init_p": 1,
            "d_rng": 1,
            "garch_pq_rng": 1,
            "roll_window_size": 200,
            "use_transition_map": True,
            "transition_map": [[40, 15, 2], [110, 20, 3]],
            "n_jobs": 1,
        },
        "input": {
            "path": str(data_dir),
            "sep": ",",
            "files": files_cfg,
            "sim_col": "close",
            "index_col": "datetime",
            "parsing_mode": "returns",
        },
        "output": {
            "path": str(out_dir_a),
            "ts_name": "proteus_",
            "cols": [
                "n_row",
                "new_switch",
                "cur_switch",
                "current_model_id",
                "new_model_id",
                "weights",
                "ts",
                "ret_ts",
                "ts_n1_pre",
                "ts_n2_pre",
                "ts_n1_post",
                "ts_n2_post",
            ],
        },
        "plot": False,
        "env": {"r_libs_path": None},
    }

    cfg_a = tmp_path / "config_a.yaml"
    cfg_b = tmp_path / "config_b.yaml"
    cfg_a.write_text(yaml.safe_dump(base_cfg), encoding="utf-8")
    base_cfg["output"]["path"] = str(out_dir_b)
    cfg_b.write_text(yaml.safe_dump(base_cfg), encoding="utf-8")

    files_a = gen.compute(config_path=cfg_a, seed=2026)
    files_b = gen.compute(config_path=cfg_b, seed=2026)
    assert len(files_a) == 1 and len(files_b) == 1

    df_a = pd.read_csv(files_a[0])
    df_b = pd.read_csv(files_b[0])
    pd.testing.assert_frame_equal(df_a, df_b)
    assert set(df_a["current_model_id"].unique()) == {1, 2, 3}
