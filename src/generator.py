from __future__ import annotations

import argparse
import calendar
import logging
import multiprocessing
import os
import random
import time
from collections.abc import Sequence
from enum import Enum
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.tsa.api as smt
import yaml
from matplotlib import pyplot as plt

from src import generator_utils as gutils
from src.model import Model, set_r_seed

MODEL_DICT_NAMES = "fitted_"

timestamp: int | None = None
log_filename: str | None = None
file_handler: logging.FileHandler | None = None


class Switch(Enum):
    NONE = -1
    GRADUAL = 0
    ABRUPT = 1
    PREDEFINED = 2


def _current_timestamp() -> int:
    return timestamp if timestamp is not None else calendar.timegm(time.gmtime())


def _resolve_input_file(base_path: str | None, file_entry: str) -> str:
    """Resolve a dataset path across POSIX and Windows path separators."""
    candidate = Path(file_entry)
    if candidate.is_absolute() or candidate.exists():
        return str(candidate)
    normalized_base = (base_path or "").replace("\\", "/")
    normalized_file = file_entry.replace("\\", "/")
    joined = Path(normalized_base) / normalized_file if normalized_base else Path(normalized_file)
    return str(joined)


def parse_yaml(
    config_path: str | os.PathLike[str] = "config.yaml",
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any], bool]:
    """Load configuration sections from a YAML file."""
    # Read YAML configuration sections
    with Path(config_path).open("r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream)

    input_data_config = config["input"]
    global_params = config["params"]
    out_format = config["output"]
    plot = bool(config.get("plot", False))
    r_libs_path = (config.get("env") or {}).get("r_libs_path")
    armagarch_lib = {"lib": "rugarch", "env": r_libs_path}
    print(config)
    logging.info(config)
    return input_data_config, global_params, out_format, armagarch_lib, plot


def instantiate_model(
    config: dict[str, Any],
    show_plt: bool,
    file_config: Sequence[Any],
) -> tuple[Model, str]:
    """Load one input CSV series and build its uncalibrated Model wrapper."""
    # 1. Read input CSV dataset for this regime model
    print(file_config)
    counter, file_entry, preconf, prob, multiplier = file_config
    csv_path = _resolve_input_file(config.get("path"), str(file_entry))
    df = pd.read_csv(csv_path, sep=config["sep"])

    index_col = config["index_col"]
    if index_col not in df.columns:
        raise KeyError(
            f"Configured index_col {index_col!r} not found in {csv_path}; "
            f"available columns: {list(df.columns)}"
        )
    df.set_index(keys=index_col, drop=True, inplace=True)

    # 2. Extract target price column and percentage returns for optional inspection plots
    raw_series = df[[config["sim_col"]]]
    raw_returns_series = 100.0 * raw_series.pct_change()

    if show_plt:
        gutils.plot_input(df, "Raw dataset")
        gutils.plot_input(raw_series, "Prices")
        gutils.plot_input(raw_returns_series, "Returns")

    # 3. Build Model wrapper (log-returns or scaled prices) anchored at the final training price
    mdl = Model(
        id=int(counter),
        raw_input_path=csv_path,
        input_ts=gutils.prepare_raw_series(config["parsing_mode"], raw_series),
        param_log=[],
        rec_price=float(raw_series[config["sim_col"]].iloc[-1]),
        probability=float(prob),
        multiplier=float(multiplier),
        ARMAGARCH_preconf=list(preconf),
    )
    return mdl, f"{MODEL_DICT_NAMES}{counter}"


def instantiate_models(
    input_data_config: dict[str, Any],
    show_plt: bool = True,
    n_jobs: int | None = None,
) -> dict[str, Model]:
    """Load all configured pre-training series into a dictionary keyed by fitted_<id>."""
    # Load pre-training time series across configured regime files
    logging.info("Load models...")
    files = input_data_config["files"]
    worker_fn = partial(instantiate_model, input_data_config, show_plt)
    workers = 1 if show_plt else (len(files) if n_jobs is None else max(1, min(n_jobs, len(files))))

    if workers == 1 or len(files) <= 1:
        mapped = [worker_fn(entry) for entry in files]
    else:
        with multiprocessing.Pool(processes=workers) as pool:
            mapped = pool.map(worker_fn, files)

    return {name: mdl for mdl, name in mapped}


def get_best_arma_parameters(
    ts: Sequence[float] | pd.Series,
    config: dict[str, Any],
) -> tuple[float, tuple[int, int, int] | None, Any]:
    """Grid-search ARIMA(p, d, q) orders without trend by AIC using statsmodels."""
    best_aic = np.inf
    best_order: tuple[int, int, int] | None = None
    best_mdl: Any = None
    series_arr = np.asarray(ts, dtype=float)

    # Explore ARIMA(p, d, q) lag combinations (with d=0 for stationary ARMA pre-selection)
    for p_order in range(1, config["pq_rng"] + 1):
        for d_order in range(config["d_rng"]):
            for q_order in range(1, config["pq_rng"] + 1):
                try:
                    tmp_mdl = smt.ARIMA(
                        series_arr,
                        order=(p_order, d_order, q_order),
                        trend="n",
                    ).fit()
                    if np.isfinite(tmp_mdl.aic) and tmp_mdl.aic < best_aic:
                        best_aic = float(tmp_mdl.aic)
                        best_order = (p_order, d_order, q_order)
                        best_mdl = tmp_mdl
                except Exception:
                    continue

    print(f"aic: {best_aic:6.5f} | order: {best_order}")
    return best_aic, best_order, best_mdl


def fit_model(
    show_plt: bool,
    tool_params: dict[str, Any],
    armagarch_lib: dict[str, Any],
    series_model: tuple[str, Model],
) -> tuple[Model, str]:
    """Select or load lag orders and fit one regime ARMA-GARCH model."""
    name_series, current_model = series_model
    print(f"fitting model for {name_series} {current_model.id}: {current_model.raw_input_path}")

    param_search_mode = tool_params.get("param_search")
    if param_search_mode == "ARMA":
        # 1. Select ARMA orders via statsmodels AIC search, then fit GARCH variance on input_ts
        _, arma_order, arma_model = get_best_arma_parameters(
            ts=list(current_model.input_ts),
            config=tool_params,
        )
        if arma_order is None or arma_model is None:
            raise RuntimeError(
                f"No valid ARMA order converged for model {current_model.id} "
                f"within pq_rng={tool_params['pq_rng']}, d_rng={tool_params['d_rng']}."
            )
        print(current_model.id)
        print("Best parameters are: ")
        current_model.set_lags(arma_order[0], arma_order[1], arma_order[2])
        print(f"{current_model.get_lags()}")

        if show_plt:
            gutils.tsplot(arma_model.resid, lags=30)
            gutils.tsplot(arma_model.resid**2, lags=30)

        logging.info(f"Start fitting process for {current_model.id}")
        current_model.fit(current_model.input_ts, armagarch_lib, current_model.p, current_model.q)
        # Clear embedded R package handle so the Model object remains picklable across processes
        current_model.rugarch_lib_instance = None

    elif param_search_mode == "ARMA_GARCH":
        # 2. Load preconfigured orders or search full ARMA-GARCH lag orders via rugarch
        best_aic, best_order, _, best_coef = current_model.get_best(
            current_model.input_ts,
            tool_params,
            armagarch_lib,
        )
        if best_order is None:
            raise RuntimeError(f"No valid ARMA-GARCH order converged for model {current_model.id}.")
        current_model.set_lags(*best_order)
        current_model.set_coef(best_coef)
        current_model.fit(
            current_model.input_ts,
            armagarch_lib,
            current_model.p,
            current_model.q,
            current_model.g_p,
            current_model.g_q,
        )
        logging.info(f"BEST CONFIG MODEL {current_model.id} {current_model.raw_input_path}:")
        logging.info(f"model {current_model.id} -> aic: {best_aic:6.5f} | order: {best_order}")
        # Clear embedded R package handle so the Model object remains picklable across processes
        current_model.rugarch_lib_instance = None
        print(f"BEST CONFIG MODEL {current_model.id}:")
        print(f"model {current_model.id} -> aic: {best_aic:6.5f} | order: {best_order}")
    else:
        raise ValueError(
            f"Unsupported param_search={param_search_mode!r}; expected 'ARMA' or 'ARMA_GARCH'."
        )

    logging.info(
        f"Logging ARMAGARCH orders used to fit mdl #{name_series} "
        f"{current_model.id}: {current_model.raw_input_path}"
    )
    logging.info(current_model.get_orders())
    logging.info(current_model.coef_names)
    logging.info(current_model.coef)
    return current_model, name_series


def fit_models(
    series_dict: dict[str, Model],
    input_data_conf: dict[str, Any],
    params: dict[str, Any],
    armagarch_lib: dict[str, Any],
    show_plt: bool = False,
) -> dict[str, Model]:
    """Fit all regime models; runs sequentially when n_jobs=1 or preconfigured on spawn OSes."""
    logging.info("Fitting models...")
    items = list(series_dict.items())
    worker_fn = partial(fit_model, show_plt, params, armagarch_lib)

    all_preconf = all(
        len(mdl.ARMAGARCH_preconf) == 5 and mdl.ARMAGARCH_preconf[0] > -1 for _, mdl in items
    )
    configured_jobs = params.get("n_jobs")
    if configured_jobs is not None:
        n_workers = max(1, min(int(configured_jobs), len(items)))
    elif show_plt or all_preconf or len(items) <= 1:
        # Avoid spawning nested R processes when lag orders are already preconfigured.
        n_workers = 1
    else:
        n_workers = min(4, len(items))

    if n_workers == 1:
        mapped = [worker_fn(item) for item in items]
    else:
        with gutils.MyPool(n_workers) as pool:
            mapped = pool.map(worker_fn, items)

    logging.info("End models...")
    return {name: mdl for mdl, name in mapped}


def update_weights(w: tuple[float, float], switch_sharpness: float) -> tuple[float, float]:
    """Step transition weights (old_weight, new_weight) by switch_sharpness within [0, 1]."""
    # Enforce minimum transition step size so gradual switches always terminate
    min_sp = 0.0002
    if switch_sharpness < min_sp:
        print(f"Minimum switch abrupcy is {min_sp}, so this is the value being used. ")
        switch_sharpness = min_sp

    w_old = w[0] - switch_sharpness
    w_new = w[1] + switch_sharpness
    # Clamp updated weights to [0, 1]
    return (0 if w_old <= 0 else w_old, 1 if w_new >= 1 else w_new)


def reset_weights() -> tuple[int, int]:
    """Return initial regime blend weights (1, 0)."""
    return (1, 0)


def _sigmoid_weights(w_old: float) -> tuple[float, float]:
    # Map linear old-regime weight onto the 100-point logistic transition lookup table
    lut = gutils._SIGMOID_LUT
    idx = min(max(int(w_old * 100), 0), len(lut) - 1)
    sw_old = float(lut[idx])
    return (sw_old, 1.0 - sw_old)


def get_event_dict(
    counter: int,
    current_model: Model,
    new_model: Model | None,
    new_switch_type: Switch,
    switch_type: Switch,
    tool_params: dict[str, Any],
    w: tuple[float, float],
) -> dict[str, Any]:
    if switch_type is not Switch.PREDEFINED:
        cur_switch_label = switch_type.name
    else:
        sharpness = float(tool_params["defined_drift_sharpness"])
        rounded = round(sharpness, 3)
        denom = rounded * 100.0 if rounded > 0.0 else sharpness * 100.0
        cur_switch_label = f"{switch_type.name}_{int(100.0 / denom)}"

    return {
        "n_row": counter,
        "new_switch": new_switch_type.name,
        "cur_switch": cur_switch_label,
        "weights": w,
        "current_model_id": current_model.id,
        "new_model_id": -1 if new_model is None else new_model.id,
    }


def random_switch(switch_prob: float, abrupt_prob: float) -> Switch:
    """Sample whether a regime switch begins at this step and whether it is abrupt or gradual."""
    if random.random() < switch_prob:
        return Switch.ABRUPT if random.random() < abrupt_prob else Switch.GRADUAL
    return Switch.NONE


def start_switch(
    counter: int,
    conf: dict[str, Any],
) -> tuple[Switch, Sequence[float | None], dict[str, Any], int | None]:
    """Determine whether a scheduled or random regime transition starts at iteration counter."""
    conf["defined_drift_sharpness"] = None

    if conf["use_transition_map"]:
        # Predefined schedule: trigger transition when counter matches a transition_map entry
        switch_shp = (
            conf["gradual_drift_sharpness"],
            conf["abrupt_drift_sharpness"],
            conf["defined_drift_sharpness"],
        )
        for it, length, to_mdl in conf["transition_map"]:
            if counter == it:
                conf["defined_drift_sharpness"] = 100.0 / float(length + 1) / 100.0
                switch_shp = (
                    conf["gradual_drift_sharpness"],
                    conf["abrupt_drift_sharpness"],
                    conf["defined_drift_sharpness"],
                )
                return Switch.PREDEFINED, switch_shp, conf, int(to_mdl)
            if counter < it:
                return Switch.NONE, switch_shp, conf, None
        return Switch.NONE, switch_shp, conf, None

    # Stochastic mode: sample whether a random abrupt or gradual drift starts at this step
    new_switch_type = random_switch(conf["switching_probability"], conf["abrupt_drift_prob"])
    switch_shp_list = [
        conf["gradual_drift_sharpness"],
        conf["abrupt_drift_sharpness"],
        conf["defined_drift_sharpness"],
    ]
    return new_switch_type, switch_shp_list, conf, None


def get_new_model(current_id: int, config: Sequence[Any]) -> int:
    """Draw a target regime ID uniformly at random excluding current_id."""
    if len(config) < 2:
        raise ValueError("At least two regime models are required to switch regimes.")
    while True:
        new_model_id = random.randrange(1, len(config) + 1)
        if new_model_id != current_id:
            return new_model_id


def get_next_switch(it_counter: int, tool_params: dict[str, Any]) -> int:
    """Return the next transition iteration strictly after it_counter, or -1 if none remain."""
    for it_sw, _, _ in tool_params["transition_map"]:
        if it_counter < it_sw:
            return int(it_sw)
    return -1


def switching_process(
    tool_params: dict[str, Any],
    models: dict[str, Model],
    data_config: dict[str, Any],
    armagarch_lib: dict[str, Any],
    show_plt: bool,
    seed: int | None = None,
    log_dir: str | os.PathLike[str] = "logs",
) -> tuple[pd.Series, pd.DataFrame]:
    """Simulate a regime-switching return series and its transition event log."""
    # Seed Python, NumPy, and R RNGs when deterministic execution is requested
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)
        if any(mdl.ARMAGARCHfitted is not None for mdl in models.values()):
            set_r_seed(seed)

    # Initialize transition state and start with regime 1 as the initial active model
    switch_type = Switch.NONE
    no_switch = (Switch.NONE, None, tool_params, None)
    use_sig_w = tool_params["w_func"] == "sig"

    current_model = models[f"{MODEL_DICT_NAMES}1"]
    new_model: Model | None = None

    # Initialize generated return series, regime-change event log, and (old, new) blend weights
    ts: list[float] = []
    rc: list[dict[str, Any]] = []
    w: tuple[float, float] = reset_weights()
    sig_w: tuple[float, float] = reset_weights()
    state_counter = 0
    switch_shp: Sequence[float | None] = (
        tool_params["gradual_drift_sharpness"],
        tool_params["abrupt_drift_sharpness"],
        None,
    )

    run_ts = _current_timestamp()
    log_dir_path = Path(log_dir)

    logging.info("Start of the context-switching generative process:")
    it_counter = 0
    aux_current_it_counter = 0
    periods = int(tool_params["periods"])

    while it_counter < periods:
        # 1. Check whether a new switch starts (blocked during active switches or min_model_len)
        n_steps = 1
        if 0.0 < w[1] < 1.0 or state_counter <= tool_params["min_model_len"]:
            new_switch_type, new_switch_shp, tool_params, switch_to = no_switch
        else:
            new_switch_type, new_switch_shp, tool_params, switch_to = start_switch(
                it_counter,
                tool_params,
            )

        # Under transition_map outside an active switch, jump n_steps to the next scheduled drift
        if tool_params["use_transition_map"] and w[0] == 1 and new_switch_type.value < 0:
            next_drift = get_next_switch(it_counter, tool_params)
            next_fcst_horizon = next_drift if 0 <= it_counter < next_drift else periods
            if it_counter < next_fcst_horizon:
                n_steps = next_fcst_horizon - it_counter
                it_counter = next_fcst_horizon - 1
                state_counter = next_fcst_horizon - 1

        # Preserves original ProteuS stationary conditioning on the active regime's input_ts
        # so multi-step stationary blocks do not drift away through recursive self-feeding.
        old_model_forecast = current_model.forecast(
            list(current_model.input_ts),
            armagarch_lib,
            tool_params["roll_window_size"],
            n_steps,
        )

        # 2. On switch onset, select the incoming regime model and step weights from (1, 0)
        if new_switch_type.value >= 0 and new_switch_shp is not None:
            switch_type = new_switch_type
            switch_shp = new_switch_shp
            new_mdl_number = (
                get_new_model(current_model.id, data_config["files"])
                if switch_to is None
                else switch_to
            )
            new_model = models[f"{MODEL_DICT_NAMES}{new_mdl_number}"]

            sharpness_val = float(switch_shp[switch_type.value])
            w = update_weights(w=reset_weights(), switch_sharpness=sharpness_val)
            sig_w = _sigmoid_weights(w[0])

        # 3. Record step-level regime event metadata and verify blend weights sum to 1
        active_weights = sig_w if use_sig_w else w
        rc.append(
            get_event_dict(
                aux_current_it_counter,
                current_model,
                new_model,
                new_switch_type,
                switch_type,
                tool_params,
                active_weights,
            )
        )
        assert np.isclose(active_weights[0] + active_weights[1], 1.0)

        # 4. During an active switch (0 < w_new < 1), simulate 1 step from incoming model and blend
        if 0.0 < w[1] < 1.0 and new_model is not None:
            prereturns_source = (
                list(new_model.input_ts)
                if aux_current_it_counter < max(new_model.get_lags())
                else list(ts)
            )
            new_model_forecast = new_model.forecast(
                prereturns_source,
                armagarch_lib,
                tool_params["roll_window_size"],
            )

            assert len(old_model_forecast) == 1 and len(new_model_forecast) == 1, (
                "Forecast length must be 1 during an active regime transition."
            )
            blend_w = sig_w if use_sig_w else w
            ts.append(old_model_forecast[0] * blend_w[0] + new_model_forecast[0] * blend_w[1])

            w = update_weights(w, float(switch_shp[switch_type.value]))
            sig_w = _sigmoid_weights(w[0])

            # Promote incoming model to active once transition weight reaches 1
            if w[1] == 1:
                current_model = new_model
                new_model = None
                state_counter = 0
                w = reset_weights()
                sig_w = reset_weights()
                switch_type = Switch.NONE

                # Save diagnostic return and reconstructed-price plots at switch completion
                log_dir_path.mkdir(parents=True, exist_ok=True)
                tsa = pd.DataFrame(ts)
                tsa.plot()
                plt.savefig(log_dir_path / f"output_ret_{run_ts}.png")
                plt.close()
                rec_tsa = gutils.reconstruct(tsa, init_val=140)
                rec_tsa.plot()
                plt.savefig(log_dir_path / f"output_price_{run_ts}.png")
                plt.close()
        else:
            # 5. Outside transitions, append the active model's single- or multi-step simulation
            scaled_forecast = old_model_forecast * current_model.multiplier
            for idx, om_fcst_pos in enumerate(scaled_forecast, start=1):
                ts.append(float(om_fcst_pos))
                if idx < len(old_model_forecast):
                    logging.info(f":{om_fcst_pos}")

        state_counter += 1
        it_counter += 1
        aux_current_it_counter = it_counter
        logging.info(f"Period {it_counter}:{ts[-1]}")

    if show_plt:
        gutils.plot_results(ts)

    return pd.Series(ts), pd.DataFrame(rc)


def prepare_and_export(
    global_params: dict[str, Any],
    output_format: dict[str, Any],
    rc: pd.DataFrame,
    ts: pd.Series,
    reconstruction_price: float,
    export_timestamp: int | str | None = None,
) -> Path:
    """Reconstruct price series, inject pre/post Gaussian and SNR noise, and export CSV."""
    logging.info("Reconstructing prices and adding noise...")
    rc = rc.copy()
    rc["ret_ts"] = ts.to_numpy() if isinstance(ts, pd.Series) else ts

    # 1. Inject multiplicative Gaussian and additive SNR noise over log-returns (pre-reconstruction)
    noise_level = float(global_params["white_noise_level"])
    ts_gn_pre, ts_snr_pre = gutils.add_noise(noise_level, list(rc["ret_ts"]))

    # 2. Reconstruct clean and pre-noise price trajectories from log-returns
    rc["ts"] = gutils.reconstruct(ts, init_val=reconstruction_price)
    rc["ts_n1_pre"] = gutils.reconstruct(ts_gn_pre, init_val=reconstruction_price)
    rc["ts_n2_pre"] = gutils.reconstruct(ts_snr_pre, init_val=reconstruction_price)

    # 3. Inject multiplicative Gaussian and additive SNR noise over prices (post-reconstruction)
    ts_gn_post, ts_snr_post = gutils.add_noise(noise_level, list(rc["ts"]))
    rc["ts_n1_post"] = ts_gn_post
    rc["ts_n2_post"] = ts_snr_post

    # 4. Export simulated series and regime-change log to CSV (avoiding same-second overwrites)
    out_dir = Path(str(output_format["path"]).replace("\\", "/"))
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = _current_timestamp() if export_timestamp is None else export_timestamp
    out_path = out_dir / f"{output_format['ts_name']}{suffix}.csv"
    if export_timestamp is None and out_path.exists():
        collision_idx = 1
        while (out_dir / f"{output_format['ts_name']}{suffix}_{collision_idx}.csv").exists():
            collision_idx += 1
        out_path = out_dir / f"{output_format['ts_name']}{suffix}_{collision_idx}.csv"
    rc[output_format["cols"]].to_csv(out_path, index=False)
    return out_path


prepare_and_export_2 = prepare_and_export


def compute(
    config_path: str | os.PathLike[str] = "config.yaml",
    seed: int | None = None,
) -> list[Path]:
    """Fit configured regime models and generate the requested number of simulated streams."""
    if timestamp is None:
        set_globals()

    # 0. Load configuration from YAML
    input_data_config, global_params, output_format, armagarch_lib, plt_flag = parse_yaml(
        config_path=config_path
    )
    effective_seed = seed if seed is not None else global_params.get("seed")

    # 1. Load pre-training series and calibrate one ARMA-GARCH model per market regime
    models_dict = fit_models(
        series_dict=instantiate_models(
            input_data_config=input_data_config,
            show_plt=plt_flag,
            n_jobs=global_params.get("n_jobs"),
        ),
        input_data_conf=input_data_config,
        params=global_params,
        armagarch_lib=armagarch_lib,
        show_plt=plt_flag,
    )

    exported_files: list[Path] = []
    initial_log = log_filename
    n_simulations = int(global_params["simulations"])

    # 2. Generate the requested number of regime-switching streams from the fitted models
    for it in range(n_simulations):
        iter_seed = None if effective_seed is None else int(effective_seed) + it
        try:
            print(f"[START] - Iteration - {it} - for output_{_current_timestamp()}.log")
            logging.info(f"Iteration {it} - Fitting and config in initial log: {initial_log}")
            # 3. Simulate regime-switching log-returns and transition events
            ts, rc = switching_process(
                tool_params=global_params,
                models=models_dict,
                data_config=input_data_config,
                armagarch_lib=armagarch_lib,
                show_plt=plt_flag,
                seed=iter_seed,
            )

            # 4. Optionally plot generated return series
            if plt_flag:
                gutils.plot_results(ts)

            # 5. Forward-fill sparse multi-step transition-map event rows across all periods
            rc.index = rc["n_row"].astype(int)
            rc = rc.reindex(range(int(global_params["periods"]))).ffill()
            rc["n_row"] = np.arange(len(rc))

            # 6. Reconstruct prices, add pre/post noise variants, and export CSV
            out_csv = prepare_and_export(
                global_params,
                output_format,
                rc,
                ts,
                reconstruction_price=models_dict[f"{MODEL_DICT_NAMES}1"].rec_price,
            )
            exported_files.append(out_csv)
            print(f"[SUCCESS] Iteration - {it} - for output_{_current_timestamp()}.log")
        except Exception as exc:
            print(f"[CRASHED] - Iteration - {it} - for output_{_current_timestamp()}.log")
            print(exc)

        # Rotate file logger for the next simulation iteration
        set_globals()

    return exported_files


def reconstruct(
    filename: str,
    config_path: str | os.PathLike[str] = "config.yaml",
    reconstruction_price: float = 227.52,
) -> Path:
    """Re-reconstruct prices and noise columns from an exported CSV containing ret_ts."""
    _, global_params, out_format, _, _ = parse_yaml(config_path=config_path)
    out_dir = Path(str(out_format["path"]).replace("\\", "/"))
    df = pd.read_csv(out_dir / filename)
    return prepare_and_export(
        global_params,
        out_format,
        rc=df,
        ts=df["ret_ts"],
        reconstruction_price=reconstruction_price,
    )


def set_globals(log_dir: str | os.PathLike[str] = "logs") -> None:
    """Rotate the root file logger to a fresh UTC timestamped log file."""
    global timestamp, log_filename, file_handler
    timestamp = calendar.timegm(time.gmtime())
    log_dir_path = Path(log_dir)
    log_dir_path.mkdir(parents=True, exist_ok=True)
    log_filename = str(log_dir_path / f"output_{timestamp}.log")

    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)
    for hdlr in root_logger.handlers[:]:
        root_logger.removeHandler(hdlr)
        hdlr.close()

    file_handler = logging.FileHandler(log_filename, mode="w", encoding="utf-8", delay=False)
    root_logger.addHandler(file_handler)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="ProteuS: semi-synthetic regime-switching financial time-series generator."
    )
    parser.add_argument(
        "-c",
        "--config",
        default="config.yaml",
        help="Path to the YAML configuration file (default: config.yaml).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional integer seed for reproducible Python, NumPy, and R simulations.",
    )
    args = parser.parse_args(argv)

    set_globals()
    compute(config_path=args.config, seed=args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
