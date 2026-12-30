from __future__ import annotations

import csv
import itertools
import multiprocessing
import os
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

_R_HELPERS: dict[str, Any] = {}
_DEFAULT_COEF_NAMES = [
    "mu",
    "ar1",
    "ar2",
    "ar3",
    "ar4",
    "ma1",
    "ma2",
    "ma3",
    "omega",
    "alpha",
    "beta",
    "skw",
    "shape",
]


def _get_r_bridge() -> tuple[Any, Any, Any, Any]:
    """Lazily initialize rpy2 and compile R helper closures on first use."""
    import rpy2.robjects as robjects
    from rpy2.robjects.packages import importr

    if "get_spec" not in _R_HELPERS:
        # Freeze fitted parameters into a rugarch spec and extract [AIC, BIC, Shibata, HQIC]
        _R_HELPERS["get_spec"] = robjects.r(
            """function(fitted) {
                spec <- getspec(fitted)
                setfixed(spec) <- as.list(coef(fitted))
                return(spec)
            }"""
        )
        _R_HELPERS["get_infocrit"] = robjects.r(
            """function(fitted) {
                return(infocriteria(fitted))
            }"""
        )
    return robjects, importr, _R_HELPERS["get_spec"], _R_HELPERS["get_infocrit"]


def set_r_seed(seed: int) -> None:
    """Seed R's base RNG so rugarch::ugarchsim trajectories are reproducible."""
    robjects, _, _, _ = _get_r_bridge()
    robjects.r["set.seed"](int(seed))


def _load_r_library(lib_conf: dict[str, Any]) -> Any:
    """Import an R library, falling back to default .libPaths() if env is unset or absent."""
    _, importr, _, _ = _get_r_bridge()
    lib_name = lib_conf.get("lib", "rugarch")
    lib_loc = lib_conf.get("env")
    if lib_loc and os.path.isdir(str(lib_loc)):
        return importr(lib_name, lib_loc=str(lib_loc))
    return importr(lib_name)


def _extract_coef_and_check_stationarity(
    fitted_model: Any,
    g_p: int,
    g_q: int,
) -> tuple[list[float], list[str], float, float, float]:
    """Extract parameter estimates from a rugarch fit and verify variance stationarity."""
    # Read fitted parameter vector and parameter names from the rugarch S4 fit slot
    r_coef = fitted_model.slots["fit"].rx2("coef")
    coef_values = [float(val) for val in r_coef]
    raw_names = getattr(r_coef, "names", None)
    try:
        coef_names = [str(name) for name in raw_names] if raw_names is not None else []
    except TypeError:
        coef_names = []
    if len(coef_names) != len(coef_values):
        coef_names = list(_DEFAULT_COEF_NAMES)

    named = (
        dict(zip(coef_names, coef_values, strict=True))
        if len(coef_names) == len(coef_values)
        else {}
    )
    alphas = [val for key, val in named.items() if key.startswith("alpha")]
    betas = [val for key, val in named.items() if key.startswith("beta")]

    # Verify positive variance intercept/weights and covariance stationarity (persistence < 1)
    if "omega" in named and alphas and betas:
        omega = named["omega"]
        alpha_sum = float(sum(alphas))
        beta_sum = float(sum(betas))
        if g_p == 1 and g_q == 1:
            valid = (
                omega > 0.0 and alphas[0] > 0.0 and betas[0] > 0.0 and (alpha_sum + beta_sum) < 1.0
            )
        else:
            valid = (
                omega > 0.0
                and alpha_sum > 0.0
                and beta_sum > 0.0
                and all(a >= 0.0 for a in alphas)
                and all(b >= 0.0 for b in betas)
                and (alpha_sum + beta_sum) < 1.0
            )
    else:
        omega, alpha_sum, beta_sum = coef_values[-5], coef_values[-4], coef_values[-3]
        valid = omega > 0.0 and alpha_sum > 0.0 and beta_sum > 0.0 and (alpha_sum + beta_sum) < 1.0

    if not valid:
        raise ValueError(
            f"Non-stationary GARCH parameters: omega={omega}, alpha={alpha_sum}, beta={beta_sum}."
        )
    return coef_values, coef_names, omega, alpha_sum, beta_sum


@dataclass
class Model:
    """Wrapper around an R rugarch ARMA-GARCH regime model."""

    # Input regime metadata and pre-training series
    id: int
    raw_input_path: str
    input_ts: pd.Series
    rec_price: float
    probability: float
    ARMAGARCH_preconf: list[int] = field(default_factory=list)
    multiplier: float = 1.0
    param_log: list[str] = field(default_factory=list)

    # Fitted ARMA (p, o, q) and GARCH (g_p, g_q) lag orders, coefficients, and R objects
    p: int = field(default=0, init=False)
    o: int = field(default=0, init=False)
    q: int = field(default=0, init=False)
    g_p: int = field(default=0, init=False)
    g_q: int = field(default=0, init=False)
    coef: list[float] = field(default_factory=list, init=False)
    coef_names: list[str] = field(default_factory=list, init=False)
    ARMAGARCHspec: Any = field(default=None, init=False, repr=False)
    ARMAGARCHfitted: Any = field(default=None, init=False, repr=False)
    rugarch_lib_instance: Any = field(default=None, init=False, repr=False)

    def get_lags(self) -> list[int]:
        """Return ARMA lag orders [p, o, q]."""
        return [self.p, self.o, self.q]

    def set_coef(self, coef: Sequence[float], coef_names: Sequence[str] | None = None) -> None:
        self.coef = [float(val) for val in coef]
        if coef_names is not None and len(coef_names) == len(self.coef):
            self.coef_names = list(coef_names)
        elif len(self.coef_names) != len(self.coef):
            self.coef_names = list(_DEFAULT_COEF_NAMES)

    def set_spec_from_model(self, model: Any) -> None:
        """Extract and store a fixed-parameter rugarch specification from a fitted model."""
        _, _, get_spec_fn, _ = _get_r_bridge()
        self.ARMAGARCHspec = get_spec_fn(model)

    def get_orders(self) -> list[int]:
        """Return combined ARMA and GARCH orders [p, o, q, g_p, g_q]."""
        return [self.p, self.o, self.q, self.g_p, self.g_q]

    def get_param_log(self) -> list[str]:
        return self.param_log

    def set_lags(self, p_: int, o_: int, q_: int, g_p_: int = 1, g_q_: int = 1) -> None:
        """Assign ARMA (p, o, q) and GARCH (g_p, g_q) lag orders."""
        self.o = o_
        self.p = p_
        self.q = q_
        self.g_p = g_p_
        self.g_q = g_q_

    def export_log(self, log_dir: str | os.PathLike[str] = "logs") -> Path:
        """Write parameter search records to logs/params_mdl_<id>.csv."""
        out_dir = Path(log_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"params_mdl_{self.id}.csv"
        with out_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle, quoting=csv.QUOTE_ALL)
            for entry in self.param_log:
                writer.writerow([entry])
        return out_path

    def fit(
        self,
        current_series: Sequence[float] | pd.Series | np.ndarray,
        lib_conf: dict[str, Any],
        p_: int = 1,
        q_: int = 1,
        garch_param1: int = 1,
        garch_param2: int = 1,
    ) -> Any:
        """Fit an ARMA(p_, q_)-GARCH(garch_param1, garch_param2) model with sged innovations."""
        robjects, _, get_spec_fn, _ = _get_r_bridge()
        model = None
        try:
            # 1. Build ARMA(p_, q_)-GARCH(garch_param1, garch_param2) spec with sged innovations
            if self.rugarch_lib_instance is None:
                self.rugarch_lib_instance = _load_r_library(lib_conf)
            spec = self.rugarch_lib_instance.ugarchspec(
                mean_model=robjects.r(f"list(armaOrder=c({p_},{q_}), include.mean=T)"),
                variance_model=robjects.r(f"list(garchOrder=c({garch_param1},{garch_param2}))"),
                distribution_model="sged",
            )
            # 2. Fit on input series keeping 1 out-of-sample step so initial forecast is anchored
            r_data = robjects.FloatVector(np.asarray(current_series, dtype=float))
            model = self.rugarch_lib_instance.ugarchfit(
                spec=spec,
                data=r_data,
                out_sample=1,
            )

            # 3. Validate covariance stationarity and store fixed-parameter spec and fitted S4 model
            coef_values, coef_names, _, _, _ = _extract_coef_and_check_stationarity(
                model,
                garch_param1,
                garch_param2,
            )
            self.coef = coef_values
            self.coef_names = coef_names
            self.ARMAGARCHspec = get_spec_fn(model)
            self.ARMAGARCHfitted = model
        except Exception as exc:
            print(
                f"Model {self.id} failed to fit for orders "
                f"({p_}, 0, {q_}, {garch_param1}, {garch_param2}): {exc}"
            )
        return model

    def get_best(
        self,
        current_series: Sequence[float] | pd.Series | np.ndarray,
        conf: dict[str, Any],
        lib_conf: dict[str, Any],
    ) -> tuple[float, list[int] | tuple[int, ...], Any, list[float]]:
        """Return (aic, order, fitted_model, coef) from preconfiguration or parallel grid search."""
        # Use preconfigured [p, o, q, g_p, g_q] orders directly when p > -1
        if len(self.ARMAGARCH_preconf) == 5 and self.ARMAGARCH_preconf[0] > -1:
            p, _, q, p_g, q_g = self.ARMAGARCH_preconf
            fitted = self.fit(
                current_series,
                lib_conf,
                p_=p,
                q_=q,
                garch_param1=p_g,
                garch_param2=q_g,
            )
            return 0.0, list(self.ARMAGARCH_preconf), fitted, list(self.coef)

        # Otherwise evaluate candidate AR orders p across workers and pick the lowest-AIC fit
        p_candidates = list(range(conf["init_p"], conf["pq_rng"] + 1, conf["pq_rng_steps"]))
        n_workers = max(1, min(int(conf.get("n_jobs", conf["pq_rng"])), len(p_candidates)))
        worker_fn = partial(self.param_search, conf, current_series, lib_conf)

        if n_workers == 1:
            mapped = [worker_fn(p_val) for p_val in p_candidates]
        else:
            self.rugarch_lib_instance = None
            with multiprocessing.Pool(processes=n_workers) as pool:
                mapped = pool.map(worker_fn, p_candidates)

        best_models_dict = {p_val: res for res, p_val in mapped}
        best_aic, best_mdl, best_order, best_coef = self.compute_intermediate_results(
            best_models_dict
        )
        return best_aic, best_order, best_mdl, best_coef

    def compute_intermediate_results(
        self,
        best_models_dict: dict[int, dict[str, Any]],
    ) -> tuple[float, Any, tuple[int, ...] | None, list[float]]:
        """Select the lowest-AIC candidate across per-p grid-search results."""
        best_aic = np.inf
        best_order: tuple[int, ...] | None = None
        best_mdl: Any = None
        best_coef: list[float] = []

        for candidate in best_models_dict.values():
            if candidate["aic"] < best_aic:
                best_aic = candidate["aic"]
                best_order = candidate["order"]
                best_mdl = candidate["mdl"]
                best_coef = candidate["coef"]
        return best_aic, best_mdl, best_order, best_coef

    def param_search(
        self,
        conf: dict[str, Any],
        current_series: Sequence[float] | pd.Series | np.ndarray,
        lib_conf: dict[str, Any],
        p: int,
    ) -> tuple[dict[str, Any], int]:
        """Search (q, g_p, g_q) orders for a fixed AR order p by AIC."""
        robjects, _, _, get_infocrit_fn = _get_r_bridge()
        best_aic = np.inf
        best_bic = np.inf
        best_sic = np.inf
        best_hic = np.inf
        best_order: tuple[int, int, int, int, int] | None = None
        best_mdl: Any = None
        best_coef: list[float] = []

        if self.rugarch_lib_instance is None:
            self.rugarch_lib_instance = _load_r_library(lib_conf)

        r_data = robjects.FloatVector(np.asarray(current_series, dtype=float))
        # Evaluate all (q, g_p, g_q) lag combinations for fixed AR order p
        for q, g_p, g_q in itertools.product(
            range(1, conf["pq_rng"] + 1, conf["pq_rng_steps"]),
            range(1, conf["garch_pq_rng"] + 1),
            range(1, conf["garch_pq_rng"] + 1),
        ):
            try:
                spec = self.rugarch_lib_instance.ugarchspec(
                    mean_model=robjects.r(f"list(armaOrder=c({p},{q}), include.mean=T)"),
                    variance_model=robjects.r(f"list(garchOrder=c({g_p},{g_q}))"),
                    distribution_model="sged",
                )
                tmp_mdl = self.rugarch_lib_instance.ugarchfit(
                    spec=spec,
                    data=r_data,
                    out_sample=1,
                )
                coef, _, omega, alpha_sum, beta_sum = _extract_coef_and_check_stationarity(
                    tmp_mdl,
                    g_p,
                    g_q,
                )
                print(omega, alpha_sum, beta_sum)
                # Read [AIC, BIC, Shibata, Hannan-Quinn] information criteria
                info_vals = [float(x) for x in get_infocrit_fn(tmp_mdl)]
                tmp_aic, tmp_bic, tmp_sic, tmp_hic = info_vals[:4]
                print(
                    f"Trying params: {(p, 0, q, g_p, g_q)} on model {self.id} - "
                    f"AIC: {tmp_aic:6.5f} | BIC: {tmp_bic:6.5f} | "
                    f"SIC: {tmp_sic:6.5f} | HQIC: {tmp_hic:6.5f}"
                )
                self.param_log.append(
                    f"{self.id};{p};{tmp_aic};{tmp_bic};{tmp_sic};{tmp_hic};"
                    f"{coef};PATH_MODEL_{self.id}_HERE;0"
                )
                if tmp_aic <= best_aic:
                    best_aic = tmp_aic
                    best_bic = tmp_bic
                    best_sic = tmp_sic
                    best_hic = tmp_hic
                    best_coef = coef
                    best_order = (p, 0, q, g_p, g_q)
                    best_mdl = tmp_mdl
            except Exception:
                print(f"Crashed at {(p, 0, q, g_p, g_q)}")
                continue

        print(
            f"BEST Model {self.id} p={p} -> aic: {best_aic:6.5f} | "
            f"order: {best_order} | coefficients: {best_coef}"
        )
        self.param_log.append(
            f"{self.id};{p};{best_aic};{best_bic};{best_sic};{best_hic};"
            f"{best_coef};PATH_MODEL_{self.id}_HERE;1"
        )
        self.rugarch_lib_instance = None
        return {"aic": best_aic, "mdl": best_mdl, "order": best_order, "coef": best_coef}, p

    def forecast(
        self,
        ts: Sequence[float] | pd.Series | np.ndarray,
        lib_conf: dict[str, Any],
        roll: int = 1000,
        n_steps: int = 1,
    ) -> np.ndarray:
        """Simulate n_steps ahead from the fitted ARMA-GARCH model conditioned on prereturns."""
        if self.ARMAGARCHfitted is None:
            raise RuntimeError(f"Model {self.id} must be fitted before calling forecast().")

        robjects, _, _, _ = _get_r_bridge()
        if self.rugarch_lib_instance is None:
            self.rugarch_lib_instance = _load_r_library(lib_conf)

        # Condition ugarchsim on the trailing rolling window of pre-returns to bound transients;
        # unlike deterministic ugarchforecast, ugarchsim draws stochastic innovations (seeded via R)
        window = ts[-roll:] if len(ts) > roll else ts
        r_prereturns = robjects.FloatVector(np.asarray(window, dtype=float))
        simulation = self.rugarch_lib_instance.ugarchsim(
            fit=self.ARMAGARCHfitted,
            n_sim=int(n_steps),
            m_sim=1,
            prereturns=r_prereturns,
        )
        return np.asarray(simulation.slots["simulation"].rx2("seriesSim"), dtype=float).ravel()
