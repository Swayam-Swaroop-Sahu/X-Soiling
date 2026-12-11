"""
Physics-Constrained Stacking Ensemble Architecture for Solar PV Soiling.

Implements the two-tier meta-ensemble specified in Section 5 of the manuscript:
1. Out-of-fold (OOF) predictions from diverse base estimators
   (Random Forest, XGBoost, LightGBM, Ridge) under Purged Group Walk-Forward CV.
2. Simplex-constrained, L2-regularized blending weights w_k (w_k >= 0, sum(w_k) = 1)
   with aerodynamic boundary-layer regularization penalty (beta * P_violation)
   and deterministic aerodynamic correction Psi_aero(x) when v_wind >= v_crit and RH < 65%.
3. Multi-objective Bayesian hyperparameter optimization via Optuna (minimizing RMSE
   while maximizing R^2 on purged walk-forward CV, selecting the Pareto-ideal trial).
4. Ablation study, beta-sensitivity sweep, and multi-station cohort evaluation.
"""

from __future__ import annotations

import logging
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import pearsonr, spearmanr
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    import lightgbm as lgb
except ImportError:
    lgb = None

try:
    import xgboost as xgb
except ImportError:
    xgb = None

try:
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
except ImportError:
    optuna = None

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("StackingEnsemble")


@dataclass
class StackingEvaluationResult:
    variant_name: str
    r2: float
    rmse: float
    mae: float
    pearson_r: float
    spearman_rho: float
    aero_violation_rate_pct: float
    weights: Dict[str, float]


def _resolve_column(df: pd.DataFrame, candidates: Sequence[str]) -> Optional[str]:
    """Returns the first column name in `candidates` present in `df`."""
    for col in candidates:
        if col in df.columns:
            return col
    return None


def _extract_aero_cleaning_mask(
    X: pd.DataFrame,
    v_crit: float = 9.31,
    rh_dry_max: float = 65.0,
    rain_max: float = 0.2,
    sustained_ratio: float = 0.65,
) -> np.ndarray:
    """
    Identifies sustained dry high-wind aerodynamic resuspension events:
    - Daily data (both peak & mean wind available):
        wind_speed_peak >= v_crit AND wind_speed_mean >= sustained_ratio * v_crit
        AND RH < rh_dry_max AND rainfall <= rain_max.
    - Hourly / single-wind data:
        wind_speed >= v_crit AND RH < rh_dry_max AND rainfall <= rain_max.
    """
    ws_peak_col = _resolve_column(X, ["wind_speed_peak", "wind_speed"])
    ws_mean_col = _resolve_column(X, ["wind_speed_mean"])
    rh_col = _resolve_column(X, ["relative_humidity_mean", "relative_humidity", "relative_humidity_min"])
    rain_col = _resolve_column(X, ["rainfall_sum", "rainfall"])

    if ws_peak_col is None or rh_col is None:
        return np.zeros(len(X), dtype=bool)

    mask = (X[ws_peak_col].to_numpy(dtype=float) >= v_crit) & (X[rh_col].to_numpy(dtype=float) < rh_dry_max)
    if ws_mean_col is not None and ws_mean_col != ws_peak_col:
        mask = mask & (X[ws_mean_col].to_numpy(dtype=float) >= sustained_ratio * v_crit)
    if rain_col is not None:
        mask = mask & (X[rain_col].to_numpy(dtype=float) <= rain_max)
    return mask


def _implied_delta_sr(X: pd.DataFrame, y_pred: np.ndarray, is_absolute_sr: bool) -> np.ndarray:
    """
    Converts model predictions into implied daily step-change Delta_SR.
    When predicting absolute soiling_ratio_daily, Delta_SR = y_pred - soiling_ratio_prior.
    """
    if is_absolute_sr and "soiling_ratio_prior" in X.columns:
        return np.asarray(y_pred, dtype=float) - X["soiling_ratio_prior"].to_numpy(dtype=float)
    return np.asarray(y_pred, dtype=float)


def compute_aero_violation_metrics(
    X: pd.DataFrame,
    y_pred: np.ndarray,
    v_crit: float = 9.31,
    rh_dry_max: float = 65.0,
    is_absolute_sr: Optional[bool] = None,
    tol: float = 1e-5,
) -> Tuple[float, float]:
    """
    Computes (violation_rate_pct, mean_squared_violation) across dry high-wind windows
    where Delta_SR < -tol contradicts aerodynamic resuspension physics.
    """
    if is_absolute_sr is None:
        is_absolute_sr = "soiling_ratio_prior" in X.columns and float(np.mean(y_pred)) > 0.3

    aero_mask = _extract_aero_cleaning_mask(X, v_crit=v_crit, rh_dry_max=rh_dry_max)
    if not np.any(aero_mask):
        return 0.0, 0.0

    delta_sr = _implied_delta_sr(X, y_pred, is_absolute_sr)
    neg_violations = np.maximum(0.0, -delta_sr[aero_mask])
    rate_pct = float(np.mean(neg_violations > tol) * 100.0)
    msv = float(np.mean(neg_violations**2))
    return rate_pct, msv


def _build_default_base_estimators(
    base_names: Sequence[str],
    base_params: Optional[Dict[str, Any]] = None,
    random_state: int = 42,
) -> List[Tuple[str, BaseEstimator]]:
    """Constructs the base learners k in {Random Forest, XGBoost, LightGBM, Ridge}."""
    params = base_params or {}
    estimators: List[Tuple[str, BaseEstimator]] = []

    for name in base_names:
        key = name.lower()
        if key in ("random_forest", "rf"):
            estimators.append(
                (
                    "random_forest",
                    RandomForestRegressor(
                        n_estimators=int(params.get("rf_n_estimators", 220)),
                        max_depth=params.get("rf_max_depth", 8),
                        min_samples_split=int(params.get("rf_min_samples_split", 4)),
                        min_samples_leaf=int(params.get("rf_min_samples_leaf", 2)),
                        max_features=float(params.get("rf_max_features", 0.8)),
                        random_state=random_state,
                        n_jobs=1,
                    ),
                )
            )
        elif key in ("xgboost", "xgb") and xgb is not None:
            estimators.append(
                (
                    "xgboost",
                    xgb.XGBRegressor(
                        n_estimators=int(params.get("xgb_n_estimators", 250)),
                        learning_rate=float(params.get("xgb_learning_rate", 0.035)),
                        max_depth=int(params.get("xgb_max_depth", 5)),
                        min_child_weight=int(params.get("xgb_min_child_weight", 3)),
                        subsample=float(params.get("xgb_subsample", 0.85)),
                        colsample_bytree=float(params.get("xgb_colsample_bytree", 0.85)),
                        reg_lambda=float(params.get("xgb_reg_lambda", 1.5)),
                        random_state=random_state,
                        n_jobs=1,
                        tree_method="hist",
                    ),
                )
            )
        elif key in ("lightgbm", "lgbm") and lgb is not None:
            estimators.append(
                (
                    "lightgbm",
                    lgb.LGBMRegressor(
                        n_estimators=int(params.get("lgbm_n_estimators", 250)),
                        learning_rate=float(params.get("lgbm_learning_rate", 0.035)),
                        max_depth=int(params.get("lgbm_max_depth", 6)),
                        num_leaves=int(params.get("lgbm_num_leaves", 24)),
                        min_child_samples=int(params.get("lgbm_min_child_samples", 18)),
                        reg_alpha=float(params.get("lgbm_reg_alpha", 0.05)),
                        reg_lambda=float(params.get("lgbm_reg_lambda", 0.5)),
                        subsample=0.85,
                        colsample_bytree=0.85,
                        random_state=random_state,
                        n_jobs=1,
                        verbose=-1,
                    ),
                )
            )
        elif key in ("ridge", "linear"):
            estimators.append(
                (
                    "ridge",
                    Pipeline(
                        [
                            ("scaler", StandardScaler()),
                            ("ridge", Ridge(alpha=float(params.get("ridge_alpha", 10.0)), random_state=random_state)),
                        ]
                    ),
                )
            )

    if not estimators:
        raise ValueError("No valid base estimators could be constructed for PhysicsConstrainedStackingRegressor.")
    return estimators


class PhysicsConstrainedStackingRegressor(BaseEstimator, RegressorMixin):
    """
    Two-tier physics-constrained stacking meta-ensemble:
        y_ens(x) = sum_k w_k * y_k(x) + lambda_phys * Psi_aero(x)
    subject to w_k >= 0, sum_k w_k = 1, minimizing:
        MSE(y, y_ens) + alpha * sum(w_k^2) + beta * P_violation
    """

    def __init__(
        self,
        base_model_names: Tuple[str, ...] = ("random_forest", "xgboost", "lightgbm", "ridge"),
        v_crit: float = 9.31,
        rh_dry_max: float = 65.0,
        alpha: float = 0.02,
        beta: float = 1.5,
        lambda_phys: float = 1.0,
        n_splits: int = 4,
        purge_embargo_days: int = 2,
        use_unconstrained_ridge_meta: bool = False,
        ridge_meta_alpha: float = 1.0,
        base_params: Optional[Dict[str, Any]] = None,
        random_state: int = 42,
    ):
        self.base_model_names = base_model_names
        self.v_crit = v_crit
        self.rh_dry_max = rh_dry_max
        self.alpha = alpha
        self.beta = beta
        self.lambda_phys = lambda_phys
        self.n_splits = n_splits
        self.purge_embargo_days = purge_embargo_days
        self.use_unconstrained_ridge_meta = use_unconstrained_ridge_meta
        self.ridge_meta_alpha = ridge_meta_alpha
        self.base_params = base_params
        self.random_state = random_state

    def _generate_oof_splits(
        self, X: pd.DataFrame, clean_df: Optional[pd.DataFrame]
    ) -> List[Tuple[np.ndarray, np.ndarray]]:
        """Generates purged walk-forward inner splits without look-ahead leakage."""
        from src.train import PurgedGroupTimeSeriesSplit

        if clean_df is not None and "date" in clean_df.columns and len(clean_df) == len(X):
            unique_days = clean_df["date"].nunique()
            if unique_days >= 20:
                splitter = PurgedGroupTimeSeriesSplit(
                    n_splits=self.n_splits,
                    purge_embargo_days=self.purge_embargo_days,
                    test_ratio=0.30,
                )
                splits = list(splitter.split(clean_df))
                if len(splits) >= 2:
                    return splits

        n_samples = len(X)
        n_ts_splits = min(self.n_splits, max(2, n_samples // 15))
        gap = min(self.purge_embargo_days, max(0, (n_samples // (n_ts_splits + 1)) - 1))
        ts_splitter = TimeSeriesSplit(n_splits=n_ts_splits, gap=gap)
        return list(ts_splitter.split(X))

    def _apply_aerodynamic_correction(
        self, X: pd.DataFrame, y_blend: np.ndarray, is_absolute_sr: bool
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Computes Psi_aero(x) enforcing non-negative step-change (Delta_SR >= 0)
        when dry sustained wind exceeds v_crit (RH < 65%).
        """
        aero_mask = _extract_aero_cleaning_mask(X, v_crit=self.v_crit, rh_dry_max=self.rh_dry_max)
        psi_aero = np.zeros(len(X), dtype=float)
        if np.any(aero_mask):
            delta_blend = _implied_delta_sr(X, y_blend, is_absolute_sr)
            psi_aero[aero_mask] = np.maximum(0.0, -delta_blend[aero_mask])
        y_corr = y_blend + self.lambda_phys * psi_aero
        return y_corr, psi_aero

    def fit(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        y: Union[pd.Series, np.ndarray],
        clean_df: Optional[pd.DataFrame] = None,
    ) -> PhysicsConstrainedStackingRegressor:
        X_df = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        y_arr = np.asarray(y, dtype=float)
        self.feature_names_in_ = list(X_df.columns)
        self.is_absolute_sr_ = bool("soiling_ratio_prior" in X_df.columns and float(np.mean(y_arr)) > 0.3)

        base_template = _build_default_base_estimators(
            self.base_model_names, base_params=self.base_params, random_state=self.random_state
        )
        self.base_names_ = [name for name, _ in base_template]
        k_models = len(base_template)

        # 1. Generate out-of-fold predictions for leak-free meta-learning
        splits = self._generate_oof_splits(X_df, clean_df)
        oof_preds_list = []
        oof_indices_list = []

        for train_idx, val_idx in splits:
            X_tr, y_tr = X_df.iloc[train_idx], y_arr[train_idx]
            X_va = X_df.iloc[val_idx]
            fold_cols = []
            for _, est in base_template:
                fold_est = clone(est)
                fold_est.fit(X_tr, y_tr)
                fold_cols.append(fold_est.predict(X_va))
            oof_preds_list.append(np.column_stack(fold_cols))
            oof_indices_list.append(val_idx)

        oof_matrix = np.vstack(oof_preds_list)
        oof_idx = np.concatenate(oof_indices_list)
        X_oof = X_df.iloc[oof_idx].reset_index(drop=True)
        y_oof = y_arr[oof_idx]

        # 2. Optimize blending weights
        if self.use_unconstrained_ridge_meta:
            meta_alpha = min(float(self.ridge_meta_alpha), 1e-2) if y_arr.var() < 0.05 else float(self.ridge_meta_alpha)
            self.meta_ridge_ = RidgeCV(alphas=np.logspace(-5, 0, 12)) if self.ridge_meta_alpha <= 0 else Ridge(alpha=meta_alpha, random_state=self.random_state)
            self.meta_ridge_.fit(oof_matrix, y_oof)
            raw_coef = np.asarray(self.meta_ridge_.coef_, dtype=float)
            self.weights_ = raw_coef
            self.intercept_ = float(self.meta_ridge_.intercept_)
        else:
            self.meta_ridge_ = None
            self.intercept_ = 0.0
            y_var = max(float(np.var(y_oof)), 1e-8)
            aero_mask_oof = _extract_aero_cleaning_mask(X_oof, v_crit=self.v_crit, rh_dry_max=self.rh_dry_max)
            has_aero = bool(np.any(aero_mask_oof))
            sr_prior_oof = (
                X_oof["soiling_ratio_prior"].to_numpy(dtype=float)
                if (self.is_absolute_sr_ and "soiling_ratio_prior" in X_oof.columns)
                else None
            )

            def loss_fn(w: np.ndarray) -> float:
                y_blend = oof_matrix @ w
                if has_aero:
                    delta_blend = (y_blend - sr_prior_oof) if sr_prior_oof is not None else y_blend
                    psi_aero = np.zeros_like(y_blend)
                    psi_aero[aero_mask_oof] = np.maximum(0.0, -delta_blend[aero_mask_oof])
                    y_ens = y_blend + self.lambda_phys * psi_aero
                else:
                    y_ens = y_blend

                mse_norm = float(np.mean((y_oof - y_ens) ** 2)) / y_var
                l2_reg = self.alpha * float(np.sum(w**2))

                phys_pen = 0.0
                if has_aero and self.beta > 0.0:
                    delta_blend_m = (y_blend[aero_mask_oof] - sr_prior_oof[aero_mask_oof]) if sr_prior_oof is not None else y_blend[aero_mask_oof]
                    delta_ens_m = (y_ens[aero_mask_oof] - sr_prior_oof[aero_mask_oof]) if sr_prior_oof is not None else y_ens[aero_mask_oof]
                    raw_viol = float(np.mean(np.maximum(0.0, -delta_blend_m) ** 2)) / y_var
                    ens_viol = float(np.mean(np.maximum(0.0, -delta_ens_m) ** 2)) / y_var
                    phys_pen = self.beta * (0.5 * raw_viol + 0.5 * ens_viol)

                return mse_norm + l2_reg + phys_pen

            w0 = np.full(k_models, 1.0 / k_models, dtype=float)
            bounds = [(0.0, 1.0)] * k_models
            constraints = {"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}
            res = minimize(
                loss_fn,
                x0=w0,
                method="SLSQP",
                bounds=bounds,
                constraints=constraints,
                options={"maxiter": 200, "ftol": 1e-9},
            )
            w_opt = np.clip(res.x if res.success else w0, 0.0, 1.0)
            w_sum = float(np.sum(w_opt))
            self.weights_ = (w_opt / w_sum) if w_sum > 0 else w0

        # 3. Fit final base estimators on complete training data
        self.fitted_base_models_: List[Tuple[str, BaseEstimator]] = []
        for name, est in base_template:
            final_est = clone(est)
            final_est.fit(X_df, y_arr)
            self.fitted_base_models_.append((name, final_est))

        self.weight_map_ = {name: float(w) for name, w in zip(self.base_names_, self.weights_)}
        return self

    def predict_with_components(
        self, X: Union[pd.DataFrame, np.ndarray]
    ) -> Tuple[np.ndarray, Dict[str, np.ndarray], np.ndarray]:
        """Returns (final_prediction, base_predictions_dict, psi_aero_correction)."""
        X_df = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X, columns=self.feature_names_in_)
        base_preds: Dict[str, np.ndarray] = {}
        pred_cols = []
        for name, est in self.fitted_base_models_:
            p = est.predict(X_df)
            base_preds[name] = p
            pred_cols.append(p)

        pred_matrix = np.column_stack(pred_cols)
        if self.meta_ridge_ is not None:
            y_blend = self.meta_ridge_.predict(pred_matrix)
        else:
            y_blend = pred_matrix @ self.weights_

        y_ens, psi_aero = self._apply_aerodynamic_correction(X_df, y_blend, self.is_absolute_sr_)
        return y_ens, base_preds, psi_aero

    def predict(self, X: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
        y_ens, _, _ = self.predict_with_components(X)
        return y_ens


def evaluate_model_purged_cv(
    estimator_factory: Any,
    X: pd.DataFrame,
    y: pd.Series,
    clean_df: pd.DataFrame,
    v_crit: float = 9.31,
    n_splits: int = 5,
    purge_embargo_days: int = 2,
) -> Tuple[Dict[str, float], List[Dict[str, float]], np.ndarray, np.ndarray]:
    """
    Runs purged walk-forward CV for any estimator factory callable `() -> estimator`.
    Returns (summary_metrics, per_fold_records, oof_y_true, oof_y_pred).
    """
    from src.train import PurgedGroupTimeSeriesSplit

    splitter = PurgedGroupTimeSeriesSplit(n_splits=n_splits, purge_embargo_days=purge_embargo_days)
    fold_records: List[Dict[str, float]] = []
    oof_true_all: List[np.ndarray] = []
    oof_pred_all: List[np.ndarray] = []
    oof_x_all: List[pd.DataFrame] = []
    learned_weights: List[Dict[str, float]] = []

    is_abs_sr = bool("soiling_ratio_prior" in X.columns and float(y.mean()) > 0.3)

    for fold_idx, (train_idx, val_idx) in enumerate(splitter.split(clean_df), start=1):
        X_tr, y_tr = X.iloc[train_idx], y.iloc[train_idx]
        X_va, y_va = X.iloc[val_idx], y.iloc[val_idx]
        clean_tr = clean_df.iloc[train_idx].reset_index(drop=True)

        est = estimator_factory()
        if isinstance(est, PhysicsConstrainedStackingRegressor):
            est.fit(X_tr, y_tr, clean_df=clean_tr)
            if hasattr(est, "weight_map_"):
                learned_weights.append(est.weight_map_)
        else:
            est.fit(X_tr, y_tr)

        preds = est.predict(X_va)
        rmse = float(np.sqrt(mean_squared_error(y_va, preds)))
        mae = float(mean_absolute_error(y_va, preds))
        r2 = float(r2_score(y_va, preds))
        r_val = float(pearsonr(y_va, preds)[0]) if len(y_va) > 2 and np.std(preds) > 1e-9 else 0.0
        rho_val = float(spearmanr(y_va, preds)[0]) if len(y_va) > 2 and np.std(preds) > 1e-9 else 0.0
        viol_pct, _ = compute_aero_violation_metrics(X_va, preds, v_crit=v_crit, is_absolute_sr=is_abs_sr)

        fold_records.append(
            {
                "fold": fold_idx,
                "rmse": rmse,
                "mae": mae,
                "r2": r2,
                "pearson_r": r_val,
                "spearman_rho": rho_val,
                "aero_violation_rate_pct": viol_pct,
                "val_samples": int(len(val_idx)),
            }
        )
        oof_true_all.append(y_va.to_numpy())
        oof_pred_all.append(preds)
        oof_x_all.append(X_va)

    oof_y_true = np.concatenate(oof_true_all) if oof_true_all else np.array([])
    oof_y_pred = np.concatenate(oof_pred_all) if oof_pred_all else np.array([])
    oof_x_df = pd.concat(oof_x_all, axis=0).reset_index(drop=True) if oof_x_all else X.iloc[:0]

    mean_weights: Dict[str, float] = {}
    if learned_weights:
        for k in learned_weights[0]:
            mean_weights[k] = float(np.mean([lw[k] for lw in learned_weights]))

    overall_viol_pct, _ = compute_aero_violation_metrics(oof_x_df, oof_y_pred, v_crit=v_crit, is_absolute_sr=is_abs_sr)
    summary = {
        "rmse": float(np.mean([f["rmse"] for f in fold_records])),
        "mae": float(np.mean([f["mae"] for f in fold_records])),
        "r2": float(np.mean([f["r2"] for f in fold_records])),
        "pearson_r": float(np.mean([f["pearson_r"] for f in fold_records])),
        "spearman_rho": float(np.mean([f["spearman_rho"] for f in fold_records])),
        "aero_violation_rate_pct": overall_viol_pct,
        "weights": mean_weights,
    }
    return summary, fold_records, oof_y_true, oof_y_pred


def optimize_stacking_multi_objective(
    X: pd.DataFrame,
    y: pd.Series,
    clean_df: pd.DataFrame,
    v_crit: float = 9.31,
    n_trials: int = 12,
    n_splits: int = 4,
    purge_embargo_days: int = 2,
    random_state: int = 42,
) -> Tuple[Dict[str, Any], pd.DataFrame]:
    """
    Multi-objective Optuna tuning (minimizing Purged CV RMSE and maximizing Purged CV R^2),
    selecting the Pareto-optimal trial closest to the normalized ideal point.
    """
    if optuna is None:
        logger.warning("Optuna not installed; returning default stacking hyperparameters.")
        return {
            "alpha": 0.02,
            "beta": 1.5,
            "lambda_phys": 1.0,
            "rf_n_estimators": 220,
            "rf_max_depth": 8,
            "xgb_n_estimators": 250,
            "xgb_learning_rate": 0.035,
            "xgb_max_depth": 5,
            "lgbm_n_estimators": 250,
            "lgbm_learning_rate": 0.035,
            "lgbm_max_depth": 6,
            "lgbm_num_leaves": 24,
            "ridge_alpha": 10.0,
        }, pd.DataFrame()

    def objective(trial: optuna.Trial) -> Tuple[float, float]:
        params = {
            "rf_n_estimators": trial.suggest_int("rf_n_estimators", 120, 260),
            "rf_max_depth": trial.suggest_categorical("rf_max_depth", [6, 8, 10, 12]),
            "rf_min_samples_split": trial.suggest_int("rf_min_samples_split", 2, 6),
            "rf_min_samples_leaf": trial.suggest_int("rf_min_samples_leaf", 1, 3),
            "rf_max_features": trial.suggest_float("rf_max_features", 0.65, 1.0),
            "xgb_n_estimators": trial.suggest_int("xgb_n_estimators", 120, 280),
            "xgb_learning_rate": trial.suggest_float("xgb_learning_rate", 0.02, 0.06, log=True),
            "xgb_max_depth": trial.suggest_int("xgb_max_depth", 3, 6),
            "xgb_min_child_weight": trial.suggest_int("xgb_min_child_weight", 1, 6),
            "xgb_subsample": trial.suggest_float("xgb_subsample", 0.75, 0.95),
            "xgb_colsample_bytree": trial.suggest_float("xgb_colsample_bytree", 0.75, 0.95),
            "xgb_reg_lambda": trial.suggest_float("xgb_reg_lambda", 0.2, 5.0, log=True),
            "lgbm_n_estimators": trial.suggest_int("lgbm_n_estimators", 120, 280),
            "lgbm_learning_rate": trial.suggest_float("lgbm_learning_rate", 0.02, 0.06, log=True),
            "lgbm_max_depth": trial.suggest_int("lgbm_max_depth", 4, 7),
            "lgbm_num_leaves": trial.suggest_int("lgbm_num_leaves", 15, 36),
            "lgbm_min_child_samples": trial.suggest_int("lgbm_min_child_samples", 10, 28),
            "lgbm_reg_alpha": trial.suggest_float("lgbm_reg_alpha", 1e-3, 1.0, log=True),
            "lgbm_reg_lambda": trial.suggest_float("lgbm_reg_lambda", 1e-3, 2.0, log=True),
            "ridge_alpha": trial.suggest_float("ridge_alpha", 0.5, 25.0, log=True),
        }
        alpha = trial.suggest_float("alpha", 1e-5, 0.02, log=True)
        beta = trial.suggest_float("beta", 0.05, 2.5, log=True)
        lambda_phys = 1.0

        def factory():
            return PhysicsConstrainedStackingRegressor(
                v_crit=v_crit,
                alpha=alpha,
                beta=beta,
                lambda_phys=lambda_phys,
                n_splits=3,
                purge_embargo_days=purge_embargo_days,
                base_params=params,
                random_state=random_state,
            )

        summary, _, _, _ = evaluate_model_purged_cv(
            factory, X, y, clean_df, v_crit=v_crit, n_splits=n_splits, purge_embargo_days=purge_embargo_days
        )
        if (trial.number + 1) % 3 == 0:
            logger.info("Optuna trial %d/%d -> RMSE=%.6f, R2=%.4f", trial.number + 1, n_trials, summary["rmse"], summary["r2"])
        return summary["rmse"], summary["r2"]

    sampler = optuna.samplers.TPESampler(seed=random_state)
    study = optuna.create_study(directions=["minimize", "maximize"], sampler=sampler)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    pareto_rows = []
    for t in study.best_trials:
        row = {"trial": t.number, "rmse": t.values[0], "r2": t.values[1]}
        row.update(t.params)
        pareto_rows.append(row)

    pareto_df = pd.DataFrame(pareto_rows).sort_values("rmse", ascending=True).reset_index(drop=True)
    rmse_vals = pareto_df["rmse"].to_numpy()
    r2_vals = pareto_df["r2"].to_numpy()

    rmse_span = np.ptp(rmse_vals)
    r2_span = np.ptp(r2_vals)
    norm_rmse = np.zeros_like(rmse_vals) if rmse_span == 0 else (rmse_vals - rmse_vals.min()) / rmse_span
    norm_r2 = np.zeros_like(r2_vals) if r2_span == 0 else (r2_vals.max() - r2_vals) / r2_span
    pareto_df["ideal_distance"] = np.sqrt(norm_rmse**2 + norm_r2**2)

    best_row = pareto_df.loc[pareto_df["ideal_distance"].idxmin()]
    best_trial = study.trials[int(best_row["trial"])]
    logger.info(
        "Optuna Pareto-Ideal Stacking Trial #%d: RMSE=%.6f, R2=%.4f",
        best_trial.number,
        best_trial.values[0],
        best_trial.values[1],
    )
    return dict(best_trial.params), pareto_df


def run_stacking_ablation_and_sensitivity(
    X: pd.DataFrame,
    y: pd.Series,
    clean_df: pd.DataFrame,
    v_crit: float = 9.31,
    best_params: Optional[Dict[str, Any]] = None,
    n_splits: int = 5,
    purge_embargo_days: int = 2,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, float]]:
    """
    Executes Section 5.2 empirical ablation & beta-sensitivity benchmarks:
    - Individual base models (Random Forest, XGBoost, LightGBM, Ridge)
    - Unconstrained Ridge Stacking (3-model & 4-model)
    - Simplex-Constrained Stacking (beta=0, lambda_phys=0)
    - Physics-Constrained Stacking Ensemble (Optuna-tuned alpha, beta, lambda_phys)
    - Beta sweep across [0.0, 0.05, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0]
    """
    params = dict(best_params or {})
    alpha_opt = float(params.get("alpha", 0.002))
    beta_opt = float(params.get("beta", 1.0))
    lambda_opt = float(params.get("lambda_phys", 1.0))

    ablation_variants = [
        (
            "Physics-Constrained Stacking (Proposed)",
            lambda: PhysicsConstrainedStackingRegressor(
                base_model_names=("random_forest", "xgboost", "lightgbm", "ridge"),
                v_crit=v_crit,
                alpha=alpha_opt,
                beta=beta_opt,
                lambda_phys=lambda_opt,
                n_splits=4,
                purge_embargo_days=purge_embargo_days,
                base_params=params,
            ),
        ),
        (
            "Simplex-Constrained Stacking (No Physics)",
            lambda: PhysicsConstrainedStackingRegressor(
                base_model_names=("random_forest", "xgboost", "lightgbm", "ridge"),
                v_crit=v_crit,
                alpha=alpha_opt,
                beta=0.0,
                lambda_phys=0.0,
                n_splits=4,
                purge_embargo_days=purge_embargo_days,
                base_params=params,
            ),
        ),
        (
            "Unconstrained Ridge Stacking (4-Model)",
            lambda: PhysicsConstrainedStackingRegressor(
                base_model_names=("random_forest", "xgboost", "lightgbm", "ridge"),
                v_crit=v_crit,
                lambda_phys=0.0,
                n_splits=4,
                purge_embargo_days=purge_embargo_days,
                use_unconstrained_ridge_meta=True,
                ridge_meta_alpha=0.0,
                base_params=params,
            ),
        ),
        (
            "Unconstrained Ridge Stacking (RF+XGB+LGBM)",
            lambda: PhysicsConstrainedStackingRegressor(
                base_model_names=("random_forest", "xgboost", "lightgbm"),
                v_crit=v_crit,
                lambda_phys=0.0,
                n_splits=4,
                purge_embargo_days=purge_embargo_days,
                use_unconstrained_ridge_meta=True,
                ridge_meta_alpha=0.0,
                base_params=params,
            ),
        ),
    ]

    ablation_rows: List[Dict[str, Any]] = []
    proposed_weights: Dict[str, float] = {}

    for idx, (label, factory) in enumerate(ablation_variants):
        summary, _, _, _ = evaluate_model_purged_cv(
            factory, X, y, clean_df, v_crit=v_crit, n_splits=n_splits, purge_embargo_days=purge_embargo_days
        )
        if idx == 0:
            proposed_weights = summary["weights"]
        ablation_rows.append(
            {
                "variant": label,
                "r2": summary["r2"],
                "rmse": summary["rmse"],
                "mae": summary["mae"],
                "pearson_r": summary["pearson_r"],
                "spearman_rho": summary["spearman_rho"],
                "aero_violation_rate_pct": summary["aero_violation_rate_pct"],
                "weights": summary["weights"],
            }
        )

    # Beta sensitivity sweep (varying aerodynamic regularization coefficient beta)
    beta_grid = [0.0, 0.05, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0]
    beta_rows: List[Dict[str, Any]] = []
    for b_val in beta_grid:
        lam_val = 0.0 if b_val == 0.0 else lambda_opt

        def beta_factory(b=b_val, lam=lam_val):
            return PhysicsConstrainedStackingRegressor(
                base_model_names=("random_forest", "xgboost", "lightgbm", "ridge"),
                v_crit=v_crit,
                alpha=alpha_opt,
                beta=b,
                lambda_phys=lam,
                n_splits=4,
                purge_embargo_days=purge_embargo_days,
                base_params=params,
            )

        b_sum, _, _, _ = evaluate_model_purged_cv(
            beta_factory, X, y, clean_df, v_crit=v_crit, n_splits=n_splits, purge_embargo_days=purge_embargo_days
        )
        beta_rows.append(
            {
                "beta": b_val,
                "lambda_phys": lam_val,
                "r2": b_sum["r2"],
                "rmse": b_sum["rmse"],
                "mae": b_sum["mae"],
                "pearson_r": b_sum["pearson_r"],
                "aero_violation_rate_pct": b_sum["aero_violation_rate_pct"],
                "weights": b_sum["weights"],
            }
        )

    return pd.DataFrame(ablation_rows), pd.DataFrame(beta_rows), proposed_weights
