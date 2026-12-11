"""
Unit Tests for Physics-Constrained Stacking Ensemble & XAI Integration.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.stacking_ensemble import (
    PhysicsConstrainedStackingRegressor,
    compute_aero_violation_metrics,
)
from src.xai_engine import XAIEngine


def _make_synthetic_daily_cohort(n_days: int = 80, seed: int = 42):
    rng = np.random.RandomState(seed)
    dates = pd.date_range("2023-01-01", periods=n_days, freq="1D").date
    wind_peak = rng.uniform(2.0, 12.5, size=n_days)
    rh_mean = rng.uniform(20.0, 85.0, size=n_days)
    pm10_mean = rng.uniform(30.0, 300.0, size=n_days)
    dew_deficit = rng.uniform(0.5, 10.0, size=n_days)
    rainfall_sum = np.where(rng.uniform(0, 1, size=n_days) > 0.92, 4.0, 0.0)
    sr_prior = np.clip(0.95 + rng.normal(0, 0.02, size=n_days), 0.75, 0.99)

    aero_clean = (wind_peak >= 9.0) & (rh_mean < 65.0) & (rainfall_sum <= 0.2)
    delta_sr = (
        -0.0001 * (pm10_mean / 50.0)
        + np.where(aero_clean, 0.002 * (wind_peak - 9.0), 0.0)
        + np.where(dew_deficit < 2.0, -0.0015, 0.0)
        + rng.normal(0, 0.0003, size=n_days)
    )
    sr_daily = np.clip(sr_prior + delta_sr, 0.60, 1.0)

    df = pd.DataFrame(
        {
            "date": dates,
            "soiling_ratio_prior": sr_prior,
            "wind_speed_peak": wind_peak,
            "relative_humidity_mean": rh_mean,
            "pm10_mean": pm10_mean,
            "dew_deficit_mean": dew_deficit,
            "rainfall_sum": rainfall_sum,
            "soiling_ratio_daily": sr_daily,
            "delta_soiling_ratio_daily": delta_sr,
        }
    )
    feature_cols = [
        "soiling_ratio_prior",
        "wind_speed_peak",
        "relative_humidity_mean",
        "pm10_mean",
        "dew_deficit_mean",
        "rainfall_sum",
    ]
    return df, feature_cols


class TestPhysicsConstrainedStacking:
    def test_simplex_weights_and_aerodynamic_constraint_delta_target(self):
        df, feature_cols = _make_synthetic_daily_cohort(n_days=90)
        X = df[feature_cols]
        y = df["delta_soiling_ratio_daily"]

        model = PhysicsConstrainedStackingRegressor(
            base_model_names=("random_forest", "xgboost", "lightgbm", "ridge"),
            v_crit=9.0,
            alpha=0.02,
            beta=2.0,
            lambda_phys=1.0,
            n_splits=4,
            purge_embargo_days=2,
        )
        model.fit(X, y, clean_df=df)

        # 1. Simplex constraint: w_k >= 0 and sum(w_k) == 1
        assert np.all(model.weights_ >= -1e-9)
        assert np.isclose(np.sum(model.weights_), 1.0, atol=1e-5)

        # 2. Zero aerodynamic violations on dry high-wind windows when lambda_phys=1.0
        preds = model.predict(X)
        viol_rate, msv = compute_aero_violation_metrics(X, preds, v_crit=9.0, is_absolute_sr=False)
        assert viol_rate == 0.0
        assert msv == 0.0

    def test_absolute_sr_target_and_unconstrained_ridge_mode(self):
        df, feature_cols = _make_synthetic_daily_cohort(n_days=80)
        X = df[feature_cols]
        y = df["soiling_ratio_daily"]

        phys_model = PhysicsConstrainedStackingRegressor(
            v_crit=9.0, alpha=0.02, beta=1.5, lambda_phys=1.0, n_splits=4
        )
        phys_model.fit(X, y, clean_df=df)
        preds = phys_model.predict(X)
        viol_rate, _ = compute_aero_violation_metrics(X, preds, v_crit=9.0, is_absolute_sr=True)
        assert viol_rate == 0.0

        ridge_stack = PhysicsConstrainedStackingRegressor(
            base_model_names=("random_forest", "xgboost", "lightgbm"),
            v_crit=9.0,
            lambda_phys=0.0,
            n_splits=4,
            use_unconstrained_ridge_meta=True,
        )
        ridge_stack.fit(X, y, clean_df=df)
        ridge_preds = ridge_stack.predict(X)
        assert ridge_preds.shape == (len(X),)
        assert np.all(np.isfinite(ridge_preds))

    def test_xai_engine_compatibility_with_stacking_ensemble(self, tmp_path):
        df, feature_cols = _make_synthetic_daily_cohort(n_days=75)
        X = df[feature_cols]
        y = df["soiling_ratio_daily"]

        model = PhysicsConstrainedStackingRegressor(
            base_model_names=("random_forest", "xgboost", "lightgbm", "ridge"),
            v_crit=9.0,
            n_splits=3,
        )
        model.fit(X, y, clean_df=df)

        xai = XAIEngine(model=model, feature_names=feature_cols, output_dirs=[tmp_path])
        shap_vals = xai.compute_shap_values(X, max_samples=40)
        inter_vals = xai.compute_interaction_values(X, max_samples=20)

        assert shap_vals.shape == (40, len(feature_cols))
        assert inter_vals.shape == (20, len(feature_cols), len(feature_cols))
        assert np.all(np.isfinite(shap_vals))
        assert np.all(np.isfinite(inter_vals))
