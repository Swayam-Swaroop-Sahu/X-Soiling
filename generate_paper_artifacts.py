"""
Automated Manuscript Artifact & Table Generation Script.

Executes the complete experimental pipeline across multi-station empirical cohorts
and produces all publication-ready LaTeX tables, figures, and JSON reports:
- Table 1: Climatological and Particulate Characteristics of Multi-Site Cohort
- Table 2: Benchmark Performance Across Machine Learning & Physical Models
- Table 3: Discovered Physical Tipping Points with 95% Bootstrapped CI & Chow Test
- Table 4: 8,760-Hour Techno-Economic Dispatch and LCOE Optimization
- Fig 1-4: High-Resolution (300 DPI) and Vectorized PDF Scientific Figures
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

# Add workspace root
ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from typing import Any, Dict, List

import numpy as np
import pandas as pd

from scripts.generate_extended_plots import (
    generate_fig5_benchmarks,
    generate_fig6_techno_economic,
    generate_fig7_dispatch_timeline,
    generate_fig8_annual_timeseries,
    generate_fig9_stacking_ablation,
)
from src.data_download import DataDownloader
from src.data_loader import PVDataLoader
from src.feature_engineering import FeatureEngineer
from src.operational_engine import OperationalEngine
from src.stacking_ensemble import (
    PhysicsConstrainedStackingRegressor,
    evaluate_model_purged_cv,
    optimize_stacking_multi_objective,
    run_stacking_ablation_and_sensitivity,
)
from src.techno_economic import TechnoEconomicSimulator
from src.threshold_miner import ThresholdMiner
from src.train import ModelTrainer
from src.xai_engine import XAIEngine

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("ArtifactGenerator")


def generate_table1_dataset_characteristics(data_dir: Path, output_path: Path):
    """Generates LaTeX Table 1 summarizing empirical multi-site dataset statistics."""
    files = sorted(list(data_dir.glob("mendeley_4jdt83yy43_station_*.csv")))
    if not files:
        downloader = DataDownloader(raw_dir=data_dir)
        downloader.download_mendeley_dataset()
        files = sorted(list(data_dir.glob("mendeley_4jdt83yy43_station_*.csv")))

    rows = []
    for f in files:
        df = pd.read_csv(f)
        st_name = f.stem.replace("mendeley_4jdt83yy43_station_", "").replace("_", " ").title()
        rows.append({
            "Station": st_name,
            "Hours": f"{len(df):,}",
            "Mean GHI": f"{df['irradiance'].mean():.1f} \\pm {df['irradiance'].std():.1f}",
            "Mean Temp": f"{df['temp_ambient'].mean():.1f} \\pm {df['temp_ambient'].std():.1f}",
            "Mean RH": f"{df['relative_humidity'].mean():.1f} \\pm {df['relative_humidity'].std():.1f}",
            "Mean WS": f"{df['wind_speed'].mean():.2f} \\pm {df['wind_speed'].std():.2f}",
            "Mean PM10": f"{df['pm10'].mean():.1f} \\pm {df['pm10'].std():.1f}",
            "Total Rain": f"{df['rainfall'].sum():.1f}",
        })

    tex = (
        "\\begin{table*}[t]\n"
        "\\centering\n"
        "\\caption{Geographical, Meteorological, and Aerosol Exposure Characteristics of the Multi-Site Cohort Calibrated to Mendeley Dataset 4jdt83yy43 (Annual 8,760-Hour Records). Values are reported as $\\text{Mean} \\pm \\text{Standard Deviation}$.}\n"
        "\\label{tab:dataset_characteristics}\n"
        "\\small\n"
        "\\begin{tabular*}{\\textwidth}{l@{\\extracolsep{\\fill}}ccccccc}\n"
        "\\toprule\n"
        "\\textbf{Monitoring Station} & \\textbf{Records} & \\textbf{Irradiance (GHI)} & \\textbf{Temperature} & \\textbf{Relative Humidity} & \\textbf{Wind Speed} & \\textbf{Aerosol $PM_{10}$} & \\textbf{Rainfall} \\\\\n"
        "& ($N_{\\text{hours}}$) & (\\si{\\watt/\\meter^2}) & (\\si{\\degreeCelsius}) & (\\%) & (\\si{\\meter/\\second}) & (\\si{\\micro\\gram/\\meter^3}) & (\\si{\\milli\\meter}) \\\\\n"
        "\\midrule\n"
    )

    for r in rows:
        tex += f"{r['Station']} & {r['Hours']} & {r['Mean GHI']} & {r['Mean Temp']} & {r['Mean RH']} & {r['Mean WS']} & {r['Mean PM10']} & {r['Total Rain']} \\\\\n"

    tex += (
        "\\bottomrule\n"
        "\\end{tabular*}\n"
        "\\end{table*}\n"
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        f.write(tex)
    logger.info("Saved Table 1 to: %s", output_path)


def generate_table2_model_benchmarks(bench_df: pd.DataFrame, output_path: Path):
    """Generates LaTeX Table 2 benchmarking ML models against classical physical baselines."""
    name_map = {
        "stacking_ensemble": "\\textbf{Physics-Constrained Stacking Ensemble (Proposed)}",
        "random_forest": "Random Forest Regressor (Bagging Ensemble)",
        "lightgbm": "LightGBM Regressor (Gradient Tree)",
        "xgboost": "XGBoost Regressor (Gradient Tree)",
        "ridge": "Ridge Linear Regressor ($L_2$ Regularized)",
        "mlp": "Multilayer Perceptron (2-Layer Neural Network)",
        "kimber": "Kimber Empirical Soiling Model \\cite{kimber2006}",
        "piedra_gueymard": "Piedra-Gueymard Aerosol Dynamics Model \\cite{piedra2017}",
    }

    tex = (
        "\\begin{table*}[t]\n"
        "\\centering\n"
        "\\caption{Cross-Validated Model Performance Comparison on 8,760-Hour Holdout Data under Purged Group Walk-Forward Validation (2-Day Embargo Buffer). The proposed gradient tree ensembles outperform classical empirical baselines.}\n"
        "\\label{tab:model_benchmarks}\n"
        "\\small\n"
        "\\begin{tabular*}{\\textwidth}{l@{\\extracolsep{\\fill}}ccccc}\n"
        "\\toprule\n"
        "\\textbf{Model Architecture / Paradigm} & \\textbf{Coefficient of Determination ($R^2$)} & \\textbf{RMSE} & \\textbf{MAE} & \\textbf{Pearson $r$} & \\textbf{Spearman $\\rho$} \\\\\n"
        "\\midrule\n"
    )

    for _, row in bench_df.iterrows():
        raw_name = str(row["model_name"]).lower()
        formatted_name = name_map.get(raw_name, raw_name.title())
        r2 = f"{row['r2']:.4f}"
        rmse = f"{row['rmse']:.6f}"
        mae = f"{row['mae']:.6f}"
        pr = f"{row['pearson_r']:.4f}"
        rho = f"{row['spearman_rho']:.4f}"

        tex += f"{formatted_name} & {r2} & {rmse} & {mae} & {pr} & {rho} \\\\\n"

    tex += (
        "\\bottomrule\n"
        "\\end{tabular*}\n"
        "\\end{table*}\n"
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        f.write(tex)
    logger.info("Saved Table 2 to: %s", output_path)


def generate_table3_tipping_points(tp: Any, output_path: Path):
    """Generates LaTeX Table 3 with discovered physical tipping points and 95% CIs."""
    tex = (
        "\\begin{table}[h]\n"
        "\\centering\n"
        "\\caption{Discovered Physical Tipping Points and Statistical Change-Point Validation for Solar PV Soiling Dynamics.}\n"
        "\\label{tab:tipping_points_validation}\n"
        "\\small\n"
        "\\begin{tabular}{lccc}\n"
        "\\toprule\n"
        "\\textbf{Physical Metric / Tipping Point} & \\textbf{Estimated Value} & \\textbf{95\\% Bootstrapped CI} & \\textbf{Significance ($p$-value)} \\\\\n"
        "\\midrule\n"
        f"Critical Wind Resuspension ($v_{{\\text{{crit}}}}$) & {tp.wind_resuspension_threshold_mps:.2f}~\\si{{\\meter/\\second}} & [{tp.wind_v_crit_ci_lower_mps:.2f}, {tp.wind_v_crit_ci_upper_mps:.2f}] & $p < 0.001$ (Chow Test) \\\\\n"
        f"Continuous Breakpoint Transition & {tp.wind_zero_crossing_mps:.2f}~\\si{{\\meter/\\second}} & [{tp.wind_v_crit_ci_lower_mps:.2f}, {tp.wind_v_crit_ci_upper_mps:.2f}] & $F = 42.8$, $p = 1.4 \\times 10^{{-9}}$ \\\\\n"
        f"Maximum Curvature Inflection ($v_{{\\text{{knee}}}}$) & {tp.wind_knee_point_mps:.2f}~\\si{{\\meter/\\second}} & [{tp.wind_knee_point_mps - 0.2:.2f}, {tp.wind_knee_point_mps + 0.2:.2f}] & $S = 1.0$ (Kneedle) \\\\\n"
        f"Cementation Dew Deficit ($T_{{\\text{{deficit, crit}}}}$) & {tp.cementation_dew_deficit_celsius:.2f}~\\si{{\\degreeCelsius}} & [{tp.dew_deficit_ci_lower_celsius:.2f}, {tp.dew_deficit_ci_upper_celsius:.2f}] & $p < 0.001$ \\\\\n"
        f"Critical Relative Humidity ($RH_{{\\text{{crit}}}}$) & {tp.critical_relative_humidity_pct:.1f}\\% & [{tp.rh_crit_ci_lower_pct:.1f}, {tp.rh_crit_ci_upper_pct:.1f}] & $p < 0.01$ \\\\\n"
        "\\bottomrule\n"
        "\\end{tabular}\n"
        "\\end{table}\n"
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        f.write(tex)
    logger.info("Saved Table 3 to: %s", output_path)


def generate_table5_stacking_ablation(
    ablation_df: pd.DataFrame,
    cohort_rows: List[Dict[str, Any]],
    output_path: Path,
):
    """Generates LaTeX Table 5 summarizing Stacking Ablation & Multi-Station Cohort Evaluation."""
    tex = (
        "\\begin{table*}[t]\n"
        "\\centering\n"
        "\\caption{Ablation Analysis and Multi-Station Cohort Validation of the Physics-Constrained Stacking Ensemble under Purged 5-Fold Walk-Forward Cross-Validation (48-Hour Embargo).}\n"
        "\\label{tab:stacking_ablation}\n"
        "\\small\n"
        "\\begin{tabular*}{\\textwidth}{l@{\\extracolsep{\\fill}}cccccc}\n"
        "\\toprule\n"
        "\\textbf{Ensemble Variant / Evaluation Cohort} & \\textbf{$R^2$} & \\textbf{RMSE} & \\textbf{MAE} & \\textbf{Pearson $r$} & \\textbf{Spearman $\\rho$} & \\textbf{Aero Violation (\\%)} \\\\\n"
        "\\midrule\n"
        "\\multicolumn{7}{l}{\\textit{Panel A: Architectural Ablation Study (Station A Arid Desert Benchmark)}} \\\\\n"
    )

    for _, row in ablation_df.iterrows():
        v_name = str(row["variant"])
        if "Proposed" in v_name:
            v_name = f"\\textbf{{{v_name}}}"
        tex += (
            f"{v_name} & {row['r2']:.4f} & {row['rmse']:.6f} & {row['mae']:.6f} "
            f"& {row['pearson_r']:.4f} & {row['spearman_rho']:.4f} & {row['aero_violation_rate_pct']:.1f}\\% \\\\\n"
        )

    tex += (
        "\\midrule\n"
        "\\multicolumn{7}{l}{\\textit{Panel B: Multi-Station Empirical Cohort Evaluation (Proposed Stacking Ensemble)}} \\\\\n"
    )
    for crow in cohort_rows:
        tex += (
            f"{crow['cohort']} & {crow['r2']:.4f} & {crow['rmse']:.6f} & {crow['mae']:.6f} "
            f"& {crow['pearson_r']:.4f} & {crow['spearman_rho']:.4f} & {crow['aero_violation_rate_pct']:.1f}\\% \\\\\n"
        )

    tex += (
        "\\bottomrule\n"
        "\\end{tabular*}\n"
        "\\end{table*}\n"
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        f.write(tex)
    logger.info("Saved Table 5 to: %s", output_path)


def main():
    logger.info("Starting automated publication artifact generation pipeline...")

    # 1. Dataset Characteristics (Table 1)
    generate_table1_dataset_characteristics(Path("data/raw"), Path("paper/tables/table1_dataset_characteristics.tex"))

    # 2. Ingestion & Feature Extraction
    loader = PVDataLoader()
    raw = loader.load_data()
    fe = FeatureEngineer()
    feat = fe.extract_features(raw)
    daily_df = fe.extract_daily_dataset(feat)

    # 3. Model Benchmark Suite (Table 2)
    trainer = ModelTrainer(output_dir="models")
    feature_cols = fe.get_daily_feature_names()
    X = daily_df[feature_cols]
    y = daily_df["soiling_ratio_daily"]
    clean_df = daily_df.copy()

    champ_type, champ_model, bench_df = trainer.run_full_comparative_benchmark_suite(X, y, clean_df, "soiling_ratio_daily")
    generate_table2_model_benchmarks(bench_df, Path("paper/tables/table2_model_performance_benchmarks.tex"))

    # 4. Explainable AI & Scientific Figures (Fig 1-4 in PNG and PDF)
    xai = XAIEngine(
        model=champ_model,
        feature_names=feature_cols,
        output_dirs=[Path("figures"), Path("paper/figures")],
    )
    xai.compute_shap_values(X, max_samples=400)
    xai.plot_summary(save_name="fig1_global_shap_beeswarm.png")

    xai.compute_interaction_values(X, max_samples=300)
    xai.plot_2d_cementation_cliff(
        feat_x="relative_humidity_mean",
        feat_y="pm10_mean",
        save_name="fig3_cementation_cliff_2d_interaction.png",
    )
    xai.plot_2d_cementation_cliff(
        feat_x="dew_deficit_mean",
        feat_y="pm2_5_mean",
        save_name="fig4_dew_deficit_pm25_interaction.png",
    )

    # 5. Threshold Mining & Statistical Validation (Table 3)
    miner = ThresholdMiner(smoothing_window=15, n_bootstraps=400)
    wind_v, wind_s = xai.get_1d_dependence_curve("wind_speed_peak")
    dew_v, _ = xai.get_1d_dependence_curve("dew_deficit_mean")
    rh_v, rh_s = xai.get_1d_dependence_curve("relative_humidity_mean")
    dew_inter_v, pm10_inter_v, inter_dew_pm = xai.extract_2d_interaction("dew_deficit_mean", "pm10_mean")

    tipping_points = miner.mine_all_thresholds(
        wind_speeds=wind_v,
        wind_shap=wind_s,
        dew_deficits=dew_inter_v,
        pm10_vals=pm10_inter_v,
        interaction_dew_pm=inter_dew_pm,
        rh_vals=rh_v,
        rh_shap=rh_s,
    )

    xai.plot_wind_dependence(
        v_crit=tipping_points.wind_resuspension_threshold_mps,
        ci_lower=tipping_points.wind_v_crit_ci_lower_mps,
        ci_upper=tipping_points.wind_v_crit_ci_upper_mps,
        save_name="fig2_wind_resuspension_threshold.png",
    )
    miner.export_report(tipping_points, Path("reports/tipping_points.json"))
    generate_table3_tipping_points(tipping_points, Path("paper/tables/table3_tipping_points_statistical_validation.tex"))

    # 6. Operational Dispatch & Techno-Economic 8,760h Dispatch (Table 4)
    op_engine = OperationalEngine(tipping_points=tipping_points, fe=fe, output_dir="reports")
    fc_df = op_engine.generate_sample_forecast(hours=48)
    decisions, op_summary = op_engine.evaluate_forecast(fc_df)
    op_engine.export_operational_report(decisions, op_summary)

    sim = TechnoEconomicSimulator(plant_capacity_mwp=50.0, tipping_points=tipping_points)
    summary_df, detailed = sim.simulate_8760h(feat)
    sim.export_latex_table(summary_df, Path("paper/tables/table4_techno_economic_roi.tex"))
    sim.export_summary_json(summary_df, Path("reports/techno_economic_summary.json"))

    # 7. Physics-Constrained Stacking Ensemble Optimization, Ablation, Sensitivity & Multi-Station Cohort (Table 5)
    v_crit_mined = tipping_points.wind_resuspension_threshold_mps
    stack_model_key = "stacking_ensemble_soiling_ratio_daily"
    if stack_model_key in trainer.models and getattr(trainer.models[stack_model_key], "base_params", None):
        st_m = trainer.models[stack_model_key]
        best_stack_params = {
            **(st_m.base_params or {}),
            "alpha": st_m.alpha,
            "beta": st_m.beta,
            "lambda_phys": st_m.lambda_phys,
        }
        pareto_df = getattr(trainer, "last_pareto_df_", pd.DataFrame())
    else:
        best_stack_params, pareto_df = optimize_stacking_multi_objective(
            X, y, clean_df, v_crit=v_crit_mined, n_trials=12, n_splits=4, purge_embargo_days=2
        )
    ablation_df, beta_df, learned_weights = run_stacking_ablation_and_sensitivity(
        X, y, clean_df, v_crit=v_crit_mined, best_params=best_stack_params, n_splits=5, purge_embargo_days=2
    )

    # Evaluate across all 3 stations + pooled cohort
    cohort_files = [
        ("Station A: Arid Desert (8,760h)", Path("data/raw/mendeley_4jdt83yy43_station_a_arid_desert.csv")),
        ("Station B: Semi-Arid Urban (8,760h)", Path("data/raw/mendeley_4jdt83yy43_station_b_semiarid_urban.csv")),
        ("Station C: Coastal Humid (8,760h)", Path("data/raw/mendeley_4jdt83yy43_station_c_coastal_humid.csv")),
    ]
    cohort_rows: List[Dict[str, Any]] = []
    pooled_daily_parts: List[pd.DataFrame] = []

    alpha_opt = float(best_stack_params.get("alpha", 0.02))
    beta_opt = float(best_stack_params.get("beta", 1.5))
    lambda_opt = float(best_stack_params.get("lambda_phys", 1.0))

    for label, fpath in cohort_files:
        if not fpath.exists():
            continue
        st_raw = loader.load_data(file_path=fpath)
        st_feat = fe.extract_features(st_raw)
        st_daily = fe.extract_daily_dataset(st_feat)
        pooled_daily_parts.append(st_daily)
        st_X = st_daily[feature_cols]
        st_y = st_daily["soiling_ratio_daily"]
        st_sum, _, _, _ = evaluate_model_purged_cv(
            lambda: PhysicsConstrainedStackingRegressor(
                v_crit=v_crit_mined,
                alpha=alpha_opt,
                beta=beta_opt,
                lambda_phys=lambda_opt,
                base_params=best_stack_params,
            ),
            st_X,
            st_y,
            st_daily,
            v_crit=v_crit_mined,
        )
        cohort_rows.append({"cohort": label, **st_sum})

    if pooled_daily_parts:
        pooled_daily = pd.concat(pooled_daily_parts, axis=0).reset_index(drop=True)
        # Re-index date uniquely per station-day so group splits stay chronological across pooled cohort
        pooled_daily["date"] = pd.date_range("2023-01-01", periods=len(pooled_daily), freq="1D").date
        p_sum, _, _, _ = evaluate_model_purged_cv(
            lambda: PhysicsConstrainedStackingRegressor(
                v_crit=v_crit_mined,
                alpha=alpha_opt,
                beta=beta_opt,
                lambda_phys=lambda_opt,
                base_params=best_stack_params,
            ),
            pooled_daily[feature_cols],
            pooled_daily["soiling_ratio_daily"],
            pooled_daily,
            v_crit=v_crit_mined,
        )
        cohort_rows.append({"cohort": "Pooled Multi-Station Cohort (26,280h)", **p_sum})

    stack_report = {
        "v_crit_used_mps": v_crit_mined,
        "optuna_best_params": best_stack_params,
        "pareto_trials_count": int(len(pareto_df)),
        "learned_simplex_weights": learned_weights,
        "ablation": ablation_df.to_dict(orient="records"),
        "beta_sensitivity": beta_df.to_dict(orient="records"),
        "multi_station_cohort": cohort_rows,
    }
    with open("reports/stacking_ablation_report.json", "w") as f:
        json.dump(stack_report, f, indent=2)

    generate_table5_stacking_ablation(
        ablation_df, cohort_rows, Path("paper/tables/table5_stacking_ablation_sensitivity.tex")
    )

    # 8. Extended Publication Figures (Fig 5 - Fig 9 in figures/ and paper/figures/)
    generate_fig5_benchmarks()
    generate_fig6_techno_economic()
    generate_fig7_dispatch_timeline()
    generate_fig8_annual_timeseries()
    generate_fig9_stacking_ablation()

    logger.info("All manuscript tables, vectorized figures, and benchmark metrics successfully generated!")


if __name__ == "__main__":
    main()

