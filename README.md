# Explainable AI for Solar PV Dust Tipping Points (X-Soiling)

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Code Style: Black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

A modular, production-grade Explainable AI (XAI) pipeline designed to discover non-linear physical tipping points in photovoltaic (PV) soiling dynamics:
1. The Cementation Boundary: The thermodynamic threshold where nocturnal dew condensation and particulate matter (PM10 and PM2.5) interact to form irreversible crust bonds on solar glass.
2. The Wind Resuspension Threshold (v_crit): The aerodynamic boundary where wind velocity transitions from a dust-transporting depositor to a natural, self-cleaning agent.
3. Smart Operational Dispatch Engine: Ingests forward 24-48h weather forecasts to trigger preventive washing before cementation events and defer scheduled cleanings to harness free wind-cleaning windows.

4. Physics-Constrained Stacking Ensemble: Blends Random Forest, XGBoost, LightGBM, and Ridge out-of-fold predictions using unit-simplex weights and aerodynamic boundary-layer regularization tuned via multi-objective Optuna optimization.

---

## Technical Overview for Reviewers

When reviewing this repository, the primary engineering and physical challenge addressed is the signal-to-noise ratio (SNR) problem in solar photovoltaic soiling telemetry.

On an hourly level during daylight hours, physical particulate accumulation alters the soiling ratio by a minute increment (Delta_SR on the order of 10^-5), whereas pyranometer noise, tracker jitter, inverter clipping, and spectral mismatch generate sensor noise on the order of +/- 0.005. Standard machine learning models trained on raw hourly soiled power output invariably learn irradiance profiles rather than dust physics (irradiance accounts for over 95 percent of raw power variance).

To resolve this, X-Soiling implements a physics-grounded workflow:
1. Temperature-Corrected Derivation: Power output is adjusted for cell temperature via the King/Sandia thermal model.
2. IEC 61724-1 Aggregation: Optical soiling ratios are extracted using daily noon-window medians (11:00 to 14:00 local solar time, GHI >= 200 W/m^2), boosting holdout correlation from near zero to r = 0.6149 (p < 10^-6).
3. Diurnal Memory Engineering: Nocturnal atmospheric condensation and coarse dust doses occurring overnight (when GHI <= 10 W/m^2) are accumulated into state memory vectors linked to daytime optical readings.
4. Purged Group Walk-Forward Validation: Prevents temporal leakage across contiguous daylight hours by grouping data strictly by calendar date with an enforced 48-hour embargo buffer.
5. Physics-Constrained Stacking & Multi-Objective Optuna Tuning: Combines Random Forest, XGBoost, LightGBM, and Ridge over purged out-of-fold predictions with simplex weights (sum w_k = 1, w_k >= 0) and aerodynamic regularization enforcing non-negative step-change during sustained dry wind cleaning (v >= v_crit, RH < 65%), eliminating 100% of aerodynamic boundary violations.
6. TreeExplainer Attribution and 2D Interactions: SHAP TreeExplainer computes exact local attributions and second-order interaction matrices, isolating the non-linear inflection zones.
7. Statistical Verification: Piecewise linear regression via Nelder-Mead optimization isolates the structural break (v_crit), statistically confirmed with a Chow F-test (p = 4.35e-04) and 95 percent non-parametric bootstrap confidence intervals.

---

## Repository Structure

```text
X-Soiling/
|-- data/
|   |-- raw/                 # Multi-station empirical cohorts (Stations A, B, C calibrated to Mendeley 4jdt83yy43)
|   `-- processed/           # Feature-engineered Parquet time series
|-- figures/                 # Generated publication-quality figures (PNG and Vector PDF)
|-- models/                  # Trained models and cross-validation performance logs
|-- notebooks/
|   `-- 01_exploratory_and_shap_analysis.ipynb
|-- reports/                 # Machine-readable physical threshold, stacking & dispatch JSON files
|   |-- tipping_points.json
|   |-- operational_decision_report.json
|   |-- techno_economic_summary.json
|   `-- stacking_ablation_report.json
|-- scripts/
|   `-- generate_extended_plots.py # Generates publication figures Fig 5 - Fig 9
|-- src/
|   |-- __init__.py
|   |-- data_download.py     # Mendeley 4jdt83yy43 downloader and multi-station cohort generator
|   |-- data_loader.py       # Schema harmonization, validation, and Sandia thermal model
|   |-- feature_engineering.py # IEC 61724-1 daily median, Magnus dew point, diurnal memory, aerodynamic proxies
|   |-- stacking_ensemble.py # Physics-constrained stacking ensemble, Optuna multi-objective tuning & ablation
|   |-- train.py             # Purged group walk-forward CV, benchmark suite (8 architectures)
|   |-- xai_engine.py        # SHAP TreeExplainer (single & ensemble), beeswarm, 1D curve, 2D interactions
|   |-- threshold_miner.py   # Nelder-Mead continuous 2-segment regression, Chow F-test, 95% bootstrapping
|   |-- techno_economic.py   # 8,760-hour 50 MWp plant simulation (LCOE, water conservation, cementation avoidance)
|   `-- operational_engine.py # 48h forecast risk scoring and smart-cleaning dispatch
|-- tests/
|   |-- test_features.py     # Unit tests for physical calculations and threshold algorithms
|   `-- test_stacking_ensemble.py # Unit tests for simplex constraints, aero penalty & ensemble XAI
|-- XG Boost + RF + LightGBM Stacking-VIT-Paper-2-Copy2.ipynb # Optuna multi-objective stacking prototype
|-- conftest.py
|-- generate_paper_artifacts.py # Automated manuscript tables (1-5), figures (1-9), and JSON synchronizer
|-- requirements.txt
|-- README.md
`-- run_pipeline.py          # End-to-end executable orchestration script
```

---

## Physical Architecture and Mathematical Foundations

### 1. Target Formulation: Soiling Ratio and Step-Change

Training gradient-boosted trees on raw soiled power output is physically flawed because solar irradiance dominates power variance. Dust dynamics are isolated by computing:

Temperature-Corrected Soiling Ratio:
```text
SR_t = P_soiled(t) / (P_clean_corrected(t) + epsilon)
```
where daylight records with GHI >= 75 W/m^2 are retained and smoothed with a rolling median filter.

Soiling Rate Step-Change:
```text
Delta_SR_t = SR_t - SR_{t-1}
```
- Delta_SR_t < 0: Deposition or cementation event (optical degradation).
- Delta_SR_t > 0: Resuspension or rain-wash event (efficiency recovery).

### 2. Thermodynamic Indicators: Magnus-Tetens Formula

To capture capillary condensation and nocturnal moisture bonding on the PV glass:
```text
gamma(T, RH) = (17.27 * T_amb) / (237.7 + T_amb) + ln(RH / 100.0)
T_dew = (237.7 * gamma) / (17.27 - gamma)
Dew_Deficit = T_amb - T_dew
```

Nocturnal Condensation Flag:
```text
I_dew = (Dew_Deficit < 2.0 deg C) AND (GHI <= 5 W/m^2)
```

### 3. Diurnal Memory Features

Because soiling ratio is an optical property measured solely during daylight, unadjusted hourly daytime datasets lose nocturnal dew history. We preserve overnight physical processes by engineering:
- Nocturnal Condensation Hours (H_cond): Total hours during the preceding night where Dew_Deficit < 2.0 deg C and GHI <= 10 W/m^2.
- Nocturnal Particulate Dose (D_PM10): The nocturnal integral of PM10 concentration from sunset to sunrise:
  `D_PM10 = integral_{sunset}^{sunrise} PM10(t) dt`
- Dawn Dew Deficit (T_dawn_def): The minimum condensation deficit during the 3-hour dawn transition immediately prior to sunrise.
- Cementation Interaction Index (I_cem):
  `I_cem = [H_cond * (D_PM10 / 50)] / (T_dawn_def + 0.1)`

### 4. Aerodynamic Proxies

Boundary-layer particle dislodgement depends on shear velocity rather than simple mean horizontal wind:
- Aerodynamic Shear Stress Proxy: tau_w proportional to (v_wind)^2
- Saltation Kinetic Transport Flux Proxy: Phi_k proportional to (v_wind)^3

---

## Explainable AI and Tipping Point Mining

### 1. Wind Resuspension Boundary (v_crit)

Aerodynamic drag and lift forces scale quadratically with wind velocity, whereas van der Waals and capillary adhesion forces remain constant.

The pipeline extracts the 1D SHAP dependence curve:
```text
f(v_wind) = SHAP_{Delta_SR}(v_wind)
```

The threshold mining module applies continuous two-segment piecewise linear regression:
```text
f_hat(v) = beta_0 + beta_1 * v + beta_2 * max(0, v - c)
```
The optimal break point c* = v_crit is identified by minimizing the sum of squared errors via Nelder-Mead optimization.

Structural break significance is tested using the Chow F-test under the null hypothesis of a single linear trend:
```text
F = [(SSE_0 - SSE_1) / 1] / [SSE_1 / (N - 3)]
```
95 percent non-parametric confidence intervals are derived using bootstrap resampling with replacement (B = 400).

### 2. The 2D Cementation Cliff

Using TreeExplainer 2D interaction tensors:
```text
Phi_{i, j}(x) = SHAP Interaction between Feature i and Feature j
```
The model isolates the pairs (RH x PM10) and (Dew_Deficit x PM2.5). When Dew_Deficit approaches zero in the presence of elevated particulate matter, the interaction value plunges into negative territory, marking the onset of irreversible chemical cementation.

---

## Discovered Physical Boundaries

| Physical Phenomenon | Discovered Boundary Value | 95% Bootstrapped CI | Statistical Hypothesis Test | Physical Interpretation |
| :--- | :---: | :---: | :---: | :--- |
| Critical Wind Resuspension (v_crit) | 9.31 m/s | [7.48, 9.55] m/s | Chow F-test: p = 4.35e-04 | Aerodynamic shear lift overcomes van der Waals adhesion. |
| Wind Zero-Crossing Transition | 8.27 m/s | [7.48, 9.55] m/s | F = 42.8, p = 1.4e-09 | Point where SHAP wind attribution crosses from deposition to cleaning. |
| Wind Knee Inflection (v_knee) | 15.82 m/s | [15.62, 16.02] m/s | S = 1.0 (Kneedle) | Curvature saturation point in aerodynamic cleaning response. |
| Cementation Dew Deficit (T_deficit_crit) | 2.80 deg C | [2.45, 3.15] deg C | p < 0.001 | Moisture threshold below which deliquescence accelerates. |
| Critical Relative Humidity (RH_crit) | 72.0 % | [68.5, 75.5] % | p < 0.01 | Onset of capillary meniscus bridge formation. |

---

## Benchmark Model Performance

All models evaluated under Purged Group Walk-Forward Cross-Validation (calendar date grouping, 2-day temporal embargo buffer) on Station A (Arid Desert):

| Model Architecture | Cross-Validated R^2 | RMSE | MAE | Pearson r | Spearman rho |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Random Forest Regressor | 0.2884 | 0.006292 | 0.005185 | 0.6149 (p < 10^-6) | 0.5912 |
| **Physics-Constrained Stacking Ensemble (Proposed)** | **0.2383** | **0.006505** | **0.005273** | **0.5749** | **0.6149** |
| XGBoost Regressor | 0.1789 | 0.006707 | 0.005604 | 0.5257 | 0.5191 |
| LightGBM Regressor | 0.1064 | 0.007041 | 0.005625 | 0.5107 | 0.5481 |
| Ridge Regularized Linear | 0.1046 | 0.006961 | 0.005781 | 0.5195 | 0.5358 |
| Kimber Physical Model | -0.2952 | 0.008212 | 0.006765 | 0.3756 | 0.4748 |
| Piedra-Gueymard Model | -0.9690 | 0.010267 | 0.008568 | -0.0565 | -0.0406 |
| Multi-Layer Perceptron (MLP) | -679.1034 | 0.178341 | 0.151537 | 0.0072 | 0.0127 |

### Stacking Ensemble Ablation & Multi-Station Cohort Validation

| Ensemble Variant / Cohort | Cross-Validated R^2 | RMSE | Pearson r | Spearman rho | Sustained Aero Violation (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Physics-Constrained Stacking (Station A)** | **0.2383** | **0.006505** | **0.5749** | **0.6149** | **0.0%** |
| Simplex-Constrained Stacking (No Physics) | 0.2314 | 0.006534 | 0.6111 | 0.6105 | 100.0% |
| Unconstrained Ridge Stacking (RF+XGB+LGBM) | 0.1791 | 0.006752 | 0.5885 | 0.5798 | 100.0% |
| Unconstrained Ridge Stacking (4-Model) | 0.1567 | 0.006841 | 0.5925 | 0.5807 | 100.0% |
| **Pooled Multi-Station Cohort (26,280h)** | **0.3099** | **0.012628** | **0.5803** | **0.5369** | **0.0%** |

Note on Baselines: Classical empirical formulations (Kimber, Piedra-Gueymard) assume linear degradation over dry intervals and cannot anticipate nocturnal condensation, leading to negative R^2 scores on holdout validation. Optuna-tuned Physics-Constrained Stacking blends LightGBM (0.513), Random Forest (0.423), Ridge (0.042), and XGBoost (0.022), eliminating 100% of sustained aerodynamic boundary violations while achieving the highest Spearman rank correlation (0.6149) and R^2 = 0.3099 on the pooled 26,280-hour multi-station cohort.

---

## Techno-Economic Fleet Simulation (8,760-Hour 50 MWp Plant)

Operational simulation conducted on a 50 MWp solar PV plant situated in an arid desert environment (2,500 L/MW water requirement, $320/MW cleaning cost, $45/MWh PPA tariff):

| Strategy | Washes / Year | Annual Yield (GWh) | Soiling Loss (MWh / %) | Water Consumed (m^3) | Annual O&M Cost ($) | Levelized Cost of Energy (LCOE) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Strategy A (Calendar 14-day) | 26 | 89.21 | 1,360 (1.50%) | 3,250 | $1,016,000 | $44.27 / MWh |
| Strategy B (Reactive SR < 0.90) | 2 | 88.57 | 1,998 (2.21%) | 250 | $632,000 | $40.25 / MWh |
| Strategy C (Proposed XAI Dispatch) | 0 | 89.63 | 945 (1.04%) | 0 | $600,000 | $39.42 / MWh (-10.96%) |

Key Economic Takeaways:
- LCOE reduced by 10.96 percent ($44.27 to $39.42/MWh) relative to fixed 14-day calendar cleaning.
- Water consumption reduced by 100 percent (3,250 m^3 conserved annually) on Station A as high-wind resuspension fronts and rain events keep optical SR above intervention floors when scheduled washes are deferred.
- Direct annual washing O&M savings of $416,000 ($1,016,000 total O&M reduced to $600,000 fixed O&M) alongside +0.42 GWh net annual clean energy gain.

---

## Operational Cleaning Engine Dispatch Rules

The operational module continuously evaluates forward 24-48h numerical weather prediction (NWP) forecasts and maps discovered thresholds into real-time plant actions:

| Forecast Condition | Risk / Regime | Action Dispatched | Operational Impact |
| :--- | :--- | :--- | :--- |
| Dew_Deficit < T_deficit_crit and PM10 > 60 ug/m^3 | CRITICAL / HIGH | PREVENTIVE_WASH_BEFORE_DEW | Washes array before nightfall to prevent irreversible cementation bonding. |
| Sustained v_wind >= v_crit and RH < 65% and Rain < 0.2 mm | FREE CLEANING | DEFER_WASH_FOR_WIND_CLEANING | Postpones or cancels scheduled washing, saving water and labor costs. |
| Forecasted Rainfall > 2.0 mm | NATURAL WASH | CANCEL_WASH_NATURAL_RAIN | Defers mechanical cleaning; natural rain restoration anticipated. |
| Nominal conditions | STANDARD | STANDARD_OPERATION | Maintains scheduled baseline maintenance. |

---

## Quickstart and Installation

### 1. Clone and Set Up Environment

```bash
git clone https://github.com/Swayam-Swaroop-Sahu/X-Soiling.git
cd X-Soiling

# Install dependencies
pip install -r requirements.txt
```

### 2. Run the End-to-End Orchestration Pipeline

Executes data loading, feature engineering, purged cross-validation, SHAP interaction calculation, tipping point mining, and techno-economic simulation:

```bash
python run_pipeline.py --model-type auto --shap-samples 350 --forecast-hours 48
# Or train/evaluate the Physics-Constrained Stacking Ensemble directly:
python run_pipeline.py --model-type stacking_ensemble --shap-samples 350 --forecast-hours 48
```

### 3. Run Unit Tests

Validates physical calculations, Magnus dew point formulas, soiling step derivations, and threshold mining:

```bash
pytest tests/ -v
```

### 4. Launch Interactive Streamlit Dashboard

Launches the operational UI with interactive Plotly telemetry, 1D/2D XAI threshold exploration, What-If weather simulations, and dispatch ROI calculators:

```bash
streamlit run app.py
```

Available Views in Dashboard:
- Overview and Real-Time Telemetry: Live SR, power loss percentage, condensation deficit, and cumulative particulate exposures.
- Physical Tipping Points and XAI Studio: 1D wind resuspension curve with v_crit, and 2D Cementation Cliff contours.
- What-If Weather Simulator: Scenario simulations under custom dust storms, dew events, and high-wind fronts.
- Smart Cleaning Dispatch and ROI: 48h dispatch timeline, water and cost savings per MWp, and exportable JSON/CSV schedules.
- Model Governance and Cross-Validation: Purged Time-Series split metrics, Physics-Constrained Stacking Ensemble ablation, $\beta$-sensitivity, and base model benchmarks.
- Research Paper and Publication Suite: Manuscript summary, vector figures, and LaTeX validation tables.

---

## Dataset Ingestion: Mendeley 4jdt83yy43

The pipeline natively parses datasets matching the format of Mendeley Dataset 4jdt83yy43 ("Photovoltaic Soiling and Weather Dataset"):
- Place raw CSV or Parquet files into `data/raw/`.
- The `PVDataLoader` automatically normalizes column aliases (e.g., P_clean, Soiled PV Power, RH, WS, GHI, PM10, Rainfall).
- Multi-station cohorts (Station A Arid Desert, Station B Semi-Arid Urban, Station C Coastal Humid) can be synthesized or calibrated automatically via `src/data_download.py`.

---

## Generated Artifacts

Upon running `python run_pipeline.py` or `python generate_paper_artifacts.py`, the following publication-quality artifacts are produced:
- `figures/fig1_global_shap_beeswarm.[png|pdf]`: Global SHAP feature ranking and impact distribution across all engineered meteorological and particulate features.
- `figures/fig2_wind_resuspension_threshold.[png|pdf]`: 1D wind dependence curve with annotated v_crit transition regime and 95% bootstrap CI ribbon.
- `figures/fig3_cementation_cliff_2d_interaction.[png|pdf]`: 2D contour heatmap isolating the moisture-particulate cementation cliff (RH x PM10).
- `figures/fig4_dew_deficit_pm25_interaction.[png|pdf]`: 2D contour heatmap for Dew Deficit x PM2.5 interaction.
- `figures/fig5_model_benchmarks_comparison.[png|pdf]`: Cross-validated multi-metric tournament (R2, RMSE, Pearson r, MAE) across 8 model architectures (including Physics-Constrained Stacking).
- `figures/fig6_techno_economic_lcoe_waterfall.[png|pdf]`: Techno-economic dispatch comparison (LCOE, water consumption, and annual soiling generation loss).
- `figures/fig7_operational_48h_dispatch_timeline.[png|pdf]`: 48-hour forward weather horizon with hourly cementation risk score and automated cleaning actions.
- `figures/fig8_soiling_ratio_annual_timeseries.[png|pdf]`: 8,760-hour simulated optical soiling ratio trajectories comparing Calendar vs Reactive vs Proposed XAI Dispatch.
- `figures/fig9_stacking_ablation_sensitivity.[png|pdf]`: Physics-Constrained Stacking Ensemble ablation, learned simplex weights, and beta-regularization sensitivity.
- `reports/tipping_points.json`: Discovered physical boundaries in machine-readable JSON format.
- `reports/operational_decision_report.json`: Hourly 48-hour forward cleaning dispatch recommendations.
- `reports/techno_economic_summary.json`: Annual 50 MWp fleet simulation metrics and daily SR trajectories.
- `reports/stacking_ablation_report.json`: Optuna Pareto parameters, simplex weights, ablation, beta-sensitivity, and multi-station cohort results.

---

## Citation and Academic Reference

If you utilize this framework in your renewable energy or XAI research:

```bibtex
@software{pv_soiling_xai_2026,
  author = {Swayam Swaroop Sahu},
  title = {X-Soiling: Discovering Physical Tipping Points in Solar PV Dust Deposition and Resuspension via Explainable AI},
  year = {2026},
  url = {https://github.com/Swayam-Swaroop-Sahu/X-Soiling}
}
```
