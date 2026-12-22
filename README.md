# EV_ANALYSIS
Exploratory Data Analysis and Visualization of Electric Vehicle data along with Predictive Modelling
# EV Battery & Efficiency Analysis (2025)

An end-to-end exploratory data analysis (EDA) and supervised machine learning project examining **478 electric vehicle trims** (`electric_vehicles_spec_2025.csv`, 22 columns) to understand battery pack architecture, drivetrain layouts, and the key drivers of EV energy consumption (`Wh/km`).

## Overview

- **Notebook 1 — Data Analysis & Visualization (EDA):** Cleans raw EV specifications, engineers a bounding-box `frontal_area_m2` proxy, and visualizes pack scaling, drivetrain/body-style distributions, and fast-charging patterns.
- **Notebook 2 — Efficiency Prediction (Regression):** Trains a `RandomForestRegressor` (100 trees) using `scikit-learn` to predict `efficiency_wh_per_km`, evaluates test accuracy with MAE and R², and ranks top feature importances.

## Key Visualizations & Insights

- **Area vs. Energy Consumption (Scatter Plot):** Plots each vehicle individually to highlight the upward trend between size/frontal area and energy use alongside clear outliers.
- **Battery Architecture — Capacity vs. Cell Count (3 Views):**
  - *Regular Scatter:* Shows raw pack sizes and common modular clusters.
  - *Log-Log Scatter:* Expands smaller battery packs to reveal scaling behavior across both compact EVs and large SUVs.
  - *Bubble Chart:* Encodes energy density (e.g., kWh/cell) by bubble size for at-a-glance comparison.
- **Drivetrain & Body Type (Violin Plots):** Compares efficiency distributions across drivetrains (`FWD`, `RWD`, `AWD`) and body styles, revealing spread and multi-cluster behavior hidden by simple averages.
- **Capacity vs. Fast Charging:** Examines how DC fast-charging power scales with battery capacity and where charging speeds level off.

## Predictive Model

- **Target:** `efficiency_wh_per_km`
- **Features:**
  - `battery_capacity_kWh`
  - `frontal_area_m2` *(derived bounding-box proxy: `width_mm * height_mm / 1e6`)*
  - `top_speed_kmh`
  - `torque_nm`
  - `drivetrain` *(one-hot encoded)*
  - `car_body_type` *(one-hot encoded)*
- **Algorithm:** `RandomForestRegressor(n_estimators=100, random_state=42)` with an 80/20 train-test split.
- **Evaluation:** Test-set **MAE** (Wh/km), **R²**, and a horizontal bar chart of feature importances.

> **Note:** `frontal_area_m2` is a rectangular bounding-box proxy (`width × height`) rather than true aerodynamic frontal area (`Cd × A`), as drag coefficient and curb mass are not included in the 22-column dataset.

## Tech Stack

- **Language:** Python 3.15
- **Environment:** JupyterLab / Jupyter Notebook
- **Libraries:** `pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn` (1.10.0)

## Project Structure

```text
├── electric_vehicles_spec_2025.csv   # Raw dataset (478 rows, 22 columns)
├── ev_eda_visualizations.ipynb       # Cleaning, EDA, and visual analysis
├── ev_regression_model.ipynb         # Feature engineering & Random Forest model
└── README.md
