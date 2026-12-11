<div align="center">

# 🌍 Global Cities Air Quality & Climate Analytics (2022–2026)

### *End-to-End Environmental Intelligence, Statistical Research, Leakage-Free Machine Learning, Time-Series Forecasting & Pure Python Dashboard*

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Jupyter Notebook](https://img.shields.io/badge/Jupyter-Notebook-F37626?style=for-the-badge&logo=jupyter&logoColor=white)](Global_Cities_AQI_Climate_Analytics_2022_2026.ipynb)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.9.1-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Plotly](https://img.shields.io/badge/Plotly-7.2.0-3F4F75?style=for-the-badge&logo=plotly&logoColor=white)](https://plotly.com/)
[![Statsmodels](https://img.shields.io/badge/Statsmodels-0.15.0-1f77b4?style=for-the-badge)](https://www.statsmodels.org/)
[![Kaggle Dataset](https://img.shields.io/badge/Kaggle-Dataset-20BEFF?style=for-the-badge&logo=kaggle&logoColor=white)](https://www.kaggle.com/datasets/khairan7/global-cities-aqi-climate-2026)
[![License: CC0-1.0](https://img.shields.io/badge/License-CC0%201.0-lightgrey?style=for-the-badge)](https://creativecommons.org/publicdomain/zero/1.0/)

**Author:** **Vaishnavi Sharma**  
**GitHub Repository:** [`Vaishnavi2326/Global-Cities-Air-Quality-Climate-Analytics`](https://github.com/Vaishnavi2326/Global-Cities-Air-Quality-Climate-Analytics)  
**Kaggle Dataset Source:** [Global Cities AQI & Climate (2022–2026)](https://www.kaggle.com/datasets/khairan7/global-cities-aqi-climate-2026)

</div>

---

## 📋 Table of Contents

1. [Executive Summary & Scorecard](#-executive-summary--scorecard)
2. [System Architecture & Leakage-Free Pipeline](#-system-architecture--leakage-free-pipeline)
3. [Executive Dashboard Preview](#-executive-dashboard-preview)
4. [Scientific Background & 10 Research Questions](#-scientific-background--10-research-questions)
5. [Dataset Overview, Spatial Coverage & 28-Column Schema](#-dataset-overview-spatial-coverage--28-column-schema)
6. [30-Section Project Architecture](#-30-section-project-architecture)
7. [Deep Analytical & Statistical Findings](#-deep-analytical--statistical-findings)
8. [Unsupervised Clustering & Anomaly Detection](#-unsupervised-clustering--anomaly-detection)
9. [Supervised ML, Time-Series Forecasting, XAI & Robustness](#-supervised-ml-time-series-forecasting-xai--robustness)
10. [Complete 19-Figure Visual Gallery (300 DPI)](#-complete-19-figure-visual-gallery-300-dpi)
11. [Evidence-Based Environmental Recommendations](#-evidence-based-environmental-recommendations)
12. [Repository Structure & Reproducibility](#-repository-structure--reproducibility)
13. [Limitations, Future Scope & Acknowledgments](#-limitations-future-scope--acknowledgments)

---

## 🎯 Executive Summary & Scorecard

Urban air pollution and climate variability are deeply coupled environmental challenges affecting billions of residents across global megacities. This capstone project presents a **complete, self-contained, 30-section Python data science, statistical research, and machine learning investigation** of **48,383 aligned daily air quality and meteorological observations** across **31 global cities (25 countries, 8 macro-regions)** spanning **August 1, 2022 to November 25, 2026**.

Every statistic, hypothesis test, visualization, cluster profile, and machine learning benchmark in this repository is **100% computed from the actual dataset** (`global_cities_aqi_climate_2022_2026.csv`) with **zero fabricated metrics** and **strict chronological validation** to prevent temporal target leakage.

| Project Dimension | Verified Outcome |
| :--- | :--- |
| **Dataset Scale & Integrity** | `48,383` daily rows × `28` columns — **100.00% complete**, `0` missing values, `0` city-date duplicates |
| **Global Mean US AQI** | **`90.57`** (Median: `72.83`, Std Dev: `66.78`, Min–Max: `12.83 – 1,000.00`) |
| **Global Mean $\text{PM}_{2.5}$** | **`28.93 µg/m³`** (Median: `20.03`, Std Dev: `27.22`, Min–Max: `0.57 – 519.30 µg/m³`) |
| **Highest Mean AQI Cities** | **Riyadh** (`264.81`), **Delhi** (`177.21`), **Beijing** (`157.53`), **Jakarta** (`153.56`), **Dhaka** (`120.59`) |
| **Cleanest Mean AQI Cities** | **London** (`44.35`), **Madrid** (`46.11`), **Berlin** (`46.61`), **Paris** (`48.68`), **Sydney** (`51.15`) |
| **Most Polluted Macro-Region** | **South Asia** (Mean AQI: `138.13`, Mean $\text{PM}_{2.5}$: `54.42 µg/m³`, `68.30%` Unhealthy+ days) |
| **Cleanest Macro-Region** | **Europe** (Mean AQI: `47.94`, Mean $\text{PM}_{2.5}$: `10.13 µg/m³`, `0.46%` Unhealthy+ days) |
| **Next-Day AQI Regression** | **Random Forest**: `RMSE = 24.2842`, `MAE = 9.6507`, **`R² = 0.9004`** (vs. Persistence `R² = 0.7625`) |
| **Next-Day Risk Classification** | **Gradient Boosting**: **`Accuracy = 85.14%`**, `Weighted F1 = 0.8498`, `Macro F1 = 0.8109` |
| **City Profiles Discovered** | **6 distinct environmental clusters** via K-Means, Ward Hierarchical, GMM & DBSCAN |
| **Artifacts Produced** | `1` 30-Section Notebook (`59` cells), `19` 300-DPI PNG figures, `8` CSV reports, `2` `.joblib` models |

---

## 🏛️ System Architecture & Leakage-Free Pipeline

The project is structured as a six-stage analytical and predictive pipeline inside [`Global_Cities_AQI_Climate_Analytics_2022_2026.ipynb`](Global_Cities_AQI_Climate_Analytics_2022_2026.ipynb):

```mermaid
flowchart LR
    A["1. Ingestion & Audit<br/>48,383 x 28 CSV<br/>Semantic Schema Map"] --> B["2. Cleaning & Flags<br/>df_raw -> df_clean<br/>Outlier Flagging"]
    B --> C["3. Temporal & EDA<br/>STL Decomposition<br/>6 Hypothesis Tests"]
    C --> D["4. Unsupervised ML<br/>6 Anomaly Detectors<br/>K-Means / PCA / Ward"]
    D --> E["5. Causal Features<br/>Lag 1/3/7 & Roll 7/30<br/>Chronological Split"]
    E --> F["6. Models & XAI<br/>Regression / Classif / SARIMA<br/>Permutation & PDP/ICE"]
    F --> G["7. Python Dashboard<br/>KPIs, Plotly, ipywidgets<br/>300 DPI PNG & CSVs"]
```

### Chronological Splitting & Target Leakage Prevention
Predicting *same-day* `us_aqi_mean(t)` from *same-day* `pm2_5_mean(t)` is contemporaneous estimation, not forecasting. To build a genuine early-warning system, **Section 21** formulates a **strict next-day ($t+1$) forecasting task** using only information observable at or before day $t$:

```mermaid
flowchart TD
    T["Day t Observations<br/>(AQI, PM2.5, Gases, Weather, Lags 1/3/7, Causal Rolling 7d/30d)"] -->|"Predicts Next Day (t+1)"| Y["Targets: us_aqi_mean(t+1) & aqi_category(t+1)"]
    Y --> S1["Train Set<br/>< 2025-07-01"]
    Y --> S2["Validation Set<br/>2025-07-01 to 2026-03-31"]
    Y --> S3["Out-of-Sample Test Set<br/>>= 2026-04-01"]
```

---

## 📊 Executive Dashboard Preview

**Section 30** delivers a **100% Python-based Environmental Intelligence Dashboard** integrating dynamic KPI tables, automated executive insights, interactive Plotly subplots, `ipywidgets` city/year selectors, and a 300 DPI Matplotlib summary figure:

![Executive Environmental Intelligence Dashboard](outputs/figures/sec30_executive_dashboard.png)

---

## 🔬 Scientific Background & 10 Research Questions

### Why Urban Air Quality & Meteorology Must Be Studied Together
- **Fine Particulate Matter ($\text{PM}_{2.5}$):** Particles with aerodynamic diameter $\le 2.5\,\mu\text{m}$ penetrate deep into pulmonary alveoli and enter systemic circulation, driving cardiovascular and respiratory morbidity.
- **Co-Pollutants & Source Signatures:** Comparing $\text{PM}_{2.5}$ against $\text{PM}_{10}$ reveals emission physics—high $\text{PM}_{2.5}/\text{PM}_{10}$ ratios ($>0.6$) indicate combustion and secondary aerosols, whereas low ratios ($<0.4$) signal coarse mineral dust. Trace gases ($\text{NO}_2$, $\text{SO}_2$, $\text{CO}$, $\text{O}_3$) distinguish traffic/industrial plumes from photochemical smog.
- **Meteorological Dispersion:** Wind speed governs horizontal advection; precipitation drives wet scavenging; temperature modulates boundary-layer mixing height and photochemical ozone production; relative humidity accelerates hygroscopic particle growth.

### Answers to All 10 Research Questions (Backed by Actual Computed Results)

| # | Research Question | Verified Analytical Answer |
| :---: | :--- | :--- |
| **RQ1** | *Which cities experience the highest average AQI?* | **Riyadh** (`264.81`), **Delhi** (`177.21`), **Beijing** (`157.53`), **Jakarta** (`153.56`), and **Dhaka** (`120.59`). |
| **RQ2** | *Which cities consistently demonstrate cleaner air?* | **London** (`44.35`, Std `14.72`), **Madrid** (`46.11`, Std `13.82`), **Berlin** (`46.61`, Std `14.51`), **Paris** (`48.68`), and **Sydney** (`51.15`, Std `12.74`). |
| **RQ3** | *How do $\text{PM}_{2.5}$ levels vary across cities?* | Mean $\text{PM}_{2.5}$ spans from `9.18 µg/m³` (**London**) to `77.90 µg/m³` (**Beijing**) and `74.80 µg/m³` (**Delhi**), with Spearman $\rho = 0.9545$ against US AQI. |
| **RQ4** | *Are seasonal pollution patterns visible?* | Yes—Kruskal-Wallis confirms significant monthly variation ($H = 401.3$, $p = 3.20 \times 10^{-79}$), with STL decomposition exposing strong Northern-Hemisphere winter peaks. |
| **RQ5** | *How does temperature relate to air pollution?* | Nonlinear/region-dependent: colder winter months in South/East Asia trap pollutants via thermal inversions, whereas arid/warm regions see dust and photochemical $\text{O}_3$ peaks. |
| **RQ6** | *Does humidity have an observable relationship with AQI?* | Modest global association, strongly mediated by climate regime (arid dust cities have low humidity & high AQI; humid tropical cities have moderate-to-high haze). |
| **RQ7** | *Is wind speed associated with lower particulate levels?* | Yes—globally Spearman $\rho = -0.3122$ ($p < 10^{-300}$); higher wind sextiles show lower mean AQI, and `+25%` wind reduces model-predicted AQI by `-0.592` points. |
| **RQ8** | *Which cities experience the greatest daily variation?* | **Riyadh** (`Std = 251.77`, `Max = 1,000.00`) and **Delhi** (`Std = 87.38`, `Max = 799.54`) exhibit the widest swings and highest anomaly frequencies. |
| **RQ9** | *Can historical observations predict future AQI?* | Yes—causal lag + weather features achieve **`R² = 0.9004`** (`RMSE = 24.28`) for next-day AQI via Random Forest, outperforming persistence (`R² = 0.7625`). |
| **RQ10** | *Can cities be grouped into environmental profiles?* | Yes—K-Means (`K = 6`) separates clean temperate hubs (`Mean AQI = 51.8`), East Asian/LA metros (`103.8`), South/SE Asian megacities (`148.3`), and extreme dust-arid **Riyadh** (`264.8`). |

---

## 🌐 Dataset Overview, Spatial Coverage & 28-Column Schema

Sourced from **Open-Meteo's Historical Weather API (ERA5)** and **Air Quality API (CAMS/Copernicus)** via [`global_cities_aqi_climate_2022_2026.csv`](global_cities_aqi_climate_2022_2026.csv):

- **Temporal Span:** `2022-08-01` to `2026-11-25` *(2022 and 2026 are explicitly audited as partial calendar years; 2023–2025 are full years)*
- **31 Global Cities across 25 Countries & 8 Macro-Regions:**
  - **Southeast Asia (6):** Bangkok, Jakarta, Kuala Lumpur, Manila, Singapore, Surabaya
  - **East Asia (4):** Beijing, Seoul, Shanghai, Tokyo
  - **South Asia (3):** Delhi, Dhaka, Mumbai
  - **Middle East & Africa (6):** Cairo, Dubai, Johannesburg, Lagos, Nairobi, Riyadh
  - **Europe (5):** Berlin, London, Madrid, Paris, Rome
  - **North America (5):** Chicago, Los Angeles, Mexico City, New York, Toronto
  - **South America (1):** Sao Paulo
  - **Oceania (1):** Sydney

<details>
<summary><b>Click to expand Complete 28-Column Schema Dictionary</b></summary>

| Column | Data Type | Unit / Format | Description |
| :--- | :--- | :--- | :--- |
| `city`, `country`, `region` | `string` | Name | City (`31`), Country (`25`), and Macro-region (`8`) identifiers |
| `latitude`, `longitude` | `float64` | Decimal degrees | City WGS84 geographic coordinates |
| `date` | `datetime` | `YYYY-MM-DD` | UTC observation date |
| `year`, `month`, `day_of_week` | `int64` / `string` | Calendar | Calendar year (`2022–2026`), month (`1–12`), weekday name |
| `temperature_2m_mean` / `max` / `min` | `float64` | `°C` | Daily mean, maximum, and minimum 2m air temperature |
| `precipitation_sum` | `float64` | `mm` | Total daily precipitation (rain + snow) |
| `wind_speed_10m_max` | `float64` | `km/h` | Daily maximum wind speed at 10m above ground |
| `relative_humidity_2m_mean` | `int64` | `%` | Daily mean relative humidity at 2m height |
| `pm2_5_mean` / `pm2_5_max` | `float64` | `µg/m³` | Daily mean and peak hourly fine particulate matter ($\text{PM}_{2.5}$) |
| `pm10_mean` / `pm10_max` | `float64` | `µg/m³` | Daily mean and peak hourly coarse particulate matter ($\text{PM}_{10}$) |
| `nitrogen_dioxide_mean` | `float64` | `µg/m³` | Daily mean nitrogen dioxide ($\text{NO}_2$) |
| `ozone_mean` | `float64` | `µg/m³` | Daily mean ground-level ozone ($\text{O}_3$) |
| `carbon_monoxide_mean` | `float64` | `µg/m³` | Daily mean carbon monoxide ($\text{CO}$) |
| `sulphur_dioxide_mean` | `float64` | `µg/m³` | Daily mean sulphur dioxide ($\text{SO}_2$) |
| `us_aqi_mean` / `us_aqi_max` | `float64` | `Index (0–500+)` | Daily mean and peak hourly US EPA Air Quality Index |
| `european_aqi_mean` / `european_aqi_max` | `float64` | `Index (0–100+)` | Daily mean and peak hourly European Air Quality Index |
| `aqi_category` | `string` | `US EPA Tier` | `Good` ($\le 50$), `Moderate` ($51–100$), `Unhealthy for Sensitive Groups` ($101–150$), `Unhealthy` ($151–200$), `Very Unhealthy` ($201–300$), `Hazardous` ($>300$) |

</details>

---

## 🏗️ 30-Section Project Architecture

Every single section in [`Global_Cities_AQI_Climate_Analytics_2022_2026.ipynb`](Global_Cities_AQI_Climate_Analytics_2022_2026.ipynb) is sequentially executable with Markdown theory, clean Python code, and data-driven interpretation:

| Phase | Sections | Core Capabilities Implemented |
| :--- | :---: | :--- |
| **1. Foundation & Audit** | **1 – 6** | Research framework & 10 RQs, environment setup (`300 DPI`, fallback flags), multi-format ingestion, semantic alias discovery, 6-panel data quality scorecard, outlier flagging (`df_raw` preserved) |
| **2. Temporal & EDA** | **7 – 12** | Calendar & cyclical `sin/cos` encodings, city coverage audit, 17-metric descriptive stats, univariate Q-Q/ECDF/D'Agostino tests, Pearson & Spearman heatmaps, rolling trends, STL decomposition |
| **3. Benchmarking & Stats** | **13 – 17** | City lollipop/dumbbell rankings, US EPA 100% risk composition, $\text{PM}_{2.5}/\text{PM}_{10}$ ratios, 0–7d weather lag correlations, 6 formal hypothesis tests (Kruskal-Wallis, ANOVA, Chi-Square, Kendall $\tau$, Bootstrap CI) |
| **4. Geo, Anomalies & Clusters** | **18 – 20** | Interactive Plotly WGS84 global bubble map, 6 anomaly detectors (IQR, Z, Mod-Z, Rolling-Z, Isolation Forest, LOF), K-Means / Ward Dendrogram / GMM / DBSCAN clustering + 2D PCA |
| **5. ML, Forecasting & XAI** | **21 – 28** | Causal `lag1/3/7` & `roll7/30` features, chronological splits, 8 Regressors, 7 Classifiers (`class_weight='balanced'`), ADF + Holt-Winters + SARIMA, `TimeSeriesSplit` tuning, Permutation & PDP/ICE XAI, `GroupKFold` & noise robustness, weather counterfactuals |
| **6. Report & Dashboard** | **29 – 30** | Executive conclusions, 10 recommendations, full CSV/joblib/PNG exports to `outputs/`, and **100% Python-based Environmental Intelligence Dashboard** |

---

## 📊 Deep Analytical & Statistical Findings

### 1. Overall Environmental Summary (`N = 48,383` Daily Records)

| Variable | Mean | Median | Std Dev | Min | Max | IQR | Skewness |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `us_aqi_mean` | `90.57` | `72.83` | `66.78` | `12.83` | `1,000.00` | `54.17` | `5.445` |
| `us_aqi_max` | `107.73` | `83.00` | `89.50` | `15.00` | `1,493.00` | `80.00` | `6.288` |
| `european_aqi_mean` | `55.64` | `49.79` | `28.60` | `8.88` | `543.42` | `26.79` | `3.785` |
| `pm2_5_mean` (µg/m³) | `28.93` | `20.03` | `27.22` | `0.57` | `519.30` | `25.10` | `2.537` |
| `pm10_mean` (µg/m³) | `48.79` | `27.35` | `84.77` | `0.78` | `3,175.80` | `37.05` | `8.801` |
| `nitrogen_dioxide_mean` (µg/m³) | `31.98` | `26.15` | `22.51` | `0.00` | `258.95` | `30.42` | `1.333` |
| `ozone_mean` (µg/m³) | `62.02` | `59.92` | `29.75` | `0.12` | `460.92` | `35.33` | `1.072` |
| `carbon_monoxide_mean` (µg/m³) | `580.92` | `340.33` | `664.00` | `59.00` | `8,435.21` | `417.58` | `3.221` |
| `sulphur_dioxide_mean` (µg/m³) | `20.07` | `11.39` | `24.75` | `0.11` | `392.03` | `23.60` | `3.149` |
| `temperature_2m_mean` (°C) | `20.22` | `21.70` | `8.91` | `-21.80` | `40.80` | `12.30` | `-0.789` |
| `relative_humidity_2m_mean` (%) | `69.22` | `73.00` | `17.19` | `5.00` | `99.00` | `22.00` | `-1.110` |
| `wind_speed_10m_max` (km/h) | `16.38` | `15.30` | `6.34` | `3.00` | `76.00` | `7.90` | `1.191` |
| `precipitation_sum` (mm) | `3.54` | `0.20` | `8.13` | `0.00` | `183.80` | `3.30` | `5.457` |

### 2. Macro-Regional Air Quality & US EPA Risk Breakdown

| Macro-Region | Cities | Observations | Mean AQI | Median AQI | Mean $\text{PM}_{2.5}$ | Unhealthy+ Days (`AQI > 100`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **South Asia** | `3` | `4,722` | **`138.13`** | `138.06` | **`54.42 µg/m³`** | **`68.30%`** |
| **East Asia** | `4` | `6,296` | `110.79` | `97.62` | `44.61 µg/m³` | `48.03%` |
| **Middle East & Africa** | `6` | `9,013` | `109.02` | `80.17` | `30.11 µg/m³` | `29.96%` |
| **Southeast Asia** | `6` | `9,444` | `100.43` | `89.58` | `34.70 µg/m³` | `42.63%` |
| **South America** | `1` | `1,574` | `80.72` | `75.85` | `22.25 µg/m³` | `20.65%` |
| **North America** | `5` | `7,870` | `65.50` | `61.83` | `16.64 µg/m³` | `9.00%` |
| **Oceania** | `1` | `1,574` | `51.15` | `52.38` | `10.71 µg/m³` | `0.25%` |
| **Europe** | `5` | `7,890` | **`47.94`** | `46.71` | **`10.13 µg/m³`** | **`0.46%`** |

**Global US EPA Category Distribution (`48,383` days):** `Moderate` (`53.30%`, 25,787 days) • `Good` (`17.67%`, 8,548 days) • `Unhealthy for Sensitive Groups` (`15.69%`, 7,593 days) • `Unhealthy` (`10.74%`, 5,197 days) • `Very Unhealthy` (`1.69%`, 818 days) • `Hazardous` (`0.91%`, 440 days).

### 3. Formal Hypothesis Testing Results ($\alpha = 0.05$)

| Hypothesis | Statistical Test | Test Statistic | $p$-Value | Decision |
| :--- | :--- | :--- | :---: | :---: |
| **H1:** Average AQI differs across cities | Kruskal-Wallis $H$ / ANOVA $F$ | $H = 29{,}418.7$, $F = 1{,}221.1$ | $< 10^{-300}$ | **Reject $H_0$** |
| **H2:** AQI varies significantly across months | Kruskal-Wallis $H$ | $H = 401.3$ | $3.20 \times 10^{-79}$ | **Reject $H_0$** |
| **H3:** $\text{PM}_{2.5}$ and AQI are associated | Pearson $r$ / Spearman $\rho$ | $r = 0.7514$, $\rho = 0.9545$ | $< 10^{-300}$ | **Reject $H_0$** |
| **H4:** AQI is associated with wind speed | Spearman rank correlation | $\rho = -0.3122$ | $< 10^{-300}$ | **Reject $H_0$** |
| **H5:** AQI differs across full years (2023–2025) | Kruskal-Wallis $H$ & Kendall $\tau$ | $H = 24.6$, $\tau = 0.303$ | $4.53 \times 10^{-6}$ | **Reject $H_0$** |
| **H6:** High-AQI episode rate varies by region | Chi-Square Independence | $\chi^2 = 10{,}833.9$ | $< 10^{-300}$ | **Reject $H_0$** |

---

## 🧩 Unsupervised Clustering & Anomaly Detection

### 6 Environmental City Profiles (K-Means, Optimal $K = 6$, Silhouette $= 0.291$)
- **Cluster 0 — High-Particulate Asian Megacities (`Mean AQI = 148.3`):** Delhi, Jakarta, Kuala Lumpur
- **Cluster 1 — Clean Temperate & High-Compliance Hubs (`Mean AQI = 51.8`):** Berlin, Chicago, London, Madrid, Nairobi, New York, Paris, Rome, Sydney, Toronto
- **Cluster 2 — Extreme Arid Dust Regime (`Mean AQI = 264.8`):** Riyadh
- **Cluster 3 — Arid / High-Altitude Urban Basins (`Mean AQI = 94.6`):** Cairo, Dubai, Johannesburg, Mexico City
- **Cluster 4 — Industrial / Photochemical East Asia & LA (`Mean AQI = 103.8`):** Beijing, Los Angeles, Seoul, Shanghai, Tokyo
- **Cluster 5 — Tropical / Subtropical Developing Hubs (`Mean AQI = 91.4`):** Bangkok, Dhaka, Lagos, Manila, Mumbai, Sao Paulo, Singapore, Surabaya

### Multi-Method Anomaly Detection Summary
| Anomaly Detector | Anomalies Flagged | Dataset Share |
| :--- | :---: | :---: |
| Modified Z-Score (`> 3.5`) | `1,760` | `3.64%` |
| IQR Upper Fence | `1,619` | `3.35%` |
| Isolation Forest (`2%` contamination) | `968` | `2.00%` |
| Local Outlier Factor (`2%` contamination) | `968` | `2.00%` |
| Global Z-Score (`> 3.0`) | `460` | `0.95%` |
| City 30-Day Rolling Z-Score (`> 3.0`) | `367` | `0.76%` |

---

## 🤖 Supervised ML, Time-Series Forecasting, XAI & Robustness

### 1. Next-Day US AQI Regression (`target_next_aqi`, Chronological Split)

| Model | MAE | MSE | RMSE | $R^2$ | MAPE (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Random Forest Regressor** | **`9.6507`** | **`589.7205`** | **`24.2842`** | **`0.9004`** | **`10.08%`** |
| Extra Trees Regressor | `9.9300` | `614.0279` | `24.7796` | `0.8963` | `10.34%` |
| HistGradientBoosting Regressor | `10.2119` | `647.0834` | `25.4378` | `0.8907` | `10.90%` |
| Decision Tree Regressor | `10.5328` | `666.6656` | `25.8199` | `0.8874` | `11.01%` |
| Gradient Boosting Regressor | `10.3287` | `670.4496` | `25.8930` | `0.8868` | `11.12%` |
| Ridge Regression | `12.2832` | `773.6555` | `27.8147` | `0.8693` | `13.14%` |
| Linear Regression | `12.2867` | `773.9093` | `27.8192` | `0.8693` | `13.14%` |
| Lasso Regression | `12.4076` | `777.4301` | `27.8824` | `0.8687` | `13.40%` |
| *Persistence Baseline ($\hat{y}_{t+1} = y_t$)* | *`15.8953`* | *`1,406.3950`* | *`37.5019`* | *`0.7625`* | *`16.85%`* |

### 2. Next-Day US EPA Category Classification (`target_next_cat`, Chronological Split)

| Model | Accuracy | Precision (Weighted) | Recall (Weighted) | F1 (Weighted) | F1 (Macro) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Gradient Boosting Classifier** | **`0.8514`** | **`0.8496`** | **`0.8514`** | **`0.8498`** | **`0.8109`** |
| Random Forest Classifier | `0.8137` | `0.8294` | `0.8137` | `0.8163` | `0.7880` |
| Logistic Regression | `0.8104` | `0.8333` | `0.8104` | `0.8135` | `0.7863` |
| Decision Tree Classifier | `0.7958` | `0.8173` | `0.7958` | `0.8007` | `0.7459` |
| Extra Trees Classifier | `0.7731` | `0.7980` | `0.7731` | `0.7769` | `0.7498` |
| Linear SVC | `0.7714` | `0.7666` | `0.7714` | `0.7632` | `0.7242` |
| K-Nearest Neighbors | `0.7663` | `0.7668` | `0.7663` | `0.7567` | `0.7194` |

### 3. 30-Day Time-Series Forecasting & Robustness Checks
- **30-Day Forecasting:** In **Riyadh**, `SARIMA(1,1,1)(1,0,1,7)` achieved the lowest 30-day error (`MAE = 177.45`, `RMSE = 210.30` vs. Naive `RMSE = 260.89`). In **Sao Paulo**, `Seasonal Naive (7d)` (`MAE = 19.74`, `RMSE = 24.31`) captured weekly urban traffic periodicity best.
- **Spatial Generalization (`GroupKFold` across unseen cities):** `5-Fold City GroupKFold RMSE = 23.84 ± 17.94`.
- **Noise Sensitivity (`+0.1 SD` Gaussian weather perturbation):** Clean Test RMSE `28.587` vs. Perturbed RMSE `29.445` (`+0.858` degradation — confirming strong feature stability).
- **Controlled Weather Counterfactuals (Test Set):** Increasing `wind_speed_10m_max` by `+25%` lowers mean predicted next-day AQI by **`-0.592`**, whereas reducing wind by `-25%` raises predicted AQI by **`+0.795`** (relative to `93.740` baseline).

---

## 🖼️ Complete 19-Figure Visual Gallery (300 DPI)

All visualizations below are automatically generated at **300 DPI** inside `outputs/figures/` when the notebook executes.

### Phase 1 & 2: Data Quality, Temporal Coverage & Univariate/Bivariate Diagnostics
| Data Quality Audit Scorecard (Section 5) | Temporal Coverage & Calendar Heatmap (Section 7) |
| :---: | :---: |
| ![Data Quality Audit](outputs/figures/sec05_data_quality_audit.png) | ![Temporal Coverage](outputs/figures/sec07_temporal_coverage.png) |
| **Univariate Distributions, ECDF & Q-Q (Section 9)** | **Pearson & Spearman Correlation Matrices (Section 10)** |
| ![Univariate Diagnostics](outputs/figures/sec09_univariate_diagnostics.png) | ![Correlation Matrices](outputs/figures/sec10_correlation_matrices.png) |
| **Bivariate Hexbin & LOWESS Relationships (Section 10)** | **Global Daily & Rolling AQI Trends (Section 11)** |
| ![Bivariate Relationships](outputs/figures/sec10_bivariate_relationships.png) | ![Global AQI Trends](outputs/figures/sec11_global_aqi_trends.png) |

### Phase 3: Seasonality, City Benchmarking, Risk Categories & Climate Impact
| City × Month Mean US AQI Heatmap (Section 12) | Seasonal Boxplots, Polar Cycle & STL (Section 12) |
| :---: | :---: |
| ![City Month Heatmap](outputs/figures/sec12_city_month_heatmap.png) | ![Seasonality STL](outputs/figures/sec12_seasonality_stl.png) |
| **City Performance Benchmarking (Section 13)** | **US EPA Health-Risk Categories (Section 14)** |
| ![City Benchmarking](outputs/figures/sec13_city_benchmarking.png) | ![AQI Risk Categories](outputs/figures/sec14_aqi_risk_categories.png) |
| **Multi-Pollutant Ratios & Intensity (Section 15)** | **Climate & Lagged Weather Impact (Section 16)** |
| ![Pollutant Analytics](outputs/figures/sec15_pollutant_analytics.png) | ![Climate Impact](outputs/figures/sec16_climate_impact.png) |

### Phase 4 & 5: Anomalies, Clustering, ML Evaluation, Forecasting & XAI
| Isolation Forest Anomaly Detection (Section 19) | Unsupervised City Clustering & PCA (Section 20) |
| :---: | :---: |
| ![Anomaly Detection](outputs/figures/sec19_anomaly_detection.png) | ![City Clustering](outputs/figures/sec20_city_clustering.png) |
| **Next-Day AQI Regression Evaluation (Section 22)** | **Next-Day EPA Category Classification (Section 23)** |
| ![Regression Evaluation](outputs/figures/sec22_regression_evaluation.png) | ![Classification Evaluation](outputs/figures/sec23_classification_evaluation.png) |
| **30-Day SARIMA & Holt-Winters Forecasts (Section 24)** | **Explainable AI: Permutation & PDP/ICE (Section 26)** |
| ![Time-Series Forecasting](outputs/figures/sec24_timeseries_forecasting.png) | ![XAI Interpretability](outputs/figures/sec26_xai_interpretability.png) |

---

## 💡 Evidence-Based Environmental Recommendations

1. **Winter Inversion Controls:** Prioritize emission curfews during Nov–Feb in high-AQI Northern Hemisphere cities where thermal inversions amplify $\text{PM}_{2.5}$.
2. **Causal Early-Warning Alerts:** Deploy next-day ML alerts (`R² = 0.9004`) combining 7-day rolling AQI persistence with forecasted wind-stagnation conditions.
3. **Ratio-Targeted Mitigation:** Use the $\text{PM}_{2.5}/\text{PM}_{10}$ ratio to tailor policy—target combustion/traffic where ratio $> 0.6$, and dust/construction suppression where ratio $< 0.4$.
4. **Cluster-Peer Benchmarking:** Benchmark cities against their environmental cluster peers rather than comparing disparate climate regimes.
5. **Peak Intraday Monitoring:** Track `us_aqi_max` alongside `us_aqi_mean` to capture acute intraday exposure spikes missed by daily averages.
6. **Full-Year Trend Auditing:** Evaluate multi-year policy progress across full calendar years (`2023–2025`) to avoid partial-year bias from `2022` and `2026`.
7. **Wind-Stagnation Triggers:** Integrate low-wind-speed thresholds (`wind_speed_10m_max`) into dynamic urban traffic and industrial dispatch plans.
8. **Sensitive-Group Advisories:** Trigger targeted public-health alerts whenever forecasted AQI crosses `100` (`Unhealthy for Sensitive Groups`).
9. **Sensor Ground-Truthing:** Pair CAMS/ERA5 reanalysis with hyperlocal ground reference stations to reduce peak-episode under-prediction in extreme cities like Riyadh and Delhi.
10. **Geographic Expansion:** Expand monitoring coverage to underrepresented regions (South America, Oceania, and Sub-Saharan Africa).

---

## 📁 Repository Structure & Reproducibility

```text
Global-Cities-Air-Quality-Climate-Analytics/
├── Global_Cities_AQI_Climate_Analytics_2022_2026.ipynb   # Complete 30-section executed notebook (59 cells)
├── global_cities_aqi_climate_2022_2026.csv               # Raw Kaggle dataset (48,383 rows × 28 cols)
├── README.md                                             # Project documentation
└── outputs/
    ├── cleaned_aqi_climate_2022_2026.csv                 # Validated & standardized dataset
    ├── feature_engineered_aqi_climate.csv                # Causal lag & rolling ML feature matrix
    ├── city_analytical_summary.csv                       # City-level benchmarking metrics
    ├── descriptive_statistics_overall.csv                # Full descriptive statistics table
    ├── statistical_hypothesis_tests.csv                  # Formal hypothesis test results
    ├── ml_regression_comparison.csv                      # Regression model leaderboard
    ├── ml_classification_comparison.csv                  # Classification model leaderboard
    ├── timeseries_forecast_comparison.csv                # 7/14/30-day forecasting benchmark
    ├── models/
    │   ├── best_nextday_aqi_regressor.joblib             # Tuned HistGradientBoosting Regressor
    │   └── best_nextday_aqi_classifier.joblib            # GradientBoosting Classifier
    └── figures/                                          # 19 publication-grade 300 DPI PNG figures
```

### Quick Start
```bash
# 1. Clone the repository
git clone https://github.com/Vaishnavi2326/Global-Cities-Air-Quality-Climate-Analytics.git
cd Global-Cities-Air-Quality-Climate-Analytics

# 2. Install dependencies
pip install pandas numpy matplotlib seaborn plotly scipy statsmodels scikit-learn ipywidgets joblib nbconvert

# 3. Execute the complete 30-section notebook end-to-end
python -m nbconvert --to notebook --execute --inplace Global_Cities_AQI_Climate_Analytics_2022_2026.ipynb --ExecutePreprocessor.timeout=600
```

---

## ⚠️ Limitations, Future Scope & Acknowledgments

- **Limitations:** `2022` (Aug–Dec) and `2026` (Jan–Nov) are partial calendar years; South America (`Sao Paulo`) and Oceania (`Sydney`) have one city each; ERA5/CAMS gridded reanalysis smooths hyperlocal street-canyon spikes.
- **Future Scope:** Incorporate satellite Aerosol Optical Depth (AOD), real-time traffic mobility, industrial inventories, and deep sequence models (Temporal Fusion Transformers / LSTMs).
- **Acknowledgments:** **Vaishnavi Sharma** ([@Vaishnavi2326](https://github.com/Vaishnavi2326)) • Dataset: [Kaggle Global Cities AQI & Climate (2022–2026)](https://www.kaggle.com/datasets/khairan7/global-cities-aqi-climate-2026) • Upstream meteorological & air-quality reanalysis by **Open-Meteo** (ERA5 & CAMS/Copernicus).
