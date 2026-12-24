# EDA Summary — Telco Customer Churn

## Dataset Overview
- **Rows:** 7043
- **Columns (after feature engineering):** 26
- **Missing values:** 0
- **Duplicate rows:** 22
- **No Churn (0):** 5174 (73.5%)
- **Churn (1):** 1869 (26.5%)

## Key Churn Rate Insights
- **Contract:** Highest churn in `Month-to-month` (42.7%), lowest in `Two year` (2.8%).
- **InternetService:** Highest churn in `Fiber optic` (41.9%), lowest in `No` (7.4%).
- **PaymentMethod:** Highest churn in `Electronic check` (45.3%), lowest in `Credit card (automatic)` (15.2%).
- **tenure_group:** Highest churn in `0-12` (47.4%), lowest in `61+` (6.6%).
- **is_autopay:** Highest churn in `0` (34.7%), lowest in `1` (16.0%).
- **has_family:** Highest churn in `0` (34.2%), lowest in `1` (19.8%).
- **is_vip:** Highest churn in `0` (35.4%), lowest in `1` (11.2%).

## Generated Figures
- `reports/figures/01_churn_distribution.png`
- `reports/figures/02_numerical_vs_churn.png`
- `reports/figures/03_categorical_vs_churn.png`
- `reports/figures/04_correlation_heatmap.png`