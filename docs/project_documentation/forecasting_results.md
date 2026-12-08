# ServeSmart forecasting results

The authoritative selected-model results are in `data/forecasting/Overall_Model_Comparison.csv`; the complete final seven-model comparison is in `docs/project_documentation/final_model_comparison.csv`.

The larger `07_Advanced_ML_Forecasting/06_Model_Evaluation/Overall_Model_Comparison.csv` is retained as a legacy research-run audit artifact because it contains a different safe-rerun selection experiment. It is not the final application handoff and must not override the selected rows or metrics documented here.

| Forecast level | Selected model | WAPE | Evaluation rows |
|---|---|---:|---:|
| Hourly | Random Forest | 35.4479% | 280 |
| Daily | XGBoost | 29.0414% | 43 |

The integrated website backtest files are `data/forecasting/Hourly_Website_Backtest_Data.csv` and `data/forecasting/Daily_Website_Backtest_Data.csv`. They are historical May 2026 benchmark predictions with an explicit forecast cutoff; they must not be described as prospective live forecasts.

These recovered selected-model results reproduce 35.4479% hourly WAPE on 280 common rows and 29.0414% daily WAPE on 43 common rows. The older 37.37% and 22.54% figures are not reproducible aggregate WAPE values and are not used.

The same common test cohorts show Seasonal Naive at 49.68% hourly WAPE and 36.58% daily WAPE. The selected models therefore perform better on this historical sample. Panda Express results are 22.18% hourly WAPE for Random Forest and 12.93% daily WAPE for XGBoost.

The app uses the hourly Random Forest rows when an exact backtest date is available. For dates beyond the scored history, it uses a clearly labeled historical fallback because the old model’s required future feature snapshot is not available. Daily XGBoost predictions appear in Analytics as the daily backtest view.

The ZIP's own findings and remaining-blocker files are included under `07_Advanced_ML_Forecasting/08_Results_and_Findings/`. In particular, the package does not support an unconditional claim that all nine professor requirements are complete.
