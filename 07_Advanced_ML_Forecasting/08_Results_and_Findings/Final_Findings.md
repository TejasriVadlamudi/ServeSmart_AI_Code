# Final verified findings

ServeSmart's final application handoff preserves the corrected ETL pipeline, dimensional model, approved ML dataset, and recovered selected-model predictions. It does not retrain or alter the forecasting models.

## Selected results

| Level | Selected model | N | MAE | RMSE | WAPE | MAPE |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Hourly | Random Forest | 280 | 10.54 | 14.37 | 35.45% | 76.03% |
| Daily | XGBoost | 43 | 56.73 | 82.83 | 29.04% | 53.07% |

These are historical common-test backtest results. They are not live forecasts, customer counts, attendance, or measured cost savings.

## Complete seven-model comparison

The exact final comparison for both forecast levels is maintained in `docs/project_documentation/final_model_comparison.csv` with MAE, RMSE, WAPE, MAPE, observation count, selection status, and source distinction. The selected rows preserve the recovered handoff; other rows are reconstructed comparison candidates.

Seasonal Naive is 49.68% hourly WAPE and 36.58% daily WAPE on the same cohorts. The selected rows are lower-error on this historical sample, but this does not establish universal algorithm superiority.

## Location-level selected results

| Level/model | Location | N | MAE | RMSE | WAPE |
| --- | --- | ---: | ---: | ---: | ---: |
| Daily XGBoost | Einstein's | 18 | 107.29 | 124.81 | 32.32% |
| Daily XGBoost | Panda Express | 10 | 26.58 | 28.99 | 12.93% |
| Daily XGBoost | Residential Dining | 15 | 16.17 | 20.38 | 65.54% |
| Hourly Random Forest | Einstein's | 170 | 13.59 | 16.46 | 38.74% |
| Hourly Random Forest | Panda Express | 46 | 9.87 | 12.83 | 22.18% |
| Hourly Random Forest | Residential Dining | 64 | 2.91 | 8.14 | 59.33% |

## Verification and limitations

- Corrected ETL validation and dimensional outputs remain preserved; the approved ML flat file remains the app-facing input.
- The November 27 Tableau workbook is the authoritative presentation workbook, with four packaged supporting chart-data exports.
- The Streamlit app loads the selected metrics and website backtests. The Panda Express peak-hours question is covered by the manager-query path and regression test.
- Recorded POS units are not meals, customers, or attendance. Missing outlet operating calendars, historical schedule availability evidence, and fresh prospective evaluation remain limitations.
