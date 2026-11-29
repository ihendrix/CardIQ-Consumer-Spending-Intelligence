# Model card: CardIQ spending forecast

## Intended use and non-use

**Target:** credit-card purchase amount for next month, dollars; conditioned on card spending history and lagged macro indicators. For educational decision-support/prototyping only. **Not for automated credit approval, credit limits, lending, customer eligibility, or deployment to consumer financial products.**

**Training data:** simulated IBM credit-card purchases as distributed on Kaggle. Cleaned/aggregated model set of 192,667 card-month rows spanning 1991–2020; 1,620 distinct cards and 1,054 simulated consumers. Evaluation is conditional on this dataset, not representative of a live bank portfolio. The BankChurners retention model uses a separate dataset entirely.

## Model and development

Five tested regressors: Ridge, Random Forest, HistGradientBoosting, 3-layer MLP, XGBoost. XGBoost selected by validation MAE. Hyperparameter tuning is a separate HistGradientBoosting ablation demonstration, not retuning the champion on the holdout. Features cover history, transaction counts, seasonality and two-month-lagged macro series. Model feature list saved in `models/metadata.joblib`.

## Performance

Selected XGBoost validation MAE $569.14, 89,021-card-month held-out test MAE $547.18, RMSE $772.79, R² 0.831. A same-3,000-row evaluation yields $546.42 MAE versus naïve last-month spending MAE $676.21. Prediction errors vary by spend level; residual analysis in the Streamlit app is diagnostic rather than an interval estimate.

## Key limitations

- **Synthetic** transactions and historic time frame limit transferability to real financial institutions.
- Multiple card-months from the same card occur across different time periods. This is a legitimate future-month forecasting split, **not** an estimate of out-of-sample performance on unseen customer identities.
- Zero-transaction months are inserted between first and last observed transactions, not before inception/after closure; cohort membership may change over time. Late target-month data availability may differ in production.
- The predictor set includes no fine-grained fraud removal; anomalous observations may influence results.
- All macro values lagged two months; this is a heuristic and not a formal real-time historical vintage/release calendar. Some series have extensive missingness and are median imputed inside the trained pipeline.
- No confidence intervals, no robust fairness analysis, no drift monitoring, no real prospective trial; SHAP and correlations are not causal.
- No claim of TabPFN performance or W&B cloud tracking. Both require a connected environment and were not completed here.

## Reproducibility

See `prepare_data.py`, `train_models.py`, `tune_and_ablate.py`, `evaluate_diagnostics.py`, `data/processed/data_audit.json`, `results/*.csv` and the full README. Use the same signed-off splitting scheme and random seeds. Check scikit-learn/joblib version compatibility when loading pickles; retrain if versions differ. The evaluation code has no access to the target-month label at feature-creation time.
