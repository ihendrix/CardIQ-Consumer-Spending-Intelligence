# CardIQ FINAL — Complete Business Case and Machine Learning Project Outline

## Executive summary

**Project:** CardIQ — Consumer Spending & Portfolio Intelligence  
**Industry:** Consumer financial services / credit-card portfolio analytics  
**Business stakeholder:** A hypothetical card-issuer portfolio manager  
**Goal:** Predict the next month's credit-card purchase spending and turn model outputs into interpretable monitoring and portfolio-planning insights. A second model examines customer attrition in an *independent* Kaggle sample; historical US economic variables provide a third analytical dimension.

**Hypothesis:** Historical transaction frequency and purchase amount contain useful predictive signal for subsequent spending, and adding economic context might improve forecasting. Assess empirically rather than assuming improvement.

**User-facing application:** Eight pages in Streamlit; interactive spend predictions; five regression-model switcher; EDA; SHAP / permutation feature analysis; logged local experiment table; independent churn predictor; macro trends; recommendations.

## Data ingestion and foundational decisions

### Sources

1. IBM Credit Card Transactions (ealtman2019) — transaction-level synthetic events and cards metadata, years 1991–2020. Main source.
2. US Financial Indicators (mikoajfish99) — unemployment, CPI, federal funds, revolving consumer credit, credit delinquency, savings; merge by calendar month after lagging two months.
3. BankChurners (sakshigoyal7) — separate 10,127-account attrition cohort; cannot be linked to IBM customers.

### Data model

```text
IBM transactions (24M+ raw purchase/refund events scanned)
    ↓ filter credit-card IDs using (User, Card) and Credit-only card type
    ↓ parse positive-dollar purchases, discard refunds/negative amounts
    ↓ aggregate to card-month spending and transaction counts
    ↓ fill zero-purchase months between first and last observed use
    ↓ lag spend and transaction histories; compute historical 3-month average
    ↓ join historical macro indicators using month, lagged two months
    ↓ next-month spending target and chronological holdout
    ↓ cardiq_training.csv (192,667 usable card-month rows)

BankChurners (10,127 separate customers)
    ↓ drop dataset-provided Naive Bayes prediction/probability columns
    ↓ clean field names; use independent classifier
    ↓ bankchurners_clean.csv

Both cohorts stored as source-labeled union in cardiq_all_sources_one_file.csv;
NOT a valid customer-level join. The two rows types are different populations.
```

**Leakage controls:** Target is month t+1 spend, and no variables observed after the close of t are input features. Economic indicators are shifted by two calendar months as an approximation for publication availability. A future production pipeline must use precise indicator publication timestamp logic. Models are trained only on historical training months; missing-value imputation is fitted inside training pipelines. Customer IDs are excluded as predictors. BankChurners model uses neither churn label nor precomputed Naive Bayes classification columns as features.

### Five model evaluation design

All forecasted outcomes are USD spend per card-month (nonnegative purchase sums). Model selection uses validation MAE, then reports a held-out test period (not a re-tuned score).

| Algorithm | Inductive bias / why test it | Model pipeline / parameters |
|---|---|---|
| Ridge Regression | Interpretable linear baseline; shrinkage | Median imputation, standardize X, alpha=10 |
| Random Forest | Bagged trees, interactions, nonlinear patterns | Median imputation, 100 trees, max_depth=14 |
| HistGradientBoosting | Fast nonlinear tabular boosting | Median imputation, 120 iterations, leaf nodes=25 |
| Deep MLP (3 layers) | Multi-layer differentiable nonlinear function | Median imputation, standardize X and y, hidden sizes 128/64/32, early stopping |
| XGBoost | Strong regularized tabular ensemble | Median imputation, 120 trees, max_depth=5, eta=.05 |
| TabPFN Regressor **pending** | Explicit tabular foundation model requirement | Script pathway exists; actual pretrained weights unavailable in this sandbox |

**Why five models, not only XGBoost?** Linear models test a parsimonious hypothesis. Trees model interactions and thresholds. Boosted trees reduce bias. Deep MLP addresses an alternative function class. TabPFN (once available) offers a pretrained transformer-style tabular comparison, not a relabeled tree.

**Exact chronological boundaries:** training through 2009-11; validation 2009-12 to 2014-03; test 2014-04 to 2020-01. The standard models were fit on a seeded 25,000-row sample from the full training period; evaluated on full 58,848 validation and 89,021 test rows. A 3,000-row held-out diagnostic subset is used for common-sample naive baseline comparison and feature importance.

### Empirical findings

| Model | Validation MAE | Test MAE | Test RMSE | Test R² |
|---|---:|---:|---:|---:|
| Ridge | $582.66 | $570.99 | $787.09 | 0.824 |
| Random Forest | $602.71 | $588.05 | $804.68 | 0.817 |
| HistGradientBoosting | $571.79 | $550.26 | $774.51 | 0.830 |
| Deep MLP | $644.54 | $711.60 | $906.58 | 0.767 |
| **XGBoost** | **$569.14** | **$547.18** | **$772.79** | **0.831** |

XGBoost is the **validation-selected champion**. The DNN's lower performance illustrates that flexibility does not guarantee tabular superiority. On the *same 3,000-sample held-out diagnostic subset*, XGBoost's MAE was $546.42 versus the previous-month naïve forecast's $676.21 — a roughly 19.2% reduction in MAE. Do not compare the sample naive MAE with the full-test XGBoost MAE as if they were measured on the same observations.

### Explainability

A TreeSHAP analysis on 150 sampled holdout records ranked `spend_3m_avg` and `spend` among the top model attributions. Permutation importance on 3,000 heldout rows corroborates that historical spend behavior provides predictive signal. SHAP is a feature attribution measure and not an intervention effect. Highly correlated lags can redistribute attribution.

### Hyperparameter tuning

Eight actual HistGradientBoosting configurations: (learning rates .05 / .10) × (15 / 31 max leaf nodes) × (behavior only / behavior + lagged macro). Common subsamples: 20,000 train and 12,000 validation rows. Best observed behavior-only validation MAE $565.89; behavior-plus-macro $563.45. This is only preliminary evidence of marginal incremental value. It is not a final untouched holdout comparison and may be influenced by different selected parameters.

**W&B:** scripts support account-authenticated `--wandb` logging, and local tuning data exist; no claim that a W&B cloud run was created. W&B needs an API key and network.

## Secondary ML track: customer attrition

**Population:** BankChurners, not linked to IBM.

**Target:** existing vs attrited (binary classification). **Model:** Random Forest with credit limit, age and engagement/transaction metrics; 75/25 stratified random split; pipeline imputation. **Metric:** ROC-AUC 0.977, classification accuracy 0.945 on 2,532 holdout records. **Important:** these are descriptive/random-split estimates for a historical, potentially artifact-prone dataset; they cannot establish future intervention effectiveness or cross-cohort performance. Since the assignment requires regression, this is strictly an extra study, not a replacement for the main five regressors.

## Third analytical track: economics

**Question:** Do lagged US unemployment, inflation, rates, consumer credit and saving indicators add signal beyond transaction history? **Method:** same-split feature-set ablation on HistGradientBoosting; compare validation MAE. **Initial observation:** small improvement in best candidate after adding macro. **Warning:** macro series have release lags and frequency differences; use as context, not causal mechanisms. The synthetic population is not nationally representative.

## Business recommendation framework

1. Create a monthly dashboard showing predicted versus realized spending shifts by card cohorts, with baseline comparison.
2. Highlight groups where errors or predicted shifts merit analyst investigation; preserve human review and avoid automated credit decisions.
3. Translate feature attribution into monitoring hypotheses (e.g., persistent spending slowdown), then validate with a controlled design before outreach.
4. Pilot and monitor out-of-time calibration, data drift, false alerts, variance across cohorts, and model operational costs.
5. Use fully privacy-reviewed issuer data before deploying any real financial action.

## Next steps / production maturity

- Retrain the five models on the complete training portion, not the 25k prototype subsample, with reproducible environment, run-time budget, and performance tests.
- Obtain pretrained TabPFN model weights and run the actual TabPFN regressors for direct compliance with the rubric.
- Run cloud-backed W&B sweep / store authenticated run dashboard.
- Perform repeated rolling-origin backtests and model stability checks, calculate prediction intervals, and verify historical macro release timestamps.
- Audit performance across protected/proxy features before any financial use; document privacy, security, and synthetic-data limits.
- Deploy to Streamlit Community Cloud or Hugging Face Spaces after confirming dependency compatibility.

## Resume / interview example

**Technical:** "Engineered an explainable credit-spend forecasting system from a multi-gigabyte synthetic transaction archive and macroeconomic time series. Tested five ML methods on 192k card-month observations with out-of-time evaluation, built SHAP diagnostics, and deployed the analysis logic in an eight-page Streamlit prototype."

**Business:** "I framed the project as a portfolio monitoring decision, established a naïve baseline, avoided temporal leakage, and showed the distinction between predictive associations and causal recommendations."

**Honesty:** Distinguish built Streamlit source code from an actual hosted deployment. Do not claim a cloud deployment, TabPFN score, or W&B cloud history until verified.
