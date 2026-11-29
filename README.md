# CardIQ — Consumer Spending & Portfolio Intelligence

**Final data science project | Streamlit | Real Kaggle uploads | Five evaluated regression models**

> Executive problem: How can a card issuer forecast next month's card spending, identify associated drivers, and monitor historical portfolio behavior responsibly?

## Quick start

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

The included ZIP contains **processed real Kaggle data, fitted model artifacts, evaluation results, and app code**. You do not need to retrain to start the application. You **must install the dependencies** and have compatible Python versions (recommended Python 3.11–3.12; models were created with the sandbox's sklearn environment and may need retraining if your versions differ).

To reproduce raw preprocessing, place the three original, user-uploaded Kaggle archives one directory above `CardIQ_Final` with these filenames: `archive (2).zip` (IBM), `archive (1).zip` (BankChurners), `archive.zip` (US economic indicators). Then run:

```bash
python prepare_data.py
python train_models.py --fast
python tune_and_ablate.py --fast
python evaluate_diagnostics.py
```

The Kaggle raw archives are **not included** in the project ZIP: they are huge (~264 MB compressed for IBM) and contain raw card details not necessary for this demo. You already have them locally.

## Data: what was actually joined?

| Source | Used for | Join and restrictions |
|---|---|---|
| IBM credit-card transactions + IBM card metadata | Main forecasting cohort | Composite `(User, Card)` index, filtered to actual **Credit** cards; aggregate purchases into card-months |
| Historical US financial indicators | Additional forecasting signals | Join by feature month, with a conservative **two-calendar-month lag** on all indicators |
| BankChurners | Independent attrition classifier | **Not** joined to IBM customer IDs: unrelated customer populations |

**Important distinction:** `data/processed/cardiq_all_sources_one_file.csv` satisfies the requested *one physical CSV*, but its BankChurners rows are a `dataset_source`-tagged **union**; they are not genuine person-level matches. For regression training, use `cardiq_training.csv` only. BankChurners has its own `bankchurners_clean.csv`.

### Dataset inventory

- Full transaction table was scanned in chunks, **credit** cards only; the raw debit-card records are excluded.
- 192,667 usable card-month observations, 1,620 credit cards, 1,054 simulated customers.
- Feature months: April 1991 to January 2020; target is **next-month purchased amount in USD** (not account revenue, profit, risk, balance, or credit eligibility).
- 10,127 BankChurners rows, analyzed separately.
- Six macro series investigated; quarterly/partially missing indicators may be imputed by a training-derived median.
- IDs are excluded from model features. Raw PAN/CVV, names, street addresses and IDs are not included as predictive features.

## Methods — first-principles ML

1. **Define the decision and the unit:** one card, one current feature month, and the next month as response variable.
2. **Form labels before splitting:** `target_next_month_spend = spend_{t+1}`. Inputs include current/past spending, transaction counts, rolling means, month-of-year and macro indicators lagged two months.
3. **Avoid leakage:** chronological splits, no target-month attributes, no future information in imputers (pipeline fits on training only), no customer IDs as predictors. For a production system, individual economic release calendars still need validation.
4. **Train–validation–test by calendar period:** training feature months through **2009-11**, validation through **2014-03**, held-out test through **2020-01**. The five standard models use a random seeded **25,000-row subsample of the training portion** for computational feasibility. Validation and test cover all corresponding eligible card-month rows.
5. **Compare five real models:** Ridge, Random Forest, HistGradientBoosting, a three-hidden-layer neural network (sklearn MLP with standardized targets), and XGBoost. Report validation MAE, untouched test MAE, RMSE, R².
6. **Choose via validation:** Champion selected by **lowest validation MAE**, not by inspecting test. XGBoost was selected in this run.
7. **Interpret the predictions:** SHAP (150 held-out rows) and permutation importance (3,000 held-out rows). These are descriptive predictive explanations, not causal effects.
8. **Separate second prediction task:** independent BankChurners Random Forest classifier, with held-out ROC-AUC and accuracy. A random split is used for churn; no temporal claims are made about this cohort.
9. **Third analytical pillar:** eight historical **hyperparameter and economic-feature ablation** configurations on a common validation sample. Macroeconomic impact is assessed as incremental predictive association, not causation.

## Measured results on actual uploaded Kaggle datasets

| Forecast model | Validation MAE ($) | Test MAE ($) | Test RMSE ($) | Test R² |
|---|---:|---:|---:|---:|
| Ridge Regression | 582.66 | 570.99 | 787.09 | 0.824 |
| Random Forest | 602.71 | 588.05 | 804.68 | 0.817 |
| Hist Gradient Boosting | 571.79 | 550.26 | 774.51 | 0.830 |
| Three-hidden-layer MLP | 644.54 | 711.60 | 906.58 | 0.767 |
| **XGBoost (selected)** | **569.14** | **547.18** | **772.79** | **0.831** |

- **Naive baseline:** last month's spending MAE **$676.21** on a seeded 3,000-row *test subsample*, compared with XGBoost MAE **$546.42** on exactly the same sample; ~19.2% lower sample MAE. This is a fair same-sample comparison, **not** the full test score comparison.
- **Independent churn model:** random forest ROC-AUC **0.977**, accuracy **0.945**, holdout **2,532** records (random, stratified split). This is a different dataset and task.
- **Tuning experiment:** best tested HistGradientBoosting validation MAE **$565.89** behavior-only vs **$563.45** with macro, measured on the same randomly sampled 12,000 validation rows; note each is independently tuned among four configs. Difference does not establish cause or generalization to real consumers.

All metrics are available as machine-readable CSVs in `results/` and are intentionally not hardcoded in the Streamlit app.

## File layout

```
CardIQ_Final/
├── app.py                         # eight-page Streamlit application
├── prepare_data.py                # chunked real-data ingestion, joins, audits
├── train_models.py                # five models + optional TabPFN + churn classifier
├── tune_and_ablate.py             # eight real tuning/ablation runs; W&B integration
├── evaluate_diagnostics.py       # held-out naive baseline, residuals, permutation and SHAP
├── requirements.txt              # basic app/runtime dependencies
├── requirements_optional.txt     # TabPFN / W&B extensions
├── data/processed/
│   ├── cardiq_training.csv        # model-ready IBM & lagged macro dataset
│   ├── cardiq_all_sources_one_file.csv  # requested single union CSV (NOT a row-wise join)
│   ├── bankchurners_clean.csv     # separate cohort
│   └── data_audit.json
├── models/                         # actual persisted fitted model artifacts
├── results/                        # measured validation/test scores + diagnostics
├── PROJECT_PLAN.md                 # business case / full DS technical outline
├── PRESENTATION_AND_RUBRIC.md      # 8-minute presenter script / rubric status
├── MODEL_CARD.md                   # defensible limitations and methods
└── INTERVIEW_BRIEF.md              # concise interview walkthrough
```

## Explicit incompleteness (please do not hide)

**Foundation model:** TabPFN was not trained in this sandbox. `tabpfn` package and model weights could not be downloaded because the environment cannot access PyPI / model hosting. The code supports `python train_models.py --fast --tabpfn` once TabPFN and its weights are available, but running it may be CPU/memory heavy. The existing five evaluated regressors include a deep MLP, **but they do not satisfy the professor's explicit separate foundation-model requirement**.

**Weights & Biases:** Eight real local experiments and five evaluated model runs were saved as CSV, but authenticated W&B cloud tracking was not performed. `--wandb` in training/tuning scripts provides the integration if credentials and network are available.

**Hosting:** Streamlit could not be launched in the sandbox since `streamlit` was not installed and package repositories were unreachable. Python syntax, preprocessing, training, scoring, SHAP, and the saved artifacts were validated. Hosted deployment must be executed from an internet-connected machine.

## Credits and safety

Datasets: IBM synthetic credit-card transactions (Kaggle ealtman2019); BankChurners (Kaggle sakshigoyal7); US recession and financial indicators (Kaggle mikoajfish99). They are historical/synthetic, not representative of a live issuer or a bank's decisions. CardIQ is a decision-support and instructional prototype, not approved for decisions about credit or customers.
