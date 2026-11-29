# CardIQ Final — 8-minute presentation and assignment rubric

**Project:** CardIQ — Consumer Spending & Portfolio Intelligence  
**Format:** Streamlit app used as the live presentation. Every teammate should speak.  
**Grade weighting:** 60% app, 40% presentation.  
**Original midterm-to-final flow:** introduction → dataset → visualizations → regression predictions → feature importance → hyperparameter tuning → conclusions.  
**Final enhancement:** three distinct, defensible analytic layers, stronger out-of-time validation, measured model metrics, diagnostic checks and consulting-style decision recommendations.

## Live presentation speaking script (8:00 minutes)

| Clock | Streamlit page | Presenter script and action |
|---|---|---|
| 0:00–0:55 | **01 Executive overview** | "Imagine a credit-card portfolio manager asking why purchase activity is changing and what next month might look like. Our question is: can transaction histories and lagged economics help us forecast next-month per-card purchases? CardIQ turns a large transaction dataset into a reproducible prediction-and-explanation dashboard." Show the KPI cards and historical spend curve; clarify synthetic IBM data. |
| 0:55–1:55 | **02 Data / EDA** | "We parsed transaction-level purchases, removed debit-card observations, constructed monthly card histories, created lagged features, and matched historic economic series on month with a conservative two-month delay. The resulting model panel has 192,667 usable card-months across 1,620 cards. BankChurners is separate, because the two sources have unrelated customers." Show seasonality, distribution and audit. |
| 1:55–3:25 | **03 Predictor / 04 Benchmark** | "Our response is next month's dollars spent, which makes this a regression task. We trained Ridge, Random Forest, Histogram Gradient Boosting, a three-layer neural network and XGBoost. We split by time and selected by validation MAE, keeping the later test period untouched. XGBoost achieved a $547 test MAE and 0.831 R². A last-month baseline achieved $676 MAE on the same 3,000-row sample where XGBoost achieved $546." Change spending feature and switch between two fitted models; show the five-row comparison. |
| 3:25–4:20 | **05 Explainable AI** | "Because a prediction alone isn't actionable, we used SHAP and permutation importance to identify associations. Historical three-month average spending and current spend rank highly. These are associations, not causal levers. A manager could use them to formulate questions before designing a controlled pilot." Show attribution chart. |
| 4:20–5:20 | **06 Tuning / experimentation** | "We evaluated eight additional hist-gradient-boosting configurations across learning rates, tree complexity and feature sets. On a shared validation sample, the best behavior-plus-macro setting slightly outperformed the best behavior-only setting. This is a preliminary predictive comparison, not proof that economics caused changes. Local experiment CSVs are reproducible; we have optional Weights & Biases logging code." Show experiment table. |
| 5:20–6:25 | **07 Churn + economics** | "This project is more than one forecast. We developed a separate churn-classification model on 10,127 BankChurners records; its held-out ROC-AUC was 0.977. We deliberately did not join those customer records to IBM because they don't share identities. We also compared lagged economic variables as a third analytical layer." Show independent risk score and economic trend. |
| 6:25–7:25 | **08 Conclusion** | "Our recommended use is portfolio monitoring: forecast changes, investigate segments, benchmark against simple rules, then test actions under human oversight. The approach illustrates data engineering, supervised learning, explainability, experimental discipline, and business translation. It is not a production model: the transaction cohort is synthetic and needs future validation on actual issuer data." |
| 7:25–8:00 | **Honest scope / questions** | "We measured five standard regressors including the deep network. The separately specified tabular foundation model and cloud Weights & Biases logging still require an internet-enabled environment. We will not present unrun models as results." Answer methodology or tradeoff questions. |

## Strict rubric-to-deliverable matrix

| Rubric requirement from supplied screenshots | Status | Demonstrable evidence | What remains, if anything |
|---|---|---|---|
| **1. Business-case & data-presentation Streamlit page** | **Done (code)** | Page 01/02; 3-source data audit; business decision and citations in README | Start hosted app to verify UI visually |
| **2. Data visualization & important dataset insights** | **Done (code + data)** | Page 02; spending trends, histograms, seasonality, missingness, data audit | Optional geo dashboard after core criteria |
| **3. Five regression models, incl. deep neural network + one tabular foundation model** | **Partially complete** | Five actual evaluated regressors incl. 3-hidden-layer MLP, five test metrics, user-switchable model artifacts | **TabPFN not evaluated**; weights/dependencies unavailable in sandbox. This is a distinct, important rubric gap. |
| **4. Feature importance & driving variables** | **Done** | Page 05; real XGBoost SHAP on 150 test rows and held-out permutation importance | Add per-card local waterfall if extra time |
| **5. Hyperparameter tuning with Weights & Biases** | **Partially complete** | Eight actual logged-in-local-CSV tuning experiments, reproducible CLI with `--wandb` | **No authenticated W&B project history**; requires network and your W&B login |
| **6. Conclusion page** | **Done (code)** | Page 08, quantified results and business implications | None for code; needs delivery/presentation |
| **7. Extra mile & authenticity** | **Done** | Historical economic joins with delay; distinct BankChurners cohort; independent churn classifier; naive baseline; error diagnostic, reproducible machine-learning artifacts | Avoid unjustified cross-cohort and causal claims |
| **8. At least two models a user can switch between** | **Done (code)** | Predictor dropdown with all five fitted models and side-by-side scoring | Test in hosted Streamlit |
| **9. Deployment (Streamlit / Hugging Face)** | **Not verified** | Deployable project + requirements + run instructions | Environment lacks `streamlit` package and network; external deploy required |
| **10. 8-minute team presentation** | **Script complete** | Above timed run-of-show; every teammate should divide speaking segments | Actual team rehearsal required |

## Deployment instructions

1. Unzip `CardIQ_Final_Project_Complete.zip`.
2. In the folder, run `python -m pip install -r requirements.txt` then `streamlit run app.py`.
3. If loading pickled models fails because of sklearn-version differences, run `python train_models.py --fast` in the same environment; the data is included.
4. Commit `app.py`, scripts, requirements, `data/processed` and model artifacts to your repo. GitHub may warn about large files; use Git LFS or a release artifact if necessary. Do **not** upload raw card numbers or CVV from the original IBM archives.
5. Deploy on Streamlit Community Cloud or Hugging Face Spaces, choosing a compatible Python version and sufficient RAM. Test all eight pages and model toggling.
6. For the foundation model, install `requirements_optional.txt`, download/precache weights and run the TabPFN pathway before declaring complete. Login to W&B and run both training and tuning with `--wandb` to produce the W&B experiment page.

## Suggested questions and short answers

- **Why predict a continuous target?** The assignment requires regression; next-month spending is measurable in USD and relevant to operations.
- **What do MAE/RMSE/R² mean?** MAE is average absolute dollar miss, RMSE penalizes larger misses, R² compares explanatory power to a mean prediction.
- **Why is your holdout credible?** Calendar split plus training-only imputers; no future target-month features. Caveat: same card identities may span splits.
- **Why does the DNN underperform XGBoost?** Neural-network capacity does not guarantee tabular generalization. These are measured results for this sample and training budget.
- **How did you avoid fraudulent joins?** IBM and economics align by calendar month; the independent BankChurners population is a separate model task and only part of a typed-union export.
- **What is the next experiment?** TabPFN benchmarking, W&B sweeps, rolling-origin backtesting, calibrated uncertainty, fairness, and issuer-data validation.
